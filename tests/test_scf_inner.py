"""Unit checks for the DIIS inner SCF, tiny grids, CPU.

  JAX_PLATFORMS=cpu python -m pytest tests/test_scf_inner.py -x -q

Checks (all at a RANDOM NON-IDENTITY DeepInvariantPotentialFlow map unless stated):
  1. Hermiticity of the matrix-free H and agreement of its kinetic part with op.kinetic;
     LOBPCG eigenvalues vs a dense diagonalization of the same H.
  2. Nonlocal block vs ncpp.nloc.hamiltonian_nonlocal / energy_nonlocal (SG15 C.upf).
  3. QR-phase invariance of the energy functional for orthonormal columns.
  4. Convergence at the distorted map, KS residual at convergence, and agreement with a
     direct (Adam/QR) minimization of the same functional.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

import fdpw
from fdpw import operators as op
from fdpw import waves
from fdpw.crystal import Crystal
from fdpw.grids import (
  build_fft_grids, g_vectors, make_frequency_mask, post_proc_r_grid,
)
from fdpw.laplace_beltrami import get_lb_kernels, identity_lb_kernels
from fdpw.potential import (
  compute_ewald_grid_alt, get_ewald_bw_analytic, nuclear_repulsion_energy_periodic, vext,
)
from fdpw._vendor.fdpw_scf_inner import (
  ScfDiisSetup, make_scf_diis_kernels, run_scf_diis_coarse_first, run_scf_diis_inner,
  stiefel_ks_residual,
)

REPO = Path(__file__).resolve().parents[1]
ANGSTROM2BOHR = 1.8897259886


def _diamond_crystal():
  a = 1.78335 * ANGSTROM2BOHR
  cell = np.array([[0.0, a, a], [a, 0.0, a], [a, a, 0.0]])
  p = 0.4458375 * ANGSTROM2BOHR
  pos = np.array([[-p, -p, -p], [p, p, p]])
  return Crystal(cell_vectors=cell, positions=pos, symbols=["C", "C"],
                 charges=np.array([6.0, 6.0]), spin=0)


def _random_flow(crystal, seed=0, scale=0.08, n_layers=2, ecut=8.0):
  import flax.nnx as nnx
  from fdpw.invpot_flow import DeepInvariantPotentialFlow

  flow = DeepInvariantPotentialFlow(
    event_shape=(3,), cell_vectors=jnp.asarray(crystal.cell_vectors),
    atom_positions=jnp.asarray(crystal.positions), atom_charges=jnp.asarray(crystal.charges),
    ecut_flow=ecut, n_layers=n_layers, delta=0.05, trainable=True,
  )
  graphdef, params, others = nnx.split(flow, nnx.Param, ...)
  key = jax.random.PRNGKey(seed)
  leaves, treedef = jax.tree.flatten(params)
  new_leaves = []
  for leaf in leaves:
    key, sub = jax.random.split(key)
    new_leaves.append(scale * jax.random.normal(sub, leaf.shape, dtype=leaf.dtype))
  params = jax.tree.unflatten(treedef, new_leaves)
  return nnx.merge(graphdef, params, others)


class Problem:
  """Everything the SCF and the reference energy need for one map."""

  def __init__(self, n_grid=8, identity=False, xc="lda_x", seed=0, scale=0.08, empty=2,
               ncpp=False, dealias="double", vext_box=None):
    self.crystal = crystal = _diamond_crystal()
    A = jnp.asarray(crystal.cell_vectors)
    self.A = A
    self.vol = float(jnp.abs(jnp.linalg.det(A)))
    shape = (n_grid,) * 3
    self.shape = shape
    if identity:
      K = identity_lb_kernels(shape, np.asarray(crystal.cell_vectors), dealias)
    else:
      K = get_lb_kernels(flow=_random_flow(crystal, seed=seed, scale=scale),
                         grid_shape=shape, dealias_method=dealias)
    self.K = K
    self.G_c, self.G_f = build_fft_grids(shape, tuple(K.grid_shape_fine), 3)
    positions = jnp.asarray(crystal.positions)
    charges = jnp.asarray(crystal.charges)
    self.projectors = None
    self.beta_xi = None
    self.v_loc_xi = None
    self.pp = None
    if ncpp:
      from fdpw.ncpp import NormConservingPseudopotential
      from fdpw.ncpp.local import potential_local_reciprocal, evaluate_on_distorted_grid
      from fdpw.ncpp.nloc import potential_nonlocal_psi_reciprocal, evaluate_beta_on_xi_grid

      pp = NormConservingPseudopotential.create(
        positions=np.asarray(crystal.positions), charges=np.asarray(crystal.charges),
        symbols=["C", "C"], pp_dir=str(REPO / "fdpw" / "_vendor" / "data" / "pp" / "oncv_pbe"),
      )
      G_fine_phys = g_vectors(A, K.grid_shape_fine)
      v_loc_g = potential_local_reciprocal(pp, positions, G_fine_phys, self.vol)
      self.v_loc_xi = evaluate_on_distorted_grid(K, v_loc_g, A, G_fine_phys,
                                                 use_nufft=False, grid="fine")
      G_coarse_phys = g_vectors(A, K.grid_shape_coarse)
      self.projectors = potential_nonlocal_psi_reciprocal(
        pp, positions, G_coarse_phys, jnp.zeros((1, 3))
      )
      self.beta_xi = evaluate_beta_on_xi_grid(self.projectors, K, A, G_coarse_phys, grid="coarse")
      charges_nn = jnp.asarray([float(pp.valence_charges[0])] * 2)
      self.pp = pp
      self.num_e = int(sum(pp.valence_charges))
      v_local = self.v_loc_xi
    else:
      r_flat = post_proc_r_grid(A, K.R.reshape(-1, 3))
      v = vext(r_flat, A, positions, charges, G_grid_fine=g_vectors(A, vext_box or K.grid_shape_fine),
               R_grid=None, bandwidth=None, use_nufft=False, a=-1, finite=False)
      v_local = v.reshape(K.grid_shape_fine)
      v_local = v_local - jnp.mean(v_local)
      charges_nn = charges
      self.num_e = int(crystal.num_electron)
    self.v_local = v_local
    bw = get_ewald_bw_analytic(A, eps=1e-8)
    R_nn, G_nn = compute_ewald_grid_alt(A, bw, eps=1e-8)
    self.e_nn = float(nuclear_repulsion_energy_periodic(positions, charges_nn, self.vol, bw, R_nn, G_nn))
    self.n_bands = self.num_e // 2 + empty
    self.occ = waves.occ_gamma(1, self.num_e, num_bands=self.n_bands, spin=0, spin_restricted=True)
    self.kpts_xi = jnp.zeros((1, 3))
    self.freq_mask = make_frequency_mask(shape, mode="cubic") > 0
    self.idx = jnp.where(self.freq_mask.reshape(-1))[0]
    self.n_basis = int(self.idx.shape[0])
    self.xc = xc
    self.ncpp = ncpp

  def energy(self, params, kohn_sham=False, retract=False):
    c_flat = params["c"]["w_re"] + 1.0j * params["c"]["w_im"]
    if retract:
      c_flat = waves.unitary(params["c"], complex=True)
    K = self.K
    c = waves.expand_coefficient(c_flat, self.freq_mask)
    rho = waves.density(K, c, self.occ, metric_weighted=False, truncate_to_coarse=False)
    e_kin = op.kinetic(K, c, self.occ, self.G_c, k=self.kpts_xi)
    if kohn_sham:
      e_h2, V, info = op.hartree(K, rho, V0=params["V"], kohn_sham=True, n_iter=None,
                                 tol=1e-10, maxiter=500, G_grid_fine=self.G_f)
      e_h = e_h2 - jax.lax.stop_gradient(0.5 * e_h2)
    else:
      e_h, V, info = op.hartree(K, rho, V0=params["V"], kohn_sham=False, n_iter=None,
                                tol=1e-10, maxiter=500, G_grid_fine=self.G_f)
    if self.ncpp:
      e_ext = op.ncpp_local(K, rho, self.v_local)
      e_nl = op.ncpp_nonlocal(K, c, self.occ, self.projectors, self.vol, beta_xi=self.beta_xi)
    else:
      e_ext = op.external(K, rho, self.v_local)
      e_nl = 0.0
    e_xc = op.exc_lda(K, rho, functional=self.xc, kohn_sham=False)
    e_tot = e_kin + e_h + e_ext + e_xc + self.e_nn + e_nl
    metrics = {"E_total": e_tot, "E_kin": e_kin, "E_H": e_h, "E_ext": e_ext, "E_xc": e_xc,
               "E_nn": self.e_nn, "E_nl": e_nl, "V_iters": info.V_iters,
               "V_rel_res": info.V_rel_res, "V_res": info.V_res, "V_converged": info.V_converged,
               "rho_norm": jnp.sqrt(jnp.mean(rho ** 2))}
    return jnp.real(e_tot), metrics, V

  def ks_residual(self, params, rho_prev=None, retract=False):
    """AD Kohn-Sham residual, same construction as the task's _ks_residual_impl."""
    c_flat = params["c"]["w_re"] + 1.0j * params["c"]["w_im"]
    if retract:
      c_flat = waves.unitary(params["c"], complex=True)
    p = {"c": {"w_re": jnp.real(c_flat), "w_im": jnp.imag(c_flat)}, "V": params["V"]}

    def _e(c_raw):
      return self.energy({"c": c_raw, "V": p["V"]}, kohn_sham=True, retract=False)[0]

    g = jax.grad(_e)(p["c"])
    HC = (g["w_re"] + 1.0j * g["w_im"])
    occ_safe = jnp.where(self.occ > 1e-8, self.occ, 1.0)
    HC = HC / (2.0 * occ_safe[:, :, None, :])
    return stiefel_ks_residual(c_flat, HC, self.occ), None, None

  def setup(self, **kw):
    return ScfDiisSetup(
      freq_flat_idx=self.idx, grid_shape_coarse=self.shape, occ=self.occ, num_e=self.num_e,
      n_bands=self.n_bands, xc_functional=self.xc, vol=self.vol,
      cell_vectors=np.asarray(self.crystal.cell_vectors), use_ncpp=self.ncpp,
      projectors=self.projectors, kpts_xi=self.kpts_xi, **kw,
    )

  def geom(self):
    return {"K": self.K, "vext_xi": self.v_local, "G_grid_coarse": self.G_c,
            "G_grid_fine": self.G_f, "ncpp_v_loc": self.v_loc_xi, "ncpp_beta_xi": self.beta_xi}

  def random_block(self, ncols, seed=1):
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    X = (jax.random.normal(k1, (self.n_basis, ncols)) + 1.0j * jax.random.normal(k2, (self.n_basis, ncols)))
    return X.astype(jnp.complex128)

  def params_from_block(self, X, V=None):
    if V is None:
      V = jnp.zeros(self.K.grid_shape_fine, dtype=jnp.float64)
    X = X[None] if X.ndim == 2 else X
    return {"c": {"w_re": jnp.real(X)[None], "w_im": jnp.imag(X)[None]}, "V": V}


def _veff_of_block(prob, X):
  """V_eff for the density of an orthonormal block X (occupations of the problem)."""
  kern = make_scf_diis_kernels(prob.setup())
  rho, _ = kern.density_kernel(prob.K, X, jnp.zeros(prob.K.grid_shape_fine))
  V_eff, V_H, _ = kern.veff_kernel(prob.K, rho, jnp.zeros_like(rho), prob.v_local, prob.G_f)
  return kern, rho, V_eff, V_H


def test_map_is_not_identity():
  prob = Problem(n_grid=8)
  s = np.asarray(prob.K.s)
  assert s.min() < 0.9 and s.max() > 1.1, f"the test map should be clearly distorted: s in [{s.min():.3f}, {s.max():.3f}]"
  assert np.max(np.abs(np.asarray(prob.K.Aprime))) > 1e-3


def test_h_apply_hermitian_kinetic_and_lobpcg_vs_dense():
  prob = Problem(n_grid=8)
  X0 = jnp.linalg.qr(prob.random_block(prob.n_bands))[0]
  kern, rho, V_eff, V_H = _veff_of_block(prob, X0)
  h = kern.h_apply_factory(prob.K, prob.G_c, V_eff, None)
  X = prob.random_block(3, seed=2)
  Y = prob.random_block(3, seed=3)
  HX, HY = h(X), h(Y)
  lhs = jnp.sum(jnp.conj(X) * HY)
  rhs = jnp.sum(jnp.conj(HX) * Y)
  scale = float(jnp.linalg.norm(HX) * jnp.linalg.norm(Y))
  assert abs(complex(lhs - rhs)) < 1e-10 * scale, "H is not Hermitian"
  h_kin = kern.h_apply_factory(prob.K, prob.G_c, V_eff, None, local=False, nonloc=False)
  Xo = jnp.linalg.qr(X)[0]
  e_op = float(op.kinetic(prob.K, kern.extras["expand"](Xo), jnp.ones((1, 1, 3)), prob.G_c,
                          k=jnp.zeros((1, 3))))
  e_mv = float(jnp.real(jnp.sum(jnp.conj(Xo) * h_kin(Xo))))
  assert abs(e_op - e_mv) < 1e-9 * abs(e_op), (e_op, e_mv)
  h_loc = kern.h_apply_factory(prob.K, prob.G_c, V_eff, None, kinetic=False, nonloc=False)
  rho1 = waves.density(prob.K, kern.extras["expand"](Xo), jnp.ones((1, 1, 3)))
  e_loc = float(op.external(prob.K, rho1, V_eff))
  e_loc_mv = float(jnp.real(jnp.sum(jnp.conj(Xo) * h_loc(Xo))))
  assert abs(e_loc - e_loc_mv) < 1e-9 * max(1.0, abs(e_loc)), (e_loc, e_loc_mv)
  n = prob.n_basis
  H = np.asarray(h(jnp.eye(n, dtype=jnp.complex128)))
  assert np.linalg.norm(H - H.conj().T) < 1e-9 * np.linalg.norm(H)
  ev_dense = np.linalg.eigvalsh(H)
  T_diag = kern.t_diag_kernel(prob.K, prob.G_c)
  eig, Xl = kern.diag_kernel(prob.K, prob.G_c, T_diag, V_eff, None, X0, n_iter=40)
  eig, Xl = kern.diag_kernel(prob.K, prob.G_c, T_diag, V_eff, None, Xl, n_iter=40)
  eig = np.asarray(eig)
  n_occ = prob.num_e // 2
  err = np.max(np.abs(eig[:n_occ] - ev_dense[:n_occ]))
  assert err < 1e-6, f"LOBPCG occupied eigenvalues off by {err:.2e}: {eig[:n_occ]} vs {ev_dense[:n_occ]}"


def test_nonlocal_block_vs_hamiltonian_nonlocal():
  from fdpw.ncpp.nloc import energy_nonlocal, hamiltonian_nonlocal

  prob = Problem(n_grid=8, ncpp=True)
  kern = make_scf_diis_kernels(prob.setup())
  V_zero = jnp.zeros(prob.K.grid_shape_fine)
  h_nl = kern.h_apply_factory(prob.K, prob.G_c, V_zero, prob.beta_xi, kinetic=False, local=False)
  X = jnp.linalg.qr(prob.random_block(prob.n_bands, seed=5))[0]
  HX = h_nl(X)
  h_block = np.asarray(jnp.conj(X).T @ HX)
  c_grid = kern.extras["expand"](X)
  h_ref = np.asarray(hamiltonian_nonlocal(c_grid, prob.projectors, prob.vol, K=prob.K,
                                          beta_xi=prob.beta_xi))[0, 0]
  scale = max(np.abs(h_ref).max(), 1e-12)
  assert np.abs(h_block - h_ref).max() < 1e-9 * scale, np.abs(h_block - h_ref).max()
  e_ref = float(energy_nonlocal(c_grid, prob.occ, prob.projectors, prob.vol, K=prob.K,
                                beta_xi=prob.beta_xi))
  e_mv = float(jnp.real(jnp.sum(prob.occ[0, 0][None, :] * jnp.conj(X) * HX)))
  assert abs(e_ref - e_mv) < 1e-9 * max(1.0, abs(e_ref)), (e_ref, e_mv)


def test_qr_phase_invariance():
  prob = Problem(n_grid=8)
  X = jnp.linalg.qr(prob.random_block(prob.n_bands, seed=7))[0]
  V0 = jnp.zeros(prob.K.grid_shape_fine)
  e0 = float(prob.energy(prob.params_from_block(X, V0))[0])
  phases = jnp.exp(1.0j * jax.random.uniform(jax.random.PRNGKey(3), (prob.n_bands,), maxval=2 * np.pi))
  e1 = float(prob.energy(prob.params_from_block(X * phases[None, :], V0))[0])
  e2 = float(prob.energy(prob.params_from_block(X, V0), retract=True)[0])
  assert abs(e1 - e0) < 1e-10 * abs(e0)
  assert abs(e2 - e0) < 1e-10 * abs(e0)
  Q = waves.unitary(prob.params_from_block(X)["c"], complex=True)[0, 0]
  ov = np.asarray(jnp.conj(X).T @ Q)
  assert np.allclose(np.abs(np.diag(ov)), 1.0, atol=1e-10)
  assert np.abs(ov - np.diag(np.diag(ov))).max() < 1e-10


def _run_diis(prob, X0=None, final=True, **kw):
  setup = prob.setup(**kw)
  kern = make_scf_diis_kernels(setup)
  if X0 is None:
    X0 = jnp.linalg.qr(prob.random_block(prob.n_bands, seed=11))[0]
  params0 = prob.params_from_block(X0)
  return run_scf_diis_inner(kern, prob.geom(), params0, prob.energy, final=final,
                            residual_fn=prob.ks_residual, log=lambda *a, **k: None)


def test_scf_converges_at_distorted_map_and_matches_direct_minimization():
  import optax

  prob = Problem(n_grid=8)
  params, metrics, info = _run_diis(prob, max_iter=60, final_energy_tol=1e-9,
                                    final_density_tol=1e-7)
  assert info["converged"], info["history"]
  assert info["n_iter"] <= 40
  assert metrics["ks_res"] < 1e-5, metrics["ks_res"]
  E_diis = metrics["E_total"]
  E_retract = float(prob.energy(params, retract=True)[0])
  assert abs(E_retract - E_diis) < 1e-9 * abs(E_diis)
  X0 = jnp.linalg.qr(prob.random_block(prob.n_bands, seed=11))[0]
  p = {"c": {"w_re": jnp.real(X0)[None, None] + 0.0, "w_im": jnp.imag(X0)[None, None] + 0.0},
       "V": jnp.zeros(prob.K.grid_shape_fine)}

  def obj(pp):
    loss, m, V = prob.energy(pp, kohn_sham=True, retract=True)
    return loss, V

  vg = jax.jit(jax.value_and_grad(obj, has_aux=True))
  for lr, n in ((1e-2, 800), (2e-3, 800), (5e-4, 400)):
    opt = optax.adam(lr)
    st = opt.init(p["c"])
    for _ in range(n):
      (loss, V), g = vg(p)
      upd, st = opt.update(g["c"], st, p["c"])
      p = {"c": optax.apply_updates(p["c"], upd), "V": V}
  E_direct = float(prob.energy(p, retract=True)[0])
  assert E_diis <= E_direct + 1e-6, (E_diis, E_direct)
  assert abs(E_diis - E_direct) < 2e-4, (E_diis, E_direct)


def test_loop_energy_is_second_order_in_the_hartree_potential():
  """harris_envelope_kernel at a potential V is the energy of the orbitals minus the field energy
  of V - V_H[rho]: exact at V_H, below it and quadratic around it."""
  prob = Problem(n_grid=8)
  kern = make_scf_diis_kernels(prob.setup())
  X = jnp.linalg.qr(prob.random_block(prob.n_bands))[0]
  E_full, _, V_H = prob.energy(prob.params_from_block(X))
  rho, _ = kern.density_kernel(prob.K, X, jnp.zeros(prob.K.grid_shape_fine))
  V_xc = op.vxc_on_grid(prob.K, rho, functional=prob.xc)
  noise = jnp.asarray(np.random.default_rng(5).normal(size=rho.shape))
  noise = 0.05 * (noise - jnp.mean(noise))

  def loop_energy(V):
    h = kern.h_apply_factory(prob.K, prob.G_c, prob.v_local + V + V_xc, None)
    eig = jnp.real(jnp.sum(jnp.conj(X) * h(X), axis=0))[None]
    return float(kern.extras["harris_envelope_kernel"](
      prob.K, eig, rho, V, V_xc, prob.G_f)) + prob.e_nn - float(E_full)

  assert abs(loop_energy(V_H)) < 1e-9 * abs(float(E_full))
  d1, d2 = loop_energy(V_H + noise), loop_energy(V_H + 0.5 * noise)
  assert d1 < -1e-4 and abs(d1 / d2 - 4.0) < 1e-3, (d1, d2)


@pytest.mark.parametrize("mode", [
  {"hartree_scf": "residual"}, {"hartree_scf": "fixed", "hartree_scf_iters": 8},
  {"hartree_scf": "fixed", "hartree_scf_iters": 1},
])
def test_loose_hartree_solves_give_the_same_scf(mode, monkeypatch):
  monkeypatch.setattr("fdpw.poisson._poisson_project_precond", True)
  prob = Problem(n_grid=8)
  kw = dict(max_iter=80, final_energy_tol=1e-9, final_density_tol=1e-7, poisson_tol=1e-10,
            poisson_maxiter=500)
  _, m0, i0 = _run_diis(prob, **kw)
  _, m1, i1 = _run_diis(prob, **kw, **mode)
  assert i0["converged"] and i1["converged"], i1["history"]
  assert i0["hartree_verifications"] == 0 and i1["hartree_verifications"] >= 1
  assert abs(m1["E_total"] - m0["E_total"]) < 5e-9, (m1["E_total"], m0["E_total"])
  assert m1["ks_res"] < 1e-5 and m1["V_rel_res"] < 1e-9
  if mode.get("hartree_scf_iters") != 1:
    assert i1["n_iter"] <= i0["n_iter"] + 3, (i1["n_iter"], i0["n_iter"])
    assert sum(i1["history"]["V_iters"]) < 0.7 * sum(i0["history"]["V_iters"])


@pytest.mark.parametrize("coarse", [("triple",), ("double", "triple")])
def test_coarse_density_grid_first_gives_the_same_scf(coarse, monkeypatch):
  """dft.solver.scf_coarse_dealias: the last SCF starts from the coarse stage's orbitals and ends
  at the energy of the plain one."""
  from fdpw._vendor import fdpw_scf_inner as SI
  from fdpw.vext_recipe import vext_band_crop

  monkeypatch.setattr("fdpw.poisson._poisson_project_precond", True)
  kw = dict(max_iter=80, final_energy_tol=1e-9, final_density_tol=1e-7, poisson_tol=1e-10,
            poisson_maxiter=500)
  box = (16, 16, 16)
  prob = Problem(n_grid=8, dealias="quintuple", vext_box=box)
  fine = tuple(prob.K.grid_shape_fine)
  prob.v_local = vext_band_crop(prob.v_local, fine, fine, prob.shape)
  kw["e_nn"] = prob.e_nn
  _, m0, i0 = _run_diis(prob, **kw)

  calls, inner = [], SI.run_scf_diis_inner

  def spy(kernels, geom, params_init, *a, **k):
    out = inner(kernels, geom, params_init, *a, **k)
    calls.append((params_init["c"], out[0]["c"], tuple(geom["K"].grid_shape_fine)))
    return out

  monkeypatch.setattr(SI, "run_scf_diis_inner", spy)

  def build(level):
    p = Problem(n_grid=8, dealias=level, vext_box=box)
    p.v_local = vext_band_crop(prob.v_local, fine, tuple(p.K.grid_shape_fine), prob.shape)
    return make_scf_diis_kernels(p.setup(**kw)), p.geom()

  X0 = jnp.linalg.qr(prob.random_block(prob.n_bands, seed=11))[0]
  _, m1, i1 = run_scf_diis_coarse_first(
    [(lvl, lambda lvl=lvl: build(lvl)) for lvl in coarse], make_scf_diis_kernels(prob.setup(**kw)),
    prob.geom(), prob.params_from_block(X0), prob.energy, coarse_energy_tol=1e-9,
    coarse_density_tol=1e-7, final=True, residual_fn=prob.ks_residual, log=lambda *a, **k: None)
  assert i0["converged"] and i1["converged"] and all(r["converged"] for r in i1["coarse"])
  assert [c[2] for c in calls] == [tuple({"double": 16, "triple": 24}[x] for _ in range(3)) for x in coarse] + [fine]
  for (_, c_out, _), (c_in, _, _) in zip(calls, calls[1:]):
    assert np.array_equal(c_out["w_re"], c_in["w_re"]) and np.array_equal(c_out["w_im"], c_in["w_im"])
  dE = [r["E"] - m0["E_total"] for r in i1["coarse"]]
  print("steps", i0["n_iter"], [r["n_iter"] for r in i1["coarse"]], i1["n_iter"], "coarse - fine (Ha)", dE,
        "difference (Ha)", m1["E_total"] - m0["E_total"])
  assert abs(m1["E_total"] - m0["E_total"]) < 1e-8, (m1["E_total"], m0["E_total"])
  assert abs(dE[-1]) > 1e-8
  assert m1["ks_res"] < 1e-5 and i1["n_iter"] < i0["n_iter"], (i1["n_iter"], i0["n_iter"])


def test_inner_mode_warm_start_is_fast():
  """A second call from the converged state must converge in very few iterations."""
  prob = Problem(n_grid=8)
  params, metrics, info = _run_diis(prob, max_iter=60, final_energy_tol=1e-9,
                                    final_density_tol=1e-7)
  kern = make_scf_diis_kernels(prob.setup())
  params2, metrics2, info2 = run_scf_diis_inner(
    kern, prob.geom(), params, prob.energy, final=False, residual_fn=prob.ks_residual,
    log=lambda *a, **k: None,
  )
  assert info2["converged"] and info2["n_iter"] <= 3, info2["history"]
  assert abs(metrics2["E_total"] - metrics["E_total"]) < 1e-7
