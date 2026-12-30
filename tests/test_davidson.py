"""Unit checks for the block-Davidson band eigensolver, tiny grids, CPU.

  JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m pytest tests/test_davidson.py -x -q

``fdpw._vendor.davidson.block_davidson`` against a DENSE ``jnp.linalg.eigh`` of the
same matrix-free operator, built column by column by feeding the identity through
the operator:

  1. generic dense Hermitian matrix -- algorithmic sanity, warm and cold start.
  2. FDPW H(k) at IDENTITY flow, k = 0 and k != 0, both H backends
     ("matvec" = fdpw._vendor.pw_scf_diis pieces, "ad" = gradient of the task's own
     linearized trace energy).
  3. FDPW H(k) at a RANDOM NON-IDENTITY DeepInvariantPotentialFlow map, k != 0
     (the map is asserted to be genuinely distorted).
  4. Hermiticity of both matrix-free operators, orthonormality of the Ritz
     vectors, and that the optional residual threshold bounds ||H x - e x||.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

import fdpw
from fdpw import waves
from fdpw.crystal import Crystal
from fdpw.grids import (
  build_fft_grids, g_vectors, make_frequency_mask, post_proc_r_grid,
)
from fdpw.laplace_beltrami import get_lb_kernels, identity_lb_kernels
from fdpw.potential import vext
from fdpw._vendor.davidson import block_davidson
from tasks.fdpw.band_structure import (
  _make_band_h_apply, _make_band_h_diag,
)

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
  return nnx.merge(graphdef, jax.tree.unflatten(treedef, new_leaves), others)


class BandProblem:
  """One tiny FDPW band problem: a map, a frozen V_eff, and the active PW basis."""

  def __init__(self, n_grid=8, identity=True, seed=0, scale=0.08):
    self.crystal = crystal = _diamond_crystal()
    A = jnp.asarray(crystal.cell_vectors)
    self.A = A
    self.vol = float(jnp.abs(jnp.linalg.det(A)))
    shape = (n_grid,) * 3
    self.shape = shape
    self.identity = identity
    if identity:
      K = identity_lb_kernels(shape, np.asarray(crystal.cell_vectors), "double")
    else:
      K = get_lb_kernels(flow=_random_flow(crystal, seed=seed, scale=scale),
                         grid_shape=shape, dealias_method="double")
    self.K = K
    self.G_c, self.G_f = build_fft_grids(shape, tuple(K.grid_shape_fine), 3)
    positions = jnp.asarray(crystal.positions)
    charges = jnp.asarray(crystal.charges)
    r_flat = post_proc_r_grid(A, K.R.reshape(-1, 3))
    v = vext(r_flat, A, positions, charges, G_grid_fine=g_vectors(A, K.grid_shape_fine),
             R_grid=None, bandwidth=None, use_nufft=False, a=-1, finite=False)
    v = v.reshape(K.grid_shape_fine)
    self.V_eff = jnp.real(v) - jnp.mean(jnp.real(v))
    self.freq_mask = make_frequency_mask(shape, mode="cubic") > 0
    self.idx = jnp.asarray(np.flatnonzero(np.asarray(self.freq_mask).ravel()))
    self.n_basis = int(self.idx.shape[0])

  def h_apply(self, backend, dealiased=None, spin_axis=False):
    if dealiased is None:
      dealiased = not self.identity
    v = self.V_eff[None] if spin_axis else self.V_eff
    return _make_band_h_apply(
      self.K, self.G_c, self.idx, self.shape, v,
      backend=backend, dealiased=dealiased, with_ncpp=False, vol=self.vol,
    )

  def h_diag(self, kvec):
    return _make_band_h_diag(self.K, self.G_c, self.idx, self.V_eff)(kvec)

  def dense(self, h_apply, kvec, chunk=64):
    """Materialize H(k) by pushing the identity through the matrix-free operator."""
    cols = []
    eye = jnp.eye(self.n_basis, dtype=jnp.complex128)
    for start in range(0, self.n_basis, chunk):
      cols.append(np.asarray(h_apply(eye[:, start:start + chunk], kvec, None, None)))
    return np.concatenate(cols, axis=1)


def test_dense_hermitian_cold_and_warm_start():
  rng = np.random.default_rng(0)
  n, nvec = 240, 8
  A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  A = 0.5 * (A + A.conj().T) + np.diag(np.arange(n) * 2.0)
  Aj = jnp.asarray(A)
  ref = np.linalg.eigvalsh(A)[:nvec]
  h_diag = jnp.real(jnp.diag(Aj))
  X0 = jnp.asarray(rng.normal(size=(n, nvec)) + 1j * rng.normal(size=(n, nvec)))

  evals, evecs, n_iter, n_hpsi, conv = block_davidson(
    lambda X: Aj @ X, X0, h_diag, ethr=1e-8, resid_tol=1e-7, max_iter=300,
  )
  assert bool(np.all(conv)), "cold start did not converge"
  np.testing.assert_allclose(np.asarray(evals), ref, atol=1e-8)
  V = np.asarray(evecs)
  resid = np.linalg.norm(A @ V - V * np.asarray(evals)[None, :], axis=0)
  assert resid.max() < 1e-7
  np.testing.assert_allclose(V.conj().T @ V, np.eye(nvec), atol=1e-10)
  assert n_hpsi < 40 * nvec

  _, _, n_iter_w, n_hpsi_w, conv_w = block_davidson(
    lambda X: Aj @ X, evecs, h_diag, ethr=1e-8, resid_tol=1e-7, max_iter=300,
  )
  assert bool(np.all(conv_w))
  assert n_hpsi_w < n_hpsi and n_iter_w < n_iter


def test_ndim_controls_the_reduced_basis_and_all_give_the_same_spectrum():
  rng = np.random.default_rng(1)
  n, nvec = 200, 6
  A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  A = 0.5 * (A + A.conj().T) + np.diag(np.arange(n) * 3.0)
  Aj = jnp.asarray(A)
  ref = np.linalg.eigvalsh(A)[:nvec]
  X0 = jnp.asarray(rng.normal(size=(n, nvec)) + 1j * rng.normal(size=(n, nvec)))
  hits = {}
  for ndim in (2, 3, 4):
    evals, _, _, n_hpsi, conv = block_davidson(
      lambda X: Aj @ X, X0, jnp.real(jnp.diag(Aj)), ethr=1e-9, resid_tol=1e-7,
      max_iter=300, ndim=ndim,
    )
    assert bool(np.all(conv))
    np.testing.assert_allclose(np.asarray(evals), ref, atol=1e-8)
    hits[ndim] = n_hpsi
  assert hits[4] <= hits[2]


def test_linearly_dependent_start_is_handled():
  """A rank-deficient trial block must not break the expansion."""
  rng = np.random.default_rng(2)
  n, nvec = 120, 5
  A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  A = 0.5 * (A + A.conj().T) + np.diag(np.arange(n) * 2.0)
  Aj = jnp.asarray(A)
  X0 = np.asarray(rng.normal(size=(n, nvec)) + 1j * rng.normal(size=(n, nvec)))
  X0[:, 3] = X0[:, 1]
  evals, _, _, _, conv = block_davidson(
    lambda X: Aj @ X, jnp.asarray(X0), jnp.real(jnp.diag(Aj)),
    ethr=1e-9, resid_tol=1e-7, max_iter=300,
  )
  assert bool(np.all(conv))
  np.testing.assert_allclose(
    np.asarray(evals), np.linalg.eigvalsh(A)[:nvec], atol=1e-8
  )


K_GAMMA = jnp.zeros((1, 3))
K_OFF = jnp.asarray([[0.31, -0.17, 0.42]])


@pytest.fixture(scope="module")
def prob_identity():
  return BandProblem(n_grid=8, identity=True)


@pytest.fixture(scope="module")
def prob_flow():
  return BandProblem(n_grid=8, identity=False, seed=3, scale=0.08)


def test_flow_fixture_is_not_identity(prob_flow):
  """Guard: the 'non-identity' checks must actually run on a distorted map."""
  g_inv = np.asarray(prob_flow.K.g_inv_coarse)
  spread = np.max(np.abs(g_inv - g_inv.mean(axis=(0, 1, 2), keepdims=True)))
  ref = np.max(np.abs(g_inv))
  assert spread / ref > 1e-3, f"map is (nearly) identity: g_inv spread {spread / ref:.2e}"
  jac = np.asarray(jnp.exp(prob_flow.K.m) * prob_flow.K.s)
  assert jac.max() / jac.min() > 1.05, "Jacobian is (nearly) uniform"


def _check_against_dense(H, ref, h_apply, kvec, h_diag, n_basis, *, nvec=8, buffers=4, seed=7):
  """Solve nvec + buffers roots, compare the reported nvec against dense eigh.

  The criterion is the eigenvalue *difference* between two consecutive
  estimates of the same root; that is what `conv` reports and what is asserted
  here.  A residual bound is asserted separately, and only for roots that are
  actually separated from their neighbour: a root sitting inside a degenerate
  cluster that the solved block cuts through has no invariant subspace to
  converge to, so its residual cannot go to zero (this is exactly why such
  band runs always carry buffer bands).
  """
  n_solve = nvec + buffers
  rng = np.random.default_rng(seed)
  X0 = jnp.asarray(rng.normal(size=(n_basis, n_solve))
                   + 1j * rng.normal(size=(n_basis, n_solve)))
  evals, evecs, n_iter, n_hpsi, conv = block_davidson(
    lambda X: h_apply(X, kvec, None, None), X0, h_diag,
    ethr=1e-11, max_iter=200, n_occ=nvec, empty_ethr=1e-6,
  )
  assert bool(np.all(conv[:nvec])), f"reported roots not converged: {conv}"
  ev = np.asarray(evals)
  np.testing.assert_allclose(ev[:nvec], ref[:nvec], atol=1e-8)
  V = np.asarray(evecs)
  np.testing.assert_allclose(V.conj().T @ V, np.eye(n_solve), atol=1e-9)
  resid = np.linalg.norm(H @ V - V * ev[None, :], axis=0)
  gaps = ref[1:n_solve + 1] - ref[:n_solve]
  isolated = gaps > 1e-3
  assert int(isolated[:nvec].sum()) >= 1, "no isolated root to check the residual on"
  assert resid[:nvec][isolated[:nvec]].max() < 1e-5, (
    f"residuals {resid[:nvec][isolated[:nvec]]}"
  )
  return ev, V, n_iter, n_hpsi


@pytest.mark.parametrize("backend", ["matvec", "ad"])
@pytest.mark.parametrize("kname", ["gamma", "offk"])
def test_identity_flow_davidson_matches_dense_eigh(prob_identity, backend, kname):
  kvec = K_GAMMA if kname == "gamma" else K_OFF
  h_apply = prob_identity.h_apply(backend, dealiased=False)
  H = prob_identity.dense(h_apply, kvec)
  assert np.max(np.abs(H - H.conj().T)) < 1e-10, "matrix-free H is not Hermitian"
  ref = np.linalg.eigvalsh(0.5 * (H + H.conj().T))

  _check_against_dense(H, ref, h_apply, kvec, prob_identity.h_diag(kvec),
                       prob_identity.n_basis, seed=7)


def test_identity_flow_two_backends_agree(prob_identity):
  """"matvec" and "ad" must be the same operator at identity flow."""
  H_mv = prob_identity.dense(prob_identity.h_apply("matvec", dealiased=False), K_OFF)
  H_ad = prob_identity.dense(prob_identity.h_apply("ad", dealiased=False), K_OFF)
  e_mv = np.linalg.eigvalsh(0.5 * (H_mv + H_mv.conj().T))[:12]
  e_ad = np.linalg.eigvalsh(0.5 * (H_ad + H_ad.conj().T))[:12]
  np.testing.assert_allclose(e_mv, e_ad, atol=1e-8)


@pytest.mark.parametrize("backend,dealiased", [("ad", True), ("ad", False), ("matvec", False)])
@pytest.mark.parametrize("kname", ["gamma", "offk"])
def test_distorted_flow_davidson_matches_dense_eigh(prob_flow, backend, dealiased, kname):
  kvec = K_GAMMA if kname == "gamma" else K_OFF
  h_apply = prob_flow.h_apply(backend, dealiased=dealiased)
  H = prob_flow.dense(h_apply, kvec)
  assert np.max(np.abs(H - H.conj().T)) < 1e-9, "matrix-free H is not Hermitian"
  ref = np.linalg.eigvalsh(0.5 * (H + H.conj().T))

  _check_against_dense(H, ref, h_apply, kvec, prob_flow.h_diag(kvec),
                       prob_flow.n_basis, seed=11)


def test_warm_start_across_k_is_cheaper_than_cold(prob_flow):
  """The band march's actual pattern: solve at k, reuse the block at k + dk."""
  h_apply = prob_flow.h_apply("ad")
  nvec = 12
  k1 = jnp.asarray([[0.10, 0.05, -0.03]])
  k2 = jnp.asarray([[0.12, 0.06, -0.02]])
  rng = np.random.default_rng(13)
  X0 = jnp.asarray(
    rng.normal(size=(prob_flow.n_basis, nvec))
    + 1j * rng.normal(size=(prob_flow.n_basis, nvec))
  )
  kw = dict(ethr=1e-11, max_iter=200, n_occ=8, empty_ethr=1e-6)
  _, V1, _, n_cold, c1 = block_davidson(
    lambda X: h_apply(X, k1, None, None), X0, prob_flow.h_diag(k1), **kw)
  assert bool(np.all(c1[:8]))
  e2w, _, _, n_warm, c2w = block_davidson(
    lambda X: h_apply(X, k2, None, None), V1, prob_flow.h_diag(k2), **kw)
  e2c, _, _, n_cold2, c2c = block_davidson(
    lambda X: h_apply(X, k2, None, None), X0, prob_flow.h_diag(k2), **kw)
  assert bool(np.all(c2w[:8])) and bool(np.all(c2c[:8]))
  np.testing.assert_allclose(np.asarray(e2w)[:8], np.asarray(e2c)[:8], atol=1e-8)
  assert n_warm < n_cold2, f"warm start not cheaper: {n_warm} vs {n_cold2} H applications"


@pytest.mark.parametrize("which", ["identity", "flow"])
def test_resid_tol_drives_residuals_down(prob_identity, prob_flow, which):
  """The optional residual threshold actually bounds ||H x - e x||.

  Run at a generic low-symmetry k so no degeneracy straddles the reported
  block boundary.
  """
  prob = prob_identity if which == "identity" else prob_flow
  h_apply = prob.h_apply("ad")
  nvec, buffers = 8, 4
  rng = np.random.default_rng(23)
  X0 = jnp.asarray(rng.normal(size=(prob.n_basis, nvec + buffers))
                   + 1j * rng.normal(size=(prob.n_basis, nvec + buffers)))
  evals, evecs, _, _, conv = block_davidson(
    lambda X: h_apply(X, K_OFF, None, None), X0, prob.h_diag(K_OFF),
    ethr=1e-11, resid_tol=1e-8, max_iter=300, n_occ=nvec, empty_ethr=1e-6,
  )
  assert bool(np.all(conv[:nvec])), f"conv={conv}"
  H = prob.dense(h_apply, K_OFF)
  V = np.asarray(evecs)
  resid = np.linalg.norm(H @ V - V * np.asarray(evals)[None, :], axis=0)
  assert resid[:nvec].max() < 1e-8, f"residuals {resid[:nvec]}"


@pytest.mark.parametrize("backend", ["matvec", "ad"])
def test_v_eff_with_leading_spin_axis_is_accepted(prob_identity, backend):
  """Regression: the task's V_eff is (1, *fine_grid), not (*fine_grid).

  _make_h_pot_matvec broadcasts V_eff[None, None, None] against a
  (1, 1, n_cols, *fine) block, so an extra leading axis silently shifted the FFT
  axes and blew up with a reshape error at the first k-point.
  """
  h3 = prob_identity.h_apply(backend, dealiased=False, spin_axis=False)
  h4 = prob_identity.h_apply(backend, dealiased=False, spin_axis=True)
  X = jnp.asarray(np.random.default_rng(5).normal(size=(prob_identity.n_basis, 4))
                  + 1j * np.random.default_rng(6).normal(size=(prob_identity.n_basis, 4)))
  np.testing.assert_allclose(
    np.asarray(h4(X, K_OFF, None, None)), np.asarray(h3(X, K_OFF, None, None)), atol=1e-12
  )
  hd3 = np.asarray(_make_band_h_diag(prob_identity.K, prob_identity.G_c,
                                     prob_identity.idx, prob_identity.V_eff)(K_OFF))
  hd4 = np.asarray(_make_band_h_diag(prob_identity.K, prob_identity.G_c,
                                     prob_identity.idx, prob_identity.V_eff[None])(K_OFF))
  np.testing.assert_allclose(hd4, hd3, atol=1e-12)


def test_h_diag_is_the_kinetic_diagonal_plus_the_average_potential(prob_identity):
  """At identity flow h_diag must be 1/2 |G+k|^2 + <V_eff>."""
  from fdpw._vendor.pw_scf_diis import _build_t_diag

  kvec = K_OFF
  h_apply = prob_identity.h_apply("matvec", dealiased=False)
  H = prob_identity.dense(h_apply, kvec)
  t_diag = np.asarray(jnp.real(_build_t_diag(prob_identity.K, prob_identity.G_c,
                                             prob_identity.idx, kvec)))
  v0 = float(np.mean(np.asarray(prob_identity.V_eff)))
  hd = np.asarray(prob_identity.h_diag(kvec))
  np.testing.assert_allclose(hd, t_diag + v0, atol=1e-10)
  np.testing.assert_allclose(np.real(np.diag(H)), hd, atol=1e-8)


def test_solver_returns_ascending_eigenvalues_and_counts(prob_identity):
  h_apply = prob_identity.h_apply("matvec", dealiased=False)
  nvec = 6
  rng = np.random.default_rng(17)
  X0 = jnp.asarray(
    rng.normal(size=(prob_identity.n_basis, nvec))
    + 1j * rng.normal(size=(prob_identity.n_basis, nvec))
  )
  evals, evecs, n_iter, n_hpsi, conv = block_davidson(
    lambda X: h_apply(X, K_GAMMA, None, None), X0, prob_identity.h_diag(K_GAMMA),
    ethr=1e-10, max_iter=200,
  )
  ev = np.asarray(evals)
  assert np.all(np.diff(ev) >= -1e-12), "eigenvalues are not ascending"
  assert evecs.shape == (prob_identity.n_basis, nvec)
  assert conv.shape == (nvec,)
  assert n_iter >= 1 and n_hpsi >= nvec


def test_block_davidson_recovers_from_nonfinite_primary_eigh_gt_32(monkeypatch):
  """Simulate cuSOLVER syevd returning NaN for n > 32 in block_davidson.

  Verifies _safe_eigh_davidson recovers exact eigenpairs via GPU Jacobi / CPU
  LAPACK without poisoning convergence, while still raising FloatingPointError
  on a genuinely non-finite reduced Hamiltonian.
  """
  import fdpw._vendor.davidson as dav_mod

  rng = np.random.default_rng(31)
  n, nvec = 180, 12
  A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  A = 0.5 * (A + A.conj().T) + np.diag(np.arange(n) * 2.0)
  Aj = jnp.asarray(A, dtype=jnp.complex128)
  ref = np.linalg.eigvalsh(A)[:nvec]
  X0 = jnp.asarray(rng.normal(size=(n, nvec)) + 1j * rng.normal(size=(n, nvec)))

  orig_primary = dav_mod._primary_eigh
  injected = [0]

  def flaky_primary(mat):
    if int(mat.shape[-1]) > 32:
      injected[0] += 1
      return (
        jnp.full((mat.shape[-1],), jnp.nan, dtype=mat.real.dtype),
        jnp.full_like(mat, jnp.nan),
      )
    return orig_primary(mat)

  monkeypatch.setattr(dav_mod, "_primary_eigh", flaky_primary)
  evals, evecs, _, _, conv = block_davidson(
    lambda X: Aj @ X, X0, jnp.real(jnp.diag(Aj)),
    ethr=1e-9, resid_tol=1e-7, max_iter=200, ndim=4,
  )
  assert injected[0] > 0, "expected reduced subspace to exceed 32"
  assert bool(np.all(conv))
  np.testing.assert_allclose(np.asarray(evals), ref, atol=1e-8)
  V = np.asarray(evecs)
  np.testing.assert_allclose(V.conj().T @ V, np.eye(nvec), atol=1e-10)

  bad_hc = jnp.full((40, 40), jnp.nan, dtype=jnp.complex128)
  with pytest.raises(FloatingPointError):
    dav_mod._safe_eigh_davidson(bad_hc)
