"""Self-consistent density for a fixed periodic map.

The spin-restricted solver builds the local potential once per iteration,
updates the orbitals at each k point with LOBPCG and mixes the resulting
density using DIIS. The occupations include the Brillouin-zone weights.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from fdpw import operators as op
from fdpw import waves
from fdpw.poisson import solve_poisson
from fdpw.waves import expand_coefficient_idx
from fdpw._vendor.compact_h import CompactH
from fdpw._vendor.pw_scf_diis import (
  _build_t_diag,
  density_diis_init,
  density_diis_update,
  make_kerker_precond,
)
from fdpw._vendor.lobpcg import lobpcg, lobpcg_adaptive, make_diag_precond


@dataclass
class ScfDiisSetup:
  """Static description of one SCF problem (independent of the map).

  ``occ`` carries the k axis and the Brillouin-zone weights: for an IBZ mesh the
  task builds occ = occupation.uniform(nk, ...) * (w * nk), so sum(occ) = N_e and
  the density contraction rho = sum_{k,n} occ_{kn} |psi_{kn}|^2 already IS
  sum_k w_k sum_n f_n |psi_nk|^2.  Nothing in this module rescales by nk.
  """

  freq_flat_idx: Any
  grid_shape_coarse: tuple[int, ...]
  occ: Any
  num_e: int
  n_bands: int
  kpts_xi: Any = None
  xc_functional: str = "lda_x"
  vol: float = 1.0
  cell_vectors: Any = None
  use_ncpp: bool = False
  projectors: Any = None
  max_iter: int = 60
  inner_max_iter: int = 30
  density_tol: float = 1e-4
  energy_tol: float = 1e-5
  final_density_tol: float = 1e-5
  final_energy_tol: float = 1e-7
  diis_history: int = 8
  mixing_beta: float = 0.5
  kerker: bool = False
  lobpcg_iters_first: int = 20
  lobpcg_iters: int = 8
  lobpcg_method: str = "lobpcg3"
  lobpcg_rtol: float = 0.0
  single_poisson: bool = True
  e_nn: float = 0.0
  poisson_tol: float = 1e-8
  poisson_maxiter: int = 200
  hartree_scf: str = "full"
  hartree_scf_eta: float = 0.1
  hartree_scf_iters: int = 10
  tpa_shift: float = 1.0
  precond: str = "tpa"
  precond_shift: float = 1.0
  precond_cg: int = 4
  kinetic_dealias: bool = False
  compact_h: bool = False
  kinetic_col_chunk: int = 0
  density_col_chunk: int = 0
  nl_grid: str = "coarse"
  density_perms: object = None
  time_parts: bool = False
  verbose: bool = True

  def __post_init__(self):
    self.grid_shape_coarse = tuple(int(x) for x in self.grid_shape_coarse)
    dim = len(self.grid_shape_coarse)
    self.freq_flat_idx = jnp.asarray(self.freq_flat_idx)
    self.occ = jnp.asarray(self.occ)
    if self.occ.ndim != 3 or self.occ.shape[0] != 1:
      raise NotImplementedError(
        "run_scf_diis_inner is spin-restricted: occ must be (1, num_kpts, n_bands), "
        f"got {tuple(self.occ.shape)}"
      )
    self.num_kpts = int(self.occ.shape[1])
    if int(self.occ.shape[-1]) != int(self.n_bands):
      raise ValueError("n_bands must equal occ.shape[-1]")
    if self.kpts_xi is None:
      self.kpts_xi = jnp.zeros((self.num_kpts, dim), dtype=jnp.float64)
    else:
      self.kpts_xi = jnp.asarray(self.kpts_xi, dtype=jnp.float64)
      if self.kpts_xi.ndim != 2 or int(self.kpts_xi.shape[0]) != self.num_kpts:
        raise ValueError(
          f"kpts_xi must be ({self.num_kpts}, {dim}) to match occ, "
          f"got {tuple(self.kpts_xi.shape)}"
        )
      if int(self.kpts_xi.shape[1]) != dim:
        raise ValueError(f"kpts_xi has dim {self.kpts_xi.shape[1]}, grid says {dim}")
    if self.num_kpts > 1 and float(jnp.max(jnp.abs(self.kpts_xi))) == 0.0:
      raise ValueError(
        f"occ says {self.num_kpts} k-points but kpts_xi is all zeros: the BZ weights would "
        "be applied to nk copies of the Gamma point.  Pass kpts_xi (xi/fractional space)."
      )
    self.occ_sum = float(jnp.sum(self.occ))
    if abs(self.occ_sum - float(self.num_e)) > 1.0 + 1e-9:
      raise ValueError(
        f"sum(occ) = {self.occ_sum:.10f} but num_e = {self.num_e}: the k-point weights are "
        "double-counted or missing (occ must already carry w_k * nk)"
      )
    if self.use_ncpp and self.projectors is None:
      raise ValueError("use_ncpp=True requires projectors")
    if self.hartree_scf not in ("full", "residual", "fixed"):
      raise ValueError(f"hartree_scf must be full, residual or fixed, got {self.hartree_scf!r}")
    if self.hartree_scf != "full" and not self.single_poisson:
      raise ValueError("hartree_scf other than 'full' needs single_poisson=True")
    if self.precond not in ("tpa", "metric", "metric_cg"):
      raise ValueError(f"precond must be tpa, metric or metric_cg, got {self.precond!r}")
    if self.precond != "tpa" and self.cell_vectors is None:
      raise ValueError("precond metric and metric_cg need cell_vectors")
    if self.lobpcg_method not in ("lobpcg3", "bpsd2"):
      raise ValueError(
        f"lobpcg_method must be 'lobpcg3' or 'bpsd2', got {self.lobpcg_method!r}"
      )


@dataclass
class ScfDiisKernels:
  """Jitted kernels; geometry (K, grids, potentials) enters as dynamic inputs."""

  setup: ScfDiisSetup
  h_apply_factory: Callable
  diag_kernel: Callable
  density_kernel: Callable
  veff_kernel: Callable
  diis_update: Callable
  t_diag_kernel: Callable
  orthonormalize: Callable
  n_electrons_kernel: Callable | None = None
  extras: dict = field(default_factory=dict)


def make_scf_diis_kernels(setup: ScfDiisSetup) -> ScfDiisKernels:
  idx = setup.freq_flat_idx
  shape = setup.grid_shape_coarse
  dim = len(shape)
  nk = int(setup.num_kpts)
  k_gamma = jnp.zeros((1, dim), dtype=jnp.float64)
  occ_full = setup.occ
  num_e = float(setup.num_e)
  compact = None
  if setup.compact_h:
    compact = CompactH(
      idx, shape, dealiased=setup.kinetic_dealias, vol=setup.vol, nl_grid=setup.nl_grid,
      d_matrix=setup.projectors.d_matrix if setup.use_ncpp else None,
    )

  def _expand(X):
    """(n_basis, ncols) compact block at ONE k -> (1, 1, ncols, *shape)."""
    return expand_coefficient_idx(X[None, None], idx, shape)

  def _expand_k(X):
    """(nk, n_basis, ncols) -> (1, nk, ncols, *shape).  A 2-D X is one k-point."""
    if X.ndim == 2:
      return _expand(X)
    if X.ndim != 3:
      raise ValueError(f"expected a (nk, n_basis, ncols) block, got shape {X.shape}")
    return expand_coefficient_idx(X[None], idx, shape)

  def _lin_energy(x_re, x_im, K, G_grid_coarse, V_eff, beta_xi, kvec, kin, loc, nl):
    """Linearized energy of ONE k-block.  V_eff is frozen and k-independent."""
    X = x_re + 1.0j * x_im
    c_grid = _expand(X)
    ncols = int(X.shape[-1])
    occ1 = jnp.ones((1, 1, ncols), dtype=x_re.dtype)
    e = jnp.zeros((), dtype=x_re.dtype)
    if kin:
      e = e + op.kinetic(
        K, c_grid, occ1, G_grid_coarse, k=kvec, dealiased=setup.kinetic_dealias,
        col_chunk=setup.kinetic_col_chunk,
      )
    if loc:
      rho = waves.density(
        K, c_grid, occ1, metric_weighted=False, truncate_to_coarse=False,
        col_chunk=waves.density_col_chunk(
          tuple(int(x) for x in V_eff.shape), ncols, setup.density_col_chunk),
      )
      e = e + op.external(K, rho, V_eff)
    if nl and setup.use_ncpp:
      from fdpw.ncpp.nloc import energy_nonlocal

      e = e + energy_nonlocal(
        c_grid, occ1, setup.projectors, float(setup.vol), K=K, beta_xi=beta_xi,
        grid=setup.nl_grid,
      )
    return jnp.real(e)

  def h_apply_factory(
    K, G_grid_coarse, V_eff, beta_xi, *, kinetic=True, local=True, nonloc=True, kvec=None
  ):
    """Matrix-free H_k on one k-block: H X = (dE_lin/dRe X + i dE_lin/dIm X) / 2.

    ``beta_xi`` is the SINGLE-k slice (1, nbeta, m, *grid) of the projector array and
    ``kvec`` the single-k (1, dim) vector in xi space; both default to the Gamma values.
    """
    kin, loc, nl = bool(kinetic), bool(local), bool(nonloc)
    kv = k_gamma if kvec is None else jnp.asarray(kvec).reshape(1, dim)
    if compact is not None:
      fields = compact.fields(K, V_eff, kinetic=kin, local=loc)
      B = compact.projectors(K, beta_xi) if nl and setup.use_ncpp else None
      return partial(compact.apply, fields, kv, B)

    def h_apply(X):
      g_re, g_im = jax.grad(_lin_energy, argnums=(0, 1))(
        jnp.real(X), jnp.imag(X), K, G_grid_coarse, V_eff, beta_xi, kv, kin, loc, nl
      )
      return (0.5 * (g_re + 1.0j * g_im)).astype(X.dtype)

    return h_apply

  def _metric_precond(K, kvec, shift):
    """R -> d (T0 + shift)^-1 d R on the N^3 grid (setup.precond)."""
    axes = tuple(range(3, 3 + dim))
    Ainv = np.linalg.inv(np.asarray(setup.cell_vectors, dtype=np.float64))
    g0 = (2.0 * np.pi) ** 2 * Ainv.T @ Ainv
    a = jnp.real(jnp.einsum("ij,...ji->...", jnp.asarray(np.linalg.inv(g0)), K.g_inv_coarse)) / dim
    d = 1.0 / jnp.sqrt(a)
    from fdpw.grids import g_vectors as _g_vectors

    Gk = _g_vectors(np.eye(dim) * 2.0 * np.pi, shape) + jnp.asarray(kvec).reshape((1,) * dim + (dim,))
    inv = 1.0 / (0.5 * jnp.einsum("...i,ij,...j->...", Gk, jnp.asarray(g0), Gk) + shift)

    def apply(R):
      u = d * jnp.fft.ifftn(_expand(R), axes=axes)
      u = d * jnp.fft.ifftn(inv * jnp.fft.fftn(u, axes=axes), axes=axes)
      out = jnp.fft.fftn(u, axes=axes)[0, 0]
      return out.reshape(out.shape[0], -1)[:, idx].T.astype(R.dtype)

    return apply

  def _metric_cg_precond(K, G_grid_coarse, kvec):
    """R -> about (T + tpa_shift)^-1 R, T with the quadrature of the N^3 grid."""
    M0 = _metric_precond(K, kvec, setup.precond_shift)

    def t_energy(xr, xi):
      X = xr + 1.0j * xi
      ones = jnp.ones((1, 1, int(X.shape[-1])), dtype=xr.dtype)
      return jnp.real(op.kinetic(K, _expand(X), ones, G_grid_coarse, k=kvec, dealiased=False))

    def T(X):
      gr, gi = jax.grad(t_energy, argnums=(0, 1))(jnp.real(X), jnp.imag(X))
      return 0.5 * (gr + 1.0j * gi) + setup.tpa_shift * X

    def dot(u, v):
      return jnp.real(jnp.sum(jnp.conj(u) * v, axis=0, keepdims=True))

    def apply(R):
      x, r = jnp.zeros_like(R), R
      z = M0(r)
      p, rz = z, dot(r, z)
      for i in range(int(setup.precond_cg)):
        Tp = T(p)
        al = rz / jnp.maximum(dot(p, Tp), 1e-300)
        x, r = x + al * p, r - al * Tp
        if i + 1 < int(setup.precond_cg):
          z = M0(r)
          rz_new = dot(r, z)
          p, rz = z + (rz_new / jnp.maximum(rz, 1e-300)) * p, rz_new
      return x.astype(R.dtype)

    return apply

  def _precond_of(K, G_grid_coarse, T_diag, kvec, dtype):
    if setup.precond == "metric":
      return _metric_precond(K, kvec, setup.precond_shift)
    if setup.precond == "metric_cg":
      return _metric_cg_precond(K, G_grid_coarse, kvec)
    return make_diag_precond((jnp.real(T_diag) + setup.tpa_shift).astype(dtype))

  @jax.jit
  def diag_adaptive_kernel(K, G_grid_coarse, T_diag, V_eff, beta_xi, X0, max_iter, kvec, occ_k):
    """diag_kernel that stops by setup.lobpcg_rtol; also returns the number of steps."""
    h = h_apply_factory(K, G_grid_coarse, V_eff, beta_xi, kvec=kvec)
    return lobpcg_adaptive(h, X0, M_apply=_precond_of(K, G_grid_coarse, T_diag, kvec, X0.dtype),
                           max_iter=max_iter, rtol=float(setup.lobpcg_rtol), weights=occ_k)

  @partial(jax.jit, static_argnames=("n_iter",))
  def diag_kernel(K, G_grid_coarse, T_diag, V_eff, beta_xi, X0, n_iter, kvec=k_gamma):
    """LOBPCG for the lowest n_bands states of ONE k-block.

    kvec / T_diag / beta_xi are DYNAMIC arguments, so a single compiled kernel is
    reused across the whole mesh and only one k's working set is live at a time.
    """
    h = h_apply_factory(K, G_grid_coarse, V_eff, beta_xi, kvec=kvec)
    M_apply = _precond_of(K, G_grid_coarse, T_diag, kvec, X0.dtype)
    eig, X = lobpcg(h, X0, M_apply=M_apply, max_iter=int(n_iter), method=setup.lobpcg_method)
    return eig, X

  @jax.jit
  def density_kernel(K, X, rho_in):
    """rho = sum_k sum_n occ_{kn} |psi_{kn}|^2 / |J| and its residual against rho_in.

    The k sum and the BZ weights are BOTH inside waves.density's contraction with
    occ_full -- the identical call the task's own _density_for_kmesh makes.
    """
    c_grid = _expand_k(X)
    rho = waves.density(
      K, c_grid, occ_full, metric_weighted=False, truncate_to_coarse=False,
      col_chunk=waves.density_col_chunk(
        tuple(int(x) for x in rho_in.shape), int(c_grid.shape[1]) * int(c_grid.shape[2]),
        setup.density_col_chunk),
    )
    rho = jnp.real(rho[0])
    if setup.density_perms is not None:
      from fdpw.symmetry_grid import symmetrize_scalar

      rho = symmetrize_scalar(rho, setup.density_perms)
    J = jnp.exp(K.m) * K.s
    dV = (2.0 * jnp.pi) ** dim / float(np.prod(rho.shape))
    res = jnp.sqrt(jnp.sum((rho - rho_in) ** 2 * J) * dV) / num_e
    return rho, res

  @jax.jit
  def n_electrons_kernel(K, rho):
    """int rho |J| dxi -- must equal sum(occ) if the k accumulation is right."""
    J = jnp.exp(K.m) * K.s
    dV = (2.0 * jnp.pi) ** dim / float(np.prod(rho.shape))
    return jnp.sum(rho * J) * dV

  @jax.jit
  def veff_kernel(K, rho_in, V_prev, v_local, G_grid_fine):
    V_H, info = solve_poisson(
      K, rho_in, V0=V_prev, tol=setup.poisson_tol, maxiter=setup.poisson_maxiter,
      n_iter=None, G_grid_fine=G_grid_fine,
    )
    V_xc = op.vxc_on_grid(K, rho_in, functional=setup.xc_functional)
    return v_local + V_H + V_xc, V_H, info

  @jax.jit
  def veff_vxc_kernel(K, rho_in, V_prev, v_local, G_grid_fine):
    V_H, info = solve_poisson(
      K, rho_in, V0=V_prev, tol=setup.poisson_tol, maxiter=setup.poisson_maxiter,
      n_iter=None, G_grid_fine=G_grid_fine,
    )
    V_xc = op.vxc_on_grid(K, rho_in, functional=setup.xc_functional)
    return v_local + V_H + V_xc, V_H, V_xc, info

  @jax.jit
  def veff_vxc_loose_kernel(K, rho_in, V_prev, v_local, G_grid_fine, tol_now):
    """veff_vxc_kernel with a Hartree solve only as good as the SCF iteration needs."""
    V_H, info = solve_poisson(
      K, rho_in, V0=V_prev, tol=setup.poisson_tol, tol_now=tol_now, n_iter=None,
      maxiter=setup.hartree_scf_iters if setup.hartree_scf == "fixed" else setup.poisson_maxiter,
      G_grid_fine=G_grid_fine,
    )
    V_xc = op.vxc_on_grid(K, rho_in, functional=setup.xc_functional)
    return v_local + V_H + V_xc, V_H, V_xc, info

  @jax.jit
  def harris_envelope_kernel(K, eig, rho_out, V_H, V_xc, G_grid_fine):
    """harris_energy_kernel for a V_H that need not solve the Poisson equation of rho_in.

    E_band - int V_H rho_out + L[V_H; rho_out], with L the concave form of the Hartree energy
    (operators.hartree_envelope): E_H[rho_out] minus the field energy of V_H - V_H[rho_out], so
    the error is second order in the error of V_H and in rho_out - rho_in together.
    """
    J = jnp.exp(K.m) * K.s
    dV = (2.0 * jnp.pi) ** dim / float(np.prod(rho_out.shape))
    e_band = jnp.sum(occ_full[0] * jnp.real(eig))
    e_h_out = op.hartree_envelope(K, V_H, rho_out, G_grid_fine=G_grid_fine)
    e_v_out = jnp.sum((V_H + V_xc) * rho_out * J) * dV
    e_xc_out = op.exc_lda(K, rho_out, functional=setup.xc_functional, kohn_sham=False)
    return jnp.real(e_band - e_v_out + e_h_out + e_xc_out)

  @partial(jax.jit, static_argnames=("tol",))
  def hartree_at_tol(K, rho, V0, G_grid_fine, tol):
    """(1/2 int V rho, the variational form, PCG iterations) of a solve to tol (diagnostic)."""
    V, info = solve_poisson(K, rho, V0=V0, tol=tol, maxiter=setup.poisson_maxiter, G_grid_fine=G_grid_fine)
    return op.hartree_energy(K, V, rho), op.hartree_envelope(K, V, rho, G_grid_fine), info.V_iters

  @jax.jit
  def harris_energy_kernel(K, eig, rho_in, rho_out, V_H, V_xc):
    """Electronic energy E_tot - E_nn without solving Poisson on rho_out.

    Uses the exact Rayleigh-quotient band sum E_band = sum(occ * eig), exact
    E_xc[rho_out], and first-order Hartree expansion around rho_in:
      E_H[rho_out] = E_H[rho_in] + int V_H[rho_in] (rho_out - rho_in) |J| dxi + O(rho_res^2).
    """
    J = jnp.exp(K.m) * K.s
    dV = (2.0 * jnp.pi) ** dim / float(np.prod(rho_out.shape))
    e_band = jnp.sum(occ_full[0] * jnp.real(eig))
    e_h_in = op.hartree_energy(K, V_H, rho_in)
    e_vh_in = jnp.sum(V_H * rho_in * J) * dV
    e_vxc_out = jnp.sum(V_xc * rho_out * J) * dV
    e_xc_out = op.exc_lda(K, rho_out, functional=setup.xc_functional, kohn_sham=False)
    return jnp.real(e_band + e_h_in - e_vh_in + e_xc_out - e_vxc_out)

  @jax.jit
  def t_diag_kernel(K, G_grid_coarse, kvec=k_gamma):
    """Exact kinetic diagonal at ONE k (the LOBPCG TPA preconditioner)."""
    return jnp.real(
      _build_t_diag(K, G_grid_coarse, idx, jnp.asarray(kvec).reshape(dim))
    )

  @jax.jit
  def orthonormalize(X):
    """QR per k: jnp.linalg.qr batches over every leading axis, so a (nk, G, n)
    block comes back orthonormal AT EACH k (never across k)."""
    Q, _ = jnp.linalg.qr(X, mode="reduced")
    return Q

  kerker_fn = None
  if setup.kerker:
    kerker_fn = None

  @jax.jit
  def _diis_update_plain(state, rho_in, rho_out):
    return density_diis_update(state, rho_in, rho_out, setup.mixing_beta, precond=None)

  def _diis_update_factory(K):
    if not setup.kerker:
      return _diis_update_plain
    precond = make_kerker_precond(K, jnp.asarray(setup.cell_vectors), num_electrons=num_e)

    @jax.jit
    def _upd(state, rho_in, rho_out):
      return density_diis_update(state, rho_in, rho_out, setup.mixing_beta, precond=precond)

    return _upd

  return ScfDiisKernels(
    setup=setup,
    h_apply_factory=h_apply_factory,
    diag_kernel=diag_kernel,
    density_kernel=density_kernel,
    veff_kernel=veff_kernel,
    diis_update=_diis_update_factory,
    t_diag_kernel=t_diag_kernel,
    orthonormalize=orthonormalize,
    n_electrons_kernel=n_electrons_kernel,
    extras={
      "expand": _expand,
      "expand_k": _expand_k,
      "kerker": kerker_fn,
      "num_kpts": nk,
      "veff_vxc_kernel": veff_vxc_kernel,
      "harris_energy_kernel": harris_energy_kernel,
      "veff_vxc_loose_kernel": veff_vxc_loose_kernel,
      "harris_envelope_kernel": harris_envelope_kernel,
      "hartree_at_tol": hartree_at_tol,
      "metric_precond": _metric_precond,
      "diag_adaptive_kernel": diag_adaptive_kernel,
      "compact": compact,
      "precond_of": _precond_of,
    },
  )


def stiefel_ks_residual(c_flat, HC, occ):
  """max_n ||(I - C_o C_o^dag) H c_n|| over occupied bands; c_flat, HC: (s, k, G, n)."""
  occ_mask = occ > 1e-8
  C_o = c_flat * occ_mask[:, :, None, :].astype(c_flat.dtype)
  overlap = jnp.einsum("skgm,skgn->skmn", jnp.conj(C_o), HC)
  R = HC - jnp.einsum("skgm,skmn->skgn", C_o, overlap)
  res = jnp.sqrt(jnp.sum(jnp.abs(R) ** 2, axis=2))
  res = jnp.where(occ_mask, res, 0.0)
  return jnp.max(res)


def run_scf_diis_inner(
  kernels: ScfDiisKernels,
  geom: dict[str, Any],
  params_init: dict[str, Any],
  energy_fn: Callable[..., tuple[Any, dict[str, Any], Any]],
  *,
  final: bool = False,
  residual_fn: Callable[..., Any] | None = None,
  max_iter: int | None = None,
  log: Callable[..., None] | None = None,
  label: str = "",
  density_tol: float | None = None,
  energy_tol: float | None = None,
  exit_energy: bool = True,
  rho_start: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
  """Run the density-mixing SCF at the map described by ``geom``.

  Args:
    kernels: from make_scf_diis_kernels.
    geom: the task's geometry dict: K, vext_xi, G_grid_coarse, G_grid_fine, ncpp_v_loc,
      ncpp_beta_xi (the latter two used when setup.use_ncpp).
    params_init: {"c": {"w_re", "w_im"} (1, num_kpts, n_basis, n_bands), "V": V_H guess
      (fine)}.  The columns are orthonormalized by QR at each k (the task's Adam
      parameters are raw).
    energy_fn: energy_fn(params, kohn_sham=False, retract=False) -> (loss, metrics, V) with
      metrics["E_total"]; the task's loss_fn.
    final: use (max_iter, final_energy_tol, final_density_tol) instead of the inner set.
    residual_fn: optional residual_fn(params, rho_prev=None, retract=False) -> (ks_res, ...).
    max_iter: overrides the iteration cap.
    density_tol, energy_tol: override the tolerances that `final` selects (a trial map of the
      outer loop, solved only as far as its progress needs); None keeps them.
    exit_energy: False returns the loop's own energy and V_H[rho_in] without one more evaluation
      of energy_fn, which may then be None (a coarse stage, whose orbitals alone are used).
    rho_start: input density of the first iteration on this geometry's density grid; None takes
      the density of the starting orbitals.

  Returns:
    (params, metrics, info) with params in the task layout, metrics as python floats
    (E_total, E_kin, ..., ks_res, rho_delta, scf_iters, scf_converged) and info holding
    the iteration history.
  """
  setup = kernels.setup
  log = logging.info if log is None else log
  K = geom["K"]
  G_c = geom["G_grid_coarse"]
  G_f = geom["G_grid_fine"]
  if setup.use_ncpp:
    v_local = geom["ncpp_v_loc"]
    beta_xi = geom["ncpp_beta_xi"]
  else:
    v_local = geom["vext_xi"]
    beta_xi = None
  fine_shape = tuple(int(x) for x in K.grid_shape_fine)
  if tuple(int(x) for x in v_local.shape) != fine_shape:
    raise NotImplementedError(
      "run_scf_diis_inner expects the local potential on the fine grid "
      f"(truncate_to_coarse is not supported): {v_local.shape} vs {fine_shape}"
    )

  n_iter_cap = int(max_iter) if max_iter is not None else int(
    setup.max_iter if final else setup.inner_max_iter
  )
  dtol = float(setup.final_density_tol if final else setup.density_tol)
  etol = float(setup.final_energy_tol if final else setup.energy_tol)
  if density_tol is not None:
    dtol = float(density_tol)
  if energy_tol is not None:
    etol = float(energy_tol)

  part_seconds: dict[str, float] = {}
  _last = [time.perf_counter()]

  def _part(name, value):
    """Charge the time since the previous call to `name`, once `value` is computed."""
    if setup.time_parts:
      jax.block_until_ready(value)
      now = time.perf_counter()
      part_seconds[name] = part_seconds.get(name, 0.0) + now - _last[0]
      _last[0] = now
    return value

  nk = int(setup.num_kpts)
  c_raw = params_init["c"]
  X = (jnp.asarray(c_raw["w_re"]) + 1.0j * jnp.asarray(c_raw["w_im"]))
  if X.ndim != 4 or X.shape[0] != 1:
    raise NotImplementedError(
      f"spin-restricted: expected c of shape (1, num_kpts, G, n), got {X.shape}"
    )
  if int(X.shape[1]) != nk:
    raise ValueError(
      f"c carries {int(X.shape[1])} k-points but the ScfDiisSetup was built for {nk} "
      "(occ.shape[1]); the two must be the same mesh"
    )
  X = kernels.orthonormalize(X[0].astype(jnp.complex128))
  V_H = jnp.asarray(params_init["V"])
  extra_keys = {k: v for k, v in params_init.items() if k not in ("c", "V")}
  if extra_keys:
    raise NotImplementedError(
      f"run_scf_diis_inner does not support extra params {sorted(extra_keys)} (optimize_occ?)"
    )

  kpts_xi = jnp.asarray(setup.kpts_xi).reshape(nk, -1)
  kvec_k = [kpts_xi[i:i + 1] for i in range(nk)]
  T_diag_k = [kernels.t_diag_kernel(K, G_c, kvec_k[i]) for i in range(nk)]
  if beta_xi is None:
    beta_k = [None] * nk
  else:
    if int(jnp.asarray(beta_xi).shape[0]) != nk:
      raise ValueError(
        f"ncpp_beta_xi has {int(jnp.asarray(beta_xi).shape[0])} k-points, mesh has {nk}"
      )
    beta_k = [beta_xi[i:i + 1] for i in range(nk)]
  occ_full_k = [setup.occ[0, i] for i in range(nk)]
  diis_update = kernels.diis_update(K)
  if rho_start is None:
    rho_in, _ = kernels.density_kernel(K, X, jnp.zeros(fine_shape, dtype=jnp.float64))
  else:
    rho_in = jnp.asarray(rho_start, dtype=jnp.float64)
    if tuple(int(x) for x in rho_in.shape) != fine_shape:
      raise ValueError(f"rho_start has shape {tuple(rho_in.shape)}, the density grid is {fine_shape}")
  diis_state = density_diis_init(int(setup.diis_history), rho_in.shape, rho_in.dtype)
  n_el_target = float(setup.occ_sum)
  if nk > 1:
    log(
      "[scf_diis%s] k-mesh: %d point(s), sum(occ)=%.10f (num_e=%d), block (%d, %d, %d) "
      "complex128 = %.1f MiB",
      label, nk, n_el_target, int(setup.num_e), nk, int(X.shape[1]), int(X.shape[2]),
      nk * int(X.shape[1]) * int(X.shape[2]) * 16 / 2**20,
    )

  veff_vxc_kernel = kernels.extras.get("veff_vxc_kernel")
  harris_energy_kernel = kernels.extras.get("harris_energy_kernel")
  use_single_poisson = bool(
    setup.single_poisson and veff_vxc_kernel is not None and harris_energy_kernel is not None
  )

  _part("setup", (X, rho_in, T_diag_k))
  amortize = use_single_poisson and setup.hartree_scf != "full"
  loose = amortize
  verified = False
  n_verify = 0

  t_start = time.perf_counter()
  E_prev = None
  converged = False
  history = {
    "E": [], "rho_res": [], "dE": [], "eig_min": [], "eig_max": [], "V_iters": [],
    "n_electrons": [],
  }
  metrics_raw: dict[str, Any] = {}
  params = None
  it = 0
  for it in range(n_iter_cap):
    t0 = time.perf_counter()
    if loose:
      _res = history["rho_res"][-1] if history["rho_res"] else 1e-3
      _tol_h = (min(max(setup.hartree_scf_eta * _res, setup.poisson_tol), 1e-2)
                if setup.hartree_scf == "residual" else setup.poisson_tol)
      V_eff, V_H, V_xc, pinfo = kernels.extras["veff_vxc_loose_kernel"](
        K, rho_in, V_H, v_local, G_f, jnp.asarray(_tol_h, dtype=jnp.float64))
    elif use_single_poisson:
      V_eff, V_H, V_xc, pinfo = veff_vxc_kernel(K, rho_in, V_H, v_local, G_f)
    else:
      V_eff, V_H, pinfo = kernels.veff_kernel(K, rho_in, V_H, v_local, G_f)
      V_xc = None
    _part("poisson_xc_first" if it == 0 else "poisson_xc", (V_eff, V_H, V_xc, pinfo.V_iters))
    n_lob = int(setup.lobpcg_iters_first if it == 0 else setup.lobpcg_iters)
    X_new, eig_new, n_used = [], [], []
    for ik in range(nk):
      if setup.lobpcg_rtol > 0:
        eig_ik, X_ik, n_ik = kernels.extras["diag_adaptive_kernel"](
          K, G_c, T_diag_k[ik], V_eff, beta_k[ik], X[ik], jnp.asarray(n_lob), kvec_k[ik], occ_full_k[ik])
        n_used.append(n_ik)
      else:
        eig_ik, X_ik = kernels.diag_kernel(
          K, G_c, T_diag_k[ik], V_eff, beta_k[ik], X[ik], n_iter=n_lob, kvec=kvec_k[ik],
        )
      X_new.append(X_ik)
      eig_new.append(eig_ik)
    X = jnp.stack(X_new, axis=0) if nk > 1 else X_new[0][None]
    eig = jnp.stack(eig_new, axis=0)
    _part("lobpcg_first" if it == 0 else "lobpcg", (X, eig))
    if n_used:
      n_lob = float(np.mean(np.asarray(jnp.stack(n_used))))
    rho_out, rho_res = _part("density", kernels.density_kernel(K, X, rho_in))
    n_el = float(np.asarray(kernels.n_electrons_kernel(K, rho_out)))
    if abs(n_el - n_el_target) > 1e-6 * max(1.0, n_el_target):
      raise FloatingPointError(
        "[scf_diis%s] the accumulated density integrates to %.10f electrons but sum(occ) is "
        "%.10f at iteration %d: the k-point weights or the k accumulation are wrong"
        % (label, n_el, n_el_target, it + 1)
      )
    params = {
      "c": {"w_re": jnp.real(X)[None], "w_im": jnp.imag(X)[None]},
      "V": V_H,
    }
    if amortize:
      E = float(np.asarray(kernels.extras["harris_envelope_kernel"](
        K, eig, rho_out, V_H, V_xc, G_f))) + float(setup.e_nn)
    elif use_single_poisson:
      E = float(np.real(np.asarray(
        harris_energy_kernel(K, eig, rho_in, rho_out, V_H, V_xc)
      ))) + float(setup.e_nn)
    else:
      _, metrics_raw, V_out = energy_fn(params, kohn_sham=False, retract=False)
      params["V"] = V_out
      E = float(np.real(np.asarray(metrics_raw["E_total"])))
    _part("energy", ())
    rho_res_f = float(rho_res)
    dE = float("inf") if E_prev is None else abs(E - E_prev)
    eig_np = np.asarray(eig)
    history["E"].append(E)
    history["rho_res"].append(rho_res_f)
    history["dE"].append(dE)
    history["eig_min"].append(float(eig_np.min()))
    history["eig_max"].append(float(eig_np.max()))
    history["n_electrons"].append(n_el)
    history["V_iters"].append(int(np.asarray(pinfo.V_iters)))
    if setup.verbose:
      log(
        "[scf_diis%s] iter %d/%d: E=%.8f dE=%.2e rho_res=%.2e eig=[%.4f, %.4f] "
        "lobpcg=%.3g(nk=%d) V_H(iters=%d, rel_res=%.1e) N_e=%.12f %.2fs",
        label, it + 1, n_iter_cap, E, dE, rho_res_f, float(eig_np.min()), float(eig_np.max()),
        n_lob, nk, int(np.asarray(pinfo.V_iters)), float(np.asarray(pinfo.V_rel_res)),
        n_el, time.perf_counter() - t0,
      )
    if not np.isfinite(E):
      raise FloatingPointError(f"[scf_diis{label}] non-finite energy at iteration {it + 1}")
    _part("log", ())
    if it >= 1 and dE < etol and rho_res_f < dtol:
      if not loose or energy_fn is None:
        converged = True
        break
      _, metrics_raw, V_out = energy_fn(params, kohn_sham=False, retract=False)
      n_verify += 1
      E_full = float(np.real(np.asarray(metrics_raw["E_total"])))
      if setup.e_nn == 0.0 and "E_nn" in metrics_raw:
        E_full -= float(np.real(np.asarray(metrics_raw["E_nn"])))
      _part("exit_energy", ())
      if abs(E_full - E) < etol:
        converged = verified = True
        break
      log("[scf_diis%s] iter %d: E with the full Hartree solve differs by %.2e: full solves from here",
          label, it + 1, E_full - E)
      loose = False
      V_H = V_out
    diis_state, rho_in = _part("diis", diis_update(diis_state, rho_in, rho_out))
    E_prev = E

  if use_single_poisson and params is not None and not exit_energy and not verified:
    metrics_raw = {"E_total": history["E"][-1]}
  elif use_single_poisson and params is not None:
    if not verified:
      _, metrics_raw, V_out = energy_fn(params, kohn_sham=False, retract=False)
    if setup.time_parts:
      _part("exit_energy", ())
      _at = kernels.extras["hartree_at_tol"]
      _ref = _at(K, rho_out, V_H, G_f, tol=1e-12)
      log("[scf_diis%s] exit solve, tol: PCG iterations, error of 1/2 int V rho, of the variational "
          "form (Ha): %s", label, "; ".join(
            "%.0e: %d %+.1e %+.1e" % (_t, int(_v[2]), float(_v[0] - _ref[1]), float(_v[1] - _ref[1]))
            for _t in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
            for _v in (_at(K, rho_out, V_H, G_f, tol=_t),)))
      _last[0] = time.perf_counter()
    params["V"] = V_out
    E_true = float(np.real(np.asarray(metrics_raw["E_total"])))
    if not np.isfinite(E_true):
      raise FloatingPointError(f"[scf_diis{label}] non-finite final energy at iteration {it + 1}")
    if history["E"]:
      if setup.e_nn == 0.0 and "E_nn" in metrics_raw:
        e_nn_shift = float(np.real(np.asarray(metrics_raw["E_nn"])))
        history["E"] = [e + e_nn_shift for e in history["E"]]
      history["E"][-1] = E_true

  _part("exit_energy", ())
  metrics: dict[str, Any] = {}
  for k, v in metrics_raw.items():
    if k in ("V_iters", "V_converged"):
      metrics[k] = int(np.asarray(v))
    else:
      metrics[k] = float(np.asarray(jnp.real(v)))
  metrics["rho_delta"] = float(history["rho_res"][-1]) if history["rho_res"] else float("nan")
  metrics["n_electrons"] = (
    float(history["n_electrons"][-1]) if history["n_electrons"] else float("nan")
  )
  metrics["num_kpts"] = int(nk)
  metrics["scf_iters"] = int(it + 1)
  metrics["scf_max_iters"] = int(n_iter_cap)
  metrics["scf_converged"] = int(bool(converged))
  metrics["scf_stop_reason"] = "delta_tol" if converged else "max_steps"
  if residual_fn is not None:
    try:
      ks_res = residual_fn(params, None, retract=False)[0]
      metrics["ks_res"] = float(np.asarray(ks_res))
    except Exception as e:
      log("[scf_diis%s] ks_res unavailable: %s", label, e)
  _part("ks_residual", ())
  wall = time.perf_counter() - t_start
  if setup.time_parts:
    log(
      "[scf_diis%s] part seconds: iters=%d pcg_iters=%d pcg_iters_exit=%d %s", label, it + 1,
      sum(history["V_iters"]), int(metrics.get("V_iters", 0)),
      " ".join("%s=%.4f" % kv for kv in part_seconds.items()),
    )
  log(
    "[scf_diis%s] %s after %d iterations in %.1fs: E=%.8f rho_res=%.2e ks_res=%s (tol dE<%.0e, "
    "rho<%.0e)", label, "converged" if converged else "NOT converged", it + 1, wall,
    metrics.get("E_total", float("nan")), metrics["rho_delta"],
    ("%.2e" % metrics["ks_res"]) if "ks_res" in metrics else "n/a", etol, dtol,
  )
  if not converged and final:
    logging.warning(
      "[scf_diis%s] SCF NOT CONVERGED: stopped on the iteration cap %d/%d with "
      "rho_res=%.3e (tol %.1e) ks_res=%s dE=%.3e (tol %.1e); E=%.8f is NOT a converged "
      "SCF energy%s",
      label, it + 1, n_iter_cap, metrics["rho_delta"], dtol,
      ("%.3e" % metrics["ks_res"]) if "ks_res" in metrics else "n/a",
      history["dE"][-1] if history["dE"] else float("nan"), etol,
      metrics.get("E_total", float("nan")),
      " [FINAL SCF]",
    )
  info = {
    "history": history,
    "converged": converged,
    "n_iter": it + 1,
    "max_iter": int(n_iter_cap),
    "final": bool(final),
    "stop_reason": "delta_tol" if converged else "max_steps",
    "wall_s": wall,
    "part_seconds": part_seconds,
    "hartree_verifications": n_verify,
    "hartree_loose_to_the_end": bool(loose),
    "rho": rho_out,
  }
  return params, metrics, info


def density_on_grid(rho, K_from, K_to):
  """The density of the map of K_from on the product grid of K_to (same map, finer grid).

  rho |J| is a trigonometric polynomial with twice the degree of the orbitals, so its Fourier
  interpolation is exact between product grids of at least 2N points per axis.
  """
  shape_a = tuple(int(x) for x in K_from.grid_shape_fine)
  shape_b = tuple(int(x) for x in K_to.grid_shape_fine)
  if shape_a == shape_b:
    return rho
  if any(b < a for a, b in zip(shape_a, shape_b)):
    raise ValueError(f"density_on_grid goes to a finer grid, got {shape_a} -> {shape_b}")
  h = jnp.fft.fftn(rho * jnp.exp(K_from.m) * K_from.s) / float(np.prod(shape_a))
  for ax, (na, nb) in enumerate(zip(shape_a, shape_b)):
    if na == nb:
      continue
    freq = np.fft.fftfreq(na, d=1.0 / na).astype(int)
    keep = np.abs(freq) * 2 < na
    out = jnp.zeros(h.shape[:ax] + (nb,) + h.shape[ax + 1:], dtype=h.dtype)
    at = (slice(None),) * ax
    h = out.at[at + (freq[keep] % nb,)].set(h[at + (np.nonzero(keep)[0],)])
  n_raw = jnp.real(jnp.fft.ifftn(h)) * float(np.prod(shape_b))
  return n_raw / (jnp.exp(K_to.m) * K_to.s)


def nearest_kpoints(kpts_from, kpts_to, cell_vectors):
  """For every row of kpts_to the row of kpts_from closest to it (fractional k, Cartesian metric)."""
  B = np.linalg.inv(np.asarray(cell_vectors)).T
  a, b = np.asarray(kpts_from) @ B, np.asarray(kpts_to) @ B
  return np.argmin(((b[:, None, :] - a[None, :, :]) ** 2).sum(-1), axis=1)


def run_scf_diis_coarse_first(
  coarse: list[tuple[str, Callable[[], tuple[ScfDiisKernels, dict[str, Any]]]]],
  kernels: ScfDiisKernels,
  geom: dict[str, Any],
  params_init: dict[str, Any],
  energy_fn: Callable[..., tuple[Any, dict[str, Any], Any]],
  *,
  coarse_energy_tol: float,
  coarse_density_tol: float,
  label: str = "",
  log: Callable[..., None] | None = None,
  **kwargs,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
  """run_scf_diis_inner on the production grid, started from cheaper SCFs.

  A cheaper SCF has a coarser density grid, a smaller k-mesh, or both. ``coarse`` lists the
  stages, cheapest first, as (name, build) with build() -> (kernels, geom); a stage is built
  when it is reached and dropped after it. The orbital coefficients live on the N^3 basis, which
  does not depend on the density grid. On the same k-mesh a stage hands on its orbitals; between
  k-meshes it hands on its density, and every k-point starts from the orbitals of the nearest
  k-point of the smaller mesh. The last SCF is the plain one: same functional, grid, thresholds
  and exit energy, so the result does not depend on the stages; a stage that stops on its
  iteration cap is only a worse start.

  Returns run_scf_diis_inner's (params, metrics, info) of the last SCF, with one record per
  coarse stage in info["coarse"].
  """
  records = []
  c, rho, K_rho, kpts = params_init["c"], None, None, None

  def _start(kern, geo):
    """(c, rho_start) of a stage from the stage before it."""
    if kpts is None:
      nk0, nk1 = int(c["w_re"].shape[1]), int(kern.setup.num_kpts)
      if nk0 == nk1:
        return c, None
      return {k: v[:, np.zeros(nk1, dtype=int)] for k, v in c.items()}, None
    kpts1 = np.asarray(kern.setup.kpts_xi)
    if kpts1.shape == kpts.shape and np.allclose(kpts1, kpts, atol=1e-12):
      return c, None
    near = nearest_kpoints(kpts, kpts1, kern.setup.cell_vectors)
    return {k: v[:, near] for k, v in c.items()}, density_on_grid(rho, K_rho, geo["K"])

  for name, build in coarse:
    t0 = time.perf_counter()
    kern_c, geom_c = build()
    shape_c = tuple(int(x) for x in geom_c["K"].grid_shape_fine)
    c0, rho0 = _start(kern_c, geom_c)
    start = {"c": c0, "V": jnp.zeros(shape_c, dtype=jnp.float64)}
    params_c, metrics_c, info_c = run_scf_diis_inner(
      kern_c, geom_c, start, energy_fn=None, max_iter=kern_c.setup.max_iter,
      energy_tol=coarse_energy_tol, density_tol=coarse_density_tol, exit_energy=False,
      rho_start=rho0, label="%s coarse %s" % (label, name), log=log,
    )
    c, rho, K_rho = params_c["c"], info_c["rho"], geom_c["K"]
    kpts = np.asarray(kern_c.setup.kpts_xi)
    records.append({
      "level": name, "grid": shape_c, "num_kpts": int(kern_c.setup.num_kpts),
      "n_iter": info_c["n_iter"], "converged": info_c["converged"],
      "wall_s": time.perf_counter() - t0, "E": metrics_c["E_total"], "history": info_c["history"],
    })
    del kern_c, geom_c, params_c, start
  c0, rho0 = _start(kernels, geom)
  params, metrics, info = run_scf_diis_inner(
    kernels, geom, {**params_init, "c": c0}, energy_fn, rho_start=rho0, label=label, log=log, **kwargs)
  info["coarse"] = records
  return params, metrics, info


__all__ = [
  "ScfDiisSetup",
  "ScfDiisKernels",
  "make_scf_diis_kernels",
  "run_scf_diis_inner",
  "run_scf_diis_coarse_first",
  "density_on_grid",
  "nearest_kpoints",
  "stiefel_ks_residual",
]
