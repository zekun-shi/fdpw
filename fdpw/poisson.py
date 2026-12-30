"""
Poisson solve in the FDPW framework with Laplace–Beltrami operator.

All Laplace–Beltrami binding happens here; the PCG solver is general-purpose in
fdpw._vendor.pcg.

Conventions
- All Fourier-domain arrays are in zero-first (unshifted) format.
  That is, the zero-frequency bin is at index [0,0,0].
- Reference PW helpers return NumPy zero-first grids; functions needing
  a zero-centered view are responsible for applying jnp.fft.fftshift explicitly.

We solve in scaled form:
    -∇·(s g^{αβ} ∇V) = 4π s (ρ - n̄)
where s = exp(log|J| - m). The neutralizing background n̄ is set by
set_hartree_background: uniform in space ("r_uniform", physical) or
uniform in ξ ("xi_uniform", RHS 4π (sρ - ⟨sρ⟩)).
"""

import jax.numpy as jnp

from jaxtyping import Array, Complex, Float

from fdpw.laplace_beltrami import LBKernels, lb_matvec
from fdpw._vendor.pcg import PCGInfo, pcg_solve

_HARTREE_BACKGROUND_MODES = ("xi_uniform", "r_uniform")
_hartree_background = "xi_uniform"


def set_hartree_background(mode: str) -> None:
  """Select the neutralizing background: "r_uniform" (physical) or "xi_uniform"."""
  global _hartree_background
  mode = str(mode).lower()
  if mode not in _HARTREE_BACKGROUND_MODES:
    raise ValueError(
      f"fdpw.hartree_background must be one of {_HARTREE_BACKGROUND_MODES}, got {mode!r}"
    )
  _hartree_background = mode


def get_hartree_background() -> str:
  """Return the neutralizing-background mode in effect."""
  return _hartree_background


_poisson_project_precond = False


def set_poisson_project_precond(flag: bool) -> None:
  """Select whether solve_poisson projects the preconditioned residual."""
  global _poisson_project_precond
  _poisson_project_precond = bool(flag)


_poisson_index_projection = False


def set_poisson_index_projection(flag: bool) -> None:
  """Select the index-reversal form of the Hermitian projection in solve_poisson."""
  global _poisson_index_projection
  _poisson_index_projection = bool(flag)


def hermitian_part(x_hat, ndim: int):
  """(x(n) + conj x(-n)) / 2 over the last ndim axes: fftn(ifftn(x).real) without transforms."""
  axes = tuple(range(-int(ndim), 0))
  mirrored = jnp.roll(jnp.flip(x_hat, axis=axes), 1, axis=axes)
  return 0.5 * (x_hat + jnp.conj(mirrored))


def neutralized_source(
  weight: Float[Array, "..."], rho: Float[Array, "..."]
) -> Float[Array, "..."]:
  """Return weight * (rho - background) for the configured background.

  ``weight`` is s (for the scaled Poisson RHS) or |J| (for energy integrands); the
  background is the same physical n_bar either way, because n_bar is a ratio of two
  weighted sums. The result sums to zero over the grid in both modes.
  """
  S = weight * rho
  if _hartree_background == "r_uniform":
    n_bar = jnp.sum(S) / jnp.sum(weight)
    return S - n_bar * weight
  return S - jnp.mean(S)


def solve_poisson(
  K: LBKernels,
  density: Float[Array, "..."],
  V0: Float[Array, "..."] | None = None,
  tol: float = 1e-8,
  maxiter: int = 200,
  return_fourier: bool = False,
  n_iter: int | None = None,
  G_grid_fine: Array | None = None,
  *,
  lhs_scale: Float[Array, "..."] | None = None,
  source: Float[Array, "..."] | None = None,
  tol_now: Array | None = None,
) -> tuple[Float[Array, "Gx Gy Gz"] | Complex[Array, "Gx Gy Gz"], PCGInfo]:
  """
  Solve the (scaled) Poisson equation using PCG on the Laplace-Beltrami operator.

  Solves: -∇·(s g^{αβ} ∇V) = 4π s (ρ - n̄), with s = exp(log|J| - m) and the
  background n̄ selected by set_hartree_background. The solution has zero ξ-mean
  (G=0 projected out); energies built on it must not depend on that constant.

  Args:
      K: Laplace-Beltrami kernels from get_lb_kernels
      density: Charge density on the fine grid (real space)
      V0: Initial guess for the potential (real space, optional)
      tol: Convergence tolerance for relative residual
      maxiter: Maximum number of PCG iterations
      return_fourier: If True, return solution in Fourier space
      tol_now: Traced tolerance that replaces tol (see pcg_solve)
      config: Optional PCG configuration object

  Returns:
      Tuple of (potential, info_dict) where:
      - potential: Solution V in real or Fourier space
      - info_dict: Convergence information including iterations and residual
  """
  rho = density
  spatial_ndim = len(K.grid_shape_fine)
  if rho.ndim > spatial_ndim:
    sum_axes = tuple(range(rho.ndim - spatial_ndim))
    rho = jnp.sum(rho, axis=sum_axes)

  rho_shape = tuple(int(x) for x in rho.shape[-spatial_ndim:])
  use_fine = tuple(rho_shape) == tuple(K.grid_shape_fine)

  if source is None:
    s_arr = K.s if use_fine else K.s_coarse
    b_real = 4.0 * jnp.pi * neutralized_source(s_arr, rho)
  else:
    b_real = source - jnp.mean(source)

  b_real_64 = b_real.astype(jnp.float64)
  b_hat = jnp.fft.fftn(b_real_64)

  if V0 is not None:
    V0_64 = V0.astype(jnp.float64)
    V0_hat = jnp.fft.fftn(V0_64)
  else:
    V0_hat = None

  Dsym = build_spectral_symbol(K, grid_shape=rho_shape)

  def M_inv(r_hat):
    return apply_spectral_preconditioner(Dsym, r_hat)

  def A_hat(x_hat):
    return lb_matvec(K, x_hat, G_grid_fine=G_grid_fine, lhs_scale=lhs_scale)

  zero_idx = tuple(0 for _ in range(spatial_ndim))

  def project_hat(x_hat):
    if _poisson_index_projection:
      return hermitian_part(x_hat, spatial_ndim).at[zero_idx].set(0.0)
    x_real = jnp.fft.ifftn(x_hat).real
    x_hat_sym = jnp.fft.fftn(x_real.astype(jnp.complex128))
    return x_hat_sym.at[zero_idx].set(0.0)

  V_hat, info = pcg_solve(
    A_hat,
    b_hat,
    M_inv=M_inv,
    x0=V0_hat,
    tol=tol,
    maxiter=maxiter,
    n_iter=n_iter,
    project=project_hat,
    project_precond=_poisson_project_precond,
    tol_now=tol_now,
  )

  V_real = jnp.fft.ifftn(V_hat).real

  V_hat_real = jnp.fft.fftn(V_real.astype(jnp.complex128))
  V_hat_real = project_hat(V_hat_real)
  true_residual = project_hat(b_hat - A_hat(V_hat_real))
  b_hat_proj = project_hat(b_hat)
  b_norm = jnp.sqrt(jnp.vdot(b_hat_proj, b_hat_proj).real) + 1e-40
  true_res_norm = jnp.sqrt(jnp.vdot(true_residual, true_residual).real)
  true_rel_res = true_res_norm / b_norm

  info = PCGInfo(
    V_iters=info.V_iters,
    V_res=true_res_norm,
    V_rel_res=true_rel_res,
    V_converged=true_rel_res < (tol if tol_now is None else tol_now),
  )

  if return_fourier:
    return V_hat_real, info
  return V_real, info


def build_spectral_symbol(
  K: LBKernels, grid_shape: tuple[int, ...] | None = None
) -> Float[Array, "Gx Gy Gz"]:
  """Build diagonal spectral symbol D(G) for preconditioning.

  Uses constant-metric approximation: D(G) = \bar{G}^{αβ} G_α G_β with
  \bar{G}^{αβ} = ⟨s g^{αβ}⟩ and s = e^{−m}|J|.
  """
  dim = len(K.grid_shape_fine)
  if grid_shape is None:
    grid_shape = tuple(K.grid_shape_fine)
  if tuple(grid_shape) == tuple(K.grid_shape_fine):
    s = K.s
    g_contra = K.g_inv
  elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
    s = K.s_coarse
    g_contra = K.g_inv_coarse
  else:
    raise ValueError(f"Unsupported grid_shape {grid_shape} for spectral symbol")
  weighted_metric = s[..., None, None] * g_contra
  Gbar = jnp.mean(weighted_metric, axis=tuple(range(dim)))
  from .grids import g_vectors

  xi_cell_vectors = jnp.eye(dim) * 2 * jnp.pi
  G = g_vectors(xi_cell_vectors, grid_shape)
  D = jnp.einsum("ab,...a,...b->...", Gbar, G, G)
  zero_mask = jnp.all(G == 0, axis=-1)
  D = jnp.where(zero_mask, jnp.inf, D)
  return D


def apply_spectral_preconditioner(
  symbol: Float[Array, "Gx Gy Gz"], r_hat: Complex[Array, "Gx Gy Gz"]
) -> Complex[Array, "Gx Gy Gz"]:
  """Apply spectral preconditioner: z = r / D(G); inf at G=0 → 0."""
  return jnp.where(symbol != jnp.inf, r_hat / symbol, 0.0)
