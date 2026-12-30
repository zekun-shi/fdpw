"""Initialization helpers for FDPW.

Implements a pseudo-atomic superposition guess (density + wavefunctions) in
analogy to standard PW codes. The density uses ERF-smeared atomic profiles and
wavefunctions are seeded from its square root with random phases, then mapped
to PW coefficients on the coarse grid.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax.scipy.special import erf
from jaxtyping import Array, Float

from fdpw.density_fitting import select_erf_params
from fdpw.grids import post_proc_r_grid
from fdpw.laplace_beltrami import LBKernels
from fdpw.poisson import solve_poisson


def _xi_vol(dim: int) -> float:
  return float((2 * np.pi) ** dim)


def _normalize_density(
  rho: jnp.ndarray, J: jnp.ndarray, target_charge: float
) -> tuple[jnp.ndarray, float]:
  """Scale density so that ∫ρ |J| dξ = target_charge."""
  dim = int(J.ndim)
  grid_shape = tuple(int(x) for x in J.shape[-dim:])
  cell_measure = _xi_vol(dim)
  dV = cell_measure / float(np.prod(grid_shape))
  total = jnp.sum(rho * J) * dV
  scale = jnp.where(total > 0.0, target_charge / total, 0.0)
  return rho * scale, float(total)


def _broadcast_param(val: Any | None, na: int, fallback: float) -> jnp.ndarray:
  """Ensure scalar/None parameters become per-atom arrays."""
  if val is None:
    return jnp.full((na,), float(fallback))
  arr = jnp.asarray(val)
  if arr.ndim == 0:
    arr = jnp.full((na,), float(arr))
  if arr.shape != (na,):
    raise ValueError(f"Parameter must broadcast to ({na},); got shape {arr.shape}")
  return arr


def _erf_density_on_grid(
  r_grid: jnp.ndarray,
  cell_vectors: jnp.ndarray,
  positions: jnp.ndarray,
  charges: jnp.ndarray,
  a_arr: jnp.ndarray,
  b_arr: jnp.ndarray,
  c: float,
  *,
  add_c_per_atom: bool,
  periodic: bool,
  eps: float = 1e-8,
) -> jnp.ndarray:
  """Evaluate ERF-prescribed pseudo-atomic density on a grid."""
  dim = int(r_grid.shape[-1])
  r_flat = r_grid.reshape(-1, dim)
  dr = r_flat[:, None, :] - positions[None, :, :]
  if periodic:
    A = jnp.asarray(cell_vectors)
    invA = jnp.linalg.inv(A)
    ds = jnp.einsum("mnd,de->mne", dr, invA)
    ds_wrapped = ds - jnp.round(ds)
    dr = jnp.einsum("mnd,de->mne", ds_wrapped, A)

  dist = jnp.linalg.norm(dr, axis=-1)
  Zi = charges[None, :]
  a_arr = a_arr[None, :]
  b_arr = b_arr[None, :]

  t1 = erf(Zi * dist / a_arr)
  t2 = erf(Zi * dist / b_arr)
  term = (t1 - t2) / (dist + eps)

  base = jnp.sum(term, axis=1)
  base = base + (c * positions.shape[0] if add_c_per_atom else c)
  return base.reshape(r_grid.shape[:-1])


def build_atomic_density(
  *,
  K: LBKernels,
  cell_vectors: jnp.ndarray,
  positions: jnp.ndarray,
  charges: jnp.ndarray,
  target_charge: float,
  grid: str = "coarse",
  a: Any | None = None,
  b: Any | None = None,
  c: float | None = None,
  add_c_per_atom: bool = True,
  periodic: bool = True,
  select_kwargs: dict[str, Any] | None = None,
) -> tuple[jnp.ndarray, dict[str, Any]]:
  """Build normalized superposition of ERF-smeared atomic densities.

  Args:
    K: LB kernels (provides grids and |J| factors).
    cell_vectors: Lattice matrix A (dim x dim).
    positions: Atomic positions (na x dim).
    charges: Atomic numbers (na,).
    target_charge: Total electron count to enforce.
    grid: "coarse" or "fine" grid selection.
    a, b, c: Optional overrides for ERF parameters. If None, they are
      determined via `select_erf_params`.
    add_c_per_atom: Whether to add baseline c per atom or once globally.
    periodic: Use minimal-image wrapping if True.
    select_kwargs: Optional kwargs forwarded to `select_erf_params`.

  Returns:
    (rho_normalized, meta) where meta records parameters and raw total.
  """
  select_kwargs = select_kwargs or {}
  na = int(positions.shape[0])

  if a is None or b is None or c is None:
    a_sel, b_sel, c_sel = select_erf_params(cell_vectors, positions, charges, **select_kwargs)
  else:
    a_sel, b_sel, c_sel = a, b, c

  def _safe_fallback(val):
    arr = jnp.asarray(val)
    if arr.ndim == 0:
      return float(arr)
    return float(arr[0])

  a_arr = _broadcast_param(a_sel, na, _safe_fallback(a_sel))
  b_arr = _broadcast_param(b_sel, na, _safe_fallback(b_sel))
  c_val = float(c if c is not None else (c_sel[0] if hasattr(c_sel, "__len__") else c_sel))

  if grid == "coarse":
    r_grid = K.R_coarse
    J = jnp.exp(K.m) * K.s_coarse
  elif grid == "fine":
    r_grid = K.R
    J = jnp.exp(K.m) * K.s
  else:
    raise ValueError(f"grid must be 'coarse' or 'fine'; got {grid}")

  if periodic:
    r_grid = post_proc_r_grid(jnp.asarray(cell_vectors), r_grid)

  rho_raw = _erf_density_on_grid(
    r_grid,
    cell_vectors,
    positions,
    charges,
    a_arr,
    b_arr,
    c_val,
    add_c_per_atom=add_c_per_atom,
    periodic=periodic,
  )
  rho_norm, total = _normalize_density(rho_raw, J, target_charge)
  meta = {
    "a": a_arr,
    "b": b_arr,
    "c": c_val,
    "raw_total": total,
    "grid": grid,
  }
  return rho_norm, meta


def initialize_coefficients_from_density(
  *,
  K: LBKernels,
  freq_mask: jnp.ndarray,
  occ: jnp.ndarray,
  rho_coarse: jnp.ndarray,
  key: jax.Array,
  noise_scale: float = 0.05,
) -> dict[str, Array]:
  """Seed PW coefficients from a target density on the coarse grid."""
  grid_shape = tuple(int(x) for x in K.grid_shape_coarse)
  if tuple(freq_mask.shape) != grid_shape:
    raise ValueError(f"freq_mask shape {freq_mask.shape} must match coarse grid {grid_shape}")

  dim = int(K.dim)
  s, nk, nb = occ.shape
  J = jnp.exp(K.m) * K.s_coarse

  base_amp = jnp.sqrt(jnp.maximum(rho_coarse, 0.0) * J)
  total_occ = jnp.sum(occ)
  base_amp = base_amp / jnp.sqrt(jnp.maximum(total_occ, 1e-8))

  coeff_grid = jnp.zeros((s, nk, nb, *grid_shape), dtype=jnp.complex64)
  key_local = key
  mean_amp = jnp.mean(base_amp)
  for i in range(s):
    for k in range(nk):
      for n in range(nb):
        key_local, phase_key = jax.random.split(key_local)
        occ_val = float(occ[i, k, n])
        if occ_val > 0.0:
          phase = jax.random.uniform(phase_key, grid_shape, minval=0.0, maxval=2 * np.pi)
          state = base_amp * jnp.exp(1j * phase)
        else:
          key_local, noise_key = jax.random.split(key_local)
          key_local, noise_key_im = jax.random.split(key_local)
          scale = noise_scale * (mean_amp + 1e-6)
          noise = (
            jax.random.normal(noise_key, grid_shape)
            + 1j * jax.random.normal(noise_key_im, grid_shape)
          ) * scale
          state = noise
        coeff_grid = coeff_grid.at[i, k, n].set(state)

  axes = tuple(range(coeff_grid.ndim - dim, coeff_grid.ndim))
  scale = (np.prod(grid_shape) / np.sqrt(_xi_vol(dim))).astype(coeff_grid.real.dtype)
  coeff_grid = jnp.fft.fftn(coeff_grid / scale, axes=axes)
  coeff_compact = coeff_grid[..., freq_mask]
  c_flat = jnp.swapaxes(coeff_compact, -1, -2)
  return {"w_re": jnp.real(c_flat), "w_im": jnp.imag(c_flat)}


def initial_potential_from_density(
  *,
  K: LBKernels,
  rho: jnp.ndarray,
  poisson_tol: float,
  poisson_maxiter: int,
  n_iter: int | None,
  G_grid_fine: jnp.ndarray | None,
) -> tuple[Float[Array, ...], Any]:
  """Compute Hartree potential for a provided density as an initial guess."""
  V0, info = solve_poisson(
    K,
    rho,
    V0=None,
    tol=poisson_tol,
    maxiter=poisson_maxiter,
    n_iter=n_iter,
    G_grid_fine=G_grid_fine,
  )
  return V0.astype(jnp.float32), info


__all__ = [
  "build_atomic_density",
  "initialize_coefficients_from_density",
  "initial_potential_from_density",
]
