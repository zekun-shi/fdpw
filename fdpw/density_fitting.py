"""Minimal density fitting utilities for FDPW."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from jax.scipy.special import erfinv


try:
  raise ImportError('plotting helpers are not vendored into fdpw')
except Exception:

  def plot_density_zc(*_args, **_kwargs):
    """No-op density plot when visualization dependencies are missing."""

  def plot_grid_zc(*_args, **_kwargs):
    """No-op grid plot when visualization dependencies are missing."""


def _fractional_coordinates(cell_vectors: Any, r: Any) -> jnp.ndarray:
  """Map Cartesian coord(s) r to fractional coords s for lattice A.

  A @ s = r  =>  s = A^{-1} @ r. Supports r shaped (..., dim).
  """
  A = jnp.asarray(cell_vectors)
  invA = jnp.linalg.inv(A)
  r_arr = jnp.asarray(r)
  return r_arr @ invA.T


def _minimal_image_displacements(cell_vectors: Any, positions: Any) -> jnp.ndarray:
  """All pairwise minimal-image displacement vectors between atoms.

  Returns array D[i,j,:] = minimal image vector from atom i to j in Cartesian coords.
  Diagonals are zero.
  """
  A = jnp.asarray(cell_vectors)
  s = _fractional_coordinates(A, positions)
  ds = s[:, None, :] - s[None, :, :]
  ds_wrapped = ds - jnp.round(ds)
  D = ds_wrapped @ A.T
  return D


def _nearest_neighbor_distances(cell_vectors: Any, positions: Any) -> jnp.ndarray:
  """Nearest-neighbor distance for each atom under PBC minimal image.

  If only a single atom is present, returns half the shortest lattice vector length.
  """
  pos = jnp.asarray(positions)
  na = pos.shape[0]
  A = jnp.asarray(cell_vectors)
  if na <= 1:
    L = jnp.linalg.norm(A, axis=1)
    return 0.5 * jnp.min(L)[None]

  D = _minimal_image_displacements(A, pos)
  dist = jnp.linalg.norm(D, axis=-1) + jnp.eye(na) * 1e9
  d_nn = jnp.min(dist, axis=1)
  return d_nn


def select_erf_params(
  cell_vectors: Any,
  positions: Any,
  charges: Any,
  *,
  method: str = "analytic",
  s_core: float = 0.9,
  s_far: float = 0.999,
  eta_core: float = 0.3,
  eta_far: float = 0.9,
  a_bounds: tuple[float, float] = (1e-3, 1e2),
  b_bounds: tuple[float, float] = (1e-3, 1e3),
  ratio_max: float = 1e3,
  baseline_frac: float = 0.01,
  add_c_per_atom: bool = True,
) -> tuple[float, float, float]:
  """Select ERF parameters (a, b, c) for prescribed density.

  Analytic heuristic based on local (nearest-neighbor) and cell length scales.

  Args:
    cell_vectors: Lattice matrix A with basis vectors along axis 0 (dim x dim).
    positions: Atomic positions (na x dim) in Cartesian (Bohr).
    charges: Nuclear charges (na,).
    method: "analytic" (default). "numeric" not implemented yet.
    s_core: Target erf saturation at R_core (≈0.85–0.95).
    s_far: Target erf saturation at R_far (≈1 - 1e-6 to 1e-3).
    eta_core: Scale factor for R_core = eta_core * d_nn(i).
    eta_far: Scale for R_far = eta_far * (min|A_i|/2).
    a_bounds: Bounds for a.
    b_bounds: Bounds for b.
    ratio_max: Max allowed b/a ratio.
    baseline_frac: c = baseline_frac * sum_i 2Z_i/sqrt(pi) * (1/a - 1/b).
    add_c_per_atom: If True, c is intended per-atom (matches current task usage).

  Returns:
    Tuple (a, b, c) as floats.
  """

  if method != "analytic":
    raise NotImplementedError("Only the analytic method is implemented.")

  A = jnp.asarray(cell_vectors)
  R = jnp.asarray(positions)
  Z = jnp.asarray(charges)

  d_nn = _nearest_neighbor_distances(A, R)
  R_core_i = eta_core * d_nn
  L = jnp.linalg.norm(A, axis=1)
  R_far = eta_far * 0.5 * jnp.min(L)

  inv_core = erfinv(jnp.asarray(s_core))
  inv_far = erfinv(jnp.asarray(s_far))
  inv_core = jnp.maximum(inv_core, 1e-6)
  inv_far = jnp.maximum(inv_far, 1e-6)

  Zi = jnp.maximum(Z, 1e-8)
  a_i = Zi * R_core_i / inv_core
  b_i = Zi * R_far / inv_far

  a = jnp.median(a_i)
  b = jnp.max(b_i)

  a = jnp.clip(a, a_bounds[0], a_bounds[1])
  b = jnp.clip(b, b_bounds[0], b_bounds[1])
  b = jnp.maximum(b, a * (1.0 + 1e-6))
  b = jnp.minimum(b, a * ratio_max)

  amp = jnp.sum(2.0 * Zi / jnp.sqrt(jnp.pi)) * (1.0 / a - 1.0 / b)
  c = jnp.maximum(0.0, baseline_frac * amp)
  if add_c_per_atom:
    c_eff = c
  else:
    n = jnp.maximum(R.shape[0], 1)
    c_eff = c / n

  return float(a), float(b), float(c_eff)
