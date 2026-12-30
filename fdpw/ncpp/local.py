# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Local pseudopotential functions for plane waves.

This module provides functions for calculating local pseudopotential
contributions in plane wave basis sets, including reciprocal space
transformations and energy calculations.
"""


import numpy as np
import jax.numpy as jnp
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn
from jaxtyping import Array, Complex, Float

from .beta import simpson_weights
from .utils import map_over_atoms
from .dataclass import NormConservingPseudopotential


def _sbt_numerical_local(
  r_grid: np.ndarray,
  f_grid: np.ndarray,
  kmax: float,
  rab: np.ndarray | None = None,
  r0_dropped: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
  """Numerical spherical Bessel transform for l=0 (local potential).

  Computes S(f) = int_0^infty f(r) j_0(kr) r^2 dr

  Args:
    r_grid: Radial grid points.
    f_grid: Function values on radial grid.
    kmax: Maximum k value.
    rab: UPF PP_RAB weights -> Simpson quadrature (default: rectangle rule).

  Returns:
    Tuple of (k_grid, transformed values).
  """
  if rab is None:
    weights = np.zeros_like(r_grid)
    weights[:-1] = r_grid[1:] - r_grid[:-1]
  else:
    weights = simpson_weights(np.asarray(rab), r0_dropped=r0_dropped)

  g_min = 0.0001
  g_grid = np.linspace(g_min, kmax, len(r_grid) * 2)
  gr = np.outer(g_grid, r_grid)

  jn_gr = spherical_jn(0, gr)

  output = np.einsum("r,r,kr,r->k", f_grid, r_grid**2, jn_gr, weights)

  return g_grid, output


def alpha_z_terms(ncpp: NormConservingPseudopotential, vol: float) -> list[float]:
  """Per-atom G=0 local term (4 pi / Omega) int r (r v_loc(r) + Z) dr in Ha.

  The finite remainder of the local
  potential at G=0 once the -Z/r Coulomb tail (whose divergent G=0 part cancels
  against Hartree and Ewald) is removed. E_alpha = N_e * sum_atoms alpha_Z.
  """
  out = []
  rzd = getattr(ncpp, "r_zero_dropped", None)
  for i, (r, v, z, rab) in enumerate(zip(
    ncpp.r_grid, ncpp.local_potential_grid, ncpp.local_potential_charge, ncpp.r_ab
  )):
    r = np.asarray(r)
    aux = r * (r * np.asarray(v) + float(z))
    if rab is not None:
      w = simpson_weights(np.asarray(rab), r0_dropped=False if rzd is None else bool(rzd[i]))
      val = float(np.sum(aux * w))
    else:
      w = np.zeros_like(r)
      w[:-1] = r[1:] - r[:-1]
      val = float(np.sum(aux * w))
    out.append(4.0 * np.pi * val / float(vol))
  return out


def potential_local_reciprocal(
  ncpp: NormConservingPseudopotential,
  positions: Float[Array, "atom 3"],
  g_vector_grid: Float[Array, "x y z 3"],
  vol: float,
  include_alpha_z: bool = True,
) -> Complex[Array, "x y z"]:
  """Calculate the local potential in reciprocal space.

  This function computes the local pseudopotential contribution in
  reciprocal space by transforming the real-space local potentials
  and applying structure factors.

  The local potential is computed as:
    V_loc(G) = sum_atoms exp(-i G.R) * v_loc(|G|)

  where v_loc(G) is obtained by spherical Bessel transform of (v_r + Z/r)
  minus the analytical Coulomb tail Z/(G^2).

  The G=0 component is the alpha-Z term (4 pi/Omega) sum_a int r (r v_a + Z_a) dr,
  a constant shift E_alpha = N_e v(G=0) of the total energy. Absolute energies are then
  comparable with those of Quantum ESPRESSO; include_alpha_z=False gives a zero G=0 component.

  Args:
    ncpp: Norm-conserving pseudopotential container.
    positions: Atomic positions in Cartesian coordinates.
    g_vector_grid: Reciprocal space grid vectors, shape (Nx, Ny, Nz, 3).
    vol: Unit cell volume.
    include_alpha_z: keep the G=0 alpha-Z term (default True).

  Returns:
    Local potential in reciprocal space, shape (Nx, Ny, Nz), scaled by
    num_grids / vol so that ifftn gives V_loc(r).
  """
  g_radius = jnp.sqrt(jnp.sum(g_vector_grid**2, axis=-1))
  num_grids = jnp.prod(jnp.array(g_vector_grid.shape[:-1]))

  @map_over_atoms
  def compute_vloc_g(r, v_r, z, rab, r0d):
    v_r_prime = v_r + z / r
    kk, f_k = _sbt_numerical_local(
      np.asarray(r), np.asarray(v_r_prime), kmax=float(np.max(g_radius)),
      rab=None if rab is None else np.asarray(rab), r0_dropped=bool(r0d),
    )
    f_k_interp = CubicSpline(kk, f_k)(np.asarray(g_radius))
    f_k_interp = jnp.array(f_k_interp)
    f_k_interp *= 4 * jnp.pi
    return f_k_interp

  v1_g = compute_vloc_g(
    ncpp.r_grid,
    ncpp.local_potential_grid,
    ncpp.local_potential_charge,
    ncpp.r_ab,
    [False] * len(ncpp.r_grid) if getattr(ncpp, "r_zero_dropped", None) is None
    else list(ncpp.r_zero_dropped),
  )
  v1_g = jnp.stack(v1_g)

  g_radius_safe = g_radius.at[0, 0, 0].set(1e10)
  charges_expanded = jnp.expand_dims(
    jnp.array(ncpp.local_potential_charge), axis=(1, 2, 3)
  )
  v2_g = charges_expanded / jnp.expand_dims(g_radius_safe**2, 0)
  v2_g *= 4 * jnp.pi

  v_g = v1_g - v2_g
  if include_alpha_z:
    a_z = jnp.asarray(alpha_z_terms(ncpp, vol)) * float(vol)
    v_g = v_g.at[:, 0, 0, 0].set(a_z)
  else:
    v_g = v_g.at[:, 0, 0, 0].set(0)

  structure_factor = jnp.exp(-1.0j * jnp.matmul(g_vector_grid, positions.transpose()))
  structure_factor = jnp.transpose(structure_factor, axes=(3, 0, 1, 2))

  v_g *= structure_factor
  v_g = jnp.sum(v_g, axis=0)

  v_g = v_g * num_grids / vol

  return v_g


def evaluate_on_distorted_grid(
  K,
  v_loc_g: Complex[Array, "Gx Gy Gz"],
  cell_vectors: Float[Array, "3 3"],
  g_grid: Float[Array, "Gx Gy Gz 3"],
  *,
  use_nufft: bool = True,
  grid: str = "fine",
) -> Float[Array, "Nx Ny Nz"]:
  """Evaluate local potential at physical r(ξ) from the flow.

  For FDPW, V_loc must be evaluated at the physical coordinates r(ξ)
  produced by the flow, not on a uniform grid. This uses NUFFT or
  direct-sum evaluation of the Fourier series at the flow-mapped points.

  Args:
    K: LBKernels containing flow and metric information.
    v_loc_g: Local potential in reciprocal space (with num_grids/vol factor).
    cell_vectors: Unit cell vectors, shape (3, 3).
    g_grid: Reciprocal space G-vectors, shape (Gx, Gy, Gz, 3).
    use_nufft: Whether to use NUFFT (True) or direct summation (False).
    grid: Which flow grid to use: "fine" or "coarse".

  Returns:
    Local potential on the xi-grid (real space).
  """
  from fdpw.potential import _eval_fourier_field
  from .nloc import fold_points_to_cell

  R = K.R if grid == "fine" else K.R_coarse
  target_shape = tuple(int(x) for x in R.shape[:-1])
  r_flat = R.reshape(-1, R.shape[-1])
  r_flat = fold_points_to_cell(cell_vectors, r_flat)

  num_grids = int(np.prod(v_loc_g.shape))
  v_loc_flat = _eval_fourier_field(
    v_loc_g / num_grids, r_flat, g_grid, cell_vectors,
    use_nufft=use_nufft, nufft_eps=None, chunk_size=None,
  )
  v_loc_xi = v_loc_flat.reshape(target_shape)
  return jnp.real(v_loc_xi)


__all__ = [
  "alpha_z_terms",
  "potential_local_reciprocal",
  "evaluate_on_distorted_grid",
]
