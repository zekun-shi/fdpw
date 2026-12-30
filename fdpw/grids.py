# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""
Grid containers and builders for FDPW tasks.

Provides a unified Grids dataclass to cache precomputed meshes and
wavevector grids so that hot paths (e.g., lb_quadratic) don't rebuild
them inside JITted functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from jaxtyping import Array, Float


@dataclass
class Grids:
  """Container for common grids used across FDPW components.

  Fields are optional so tasks can populate what they need without
  forcing the rest to be constructed.
  """

  xi_grid: Float[Array, "... d"] | None = None
  r_grid: Float[Array, "... d"] | None = None

  G_grid_coarse: Float[Array, "... d"] | None = None
  G_grid_fine: Float[Array, "... d"] | None = None

  R_ewald_grid: Float[Array, "nR d"] | None = None
  G_ewald_grid: Float[Array, "... d"] | None = None


def build_fft_grids(
  grid_shape_coarse: tuple[int, ...], fine_grid_shape: tuple[int, ...], dim: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """
  Build ξ-cell Fourier wavevector grids for both base and embed shapes.

  Note that since ξ-cell is fixed to [0, 2π)^d, these grids are invariant
  to actual geometry and depend only on shape and dimension.

  Args:
    grid_shape: Base FFT grid (N^d)
    fine_grid_shape: Embedded circulant grid ((2N-1)^d)
    dim: Spatial dimension (2 or 3)

  Returns:
    Tuple of (G_grid_coarse, G_grid_fine)
  """
  xi_cell_vectors = np.eye(dim) * 2 * np.pi
  G_grid_coarse = g_vectors(xi_cell_vectors, grid_shape_coarse)
  G_grid_fine = g_vectors(xi_cell_vectors, fine_grid_shape)
  return G_grid_coarse, G_grid_fine


def basis_ecut_auto(cell_vectors, grid_shape_coarse) -> float:
  """Largest spherical cutoff whose basis fits the coarse index box (Hartree).

  E_cut = G_max^2 / 2 with G_max = inscribed_sphere_radius(cell, N): for an fcc primitive
  cell this is pi^2 N^2 / a^2 (37 % of the N^3 box).
  """
  g = inscribed_sphere_radius(cell_vectors, grid_shape_coarse)
  return 0.5 * g * g


def snap_coordinate_cutoff(cell_vectors, grid_n: int, ratio: float, basis_ecut=None,
                           label: str = "coordinate") -> tuple[float, dict]:
  """r x basis E_cut, snapped to the midpoint between the two shells of |G|^2/2 around it.

  The coordinate cutoff of a map is a fraction r of the basis cutoff; snapping to the
  middle of a shell gap means rounding can neither add nor drop a shell. basis_ecut None
  means basis_ecut_auto for the (N, N, N) grid. Returns (E_cut of the map in Ha, details).
  """
  A = np.asarray(cell_vectors, dtype=np.float64)
  N = int(grid_n)
  Eb = float(basis_ecut) if basis_ecut is not None else basis_ecut_auto(A, (N,) * A.shape[0])
  target = float(ratio) * Eb
  B = 2.0 * np.pi * np.linalg.inv(A).T
  nmax = int(np.ceil(np.sqrt(2.0 * target) * np.max(np.linalg.norm(A, axis=1)) / (2 * np.pi))) + 2
  ax = np.arange(-nmax, nmax + 1)
  nn = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
  E = 0.5 * np.sum((nn @ B) ** 2, axis=1)
  shells = np.unique(np.round(E[E > 1e-12], 9))
  below = shells[shells <= target]
  above = shells[shells > target]
  if below.size == 0:
    raise ValueError(
      f"{label}_ecut_ratio={ratio}: r x E_cut = {target:.4f} Ha is below the first star shell "
      f"{shells[0]:.4f} Ha"
    )
  ecut = 0.5 * (float(below[-1]) + float(above[0]))
  return ecut, {"basis_ecut": Eb, "target": target, "shell_below": float(below[-1]),
                "shell_above": float(above[0])}


def make_frequency_mask(
  grid_shape_coarse: tuple[int, int, int],
  mode: str = "cubic",
  *,
  cell_vectors=None,
  ecut: float | None = None,
) -> jnp.ndarray:
  """Construct a frequency-domain mask over the base FFT grid.

  Args:
    grid_shape_coarse: base FFT grid shape (N, N, N)
    mode: one of {"cubic", "spherical_crop", "ecut_sphere"}
    cell_vectors, ecut: for "ecut_sphere" only. The basis index n (an integer vector on
      the xi torus) is kept when the plane wave it becomes under the identity map has
      1/2 |n B|^2 < ecut, B = 2 pi A^{-T}: a sphere in PHYSICAL reciprocal space, so the
      basis is invariant under the point group of the cell (the index-space
      "spherical_crop" ball is not, for non-orthogonal cells). The sphere is
      k-independent (|G|, not |G + k|), so every k-point has the same basis. ecut None
      means basis_ecut_auto (the largest sphere inside the index box). The comparison
      is strict with a relative tolerance, so a shell of symmetry-equivalent vectors
      lying exactly on the cutoff is excluded as a whole.

  Returns:
    Boolean mask array with shape `grid_shape_coarse`.
  """
  if mode == "cubic":
    return jnp.ones(grid_shape_coarse, dtype=bool)
  if mode == "ecut_sphere":
    if cell_vectors is None:
      raise ValueError("freq_mask_method=ecut_sphere needs the cell vectors")
    A = np.asarray(cell_vectors, dtype=np.float64)
    shape = tuple(int(x) for x in grid_shape_coarse)
    e_box = basis_ecut_auto(A, shape)
    e = e_box if ecut is None else float(ecut)
    if e > e_box * (1.0 + 1e-12):
      raise ValueError(
        f"basis_ecut={e:.6f} Ha does not fit the coarse grid {shape} (largest sphere "
        f"inside it: {e_box:.6f} Ha); raise grid_shape_coarse"
      )
    return jnp.asarray(reciprocal_sphere_mask(A, shape, radius=float(np.sqrt(2.0 * e))))
  if mode == "spherical_crop":
    nx, ny, nz = grid_shape_coarse
    gx = jnp.fft.fftfreq(nx, d=1.0 / nx)
    gy = jnp.fft.fftfreq(ny, d=1.0 / ny)
    gz = jnp.fft.fftfreq(nz, d=1.0 / nz)
    X, Y, Z = jnp.meshgrid(gx, gy, gz, indexing="ij")
    r2 = X**2 + Y**2 + Z**2
    rmax = float(min((nx - 1) // 2, (ny - 1) // 2, (nz - 1) // 2))
    return r2 <= (rmax**2 + 1e-8)
  raise ValueError(f"Unknown mask mode: {mode}")


_R_GRID_FOLD_MODE = "uniform"


def set_r_grid_fold_mode(mode: str) -> None:
  """Set the default fold for real-space grids: uniform, lattice or none."""
  global _R_GRID_FOLD_MODE
  if mode not in ("uniform", "lattice", "none"):
    raise ValueError(f"set_r_grid_fold_mode: unknown mode {mode!r}")
  _R_GRID_FOLD_MODE = mode


def get_r_grid_fold_mode() -> str:
  return _R_GRID_FOLD_MODE


def post_proc_r_grid(
  A: jnp.ndarray, r_vector_grid: jnp.ndarray, mode: str | None = None
) -> jnp.ndarray:
  """Fold real-space grid points back into the canonical unit cell.

  Three behaviours, selected by `mode` or by `set_r_grid_fold_mode`:

  `uniform` (default): if any reduced coordinate drops below
  -0.5, translate the WHOLE grid by `mod(min_reduced, -0.5)` times (a1+a2+a3). A uniform
  grid sits exactly at -0.5 and never triggers it, so plane waves are untouched. A warped
  grid does trigger it, and then the shift is a FRACTION of a body diagonal rather than a
  lattice vector: it moves the quadrature points relative to the nuclei instead of folding
  them, so it changes the system being solved and breaks the site symmetry of the
  discretized energy.

  `lattice`: fold each point individually by a lattice vector. Exact, because everything
  evaluated on this grid is lattice-periodic, and it commutes with the space group.

  `none`: leave the grid alone.
  """
  if mode is None:
    mode = _R_GRID_FOLD_MODE
  if mode == "none":
    return r_vector_grid
  dim = int(A.shape[0])
  coeffs = r_vector_grid @ jnp.linalg.inv(A)

  if mode == "lattice":
    shift = jnp.round(coeffs)
    return r_vector_grid - shift @ A

  if mode != "uniform":
    raise ValueError(f"post_proc_r_grid: unknown mode {mode!r}")

  minc = jnp.min(coeffs)

  def _apply_correction(rg: jnp.ndarray) -> jnp.ndarray:
    correction = (A.T @ jnp.ones(dim)) * jnp.mod(minc, -0.5)
    return rg - correction

  return jax.lax.cond(minc < -0.5, _apply_correction, lambda rg: rg, r_vector_grid)


def _vector_grid(
  basis: Float[Array, " d"], grid_sizes, normalize: bool = False
) -> Float[Array, "x y z d"]:
  dim = len(grid_sizes)
  assert basis.shape[0] == basis.shape[1] == dim
  components = []
  for i in range(dim):
    shape = (*((grid_sizes[i] if _ == i else 1) for _ in range(dim)), dim)
    fftfreq = jnp.fft.fftfreq(grid_sizes[i], 1 if normalize else 1 / grid_sizes[i])
    components.append(jnp.reshape(jnp.outer(fftfreq, basis[i]), shape))
  return sum(components)


def r_vectors(cell_vectors: Float[Array, "3 3"], grid_sizes) -> Float[Array, "x y z 3"]:
  return _vector_grid(cell_vectors, grid_sizes, normalize=True)


def g_vectors(cell_vectors: Float[Array, "3 3"], grid_sizes) -> Float[Array, "x y z 3"]:
  b = 2 * jnp.pi * jnp.linalg.inv(cell_vectors).T
  return _vector_grid(b, grid_sizes)


def inscribed_sphere_radius(cell_vectors, grid_shape) -> float:
  """Largest |G| such that every reciprocal vector shorter than it lies in the index box.

  The FFT index box of size M_i holds integer indices |n_i| < M_i / 2 (for even M_i the
  extra -M_i/2 plane is excluded by symmetry). n_i = G . a_i / (2 pi), so |G| < pi M_i / |a_i|
  for every i guarantees |n_i| < M_i / 2. For an fcc primitive cell (|a_i| = a / sqrt 2)
  the radius is sqrt(2) pi M / a and E_cut = G^2 / 2 = pi^2 M^2 / a^2.
  """
  A = np.asarray(cell_vectors, dtype=np.float64)
  M = np.asarray(tuple(int(x) for x in grid_shape), dtype=np.float64)
  return float(np.min(np.pi * M / np.linalg.norm(A, axis=1)))


def reciprocal_sphere_mask(cell_vectors, grid_shape, radius: float | None = None, *, rel_tol: float = 1e-9):
  """Boolean mask of the FFT reciprocal grid (zero-first) keeping |G| < radius.

  radius defaults to inscribed_sphere_radius, the largest sphere inside the box. A whole
  shell of symmetry-equivalent vectors shares one |G|^2 to rounding, so the relative
  tolerance treats every member of a shell the same way (a shell exactly on the radius
  is excluded as a whole), which keeps the mask invariant under the point group.
  """
  A = np.asarray(cell_vectors, dtype=np.float64)
  shape = tuple(int(x) for x in grid_shape)
  if radius is None:
    radius = inscribed_sphere_radius(A, shape)
  B = 2.0 * np.pi * np.linalg.inv(A).T
  axes = [np.rint(np.fft.fftfreq(n) * n) for n in shape]
  n = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
  G = n @ B
  G2 = np.sum(G * G, axis=-1)
  return G2 < radius * radius * (1.0 - rel_tol)
