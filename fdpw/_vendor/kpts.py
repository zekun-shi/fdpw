"""
K-point sampling utilities for periodic calculations.

This module provides k-point generation and manipulation functions
compatible with ASE's k-point infrastructure.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np


def make_kpts(
  nks: Sequence[int],
  lattice_vectors: np.ndarray,
  positions: np.ndarray | None = None,
  numbers: np.ndarray | None = None,
  *,
  time_reversal: bool = True,
  symprec: float = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Generate irreducible k-points with spglib symmetry reduction.

  This function uses spglib to find the irreducible Brillouin zone (IBZ)
  k-points and their weights. The k-points are returned in Cartesian
  coordinates, making the conversion from scaled to Cartesian differentiable
  with respect to lattice vectors.

  Args:
      nks: K-mesh dimensions (n1, n2, n3).
      lattice_vectors: Real-space lattice vectors, shape (3, 3) in Bohr.
      positions: Fractional atomic positions (natoms, 3). Required.
      numbers: Atomic numbers (natoms,). Required.
      time_reversal: If True, use time-reversal symmetry (k ↔ -k).
      symprec: Symmetry precision for spglib.

  Returns:
      Tuple of:
        - kpts: IBZ k-points in Cartesian (1/Bohr), shape (nkpts_ibz, 3)
        - weights: K-point weights, shape (nkpts_ibz,), sum to 1.0

  Example:
      >>> # Diamond carbon
      >>> a = 6.74  # lattice constant in Bohr
      >>> lattice = a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
      >>> positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
      >>> numbers = np.array([6, 6])
      >>> kpts, weights = make_kpts([4, 4, 4], lattice, positions, numbers)
      >>> print(f"nkpts_ibz = {len(kpts)}, sum(weights) = {weights.sum():.6f}")
      nkpts_ibz = 8, sum(weights) = 1.000000
  """
  import spglib

  if positions is None or numbers is None:
    raise ValueError("positions and numbers are required for symmetry reduction")

  nks_np = np.asarray(nks, dtype=int)

  if isinstance(lattice_vectors, np.ndarray):
    lattice_vectors_np = np.asarray(lattice_vectors, dtype=float)
  else:
    lattice_vectors_concrete = jax.lax.stop_gradient(jnp.asarray(lattice_vectors))
    lattice_vectors_np = np.asarray(lattice_vectors_concrete, dtype=float)
  positions_np = np.asarray(positions)
  numbers_np = np.asarray(numbers)

  cell = (lattice_vectors_np, positions_np, numbers_np)

  result = spglib.get_ir_reciprocal_mesh(
    nks_np.tolist(), cell, is_shift=[0, 0, 0], is_time_reversal=time_reversal, symprec=symprec
  )
  if result is None:
    result = spglib.get_ir_reciprocal_mesh(
      nks_np.tolist(),
      cell,
      is_shift=[0, 0, 0],
      is_time_reversal=time_reversal,
      symprec=symprec * 10.0,
    )
  if result is None:
    err_msg = getattr(spglib, "get_error_message", lambda: "unknown")()
    raise ValueError(
      "spglib.get_ir_reciprocal_mesh failed; "
      f"error={err_msg}; nks={nks_np.tolist()}; "
      f"lattice={lattice_vectors_np} (dtype={lattice_vectors_np.dtype}), "
      f"positions={positions_np} (dtype={positions_np.dtype}), "
      f"numbers={numbers_np} (dtype={numbers_np.dtype})"
    )
  mapping, grid = result

  grid_scaled = np.mod(grid, nks_np) / nks_np.astype(float)

  _, unique_indices = np.unique(mapping, return_index=True)
  unique_indices = np.sort(unique_indices)
  kpts_scaled = grid_scaled[unique_indices]

  unique_mapping = mapping[unique_indices]
  counts = np.bincount(mapping, minlength=len(mapping))
  weights_np = counts[unique_mapping] / len(mapping)

  kpts_scaled_jax = jnp.asarray(kpts_scaled)
  weights = jnp.asarray(weights_np)

  kpts = scaled_to_kpt(kpts_scaled_jax, lattice_vectors)

  return kpts, weights


def make_kpts_full_mesh(
  nks: Sequence[int],
  lattice_vectors: np.ndarray,
  with_gamma: bool = True,
  wrap_around: bool = True,
  dimension: int = 3,
  shift: Sequence[float] | None = None,
) -> jnp.ndarray:
  """Generate full Monkhorst-Pack k-point grid (no symmetry reduction).

  This is the basic k-point generation without symmetry reduction.
  For most production calculations, use `make_kpts()` instead which
  uses spglib for IBZ reduction.

  Args:
      nks: Number of k-points along each reciprocal lattice direction (n1, n2, n3).
      lattice_vectors: Real-space lattice vectors, shape (3, 3).
      with_gamma: If True, shift grid to include Gamma point (ignored if
          `shift` is provided).
      wrap_around: If True, wrap k-points to first Brillouin zone.
      dimension: Number of periodic dimensions (0, 1, 2, or 3). Default 3.
                 For non-periodic directions, nks is forced to 1.
      shift: Optional fractional BZ-coord offset per axis, length 3.
          When set, grid points are ``j / nks[i] + shift[i]`` for
          j = 0..nks[i]-1. ``shift`` is a direct fractional-BZ offset, so
          passing ``shift = vkloff / ngridk`` reproduces elk's mesh
          ``(j - 1 + vkloff) / ngridk`` (after 0-based re-indexing).
          Overrides the ``with_gamma`` MP choice. For non-periodic
          directions the shift component is ignored (treated as 0).
          Note: ``shift[i] * nks[i]`` must be an integer for the mesh to
          be commensurate with the nks[i]×nks[i]×nks[i] BvK supercell
          used by RSDF; ``make_kpts_with_mapping`` logs a warning when it
          is not.

  Returns:
      K-points in Cartesian coordinates (1/Bohr), shape (nkpts, 3).
  """
  nks = jnp.asarray(nks)
  lattice_vectors = jnp.asarray(lattice_vectors)

  if dimension < 3:
    nks_list = list(nks)
    for i in range(dimension, 3):
      nks_list[i] = 1
    nks = jnp.asarray(nks_list)

  if shift is None:
    shift_arr = None
  else:
    shift_arr = list(shift)
    if len(shift_arr) != 3:
      raise ValueError(f"shift must have length 3, got {len(shift_arr)}")
    for i in range(dimension, 3):
      shift_arr[i] = 0.0

  b = 2 * jnp.pi * jnp.linalg.inv(lattice_vectors).T

  ks = []
  for i in range(3):
    if shift_arr is not None:
      k_i = jnp.arange(nks[i]) / nks[i] + float(shift_arr[i])
    elif with_gamma:
      k_i = jnp.arange(nks[i]) / nks[i]
    else:
      k_i = (2 * jnp.arange(nks[i]) - nks[i] + 1) / (2 * nks[i])
    ks.append(k_i)

  k1, k2, k3 = jnp.meshgrid(ks[0], ks[1], ks[2], indexing="ij")
  kpts_frac = jnp.column_stack([k1.ravel(), k2.ravel(), k3.ravel()])

  if wrap_around:
    kpts_frac = kpts_frac - jnp.rint(kpts_frac)

  kpts = kpts_frac @ b

  return kpts


def scaled_to_kpt(kpts_frac: np.ndarray, lattice_vectors: np.ndarray) -> jnp.ndarray:
  """Convert scaled (fractional) k-points to Cartesian coordinates.

  Args:
      kpts_frac: Fractional k-points, shape (nkpts, 3).
      lattice_vectors: Lattice vectors, shape (3, 3).

  Returns:
      Cartesian k-points (1/Bohr), shape (nkpts, 3).
  """
  kpts_frac = jnp.asarray(kpts_frac)
  lattice_vectors = jnp.asarray(lattice_vectors)
  b = 2 * jnp.pi * jnp.linalg.inv(lattice_vectors).T
  return kpts_frac @ b
