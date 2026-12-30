# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Functions for dealing with beta projector functions.

This module provides spherical Bessel transform (SBT) of beta functions
for nonlocal pseudopotential calculations.
"""

from typing import List, Optional

import numpy as np
from jaxtyping import Array, Float, Int
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn


def simpson(func: np.ndarray, rab: np.ndarray) -> np.ndarray:
  """Integral of func over a radial mesh r(i), rab = dr/di (PP_RAB of a UPF file), along the last axis.

  The composite Simpson rule needs an odd number of points. For an even number it covers all but the last
  interval, which is integrated with the parabola through the last three points: (5 f_n + 8 f_(n-1) - f_(n-2)) / 12.
  """
  f = np.asarray(func, dtype=np.float64) * np.asarray(rab, dtype=np.float64)
  odd = f if f.shape[-1] % 2 else f[..., :-1]
  total = (odd[..., 0] + odd[..., -1] + 4.0 * odd[..., 1:-1:2].sum(axis=-1) + 2.0 * odd[..., 2:-1:2].sum(axis=-1)) / 3.0
  if f.shape[-1] % 2 == 0:
    total = total + (5.0 * f[..., -1] + 8.0 * f[..., -2] - f[..., -3]) / 12.0
  return total


def simpson_weights(rab: np.ndarray, r0_dropped: bool = False) -> np.ndarray:
  """Weights w_i with simpson(f, rab) == sum_i w_i f_i.

  r0_dropped: the mesh had a first point r = 0, where the integrand vanishes, and it was dropped. The weights are those of
  the full mesh at the points that are left, so the interval [0, r_1] is integrated too.
  """
  rab = np.asarray(rab, dtype=np.float64)
  if r0_dropped:
    return simpson(np.eye(len(rab) + 1), np.concatenate([rab[:1], rab]))[1:]
  return simpson(np.eye(len(rab)), rab)


def _sbt_numerical(
  r_grid: Float[Array, "r"],
  f_grid: Float[Array, "f r"],
  l: list[int],
  kmax: float,
  rab: Float[Array, "r"] | None = None,
  q_grid: Float[Array, "k"] | None = None,
  r0_dropped: bool = False,
) -> tuple[Float[Array, "k"], Float[Array, "f k"]]:
  """Numerical spherical Bessel transform.

  Computes S(f) = int_0^infty f(r) j_l(kr) r^2 dr

  Args:
    r_grid: Radial grid points.
    f_grid: Function values on radial grid, shape (nfunc, nr).
    l: Angular momenta for each function.
    kmax: Maximum k value.
    rab: UPF PP_RAB weights (dr/di). When given, Simpson quadrature is
      used (1e-9 level on the SG15 meshes); otherwise the rectangle
      rule (delta_r, last point weight 0; ~1e-6 relative).
    q_grid: Optional explicit q grid (default: linspace(1e-4, kmax, 2 nr)).

  Returns:
    Tuple of (k_grid, transformed values).
  """
  if rab is None:
    weights = np.zeros_like(r_grid)
    weights[:-1] = r_grid[1:] - r_grid[:-1]
  else:
    weights = simpson_weights(np.asarray(rab), r0_dropped=r0_dropped)

  if q_grid is None:
    g_min = 0.0001
    q_grid = np.linspace(g_min, kmax, len(r_grid) * 2)
  gr = np.outer(q_grid, r_grid)

  assert f_grid.ndim == 2 and f_grid.shape[0] == len(l), (
    "The length of l must be the same as the batch dimension of f_grid"
  )

  jn_gr = np.empty((len(l), *gr.shape))
  for i in range(len(l)):
    jn_gr[i] = spherical_jn(l[i], gr)

  output = np.einsum("lr,r,lkr,r->lk", f_grid, r_grid**2, jn_gr, weights)

  return q_grid, output


class BetaRadialTable:
  """Radial projector table beta_l(q) for one atom, built once, splined at |G+k|.

  Transformed once on a mesh of q with the step dq and interpolated for every k, so the band task needs one SBT for all k-points.
  """

  def __init__(
    self,
    r_grid: np.ndarray,
    beta_grid: np.ndarray,
    angular_momentum,
    qmax: float,
    rab: np.ndarray | None = None,
    dq: float = 0.01,
    r0_dropped: bool = False,
  ):
    r_grid = np.asarray(r_grid)
    beta_grid = np.asarray(beta_grid)
    if r_grid[0] == 0:
      r_grid = r_grid[1:]
      beta_grid = beta_grid[:, 1:]
      rab = None if rab is None else np.asarray(rab)[1:]
      r0_dropped = True
    self.l = [int(x) for x in angular_momentum]
    self.qmax = float(qmax)
    nq = int(np.ceil(self.qmax / dq)) + 4
    q_grid = np.linspace(0.0, dq * (nq - 1), nq)
    _, tab = _sbt_numerical(
      r_grid, beta_grid, self.l, self.qmax, rab=rab, q_grid=q_grid, r0_dropped=r0_dropped,
    )
    self._spline = CubicSpline(q_grid, tab, axis=1)

  def __call__(self, radius: np.ndarray) -> np.ndarray:
    """beta_l(|q|) for an array of magnitudes; shape (nbeta, *radius.shape)."""
    radius = np.asarray(radius)
    if np.max(radius) > self.qmax * (1 + 1e-12):
      raise ValueError(
        f"BetaRadialTable: |G+k| = {float(np.max(radius)):.4f} exceeds qmax = {self.qmax:.4f}"
      )
    return self._spline(radius)


def beta_sbt_single_atom(
  r_grid: Float[Array, "r"],
  nonlocal_beta_grid: Float[Array, "beta r"],
  nonlocal_angular_momentum: Int[Array, "beta"],
  g_vector_grid: Float[Array, "x y z 3"],
  kpts: Optional[Float[Array, "kpt 3"]] = None,
  r_ab: Optional[Float[Array, "r"]] = None,
  table: Optional[BetaRadialTable] = None,
  r0_dropped: bool = False,
) -> Float[Array, "kpt beta x y z"]:
  """Calculate the spherical Bessel transform of beta functions for a single atom.

  Computes beta_l(G) = int_0^infty beta(r) j_l(Gr) r^2 dr

  Args:
    r_grid: Radial grid for beta functions.
    nonlocal_beta_grid: Beta function values, shape (nbeta, nr).
    nonlocal_angular_momentum: Angular momentum for each beta function.
    g_vector_grid: Reciprocal space vectors, shape (Nx, Ny, Nz, 3).
    kpts: Optional k-points, shape (nk, 3).
    r_ab: Optional UPF PP_RAB weights -> Simpson quadrature.
    table: Optional precomputed BetaRadialTable (spline at |G+k|); when given
      the SBT is not recomputed.
    r0_dropped: the mesh started at r=0 and that point was dropped upstream
      (NormConservingPseudopotential.r_zero_dropped).

  Returns:
    Beta functions in reciprocal space, shape (nk, nbeta, Nx, Ny, Nz).
  """
  assert len(nonlocal_angular_momentum) == nonlocal_beta_grid.shape[0]
  assert r_grid.shape[0] == nonlocal_beta_grid.shape[1]

  if r_grid[0] == 0:
    r_grid = r_grid[1:]
    nonlocal_beta_grid = nonlocal_beta_grid[:, 1:]
    if r_ab is not None:
      r_ab = np.asarray(r_ab)[1:]
    r0_dropped = True

  nonlocal_angular_momentum = list(nonlocal_angular_momentum)

  if kpts is not None:
    gk_vector_grid = (
      np.expand_dims(kpts, axis=(1, 2, 3)) + np.expand_dims(g_vector_grid, 0)
    )
  else:
    gk_vector_grid = np.expand_dims(g_vector_grid, 0)

  radius = np.sqrt(np.sum(gk_vector_grid**2, axis=-1))

  if table is not None:
    beta_sbt = table(radius)
  else:
    k, beta_k = _sbt_numerical(
      r_grid, nonlocal_beta_grid, l=nonlocal_angular_momentum, kmax=np.max(radius),
      rab=None if r_ab is None else np.asarray(r_ab), r0_dropped=r0_dropped,
    )
    beta_sbt = CubicSpline(k, beta_k, axis=1)(radius)
  beta_sbt = np.swapaxes(beta_sbt, 0, 1)

  return beta_sbt


def beta_sbt_grid(
  r_grid: List[Float[Array, "r"]],
  nonlocal_beta_grid: List[Float[Array, "beta r"]],
  nonlocal_angular_momentum: List[List[int]],
  g_vector_grid: Float[Array, "x y z 3"],
  kpts: Optional[Float[Array, "kpt 3"]] = None,
  r_ab: Optional[List[Float[Array, "r"]]] = None,
  tables: Optional[List[BetaRadialTable]] = None,
  r_zero_dropped: Optional[List[bool]] = None,
) -> List[Float[Array, "kpt beta x y z"]]:
  """Calculate the spherical Bessel transform of beta functions for multiple atoms.

  Args:
    r_grid: List of radial grids per atom.
    nonlocal_beta_grid: List of beta values per atom.
    nonlocal_angular_momentum: List of angular momenta per atom.
    g_vector_grid: Reciprocal space vectors, shape (Nx, Ny, Nz, 3).
    kpts: Optional k-points, shape (nk, 3).
    r_ab: Optional list of UPF PP_RAB weights per atom (Simpson quadrature).
    tables: Optional list of BetaRadialTable per atom (built once).

  Returns:
    List of beta functions in reciprocal space per atom.
  """
  output = []
  n = len(r_grid)
  for i in range(n):
    output.append(
      beta_sbt_single_atom(
        r_grid[i], nonlocal_beta_grid[i], nonlocal_angular_momentum[i], g_vector_grid, kpts,
        r_ab=None if r_ab is None else r_ab[i],
        table=None if tables is None else tables[i],
        r0_dropped=False if r_zero_dropped is None else bool(r_zero_dropped[i]),
      )
    )
  return output


def build_beta_tables(ncpp, qmax: float, dq: float = 0.01) -> List[BetaRadialTable]:
  """One BetaRadialTable per atom of `ncpp`, valid for |G+k| <= qmax."""
  rzd = getattr(ncpp, "r_zero_dropped", None)
  return [
    BetaRadialTable(ncpp.r_grid[i], ncpp.nonlocal_beta_grid[i], ncpp.nonlocal_angular_momentum[i],
                    qmax, rab=ncpp.r_ab[i], dq=dq,
                    r0_dropped=False if rzd is None else bool(rzd[i]))
    for i in range(len(ncpp.r_grid))
  ]


__all__ = [
  "simpson",
  "simpson_weights",
  "BetaRadialTable",
  "build_beta_tables",
  "beta_sbt_single_atom",
  "beta_sbt_grid",
]
