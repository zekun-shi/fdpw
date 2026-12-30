"""Hamann's REAL-SPACE evaluation of the Kleinman-Bylander projectors on the xi mesh.

Phys. Rev. B 51, 9508 (1995), the paragraph after Eq. (9):

  "The potential v_l is nonzero only within a sphere surrounding each atom. ...
   The efficient way to evaluate Eq. (9) is to first scan the xi FFT mesh,
   identifying which atoms have nonzero v_l overlapping each corresponding x mesh
   point, evaluating beta_l, u_l, and g^{...} and storing their products."

The production path (`nloc.evaluate_beta_on_xi_grid`) instead reconstructs beta at
r(xi) from its own reciprocal-space representation,

    beta(r) ~ sum_{G in coarse box} beta_G e^{iG.r},

which is a BAND-LIMITED approximation of a compactly supported, sharp radial
function on a grid with zero spectral headroom (freq_mask_method: cubic fills the
whole coarse FFT cube).  That truncation is invisible at the identity map -- there
the discrete Parseval sum makes the truncated projector the *exact* answer for a
plane-wave trial function -- but at a distorted map r(xi) it replaces beta by a
different function, and the flow optimizer can harvest the difference.

This module evaluates the projector directly:

    beta_xi[k, (a,i), m, xi] = (-1)^{l_i} * Omega * e^{-i k . r_id(xi)}
                               * sum_L beta_{a,i}(|r(xi) - R_a - L|)
                                 Y_{l_i m}(r(xi) - R_a - L) e^{i k . L}

with r_id(xi) = A^T xi / 2pi (Hamann's identity map, the same convention the
Fourier path's `bloch_phase` establishes: k . r_id(xi) = k_xi . xi).  The prefactor
(-1)^l * Omega reproduces exactly what the Fourier path produces via Poisson
summation, so `energy_nonlocal` / `hamiltonian_nonlocal` need no change:

    sum_G beta_G e^{iG.r} = (-1)^l Omega e^{-ik.r} sum_L beta(r-R-L) e^{ik.L}

(see the derivation note in nloc.energy_nonlocal).

Design choices
--------------
* HARD spherical cutoff evaluated at EVERY mesh point, not Hamann's neighbour
  list.  (a) The ONCV/UPF radial projector is identically zero at and beyond its
  own cutoff radius, so a hard mask introduces no discontinuity that a smooth
  taper would have to repair; the cutoff used here is widened until the tabulated
  |beta| is genuinely below `rel_thresh` (the SG15 Si p channel is still 1.3e-5
  at the radius its own header declares).  (b) A neighbour list is a
  data-dependent gather: it would have to be rebuilt whenever the flow moves a
  mesh point across a sphere boundary, which breaks jit and silently drops the
  boundary term from d E_nl / d(flow params).  The mask is a `jnp.where` on a
  traced distance, so the whole evaluation stays one jit-able expression that is
  differentiable through r(xi).
* The lattice sum runs over a STATIC set of image offsets around the
  minimum-image cell of each (point, atom) pair, sized from the cutoff and the
  cell so that every image with nonzero beta is included.  `jnp.round` on the
  reduced displacement is piecewise constant, so it contributes no gradient --
  which is correct, because the full lattice sum is continuous.
* The radial table is resampled once onto a uniform mesh (cubic spline of the
  native UPF mesh, spacing refined by `refine`) so that the per-point interval
  index is a floor division instead of a binary search.  For SG15 the native mesh
  is already uniform at dr = 0.01 bohr, so this is exact up to the re-spline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

FOURPI = 4.0 * np.pi


def real_ylm_cartesian(l_max: int, u: jnp.ndarray) -> jnp.ndarray:
  """Real Y_lm(u_hat) for l = 0..l_max in the m-ordering of this package, from a UNIT vector.

  Written out in Cartesian components rather than routed through
  `spherical.batch_sph_harm_real`: the latter goes through
  `cartesian_to_spherical`, whose `arccos(z/r)` has an infinite derivative at the
  poles.  Every projector sphere contains mesh points on its own z axis, and here
  (unlike the reciprocal-space path) we differentiate through the argument.

  m-ordering matches `nloc._compute_spherical_harmonics`: slot j of the last axis
  holds m = j - l for j = 0..2l, and slots j > 2l are zero.

  Args:
    l_max: maximum angular momentum (<= 3).
    u: unit vectors, shape (..., 3).  Pass the zero vector for r = 0; every l >= 1
      entry then evaluates to 0 (which is right, since beta_l(0) = 0 there).

  Returns:
    Array of shape (l_max + 1, ..., 2 l_max + 1).
  """
  if l_max > 3:
    raise NotImplementedError(
      f"real_ylm_cartesian supports l <= 3, got l_max = {l_max}. Extend the "
      "Cartesian table (and pin it against spherical.batch_sph_harm_real) before "
      "using the real-space projector path for f/g projectors."
    )
  x, y, z = u[..., 0], u[..., 1], u[..., 2]
  batch = u.shape[:-1]
  m_max = 2 * l_max + 1
  out = jnp.zeros((l_max + 1,) + batch + (m_max,), dtype=u.dtype)

  out = out.at[0, ..., 0].set(jnp.full(batch, 1.0 / np.sqrt(FOURPI), dtype=u.dtype))

  if l_max >= 1:
    c1 = np.sqrt(3.0 / FOURPI)
    out = out.at[1, ..., 0].set(c1 * y)
    out = out.at[1, ..., 1].set(c1 * z)
    out = out.at[1, ..., 2].set(c1 * x)

  if l_max >= 2:
    c2 = np.sqrt(15.0 / FOURPI)
    out = out.at[2, ..., 0].set(c2 * x * y)
    out = out.at[2, ..., 1].set(c2 * y * z)
    out = out.at[2, ..., 2].set(np.sqrt(5.0 / (16.0 * np.pi)) * (3.0 * z * z - 1.0 * (x * x + y * y + z * z)))
    out = out.at[2, ..., 3].set(c2 * x * z)
    out = out.at[2, ..., 4].set(0.5 * c2 * (x * x - y * y))

  if l_max >= 3:
    rr = x * x + y * y + z * z
    out = out.at[3, ..., 0].set(np.sqrt(35.0 / (32.0 * np.pi)) * y * (3.0 * x * x - y * y))
    out = out.at[3, ..., 1].set(np.sqrt(105.0 / FOURPI) * x * y * z)
    out = out.at[3, ..., 2].set(np.sqrt(21.0 / (32.0 * np.pi)) * y * (5.0 * z * z - rr))
    out = out.at[3, ..., 3].set(np.sqrt(7.0 / (16.0 * np.pi)) * z * (5.0 * z * z - 3.0 * rr))
    out = out.at[3, ..., 4].set(np.sqrt(21.0 / (32.0 * np.pi)) * x * (5.0 * z * z - rr))
    out = out.at[3, ..., 5].set(np.sqrt(105.0 / (16.0 * np.pi)) * z * (x * x - y * y))
    out = out.at[3, ..., 6].set(np.sqrt(35.0 / (32.0 * np.pi)) * x * (x * x - 3.0 * y * y))

  return out


@dataclass
class AtomBetaTable:
  """Uniform-mesh cubic-spline table of one atom's radial projectors.

  Attributes:
    coeff: (nbeta, 4, n_seg) spline coefficients, scipy ordering (cubic first),
      polynomial argument (r - i*dr).
    dr: uniform node spacing (bohr).
    n_seg: number of spline intervals.
    r_cut: (nbeta,) per-projector cutoff radius (bohr); beta is taken as 0 beyond.
    ell: (nbeta,) angular momenta.
  """
  coeff: jnp.ndarray
  dr: float
  n_seg: int
  r_cut: jnp.ndarray
  ell: np.ndarray


@dataclass
class RealSpaceBetaTables:
  """Everything the real-space evaluator needs; built once, closed over in jit.

  Attributes:
    positions: (natom, 3) Cartesian atom positions (the SAME array handed to
      `potential_nonlocal_psi_reciprocal`).
    cell: (3, 3) lattice vectors as ROWS (r = reduced @ cell).
    tables: one AtomBetaTable per atom, in the atom order of `positions` (which
      is the beta-concatenation order of `NonlocalProjectors.beta_proj_g`).
    offsets: (n_img, 3) integer lattice-image offsets around the minimum image.
    l_max: max angular momentum over all atoms (sets the m axis length).
    vol: |det(cell)|.
  """
  positions: jnp.ndarray
  cell: jnp.ndarray
  tables: List[AtomBetaTable]
  offsets: np.ndarray
  l_max: int
  vol: float

  @property
  def n_beta_total(self) -> int:
    return int(sum(t.ell.shape[0] for t in self.tables))


def _resolve_cutoff(
  r: np.ndarray, beta: np.ndarray, declared, rel_thresh: float, label: str
) -> float:
  """Cutoff radius for one radial projector.

  Starts from the UPF `cutoff_radius` when the file carries a usable one, then
  widens it until the tabulated |beta| has genuinely fallen below
  `rel_thresh * max|beta|` -- the SG15 Si p channels are still 1.3e-5 relative at
  the radius their own header declares.  With no usable declared value the whole
  determination is that threshold scan.  The value used is logged either way.
  """
  amp = float(np.max(np.abs(beta)))
  if amp <= 0.0:
    return 0.0
  small = np.abs(beta) <= rel_thresh * amp
  above = np.flatnonzero(~small)
  r_thresh = float(r[-1]) if above.size == 0 else float(r[min(above[-1] + 1, len(r) - 1)])

  rc_decl = None
  try:
    if declared is not None:
      v = float(declared)
      if v > 0.0:
        rc_decl = v
  except (TypeError, ValueError):
    rc_decl = None

  if rc_decl is None:
    logging.info(
      "[ncpp_beta_realspace] %s: no usable UPF cutoff_radius; using r_cut = %.4f bohr "
      "(|beta| < %.1e of peak beyond it)", label, r_thresh, rel_thresh,
    )
    return r_thresh
  if r_thresh > rc_decl:
    logging.info(
      "[ncpp_beta_realspace] %s: UPF cutoff_radius %.4f bohr still carries "
      "|beta|/peak = %.2e; widened to r_cut = %.4f bohr", label, rc_decl,
      float(np.max(np.abs(beta[r >= rc_decl]))) / amp if np.any(r >= rc_decl) else 0.0,
      r_thresh,
    )
    return r_thresh
  logging.info(
    "[ncpp_beta_realspace] %s: r_cut = %.4f bohr (UPF cutoff_radius)", label, rc_decl
  )
  return rc_decl


def _declared_cutoffs(ncpp, ia: int, nbeta: int) -> Sequence:
  """Per-projector declared cutoff radii, tolerating the loader's shapes.

  `NormConservingPseudopotential.create` stores `beta_i["cutoff_radius"]` from the
  LAST beta of the file, as the raw XML string; synthetic pseudopotentials built
  in tests store a list of floats.  Both are accepted, as is a missing entry.
  """
  try:
    val = ncpp.nonlocal_beta_cutoff_radius[ia]
  except (AttributeError, IndexError, TypeError):
    return [None] * nbeta
  if isinstance(val, (list, tuple, np.ndarray)):
    vals = list(val)
    if len(vals) < nbeta:
      vals = vals + [None] * (nbeta - len(vals))
    return vals[:nbeta]
  return [val] * nbeta


def build_beta_realspace_tables(
  ncpp,
  positions,
  cell_vectors,
  *,
  rel_thresh: float = 1e-8,
  refine: int = 4,
  max_nodes: int = 400_000,
) -> RealSpaceBetaTables:
  """Build the per-atom radial spline tables and the image list.

  Args:
    ncpp: NormConservingPseudopotential (r_grid / nonlocal_beta_grid /
      nonlocal_angular_momentum are per ATOM, matching `positions`).
    positions: (natom, 3) Cartesian atom positions.
    cell_vectors: (3, 3) lattice vectors as rows.
    rel_thresh: |beta| / peak below which the projector is treated as zero when
      resolving the cutoff radius.
    refine: uniform-mesh refinement factor over the native radial spacing.
    max_nodes: safety cap on the uniform mesh size.

  Returns:
    RealSpaceBetaTables.
  """
  A = np.asarray(cell_vectors, dtype=np.float64)
  pos = np.asarray(positions, dtype=np.float64)
  natom = pos.shape[0]
  if len(ncpp.r_grid) != natom:
    raise ValueError(
      f"ncpp radial data has {len(ncpp.r_grid)} entries but {natom} atoms; the "
      "NCPP container is per-atom in this code path."
    )

  tables: List[AtomBetaTable] = []
  l_max = 0
  rc_global = 0.0
  for ia in range(natom):
    r = np.asarray(ncpp.r_grid[ia], dtype=np.float64)
    betas = np.asarray(ncpp.nonlocal_beta_grid[ia], dtype=np.float64)
    ell = np.asarray(ncpp.nonlocal_angular_momentum[ia], dtype=int).reshape(-1)
    nbeta = betas.shape[0]
    if r[0] == 0.0:
      r, betas = r[1:], betas[:, 1:]
    declared = _declared_cutoffs(ncpp, ia, nbeta)

    rcs = np.array([
      _resolve_cutoff(r, betas[ib], declared[ib], rel_thresh,
                      f"atom {ia} beta {ib} (l={int(ell[ib])})")
      for ib in range(nbeta)
    ])
    rc_atom = float(np.max(rcs)) if nbeta else 0.0

    inside = r <= max(rc_atom, r[0])
    dr_native = float(np.min(np.diff(r[inside]))) if int(np.sum(inside)) > 1 else float(r[1] - r[0])
    n_seg = int(min(max_nodes, max(16, np.ceil(rc_atom / (dr_native / max(1, refine))))))
    dr = rc_atom / n_seg if rc_atom > 0 else 1.0
    nodes = dr * np.arange(n_seg + 1)

    coeff = np.zeros((nbeta, 4, n_seg))
    for ib in range(nbeta):
      vals = CubicSpline(r, betas[ib], extrapolate=True)(np.clip(nodes, 0.0, r[-1]))
      vals = np.where(nodes > rcs[ib], 0.0, vals)
      cs = CubicSpline(nodes, vals)
      coeff[ib] = cs.c

    tables.append(AtomBetaTable(
      coeff=jnp.asarray(coeff), dr=float(dr), n_seg=int(n_seg),
      r_cut=jnp.asarray(rcs), ell=ell,
    ))
    l_max = max(l_max, int(np.max(ell)) if ell.size else 0)
    rc_global = max(rc_global, rc_atom)

  Ainv = np.linalg.inv(A)
  w = np.linalg.norm(Ainv, axis=0)
  nrange = np.floor(0.5 + rc_global * w + 1e-12).astype(int)
  grids = [np.arange(-int(n), int(n) + 1) for n in nrange]
  offsets = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, A.shape[0])
  logging.info(
    "[ncpp_beta_realspace] r_cut(max) = %.4f bohr -> %d lattice images per point "
    "(offset range %s), l_max = %d",
    rc_global, offsets.shape[0], list(nrange), l_max,
  )

  return RealSpaceBetaTables(
    positions=jnp.asarray(pos), cell=jnp.asarray(A), tables=tables,
    offsets=offsets.astype(np.int64), l_max=int(l_max),
    vol=float(abs(np.linalg.det(A))),
  )


def _eval_radial(table: AtomBetaTable, dist: jnp.ndarray) -> jnp.ndarray:
  """beta_i(dist) for every projector of one atom; 0 beyond each projector's cutoff.

  Args:
    table: AtomBetaTable.
    dist: (npts,) distances.

  Returns:
    (nbeta, npts).
  """
  t = dist / table.dr
  idx = jnp.clip(jnp.floor(t).astype(jnp.int32), 0, table.n_seg - 1)
  dx = dist - idx.astype(dist.dtype) * table.dr
  c = table.coeff[:, :, idx]
  val = ((c[:, 0] * dx + c[:, 1]) * dx + c[:, 2]) * dx + c[:, 3]
  return jnp.where(dist[None, :] < table.r_cut[:, None], val, 0.0)


def evaluate_beta_realspace(
  tables: RealSpaceBetaTables,
  K,
  kpts,
  *,
  grid: str = "coarse",
):
  """Hamann Eq. 9 projectors on the xi mesh, shape (kpt, nbeta, m, *grid_shape).

  Drop-in replacement for `nloc.evaluate_beta_on_xi_grid`: same normalisation,
  same m-ordering, same Bloch-phase convention, so `energy_nonlocal` and
  `hamiltonian_nonlocal` consume it unchanged.

  Args:
    tables: from `build_beta_realspace_tables`.
    K: LBKernels (R_coarse / R supply r(xi)).
    kpts: (nk, 3) Cartesian k-points, in the order of the projector container.
    grid: "coarse" or "fine".

  Returns:
    Complex array (nk, nbeta_total, 2*l_max+1, *grid_shape).
  """
  from fdpw.grids import r_vectors

  if grid == "coarse":
    R = K.R_coarse
  elif grid == "fine":
    R = K.R
  else:
    raise ValueError(f"grid must be 'coarse' or 'fine', got {grid!r}")

  target_shape = tuple(int(x) for x in R.shape[:-1])
  dim = int(R.shape[-1])
  r_pts = R.reshape(-1, dim)
  npts = r_pts.shape[0]

  A = jnp.asarray(tables.cell, dtype=r_pts.dtype)
  Ainv = jnp.linalg.inv(A)
  kpts = jnp.asarray(kpts, dtype=r_pts.dtype).reshape(-1, dim)
  nk = kpts.shape[0]

  k_xi = kpts @ A.T / (2.0 * jnp.pi)
  xi_pts = r_vectors(jnp.eye(dim) * (2.0 * jnp.pi), target_shape).reshape(-1, dim)
  bloch = jnp.exp(-1j * (xi_pts @ k_xi.T))

  m_max = 2 * tables.l_max + 1
  offsets = jnp.asarray(tables.offsets, dtype=r_pts.dtype)
  ph_off = jnp.exp(2j * jnp.pi * (offsets @ k_xi.T))

  blocks = []
  for ia, table in enumerate(tables.tables):
    nbeta = table.ell.shape[0]
    d0 = r_pts - tables.positions[ia][None, :]
    n0 = jnp.round(d0 @ Ainv)
    ph0 = jnp.exp(2j * jnp.pi * (n0 @ k_xi.T))

    acc = jnp.zeros((nk, nbeta, m_max, npts), dtype=bloch.dtype)
    for io in range(offsets.shape[0]):
      d = d0 - (n0 + offsets[io][None, :]) @ A
      d2 = jnp.sum(d * d, axis=-1)
      nz = d2 > 0.0
      dist = jnp.where(nz, jnp.sqrt(jnp.where(nz, d2, 1.0)), 0.0)
      uvec = d / jnp.where(nz, dist, 1.0)[:, None]
      y = real_ylm_cartesian(tables.l_max, uvec)
      y_b = jnp.transpose(y[table.ell], (0, 2, 1))
      b = _eval_radial(table, dist)
      contrib = b[:, None, :] * y_b
      acc = acc + ph_off[io][:, None, None, None] * contrib[None]

    sign = jnp.asarray((-1.0) ** table.ell, dtype=r_pts.dtype)
    acc = acc * ph0.T[:, None, None, :] * bloch.T[:, None, None, :]
    acc = acc * (tables.vol * sign)[None, :, None, None]
    blocks.append(acc)

  beta_xi = jnp.concatenate(blocks, axis=1)
  return beta_xi.reshape((nk, beta_xi.shape[1], m_max) + target_shape)


__all__ = [
  "AtomBetaTable",
  "RealSpaceBetaTables",
  "real_ylm_cartesian",
  "build_beta_realspace_tables",
  "evaluate_beta_realspace",
]
