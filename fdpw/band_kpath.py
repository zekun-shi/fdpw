"""Explicit k-point lists for the band task, and their conversion to the task's k_xi.

Pure numpy (no JAX, no ASE), so the band scorer and the tests can import it on any host.

Conventions. The lattice vectors are the ROWS of A (bohr), as in the xyz `Lattice=` field
and Elk's `avec` block (scaled by `scale`). The reciprocal vectors are the rows of
B = 2 pi inv(A)^T, so a_i . b_j = 2 pi delta_ij. A fractional k-point f has the Cartesian
wave vector k = f @ B (1/bohr). Every k-list this module reads or builds is fractional in
that basis, which is also the convention of the k-points in Elk's input.

The band task's operator acts on plane waves exp(i (G + k_xi) . xi) on the 2 pi torus,
with integer G. Two maps from f to k_xi are in the code (frac_to_k_xi):

  row     k_xi = k @ A^T / 2 pi = f. A lattice translation R = n @ A (rows) moves xi by
          2 pi n and multiplies the plane wave by exp(2 pi i f . n) = exp(i k . R), the
          Bloch condition. This is what _get_k_path, the ground state's kpts_xi
          (kpts_cart @ A^T / 2 pi) and fdpw.grids.g_vectors use.
  column  k_xi = k @ A / 2 pi = f @ inv(A)^T @ A. The identity flow is r = (A / 2 pi) xi
          with xi a column vector, so exp(i q . r) = exp(i k_xi . xi) needs
          q = 2 pi A^{-T} k_xi, and |q|^2 = k_xi^T (2 pi)^2 (A^T A)^{-1} k_xi is the
          kinetic metric of identity_lb_kernels. In this convention the lattice
          translations are the COLUMNS of A.

The two agree exactly when A is symmetric (for example fcc and simple cubic in the
standard setting). On any other cell they differ by O(1), and the task's operator (column)
and its labelling of lattice translations (row) disagree, so explicit k-lists refuse such a
cell (check_k_xi_conventions) instead of silently picking one of them.

Elk's band path (elk_plot1d). A path of np points through nv vertices has np - nv points inside
the segments. They are shared out one segment after the other in proportion to the lengths, so
a calculation here has its k-points at the places of Elk's band plot.
"""

from __future__ import annotations

import json
import re

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ELK_NPP1D = 301


_GAMMA_NAMES = {"g", "gamma", "\\gamma", "$\\gamma$", "\u03b3"}
_PLACEHOLDER_LABEL = re.compile(r"^V\d+$")


def normalize_label(label) -> str:
  """One vertex label: stripped, the zone centre as "G", "" for none or a V<i> placeholder."""
  if label is None:
    return ""
  t = str(label).strip()
  if t.lower() in _GAMMA_NAMES:
    return "G"
  return "" if _PLACEHOLDER_LABEL.match(t) else t


def parse_labels(labels) -> list[str] | None:
  """Vertex labels from a string or a sequence; None stays None.

  A string with commas or whitespace is split on them ("L, G, X" or "L G GAMMA"), any other
  string is one label per character ("LGXWKG"). Every label goes through normalize_label.
  """
  if labels is None:
    return None
  if isinstance(labels, str):
    parts = (re.split(r"[,\s]+", labels.strip()) if re.search(r"[,\s]", labels.strip())
             else list(labels.strip()))
    return [normalize_label(x) for x in parts if x != ""]
  return [normalize_label(x) for x in labels]


def reciprocal_rows(A) -> np.ndarray:
  """B = 2 pi inv(A)^T: row i is b_i, with a_i . b_j = 2 pi delta_ij (a_i = row i of A)."""
  A = np.asarray(A, dtype=np.float64)
  return 2.0 * np.pi * np.linalg.inv(A).T


def elk_plot1d(vertices, npp: int, A) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
  """npp points on the straight segments that join `vertices`, at the places of Elk's band plot.

  Every vertex is a point. The other npp - nv points go to the segments in turn: a segment gets
  the part of the points that remain that its length is of the length that remains, rounded to
  the nearest integer, and the last one gets the rest. They divide their segment evenly.

  Args:
    vertices: (nv, 3) fractional vertices (reciprocal basis of the rows of A).
    npp: total number of points, vertices included, npp >= nv.
    A: (3, 3) lattice, rows = lattice vectors (bohr). Only segment LENGTHS depend on it.

  Returns:
    kfrac: (npp, 3) fractional points.
    distance: (npp,) path distance in 1/bohr (first column of Elk's BAND.OUT).
    vertex_distance: (nv,) distance of each vertex (Elk's BANDLINES.OUT).
    vertex_indices: index of each vertex in the point list (0-based).
  """
  v, npp = np.asarray(vertices, dtype=np.float64).reshape(-1, 3), int(npp)
  nv = len(v)
  if nv < 1:
    raise ValueError("elk_plot1d: need at least one vertex")
  if npp < nv:
    raise ValueError(f"elk_plot1d: npp = {npp} < number of vertices {nv}")
  if nv == 1:
    return np.repeat(v, npp, axis=0), np.zeros(npp), np.zeros(1), [0]
  length = np.linalg.norm(np.diff(v, axis=0) @ reciprocal_rows(A), axis=1)
  start = np.concatenate([[0.0], np.cumsum(length)])
  points, path, index, free = [], [], [0], npp - nv
  for i, l in enumerate(length):
    inside = free
    if i < nv - 2:
      remaining = start[-1] - start[i] + 1e-8
      inside = min(free, int(np.floor(free * l / remaining + 0.5)))
    x = np.arange(inside + 1)[:, None] / (inside + 1)
    points.append((1.0 - x) * v[i] + x * v[i + 1])
    path.append(start[i] + x[:, 0] * l)
    index.append(index[-1] + inside + 1)
    free -= inside
  return np.concatenate([*points, v[-1:]]), np.concatenate([*path, start[-1:]]), start, index


def stride_indices(num_points: int, stride: int, keep: Sequence[int] = ()) -> list[int]:
  """Every `stride`-th index of range(num_points) plus every index in `keep`, sorted.

  The vertices go in `keep`, so a strided path still visits every vertex exactly.
  """
  num_points, stride = int(num_points), int(stride)
  if stride < 1:
    raise ValueError(f"k_stride must be >= 1, got {stride}")
  bad = [int(i) for i in keep if not 0 <= int(i) < num_points]
  if bad:
    raise ValueError(f"indices {bad} outside the {num_points}-point list")
  return sorted(set(range(0, num_points, stride)) | {int(i) for i in keep})


def frac_to_k_xi(kfrac, A, convention: str = "row") -> np.ndarray:
  """Fractional k (reciprocal basis of the rows of A) -> the task's k_xi; see module doc.

  row:    k_xi = (f @ B) @ A^T / 2 pi = f.
  column: k_xi = (f @ B) @ A / 2 pi = f @ inv(A)^T @ A.
  """
  f = np.asarray(kfrac, dtype=np.float64).reshape(-1, 3)
  A = np.asarray(A, dtype=np.float64)
  k_cart = f @ reciprocal_rows(A)
  if convention == "row":
    return k_cart @ A.T / (2.0 * np.pi)
  if convention == "column":
    return k_cart @ A / (2.0 * np.pi)
  raise ValueError(f"unknown k_xi convention {convention!r} (row | column)")


def same_lattice(A1, A2, tol: float = 1e-6) -> bool:
  """True when the rows of A1 and A2 span the same lattice (A1 = U A2, U unimodular)."""
  U = np.asarray(A1, dtype=np.float64) @ np.linalg.inv(np.asarray(A2, dtype=np.float64))
  return bool(np.max(np.abs(U - np.round(U))) <= tol and abs(abs(np.linalg.det(np.round(U))) - 1.0) < 0.5)


def lattice_basis_change(A_from, A_to, tol: float = 1e-6) -> np.ndarray:
  """The integer unimodular U with A_to = U @ A_from (rows), for two bases of one lattice.

  The two cells may differ by a tiny strain (lattice constants written to 7 digits, or two
  values of the bohr): U is the rounded A_to @ inv(A_from), so it is exact and the strain does
  not leak into the fractional coordinates. Raises ValueError when the cells do not span the
  same lattice to `tol` (same_lattice).
  """
  A_from = np.asarray(A_from, dtype=np.float64)
  A_to = np.asarray(A_to, dtype=np.float64)
  if not same_lattice(A_to, A_from, tol):
    raise ValueError(
      f"the cells span different lattices (A_to @ inv(A_from) =\n{A_to @ np.linalg.inv(A_from)})"
    )
  return np.round(A_to @ np.linalg.inv(A_from))


def frac_to_same_lattice_cell(kfrac, A_from, A_to, tol: float = 1e-6) -> np.ndarray:
  """Fractional k of cell A_from in the basis of cell A_to, both spanning one lattice.

  f_to = f_from @ U^T with the integer U of lattice_basis_change: the same point of the
  Brillouin zone (X stays X) even when the two cells differ by a tiny strain, where
  convert_frac_between_cells (the same Cartesian k) would move it off by the strain.
  """
  U = lattice_basis_change(A_from, A_to, tol)
  return np.asarray(kfrac, dtype=np.float64).reshape(-1, 3) @ U.T


def cell_strain(A_from, A_to) -> float:
  """max |A_to - U @ A_from| / max |A_to|: how far two bases of one lattice differ in size."""
  A_from = np.asarray(A_from, dtype=np.float64)
  A_to = np.asarray(A_to, dtype=np.float64)
  U = lattice_basis_change(A_from, A_to)
  return float(np.max(np.abs(A_to - U @ A_from)) / np.max(np.abs(A_to)))


def check_k_xi_conventions(kfrac, A, atol: float = 1e-12) -> np.ndarray:
  """k_xi of an explicit list, refusing a cell on which the row and column maps differ.

  Returns the row-convention k_xi (= kfrac). Raises ValueError when the column map gives
  a different k_xi, i.e. when A is not symmetric: the task's kinetic metric and flow embed
  xi by the columns of A while its k-points and lattice translations use the rows.
  """
  k_row = frac_to_k_xi(kfrac, A, "row")
  k_col = frac_to_k_xi(kfrac, A, "column")
  dev = float(np.max(np.abs(k_row - k_col))) if k_row.size else 0.0
  if dev > atol:
    raise ValueError(
      "band_structure: explicit k-list on a non-symmetric lattice matrix (max |A - A^T| = "
      f"{float(np.max(np.abs(np.asarray(A) - np.asarray(A).T))):.3e} bohr): the row and "
      f"column k_xi conventions differ by {dev:.3e}. The kinetic metric (2 pi)^2 (A^T A)^-1 "
      "and the flow r = (A / 2 pi) xi use the columns of A, the k-points and lattice "
      "translations its rows; write the cell with a symmetric lattice matrix (rotate it) "
      "before computing bands on it."
    )
  return k_row


def path_distance(kfrac, A) -> np.ndarray:
  """Cumulative Cartesian length |k_{i+1} - k_i| (1/bohr, 2 pi included) along a k-list."""
  k = np.asarray(kfrac, dtype=np.float64).reshape(-1, 3) @ reciprocal_rows(A)
  if len(k) == 0:
    return np.zeros(0)
  return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))])


@dataclass
class KList:
  """An explicit k-list, after any stride.

  kfrac: (nk, 3) fractional k (reciprocal basis of the rows of the crystal's A).
  distance: (nk,) path distance in 1/bohr of each kept point (on the FULL path).
  ref_index: (nk,) index of each point in the reference list (Elk's plot1d point number,
    0-based), -1 when unknown. For elk_plot1d the full list IS Elk's; for a file it is the
    file's own ref_index field, else -1 (a file's positions are not Elk's indices).
  full_index: (nk,) position of each kept point in the full (unstrided) list.
  vertex_indices: positions of the vertices in the kept list (a repeated vertex such as
    the closing G appears once per occurrence).
  vertex_labels: one label per vertex ("" when unknown).
  """

  kfrac: np.ndarray
  distance: np.ndarray
  ref_index: np.ndarray
  full_index: np.ndarray
  vertex_indices: list[int]
  vertex_labels: list[str]
  source: str
  num_full: int
  meta: dict[str, Any] = field(default_factory=dict)


def _labels_list(labels, n: int) -> list[str]:
  out = parse_labels(labels)
  if out is None:
    return [""] * n
  if len(out) != n:
    raise ValueError(f"{len(out)} vertex labels for {n} vertices: {out}")
  return out


def _subset(kfrac, distance, vertex_full, labels, stride, extra, source, meta,
            ref_full=None) -> KList:
  """Keep every stride-th point, the vertices and `extra`; ref_full = reference index of
  every point of the full list (None: the full list is the reference list itself)."""
  n = len(kfrac)
  keep = stride_indices(n, stride, list(vertex_full) + [int(i) for i in (extra or ())])
  pos = {full: i for i, full in enumerate(keep)}
  ref = (np.asarray(keep, dtype=np.int64) if ref_full is None
         else np.asarray(ref_full, dtype=np.int64)[keep])
  return KList(
    kfrac=np.asarray(kfrac, dtype=np.float64)[keep],
    distance=np.asarray(distance, dtype=np.float64)[keep],
    ref_index=ref,
    full_index=np.asarray(keep, dtype=np.int64),
    vertex_indices=[pos[int(v)] for v in vertex_full],
    vertex_labels=list(labels),
    source=source,
    num_full=n,
    meta=dict(meta, stride=int(stride), extra_indices=[int(i) for i in (extra or ())]),
  )


def elk_plot1d_klist(vertices, A, *, npp: int = ELK_NPP1D, labels=None, stride: int = 1,
                     extra_indices: Sequence[int] = ()) -> KList:
  """Elk's plot1d points for `vertices` on cell A, optionally strided (vertices always kept)."""
  verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
  kfrac, dist, dv, vidx = elk_plot1d(verts, npp, A)
  meta = {"npp": int(npp), "vertices": verts.tolist(), "vertex_distance": dv.tolist(),
          "vertex_indices_full": [int(i) for i in vidx]}
  return _subset(kfrac, dist, vidx, _labels_list(labels, len(verts)), stride, extra_indices,
                 "elk_plot1d", meta)


def load_klist_file(path, A, *, stride: int = 1, extra_indices: Sequence[int] = ()) -> KList:
  """Read an explicit k-list file and express it in the basis of cell A.

  JSON: a list of [f1, f2, f3], or an object with
    kfrac           (required) the points, fractional;
    cell_rows_bohr  (optional) the cell whose reciprocal basis kfrac refers to; it must span
                    A's lattice, and the points move to A's basis by the integer change of
                    basis (frac_to_same_lattice_cell, so a tiny strain between the cells does
                    not move them); without it kfrac is taken in A's basis;
    distance        (optional) path distance in 1/bohr; default cumulative |dk|;
    ref_index       (optional) per point, its index in the reference list (Elk's plot1d
                    point number; null or -1 when none); default -1 for every point, and
                    the scorer then matches the points to Elk's by their coordinates;
    vertex_indices, labels (optional) vertex positions in the list and their labels.
  Anything else: whitespace text, three columns per point, '#' comments (ref_index -1).
  """
  path = Path(path)
  A = np.asarray(A, dtype=np.float64)
  meta: dict[str, Any] = {"file": str(path)}
  distance = vidx = labels = ref_full = None
  if path.suffix.lower() == ".json":
    obj = json.loads(path.read_text())
    if isinstance(obj, dict):
      kfrac = np.asarray(obj["kfrac"], dtype=np.float64).reshape(-1, 3)
      if obj.get("cell_rows_bohr") is not None:
        A_src = np.asarray(obj["cell_rows_bohr"], dtype=np.float64).reshape(3, 3)
        if not same_lattice(A, A_src):
          raise ValueError(
            f"{path}: cell_rows_bohr does not span the crystal's lattice "
            f"(A @ inv(A_file) =\n{A @ np.linalg.inv(A_src)})"
          )
        kfrac = frac_to_same_lattice_cell(kfrac, A_src, A)
        meta["cell_rows_bohr"] = A_src.tolist()
        meta["cell_strain"] = cell_strain(A_src, A)
      distance = obj.get("distance")
      vidx = obj.get("vertex_indices")
      labels = obj.get("labels")
      if obj.get("ref_index") is not None:
        ref_full = [-1 if r is None else int(r) for r in obj["ref_index"]]
        if len(ref_full) != len(kfrac):
          raise ValueError(f"{path}: {len(ref_full)} ref_index entries for {len(kfrac)} points")
    else:
      kfrac = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
  else:
    kfrac = np.loadtxt(path, comments="#", ndmin=2)
    if kfrac.shape[1] != 3:
      raise ValueError(f"{path}: expected 3 columns (fractional k), got {kfrac.shape[1]}")
  if len(kfrac) == 0:
    raise ValueError(f"{path}: empty k-list")
  distance = path_distance(kfrac, A) if distance is None else np.asarray(distance, dtype=np.float64)
  if distance.shape != (len(kfrac),):
    raise ValueError(f"{path}: {distance.shape[0]} distances for {len(kfrac)} points")
  vidx = [] if vidx is None else [int(i) for i in vidx]
  if ref_full is None:
    ref_full = [-1] * len(kfrac)
  return _subset(kfrac, distance, vidx, _labels_list(labels, len(vidx)) if vidx else [],
                 stride, extra_indices, f"file:{path}", meta, ref_full=ref_full)
