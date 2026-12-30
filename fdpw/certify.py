"""Certified and converged energies: the energy of a FIXED map with FIXED orbitals.

An FDPW state is a map f of the unit cell (xi -> r) and orbital coefficients c. The
orbitals are half densities,

    psi_nk(r) = |J(xi)|^{-1/2} e^{i k.xi} u_nk(xi),   xi = f^{-1}(r),
    u_nk(xi)  = (2 pi)^{-3/2} sum_{G in mask} c_nk(G) e^{i G.xi},

so the plain xi overlap is the physical overlap. This module evaluates the energy
functional of such a state independently of the quadrature grid the SCF used, in two
tiers. The word "certified" is used ONLY for the first tier.

Tier 1, certified (one-layer maps only).
    T[Psi] <= T_q.  For a one-layer invariant-potential map every kinetic factor except
    |J|^{-4} is a trigonometric polynomial of known degree. |J|^{-4} is replaced by a
    polynomial majorant q(|J|) >= |J|^{-4} on a proven interval [a, b] that contains
    the whole range of |J|, and the resulting trigonometric polynomial is integrated
    exactly. The same computation also gives the two-sided statement
    T_q / (1 + s) <= T[Psi] <= T_q, s the proven relative slack of q.
    Invertibility: for a one-layer map, capped or not, the covering bound
    min det L >= a_L > 0 (nested uniform grids, then adaptive cell refinement) shows
    the map is a local diffeomorphism homotopic to the identity, hence a diffeomorphism;
    when that covering is undecided, a second covering bounds lambda_min of the symmetric
    S = B^-1/2 L B^1/2 (similar to L) from below (cover_lambda), and lambda_min(S) >=
    lambda_lb > 0 gives det L >= lambda_lb^3 > 0 and the same conclusion;
    a capped stack is invertible by construction (the cap). map.invertibility.verdict
    states the outcome for every map class (invertible, folds, unproven,
    no_statement).
    Arithmetic is IEEE float64 with stated round-off guards; this is guarded floating
    point, not interval arithmetic. For wide intervals (b/a > 16) the majorant itself is
    built in extended precision and stored exactly, and evaluated in float64 as
    (1 + h(t)) / x^4 with a stated relative guard (the h-form).

Tier 2, converged, not bounded (every map; every term except T on one-layer maps).
    E_H (with the configured neutralizing background), E_ext (production V_ext box and
    gauge, plus a converged point-nucleus value that gives Delta_nuc), E_xc (on the
    physical grid and as a pulled-back xi integral) on a ladder of grids, with every
    term reported per level and the last step. For maps with two or more layers the
    kinetic energy is also a converged ladder (no majorant). A named check compares the
    production E_ext (ground_state.json) with the physical-grid E_ext of the production
    box: the production value comes from the SCF's own quadrature (pointwise sampling at
    the mapped points, or the projected quadrature on a paired xi grid of M_V points), the
    physical-grid value from a grid the map never saw.

Nothing here is a statement E >= E_0, and nothing here is "variational".

Conventions, all taken from the production code:
  * xi in [0, 2 pi)^3; grid points xi_j = 2 pi j / M (the FFT convention).
  * one-layer map: y(xi) = xi + B grad phi(xi), phi = 2 Re sum_n a_n e^{i n.xi},
    r = Maff y with Maff = A / (2 pi) acting on COLUMN vectors
    (fdpw/affine.py: y_row = x_row @ M^T); L(xi) = dy/dxi = I + B H(xi), H = Hess phi;
    J = dr/dxi = Maff L; |J| = det(Maff) det(L).
  * k in xi units (kpoints_fdpw.pkl "kpts_xi"); occupations 2 w_k for the lowest
    N_e / 2 bands (fixed "gamma" / "uniform" methods, spin restricted).
  * the nuclear field is centred on -tau (fdpw/potential.py builds the structure factor
    with e^{-i G.tau} and evaluates sum_G V_G e^{-i G.r}); the certifier evaluates the
    SAME Hamiltonian, so every V_ext below is centred on -tau. E_nn is inversion
    invariant.
  * physical density grid: fractional points u_j = fftfreq(pN), r_j = u_j A (rows of A
    are the lattice vectors); rho_hat_n = (1 / pN^3) sum_j rho_j e^{-2 pi i n.u_j}.

Numerics are numpy (scipy.fft when available). JAX is only needed to load a state,
to call a flow that is not a one-layer invariant-potential map, and to call the
production XC and Ewald functions.
"""

from __future__ import annotations

import dataclasses
import math
import time

from pathlib import Path
from typing import Callable

import numpy as np


_TWO_PI = 2.0 * math.pi

_FP_REL = 1e-12

HESS_IDX = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
THIRD_IDX = tuple((a, b, c) for a in range(3) for b in range(a, 3) for c in range(b, 3))


class CertifyError(RuntimeError):
  """A state the certifier refuses, or a check that failed; the message says which."""


try:
  import scipy.fft as _sfft

  def _fft2(x):
    return _sfft.fft2(x, axes=(-2, -1), workers=-1)

  def _ifft2(x):
    return _sfft.ifft2(x, axes=(-2, -1), workers=-1)

  def _fftn(x, axes):
    return _sfft.fftn(x, axes=axes, workers=-1)

  def _ifftn(x, axes):
    return _sfft.ifftn(x, axes=axes, workers=-1)

except ImportError:

  def _fft2(x):
    return np.fft.fft2(x, axes=(-2, -1))

  def _ifft2(x):
    return np.fft.ifft2(x, axes=(-2, -1))

  def _fftn(x, axes):
    return np.fft.fftn(x, axes=axes)

  def _ifftn(x, axes):
    return np.fft.ifftn(x, axes=axes)


def _fast_len(n: int) -> int:
  """Smallest 5-smooth integer >= n (any size >= the stated minimum is exact)."""
  m = max(int(n), 1)
  while True:
    k = m
    for p in (2, 3, 5):
      while k % p == 0:
        k //= p
    if k == 1:
      return m
    m += 1


def _freqs(K: int) -> np.ndarray:
  """Integer frequency labels of an FFT axis of length K (fftfreq order)."""
  return np.rint(np.fft.fftfreq(int(K)) * int(K)).astype(np.int64)


def _jsonable(x):
  """Recursively convert numpy scalars and arrays for json.dumps."""
  if isinstance(x, dict):
    return {str(k): _jsonable(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [_jsonable(v) for v in x]
  if isinstance(x, np.ndarray):
    if np.iscomplexobj(x):
      return {"re": x.real.tolist(), "im": x.imag.tolist()}
    return x.tolist()
  if isinstance(x, (np.floating,)):
    return float(x)
  if isinstance(x, (np.integer,)):
    return int(x)
  if isinstance(x, (np.bool_,)):
    return bool(x)
  if isinstance(x, complex):
    return {"re": x.real, "im": x.imag}
  if isinstance(x, Path):
    return str(x)
  return x


def _det3(m):
  """det of 3x3 matrices stored in the first two axes: m[i, j, ...]."""
  return (m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
          - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
          + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]))


def _adj3(m):
  """Adjugate (transpose of the cofactor matrix) of 3x3 matrices in the first two axes.

  adj(m) m = m adj(m) = det(m) I, exactly as polynomials in the entries.
  """
  a = np.empty_like(m)
  a[0, 0] = m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]
  a[0, 1] = -(m[0, 1] * m[2, 2] - m[0, 2] * m[2, 1])
  a[0, 2] = m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1]
  a[1, 0] = -(m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
  a[1, 1] = m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0]
  a[1, 2] = -(m[0, 0] * m[1, 2] - m[0, 2] * m[1, 0])
  a[2, 0] = m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]
  a[2, 1] = -(m[0, 0] * m[2, 1] - m[0, 1] * m[2, 0])
  a[2, 2] = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
  return a


def _zcontract(box: np.ndarray, fz: np.ndarray, zs: np.ndarray) -> np.ndarray:
  """(..., Kx, Ky, Kz) coefficients -> (..., Z, Kx, Ky): sum_nz c(.., nz) e^{i nz z}."""
  Ez = np.exp(1j * np.outer(fz.astype(np.float64), zs))
  P = np.tensordot(box, Ez, axes=([box.ndim - 1], [0]))
  return np.moveaxis(P, -1, -3)


def _pad_ifft2(P: np.ndarray, fx: np.ndarray, fy: np.ndarray, M: int) -> np.ndarray:
  """Values on the M x M plane grid (x_j = 2 pi j / M) of sum c(nx, ny) e^{i(nx x + ny y)}.

  P: (..., Kx, Ky) coefficients with labels fx, fy; requires M >= Kx, Ky so the labels do
  not collide modulo M (then the evaluation is exact).
  """
  if M < P.shape[-2] or M < P.shape[-1]:
    raise ValueError(f"plane grid {M} smaller than the coefficient box {P.shape[-2:]}")
  full = np.zeros(P.shape[:-2] + (M, M), dtype=np.complex128)
  ix = np.mod(fx, M)
  iy = np.mod(fy, M)
  full[..., ix[:, None], iy[None, :]] = P
  return _ifft2(full) * float(M * M)


def _planes_from_box(box, fx, fy, fz, zs, M):
  """Evaluate coefficient boxes (..., Kx, Ky, Kz) on the planes xi_z = zs (M x M each)."""
  return _pad_ifft2(_zcontract(box, fz, zs), fx, fy, M)


@dataclasses.dataclass
class OneLayerMap:
  """y(xi) = xi + B grad phi(xi),  r = Maff y,  phi(xi) = 2 Re sum_n a_n e^{i n.xi}.

  N: (n_pos, 3) integer Miller rows (positive half), a: (n_pos,) complex, B symmetric
  (3, 3), Maff (3, 3) acting on column vectors. d_ax is the per-axis degree of phi
  (largest |n_i| over the stars with a nonzero coefficient).
  """

  Maff: np.ndarray
  B: np.ndarray
  N: np.ndarray
  a: np.ndarray

  def __post_init__(self):
    self.Maff = np.asarray(self.Maff, dtype=np.float64)
    self.B = np.asarray(self.B, dtype=np.float64)
    self.N = np.rint(np.asarray(self.N, dtype=np.float64)).astype(np.int64).reshape(-1, 3)
    self.a = np.asarray(self.a, dtype=np.complex128).reshape(-1)
    if self.N.shape[0] != self.a.shape[0]:
      raise ValueError("N and a have different lengths")
    if not np.allclose(self.B, self.B.T, rtol=0, atol=1e-12 * np.max(np.abs(self.B))):
      raise ValueError("B must be symmetric")

  @property
  def active(self) -> np.ndarray:
    return np.abs(self.a) > 0

  @property
  def d_ax(self) -> int:
    act = self.active
    return int(np.max(np.abs(self.N[act]))) if np.any(act) else 0

  @property
  def det_M(self) -> float:
    return float(np.linalg.det(self.Maff))

  @property
  def G_M(self) -> np.ndarray:
    """(Maff^T Maff)^{-1}: the inverse metric of the affine part."""
    return np.linalg.inv(self.Maff.T @ self.Maff)

  def deriv_box(self, alphas) -> tuple[np.ndarray, np.ndarray]:
    """Coefficient boxes of d^alpha phi for each multi-index alpha, (F, K, K, K), K=2d+1.

    d^alpha e^{i n.xi} = prod_{c in alpha} (i n_c) e^{i n.xi}; phi_hat(n) = a_n,
    phi_hat(-n) = conj(a_n). Every field is real, so the -n entry is the conjugate.
    """
    d = self.d_ax
    K = 2 * d + 1
    f = _freqs(K)
    box = np.zeros((len(alphas), K, K, K), dtype=np.complex128)
    act = self.active
    N = self.N[act]
    a = self.a[act]
    if N.shape[0] == 0:
      return box, f
    ip = np.mod(N, K)
    im = np.mod(-N, K)
    for i, alpha in enumerate(alphas):
      fac = np.ones(N.shape[0], dtype=np.complex128)
      for c in alpha:
        fac = fac * (1j * N[:, c])
      v = a * fac
      box[i, ip[:, 0], ip[:, 1], ip[:, 2]] += v
      box[i, im[:, 0], im[:, 1], im[:, 2]] += np.conj(v)
    return box, f


def _hess_from6(h6):
  """Symmetric 3x3 (first two axes) from the 6 components in HESS_IDX order."""
  H = np.empty((3, 3) + h6.shape[1:], dtype=h6.dtype)
  for i, (p, q) in enumerate(HESS_IDX):
    H[p, q] = h6[i]
    H[q, p] = h6[i]
  return H


def _third_lookup():
  table = {}
  for i, t in enumerate(THIRD_IDX):
    for perm in {(t[0], t[1], t[2]), (t[0], t[2], t[1]), (t[1], t[0], t[2]),
                 (t[1], t[2], t[0]), (t[2], t[0], t[1]), (t[2], t[1], t[0])}:
      table[perm] = i
  return table


_THIRD_OF = _third_lookup()


def _L_and_derivs(m: OneLayerMap, h6, t10=None):
  """L = I + B H, det L, adj L and (optionally) grad det L from the phi derivatives.

  Jacobi's formula: d_k det L = tr(adj(L) d_k L), d_k L = B (d_k H),
  (d_k H)_{cb} = d_c d_b d_k phi.
  """
  H = _hess_from6(h6)
  L = np.einsum("ac,cb...->ab...", m.B, H)
  for i in range(3):
    L[i, i] += 1.0
  detL = _det3(L)
  adjL = _adj3(L)
  gdet = None
  if t10 is not None:
    gdet = np.empty((3,) + detL.shape)
    for k in range(3):
      Tk = np.empty((3, 3) + detL.shape)
      for c in range(3):
        for b in range(3):
          Tk[c, b] = t10[_THIRD_OF[(c, b, k)]]
      dLk = np.einsum("ac,cb...->ab...", m.B, Tk)
      gdet[k] = np.einsum("ab...,ba...->...", adjL, dLk)
  return L, detL, adjL, gdet


def jacobian_spectrum(m: OneLayerMap) -> dict:
  """Exact Fourier coefficients of det L (a trigonometric polynomial of degree 3 d_ax).

  det L is sampled on an M0^3 grid with M0 >= 6d + 4 and transformed. Samples of a
  polynomial of per-axis degree D_J = 3d on M0 > 2 D_J points give its coefficients
  exactly, and because M0 >= 2 D_J + 3 the labels |n_i| = D_J + 1 are also resolved:
  their coefficients must vanish to round-off. That is the degree self-test; it fails
  if the map is not a one-layer trigonometric polynomial of degree d.
  """
  d = m.d_ax
  DJ = 3 * d
  M0 = _fast_len(2 * DJ + 4)
  box, f = m.deriv_box(HESS_IDX)
  zs = _TWO_PI * np.arange(M0) / M0
  h6 = _planes_from_box(box, f, f, f, zs, M0).real
  h6 = np.moveaxis(h6, 1, -1)
  _, detL, _, _ = _L_and_derivs(m, h6)
  Jh = _fftn(detL, axes=(0, 1, 2)) / float(M0 ** 3)
  lab = _freqs(M0)
  big = (np.abs(lab)[:, None, None] > DJ) | (np.abs(lab)[None, :, None] > DJ) | (
    np.abs(lab)[None, None, :] > DJ)
  scale = float(np.max(np.abs(Jh)))
  outside = float(np.max(np.abs(Jh[big]))) if np.any(big) else 0.0
  if outside > 1e-11 * scale:
    raise CertifyError(
      f"degree self-test failed: det L has Fourier weight {outside:.3e} (relative "
      f"{outside / scale:.3e}) beyond degree 3d = {DJ}; the map is not a one-layer "
      "trigonometric polynomial of degree d")
  KJ = 2 * DJ + 1
  fJ = _freqs(KJ)
  idx = np.mod(fJ, M0)
  Jbox = Jh[np.ix_(idx, idx, idx)]
  return {"box": Jbox, "freqs": fJ, "D_J": DJ, "M0": M0, "degree_selftest_rel": outside / scale,
          "min_on_M0": float(np.min(detL)), "max_on_M0": float(np.max(detL))}


_ADAPTIVE_OPEN_FRAC = 1.0 / 16.0
_CELL_PAD = 1e-13


def _gradient_boxes(box: np.ndarray, f: np.ndarray) -> np.ndarray:
  """(4, K, K, K): coefficients of g and of d_x g, d_y g, d_z g (i n_k g_hat(n))."""
  ff = 1j * f.astype(np.float64)
  return np.stack([box, ff[:, None, None] * box, ff[None, :, None] * box,
                   ff[None, None, :] * box])


def _eval_box_cells(box: np.ndarray, f: np.ndarray, idx: np.ndarray, coord: Callable,
                    mem_bytes: int = 1 << 28) -> np.ndarray:
  """Real parts of sum_n box[c, n] e^{i n.x_p} at x_p = (coord(i_x), coord(i_y), coord(i_z)).

  Sparse separable evaluation: points that share a z share the z contraction and points
  that share (y, z) share the y contraction, so the cost is
    C K^3 (distinct z) + C K^2 (distinct (y, z)) + C K (points)
  complex multiply-adds instead of C K^3 per point. The cells of one adaptive depth sit in a
  few small regions, so they have far fewer distinct z and (y, z) than points.
  box: (C, K, K, K) with labels f on every axis; idx: (P, 3) integer indices; coord maps an
  integer index array to coordinates. Exact up to round-off. Returns (C, P) float64.
  """
  nc, K = box.shape[0], box.shape[1]
  P = idx.shape[0]
  out = np.empty((nc, P))
  if P == 0:
    return out
  ff = f.astype(np.float64)
  zu, z_inv = np.unique(idx[:, 2], return_inverse=True)
  pairs, p_inv = np.unique(np.stack([z_inv.ravel(), idx[:, 1]], axis=1), axis=0,
                           return_inverse=True)
  p_inv = p_inv.ravel()
  order = np.argsort(p_inv, kind="stable")
  z_start = np.searchsorted(pairs[:, 0], np.arange(len(zu) + 1))
  pt_start = np.searchsorted(p_inv[order], np.arange(len(pairs) + 1))
  flat = box.reshape(nc * K * K, K)
  Bz = int(max(1, min(len(zu), mem_bytes // (16 * nc * K * K * 2))))
  chunk = int(max(256, mem_bytes // (16 * nc * K * 3)))
  for zs in range(0, len(zu), Bz):
    ze = min(len(zu), zs + Bz)
    Ez = np.exp(1j * np.outer(ff, coord(zu[zs:ze])))
    T1 = np.ascontiguousarray(np.moveaxis((flat @ Ez).reshape(nc, K, K, ze - zs), -1, 0))
    for zl in range(zs, ze):
      q0, q1 = int(z_start[zl]), int(z_start[zl + 1])
      Ey = np.exp(1j * np.outer(ff, coord(pairs[q0:q1, 1])))
      T2 = T1[zl - zs] @ Ey
      a0, a1 = int(pt_start[q0]), int(pt_start[q1])
      for s in range(a0, a1, chunk):
        sel = order[s:min(a1, s + chunk)]
        xu, x_inv = np.unique(idx[sel, 0], return_inverse=True)
        Ex = np.exp(1j * np.outer(ff, coord(xu)))[:, x_inv.ravel()]
        out[:, sel] = np.einsum("cxp,xp->cp", T2[:, :, p_inv[sel] - q0], Ex,
                                optimize=True).real
  return out


def _cover_adaptive(spec: dict, *, M: int, M_cap: int, m_up: float, rel_tol: float,
                    max_depth: int, max_cells: int, split: int = 2, mem_bytes: int = 1 << 28,
                    log=None) -> dict:
  """The adaptive stage of cover_interval: first-order cell bounds, refined where needed.

  The rule and its derivation are in the cover_interval docstring. Cells of depth k are the
  cubes of half-width r_k = (h / 2) / split^k, h = 2 pi / M_a, with centres
    x(i) = -h / 2 + (i + 1/2) h / split^k   per axis,  i = 0 .. M_a split^k - 1,
  so depth 0 is the uniform grid x = i h, and the children split i + j (j = 0 .. split - 1)
  of cell i tile it exactly (centres at +-h/4 from the parent's for split = 2).

  Coarse level M_a: the coarse pass starts on the grid M and is repeated on 2M, 4M, ...
  (never above M_cap) while more than _ADAPTIVE_OPEN_FRAC of its cells, or more than
  max_cells, are open. m_up: an attained value of g (the smallest uniform grid value), so
  m_up >= min g. Returns {"proven", "failure", "reason", "lower", "stats"}: lower is a valid
  lower bound on min g whenever failure is not 'folds' (the minimum of beta over a set of
  cells that tiles the torus), None after a fold.
  """
  t0 = time.time()
  Jbox, fJ = spec["box"], spec["freqs"]
  nabs = np.abs(fJ).astype(np.float64)
  S1 = nabs[:, None, None] + nabs[None, :, None] + nabs[None, None, :]
  absJ = np.abs(Jbox)
  W2 = float(np.sum(S1 ** 2 * absJ))
  W1 = float(np.sum(S1 * absJ))
  fp_guard = _FP_REL * float(np.sum(absJ))
  grad_guard = _FP_REL * W1
  box4 = _gradient_boxes(Jbox, fJ)
  split = int(split)

  def beta(vals, r):
    re = r + _CELL_PAD
    gr = np.abs(vals[1]) + np.abs(vals[2]) + np.abs(vals[3])
    return vals[0] - fp_guard - (gr + grad_guard) * re - 0.5 * W2 * re * re

  stats = {"split": split, "max_depth": int(max_depth), "max_cells": int(max_cells), "W1": W1,
           "rel_tol": rel_tol}
  coarse_passes = []
  levels = []
  stats.update(coarse_passes=coarse_passes, levels=levels)

  def done(proven, failure, reason, lower, leaf_min, node_min, depth, n_eval, n_leaf, exhausted,
           tight_stopped):
    stats.update(depth_reached=depth, n_cells_evaluated=int(n_eval), n_leaf_cells=int(n_leaf),
                 min_leaf_bound=float(leaf_min) if np.isfinite(leaf_min) else None,
                 min_node_value=float(node_min), min_node_grid_M=node_grid,
                 budget_exhausted=bool(exhausted),
                 tightening_stopped=bool(tight_stopped), wall_s=time.time() - t0)
    if log:
      log(f"  [cover/adaptive] {'proven' if proven else failure}: depth {depth}, "
          f"{n_eval} refined cells evaluated, min leaf bound {stats['min_leaf_bound']}, "
          f"{stats['wall_s']:.1f}s")
    return {"proven": proven, "failure": failure, "reason": reason, "lower": lower,
            "stats": stats}

  node_min = np.inf
  node_grid = None
  while True:
    h0 = _TWO_PI / M
    last = 2 * M > M_cap
    store = max_cells if last else min(max_cells, int(_ADAPTIVE_OPEN_FRAC * M ** 3))
    target = (1.0 - rel_tol) * m_up
    zs_all = _TWO_PI * np.arange(M) / M
    per_plane = 16 * M * M * 4 * 3
    Z = int(max(1, min(M, mem_bytes // per_plane)))
    keep_idx, keep_b = [], []
    n_keep = 0
    leaf_min = open_min = np.inf
    for s in range(0, M, Z):
      vals = _planes_from_box(box4, fJ, fJ, fJ, zs_all[s:s + Z], M).real
      if float(vals[0].min()) < node_min:
        node_min, node_grid = float(vals[0].min()), int(M)
      if node_min <= 0.0:
        reason = (f"det L <= 0 at a node of the adaptive coarse grid (min {node_min:.4e} at "
                  f"M={M}): the map folds, the state is not admissible")
        stats.update(coarse_M=int(M), n_coarse_cells=M ** 3, n_coarse_open=None)
        return done(False, "folds", reason, None, leaf_min, node_min, 0, 0, 0, False, False)
      b = beta(vals, 0.5 * h0)
      ok = (b > 0.0) & (b >= target)
      if np.any(ok):
        leaf_min = min(leaf_min, float(b[ok].min()))
      nb = int(ok.size - np.count_nonzero(ok))
      if nb:
        bad = ~ok
        open_min = min(open_min, float(b[bad].min()))
        if n_keep + nb <= store:
          zi, xi, yi = np.nonzero(bad)
          keep_idx.append(np.stack([xi, yi, zi + s], axis=1).astype(np.int64))
          keep_b.append(b[bad])
        n_keep += nb
    m_up = min(m_up, node_min)
    coarse_passes.append({"M": int(M), "n_open": int(n_keep), "min_node": node_min,
                          "min_bound": min(leaf_min, open_min)})
    if log:
      log(f"  [cover/adaptive] coarse M={M}: {n_keep} of {M ** 3} cells open "
          f"(min node {node_min:.4e})")
    if n_keep <= store or last:
      break
    M = 2 * M
  stats.update(coarse_M=int(M), n_coarse_cells=M ** 3, n_coarse_open=int(n_keep))
  levels.append({"depth": 0, "h": h0, "n_cells": M ** 3, "min_node": node_min,
                 "min_bound": min(leaf_min, open_min), "n_open": int(n_keep)})
  if n_keep > store:
    if open_min > 0.0:
      lower = min(leaf_min, open_min)
      return done(True, None, None, lower, lower, node_min, 0, 0, M ** 3, True, True)
    reason = (f"adaptive stage: {n_keep} open cells at the coarse level M={M} exceed the cell "
              f"budget {max_cells}")
    return done(False, "unproven", reason, min(leaf_min, open_min), leaf_min, node_min, 0, 0,
                M ** 3 - n_keep, True, False)
  cells = np.concatenate(keep_idx) if keep_idx else np.zeros((0, 3), np.int64)
  cb = np.concatenate(keep_b) if keep_b else np.zeros(0)
  n_leaf = M ** 3 - n_keep
  offs = np.array([(a, b_, c) for a in range(split) for b_ in range(split)
                   for c in range(split)], dtype=np.int64)
  depth = n_eval = 0
  exhausted = tight_stopped = False
  while True:
    target = (1.0 - rel_tol) * m_up
    acc = (cb > 0.0) & (cb >= target)
    if np.any(acc):
      leaf_min = min(leaf_min, float(cb[acc].min()))
      n_leaf += int(np.count_nonzero(acc))
    cells, cb = cells[~acc], cb[~acc]
    if cells.shape[0] == 0:
      if not leaf_min > 0.0:
        raise AssertionError(f"adaptive covering: a leaf bound {leaf_min!r} <= 0 was accepted")
      return done(True, None, None, leaf_min, leaf_min, node_min, depth, n_eval, n_leaf,
                  exhausted, tight_stopped)
    need = cb <= 0.0
    n_need = int(np.count_nonzero(need))
    n_child = split ** 3
    if depth < max_depth and n_eval + n_child * cells.shape[0] <= max_cells:
      pass
    elif depth < max_depth and n_need and n_eval + n_child * n_need <= max_cells:
      leaf_min = min(leaf_min, float(cb[~need].min()))
      n_leaf += cells.shape[0] - n_need
      cells, cb = cells[need], cb[need]
      exhausted = tight_stopped = True
    else:
      why = "depth" if depth >= max_depth else "cell"
      if n_need == 0:
        leaf_min = min(leaf_min, float(cb.min()))
        return done(True, None, None, leaf_min, leaf_min, node_min, depth, n_eval,
                    n_leaf + cells.shape[0], True, True)
      reason = (f"adaptive stage: the {why} budget ran out at depth {depth} with {n_need} "
                f"cells of bound <= 0 (min {float(cb.min()):.4e}; max_depth {max_depth}, "
                f"max_cells {max_cells})")
      return done(False, "unproven", reason, min(leaf_min, float(cb.min())), leaf_min, node_min,
                  depth, n_eval, n_leaf, True, tight_stopped)
    cells = (cells[:, None, :] * split + offs[None, :, :]).reshape(-1, 3)
    depth += 1
    hk = h0 / float(split) ** depth

    def coord(i, hk=hk):
      return (i.astype(np.float64) + 0.5) * hk - 0.5 * h0

    vals = _eval_box_cells(box4, fJ, cells, coord, mem_bytes)
    n_eval += cells.shape[0]
    gmin = float(vals[0].min())
    if gmin < node_min:
      node_min = gmin
      node_grid = int(M * split ** depth * (2 if split % 2 == 0 else 1))
    if gmin <= 0.0:
      reason = (f"det L <= 0 at a cell centre of the adaptive covering (min {gmin:.4e} at "
                f"depth {depth}, M={M}): the map folds, the state is not admissible")
      return done(False, "folds", reason, None, leaf_min, node_min, depth, n_eval, n_leaf,
                  exhausted, tight_stopped)
    m_up = min(m_up, gmin)
    cb = beta(vals, 0.5 * hk)
    levels.append({"depth": depth, "h": hk, "n_cells": int(cells.shape[0]), "min_node": gmin,
                   "min_bound": float(cb.min()),
                   "n_open": int(np.count_nonzero(cb < (1.0 - rel_tol) * m_up))})
    if log:
      log(f"  [cover/adaptive] depth {depth} h={hk:.3e}: {cells.shape[0]} cells, min node "
          f"{gmin:.4e}, min bound {float(cb.min()):.4e}, open {levels[-1]['n_open']}")


def _check_cover_options(*, rel_tol, adaptive_max_depth, adaptive_max_cells, adaptive_coarse_M,
                         adaptive_split) -> None:
  """Ranges of the covering options (ValueError). rel_tol must lie in [0, 1): the adaptive
  leaves stop at beta >= (1 - rel_tol) m_up, which must stay a positive target."""
  if not 0.0 <= float(rel_tol) < 1.0:
    raise ValueError(f"cover rel_tol = {rel_tol} must lie in [0, 1)")
  if int(adaptive_max_depth) < 0 or int(adaptive_max_cells) < 0:
    raise ValueError("adaptive_max_depth and adaptive_max_cells must be >= 0")
  if int(adaptive_split) < 2:
    raise ValueError(f"adaptive_split = {adaptive_split} must be >= 2")
  if adaptive_coarse_M is not None and int(adaptive_coarse_M) < 1:
    raise ValueError(f"adaptive_coarse_M = {adaptive_coarse_M} must be a positive grid size")


def cover_interval(spec: dict, *, rel_tol: float = 0.01, max_M: int = 1024,
                   mem_bytes: int = 1 << 28, log=None, raise_on_failure: bool = True,
                   adaptive: bool = True, adaptive_max_depth: int = 24,
                   adaptive_max_cells: int = 10_000_000, adaptive_coarse_M: int | None = None,
                   adaptive_split: int = 2) -> dict:
  """Two-sided bounds a_L <= min det L, max det L <= b_L over the whole torus.

  Rule (second-order covering; rigorous in exact arithmetic):
    Let g be a real trigonometric polynomial with coefficients g_hat(n) and let xi* be a
    global minimizer, so grad g(xi*) = 0. The nearest node xi_j of a uniform grid with
    M points per axis satisfies |xi_j,i - xi*_i| <= pi / M, and Taylor with the
    Lagrange remainder gives g(xi_j) = g(xi*) + (1/2) delta^T Hess g(eta) delta with
      |delta^T Hess g delta| <= sum_n |g_hat(n)| (n . delta)^2 <= (pi / M)^2 W2,
      W2 = sum_n (|n_x| + |n_y| + |n_z|)^2 |g_hat(n)|.
    Hence   min g >= min_grid g - (1/2)(pi / M)^2 W2,
    and by the same argument at a global maximizer
            max g <= max_grid g + (1/2)(pi / M)^2 W2.
  Nested grids M = 2^j M_c are used until the penalty is at most rel_tol * min_grid g
  (or M > max_M). The best bound over all levels is kept. A floating-point guard
  _FP_REL * sum_n |g_hat(n)| (>= sup |g|) is subtracted from a and added to b.

  Adaptive stage (adaptive=True). It runs only when the uniform grids end 'unproven',
  never after a node with det L <= 0 (a proven fold). The uniform penalty falls only as
  M^-2 everywhere, while a small minimum (det L ~ 1e-4 at the fold floor of a trained map)
  sits in a few small regions, so the stage refines only there.
    Cell rule (first order; rigorous in exact arithmetic). Let c be a node of the uniform
    grid of spacing h = 2 pi / M and its cell the cube |x_i - c_i| <= r, r = h / 2 = pi / M
    (the same per-axis distance as the global rule; the cells tile the torus). For x = c +
    delta in the cell, Taylor with the Lagrange remainder on the segment [c, x] gives, for
    some eta on it,
      g(x) = g(c) + grad g(c) . delta + (1/2) delta^T Hess g(eta) delta,
    where |grad g(c) . delta| <= sum_i |d_i g(c)| r = r ||grad g(c)||_1 and, because
    delta^T Hess g(eta) delta = -sum_n g_hat(n) (n . delta)^2 e^{i n.eta},
      |delta^T Hess g(eta) delta| <= sum_n |g_hat(n)| (n . delta)^2 <= r^2 W2.
    Hence every x in the cell satisfies
      g(x) >= beta(c, r) = g(c) - r ||grad g(c)||_1 - (1/2) r^2 W2,
    with g(c) and grad g(c) exact from the spectrum (coefficients g_hat(n), i n g_hat(n)).
    It needs no minimizer, so the minimum of beta over ANY set of cells that tiles the
    torus is a lower bound on min g. (At the cell of a minimizer the gradient term is
    second order too, which is why refinement there converges.)
    Coarse level M_a: the 4 coefficient boxes (g, d_x g, d_y g, d_z g) are evaluated on the
    M_a grid plane by plane (_planes_from_box, chunks of z-planes within mem_bytes) and only
    the cells that are not leaves ('open' cells) are kept. M_a is adaptive_coarse_M when
    given; else the coarse pass starts on the first uniform grid M_c and is repeated on the
    doubled grid while more than _ADAPTIVE_OPEN_FRAC of its cells (or more than
    adaptive_max_cells) are open, up to the last uniform grid: a large open set is cheaper
    by FFT on a finer uniform grid than cell by cell. The passes are recorded.
    Refinement: a cell that is not a leaf is split into split^3 sub-cells of half-width
    r / split, centres c + (2 j + 1 - split) r / split per axis (j = 0 .. split - 1; +-h/4
    for split 2), which tile it exactly; each gets the same rule with its own r. Sub-cells
    are evaluated by sparse separable sums (_eval_box_cells).
    Leaves: a cell is a leaf when beta > 0 and beta >= (1 - rel_tol) m_up, m_up the
    smallest node value seen so far (an attained value, so m_up >= min g and a leaf bound is
    within rel_tol of min g); rel_tol must lie in [0, 1) (ValueError otherwise). When the budget cannot refine every open cell, the cells with beta <= 0 are
    refined first and the positive ones become leaves (looser but proven).
    Outcome: proven when every leaf has beta > 0; a_L = max(uniform bound, min leaf beta).
    A centre with g <= 0 proves a fold ('folds'). If adaptive_max_depth or
    adaptive_max_cells (refined cells evaluated, all depths) runs out with a cell of
    beta <= 0 left, the result is 'unproven' and a_L = max(uniform bound, min beta over the
    leaves and the open cells), still a valid lower bound. b_L is the uniform b.
    Guards: beta is computed as g(c) - _FP_REL L1 - (||grad g(c)||_1 + _FP_REL W1)(r + pad)
    - (1/2) W2 (r + pad)^2 with L1 = sum_n |g_hat(n)| and pad = _CELL_PAD (covers the
    rounding of the computed centres).

  Failures: det L <= 0 at a grid node proves a fold ('folds'); a lower bound that stays
  <= 0 up to max_M and through the adaptive stage decides nothing ('unproven'). Both raise
  CertifyError unless raise_on_failure is False, in which case the dict comes back with
  proven False, the failure kind and the message (a_L may then be <= 0). The certifier
  records the failure in map.invertibility before it stops, so a proven fold is
  recorded as a fact about the map instead of a missing certificate.
  """
  Jbox, fJ, DJ = spec["box"], spec["freqs"], spec["D_J"]
  _check_cover_options(rel_tol=rel_tol, adaptive_max_depth=adaptive_max_depth,
                       adaptive_max_cells=adaptive_max_cells,
                       adaptive_coarse_M=adaptive_coarse_M, adaptive_split=adaptive_split)
  if adaptive and adaptive_coarse_M is not None and int(adaptive_coarse_M) < len(fJ):
    raise ValueError(f"adaptive_coarse_M = {adaptive_coarse_M} is smaller than the coefficient "
                     f"box of det L ({len(fJ)} labels per axis)")
  nabs = np.abs(fJ).astype(np.float64)
  S1 = nabs[:, None, None] + nabs[None, :, None] + nabs[None, None, :]
  absJ = np.abs(Jbox)
  W2 = float(np.sum(S1 ** 2 * absJ))
  W1 = float(np.sum(S1 * absJ))
  L1 = float(np.sum(absJ))
  fp_guard = _FP_REL * L1
  Mc = _fast_len(max(2 * DJ + 2, 8))
  levels = []
  a_best, b_best = -np.inf, np.inf
  failure = reason = None
  M = Mc
  while True:
    zs_all = _TWO_PI * np.arange(M) / M
    per_plane = 16 * M * M * 3
    Z = int(max(1, min(M, mem_bytes // per_plane)))
    gmin, gmax = np.inf, -np.inf
    for s in range(0, M, Z):
      vals = _planes_from_box(Jbox, fJ, fJ, fJ, zs_all[s:s + Z], M).real
      gmin = min(gmin, float(vals.min()))
      gmax = max(gmax, float(vals.max()))
    pen = 0.5 * (math.pi / M) ** 2 * W2
    lo = gmin - pen - fp_guard
    hi = gmax + pen + fp_guard
    a_best = max(a_best, lo)
    b_best = min(b_best, hi)
    levels.append({"M": M, "grid_min": gmin, "grid_max": gmax, "penalty": pen,
                   "lower": lo, "upper": hi})
    if log:
      log(f"  [cover] M={M} grid [{gmin:.6f}, {gmax:.6f}] penalty {pen:.3e}")
    if gmin <= 0.0:
      failure = "folds"
      reason = (f"det L <= 0 on the proof grid (min {gmin:.4e} at M={M}): the map folds, "
                "the state is not admissible")
      break
    if pen <= rel_tol * gmin or 2 * M > max_M:
      break
    M = 2 * M
  ad = None
  if failure is None and not a_best > 0.0:
    failure = "unproven"
    reason = (f"the covering cannot prove det L > 0 (best lower bound {a_best:.4e}); raise "
              "cover_max_M")
    if adaptive:
      if adaptive_coarse_M is not None:
        M_a = M_cap = int(adaptive_coarse_M)
        why = "fixed by adaptive_coarse_M"
      else:
        M_a, M_cap = Mc, levels[-1]["M"]
        why = (f"first uniform grid M={Mc}, doubled (FFT) while more than "
               f"{_ADAPTIVE_OPEN_FRAC:.4g} of the cells are open, up to the last uniform "
               f"grid M={M_cap}")
      ad = _cover_adaptive(spec, M=M_a, M_cap=M_cap, m_up=min(lv["grid_min"] for lv in levels),
                           rel_tol=rel_tol, max_depth=int(adaptive_max_depth),
                           max_cells=int(adaptive_max_cells), split=int(adaptive_split),
                           mem_bytes=mem_bytes, log=log)
      ad["stats"]["coarse_choice"] = why
      if ad["failure"] == "folds":
        failure, reason = "folds", ad["reason"]
      else:
        a_best = max(a_best, float(ad["lower"]))
        if ad["proven"] and a_best > 0.0:
          failure = reason = None
        else:
          reason = (f"the covering cannot prove det L > 0 (best lower bound {a_best:.4e}; "
                    f"{ad['reason']}); raise cover_max_M or the adaptive budget "
                    "(cover_adaptive_max_cells, cover_adaptive_max_depth)")
  if failure is not None and raise_on_failure:
    raise CertifyError(reason)
  return {"a_L": a_best, "b_L": b_best, "W2": W2, "W1": W1, "L1": L1, "fp_guard": fp_guard,
          "proven": failure is None, "failure": failure, "reason": reason,
          "levels": levels, "rel_tol": rel_tol, "max_M": max_M,
          "adaptive_enabled": bool(adaptive), "adaptive": None if ad is None else ad["stats"],
          "policy": "second-order covering on nested uniform grids, W2 from the exact "
                    "spectrum; when that ends undecided, an adaptive first-order cell "
                    "covering: beta = g(c) - r ||grad g(c)||_1 - W2 r^2 / 2 per cell with the "
                    "exact gradient, cells split into split^3 (default 2^3) where beta is "
                    "below the target, proven when every leaf has beta > 0; guarded floating "
                    "point, not interval arithmetic"}


_T_OF = np.array([[[_THIRD_OF[(a, b, k)] for b in range(3)] for a in range(3)] for k in range(3)])
_CUBE_SIGNS = ((1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (1.0, -1.0, 1.0), (1.0, -1.0, -1.0))
_LAM_FLOATS_PER_POINT = 140


def lambda_spectrum(m: OneLayerMap) -> dict:
  """Exact coefficients for the lambda_min(S) covering of a one-layer map.

  S(x) = B^-1/2 L(x) B^1/2 = I + C H(x) C,  C = B^1/2 (the symmetric root of the SPD B),
  H = Hess phi: the symmetric matrix whose smallest eigenvalue the training fold guard keeps
  above its floor (fdpw/fold_guard.py, fold_metrics_from_jacobians, lam_min; there
  B = (J0 J0^T)^-1 = B_raise and L = J0^-1 J). S is similar to L, so det S = det L. Its
  entries are real trigonometric polynomials of per-axis degree d with coefficients
    S_hat(0) = I,   S_hat(n) = C H_hat(n) C = -phi_hat(n) (C n)(C n)^T   (n != 0),
  because H_hat(n) = -n n^T phi_hat(n). Each S_hat(n) is rank one, so its spectral norm is
  exact: ||S_hat(n)||_2 = |phi_hat(n)| |C n|^2 = |phi_hat(n)| n^T B n. The derivative d_k S
  has coefficients i n_k S_hat(n), and d_k S = C (d_k H) C with (d_k H)_ab = d_a d_b d_k phi.
  The covering therefore evaluates 16 fields of phi (the 6 independent Hessian and the 10
  independent third derivatives; symmetry, instead of the 6 + 18 independent entries of S and
  its gradient) and transforms them pointwise with C (_lambda_cell_values).

  Returns box (16, K, K, K) with labels freqs (K = 2 d + 1; HESS_IDX then THIRD_IDX), C,
  d, W1S = sum_n |n|_1 ||S_hat(n)||_2, W2S = sum_n |n|_1^2 ||S_hat(n)||_2, and the scales of
  the floating-point guards: lam_scale = sqrt(3) + 3 ||B||_2 sum_n |n|_2^2 |phi_hat(n)| (>=
  sup ||S||_F, and it dominates the round-off of the evaluated S and of eigvalsh) and
  grad_scale = 3 ||B||_2 sum_n |n|_1 |n|_2^2 |phi_hat(n)| (>= sum_k sup ||d_k S||_F).
  Raises CertifyError when B is not symmetric positive definite (no real C exists).
  """
  B = np.asarray(m.B, dtype=np.float64)
  w, V = np.linalg.eigh(0.5 * (B + B.T))
  if not float(w.min()) > 0.0:
    raise CertifyError(f"B is not positive definite (smallest eigenvalue {float(w.min()):.3e}): "
                       "the lambda_min(S) covering needs S = I + B^1/2 Hess phi B^1/2")
  Cm = (V * np.sqrt(w)) @ V.T
  box, f = m.deriv_box(((),) + HESS_IDX + THIRD_IDX)
  absphi = np.abs(box[0])
  n = f.astype(np.float64)
  nx, ny, nz = n[:, None, None], n[None, :, None], n[None, None, :]
  nBn = (B[0, 0] * nx * nx + B[1, 1] * ny * ny + B[2, 2] * nz * nz
         + 2.0 * (B[0, 1] * nx * ny + B[0, 2] * nx * nz + B[1, 2] * ny * nz))
  n1 = np.abs(nx) + np.abs(ny) + np.abs(nz)
  n2sq = nx * nx + ny * ny + nz * nz
  snorm = absphi * np.maximum(nBn, 0.0)
  B2 = float(w.max())
  return {"box": box[1:], "freqs": f, "d": int(m.d_ax), "C": Cm, "B_eigs": w,
          "W1S": float(np.sum(n1 * snorm)), "W2S": float(np.sum(n1 * n1 * snorm)),
          "S_hat_norm_sum": float(np.sum(snorm)),
          "lam_scale": math.sqrt(3.0) + 3.0 * B2 * float(np.sum(n2sq * absphi)),
          "grad_scale": 3.0 * B2 * float(np.sum(n1 * n2sq * absphi))}


def _lambda_cell_values(lspec: dict, vals: np.ndarray):
  """lambda_min(S), det S and the first-order factor G at points, from the 16 phi fields.

  vals: (16, P) real values of the HESS_IDX and THIRD_IDX derivatives of phi. Returns
  (lam, det, G), each (P,): lam the smallest eigenvalue of S (numpy eigvalsh, backward
  stable), det = det S = det L (the 3x3 cofactor formula), and
    G = max over s in {+-1}^3 of ||sum_k s_k d_k S||_F,
  which bounds ||sum_k delta_k d_k S||_2 for every |delta_k| <= 1: the Frobenius norm bounds
  the spectral norm, and a norm of a linear function of delta is convex, so its maximum over
  the cube is at a vertex (four sign patterns up to a global sign; G <= sum_k ||d_k S||_F).
  """
  Cm = lspec["C"]
  H = _hess_from6(vals[:6])
  S = np.einsum("ac,cbp->abp", Cm, np.einsum("acp,cb->abp", H, Cm))
  for i in range(3):
    S[i, i] += 1.0
  T = vals[6 + _T_OF]
  D = np.einsum("ac,kcbp->kabp", Cm, np.einsum("kacp,cb->kabp", T, Cm))
  Gm = np.einsum("kabp,labp->klp", D, D)
  diag = Gm[0, 0] + Gm[1, 1] + Gm[2, 2]
  q = None
  for s in _CUBE_SIGNS:
    qs = diag + 2.0 * (s[0] * s[1] * Gm[0, 1] + s[0] * s[2] * Gm[0, 2] + s[1] * s[2] * Gm[1, 2])
    q = qs if q is None else np.maximum(q, qs)
  G = np.sqrt(np.maximum(q, 0.0))
  lam = np.linalg.eigvalsh(np.moveaxis(S, -1, 0))[:, 0]
  return lam, _det3(S), G


def _nonpositive_verdict(lam: np.ndarray, det: np.ndarray) -> tuple[str, int] | None:
  """The outcome of a batch of centres with some lambda_min(S) <= 0, or None if there is none.

  ('folds', i) when some centre i has det S = det L <= 0 (a proven fold, the det stage's
  criterion), else ('unproven', i) with i the smallest lambda_min: lambda_min <= 0 with
  det > 0 means an even number of negative eigenvalues there, which this method cannot turn
  into a fold (it shows only that det L vanishes somewhere, by continuity from the minimum of
  phi, where S >= I), and no cell containing that centre can get beta > 0.
  """
  low = lam <= 0.0
  if not np.any(low):
    return None
  fold = det <= 0.0
  if np.any(fold):
    return "folds", int(np.flatnonzero(fold)[np.argmin(det[fold])])
  return "unproven", int(np.argmin(lam))


def _cover_lambda_cells(lspec: dict, *, M: int, M_cap: int, rel_tol: float, max_depth: int,
                        max_cells: int, split: int = 2, mem_bytes: int = 1 << 28,
                        log=None) -> dict:
  """The adaptive covering of lambda_min(S); the rule is in the cover_lambda docstring.

  Cells exactly as in _cover_adaptive: depth-k cells of half-width r_k = (h / 2) / split^k,
  h = 2 pi / M_a, centres x(i) = -h / 2 + (i + 1/2) h / split^k per axis. The coarse level
  is the uniform grid M (plane-wise FFT, z chunks within mem_bytes), repeated on 2M, ...
  (never above M_cap) while more than _ADAPTIVE_OPEN_FRAC of its cells, or more than
  max_cells, are open. Returns {"proven", "failure", "reason", "lower", "stats"}: lower is a
  valid lower bound on min lambda_min(S) (the minimum of beta over cells that tile the torus)
  unless a centre had lambda_min <= 0 (then None).
  """
  t0 = time.time()
  box, f = lspec["box"], lspec["freqs"]
  W2S = float(lspec["W2S"])
  fp_guard = _FP_REL * float(lspec["lam_scale"])
  grad_guard = _FP_REL * float(lspec["grad_scale"])
  split = int(split)
  nf = box.shape[0]

  def beta(lam, G, r):
    re = r + _CELL_PAD
    return lam - fp_guard - (G + grad_guard) * re - 0.5 * W2S * re * re

  stats = {"split": split, "max_depth": int(max_depth), "max_cells": int(max_cells),
           "W2S": W2S, "W1S": float(lspec["W1S"]), "fp_guard": fp_guard,
           "grad_guard": grad_guard, "rel_tol": rel_tol, "d": int(lspec["d"])}
  coarse_passes = []
  levels = []
  stats.update(coarse_passes=coarse_passes, levels=levels)
  node = {"lam": np.inf, "grid": None, "det": None}

  def note_nodes(lam, det, grid):
    """Track the smallest centre value. Returns the failure kind ('folds' | 'unproven') when
    a centre has lambda_min <= 0 (_nonpositive_verdict; node then holds that centre), else
    None."""
    i = int(np.argmin(lam))
    if float(lam[i]) < node["lam"]:
      node.update(lam=float(lam[i]), grid=int(grid), det=float(det[i]))
    bad = _nonpositive_verdict(lam, det)
    if bad is None:
      return None
    kind, j = bad
    node.update(lam=float(lam[j]), grid=int(grid), det=float(det[j]))
    return kind

  def done(proven, failure, reason, lower, leaf_min, depth, n_eval, n_leaf, exhausted,
           tight_stopped):
    stats.update(depth_reached=depth, n_cells_evaluated=int(n_eval), n_leaf_cells=int(n_leaf),
                 min_leaf_bound=float(leaf_min) if np.isfinite(leaf_min) else None,
                 min_node_value=node["lam"], min_node_grid_M=node["grid"],
                 min_node_detL=node["det"], budget_exhausted=bool(exhausted),
                 tightening_stopped=bool(tight_stopped), wall_s=time.time() - t0)
    if log:
      log(f"  [cover/lambda] {'proven' if proven else failure}: depth {depth}, {n_eval} refined "
          f"cells evaluated, min leaf bound {stats['min_leaf_bound']}, {stats['wall_s']:.1f}s")
    return {"proven": proven, "failure": failure, "reason": reason, "lower": lower,
            "stats": stats}

  def nonpositive(kind, where):
    """A centre with lambda_min(S) <= 0: no cell containing it can get beta > 0."""
    if kind == "folds":
      return "folds", (f"det L = det S <= 0 at a cell centre of the lambda covering ({where}; "
                       f"lambda_min {node['lam']:.4e}, det L {node['det']:.4e}): the map folds, "
                       "the state is not admissible")
    return "unproven", (f"lambda_min(S) = {node['lam']:.4e} <= 0 at a cell centre of the lambda "
                        f"covering ({where}) while det L = {node['det']:.4e} > 0 there (an even "
                        "number of negative eigenvalues): this method cannot prove the map "
                        "invertible")

  m_up = np.inf
  while True:
    h0 = _TWO_PI / M
    last = 2 * M > M_cap
    store = max_cells if last else min(max_cells, int(_ADAPTIVE_OPEN_FRAC * M ** 3))
    zs_all = _TWO_PI * np.arange(M) / M
    per_plane = M * M * (16 * nf * 3 + 8 * _LAM_FLOATS_PER_POINT)
    Z = int(max(1, min(M, mem_bytes // per_plane)))
    keep_idx, keep_b = [], []
    n_keep = 0
    leaf_min = open_min = np.inf
    for s in range(0, M, Z):
      vals = _planes_from_box(box, f, f, f, zs_all[s:s + Z], M).real
      zc = vals.shape[1]
      lam, det, G = _lambda_cell_values(lspec, vals.reshape(nf, -1))
      kind = note_nodes(lam, det, M)
      if kind is not None:
        failure, reason = nonpositive(kind, f"a node of the coarse grid M={M}")
        stats.update(coarse_M=int(M), n_coarse_cells=M ** 3, n_coarse_open=None)
        return done(False, failure, reason, None, leaf_min, 0, 0, 0, False, False)
      m_up = min(m_up, node["lam"])
      target = (1.0 - rel_tol) * m_up
      b = beta(lam, G, 0.5 * h0).reshape(zc, M, M)
      ok = (b > 0.0) & (b >= target)
      if np.any(ok):
        leaf_min = min(leaf_min, float(b[ok].min()))
      nb = int(ok.size - np.count_nonzero(ok))
      if nb:
        bad = ~ok
        open_min = min(open_min, float(b[bad].min()))
        if n_keep + nb <= store:
          zi, xi, yi = np.nonzero(bad)
          keep_idx.append(np.stack([xi, yi, zi + s], axis=1).astype(np.int64))
          keep_b.append(b[bad])
        n_keep += nb
    coarse_passes.append({"M": int(M), "n_open": int(n_keep), "min_node": node["lam"],
                          "min_bound": min(leaf_min, open_min)})
    if log:
      log(f"  [cover/lambda] coarse M={M}: {n_keep} of {M ** 3} cells open "
          f"(min lambda_min at a node {node['lam']:.4e})")
    if n_keep <= store or last:
      break
    M = 2 * M
  stats.update(coarse_M=int(M), n_coarse_cells=M ** 3, n_coarse_open=int(n_keep))
  levels.append({"depth": 0, "h": h0, "n_cells": M ** 3, "min_node": node["lam"],
                 "min_bound": min(leaf_min, open_min), "n_open": int(n_keep)})
  if n_keep > store:
    if open_min > 0.0:
      lower = min(leaf_min, open_min)
      return done(True, None, None, lower, lower, 0, 0, M ** 3, True, True)
    reason = (f"lambda covering: {n_keep} open cells at the coarse level M={M} exceed the cell "
              f"budget {max_cells}")
    return done(False, "unproven", reason, min(leaf_min, open_min), leaf_min, 0, 0,
                M ** 3 - n_keep, True, False)
  cells = np.concatenate(keep_idx) if keep_idx else np.zeros((0, 3), np.int64)
  cb = np.concatenate(keep_b) if keep_b else np.zeros(0)
  n_leaf = M ** 3 - n_keep
  offs = np.array([(a, b_, c) for a in range(split) for b_ in range(split)
                   for c in range(split)], dtype=np.int64)
  chunk = int(max(4096, mem_bytes // (8 * _LAM_FLOATS_PER_POINT)))
  depth = n_eval = 0
  exhausted = tight_stopped = False
  while True:
    target = (1.0 - rel_tol) * m_up
    acc = (cb > 0.0) & (cb >= target)
    if np.any(acc):
      leaf_min = min(leaf_min, float(cb[acc].min()))
      n_leaf += int(np.count_nonzero(acc))
    cells, cb = cells[~acc], cb[~acc]
    if cells.shape[0] == 0:
      if not leaf_min > 0.0:
        raise AssertionError(f"lambda covering: a leaf bound {leaf_min!r} <= 0 was accepted")
      return done(True, None, None, leaf_min, leaf_min, depth, n_eval, n_leaf, exhausted,
                  tight_stopped)
    need = cb <= 0.0
    n_need = int(np.count_nonzero(need))
    n_child = split ** 3
    if depth < max_depth and n_eval + n_child * cells.shape[0] <= max_cells:
      pass
    elif depth < max_depth and n_need and n_eval + n_child * n_need <= max_cells:
      leaf_min = min(leaf_min, float(cb[~need].min()))
      n_leaf += cells.shape[0] - n_need
      cells, cb = cells[need], cb[need]
      exhausted = tight_stopped = True
    else:
      why = "depth" if depth >= max_depth else "cell"
      if n_need == 0:
        leaf_min = min(leaf_min, float(cb.min()))
        return done(True, None, None, leaf_min, leaf_min, depth, n_eval,
                    n_leaf + cells.shape[0], True, True)
      reason = (f"lambda covering: the {why} budget ran out at depth {depth} with {n_need} "
                f"cells of bound <= 0 (min {float(cb.min()):.4e}; max_depth {max_depth}, "
                f"max_cells {max_cells})")
      return done(False, "unproven", reason, min(leaf_min, float(cb.min())), leaf_min, depth,
                  n_eval, n_leaf, True, tight_stopped)
    cells = (cells[:, None, :] * split + offs[None, :, :]).reshape(-1, 3)
    cells = cells[np.lexsort((cells[:, 0], cells[:, 1], cells[:, 2]))]
    depth += 1
    hk = h0 / float(split) ** depth
    grid_k = int(M * split ** depth * (2 if split % 2 == 0 else 1))

    def coord(i, hk=hk):
      return (i.astype(np.float64) + 0.5) * hk - 0.5 * h0

    cb = np.empty(cells.shape[0])
    gmin = np.inf
    for s in range(0, cells.shape[0], chunk):
      vals = _eval_box_cells(box, f, cells[s:s + chunk], coord, mem_bytes)
      lam, det, G = _lambda_cell_values(lspec, vals)
      kind = note_nodes(lam, det, grid_k)
      gmin = min(gmin, float(lam.min()))
      if kind is not None:
        failure, reason = nonpositive(kind, f"depth {depth}, M={M}")
        return done(False, failure, reason, None, leaf_min, depth, n_eval + s + lam.size,
                    n_leaf, exhausted, tight_stopped)
      cb[s:s + chunk] = beta(lam, G, 0.5 * hk)
    n_eval += cells.shape[0]
    m_up = min(m_up, gmin)
    levels.append({"depth": depth, "h": hk, "n_cells": int(cells.shape[0]), "min_node": gmin,
                   "min_bound": float(cb.min()),
                   "n_open": int(np.count_nonzero(cb < (1.0 - rel_tol) * m_up))})
    if log:
      log(f"  [cover/lambda] depth {depth} h={hk:.3e}: {cells.shape[0]} cells, min lambda_min "
          f"{gmin:.4e}, min bound {float(cb.min()):.4e}, open {levels[-1]['n_open']}")


def cover_lambda(m: OneLayerMap, *, rel_tol: float = 0.01, max_depth: int = 24,
                 max_cells: int = 10_000_000, coarse_M: int | None = None,
                 max_coarse_M: int = 256, split: int = 2, mem_bytes: int = 1 << 28,
                 log=None) -> dict:
  """A second invertibility proof for one-layer gradient maps: lambda_min(S) > 0.

  Why: the fold guard keeps lambda_min(S) >= 0.05 on the density grid and production maps
  sit ON that floor; near each nucleus all three eigenvalues of S are about 0.05, so det L =
  lambda_1 lambda_2 lambda_3 is about 1.25e-4 and steep, and the first-order det L covering
  (cover_interval) needs ever more cells there (9 Ha SiC: out of 10M cells at depth 2).
  lambda_min(S) itself has 400 times more margin (0.05) and degree d instead of 3 d.

  Conclusion. S = B^-1/2 L B^1/2 is similar to L, so lambda_min(S(x)) >= lambda_lb > 0 at
  every x gives det L(x) = det S(x) >= lambda_lb^3 > 0 everywhere (all three eigenvalues are
  >= lambda_lb), and the homotopy argument of the det covering (y = xi + t B grad phi, t in
  [0, 1]; here det L_t = det(I + t C H C) > 0 along the whole path, because every eigenvalue
  of I + t C H C is >= min(1, lambda_lb) > 0) makes the map a degree-1 covering of the torus,
  hence a diffeomorphism.

  Rule (first order with an integral remainder; rigorous in exact arithmetic). S has the
  exact coefficients S_hat(n) of lambda_spectrum. For a cell of half-width r per axis
  around a centre c and x = c + delta in it (|delta_k| <= r), Taylor's formula with the
  INTEGRAL remainder (the mean-value form does not hold for matrix-valued functions) gives
    S(x) - S(c) = sum_k delta_k d_k S(c) + R,
    R = int_0^1 (1 - t) delta^T (nabla^2 S)(c + t delta) delta dt,
  and delta^T (nabla^2 S)(y) delta = -sum_n S_hat(n) (n . delta)^2 e^{i n.y}, so
    ||R||_2 <= int_0^1 (1 - t) dt sum_n ||S_hat(n)||_2 (n . delta)^2
            <= (1/2) r^2 W2S,   W2S = sum_n |n|_1^2 ||S_hat(n)||_2
  (|n . delta| <= r |n|_1; ||S_hat(n)||_2 = |phi_hat(n)| n^T B n exactly, rank one). The
  linear term: ||sum_k delta_k d_k S(c)||_2 <= r G(c), G(c) = max over s in {+-1}^3 of
  ||sum_k s_k d_k S(c)||_F (_lambda_cell_values; at most r sum_k ||d_k S(c)||_2 up to the
  Frobenius factor). Weyl's inequality for the symmetric S(x) = S(c) + E,
  lambda_min(S(x)) >= lambda_min(S(c)) - ||E||_2, then gives for every x in the cell
    lambda_min(S(x)) >= beta = lambda_min(S(c)) - r G(c) - (1/2) r^2 W2S,
  with S(c) and d_k S(c) exact from the coefficients (no critical point assumed).

  Refinement exactly as the det L stage (_cover_adaptive): the cells tile the torus; a
  coarse uniform grid M_a (coarse_M when given; else the first grid >= 2 d + 2, doubled by
  FFT while more than _ADAPTIVE_OPEN_FRAC of its cells are open, up to max_coarse_M);
  leaves need beta > 0 and beta >= (1 - rel_tol) m_up (m_up the smallest centre value of
  lambda_min seen, an attained value); every other cell splits into split^3 children with
  centres c + (2 j + 1 - split) r / split per axis (+-r/2 for split 2); the budgets are
  max_depth and max_cells (refined cells evaluated, all depths), and when the budget covers
  only the cells with beta <= 0 the positive cells become leaves (looser, still proven).
  Outcome: proven when every leaf has beta > 0; lower_bound = min leaf beta <= min
  lambda_min(S); det_lower_bound = lower_bound^3 <= min det L.
  A centre with lambda_min(S) <= 0: no cell around it can be proven. That alone does NOT
  show det L <= 0 there (two negative eigenvalues give det > 0), so it ends 'unproven';
  only det S(c) <= 0 at a centre is a proven fold ('folds'), the det stage's criterion.
  Guards: beta = lambda_min(S(c)) - _FP_REL lam_scale - (G(c) + _FP_REL grad_scale)(r + pad)
  - (1/2) W2S (r + pad)^2, pad = _CELL_PAD (lambda_spectrum states the scales; they dominate
  the round-off of the evaluated S, d_k S and of the backward-stable eigvalsh, whose error
  is a few eps ||S||_2). Guarded floating point, not interval arithmetic.

  Returns {"proven", "failure" (None | 'folds' | 'unproven'), "reason", "lower_bound",
  "det_lower_bound", the stage statistics, "policy"}. Raises nothing for an undecided or
  folded map; ValueError for bad options, CertifyError when B is not positive definite.
  """
  _check_cover_options(rel_tol=rel_tol, adaptive_max_depth=max_depth,
                       adaptive_max_cells=max_cells, adaptive_coarse_M=coarse_M,
                       adaptive_split=split)
  if int(max_coarse_M) < 1:
    raise ValueError(f"max_coarse_M = {max_coarse_M} must be a positive grid size")
  lspec = lambda_spectrum(m)
  K = len(lspec["freqs"])
  if coarse_M is not None:
    if int(coarse_M) < K:
      raise ValueError(f"coarse_M = {coarse_M} is smaller than the coefficient box of S "
                       f"({K} labels per axis)")
    M_a = M_cap = int(coarse_M)
    why = "fixed by coarse_M"
  else:
    M_a = _fast_len(max(K + 1, 8))
    M_cap = max(M_a, int(max_coarse_M))
    why = (f"first grid M={M_a} (>= 2 d + 2), doubled (FFT) while more than "
           f"{_ADAPTIVE_OPEN_FRAC:.4g} of the cells are open, up to M={M_cap}")
  res = _cover_lambda_cells(lspec, M=M_a, M_cap=M_cap, rel_tol=rel_tol,
                            max_depth=int(max_depth), max_cells=int(max_cells),
                            split=int(split), mem_bytes=mem_bytes, log=log)
  st = res["stats"]
  st["coarse_choice"] = why
  lower = res["lower"]
  proven = bool(res["proven"]) and lower is not None and lower > 0.0
  reason = res["reason"]
  if res["failure"] == "unproven" and reason and "budget" in reason:
    reason += ("; raise the lambda budget (cover_lambda_max_cells, cover_lambda_max_depth) or "
               "cover_lambda_max_coarse_M")
  return {"method": "lambda_covering", "proven": proven,
          "failure": None if proven else (res["failure"] or "unproven"),
          "reason": None if proven else reason,
          "lower_bound": None if lower is None else float(lower),
          "det_lower_bound": float(lower) ** 3 if proven else None,
          "rel_tol": rel_tol, "max_coarse_M": int(max_coarse_M),
          "B_eigs": lspec["B_eigs"], "S_hat_norm_sum": lspec["S_hat_norm_sum"], **st,
          "policy": "adaptive first-order cell covering of lambda_min(S), S = B^-1/2 L B^1/2 = "
                    "I + B^1/2 Hess phi B^1/2: beta = lambda_min(S(c)) - r G(c) - W2S r^2 / 2 "
                    "(integral Taylor remainder, Weyl), W2S = sum |n|_1^2 ||S_hat(n)||_2 from "
                    "the exact coefficients; proven when every leaf has beta > 0, then det L "
                    ">= lower_bound^3; guarded floating point, not interval arithmetic"}


def reciprocal_basis(A) -> np.ndarray:
  """Rows b_j with a_i . b_j = 2 pi delta_ij."""
  return 2.0 * math.pi * np.linalg.inv(np.asarray(A, dtype=np.float64)).T


def _in_box(labels, box):
  """Whether integer labels (..., 3) lie in the fftfreq label set of an index box."""
  ok = np.ones(labels.shape[:-1], dtype=bool)
  for i, B in enumerate(box):
    lo, hi = -(int(B) // 2), int(B) - int(B) // 2 - 1
    ok &= (labels[..., i] >= lo) & (labels[..., i] <= hi)
  return ok


def inscribed_sphere_radius(A, box) -> float:
  """Radius of the largest G sphere inside an index box (fdpw.grids convention)."""
  A = np.asarray(A, dtype=np.float64)
  return float(np.min(math.pi * np.asarray(box, dtype=np.float64) / np.linalg.norm(A, axis=1)))


def _box_labels(B: int) -> np.ndarray:
  """Integer labels covering an index box AND its mirror image, in fftfreq order.

  An even box's fftfreq set holds -B/2 but not +B/2. The production series takes the real
  part, which puts half of every -B/2 term at +B/2, so both labels must be present. The
  symmetric set -B/2..B/2 is exactly the fftfreq set of length B+1.
  """
  B = int(B)
  return _freqs(B + 1 if B % 2 == 0 else B)


def _vext_box_series(A, positions, charges, box, *, bw: float = 0.0, sphere: bool = False,
                     shift=None):
  """V_G of the production series on the symmetric labels of its box (e^{+i G.r}).

  V_lr(r) = Re sum_{G in box} W_G e^{-i G.r}, W_G = (4 pi / (Omega G^2)) e^{-G^2 bw^2 / 4}
  sum_a Z_a e^{-i G.tau_a}, V_ext = -V_lr. In the e^{+i G.r} convention the coefficient of
  G is -(4 pi / (Omega G^2)) e^{-G^2 bw^2 / 4} sum_a Z_a e^{+i G.tau_a} h(G) with
  h(G) = ([G in box] + [-G in box]) / 2, on labels that hold both halves of the Nyquist
  planes (h = 1/2 at -B/2 and at +B/2). Times the sphere mask |G| < R_inscribed(box)
  (1 - 1e-9) if sphere; times e^{-i G.s} for a shift s. Returns (V, (fx, fy, fz)).
  """
  A = np.asarray(A, dtype=np.float64)
  pos = np.asarray(positions, dtype=np.float64)
  Z = np.asarray(charges, dtype=np.float64)
  vol = abs(float(np.linalg.det(A)))
  Bm = reciprocal_basis(A)
  fx, fy, fz = (_box_labels(b) for b in box)
  lab = np.stack(np.meshgrid(fx, fy, fz, indexing="ij"), -1)
  G = lab.astype(np.float64) @ Bm
  G2 = np.sum(G * G, -1)
  phase = np.zeros(G2.shape, dtype=np.complex128)
  for za, ta in zip(Z, pos):
    phase += za * np.exp(1j * (G @ ta))
  with np.errstate(divide="ignore", invalid="ignore"):
    V = -(4.0 * math.pi / vol) * phase / G2 * np.exp(-G2 * float(bw) ** 2 / 4.0)
  V[G2 == 0.0] = 0.0
  h = 0.5 * (_in_box(lab, box).astype(np.float64) + _in_box(-lab, box).astype(np.float64))
  V = V * h
  if sphere:
    R = inscribed_sphere_radius(A, box)
    V = V * (G2 < R * R * (1.0 - 1e-9))
  if shift is not None:
    V = V * np.exp(-1j * (G @ np.asarray(shift, dtype=np.float64)))
  return V, (fx, fy, fz)


def vext_coefficients(A, positions, charges, shape, *, bw: float = 0.0, box=None,
                      sphere: bool = False, shift=None, fold: bool = False) -> np.ndarray:
  """Coefficients V_n of V_ext on an FFT grid (e^{+i G.r} convention), V_0 = 0.

  box given: the production series of _vext_box_series (both Nyquist halves), folded onto
  the grid by label mod shape, which is what sampling the series at the grid points does;
  with a box no larger than the grid only the two Nyquist halves of a box equal to the grid
  share a grid label. fold=True allows a box larger than the grid (for comparison);
  otherwise that is refused. The short-range Ewald part is masked to zero within 6 bw of
  every nucleus and is below 1e-12 Ha everywhere else at bw = 1e-3; it is bounded
  separately.
  box None: every G of the grid (a converged box), no Nyquist weights.
  """
  if box is not None:
    if not fold and any(int(bb) > int(g) for bb, g in zip(box, shape)):
      raise CertifyError(f"V_ext box {tuple(box)} exceeds the density grid {tuple(shape)}; "
                         "raise the density grid")
    V, (fx, fy, fz) = _vext_box_series(A, positions, charges, box, bw=bw, sphere=sphere,
                                       shift=shift)
    out = np.zeros(tuple(int(x) for x in shape), dtype=np.complex128)
    ix = [np.mod(f, int(n)) for f, n in zip((fx, fy, fz), shape)]
    np.add.at(out, (ix[0][:, None, None], ix[1][None, :, None], ix[2][None, None, :]), V)
    return out
  A = np.asarray(A, dtype=np.float64)
  pos = np.asarray(positions, dtype=np.float64)
  Z = np.asarray(charges, dtype=np.float64)
  vol = abs(float(np.linalg.det(A)))
  Bm = reciprocal_basis(A)
  fx, fy, fz = (_freqs(n) for n in shape)
  lab = np.stack(np.meshgrid(fx, fy, fz, indexing="ij"), -1)
  G = lab.astype(np.float64) @ Bm
  G2 = np.sum(G * G, -1)
  phase = np.zeros(G2.shape, dtype=np.complex128)
  for za, ta in zip(Z, pos):
    phase += za * np.exp(1j * (G @ ta))
  with np.errstate(divide="ignore", invalid="ignore"):
    V = -(4.0 * math.pi / vol) * phase / G2 * np.exp(-G2 * float(bw) ** 2 / 4.0)
  V[G2 == 0.0] = 0.0
  if shift is not None:
    V = V * np.exp(-1j * (G @ np.asarray(shift, dtype=np.float64)))
  return V


def vext_continuum_mean(charges, A, *, bandwidth, ewald: bool, anc_a: int = -1) -> float:
  """Continuum spatial mean of the production V_ext series (fdpw.vext_recipe, numpy copy).

  Zero for the Fourier part; with the Ewald split the masked short-range mean
  -(4 pi sum Z / V)(1 / eta^2)[erfc(x)/4 - x^2 erfc(x)/2 + x e^{-x^2} / (2 sqrt pi)],
  x = eta r_m, r_m = max(1e-9, 6 bw).
  """
  if int(anc_a) != -1:
    raise CertifyError(f"only the bare Coulomb nucleus (anc.a = -1) is supported, got {anc_a}")
  if not ewald or bandwidth is None or float(bandwidth) <= 0.0:
    return 0.0
  bw = float(bandwidth)
  eta = 1.0 / bw
  x = eta * max(1e-9, 6.0 * bw)
  mom = 0.25 * math.erfc(x) - 0.5 * x * x * math.erfc(x) + x * math.exp(-x * x) / (
    2.0 * math.sqrt(math.pi))
  vol = abs(float(np.linalg.det(np.asarray(A, dtype=np.float64))))
  return -4.0 * math.pi * float(np.sum(charges)) / vol * mom / (eta * eta)


def _param_value(x):
  return np.asarray(getattr(x, "value", x))


def one_layer_spec(flow) -> tuple[OneLayerMap | None, dict]:
  """The exact one-layer description of an invariant-potential flow, or None.

  InvariantPotentialFlow without a neural head, or DeepInvariantPotentialFlow with one
  layer. Everything else (more layers, an MLP head, other classes) is None.
  """
  cls = type(flow).__name__
  info = {"class": cls}
  if cls == "InvariantPotentialFlow":
    hidden = int(getattr(flow, "_hidden", 0) or 0)
    info.update(n_layers=1, hidden=hidden, capped=False)
    if hidden > 0:
      return None, info
    theta = _param_value(flow.coeffs_real).astype(np.float64)
    tmax = getattr(flow, "_theta_max", None)
    if bool(getattr(flow, "trainable", True)) and tmax is not None:
      theta = float(tmax) * np.tanh(theta)
      info["theta_max"] = float(tmax)
  elif cls == "DeepInvariantPotentialFlow":
    nl = int(flow.n_layers)
    info.update(n_layers=nl, hidden=0, capped=True, delta=float(getattr(flow, "_delta", np.nan)))
    kappa = _param_value(flow.kappa)
    info["cap_usage"] = [float(np.sum(np.abs(np.asarray(flow.layer_theta(l))) * kappa))
                         for l in range(nl)]
    if nl != 1:
      return None, info
    theta = np.asarray(flow.layer_theta(0), dtype=np.float64)
  else:
    info.update(n_layers=int(getattr(flow, "n_layers", 0) or 0), hidden=None, capped=False)
    return None, info
  V = _param_value(flow.V_pos).astype(np.complex128)
  N = _param_value(flow.N_pos)
  B = _param_value(flow.B_raise).astype(np.float64)
  aff = flow.affine_transform
  Maff = _param_value(aff.M).astype(np.float64)
  m = OneLayerMap(Maff=Maff, B=B, N=N, a=theta @ V)
  info.update(n_star=int(V.shape[0]), n_pos=int(V.shape[1]), d_ax=m.d_ax,
              theta_l1=float(np.sum(np.abs(theta))))
  nBn = np.einsum("ni,ij,nj->n", np.asarray(N, dtype=np.float64), B, np.asarray(N, dtype=np.float64))
  kappa1 = 2.0 * np.abs(V) @ nBn
  info["hessian_bound"] = float(np.sum(np.abs(theta) * kappa1))
  return m, info


_HOMOTOPY_ARGUMENT = ("det L >= a_L > 0 everywhere and the map is homotopic to the identity "
                      "(y = xi + t B grad phi, t in [0, 1]), so it is a diffeomorphism of "
                      "the torus")
_LAMBDA_ARGUMENT = ("lambda_min(S) >= lambda_lb > 0 everywhere, S = B^-1/2 L B^1/2 = I + B^1/2 "
                    "Hess phi B^1/2 is similar to L, so det L = det S >= lambda_lb^3 > 0 "
                    "everywhere, and along the homotopy y = xi + t B grad phi (t in [0, 1]) to "
                    "the identity every eigenvalue of I + t B^1/2 Hess phi B^1/2 stays >= "
                    "min(1, lambda_lb) > 0, so the map is a diffeomorphism of the torus")
_CAP_ARGUMENT = "every layer is the gradient map of a strictly convex function (cap)"


_LAMBDA_RECORD_KEYS = ("proven", "failure", "lower_bound", "det_lower_bound", "coarse_M",
                       "depth_reached", "n_cells_evaluated", "n_leaf_cells", "min_leaf_bound",
                       "min_node_value", "min_node_detL", "min_node_grid_M", "budget_exhausted",
                       "tightening_stopped", "rel_tol", "wall_s")


def detL_interval(cover: dict, lam: dict | None) -> dict:
  """The proven interval [a_L, b_L] of det L that the sizing and kinetic tiers use.

  a_L is a lower bound on min det L in every case: the det covering's a_L, or, when the
  lambda_min(S) covering is proven, lambda_lb^3 if that is larger (det L = det S is the
  product of three eigenvalues of S, each >= lambda_lb). b_L is always the det covering's
  (the uniform rule max det L <= max_grid + penalty, valid whatever the minimum). proven:
  either covering proved det L > 0 everywhere (then a_L > 0). source names where a_L came
  from: 'covering' or 'lambda_covering'.
  """
  a_L = float(cover["a_L"])
  out = {"a_L": a_L, "b_L": float(cover["b_L"]), "proven": bool(cover.get("proven")),
         "source": "covering"}
  if lam is not None and lam.get("proven") and lam.get("det_lower_bound") is not None:
    lam3 = float(lam["det_lower_bound"])
    if lam3 > 0.0:
      out["proven"] = True
      if not a_L >= lam3:
        out.update(a_L=lam3, source="lambda_covering")
  return out


def invertibility_record(minfo: dict, cover: dict | None, lam: dict | None = None, *,
                         argument: str | None = None) -> dict:
  """map.invertibility of a certificate: the fields of the covering plus a verdict and a method.

  verdict: 'invertible' | 'folds' | 'unproven' | 'no_statement';
  method: 'covering' | 'lambda_covering' | 'cap' | 'hessian_bound' | None.

  Every class gets a verdict: the uncapped one-layer map has no a-priori bound, so its
  invertibility rests on this record alone, in one field.

  One-layer maps (cover given, from cover_interval; lam from cover_lambda, which the
  certifier runs only after the det covering ended 'unproven'):
    proven covering            -> invertible (covering)
    a grid node with det L <= 0 -> folds (covering), even for a capped map: a fold at a
                                  node is a fact about the map, so if the cap and the
                                  grid ever disagreed the record fails closed (a
                                  cell centre of the adaptive stage counts as a node)
    otherwise, a proven lambda covering -> invertible (lambda_covering); min_detL_lower_bound
                                  becomes max(det covering a_L, lambda_lb^3), a valid lower
                                  bound on det L, with min_lambda_lower_bound = lambda_lb
    otherwise, a lambda covering centre with det L <= 0 -> folds (lambda_covering)
    otherwise, a cap with every layer usage < 1      -> invertible (cap)
    otherwise, hessian_bound < 1 (S >= (1 - bound) I) -> invertible (hessian_bound)
    otherwise                                        -> unproven (covering; the reason
                                                        names both coverings when both ran)
  Capped stacks without a covering: the cap (invertible or unproven).
  Every other class: no_statement.
  """
  capped = bool(minfo.get("capped"))
  cap_ok = all(float(u) < 1.0 for u in minfo.get("cap_usage", [2.0])) if capped else None
  if cover is not None:
    a_L = float(cover["a_L"])
    proven = bool(cover["proven"]) if "proven" in cover else bool(a_L > 0.0)
    inv = {"invertible_by_covering": proven, "min_detL_lower_bound": a_L,
           "argument": argument or _HOMOTOPY_ARGUMENT}
    ad = cover.get("adaptive")
    if "adaptive" in cover:
      inv["covering_stage"] = "adaptive" if ad else "uniform"
    if capped:
      inv["invertibility_certified_by_cap"] = cap_ok
    monotone = float(minfo.get("hessian_bound", np.inf)) < 1.0
    if monotone:
      inv["monotone_by_hessian_bound"] = True
    if proven:
      inv.update(verdict="invertible", method="covering")
      return inv
    levels = cover.get("levels") or []
    grid_min = float(levels[-1]["grid_min"]) if levels else None
    failure = cover.get("failure")
    if failure is None:
      failure = "folds" if grid_min is not None and grid_min <= 0.0 else "unproven"
    inv["reason"] = cover.get("reason") or (
      f"the covering cannot prove det L > 0 (best lower bound {a_L:.4e})")
    inv["grid_min_detL"] = grid_min
    inv["grid_M"] = int(levels[-1]["M"]) if levels else None
    if ad and ad.get("min_node_value") is not None and (
        grid_min is None or float(ad["min_node_value"]) < grid_min):
      inv["grid_min_detL"] = float(ad["min_node_value"])
      inv["grid_M"] = int(ad.get("min_node_grid_M") or ad["coarse_M"])
      inv["adaptive_depth"] = int(ad.get("depth_reached") or 0)
    if failure == "folds":
      inv.update(verdict="folds", method="covering")
      return inv
    if lam is not None:
      inv["lambda_covering"] = {k: lam.get(k) for k in _LAMBDA_RECORD_KEYS}
      iv = detL_interval(cover, lam)
      if iv["proven"]:
        lam_lb = float(lam["lower_bound"])
        inv.update(invertible_by_lambda_covering=True, min_lambda_lower_bound=lam_lb,
                   min_detL_lower_bound=iv["a_L"], min_detL_lower_bound_source=iv["source"],
                   min_detL_lower_bound_det_covering=a_L, argument=_LAMBDA_ARGUMENT,
                   verdict="invertible", method="lambda_covering")
        inv["det_covering_reason"] = inv.pop("reason")
        return inv
      inv["invertible_by_lambda_covering"] = False
      inv["reason"] = (f"{inv['reason']}; lambda_min(S) covering: "
                       f"{lam.get('reason') or 'not proven'}")
      if lam.get("failure") == "folds" and lam.get("min_node_detL") is not None:
        inv["grid_min_detL"] = float(lam["min_node_detL"])
        inv["grid_M"] = int(lam.get("min_node_grid_M") or lam.get("coarse_M") or 0) or None
        inv.update(verdict="folds", method="lambda_covering")
        return inv
    if capped and cap_ok:
      inv.update(verdict="invertible", method="cap")
    elif monotone:
      inv.update(verdict="invertible", method="hessian_bound")
    else:
      inv.update(verdict="unproven", method="covering")
    return inv
  if capped:
    return {"invertibility_certified_by_cap": cap_ok, "argument": _CAP_ARGUMENT,
            "verdict": "invertible" if cap_ok else "unproven", "method": "cap"}
  return {"note": "no invertibility statement for this map class", "verdict": "no_statement",
          "method": None}
