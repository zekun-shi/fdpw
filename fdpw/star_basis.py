"""Space-group operations of a crystal and the invariant star functions of a potential map.

Host-side set-up that needs numpy only (fdpw.invpot_flow holds the maps themselves).
"""

from __future__ import annotations

import itertools

import numpy as np


def find_space_group_ops(
  cell_vectors: np.ndarray,
  positions: np.ndarray,
  charges: np.ndarray,
  tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
  """Numerically find space-group ops {W|tau} in row fractional convention.

  Same construction as the flow_adapt sym_mu penalty (validated on diamond
  Fd-3m: 48 ops, group-averaged residual ~1e-18): candidate point ops are
  the 48 signed permutations in Cartesian space, mapped to the fractional
  row convention W = A S^T A^{-1}; kept if integer and if some tau maps the
  species-resolved atom set to itself mod 1. Row action: u -> u @ W + tau.

  Returns:
    (W (n_ops, 3, 3) float-integer, tau (n_ops, 3)).
  """
  A = np.asarray(cell_vectors, dtype=np.float64)
  Ainv = np.linalg.inv(A)
  frac = (np.asarray(positions, dtype=np.float64) @ Ainv) % 1.0
  species = np.asarray(charges)
  ops_W, ops_tau = [], []
  for perm in itertools.permutations(range(3)):
    for signs in itertools.product([1.0, -1.0], repeat=3):
      S = np.zeros((3, 3))
      for i, (p, sg) in enumerate(zip(perm, signs)):
        S[i, p] = sg
      W = A @ S.T @ Ainv
      if not np.allclose(W, np.round(W), atol=1e-8):
        continue
      W = np.round(W)
      for j in range(len(frac)):
        tau = (frac[j] - frac[0] @ W) % 1.0
        new = (frac @ W + tau) % 1.0
        ok = all(
          any(
            species[b] == species[a]
            and np.allclose((new[a] - frac[b] + 0.5) % 1.0 - 0.5, 0.0, atol=tol)
            for b in range(len(frac))
          )
          for a in range(len(frac))
        )
        if ok:
          ops_W.append(W)
          ops_tau.append(tau)
          break
  if not ops_W:
    raise ValueError("no space-group ops found (not even identity?)")
  return np.stack(ops_W), np.stack(ops_tau)


def resolve_space_group_ops(
  cell_vectors: np.ndarray,
  positions: np.ndarray,
  charges: np.ndarray,
  ops=None,
  tol: float = 1e-6,
):
  """Return (ops_W, ops_tau) for the group the flow should be invariant under.

  The symmetry is PRESCRIBED, not discovered. Deriving it from the geometry
  is only the default convenience, and it is the wrong behaviour in at
  least three situations:

    * a molecule in a box has no crystal symmetry at all -- an arbitrarily
      oriented molecule yields the identity alone, and that is the correct
      answer, not a failure;
    * an ablation may want a DELIBERATELY reduced group;
    * inference can silently return the wrong group. A truncated basis-atom
      coordinate (1.418713 for a/4 = 1.4187135, 8.8e-8 in fractional units)
      once slipped inside `tol` and produced 48 accepted operations with a
      poisoned tau, which then failed the equivariance check at 1.5e-2.

  ops:
    None | "auto"        -> derive from the geometry
    "layout"             -> derive from the NEGATED positions, which is the
                            frame the density and V_ext actually occupy.
                            fdpw/potential.py builds the structure factor
                            as sum_a Z_a exp(-i G.R_a) and evaluates the
                            real-space potential as sum_G V_G exp(-i G.r),
                            so every field is built around -R_a. The energy
                            does not change under this inversion, but "auto"
                            returns the symmetry of the mirror image of the
                            structure that the fields have. Use "layout"
                            whenever the flow must match a field produced
                            by this code.
    "none" | "trivial"   -> the trivial group {identity}: the star basis
                            degenerates to the full REAL band-limited
                            Fourier basis in the cutoff ball, which is
                            exactly right when there is no symmetry to
                            exploit (n_star = 2 n_pos).
    (ops_W, ops_tau)     -> use these verbatim; no inference, no tolerance.
  """
  dim = int(np.asarray(cell_vectors).shape[0])
  if ops is None or (isinstance(ops, str) and ops.lower() == "auto"):
    return find_space_group_ops(cell_vectors, positions, charges, tol=tol)
  if isinstance(ops, str) and ops.lower() == "layout":
    return find_space_group_ops(
      cell_vectors, -np.asarray(positions, dtype=np.float64), charges, tol=tol)
  if isinstance(ops, str):
    if ops.lower() in ("none", "trivial", "c1", "p1"):
      return (np.eye(dim, dtype=int)[None, ...],
              np.zeros((1, dim), dtype=float))
    raise ValueError(f"unknown ops specification {ops!r}")
  W, tau = ops
  W = np.asarray(W)
  tau = np.asarray(tau, dtype=float)
  if W.ndim != 3 or W.shape[1:] != (dim, dim) or tau.shape != (W.shape[0], dim):
    raise ValueError(
      f"prescribed ops must be (n_ops,{dim},{dim}) and (n_ops,{dim}); "
      f"got {W.shape} and {tau.shape}"
    )
  return W, tau


def ops_digest(ops_W: np.ndarray, ops_tau: np.ndarray) -> str:
  """Short, order-independent hash of a set of space-group ops {W|tau} (provenance)."""
  import hashlib

  rows = sorted(
    tuple(np.round(np.asarray(W), 6).ravel().tolist()) + tuple(np.round(np.asarray(t) % 1.0, 6).tolist())
    for W, t in zip(ops_W, ops_tau)
  )
  return hashlib.sha256(repr(rows).encode()).hexdigest()[:16]


def _build_invariant_star_basis(
  cell_vectors: np.ndarray,
  ops_W: np.ndarray,
  ops_tau: np.ndarray,
  ecut_flow: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Build an orthonormal real basis of space-group-invariant potentials.

  phi lives on the u-torus: phi(u) = sum_n a_n exp(2 pi i n.u), n integer
  Miller rows. Under u -> u @ W + tau the coefficient index maps as
  m = n @ W^T with phase exp(2 pi i tau.n); group-averaging the elementary
  exponentials yields the symmetrized stars, whose real span is extracted by
  an SVD in the real (Re, Im) positive-half parametrization (the C-fixed
  subspace a_{-n} = conj(a_n) is a REAL vector space; a complex SVD could
  rotate phases out of it).

  Returns:
    (N_pos (n_pos, 3) int Miller, V_pos (n_star, n_pos) complex,
     G_phys (n_pos, 3) Cartesian G for each positive-half Miller row).
  """
  A = np.asarray(cell_vectors, dtype=np.float64)
  recip = 2.0 * np.pi * np.linalg.inv(A).T

  g_max = np.sqrt(2.0 * ecut_flow)
  a_norms = np.linalg.norm(A, axis=1)
  n_max = np.ceil(g_max * a_norms / (2.0 * np.pi)).astype(int) + 1
  ranges = [np.arange(-n, n + 1) for n in n_max]
  miller = np.array(np.meshgrid(*ranges, indexing="ij")).reshape(3, -1).T
  G_all = miller @ recip
  G_sq = np.sum(G_all**2, axis=-1)
  keep = (G_sq > 1e-10) & (G_sq <= 2.0 * ecut_flow)
  N_full = miller[keep].astype(np.int64)
  n_full = N_full.shape[0]
  if n_full == 0:
    raise ValueError(f"ecut_flow={ecut_flow} keeps no G-vectors")

  index_of = {tuple(int(x) for x in row): i for i, row in enumerate(N_full)}

  pos_mask = np.zeros(n_full, dtype=bool)
  for i, row in enumerate(N_full):
    r = tuple(int(x) for x in row)
    if r > tuple(-x for x in r):
      pos_mask[i] = True
  N_pos = N_full[pos_mask]
  pos_index = {tuple(int(x) for x in row): j for j, row in enumerate(N_pos)}
  n_pos = N_pos.shape[0]

  n_ops = ops_W.shape[0]
  Wt = [ops_W[o].T for o in range(n_ops)]

  visited = np.zeros(n_full, dtype=bool)
  candidates = []
  for i0 in range(n_full):
    if visited[i0]:
      continue
    n0 = N_full[i0]
    w = np.zeros(n_full, dtype=np.complex128)
    for o in range(n_ops):
      m = tuple(int(x) for x in (n0 @ Wt[o]))
      if m not in index_of:
        raise ValueError(
          f"G-set not closed under space group: {n0} -> {m}. "
          "The |G| cutoff should be exactly group-closed."
        )
      im = index_of[m]
      visited[im] = True
      visited[index_of[tuple(-x for x in m)]] = True
      w[im] += np.exp(2j * np.pi * float(ops_tau[o] @ n0)) / n_ops
    Cw = np.zeros_like(w)
    for i, row in enumerate(N_full):
      Cw[index_of[tuple(int(-x) for x in row)]] = np.conj(w[i])
    for v in ((w + Cw) / 2.0, (w - Cw) / 2.0j):
      if np.linalg.norm(v) < 1e-12:
        continue
      x = np.zeros(2 * n_pos)
      for i, row in enumerate(N_full):
        r = tuple(int(x_) for x_ in row)
        if r in pos_index:
          j = pos_index[r]
          x[j] += np.real(v[i])
          x[n_pos + j] += np.imag(v[i])
      candidates.append(x)

  if not candidates:
    raise ValueError("no invariant stars within the cutoff")
  X = np.stack(candidates)
  _, s, VT = np.linalg.svd(X, full_matrices=False)
  keep_rows = s > 1e-8 * s[0]
  V_real = VT[keep_rows]
  V_pos = V_real[:, :n_pos] + 1j * V_real[:, n_pos:]

  G_phys = N_pos @ recip
  return N_pos, V_pos, G_phys
