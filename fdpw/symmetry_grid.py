"""Exact space-group operations on the xi-grid, for irreducible k-meshes.

An irreducible (IBZ) k-mesh evaluates one representative per k-star and weights it by
the star size. The density that comes out is the density of the representatives only;
the density of the crystal is its average over the group. Without that average the IBZ
calculation is a different calculation from the full-mesh one.

On the xi-torus (fractional coordinates u, grid index i with u = i/N mod 1) an op
{W | tau} acts as u -> u W + tau. When N tau is an integer vector it maps grid points to
grid points, so the group average is an exact permutation average, with no interpolation.
The map must be equivariant under the same ops (the invariant-potential flow built with
these ops, or the identity), so that |J| is invariant and symmetrizing rho or |J| rho is
the same thing.

k-points: the basis is a k-independent sphere of G (fdpw.grids.make_frequency_mask), so
k and k + G0 are different calculations. Every k-point is replaced by its shortest image
k - G0 (ties broken deterministically), which makes the star of a representative and the
corresponding full-mesh points the same set of images.
"""

from __future__ import annotations

import dataclasses
import itertools

import jax.numpy as jnp
import numpy as np


def grid_permutations(ops_W, ops_tau, grid_shape, *, tol: float = 1e-8) -> np.ndarray:
  """Flat index maps of the ops on a grid: perms[g, i] = index of u_i W_g + tau_g.

  Raises if some N_a tau_a is not an integer (the op would not map the grid to itself).
  """
  shape = np.asarray(tuple(int(x) for x in grid_shape), dtype=np.int64)
  W_all = np.asarray(ops_W, dtype=np.float64)
  tau_all = np.asarray(ops_tau, dtype=np.float64)
  shifts = tau_all * shape[None, :]
  if np.max(np.abs(shifts - np.rint(shifts))) > tol:
    bad = int(np.argmax(np.max(np.abs(shifts - np.rint(shifts)), axis=1)))
    raise ValueError(
      f"space-group op {bad} has tau={tau_all[bad].tolist()}: N*tau is not an integer on "
      f"the grid {tuple(shape.tolist())}; choose N so that every fractional translation "
      "maps grid points to grid points"
    )
  shifts = np.rint(shifts).astype(np.int64)
  idx = np.stack(
    np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1
  ).reshape(-1, len(shape))
  perms = np.empty((W_all.shape[0], idx.shape[0]), dtype=np.int64)
  for g, (W, s) in enumerate(zip(W_all, shifts)):
    Wi = np.rint(W).astype(np.int64)
    j = np.mod(idx @ Wi + s[None, :], shape[None, :])
    perms[g] = np.ravel_multi_index(tuple(j.T), tuple(shape))
  return perms


def symmetrize_scalar(f, perms):
  """Group average of a scalar field on the grid: (1/|G|) sum_g f(g u).

  f: (..., *grid). perms: (n_ops, M) from grid_permutations for that grid, or the PointOrbits of
  grid_orbits: the group average at a point is the average over its orbit, one scatter and one
  gather instead of n_ops gathers (equal to round-off).
  """
  if isinstance(perms, PointOrbits):
    return perms.average(f)
  perms = jnp.asarray(perms)
  n_ops, M = perms.shape
  lead = f.shape[: f.ndim - _grid_ndim(f, M)]
  flat = jnp.reshape(f, lead + (M,))
  acc = jnp.zeros_like(flat)
  for g in range(n_ops):
    acc = acc + jnp.take(flat, perms[g], axis=-1)
  return jnp.reshape(acc / n_ops, f.shape)


def symmetrize_scalar_ops(f, ops_W, ops_tau, grid_shape, *, tol: float = 1e-8):
  """symmetrize_scalar without the (n_ops, M) index table: each op's map is built on the fly.

  The table of grid_permutations is n_ops x M int64, 12.6 GB for 48 ops on the 320^3 grid of
  the 5N refinement at N = 64,
  and 2.7 GB held during the whole SCF on the 192^3 production grid. Here op g sends grid index
  u to (u W_g + N tau_g) mod N, computed from three broadcast integer ranges and gathered one op
  at a time, so the peak is a few grid-sized int32 arrays. Same gathers, same summation order:
  the result is bit-identical to symmetrize_scalar(f, grid_permutations(ops_W, ops_tau, shape)).
  """
  shape = tuple(int(x) for x in grid_shape)
  W_all = np.rint(np.asarray(ops_W, dtype=np.float64)).astype(np.int64)
  tau_all = np.asarray(ops_tau, dtype=np.float64)
  shifts = tau_all * np.asarray(shape, dtype=np.float64)[None, :]
  if np.max(np.abs(shifts - np.rint(shifts))) > tol:
    bad = int(np.argmax(np.max(np.abs(shifts - np.rint(shifts)), axis=1)))
    raise ValueError(
      f"space-group op {bad} has tau={tau_all[bad].tolist()}: N*tau is not an integer on "
      f"the grid {shape}; choose N so that every fractional translation maps grid points to "
      "grid points"
    )
  shifts = np.rint(shifts).astype(np.int64)
  M = int(np.prod(shape))
  n_ops = int(W_all.shape[0])
  lead = f.shape[: f.ndim - _grid_ndim(f, M)]
  flat = jnp.reshape(f, lead + (M,))
  axes = [jnp.arange(n, dtype=jnp.int32).reshape(
    tuple(n if a == b else 1 for b in range(len(shape)))) for a, n in enumerate(shape)]
  strides = [int(np.prod(shape[a + 1:])) for a in range(len(shape))]
  acc = jnp.zeros_like(flat)
  for g in range(n_ops):
    idx = None
    for a in range(len(shape)):
      comp = sum(int(W_all[g, b, a]) * axes[b] for b in range(len(shape)) if W_all[g, b, a] != 0)
      comp = jnp.mod(comp + int(shifts[g, a]), shape[a]) if not isinstance(comp, int) else \
        jnp.full((1,) * len(shape), (comp + int(shifts[g, a])) % shape[a], dtype=jnp.int32)
      term = comp * strides[a]
      idx = term if idx is None else idx + term
    idx = jnp.broadcast_to(idx, shape).reshape(-1)
    acc = acc + jnp.take(flat, idx, axis=-1)
  return jnp.reshape(acc / n_ops, f.shape)


def _grid_ndim(f, M) -> int:
  size = 1
  for nd in range(1, f.ndim + 1):
    size *= int(f.shape[f.ndim - nd])
    if size == M:
      return nd
  raise ValueError(f"trailing axes of shape {f.shape} do not hold {M} grid points")


def canonical_kpoint_images(kpts_frac, recip_rows, *, search: int = 2) -> np.ndarray:
  """Replace each fractional k by its shortest image k - m (m integer), deterministically.

  recip_rows: (3, 3) reciprocal lattice vectors as rows (B = 2 pi A^{-T}).
  Among images of equal length (to 1e-10 relative) the lexicographically smallest
  fractional vector is chosen, so the result does not depend on the input image.
  """
  B = np.asarray(recip_rows, dtype=np.float64)
  k = np.asarray(kpts_frac, dtype=np.float64)
  base = k - np.floor(k + 0.5)
  shifts = np.asarray(list(itertools.product(range(-search, search + 1), repeat=k.shape[1])))
  out = np.empty_like(base)
  for i, kb in enumerate(base):
    cands = kb[None, :] - shifts
    lens = np.sum((cands @ B) ** 2, axis=1)
    best = np.min(lens)
    near = cands[lens <= best * (1 + 1e-10) + 1e-14]
    near = np.round(near, 12)
    order = np.lexsort(tuple(near[:, d] for d in reversed(range(near.shape[1]))))
    out[i] = near[order[0]]
  return out


@dataclasses.dataclass(frozen=True)
class PointOrbits:
  """Which points of a set to evaluate, and how every other point follows from them.

  Point i is the image of point rep[inv[i]] under the op {W_fwd[i] | tau}: u_i = u_rep W_fwd[i]
  + tau (mod 1), in the row convention of grid_permutations. rep is padded with copies of its
  first entry to a multiple of `pad`, so that a chunked evaluation divides it.
    rep     (R,) indices of the evaluated points (int32);
    inv     (M,) position in rep of the representative of each point (int32);
    op      (M,) index into ops_fwd of the op that takes the representative to the point;
    ops_fwd (n_ops, 3, 3) the W matrices (float64);
    n_orbits the number of distinct representatives (R before padding).
  """

  rep: np.ndarray
  inv: np.ndarray
  op: np.ndarray
  ops_fwd: np.ndarray
  n_orbits: int

  @property
  def n_points(self) -> int:
    return int(self.inv.shape[0])

  def expand(self, values):
    """An invariant scalar given at the representatives, on every point."""
    return jnp.take(values, jnp.asarray(self.inv), axis=0)

  def average(self, f):
    """The mean of f (..., *grid) over the orbit of every grid point."""
    M = self.n_points
    lead = f.shape[: f.ndim - _grid_ndim(f, M)]
    flat = jnp.reshape(f, lead + (M,))
    inv = jnp.asarray(self.inv)
    size = np.bincount(self.inv, minlength=self.n_orbits).astype(np.float64)
    mean = jnp.zeros(lead + (self.n_orbits,), dtype=f.dtype).at[..., inv].add(flat) / size
    return jnp.reshape(jnp.take(mean, inv, axis=-1), f.shape)

  def expand_inverse_metric(self, g_inv):
    """The inverse metric (xi indices up): g^-1(u W + tau) = W^T g^-1(u) W."""
    W = jnp.asarray(self.ops_fwd)[jnp.asarray(self.op)]
    return jnp.swapaxes(W, -2, -1) @ self.expand(g_inv) @ W

  def expand_covector(self, a):
    """A gradient in xi (indices down): a(u W + tau) = a(u) W^-T."""
    Wi = jnp.asarray(np.linalg.inv(self.ops_fwd))[jnp.asarray(self.op)]
    return jnp.einsum("nab,nb->na", Wi, self.expand(a))

  def expand_position(self, r, u, cell_vectors):
    """The mapped points r (R, 3): r(u_i) = [f(u_rep) W + (u_i - u_rep W)] A, f = r A^-1.

    u (M, 3): the fractional coordinates of all points as the map receives them, so the
    lattice vector between the image of the representative and the listed point is kept."""
    A = jnp.asarray(cell_vectors)
    W = jnp.asarray(self.ops_fwd)[jnp.asarray(self.op)]
    u = jnp.asarray(u)
    du = (r @ jnp.linalg.inv(A)) - u[jnp.asarray(self.rep)]
    return (u + jnp.einsum("na,nab->nb", self.expand(du), W)) @ A


def _pad_orbits(best, best_op, ops_W, pad: int) -> PointOrbits:
  rep, inv = np.unique(best, return_inverse=True)
  n = int(rep.shape[0])
  extra = (-n) % max(1, int(pad))
  if extra:
    rep = np.concatenate([rep, np.full(extra, rep[0], dtype=rep.dtype)])
  ops_fwd = np.rint(np.linalg.inv(np.asarray(ops_W, dtype=np.float64)))
  return PointOrbits(
    rep=rep.astype(np.int32), inv=np.asarray(inv).reshape(-1).astype(np.int32),
    op=best_op.astype(np.int32), ops_fwd=ops_fwd, n_orbits=n,
  )


def grid_orbits(ops_W, ops_tau, grid_shape, *, pad: int = 1024, tol: float = 1e-8) -> PointOrbits:
  """The orbits of a uniform grid under a space group (the ops must form a group).

  The representative is the smallest index of the orbit; the ops are applied one at a time, so
  the host memory is a few grid-sized integer arrays, not the table of grid_permutations.
  Raises, as grid_permutations does, if an op does not map the grid to itself.
  """
  shape = tuple(int(x) for x in grid_shape)
  dim = len(shape)
  W_all = np.asarray(ops_W, dtype=np.float64)
  shifts = np.asarray(ops_tau, dtype=np.float64) * np.asarray(shape, dtype=np.float64)[None, :]
  if np.max(np.abs(shifts - np.rint(shifts))) > tol:
    bad = int(np.argmax(np.max(np.abs(shifts - np.rint(shifts)), axis=1)))
    raise ValueError(
      f"space-group op {bad}: N*tau is not an integer on the grid {shape}; choose N so that every "
      "fractional translation maps grid points to grid points"
    )
  shifts = np.rint(shifts).astype(np.int64)
  axes = [np.arange(n, dtype=np.int64).reshape(tuple(n if a == b else 1 for b in range(dim)))
          for a, n in enumerate(shape)]
  strides = [int(np.prod(shape[a + 1:])) for a in range(dim)]
  best = best_op = None
  for g in range(W_all.shape[0]):
    Wi = np.rint(W_all[g]).astype(np.int64)
    j = 0
    for a in range(dim):
      j = j + strides[a] * np.mod(sum(axes[b] * Wi[b, a] for b in range(dim)) + shifts[g, a], shape[a])
    j = np.broadcast_to(j, shape).reshape(-1)
    if best is None:
      best, best_op = j.copy(), np.full(j.shape, g, dtype=np.int32)
      continue
    less = j < best
    best[less] = j[less]
    best_op[less] = g
  return _pad_orbits(best, best_op, W_all, pad)
