"""Kernels of a fast ground-state run (tasks/fdpw/lean_run.py is the program).

The discretization is that of tasks/fdpw/ground_state_energy.py with point nuclei, the projected
V_ext and products on a grid of `dealias` N points per axis: the same basis and quadratures. One term
differs in a distorted basis, the gradient of the density in PBE. Here grad rho is that of D / J by the
product rule, with the exact gradients of D and J at the grid points; there rho is sampled and
differentiated by FFT, which folds the part of 1 / J above the grid. The two agree when the product grid is
refined. In silicon with the analytical map (N = 32) they are 0.9 meV/atom apart on 3 N points and equal
to 1e-7 meV/atom on 5 N, and the values here change less in between. What differs otherwise is where the
work is done:

  orbital grid m   about (2 N)^3 points, the smallest grid that holds the product of two orbitals.
                   H X, the density and the kinetic stress live here; every field on the product
                   grid enters the Kohn-Sham matrix through its Fourier components in the band
                   |d_i| <= n_i - 1 alone (fdpw._vendor.compact_h), n_i the frequencies per axis.
  product grid F   (dealias N)^3 points: metric, Hartree and exchange-correlation, real FFTs.
  points           the V_ext quadrature: far points on the M_V^3 grid, near points on the polar grids
                   of the nuclei. V_ext is evaluated with its gradient at one point per symmetry
                   orbit, the long-range part by interpolation in a table.

All k-points are one batch. The map gradient is the closed-form derivative of the energy at fixed
orbitals and fixed Hartree potential, pulled back once through the map at the representatives.

Densities are D(xi) = sum occ |psi|^2 = (2 pi)^3 rho |J| on the orbital grid, with cell mean N_e.
Symmetric tensors have six components in the order xx xy xz yy yz zz; components come first.
"""

from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np


SYM = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
_S = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
TWO_PI3 = (2.0 * np.pi) ** 3


def smooth(n: int, step: int = 1) -> int:
  """The smallest multiple of `step` that is >= n and has no prime factor above 5."""

  def rest(n):
    for p in (2, 3, 5):
      while n % p == 0:
        n //= p
    return n

  if n < 1 or step < 1 or rest(step) != 1:
    raise ValueError(f"no grid of at least {n} points in steps of {step} with the prime factors 2, 3 and 5")
  n = -(-int(n) // step) * step
  while rest(n) != 1:
    n += step
  return n


def take(x, i, axis: int = -1):
  """x at the indices i of an axis. All are in range: without the test of every index in jnp.take, which is a kernel of
  its own each time."""
  x, i = jnp.asarray(x), jnp.asarray(i)
  axis, k = axis % x.ndim, i.ndim
  dims = jax.lax.GatherDimensionNumbers(offset_dims=(*range(axis), *range(axis + k, x.ndim + k - 1)),
                                        collapsed_slice_dims=(axis,), start_index_map=(axis,))
  return jax.lax.gather(x, i[..., None], dims, tuple(1 if a == axis else n for a, n in enumerate(x.shape)),
                        mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS)


def signed(m: int) -> np.ndarray:
  return np.rint(np.fft.fftfreq(int(m)) * int(m)).astype(np.int64)


class BandGrid:
  """Real FFT grid M^3 and the transfer of the band |d_i| <= n - 1 from and to other grids.

  A half spectrum has the shape (M, M, M // 2 + 1); its Nyquist planes are always zero."""

  def __init__(self, M: int, n: int):
    self.M, self.n = int(M), int(n)
    if self.M < 2 * self.n - 1:
      raise ValueError(f"a grid of {M} points does not hold the band |d| <= {n - 1}")
    self.pos = np.concatenate([np.arange(n), np.arange(M - n + 1, M)])
    self.at, self.on = np.zeros(M, dtype=np.int32), np.zeros(M, dtype=np.float32)
    self.at[self.pos], self.on[self.pos] = np.arange(2 * n - 1), 1.0

  @property
  def shape(self):
    return (self.M,) * 3

  def crop(self, h):
    """(…, M, M, M // 2 + 1) half spectrum -> (…, 2 n - 1, 2 n - 1, n) band coefficients."""
    p = jnp.asarray(self.pos)
    return take(take(h[..., :self.n], p, axis=-3), p, axis=-2)

  def pad(self, b):
    """The opposite of crop. By lookups: a GPU scatter of complex128 runs one element after the other (8 ms at M = 80),
    and in a concatenation the code that makes b is there once for every part."""
    on = self.on.astype(b.real.dtype)
    b = take(take(b, self.at, -3), self.at, -2) * (on[:, None] * on)[..., None]
    return jnp.pad(b, [(0, 0)] * (b.ndim - 1) + [(0, self.M // 2 + 1 - self.n)])

  def to_band(self, f):
    """Fourier coefficients (normalized by the grid) of the real field f in the band."""
    return self.crop(jnp.fft.rfftn(f, axes=(-3, -2, -1))) / float(self.M) ** 3

  def from_band(self, b, scaled: bool = True):
    """The real field with band coefficients b; scaled=False leaves out the factor M^3."""
    f = jnp.fft.irfftn(self.pad(b), s=self.shape, axes=(-3, -2, -1))
    return f * float(self.M) ** 3 if scaled else f


def sym3_eigvals_min(a, sweeps: int = 5):
  """Smallest eigenvalue of symmetric 3 x 3 matrices given as six arrays (cyclic Jacobi). The sweeps are
  a loop of the program: unrolled they make a kernel that takes 0.6 s to compile."""
  def sweep(_, a):
    a = list(a)
    for p, q in ((0, 1), (0, 2), (1, 2)):
      r = 3 - p - q
      app, aqq, apq = a[_S[p][p]], a[_S[q][q]], a[_S[p][q]]
      arp, arq = a[_S[r][p]], a[_S[r][q]]
      small = jnp.abs(apq) <= 1e-300
      th = (aqq - app) / (2.0 * jnp.where(small, 1.0, apq))
      t = jnp.where(th >= 0.0, 1.0, -1.0) / (jnp.abs(th) + jnp.sqrt(th * th + 1.0))
      t = jnp.where(small, 0.0, t)
      c = 1.0 / jnp.sqrt(t * t + 1.0)
      s = t * c
      a[_S[p][p]], a[_S[q][q]], a[_S[p][q]] = app - t * apq, aqq + t * apq, jnp.zeros_like(apq)
      a[_S[r][p]], a[_S[r][q]] = c * arp - s * arq, s * arp + c * arq
    return tuple(a)

  a = jax.lax.fori_loop(0, sweeps, sweep, tuple(jnp.asarray(x) for x in a))
  return jnp.minimum(jnp.minimum(a[0], a[3]), a[5])


def star_arrays(N_pos, V_pos, A) -> dict:
  """Constants of the layered potential map (LayeredPotentialFlow) for the functions below."""
  N = np.asarray(N_pos, dtype=np.float64)
  A = np.asarray(A, dtype=np.float64)
  if not np.allclose(A, A.T):
    raise ValueError("a map needs a cell given by a symmetric matrix: rotate the crystal")
  V, L = np.asarray(V_pos), np.linalg.cholesky((2.0 * np.pi) ** 2 * np.linalg.inv(A @ A.T))
  n = N @ L
  second = np.stack([n[:, a] * n[:, b] for a, b in SYM])
  K = np.zeros((27, 2 * N.shape[0]))
  K[:6, :N.shape[0]], K[6:9, N.shape[0]:] = -2.0 * second, -2.0 * n.T
  K[9:, N.shape[0]:] = 2.0 * (second[:, None] * n.T[None]).reshape(18, -1)
  return {
    "n": n, "K": K, "in": np.linalg.inv(L), "Li": L, "det0": abs(np.linalg.det(A / (2.0 * np.pi))),
    "out": A / (2.0 * np.pi) @ L,
    "Vr": V.real.copy(), "Vi": V.imag.copy(),
  }


_S9 = np.asarray(_S).reshape(-1)


def _layer(M, th, y, first: bool = False):
  """(z, cos, sin, p) of a layer at the points y (3, P): the sums z = (Re, Im) (2 n, P) over its waves, cosine
  and sine of the phases, and the derivatives p of the potential: second (6), first (3) and third (6 x 3),
  or the first ones alone."""
  ph = M["n"] @ y
  c, s = jnp.cos(ph), jnp.sin(ph)
  a, b = (th @ M["Vr"])[:, None], (th @ M["Vi"])[:, None]
  re, im = a * c - b * s, a * s + b * c
  if first:
    return (re, im), c, s, M["K"][6:9, ph.shape[0]:] @ im
  return (re, im), c, s, M["K"] @ jnp.concatenate([re, im])


def _dot(a, b):
  return sum(x * y for x, y in zip(a, b))


def _full(a):
  """Rows of the symmetric matrix with the six components a."""
  return [[a[_S[i][j]] for j in range(3)] for i in range(3)]


def _product(a, b):
  """a b for matrices given as rows."""
  return [[_dot(r, c) for c in zip(*b)] for r in a]


def _curve(p):
  """(m, C = m^-1, det m, gradient of log det m) from the derivatives p of a layer; m and C have six components."""
  m = [p[k] + (1.0 if a == b else 0.0) for k, (a, b) in enumerate(SYM)]
  c = [m[3] * m[5] - m[4] * m[4], m[2] * m[4] - m[1] * m[5], m[1] * m[4] - m[2] * m[3],
       m[0] * m[5] - m[2] * m[2], m[1] * m[2] - m[0] * m[4], m[0] * m[3] - m[1] * m[1]]
  det = _dot(m[:3], c[:3])
  C = [x * (1.0 / det) for x in c]
  return m, C, det, [sum((1.0 if a == b else 2.0) * C[k] * p[9 + 3 * k + x] for k, (a, b) in enumerate(SYM)) for x in range(3)]


def map_fields(theta, M, x):
  """At the points x (P, 3): (inverse metric (6, P), A' = grad log|J| / 2 (3, P), log|J| (P,), positions (P, 3)) and the
  states (layers, 24, P) of the map for `map_pull` and lean_map.make_metric: y and the rows of Q before each layer,
  the rows of Q^-1 and A' after it.

  The layers are one scan: the program, and the time to compile it, do not grow with their number."""
  def layer(s, th):
    y, Q, Qi, ap, det = s
    p = _layer(M, th, y)[-1]
    m, C, d, g = _curve(p)
    ap = [ap[j] + 0.5 * _dot(g, [q[j] for q in Q]) for j in range(3)]
    new = jax.lax.optimization_barrier((_product(_full(m), Q), _product(Qi, _full(C)), ap, det * d))
    return (y + p[6:9], *new), jnp.concatenate([y, jnp.stack(sum(Q + new[1], []) + new[2])])

  one = jnp.ones(x.shape[0], x.dtype)
  rows = lambda a: [[a[i, j] * one for j in range(3)] for i in range(3)]
  start = M["in"] @ x.T, rows(M["in"]), rows(M["Li"]), [0.0 * one] * 3, M["det0"] * one
  (y, _, Qi, ap, det), states = jax.lax.scan(layer, start, theta)
  *g, ld = jax.lax.optimization_barrier([_dot(Qi[a], Qi[b]) for a, b in SYM] + [jnp.log(jnp.abs(det))])
  return jnp.stack(g), jnp.stack(ap), ld, (M["out"] @ y).T, states


def map_points(theta, M, x):
  """(r(xi) at the points x (P, 3), the points (layers, 3, P) before each layer, for map_positions_pull)."""
  y, before = jax.lax.scan(lambda y, th: (y + _layer(M, th, y, first=True)[-1], y), M["in"] @ x.T, theta)
  return (M["out"] @ y).T, before


def map_positions(theta, M, x):
  """r(xi) at the points x (P, 3)."""
  return map_points(theta, M, x)[0]


def _mm(a, b):
  """a b for matrices (3, 3, ...), as one elementwise loop."""
  return jnp.sum(a[:, :, None] * b[None], axis=1)


def _mv(a, b):
  """a b for matrices (3, 3, ...) and vectors (3, ...)."""
  return jnp.sum(a * b[None], axis=1)


def _t(a):
  return jnp.swapaxes(a, 0, 1)


def _det(a):
  """Determinant of matrices given as rows."""
  (x, y, z), (u, v, w), (p, q, r) = a
  return x * (v * r - w * q) + y * (w * p - u * r) + z * (u * q - v * p)


def unpack(states):
  """(y, Q) before and (Q^-1, A') after each layer, arrays (3, layers, P) and (3, 3, layers, P), from the states of map_fields."""
  s = jnp.swapaxes(states, 0, 1)
  return s[:3], s[3:12].reshape((3, 3) + s.shape[1:]), s[12:21].reshape((3, 3) + s.shape[1:]), s[21:]


def map_pull(theta, M, states, g, ap, ld, r=None):
  """d/dtheta of the sum over the points of g . inverse metric + ap . A' + ld log|J| + r . position, from the states
  of map_fields at these points.

  dQ, the derivative in Q after a layer, is Q^-T W, and W obeys W_l = W_end + (A'_end - A'_l) ap^T: all layers are
  done at once. Only the derivative in y goes from layer to layer, dy <- m dy + b."""
  y, Q, Qi, a = unpack(states)
  (L, P), n = y.shape[1:], M["n"].shape[0]
  a_end, inv = a[:, -1], _mm(Qi[:, :, -1], _t(Qi[:, :, -1]))
  i, j = np.asarray(SYM).T
  both = np.where(i == j, 1.0, 2.0).reshape(6, 1, 1)
  full = lambda s: s[_S9].reshape((3, 3) + s.shape[1:])
  W = ld * np.eye(3)[:, :, None] - 2.0 * _mm(full(g / both[..., 0]), inv)
  W = W[:, :, None] + (a_end[:, None] - a)[:, None] * ap[None, :, None]
  v = 0.5 * _mv(Q, jnp.broadcast_to(ap[:, None], a.shape))

  ph = (M["n"] @ y.reshape(3, -1)).reshape(n, L, P)
  c, s = jnp.cos(ph), jnp.sin(ph)
  u, w = (theta @ M["Vr"]).T[:, :, None], (theta @ M["Vi"]).T[:, :, None]
  re, im = u * c - w * s, u * s + w * c
  p = (M["K"] @ jnp.concatenate([re, im]).reshape(2 * n, -1)).reshape(27, L, P)
  C = _mm(Q, Qi)
  S = full(jnp.sum(p[9:].reshape(6, 3, L, P) * v[None], axis=1))
  H = _mm(_mm(_t(Qi), W), _t(Q)) - _mm(_mm(C, S), C)
  d = jnp.concatenate([0.5 * both * (H + _t(H))[i, j], jnp.zeros((3, L, P), H.dtype),
                       ((both * C[i, j])[:, None] * v[None]).reshape(18, L, P)])
  dz = (M["K"].T @ d.reshape(27, -1)).reshape(2 * n, L, P)
  dre, dim = dz[:n], dz[n:]
  b = (M["n"].T @ (dim * re - dre * im).reshape(n, -1)).reshape(3, L, P)
  dy = [jnp.zeros((3, P), H.dtype) if r is None else M["out"].T @ r.T]
  for l in range(L - 1, 0, -1):
    dy.insert(0, dy[0] + _mv(full(p[:6, l]), dy[0]) + b[:, l])
  dim = dim + (M["K"][6:9, n:].T @ jnp.stack(dy, axis=1).reshape(3, -1)).reshape(n, L, P)
  return (M["Vr"] @ jnp.sum(dre * c + dim * s, axis=2) + M["Vi"] @ jnp.sum(dim * c - dre * s, axis=2)).T


def _through_waves(M, dy, dre, dim, re, im, c, s):
  """From the derivatives in the sums (Re, Im) of a layer: (that in the points before it, that in its parameters)."""
  a, b = jnp.sum(dre * c + dim * s, axis=1), jnp.sum(dim * c - dre * s, axis=1)
  return dy + M["n"].T @ (dim * re - dre * im), M["Vr"] @ a + M["Vi"] @ b


def map_positions_pull(theta, M, before, r):
  """d/dtheta of the sum over the points of r . position, r (P, 3), from the points before each layer, see map_points."""
  def back(dy, now):
    th, y = now
    (re, im), c, s, _ = _layer(M, th, y, first=True)
    return _through_waves(M, dy, 0.0, M["K"][6:9, re.shape[0]:].T @ dy, re, im, c, s)

  return jax.lax.scan(back, M["out"].T @ r.T, (theta, before), reverse=True)[1]


def deformation(theta, M, x):
  """(X (3, 3, P), y (layers, 3, P) before each layer, the points y (3, P) after the last). X = dy_end/dy_0 is the product
  of the Jacobians of the layers, that is dr/dxi (A / 2 pi)^-1 between two rotations: it has the same singular values
  and determinant."""
  def layer(s, th):
    y, X = s
    ph = M["n"] @ y
    c, s = jnp.cos(ph), jnp.sin(ph)
    a, b = (th @ M["Vr"])[:, None], (th @ M["Vi"])[:, None]
    p = M["K"][:9] @ jnp.concatenate([a * c - b * s, a * s + b * c])
    m = _full([p[k] + (1.0 if i == j else 0.0) for k, (i, j) in enumerate(SYM)])
    return (y + p[6:9], jnp.stack([jnp.stack(row) for row in _product(m, X)])), y

  one = jnp.broadcast_to(jnp.eye(3, dtype=x.dtype)[:, :, None], (3, 3, x.shape[0]))
  (end, X), y = jax.lax.scan(layer, (M["in"] @ x.T, one), theta)
  return X, y, end


def sigma_min(X):
  """Smallest singular value of matrices X (3, 3, P): of dr/dxi (A / 2 pi)^-1 the compression limit is a bound on it."""
  s = sym3_eigvals_min([sum(X[k, a] * X[k, b] for k in range(3)) for a, b in SYM])
  return jnp.sqrt(jnp.maximum(s, 0.0))


def displacement(theta0, theta1, M, x):
  """The change (3, P) of xi that takes the points x (P, 3) of the map theta0 to where theta1 has them, to first order:
  (dr/dxi)^-1 (r_1 - r_0), by Cramer's rule in the coordinates y."""
  X, _, end = deformation(theta0, M, x)
  move = jax.lax.scan(lambda y, th: (y + _layer(M, th, y, first=True)[-1], None), M["in"] @ x.T, theta1)[0] - end
  replaced = lambda k: [[move[i] if j == k else X[i, j] for j in range(3)] for i in range(3)]
  return M["Li"] @ jnp.stack([_det(replaced(k)) for k in range(3)]) / _det(X)


def sym6_rotation(W) -> np.ndarray:
  """T (n, 6, 6) with (W^T g W)_a = sum_b T_ab g_b on the six components."""
  W = np.asarray(W, dtype=np.float64)
  T = np.zeros((W.shape[0], 6, 6))
  for a, (i, j) in enumerate(SYM):
    for b, (k, l) in enumerate(SYM):
      T[:, a, b] = W[:, k, i] * W[:, l, j] + (W[:, l, i] * W[:, k, j] if k != l else 0.0)
  return T


def orbits(W, tau, M: int):
  """(points of the grid M^3 that are the smallest of their orbit under u -> u W + tau, orbit sizes).

  A sieve: each op removes the points it sends to a smaller one, so the later ops see few points."""
  W, sh = np.rint(np.asarray(W)).astype(np.int64), np.rint(np.asarray(tau) * M).astype(np.int64)
  if np.max(np.abs(np.asarray(tau) * M - sh)) > 1e-8:
    raise ValueError(f"a translation of the space group does not map the grid {M}^3 to itself")
  same = np.all(W == np.eye(3, dtype=int), axis=(1, 2)) & np.all(sh % M == 0, axis=1)
  ops, i = np.flatnonzero(~same), np.arange(M)
  at, u, fixed = None, None, np.int32(np.sum(same))
  for n, g in enumerate(ops):
    if at is None:
      j = np.zeros((M,) * 3, dtype=np.int32)
      for c in range(3):
        row = (i[:, None] + W[g, 2, c] * i[None, :]) % M * M ** (2 - c)
        j += np.take(row.astype(np.int32), (i[:, None] * W[g, 0, c] + i[None, :] * W[g, 1, c] + sh[g, c]) % M, axis=0)
      j -= np.arange(M ** 3, dtype=np.int32).reshape(j.shape)
      at = np.flatnonzero(j >= 0).astype(np.int32)
      fixed = fixed + (j.reshape(-1)[at] == 0)
      u = np.stack(np.unravel_index(at, (M,) * 3)).astype(np.int32)
      continue
    j = _image(u, W[g], sh[g], M)
    keep = np.flatnonzero(j >= at)
    fixed = fixed + (j == at)
    if keep.size < at.size:
      at, u, fixed = at[keep], np.take(u, keep, axis=1), fixed[keep]
  if at is None:
    at = np.arange(M ** 3, dtype=np.int32)
  return at, W.shape[0] // np.broadcast_to(fixed, at.shape)


def _image(u, W, sh, M: int):
  """Index of u W + sh (mod M) for grid points u (3, points)."""
  wrap = np.arange(5 * M, dtype=np.int32) % M
  out = None
  for c in range(3):
    v = np.full(u.shape[1], sh[c] % M, dtype=np.int32)
    for a in range(3):
      if W[a, c]:
        v += u[a] if W[a, c] == 1 else M - u[a] if W[a, c] == -1 else u[a] * np.int32(W[a, c] % M) % np.int32(M)
    v = np.take(wrap, v)
    out = v if out is None else out * np.int32(M) + v
  return out


class GridOrbits:
  """Representatives of a uniform M^3 grid under the space group, the expansion of invariant fields
  from them, and its transpose (image table: rep r under op g is the grid point img[r, g])."""

  def __init__(self, W, tau, M: int):
    M, W, tau = int(M), np.rint(np.asarray(W)).astype(np.int64), np.asarray(tau, dtype=np.float64)
    self.M, (self.rep, size) = M, orbits(W, tau, M)
    self.W, self.Winv, self.size = np.linalg.inv(W), W.astype(np.float64), size.astype(np.float64)
    u = np.stack(np.unravel_index(self.rep, (M,) * 3)).astype(np.int32)
    Wi, sh = np.rint(self.W).astype(np.int64), np.rint(-np.einsum("ga,gab->gb", tau, self.W) * M).astype(np.int64)
    self.img = np.stack([_image(u, Wi[g], sh[g], M) for g in range(W.shape[0])], axis=1)
    self.inv, self.op = np.empty(M ** 3, dtype=np.int32), np.empty(M ** 3, dtype=np.int32)
    n = np.arange(self.rep.size, dtype=np.int32)
    for g in range(W.shape[0])[::-1]:
      self.inv[self.img[:, g]], self.op[self.img[:, g]] = n, g

  def xi(self) -> np.ndarray:
    """xi (R, 3) of the representatives, in [-pi, pi)."""
    u = np.stack(np.unravel_index(self.rep, (self.M,) * 3), axis=-1) / float(self.M)
    return 2.0 * np.pi * (u - np.floor(u + 0.5))

  def arrays(self) -> dict:
    return {
      "x": self.xi(), "inv": self.inv, "op": self.op.astype(np.int32), "img": self.img,
      "w": self.size / float(self.W.shape[0]), "T6": sym6_rotation(self.W),
      "Wi": self.Winv.copy(), "R": self.W.transpose(0, 2, 1).copy(),
    }


def expand_scalar(o, f):
  return take(f, o["inv"], axis=-1)


def expand_sym6(o, g):
  T = take(jnp.transpose(o["T6"], (1, 2, 0)), o["op"], axis=2)
  return jnp.sum(T * take(g, o["inv"], axis=1)[None], axis=1)


def expand_covector(o, a):
  """A gradient: a(u W + tau) = W^-1 a(u)."""
  Wi = take(jnp.transpose(o["Wi"], (1, 2, 0)), o["op"], axis=2)
  return jnp.sum(Wi * take(a, o["inv"], axis=1)[None], axis=1)


def expand_vector(o, v):
  """A displacement of the points: v(u W + tau) = v(u) W."""
  R = take(jnp.transpose(o["R"], (1, 2, 0)), o["op"], axis=2)
  return jnp.sum(R * take(v, o["inv"], axis=1)[None], axis=1)


def fold_scalar(o, f):
  """Transpose of expand_scalar."""
  return o["w"] * jnp.sum(take(f, o["img"], axis=-1), axis=-1)


def fold_sym6(o, c):
  f = take(c, o["img"], axis=1)
  return o["w"] * jnp.einsum("arg,gab->br", f, o["T6"])


def fold_covector(o, c):
  return o["w"] * jnp.einsum("irg,gij->jr", take(c, o["img"], axis=1), o["Wi"])


def _es(x, beta):
  return np.exp(beta * (np.sqrt(np.maximum(1.0 - x * x, 0.0)) - 1.0))


class Spread:
  """Interpolation kernel exp(beta (sqrt(1 - x^2) - 1)) of width w grid points, as polynomials."""

  def __init__(self, w: int, beta_per_w: float, degree: int | None = None):
    self.w, self.beta = int(w), float(beta_per_w) * int(w)
    deg = int(degree or w + 5)
    z = 0.5 * (1.0 - np.cos(np.pi * (np.arange(4 * deg) + 0.5) / (4 * deg)))
    j = np.arange(self.w)
    f = _es(2.0 * (z[:, None] + self.w / 2.0 - 1.0 - j[None, :]) / self.w, self.beta)
    V = np.polynomial.chebyshev.chebvander(2.0 * z - 1.0, deg)
    c = np.linalg.lstsq(V, f, rcond=None)[0]
    p = np.stack([np.polynomial.chebyshev.cheb2poly(np.pad(c[:, k], (0, 0)))
                  if np.any(c[1:, k]) else np.pad(c[:1, k], (0, deg)) for k in range(self.w)], axis=1)
    self.coef = np.pad(p, ((0, deg + 1 - p.shape[0]), (0, 0)))
    self.dcoef = 2.0 * self.coef[1:] * np.arange(1, deg + 1)[:, None]

  def transform(self, omega) -> np.ndarray:
    """Integral of the kernel times exp(-i omega t), t in grid units."""
    x, q = np.polynomial.legendre.leggauss(200)
    return 0.5 * self.w * (np.cos(np.outer(np.asarray(omega), 0.5 * self.w * x)) @ (q * _es(x, self.beta)))


def build_table(coef_half, freqs, M: int, sp: Spread):
  """Periodic table (M + w)^3 with f(t) = sum_n c_n exp(-i n t) = sum_l b_l phi(t M / 2 pi - l).

  coef_half: c_n for n_3 >= 0 of a real series on the frequencies freqs (per axis; the last axis
  0 .. h - 1)."""
  k1, k2, k3 = freqs
  psi = [sp.transform(2.0 * np.pi * np.asarray(k) / M) for k in (k1, k2, k3)]
  c = coef_half / (psi[0][:, None, None] * psi[1][None, :, None] * psi[2][None, None, :])
  b = jnp.fft.irfftn(BandGrid(M, len(k3)).pad(jnp.conj(c)), s=(M,) * 3) * float(M) ** 3
  for ax in range(3):
    b = jnp.concatenate([b, jax.lax.slice_in_dim(b, 0, sp.w, axis=ax)], axis=ax)
  return b


def _near(t, M: int, sp: Spread):
  """The first of the w grid points next to the angles t (P, 3), 0 .. M - 1, and the powers (P, 3, degree + 1) for the
  polynomials of the kernel.

  XLA makes a copy of i0 for the index and one for the powers, with roundings of their own. The points of other grids
  often fall on a grid point, so the step from one i0 to the next is 1e-6 beside it."""
  s = (t / (2.0 * jnp.pi) - jnp.floor(t / (2.0 * jnp.pi))) * M
  i0 = jnp.ceil(s - sp.w / 2.0 - 1e-6)
  z = 2.0 * (s - i0 - (sp.w / 2.0 - 1.0)) - 1.0
  pw = [jnp.ones_like(z)]
  for _ in range(sp.coef.shape[0] - 1):
    pw.append(pw[-1] * z)
  return jnp.mod(i0, M).astype(jnp.int32), jnp.stack(pw, axis=-1)


def point_sum(x, a, n: int, M: int, sp: Spread):
  """The band coefficients sum_r a_r exp(-i d.x_r), |d_i| < n, of the angles x (P, 3): the a_r spread on a grid of M^3 points.

  The parts for one grid point are added as integers, in units of 2^-60 sum |a|: a GPU adds them in any order, and the
  result is the same every time. An a_r that is not finite makes every coefficient so; the x are finite."""
  i0, pw = _near(x, M, sp)
  W, i = pw @ jnp.asarray(sp.coef), jnp.mod(i0[..., None] + jnp.arange(sp.w, dtype=jnp.int32), M)
  at = (i[:, 0, :, None] * M + i[:, 1, None, :])[..., None] * M + i[:, 2, None, None, :]
  v = (a[:, None, None] * W[:, 0, :, None] * W[:, 1, None, :])[..., None] * W[:, 2, None, None, :]
  unit = jnp.maximum(jnp.sum(jnp.abs(a)), 1e-280) / 2.0 ** 60
  g = jnp.zeros(M ** 3, jnp.int64).at[at.reshape(-1)].add(jnp.rint(v / unit).astype(jnp.int64).reshape(-1), mode="promise_in_bounds")
  psi = sp.transform(2.0 * np.pi * signed(2 * n - 1) / M)
  return BandGrid(M, n).crop(jnp.fft.rfftn((g * unit).reshape((M,) * 3))) / (psi[:, None, None] * psi[:, None] * psi[:n])


def table_value_grad(b, M: int, sp: Spread, t):
  """(f, df/dt) at the angles t (P, 3)."""
  w, deg = sp.w, sp.coef.shape[0] - 1
  i0, pw = _near(t, M, sp)
  W = pw @ jnp.asarray(sp.coef)
  dW = (pw[..., :deg] @ jnp.asarray(sp.dcoef)) * (M / (2.0 * jnp.pi))
  n = M + w
  j = jnp.arange(w, dtype=jnp.int32)
  base = (i0[:, 0, None] + j)[:, :, None] * n + (i0[:, 1, None] + j)[:, None, :]
  idx = base[..., None] * n + (i0[:, 2, None] + j)[:, None, None, :]
  f = take(b.reshape(-1), idx)
  wx, wy, wz, dx, dy, dz = W[:, 0], W[:, 1], W[:, 2], dW[:, 0], dW[:, 1], dW[:, 2]
  f0 = jnp.sum(f * wz[:, None, None, :], axis=-1)
  f3 = jnp.sum(f * dz[:, None, None, :], axis=-1)
  g0, g2 = jnp.sum(f0 * wy[:, None, :], axis=-1), jnp.sum(f0 * dy[:, None, :], axis=-1)
  g3 = jnp.sum(f3 * wy[:, None, :], axis=-1)
  v = jnp.sum(g0 * wx, axis=-1)
  return v, jnp.stack([jnp.sum(g0 * dx, axis=-1), jnp.sum(g2 * wx, axis=-1), jnp.sum(g3 * wx, axis=-1)], axis=-1)


__all__ = [
  "BandGrid",
  "GridOrbits",
  "Spread",
  "build_table",
  "deformation",
  "displacement",
  "map_fields",
  "map_points",
  "map_positions",
  "map_positions_pull",
  "map_pull",
  "orbits",
  "point_sum",
  "sigma_min",
  "signed",
  "smooth",
  "star_arrays",
  "table_value_grad",
  "take",
]
