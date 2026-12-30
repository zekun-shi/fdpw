"""The Kohn-Sham matrix of fdpw.lean_solver, its preconditioner, the density, and the eigensolver.

Orbitals are rows, (nk, b, n). At a general k-point a row holds the complex coefficients of the n basis
functions e^{iGx}. At Gamma alone the orbitals are real functions of the coordinate, a row holds n real
numbers, c_0 and sqrt(2) Re c_G, sqrt(2) Im c_G for one G of every pair G, -G, and the rows 2 j and 2 j + 1
share one complex transform.

Every program with these functions is compiled at the start of a run, and XLA needs 8 ms for each kernel.
Hence transforms, products and updates stand at one place each, small quantities of a band travel in one
array, and index tables are arguments (`tables`) instead of constants.

The kinetic energy is <psi| T |psi> = sum_x grad psi^+ P grad psi, P = 1/2 g^-1. Transforms are forward
FFTs only (XLA scales an inverse one in a pass of its own): the FFT of conjugate coefficients is the
conjugate function, and that of the conjugate of (conjugate function times field) has the coefficients.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from fdpw.lean import take


class Field(NamedTuple):
  """A potential: U (m, m, m) over the number of points, the same in single precision, and Uc its averages over the
  cells of the N^3 grid over the number of cells."""

  U: Any
  U32: Any
  Uc: Any


class Metric(NamedTuple):
  """Kinetic fields of a map: P (6, m, m, m) half the inverse metric over the number of points, the same in
  single precision; Pc its averages over the cells of the N^3 grid, and there d = (mean inverse metric /
  that of the undistorted cell)^(-1/2), both over the number of cells. None for plane waves."""

  P: Any
  P32: Any
  Pc: Any
  d: Any


def signed(m: int) -> np.ndarray:
  return np.rint(np.fft.fftfreq(m) * m).astype(int)


def average_matrix(m: int, N: int, n: int) -> np.ndarray:
  """(N, m): values on m points of a function with frequencies |d| < n -> averages over N cells."""
  d = signed(m)
  d = d[np.abs(d) < n]
  j, i = np.arange(N) / N, np.arange(m) / m
  return np.real(np.exp(2j * np.pi * np.outer(j, d)) @ (np.sinc(d / N)[:, None] * np.exp(-2j * np.pi * np.outer(d, i)))) / m


def averages(M, f):
  """Cell averages (c, N, N, N) of the fields f (c, m, m, m): one axis after the other, the axes come round."""
  c, m = f.shape[0], M.shape[1]
  for _ in range(3):
    f = M @ f.reshape(c, -1, m).swapaxes(1, 2)
  return f.reshape((c,) + (M.shape[0],) * 3)


def coordinates(G, gamma: bool):
  """(frequencies, partner) of the entries of a row: at Gamma G = 0, one G of every pair (Re), again (Im)."""
  if not gamma:
    return G
  neg = place(G)(-G)
  half = np.flatnonzero(neg > np.arange(len(G)))
  return np.concatenate([G[neg == np.arange(len(G))], G[half], G[half]])


def index_tables(G, gamma: bool, pos, size: int, dtype=np.float64) -> dict:
  """Tables of `load` and `store` for a grid of `size` elements where the frequency g has the place pos(g). dtype: of
  the factors sqrt(1/2) at Gamma."""
  g, n = coordinates(G, gamma), G.shape[0]
  if not gamma:
    inv, w = np.zeros(size, np.int32), np.zeros(size, np.float32)
    inv[pos(g)], w[pos(g)] = np.arange(n), 1.0
    return {"inv": inv, "w": w, "at": pos(g).astype(np.int32)}
  z = 2 - n % 2
  h = (n - z) // 2
  re, im = np.arange(n)[: z + h], np.concatenate([np.zeros(z, int), np.arange(z + h, n)])
  t = {k: np.zeros(size, np.int32) for k in ("re", "im")} | {k: np.zeros(size, dtype) for k in ("wr", "wi")}
  for sign in (1, -1):
    at = pos(sign * g[: z + h])
    t["re"][at], t["im"][at] = re, im
    t["wr"][at] = np.where(np.arange(z + h) < z, 1.0, np.sqrt(0.5))
    t["wi"][at] = np.where(np.arange(z + h) < z, 0.0, sign * np.sqrt(0.5))
  first = np.arange(n) < z + h
  return t | {"ep": pos(g).astype(np.int32), "em": pos(-g).astype(np.int32), "first": first,
              "wt": np.where(np.arange(n) < z, 0.5, np.sqrt(0.5)).astype(dtype)}


def load(t, y):
  """Conjugate coefficients (…, functions, grid) of the rows y (…, b, n)."""
  if "inv" in t:
    return jnp.conj(take(y, t["inv"], axis=-1)) * t["w"].astype(y.real.dtype)
  re, im = take(y, t["re"], axis=-1) * t["wr"].astype(y.dtype), take(y, t["im"], axis=-1) * t["wi"].astype(y.dtype)
  return jax.lax.complex(re[..., 0::2, :] - im[..., 1::2, :], -im[..., 0::2, :] - re[..., 1::2, :])


def store(t, c):
  """Rows (…, b, n) of the functions with the coefficients c (…, functions, grid)."""
  if "inv" in t:
    return take(c, t["at"], axis=-1)
  a, b = take(c, t["ep"], axis=-1), take(c, t["em"], axis=-1)
  s, d = jnp.real(a) + jnp.real(b), jnp.real(b) - jnp.real(a)
  S, D = jnp.imag(a) + jnp.imag(b), jnp.imag(a) - jnp.imag(b)
  f = t["first"]
  y = jnp.stack([jnp.where(f, s, D), jnp.where(f, S, d)], axis=-2) * t["wt"].astype(s.dtype)
  return y.reshape(y.shape[:-3] + (-1, y.shape[-1]))


def fft(x, d: int):
  return jax.lax.fft(x, jax.lax.FftType.FFT, x.shape[-d:])


def flux(U, P, s):
  """Conjugate of (U s_0, P s_1..3) for conjugate functions and gradients s (4, …)."""
  a, b, c = s[1], s[2], s[3]
  return jnp.conj(jnp.stack([U * s[0], P[0] * a + P[1] * b + P[2] * c, P[1] * a + P[3] * b + P[4] * c,
                             P[2] * a + P[4] * b + P[5] * c]))


def over_k(f, nk: int, size: int, *xs):
  """f(*xs) for arrays that start with an axis of k-points, about `size` of them at a time."""
  if nk <= size:
    return f(*xs)
  groups = -(-nk // size)
  size = -(-nk // groups)
  at = np.arange(groups * size).reshape(groups, size) % nk
  y = jax.lax.map(lambda i: f(*(take(x, i, axis=0) for x in xs)), jnp.asarray(at))
  return y.reshape((groups * size,) + y.shape[2:])[:nk]


class Matrix:
  """H, preconditioner and density for the basis G on the grids m (products of two orbitals) and N."""

  def __init__(self, G, g0, m: int, N: int, gamma: bool, *, inner=None, budget: float = 3e9):
    self.G, self.g0, self.m, self.N, self.gamma, self.inner = np.asarray(G), np.asarray(g0), int(m), int(N), bool(gamma), inner
    self.lo = int(self.G.min())
    self.n = int(self.G.max()) - self.lo + 1
    self.budget = budget

  def tables(self, kpts) -> dict:
    """Arrays that the compiled functions take as an argument."""
    G, m, N, n, lo = self.G, self.m, self.N, self.n, self.lo
    cube = lambda M: (lambda g: np.ravel_multi_index(tuple((g % M).T), (M,) * 3))
    box = lambda g: np.ravel_multi_index(tuple((g - lo).T[::-1]), (n,) * 3)
    factors = lambda M: np.stack(np.broadcast_arrays(1.0, *(-1j * np.asarray(np.meshgrid(*[signed(M)] * 3, indexing="ij")))))
    g = coordinates(G, self.gamma)
    Gk = g[None] + np.asarray(kpts).reshape(-1, 1, 3)
    T = 0.5 * np.einsum("kga,ab,kgb->kg", Gk, self.g0, Gk)[:, None]
    t = {"m": index_tables(G, self.gamma, cube(m), m ** 3), "x": index_tables(G, self.gamma, place(G), len(G)),
         "N": index_tables(G, self.gamma, cube(N), N ** 3, np.float32),
         "T": T, "T32": T.astype(np.float32), "DN": factors(N).astype(np.complex64)}
    if self.gamma:
      t["Dm"] = factors(m)
    else:
      t["box"] = index_tables(G, False, box, n ** 3)
    return t

  def _cells(self, f):
    return averages(jnp.asarray(average_matrix(self.m, self.N, self.n), f.dtype), f)

  def potential(self, U) -> Field:
    """From the scalar field U on the grid m."""
    U = U * (1.0 / self.m ** 3)
    single = U.astype(jnp.float32)
    return Field(U, single, self._cells(single[None])[0] * np.float32(self.m ** 3 / self.N ** 3))

  def metric(self, P) -> Metric:
    """From half the inverse metric (6, m, m, m), order xx xy xz yy yz zz."""
    c, gi = self._cells(P), np.linalg.inv(self.g0)
    w = 2.0 / 3.0 * np.array([gi[0, 0], 2 * gi[0, 1], 2 * gi[0, 2], gi[1, 1], 2 * gi[1, 2], gi[2, 2]])
    rel = jnp.maximum(jnp.tensordot(w, c, axes=1), 0.05)
    n3, P = 1.0 / self.N ** 3, P * (1.0 / self.m ** 3)
    return Metric(P, P.astype(jnp.float32), (c * n3).astype(jnp.float32), (n3 / jnp.sqrt(rel)).astype(jnp.float32))

  def flat_metric(self) -> Metric:
    """That of the undistorted cell, from numpy."""
    p = 0.5 * self.g0[(0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)].reshape(6, 1, 1, 1)
    on = lambda M, t: np.broadcast_to((p / M ** 3).astype(t), (6,) + (M,) * 3)
    return Metric(on(self.m, np.float64), on(self.m, np.float32), on(self.N, np.float32),
                  np.full((self.N,) * 3, 1.0 / self.N ** 3, np.float32))

  def h(self, t, F, metric, k, y):
    """H y for rows y (nk, b, n), in the precision of y; F: Field, metric: Metric or None."""
    double = y.real.dtype == jnp.float64
    U = F.U if double else F.U32
    if metric is None:
      return self.local(t, U, y) + t["T" if double else "T32"] * y
    P = metric.P if double else metric.P32
    if self.gamma:
      D = t["Dm"][:, None, None].astype(jnp.complex128 if double else jnp.complex64)
      s = flux(U, P, fft(cube3(load(t["m"], y), (self.m,) * 3) * D, 3))
      return store(t["m"], flat3(jnp.sum(D * fft(s, 3), axis=0)))
    return over_k(lambda k, y: self._pruned(t, U, P, k, y), y.shape[0], self._k_at_once(y, 9), k, y)

  def local(self, t, U, y):
    """The product of the rows y with the potential U (m, m, m) alone, over the number of points, in their precision."""
    if self.gamma:
      return store(t["m"], flat3(fft(jnp.conj(U * fft(cube3(load(t["m"], y), (self.m,) * 3), 3)), 3)))
    return over_k(lambda y: self._pruned(t, U, None, None, y), y.shape[0], self._k_at_once(y, 2), y)

  def _k_at_once(self, y, fields: int) -> int:
    return max(1, int(self.budget / (y.shape[1] * self.m ** 3 * 2 * y.real.dtype.itemsize * fields)))

  def _lines(self, t, y):
    """The conjugate functions of the rows y on the grid m, one axis at a time and only lines that can be nonzero: the
    coefficients (gz, gy, gx), then (gz, x, gy), (x, y, gz) and (x, y, z), after the axes (nk, b)."""
    fwd = lambda x: fft(jnp.pad(x, [(0, 0)] * 4 + [(0, self.m - self.n)]), 1)
    c = load(t["box"], y).reshape(y.shape[:2] + (self.n,) * 3)
    a = jnp.swapaxes(fwd(c), 3, 4)
    b = jnp.moveaxis(fwd(a), 2, 4)
    return c, a, b, fwd(b)

  def _pruned(self, t, U, P, k, y):
    """U and, unless P is None, the kinetic energy; a transform for every field: for many k-points faster than
    joining the fields."""
    n, m = self.n, self.m
    fwd = lambda x: fft(jnp.pad(x, [(0, 0)] * 4 + [(0, m - n)]), 1)
    adj = lambda x: fft(x, 1)[..., :n]
    turn, last, first = (lambda x: jnp.swapaxes(x, 3, 4)), (lambda x: jnp.moveaxis(x, 2, 4)), (lambda x: jnp.moveaxis(x, 4, 2))
    c, a0, b0, s = self._lines(t, y)
    if P is None:
      return store(t["box"], adj(turn(adj(first(adj(jnp.conj(U * s)))))).reshape(y.shape[:2] + (-1,)))
    g = (jnp.arange(n) + self.lo + k[:, :, None]).astype(U.dtype)
    dx, dy, dz = (-1j * g[:, a, None, None, None, :] for a in range(3))
    sx, sy, sz = fwd(last(fwd(turn(fwd(dx * c))))), fwd(last(fwd(dy * a0))), fwd(dz * b0)
    w0, wx, wy, wz = (adj(jnp.conj(f)) for f in (U * s, P[0] * sx + P[1] * sy + P[2] * sz,
                                                 P[1] * sx + P[3] * sy + P[4] * sz, P[2] * sx + P[4] * sy + P[5] * sz))
    v0 = turn(adj(first(w0 + dz * wz)) + dy * adj(first(wy)))
    return store(t["box"], (adj(v0) + dx * adj(turn(adj(first(wx))))).reshape(y.shape[:2] + (-1,)))

  def correction(self, t, F, metric, k, weights, *, shift=0.5, slope=0.3, guard=1.0, floor=0.25):
    """(gain, solve) for `lobpcg`, from the potential F (Field).

    gain(R, lam) -> (r, size, g): the residuals R = size r, r in single precision, and about the energy that the
    states have to gain, g = sum weights <r_i| (T0 + s_i)^-1 |r_i>, s_i = shift + slope (lam_top - lam_i), T0
    the kinetic energy of the undistorted cell.

    solve(r, size, lam, X) -> Z: approximate solutions of the correction equation

        (1 - X X^H) (H' - lam_i + e_i + floor) (1 - X X^H) z_i = r_i,    e_i = <r_i| M0 |r_i>

    by steps of conjugate gradients in single precision (Sleijpen and van der Vorst 1996). H' is H on
    the N^3 grid of the basis box with the average of each field over the cell of a grid point: near a
    nucleus g^-1 changes a hundredfold between neighbours, sampled fields give a kinetic energy wrong by
    a third, averaged ones by a tenth. e_i, about the energy the state has to gain, keeps the operator
    positive far from convergence; the floor bounds the direction where it is nearly singular.
    M0 = d (T0 + s_i)^-1 d."""
    N3, inner, Uc = (self.N,) * 3, (2 if metric is None else 4) if self.inner is None else int(self.inner), F.Uc
    T0, tab = t["T32"], t["N"]
    kd = jnp.concatenate([jnp.zeros((k.shape[0], 1)), k], axis=1).T.astype(jnp.complex64)
    D = t["DN"][:, None, None] - 1j * kd[:, :, None, None, None, None]
    up = lambda c: fft(c, 3)
    dot = lambda a, b: jnp.sum(jnp.real(jnp.conj(a) * b), axis=-1, keepdims=True)
    inverse = lambda lam: 1.0 / (T0 + (shift + slope * (lam[:, -1:] - lam)).astype(jnp.float32)[..., None])

    def h(y):
      c = cube3(load(tab, y), N3)
      if metric is None:
        return store(tab, flat3(up(jnp.conj(Uc * up(c))))) + T0 * y
      return store(tab, flat3(jnp.sum(D * up(flux(Uc, metric.Pc, up(c * D))), axis=0)))

    def m0(r, q):
      if metric is None:
        return r * q
      scale = lambda y: store(tab, flat3(up(jnp.conj(metric.d * up(cube3(load(tab, y), N3))))))
      return scale(scale(r) * q)

    def gain(R, lam):
      size = jnp.sqrt(dot(R, R))
      r = (R / jnp.where(size > 0, size, 1.0)).astype(jnp.float32 if self.gamma else jnp.complex64)
      return r, size, jnp.sum(weights[..., None] * size * size * dot(r, inverse(lam) * r))

    def solve(r, size, lam, X):
      Xs, l32, s2, q = X.astype(r.dtype), lam.astype(jnp.float32)[..., None], (size * size).astype(jnp.float32), inverse(lam)
      proj = lambda y: y - jnp.sum(y[:, :, None] * jnp.conj(Xs[:, None]), axis=-1) @ Xs

      def body(s):
        i, x, r, p, (rz, rz0, live) = s
        z = m0(r, q)
        new = dot(r, z)
        rz0 = jnp.where(i > 0, rz0, new)
        p = z + jnp.where(i > 0, new / rz, 0.0) * p
        Ap = proj(h(p) + (floor + guard * rz0 * s2 - l32) * p)
        pq = dot(p, Ap)
        live = live * ((pq > 1e-6 * dot(p, p)) & (new > 1e-11 * rz0))
        al = jnp.where(live > 0, new / jnp.where(live > 0, pq, 1.0), jnp.where(i > 0, 0.0, 1.0))
        return i + 1, x + al * p, r - al * Ap, p, jnp.stack([jnp.maximum(new, 1e-30), rz0, live])

      o = jnp.zeros_like(r)
      s = (jnp.array(0), o, r, o, jnp.ones((3,) + size.shape, jnp.float32))
      return (jax.lax.while_loop(lambda s: s[0] < inner, body, s)[1] * size).astype(X.dtype)

    return gain, solve

  def density(self, t, weights, y):
    """sum weights |psi|^2 on the grid m, rows y (nk, b, n), weights (nk, b)."""
    def one(w, y):
      s = fft(cube3(load(t["m"], y), (self.m,) * 3), 3) if self.gamma else self._lines(t, y)[3]
      a, b = jnp.real(s) ** 2, jnp.imag(s) ** 2
      return jnp.einsum("kb,kbxyz->xyz", w[:, 0::2], a) + jnp.einsum("kb,kbxyz->xyz", w[:, 1::2], b) if self.gamma else \
          jnp.einsum("kb,kbxyz->xyz", w, a + b)

    nk, size = y.shape[0], self._k_at_once(y, 2)
    if nk <= size:
      return one(weights, y)
    groups = -(-nk // size)
    size = -(-nk // groups)
    at = np.arange(groups * size)
    w = jnp.where((at < nk)[:, None], take(weights, at % nk, axis=0), 0.0).reshape(groups, size, -1)
    add = lambda D, x: (D + one(x[0], take(y, x[1], axis=0)), None)
    return jax.lax.scan(add, jnp.zeros((self.m,) * 3), (w, jnp.asarray((at % nk).reshape(groups, size))))[0]

  def rows(self, t, X):
    """Rows of the columns X (nk, n, c): at Gamma column j holds the orbitals 2 j + i (2 j + 1)."""
    return store(t["x"], jnp.swapaxes(X, 1, 2))

  def columns(self, t, y):
    return jnp.swapaxes(jnp.conj(load(t["x"], y)), 1, 2)


def place(G):
  """The function that gives the place of frequencies in the list G."""
  lo = G.min(axis=0)
  at = np.full(G.max(axis=0) - lo + 1, -1)
  at[tuple((G - lo).T)] = np.arange(len(G))

  def find(g):
    i = at[tuple((g - lo).T)]
    if i.min() < 0:
      raise ValueError("a frequency outside the basis")
    return i

  return find


def cube3(c, shape):
  return c.reshape(c.shape[:-1] + shape)


def flat3(c):
  return c.reshape(c.shape[:-3] + (-1,))


def _ct(A):
  return jnp.conj(jnp.swapaxes(A, -1, -2))


def ritz(G, A, b: int):
  """(lam, C): the lowest b states of A in the metric G of rows S = [X, P, W], and the coefficients of the
  next [X, P] = C S. The metric is removed by a Cholesky factorization, on a GPU a tenth of the time of an
  eigenproblem. Dropped: a row that depends on the rows before it, and, before the factorization, a row
  shorter than 1e-8. The absolute error of A P, which is carried along, would grow with its scale."""
  n = G.shape[-1]
  d = jnp.real(jnp.diagonal(G, axis1=-2, axis2=-1))
  live = d > 1e-16
  s, one = jnp.where(live, 1.0 / jnp.sqrt(jnp.where(live, d, 1.0)), 0.0)[..., None, :], jnp.eye(n)
  G = G * s * jnp.swapaxes(s, -1, -2) + one * jnp.where(live, 1e-14, 1.0)[..., None, :]
  L = jax.lax.linalg.cholesky(G, symmetrize_input=False)
  keep = live & (jnp.real(jnp.diagonal(L, axis1=-2, axis2=-1)) ** 2 > 1e-9)
  T = jax.lax.linalg.triangular_solve(L, (one * s).astype(G.dtype), left_side=True, lower=True) * keep[..., None]
  A = T @ A @ _ct(T) + one * jnp.where(keep, 0.0, 1e5)[..., None, :]
  if A.shape[0] == 1:
    A = jnp.broadcast_to(A, (2,) + A.shape[1:])
  V, lam = jax.lax.linalg.eigh(A, symmetrize_input=False, implementation=jax.lax.linalg.EighImplementation.QR)
  V = _ct(V[: G.shape[0], :, :b])
  return lam[: G.shape[0], :b], jnp.concatenate([V, V * (np.arange(n) >= b)], axis=-2) @ T


def rotate(y, Ay, b: int):
  """(lam (nk, b), y, A y): the lowest b states in the span of the rows y."""
  lam, C = ritz(y @ _ct(y), y @ _ct(Ay), b)
  C = C[:, :b]
  return lam, C @ y, C @ Ay


def lobpcg(h, gain, solve, lam, X, AX, *, max_iter, rtol=0.0):
  """Lowest states of A at every k-point: (lam (nk, b), rows X (nk, b, n), A X, steps), from the states (lam, X, A X)
  that `rotate` gives.

  h(W) -> A W. Its errors are harmless when they are small against A W: A X is a sum of all products, with the small
  coefficients of the corrections. gain and solve: see Matrix.correction. The loop ends when the energy
  to gain falls below rtol times its first value or 1e-16 Ha, or after max_iter steps (a traced integer is fine)."""
  b = X.shape[1]
  more = lambda Y: jnp.concatenate([Y, jnp.zeros_like(Y)], axis=1)

  def body(s):
    i, XP, AXP, lam, r, size, g0, _ = s
    X = XP[:, :b]
    W = solve(r, size, lam, X)
    W = W - (W @ _ct(X)) @ X
    S, AS = jnp.concatenate([XP, W], axis=1), jnp.concatenate([AXP, h(W)], axis=1)
    lam, C = ritz(S @ _ct(S), S @ _ct(AS), b)
    XP, AXP = C @ S, C @ AS
    r, size, g = gain(AXP[:, :b] - lam[..., None] * XP[:, :b], lam)
    return i + 1, XP, AXP, lam, r, size, g0, g

  r, size, g = gain(AX - lam[..., None] * X, lam)
  s = (jnp.array(0), more(X), more(AX), lam, r, size, g, g)
  i, XP, AXP, lam, *_ = jax.lax.while_loop(lambda s: (s[0] < max_iter) & (s[-1] > rtol * s[-2] + 1e-16), body, s)
  return lam, XP[:, :b], AXP[:, :b], i


__all__ = [
  "Field",
  "Matrix",
  "Metric",
  "average_matrix",
  "averages",
  "lobpcg",
  "ritz",
  "rotate",
]
