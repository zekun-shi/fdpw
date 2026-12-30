"""H X on the smallest grid that holds the Kohn-Sham matrix (dft.solver.compact_h).

On a product grid q of M^3 points the kinetic and the local energy of S = sum_G c_G exp(i G q) are

    E = 1/M^3 sum_q [ 1/2 (u - A' S)^* . P (u - A' S) + V |S|^2 ],   u = (grad + i k) S,

P = g^-1. The cross terms are -1/2 f . grad |S|^2 with f = P A', so by parts

    E = 1/M^3 sum_q [ 1/2 u^* . P u + U |S|^2 ],   U = V + 1/2 A' . P A' + 1/2 div f.

Two orbitals of a basis with n frequencies per axis multiply to frequencies |d| <= n - 1, so only
those Fourier components of P and U enter: H_GG' depends on the fields through P^(G - G') and
U^(G - G') alone. The same fields cut to that band and sampled on m >= 2 n - 1 points per axis give
the same matrix, to rounding, whatever the product grid is (3N, 4N, 5N, or the aliased N^3 grid).
The orbitals are therefore transformed on m^3 points, about (2N)^3: psi and its three derivatives
once, and one adjoint for each.

Uniform inverse metric (identity map, K.uniform): the kinetic energy is 1/2 |G + k|^2, diagonal in
G, and one pair of transforms applies the potential, as in any plane-wave code.

Nonlocal projectors: a matrix product with their transforms on the basis, <G|beta>, once per map
and k-point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class CompactGrid:
  """Bounding box of the basis frequencies and the transform grid."""

  lo: tuple[int, ...]
  n: tuple[int, ...]
  m: tuple[int, ...]


class Fields(NamedTuple):
  """H at every k-point, divided by the number of points of the m grid (None: no such term)."""

  P: Any = None
  U: Any = None
  metric: Any = None


def _smooth(n: int) -> int:
  """Smallest integer >= n without prime factors above 5 (a fast transform length)."""
  while True:
    r = n
    for p in (2, 3, 5):
      while r % p == 0:
        r //= p
    if r == 1:
      return n
    n += 1


def compact_grid(freq_flat_idx, grid_shape, smooth: bool = True):
  """(CompactGrid, position of every basis function in the box) of the active modes."""
  shape = tuple(int(s) for s in grid_shape)
  at = np.stack(np.unravel_index(np.asarray(freq_flat_idx), shape), axis=-1)
  g = np.where(at >= (np.asarray(shape) + 1) // 2, at - np.asarray(shape), at)
  lo, hi = g.min(axis=0), g.max(axis=0)
  n = hi - lo + 1
  m = tuple(_smooth(int(2 * x - 1)) if smooth else int(2 * x - 1) for x in n)
  grid = CompactGrid(tuple(int(x) for x in lo), tuple(int(x) for x in n), m)
  return grid, np.ravel_multi_index(tuple((g - lo).T), grid.n)


def _signed(m: int) -> np.ndarray:
  return np.rint(np.fft.fftfreq(m) * m).astype(int)


def _band_spectrum(f, grid: CompactGrid):
  """Fourier components |d_i| < n_i of a field on any grid, in the layout of the m grid."""
  shape = f.shape[-3:]
  h = jnp.fft.fftn(f, axes=(-3, -2, -1)) / float(np.prod(shape))
  for ax in range(3):
    d = _signed(grid.m[ax])
    h = jnp.take(h, jnp.asarray(d % shape[ax]), axis=ax - 3)
    h = h * jnp.asarray((np.abs(d) < grid.n[ax]).astype(np.float64)).reshape((-1,) + (1,) * (2 - ax))
  return h


def compact_fields(K, V_eff, grid: CompactGrid, *, kinetic=True, local=True, dealiased=True):
  """Fields of the kinetic energy (quadrature of setup.kinetic_dealias) and of V_eff."""
  axes = (-3, -2, -1)
  scalar = V_eff if local else None
  if kinetic and K.uniform:
    U = None if scalar is None else jnp.real(jnp.fft.ifftn(_band_spectrum(scalar, grid), axes=axes))
    return Fields(U=U, metric=jnp.real(K.g_inv_coarse[0, 0, 0]))
  P, U_hat = None, jnp.zeros(grid.m, dtype=jnp.complex128)
  if kinetic:
    gi = K.g_inv_on_kin if dealiased else K.g_inv_coarse
    Ap = K.Aprime_fine if dealiased else K.Aprime
    if Ap is None or tuple(Ap.shape[:3]) != tuple(gi.shape[:3]):
      raise ValueError(
        "compact_h needs the exact A' on the kinetic quadrature grid; build the kernels with "
        "kin_dealias_method (fdpw.kinetic_dealias_method)."
      )
    gi = 0.5 * jnp.real(gi + jnp.swapaxes(gi, -1, -2))
    f = jnp.moveaxis(jnp.einsum("...ab,...b->...a", gi, Ap), -1, 0)
    half_aa = 0.5 * jnp.einsum("a...,...a->...", f, Ap)
    P6 = 0.5 * jnp.stack([gi[..., a, b] for a in range(3) for b in range(a, 3)])
    P = jnp.real(jnp.fft.ifftn(_band_spectrum(P6, grid), axes=axes))
    f_hat = _band_spectrum(f, grid)
    for ax in range(3):
      d = jnp.asarray(_signed(grid.m[ax]).astype(np.float64)).reshape((-1,) + (1,) * (2 - ax))
      U_hat = U_hat + 0.5j * d * f_hat[ax]
    if scalar is not None and tuple(scalar.shape) == tuple(half_aa.shape):
      scalar = scalar + half_aa
    else:
      U_hat = U_hat + _band_spectrum(half_aa, grid)
  if scalar is not None:
    U_hat = U_hat + _band_spectrum(scalar, grid)
  return Fields(P=P, U=jnp.real(jnp.fft.ifftn(U_hat, axes=axes)))


def _fft(x, d):
  return jax.lax.fft(x, jax.lax.FftType.FFT, x.shape[-d:])


def _freqs(grid: CompactGrid, dtype):
  return [jnp.asarray((np.arange(n) + lo).astype(np.finfo(dtype).dtype)) for n, lo in zip(grid.n, grid.lo)]


def _pointwise(P, U, k, s, dx, dy, dz):
  """conj(F_0), conj(F_a) of the energy density from the conjugate fields."""
  u = [d - 1j * k_a * s for d, k_a in zip((dx, dy, dz), k)]
  xx, xy, xz, yy, yz, zz = (P[i] for i in range(6))
  fx = xx * u[0] + xy * u[1] + xz * u[2]
  fy = xy * u[0] + yy * u[1] + yz * u[2]
  fz = xz * u[0] + yz * u[1] + zz * u[2]
  return U * s + 1j * (k[0] * fx + k[1] * fy + k[2] * fz), fx, fy, fz


def _box_fft3(grid, P, U, k, c):
  """Three-dimensional FFTs of the padded box."""
  n, m = grid.n, grid.m
  gx, gy, gz = _freqs(grid, c.dtype)
  g = (gx[:, None, None], gy[:, None], gz)

  def fwd(x):
    return _fft(jnp.pad(x, [(0, 0)] + [(0, m[a] - n[a]) for a in range(3)]), 3)

  def adj(x):
    return _fft(jnp.conj(x), 3)[:, :n[0], :n[1], :n[2]]

  s = fwd(c)
  if P is None:
    return adj(U * s)
  f = _pointwise(P, U, k, s, *(fwd(-1j * g_a * c) for g_a in g))
  return adj(f[0]) - 1j * sum(g_a * adj(f_a) for g_a, f_a in zip(g, f[1:]))


def grid4(grid, c):
  """(4, b, mz, my, mx): the functions with coefficients c (b, nx, ny, nz) and their derivatives in
  x, y, z. One axis at a time, last axis z, then y, then x: only lines that can be nonzero, and the
  derivative of an axis is taken before the transform of that axis, so z has 2 fields, y 3, x 4.

  The fields of an axis are one batch: the plan of a transform takes 20 to 70 ms at the first run of
  a program, for every transform in it, and is made for one program at a time."""
  n, m = grid.n, grid.m
  gx, gy, gz = _freqs(grid, c.dtype)

  def fwd(x, ax):
    return _fft(jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, m[ax] - n[ax])]), 1)

  a = jnp.swapaxes(fwd(jnp.stack([c, -1j * gz * c]), 2), 3, 4)
  a = jnp.moveaxis(fwd(jnp.stack([a[0], -1j * gy * a[0], a[1]]), 1), 2, 4)
  return fwd(jnp.stack([a[0], -1j * gx * a[0], a[1], a[2]]), 0)


def adjoint4(grid, f):
  """The adjoint of grid4 for the conjugate fields f (4, b, mz, my, mx): (b, nx, ny, nz)."""
  n = grid.n
  gx, gy, gz = _freqs(grid, f.dtype)
  adj = lambda x, ax: _fft(x, 1)[..., :n[ax]]
  u = adj(f, 0)
  u = adj(jnp.moveaxis(jnp.stack([u[0] - 1j * gx * u[1], u[2], u[3]]), 4, 2), 1)
  u = adj(jnp.swapaxes(jnp.stack([u[0] - 1j * gy * u[1], u[2]]), 3, 4), 2)
  return u[0] - 1j * gz * u[1]


def _box_fft1(grid, P, U, k, c):
  """One axis at a time (grid4, adjoint4)."""
  n, m = grid.n, grid.m
  U = U.transpose(2, 1, 0)
  if P is not None:
    s, dx, dy, dz = grid4(grid, c)
    return adjoint4(grid, jnp.conj(jnp.stack(_pointwise(P.transpose(0, 3, 2, 1), U, k, s, dx, dy, dz))))

  def fwd(x, ax):
    return _fft(jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, m[ax] - n[ax])]), 1)

  adj = lambda x, ax: _fft(x, 1)[..., :n[ax]]
  s = fwd(jnp.moveaxis(fwd(jnp.swapaxes(fwd(c, 2), 2, 3), 1), 1, 3), 0)
  v = jnp.moveaxis(adj(jnp.conj(U * s), 0), 3, 1)
  return adj(jnp.swapaxes(adj(v, 1), 2, 3), 2)


def _box_fft1_each(grid, P, U, k, c):
  """_box_fft1 with a transform for every field: 18 instead of 6, and no copies to join the fields.
  For 47 k-points of 14 orbitals 8.8 instead of 10.5 ms, for one k-point 0.28 instead of
  0.24 ms."""
  n, m = grid.n, grid.m
  gx, gy, gz = _freqs(grid, c.dtype)

  def fwd(x, ax):
    return _fft(jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, m[ax] - n[ax])]), 1)

  def adj(x, ax):
    return _fft(x, 1)[..., :n[ax]]

  U = U.transpose(2, 1, 0)
  a0 = jnp.swapaxes(fwd(c, 2), 2, 3)
  b0 = jnp.moveaxis(fwd(a0, 1), 1, 3)
  s = fwd(b0, 0)
  if P is None:
    v = jnp.moveaxis(adj(jnp.conj(U * s), 0), 3, 1)
    return adj(jnp.swapaxes(adj(v, 1), 2, 3), 2)
  a1 = jnp.swapaxes(fwd(-1j * gz * c, 2), 2, 3)
  b1, b2 = (jnp.moveaxis(fwd(a, 1), 1, 3) for a in (-1j * gy * a0, a1))
  f0, fx, fy, fz = _pointwise(
    P.transpose(0, 3, 2, 1), U, k, s, fwd(-1j * gx * b0, 0), fwd(b1, 0), fwd(b2, 0))
  u0 = adj(jnp.conj(f0), 0) - 1j * gx * adj(jnp.conj(fx), 0)
  u0, u1, u2 = (jnp.moveaxis(u, 3, 1) for u in (u0, adj(jnp.conj(fy), 0), adj(jnp.conj(fz), 0)))
  v0 = jnp.swapaxes(adj(u0, 1) - 1j * gy * adj(u1, 1), 2, 3)
  return adj(v0, 2) - 1j * gz * adj(jnp.swapaxes(adj(u2, 1), 2, 3), 2)


def _box_gemm(grid, P, U, k, c):
  """Transforms as products with the n x m Fourier matrices of one axis, one axis at a time."""
  E, dE = [], []
  for n, m, lo in zip(grid.n, grid.m, grid.lo):
    g = np.arange(n) + lo
    e = np.exp(-2j * np.pi * ((np.arange(m)[:, None] * g) % m) / m)
    E.append(jnp.asarray(e.astype(c.dtype)))
    dE.append(jnp.asarray((-1j * g * e).astype(c.dtype)))
  U = U[..., None]
  a0 = jnp.einsum("zg,bxyg->zbxy", E[2], c)
  b0 = jnp.einsum("yg,zbxg->yzbx", E[1], a0)
  s = jnp.einsum("xg,yzbg->xyzb", E[0], b0)
  if P is None:
    u = jnp.einsum("xyzb,xg->yzbg", jnp.conj(U * s), E[0])
    return jnp.einsum("zbxy,zg->bxyg", jnp.einsum("yzbx,yg->zbxg", u, E[1]), E[2])
  a1 = jnp.einsum("zg,bxyg->zbxy", dE[2], c)
  b1 = jnp.einsum("yg,zbxg->yzbx", dE[1], a0)
  b2 = jnp.einsum("yg,zbxg->yzbx", E[1], a1)
  dx = jnp.einsum("xg,yzbg->xyzb", dE[0], b0)
  dy, dz = (jnp.einsum("xg,yzbg->xyzb", E[0], b) for b in (b1, b2))
  f0, fx, fy, fz = (jnp.conj(x) for x in _pointwise(P[..., None], U, k, s, dx, dy, dz))
  u0 = jnp.einsum("xyzb,xg->yzbg", f0, E[0]) + jnp.einsum("xyzb,xg->yzbg", fx, dE[0])
  u1, u2 = (jnp.einsum("xyzb,xg->yzbg", x, E[0]) for x in (fy, fz))
  v0 = jnp.einsum("yzbx,yg->zbxg", u0, E[1]) + jnp.einsum("yzbx,yg->zbxg", u1, dE[1])
  v1 = jnp.einsum("yzbx,yg->zbxg", u2, E[1])
  return jnp.einsum("zbxy,zg->bxyg", v0, E[2]) + jnp.einsum("zbxy,zg->bxyg", v1, dE[2])


TRANSFORMS = {"fft3": _box_fft3, "fft1": _box_fft1, "fft1_each": _box_fft1_each, "gemm": _box_gemm}


class CompactH:
  """H of one k-point in three steps: `fields` once per potential (for all k-points),
  `projectors` once per map and k-point, `apply` for every product. All of them work inside jit,
  vmap and while_loop; under vmap over k the fields stay unbatched and the FFTs become one batch."""

  def __init__(self, freq_flat_idx, grid_shape_coarse, *, dealiased=True, transform="fft1",
               d_matrix=None, vol=1.0, nl_grid="coarse"):
    self.idx = np.asarray(freq_flat_idx)
    self.shape = tuple(int(s) for s in grid_shape_coarse)
    self.dealiased, self.transform = bool(dealiased), transform
    self.d_matrix, self.vol, self.nl_grid = d_matrix, float(vol), nl_grid
    self.grid, self.at = compact_grid(self.idx, self.shape, smooth=transform != "gemm")
    self.inv = np.zeros(int(np.prod(self.grid.n)), dtype=np.int32)
    self.mask = np.zeros(self.inv.shape, dtype=bool)
    self.inv[self.at], self.mask[self.at] = np.arange(self.at.size, dtype=np.int32), True
    box = np.stack(np.unravel_index(self.at, self.grid.n), axis=-1)
    self.G = box + np.asarray(self.grid.lo)
    D = None if d_matrix is None else np.asarray(d_matrix)
    self._key = (self.idx.tobytes(), self.shape, transform, self.vol, D if D is None else D.tobytes())

  def __eq__(self, other):
    return isinstance(other, CompactH) and self._key == other._key

  def __hash__(self):
    return hash(self._key)

  def fields(self, K, V_eff, *, kinetic=True, local=True) -> Fields:
    return compact_fields(K, V_eff, self.grid, kinetic=kinetic, local=local, dealiased=self.dealiased)

  def projectors(self, K, beta_xi):
    """(n_basis, nbeta * m) matrix <G|beta> of ONE k-point, beta_xi (1, nbeta, m, *grid)."""
    coarse = self.nl_grid == "coarse"
    shape = tuple(int(x) for x in (K.grid_shape_coarse if coarse else K.grid_shape_fine))
    b = beta_xi[0].reshape((-1,) + shape) * jnp.sqrt(jnp.exp(K.m) * (K.s_coarse if coarse else K.s))
    at = np.ravel_multi_index(tuple((self.G % np.asarray(shape)).T), shape)
    scale = np.sqrt((2.0 * np.pi) ** 3 / self.vol) / float(np.prod(shape))
    b = jnp.fft.fftn(b, axes=(1, 2, 3)).reshape(b.shape[0], -1)
    return scale * jnp.take(b, jnp.asarray(at), axis=1).T

  def apply(self, fields: Fields, kvec, B, X):
    """H X for X (n_basis, nb) at kvec (3,) or (1, 3); B from `projectors` or None."""
    kv = jnp.asarray(kvec).reshape(3).astype(jnp.finfo(X.dtype).dtype)
    P, U, metric = jax.tree.map(lambda f: f.astype(kv.dtype), fields)
    out = jnp.zeros_like(X)
    if U is not None:
      c = jnp.where(jnp.asarray(self.mask)[:, None], jnp.take(X, jnp.asarray(self.inv), axis=0), 0.0)
      c = jnp.conj(c.T).reshape((-1,) + self.grid.n)
      hc = TRANSFORMS[self.transform](self.grid, P, U, kv, c)
      out = jnp.take(hc.reshape(X.shape[1], -1), jnp.asarray(self.at), axis=1).T
    if metric is not None:
      Gk = jnp.asarray(self.G.astype(kv.dtype)) + kv
      out = out + 0.5 * jnp.einsum("ga,ab,gb->g", Gk, metric, Gk)[:, None] * X
    if B is not None:
      D = jnp.asarray(self.d_matrix).astype(X.dtype) / self.vol
      ov = (jnp.conj(B).T.astype(X.dtype) @ X).reshape(D.shape[0], -1)
      out = out + B.astype(X.dtype) @ (D @ ov).reshape(B.shape[1], -1)
    return out.astype(X.dtype)


__all__ = [
  "CompactGrid",
  "CompactH",
  "Fields",
  "TRANSFORMS",
  "compact_fields",
  "compact_grid",
]
