"""Real Fourier series and their adjoint at scattered points by separable direct sums.

The projected V_ext samples a real lattice-periodic series at the mapped points. With one point
per symmetry orbit (fdpw.symmetry_grid.PointOrbits) there are a few 10^4 points instead of 10^6,
and a NUFFT call then costs its fixed set-up, not its points (0.08 s per call, eleven
calls per value and map gradient of E_ext at N = 20). The sums here factorize over the axes,

  sum_n c_n e^{-i n . t} = sum_{n1} e^{-i n1 t1} sum_{n2} e^{-i n2 t2} sum_{n3} c_n e^{-i n3 t3},

so the innermost sum is one matrix product over a block of points and the two others are small.
They are exact to round-off (no tolerance), compile into the calling XLA program, and use that
the series is real: only n3 >= 0 is summed.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

_BLOCK_BYTES = 256 * 2**20


def _freqs(n: int) -> np.ndarray:
  return np.rint(np.fft.fftfreq(int(n)) * int(n))


def _block(n_plane: int, n_points: int) -> tuple[int, int]:
  """(points per block, blocks)."""
  p = min(int(n_points), max(64, _BLOCK_BYTES // (16 * int(n_plane))))
  return p, -(-int(n_points) // p)


def _pad(x, total: int):
  extra = total - int(x.shape[0])
  return x if extra == 0 else jnp.concatenate([x, jnp.zeros((extra,) + x.shape[1:], x.dtype)])


def real_series(coeff, theta, *, grad: bool = False):
  """f(t) = Re sum_n c_n e^{-i n . t} at theta (P, 3), and with grad=True also df/dt (P, 3).

  coeff: zero-first grid (fftfreq order) of a REAL series, c_{-n} = conj c_n. On an axis of even
  size the plane n = -N/2 has no partner on the grid; it must be zero (a sphere inside the box).
  """
  n1, n2, n3 = (int(x) for x in coeff.shape)
  h = (n3 + 1) // 2
  k1, k2, k3 = (jnp.asarray(_freqs(n)) for n in (n1, n2, n3))
  k3 = k3[:h]
  C = (coeff[:, :, :h] * jnp.where(k3 > 0, 2.0, 1.0)).reshape(n1 * n2, h).astype(jnp.complex128)
  P = int(theta.shape[0])
  p, nb = _block(n1 * n2 * (2 if grad else 1), P)
  blocks = _pad(theta, p * nb).reshape(nb, p, 3)

  def one(t):
    e1, e2, e3 = (jnp.exp(-1j * t[:, a:a + 1] * k[None, :]) for a, k in enumerate((k1, k2, k3)))
    right = jnp.concatenate([e3, -1j * k3[None, :] * e3], axis=0) if grad else e3
    T = (C @ right.T).reshape(n1, n2, -1, p)
    U = jnp.einsum("abdp,pb->dap", T, e2)
    if not grad:
      return jnp.real(jnp.einsum("ap,pa->p", U[0], e1))
    f = jnp.real(jnp.einsum("ap,pa->p", U[0], e1))
    g1 = jnp.real(jnp.einsum("ap,pa->p", U[0], -1j * k1[None, :] * e1))
    U2 = jnp.einsum("abp,pb->ap", T[:, :, 0], -1j * k2[None, :] * e2)
    g2 = jnp.real(jnp.einsum("ap,pa->p", U2, e1))
    g3 = jnp.real(jnp.einsum("ap,pa->p", U[1], e1))
    return f, jnp.stack([g1, g2, g3], axis=-1)

  out = jax.lax.map(one, blocks)
  if not grad:
    return out.reshape(-1)[:P]
  return out[0].reshape(-1)[:P], out[1].reshape(-1, 3)[:P]


def half_band_coefficients(a, theta, n_modes):
  """c_n = sum_q a_q e^{-i n . t_q} for |n_1| <= N_1 - 1, |n_2| <= N_2 - 1, 0 <= n_3 <= N_3 - 1.

  a (Q,) real, theta (Q, 3). Zero-first order on the first two axes (sizes 2 N - 1)."""
  m1, m2, h = 2 * int(n_modes[0]) - 1, 2 * int(n_modes[1]) - 1, int(n_modes[2])
  k1, k2, k3 = jnp.asarray(_freqs(m1)), jnp.asarray(_freqs(m2)), jnp.arange(h, dtype=jnp.float64)
  p, nb = _block(m1 * m2, int(theta.shape[0]))
  tb = _pad(theta, p * nb).reshape(nb, p, 3)
  ab = _pad(a, p * nb).reshape(nb, p)

  def add(acc, x):
    t, w = x
    e1, e2, e3 = (jnp.exp(-1j * t[:, i:i + 1] * k[None, :]) for i, k in enumerate((k1, k2, k3)))
    left = ((w[:, None] * e1)[:, :, None] * e2[:, None, :]).reshape(p, m1 * m2)
    return acc + left.T @ e3, None

  acc, _ = jax.lax.scan(add, jnp.zeros((m1 * m2, h), dtype=jnp.complex128), (tb, ab))
  return acc.reshape(m1, m2, h)


def make_band_transform_direct(xi_q, grid_shape_coarse, fine_shape):
  """fdpw.vext_point.make_band_transform by direct sums: the same linear map and adjoint."""
  from fdpw.vext_recipe import _band_gather, _band_scatter

  coarse = tuple(int(x) for x in grid_shape_coarse)
  fine = tuple(int(x) for x in fine_shape)
  xq = jnp.asarray(xi_q)
  scale = float(np.prod(fine))
  n_half = fine[2] // 2 + 1

  def _forward(a):
    spec = half_band_coefficients(a, xq, coarse) * scale
    for axis in (0, 1):
      spec = _band_scatter(spec, axis, coarse[axis], fine[axis])
    spec = jnp.pad(spec, ((0, 0), (0, 0), (0, n_half - coarse[2])))
    return jnp.fft.irfftn(spec, s=fine)

  @jax.custom_vjp
  def transform(a):
    return _forward(a)

  def fwd(a):
    return _forward(a), None

  def bwd(_, w_bar):
    spec = jnp.fft.fftn(jnp.reshape(w_bar, fine).astype(jnp.complex128))
    for axis in range(3):
      spec = _band_gather(spec, axis, coarse[axis], fine[axis])
    return (real_series(spec, -xq),)

  transform.defvjp(fwd, bwd)
  return transform


__all__ = [
  "half_band_coefficients",
  "make_band_transform_direct",
  "real_series",
]
