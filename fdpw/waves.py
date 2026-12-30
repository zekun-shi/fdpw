# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.

import jax
import jax.numpy as jnp
import numpy as np

from jaxtyping import Array, Float

from fdpw.laplace_beltrami import LBKernels
from fdpw.types import Coeff


def unitary_param(
  shape: tuple | list[int],
  complex: bool = True,
  key: Array | None = None,
) -> Float[Array, "s n k *d"]:
  """
  Args:
    shape: (n_spin, n_kpts, n_basis, n_bands)
  """

  if key is None:
    n_spin, n_kpts, n_basis, n_bands = shape
    assert n_bands <= n_basis
    w_re = jnp.eye(n_basis, n_bands)[None, None]
    w_re = jnp.tile(w_re, (n_spin, n_kpts, 1, 1))
    w_im = jnp.zeros_like(w_re)

  else:
    key_re, key_im = jax.random.split(key)
    w_re = jax.random.uniform(key_re, shape)
    w_im = jax.random.uniform(key_im, shape) if complex else 0.0
  return {"w_re": w_re, "w_im": w_im}


def unitary(params: dict[str, Array], complex: bool = False) -> jax.Array:
  """Retract raw parameters onto the (complex) unitary manifold via QR."""
  weight_real = params["w_re"]
  weight_imaginary = 1.0j * params["w_im"] if complex else 0.0
  weight = weight_real + weight_imaginary

  def _qr(weight):
    return jnp.linalg.qr(weight, mode="reduced")[0]

  orthogonal_columns = _qr(weight)
  return orthogonal_columns


def occ_gamma(
  num_k: int,
  num_e: int,
  spin: int = 0,
  num_bands: int | None = None,
  spin_restricted: bool = True,
) -> jnp.ndarray:
  """Construct Gamma-point occupations matching the reference PW defaults."""

  num_bands = num_e if num_bands is None else num_bands
  occ = jnp.zeros([2, num_k, num_bands])
  occ = occ.at[0, 0, : (num_e + spin) // 2].set(1)
  occ = occ.at[1, 0, : (num_e - spin) // 2].set(1)

  if spin_restricted:
    return jnp.sum(occ, axis=0, keepdims=True)

  return occ


def _xi_vol(dim: int) -> float:
  return float((2 * np.pi) ** dim)


def _set_modes(shape: tuple[int, ...], index, values: jnp.ndarray) -> jnp.ndarray:
  """Zeros of `shape` with `values` at [..., index] (distinct modes).

  A complex array is written as its two real parts: XLA expands a complex128 scatter on a GPU
  into a sequential loop over the indices (34 ms for the 4169 modes of N = 20, against 0.2 ms
  for the FFTs of six bands).
  """
  def put(v):
    return jnp.zeros(shape, dtype=v.dtype).at[..., index].set(v, unique_indices=True)

  if jnp.iscomplexobj(values):
    return jax.lax.complex(put(jnp.real(values)), put(jnp.imag(values)))
  return put(values)


def expand_coefficient(c_flat: jnp.ndarray, freq_mask: jnp.ndarray) -> jnp.ndarray:
  """Expand flatten PW coefficients onto full FFT grid using a boolean mask.

  Maps coefficients with shape (s, k, G, n) onto the full grid
  (s, k, n, Nx, Ny, Nz) according to the active-mode mask.

  NOTE: This function is NOT JIT-compatible due to boolean indexing.
  For JIT-compiled code, use expand_coefficient_idx instead.

  Args:
    c_flat: Coefficients of shape (s, k, num_g, num_bands).
    freq_mask: Boolean mask of shape (Nx, Ny, Nz) indicating active modes.

  Returns:
    Expanded coefficients c with shape (s, k, num_bands, Nx, Ny, Nz).
  """
  coeff_compact = jnp.swapaxes(c_flat, -1, -2)
  coeff_shape = coeff_compact.shape[:-1] + freq_mask.shape
  return _set_modes(coeff_shape, freq_mask, coeff_compact)


def expand_coefficient_idx(
  c_flat: jnp.ndarray, flat_idx: jnp.ndarray, grid_shape: tuple[int, ...]
) -> jnp.ndarray:
  """Expand flatten PW coefficients onto full FFT grid using flat integer indices.

  This is a JIT-compatible version of expand_coefficient that uses integer
  indices instead of boolean mask.

  Args:
    c_flat: Coefficients of shape (s, k, num_g, num_bands).
    flat_idx: Integer indices of shape (num_g,) into flattened grid.
    grid_shape: Shape of the target grid (Nx, Ny, Nz).

  Returns:
    Expanded coefficients c with shape (s, k, num_bands, Nx, Ny, Nz).
  """
  coeff_compact = jnp.swapaxes(c_flat, -1, -2)
  batch_shape = coeff_compact.shape[:-1]
  flat_size = int(np.prod(grid_shape))
  coeff_shape = batch_shape + (flat_size,)
  result = _set_modes(coeff_shape, flat_idx, coeff_compact)
  return result.reshape(batch_shape + grid_shape)


def _axes_last(x_ndim: int, dim: int):
  return tuple(range(x_ndim - dim, x_ndim))


def _zc_embed(
  x_hat: jnp.ndarray, from_shape: tuple[int, ...], to_shape: tuple[int, ...], axes
) -> jnp.ndarray:
  """Zero-centered (fftshift) spectral embedding/padding from from_shape to to_shape."""
  if any(t < f for t, f in zip(to_shape, from_shape, strict=False)):
    raise ValueError(f"_zc_embed requires to_shape >= from_shape; got {to_shape} < {from_shape}")
  x_zc = jnp.fft.fftshift(x_hat, axes=axes)
  pads = []
  for i in range(len(to_shape)):
    total = int(to_shape[i] - from_shape[i])
    before = int(total // 2)
    after = int(total - before)
    pads.append((before, after))
  pad_spec = [(0, 0)] * (x_hat.ndim - len(to_shape)) + pads
  y = jnp.pad(x_zc, pad_spec)
  return jnp.fft.ifftshift(y, axes=axes)


def _zc_crop(
  x_hat: jnp.ndarray, from_shape: tuple[int, ...], to_shape: tuple[int, ...], axes
) -> jnp.ndarray:
  """Zero-centered (fftshift) spectral cropping from from_shape to to_shape."""
  if any(t > f for t, f in zip(to_shape, from_shape, strict=False)):
    raise ValueError(f"_zc_crop requires to_shape <= from_shape; got {to_shape} > {from_shape}")
  x_zc = jnp.fft.fftshift(x_hat, axes=axes)
  slc = []
  for i in range(len(to_shape)):
    start = int((from_shape[i] - to_shape[i]) // 2)
    slc.append(slice(start, start + int(to_shape[i])))
  spec = [slice(None)] * (x_hat.ndim - len(to_shape)) + slc
  y = x_zc[tuple(spec)]
  return jnp.fft.ifftshift(y, axes=axes)


def _resize_real(
  field: jnp.ndarray, from_shape: tuple[int, ...], to_shape: tuple[int, ...]
) -> jnp.ndarray:
  """Resize a real-space field via FFT with amplitude-preserving scaling.

  Uses centered pad/crop in Fourier space and scales coefficients by
  (M_to / M_from) to compensate for 1/M factor of IFFT.
  """
  dim = len(to_shape)
  axes = _axes_last(field.ndim, dim)
  x_hat = jnp.fft.fftn(field, axes=axes)
  if to_shape == from_shape:
    y_hat = x_hat
  elif all(t >= f for t, f in zip(to_shape, from_shape, strict=False)):
    y_hat = _zc_embed(x_hat, from_shape, to_shape, axes)
  elif all(t <= f for t, f in zip(to_shape, from_shape, strict=False)):
    y_hat = _zc_crop(x_hat, from_shape, to_shape, axes)
  else:
    raise ValueError("_resize_real: mixed upsize/downsize per-axis not supported")
  M_src = float(np.prod(from_shape))
  M_tgt = float(np.prod(to_shape))
  y_hat = y_hat * (M_tgt / M_src)
  y = jnp.fft.ifftn(y_hat, axes=axes)
  return jnp.real(y)


def s_nk_xi(c: Coeff, grid_shape: tuple[int, ...]) -> jnp.ndarray:
  """Compute metric-weighted Bloch wave S_nk(ξ)=|J|u_nk(ξ) on a given grid."""
  dim = int(len(grid_shape))
  axes = list(range(3, 3 + dim))
  S_xi = jnp.fft.ifftn(c, s=grid_shape, axes=axes)
  scale = (np.prod(grid_shape) / jnp.sqrt(_xi_vol(dim))).astype(S_xi.real.dtype)
  return S_xi * scale


DENSITY_BYTES_PER_POINT_COLUMN = 48
DENSITY_CHUNK_BUDGET_BYTES = 4 * 2**30


def density_col_chunk(grid_shape: tuple[int, ...], n_col: int, requested: int = 0) -> int:
  """Columns per block for `density`: `requested` if > 0, else 0 (all at once) while all
  columns fit DENSITY_CHUNK_BUDGET_BYTES, else the largest block that fits (at least 1)."""
  if int(requested) > 0:
    return int(requested)
  per_col = DENSITY_BYTES_PER_POINT_COLUMN * int(np.prod(grid_shape))
  if per_col * int(n_col) <= DENSITY_CHUNK_BUDGET_BYTES:
    return 0
  return max(1, int(DENSITY_CHUNK_BUDGET_BYTES // per_col))


def _metric_density_chunked(c_hat, occ, from_shape, to_shape, dim: int, col_chunk: int):
  """S = sum_occ |S_nk|^2 on `to_shape`, the (k, band) columns in blocks under lax.scan with a
  checkpointed body: peak memory is one block of fine-grid waves, and reverse-mode AD
  recomputes a block instead of storing it. Equal to the unchunked sum up to round-off."""
  ns, nk, nb = (int(x) for x in c_hat.shape[:3])
  grid = tuple(int(x) for x in c_hat.shape[3:])
  n_col = nk * nb
  occ = jnp.broadcast_to(occ, (ns, nk, nb)).reshape(ns, n_col)
  cols = c_hat.reshape((ns, n_col) + grid)
  chunk = max(1, min(int(col_chunk), n_col))
  n_blk = -(-n_col // chunk)
  pad = n_blk * chunk - n_col
  if pad:
    cols = jnp.concatenate([cols, jnp.zeros((ns, pad) + grid, cols.dtype)], axis=1)
    occ = jnp.concatenate([occ, jnp.zeros((ns, pad), occ.dtype)], axis=1)
  cols = jnp.swapaxes(cols.reshape((ns, n_blk, chunk) + grid), 0, 1)
  occ = jnp.swapaxes(occ.reshape(ns, n_blk, chunk), 0, 1)

  @jax.checkpoint
  def _block(acc, xs):
    cb, ob = xs[0][:, None], xs[1][:, None]
    cw = cb if to_shape == from_shape else _zc_embed(cb, from_shape, to_shape,
                                                      _axes_last(cb.ndim, dim))
    sb = s_nk_xi(cw, to_shape)
    return acc + jnp.einsum("skn...,skn->s...", (sb * sb.conj()).real, ob), None

  init = jnp.zeros((ns,) + tuple(to_shape), dtype=jnp.real(c_hat[:1, :1, :1]).dtype)
  S, _ = jax.lax.scan(_block, init, (cols, occ))
  return S


def density(
  K: LBKernels,
  c_coarse: Coeff,
  occ: jnp.ndarray,
  *,
  metric_weighted: bool = False,
  truncate_to_coarse: bool = False,
  col_chunk: int = 0,
):
  """Compute electron density ρ(ξ) or metric-weighted S=|J|ρ on the embedded grid.

  If metric_weighted is True, returns S = Σ|S_xi|^2 over (k,n) with occ weights.
  Otherwise returns physical density ρ = S / |J|. col_chunk > 0 builds S from blocks of
  that many (k, band) columns (see density_col_chunk); 0 takes all columns at once.
  """
  dim = int(K.dim)
  axes = _axes_last(c_coarse.ndim, dim)
  from_shape = tuple(K.grid_shape_coarse)
  to_shape = tuple(K.grid_shape_fine)
  c_hat = c_coarse
  if not all(t >= f for t, f in zip(to_shape, from_shape, strict=False)):
    raise ValueError("work_shape must be >= coarse grid per axis")
  if int(col_chunk) > 0:
    S_fine = _metric_density_chunked(c_hat, occ, from_shape, to_shape, dim, int(col_chunk))
  else:
    c_work = c_hat if to_shape == from_shape else _zc_embed(c_hat, from_shape, to_shape, axes)
    s_nk_fine = s_nk_xi(c_work, to_shape)
    S_fine = jnp.einsum("skn...,skn->s...", (s_nk_fine * s_nk_fine.conj()).real, occ)

  target_shape = tuple(K.grid_shape_coarse) if truncate_to_coarse else tuple(K.grid_shape_fine)
  S = _resize_real(S_fine, to_shape, target_shape) if to_shape != target_shape else S_fine

  if metric_weighted:
    return S

  if target_shape == tuple(K.grid_shape_coarse):
    J = jnp.exp(K.m) * K.s_coarse
  elif target_shape == tuple(K.grid_shape_fine):
    J = jnp.exp(K.m) * K.s
  else:
    raise AssertionError("unexpected target grid shape")

  return S / J
