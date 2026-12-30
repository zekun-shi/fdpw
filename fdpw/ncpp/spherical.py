# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Spherical coordinate system utilities and spherical harmonics.

This module provides functions for working with spherical coordinates and
spherical harmonics, particularly useful for quantum mechanical calculations
and pseudopotential transformations.
"""

import jax
import jax.numpy as jnp
import numpy as np
from einops import einsum
from jax.scipy.special import sph_harm_y
from jaxtyping import Array, Float, Complex


def cartesian_to_spherical(
  x: Float[Array, "*n 3"], eps: float = 1e-10
) -> Float[Array, "*n 3"]:
  """Convert Cartesian coordinates to spherical coordinates.

  Transforms 3D Cartesian coordinates (x, y, z) to spherical coordinates
  (r, theta, phi), where:
  - r is the radial distance from the origin
  - theta is the azimuthal angle in the x-y plane from the x-axis (0 <= theta < 2*pi)
  - phi is the polar angle from the z-axis (0 <= phi <= pi)

  Args:
    x: Cartesian coordinates with shape (..., 3).
    eps: Small value to avoid division by zero at origin.

  Returns:
    Spherical coordinates (r, theta, phi) with same batch shape.
  """
  r = jnp.linalg.norm(x, axis=-1)
  r = jnp.where(r == 0.0, eps, r)

  phi = jnp.arccos(jnp.clip(x[..., 2] / r, -1.0, 1.0))

  theta = jnp.arctan2(x[..., 1], x[..., 0])
  theta = jnp.mod(theta + 2 * jnp.pi, 2 * jnp.pi)

  return jnp.stack((r, theta, phi), axis=-1)


def _vmapstack(ndim: int):
  """Decorator to vmap a function over batch dimensions."""

  def decorator(fun):
    vmapped = fun
    for _ in range(ndim):
      vmapped = jax.vmap(vmapped)
    return vmapped

  return decorator


def batch_sph_harm(
  l: int,
  theta: Float[Array, "*batch"],
  phi: Float[Array, "*batch"],
) -> Complex[Array, "*batch m"]:
  """Compute the spherical harmonics for a batch of points.

  Args:
    l: The angular momentum quantum number.
    theta: The azimuthal angle.
    phi: The polar angle.

  Returns:
    The spherical harmonics Y_{l,m}, where the last dimension is
    the magnetic quantum number m = -l, ..., l.
  """
  dim = theta.ndim
  m = np.arange(-int(l), int(l) + 1)
  n = np.array([l])

  @_vmapstack(dim)
  def _sph_harm_fun(theta, phi):
    return sph_harm_y(n, m, phi, theta)

  return _sph_harm_fun(theta, phi)


def batch_sph_harm_real(
  l: int,
  theta: Float[Array, "*batch"],
  phi: Float[Array, "*batch"],
) -> Float[Array, "*batch m"]:
  """Compute the real form of spherical harmonics for a batch of points.

  The real spherical harmonics are defined as:
  - Y_l^m (real) = sqrt(2) * Re[Y_l^m] * (-1)^m  for m > 0
  - Y_l^0 (real) = Y_l^0
  - Y_l^m (real) = sqrt(2) * Im[Y_l^{-m}] * (-1)^m  for m < 0

  Args:
    l: The angular momentum quantum number.
    theta: The azimuthal angle.
    phi: The polar angle.

  Returns:
    Real spherical harmonics with shape (*batch, 2*l+1).
  """
  _sph_harm1 = batch_sph_harm(l, theta, phi)
  m = jnp.arange(-l, l + 1)
  _sph_harm2 = einsum(_sph_harm1.conj(), (-1) ** m, "... m, m -> ... m")

  output = jnp.where(
    m >= 0,
    _sph_harm1.real * jnp.sqrt(2) * (-1) ** m,
    _sph_harm2.imag * jnp.sqrt(2) * (-1) ** m,
  )

  output = output.at[..., l].set(_sph_harm1[..., l].real)
  return output


__all__ = [
  "cartesian_to_spherical",
  "batch_sph_harm",
  "batch_sph_harm_real",
]
