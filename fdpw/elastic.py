"""Gygi's elastic energy of the coordinates, PRB 48, 11692 (1993), Eq. 24.

    E = mu_comp * int det(g^{ij}) d3xi + mu_shear * int tr(g^{ij}) d3xi

with xi the Cartesian undistorted position, integrated over the cell. The Laplace-Beltrami kernels
carry the inverse metric for the torus coordinate, xi_torus = 2 pi A^{-T} xi, which for a cell that
is not cubic mixes the Cartesian directions; metric0 = M M^T with M = A / 2 pi undoes that."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def gygi_elastic_energy(g_inv: Array, cell_vectors: Array, mu_shear: float, mu_comp: float = 0.0) -> Array:
  """Eq. 24 (Ha) from the inverse metric (..., 3, 3) on a uniform grid of the torus coordinate."""
  A = jnp.asarray(cell_vectors, dtype=jnp.float64)
  M = A / (2.0 * jnp.pi)
  metric0 = M @ M.T
  volume = jnp.abs(jnp.linalg.det(A))
  e = mu_shear * jnp.mean(jnp.einsum("ij,...ji->...", metric0, g_inv))
  if mu_comp != 0.0:
    e = e + mu_comp * jnp.mean(jnp.linalg.det(g_inv)) * jnp.linalg.det(metric0)
  return volume * e
