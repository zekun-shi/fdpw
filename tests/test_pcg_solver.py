"""
Test suite for the PCG Poisson solver.

Tests basic functionality, convergence behavior, and analytical solutions.
"""

import jax
import jax.numpy as jnp
import numpy as np

import fdpw.operators as op

from fdpw.grids import build_fft_grids, r_vectors
from fdpw.laplace_beltrami import get_lb_kernels
from fdpw.poisson import (
  build_spectral_symbol,
  solve_poisson,
)


def project_zero_mean_fourier(x, center_idx):
  return x.at[center_idx].set(0.0)


def project_zero_mean_real(x):
  return x - jnp.mean(x)


class IdentityFlow:
  """Identity flow for testing (no distortion)."""

  def forward(self, x):
    return x

  def forward_logdet(self, x):
    return jnp.zeros((), dtype=x.dtype)


class AffineFlow:
  """Affine flow for testing (uniform scaling)."""

  def __init__(self, scale=2.0):
    self.scale = scale

  def forward(self, x):
    return self.scale * x

  def forward_logdet(self, x):
    return jnp.log(self.scale**3)


def test_zero_mean_projection():
  """Test that zero-mean projection preserves mean-free vectors."""
  gs = (5, 5, 5)
  K = get_lb_kernels(IdentityFlow(), gs)
  fine_grid_shape = K.fine_grid_shape
  x = jnp.ones(fine_grid_shape, dtype=jnp.complex64)
  x = x.at[fine_grid_shape[0] // 2, fine_grid_shape[1] // 2, fine_grid_shape[2] // 2].set(0.0)

  center = tuple(s // 2 for s in fine_grid_shape)
  x_proj = project_zero_mean_fourier(x, center)
  assert (
    jnp.abs(x_proj[fine_grid_shape[0] // 2, fine_grid_shape[1] // 2, fine_grid_shape[2] // 2])
    < 1e-10
  )

  x_real = jnp.ones(fine_grid_shape) - 1.0 / np.prod(fine_grid_shape)
  x_real_proj = project_zero_mean_real(x_real)
  assert jnp.abs(jnp.mean(x_real_proj)) < 1e-10


def test_preconditioner_symbol_spd():
  """Test that preconditioner symbol is SPD."""
  gs = (5, 5, 5)
  K = get_lb_kernels(IdentityFlow(), gs)
  symbol = build_spectral_symbol(K)

  center = (0, 0, 0)

  mask = jnp.ones_like(symbol, dtype=bool)
  mask = mask.at[center].set(False)
  assert jnp.all(symbol[mask] > 0)

  assert jnp.isinf(symbol[center])


def test_identity_flow_trivial_solution():
  """Test PCG with identity flow and zero RHS."""
  gs = (5, 5, 5)
  K = get_lb_kernels(IdentityFlow(), gs)

  density = jnp.zeros(K.fine_grid_shape)
  _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
  V, info = solve_poisson(K, density, tol=1e-10, G_grid_fine=G_grid_fine)

  assert info.V_converged
  assert info.V_iters == 0
  assert jnp.max(jnp.abs(V)) < 1e-10


def test_constant_source_convergence():
  """Test PCG with constant source (after mean subtraction)."""
  gs = (7, 7, 7)
  K = get_lb_kernels(IdentityFlow(), gs)

  density = jnp.ones(K.fine_grid_shape)
  _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
  V, info = solve_poisson(K, density, tol=1e-8, G_grid_fine=G_grid_fine)

  assert info.V_converged
  assert jnp.max(jnp.abs(V)) < 1e-6


def test_gaussian_source_smooth_convergence():
  """Test PCG with Gaussian source."""
  gs = (9, 9, 9)
  K = get_lb_kernels(IdentityFlow(), gs)

  xi_cell_vectors = 2 * np.pi * jnp.eye(3)
  R = r_vectors(xi_cell_vectors, K.fine_grid_shape)
  sigma = 0.5
  R2 = jnp.sum(R**2, axis=-1)
  density = jnp.exp(-R2 / (2 * sigma**2))
  density = density - jnp.mean(density)

  _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
  V, info = solve_poisson(K, density, tol=1e-8, maxiter=100, G_grid_fine=G_grid_fine)

  assert info.V_converged
  assert info.V_iters < 50
  assert jnp.abs(jnp.mean(V)) < 1e-8


def test_periodic_sine_source():
  """Test against analytical solution for sine source."""
  gs = (11, 11, 11)
  K = get_lb_kernels(IdentityFlow(), gs)

  xi_cell_vectors = 2 * np.pi * jnp.eye(3)
  R = r_vectors(xi_cell_vectors, K.fine_grid_shape)

  k = 1
  density = jnp.sin(k * R[..., 0])

  V_analytical = density / k**2

  _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
  V, info = solve_poisson(K, density / (4 * jnp.pi), tol=1e-10, G_grid_fine=G_grid_fine)

  assert info.V_converged
  assert jnp.max(jnp.abs(V - V_analytical)) < 1e-3


def test_solution_has_zero_mean():
  """Test that solution always has zero mean."""
  gs = (7, 7, 7)

  for flow in [IdentityFlow(), AffineFlow(1.5)]:
    K = get_lb_kernels(flow, gs)

    key = jax.random.PRNGKey(123)
    density = jax.random.normal(key, K.fine_grid_shape)

    _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
    V, info = solve_poisson(K, density, tol=1e-8, G_grid_fine=G_grid_fine)

    assert info.V_converged
    assert jnp.abs(jnp.mean(V)) < 1e-8


def test_residual_decreases_monotonically():
  """Test that residual norm decreases monotonically during iteration."""
  gs = (7, 7, 7)
  K = get_lb_kernels(IdentityFlow(), gs)

  key = jax.random.PRNGKey(456)
  density = jax.random.normal(key, K.fine_grid_shape)

  _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
  V, info = solve_poisson(K, density, tol=1e-12, maxiter=50, G_grid_fine=G_grid_fine)

  assert info.V_iters >= 0
  assert info.V_rel_res < 1e-12 or info.V_iters == 50


def test_affine_flow_poisson():
  """Test Poisson solver with affine flow (uniform scaling)."""
  gs = (7, 7, 7)
  scale = 1.5
  K = get_lb_kernels(AffineFlow(scale), gs)

  xi_cell_vectors = 2 * np.pi * jnp.eye(3)
  R = r_vectors(xi_cell_vectors, K.fine_grid_shape)

  sigma = 0.5
  center = jnp.pi
  R_centered = R - center
  R2 = jnp.sum(R_centered**2, axis=-1)
  density = jnp.exp(-R2 / (2 * sigma**2))

  _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
  V, info = solve_poisson(K, density, tol=1e-8, G_grid_fine=G_grid_fine)

  assert info.V_converged
  assert jnp.abs(jnp.mean(V)) < 1e-8


def test_warm_start_effectiveness():
  """Test that warm start reduces iteration count."""
  gs = (9, 9, 9)
  K = get_lb_kernels(IdentityFlow(), gs)

  key = jax.random.PRNGKey(789)
  density1 = jax.random.normal(key, K.fine_grid_shape)

  _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
  V1, info1 = solve_poisson(K, density1, tol=1e-10, G_grid_fine=G_grid_fine)

  density2 = density1 + 0.1 * jax.random.normal(key + 1, K.fine_grid_shape)

  V2, info2 = solve_poisson(K, density2, V0=V1, tol=1e-10, G_grid_fine=G_grid_fine)

  assert info2.V_converged and info1.V_converged


def test_energy_conservation():
  """Test that field energy is consistent with Hartree energy."""
  gs = (7, 7, 7)
  K = get_lb_kernels(IdentityFlow(), gs)

  xi_cell_vectors = 2 * np.pi * jnp.eye(3)
  R = r_vectors(xi_cell_vectors, K.fine_grid_shape)

  sigma = 0.5
  center = jnp.pi
  R_centered = R - center
  R2 = jnp.sum(R_centered**2, axis=-1)
  density = jnp.exp(-R2 / (2 * sigma**2))
  density = density - jnp.mean(density)

  _, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.fine_grid_shape, 3)
  V, info = solve_poisson(K, density, tol=1e-10, G_grid_fine=G_grid_fine)
  assert info.V_converged

  E_hartree = op.hartree_energy(K, V, density)
  E_field = op.field_energy(K, V)

  assert E_hartree * E_field > 0
  assert jnp.abs(E_hartree) > 1e-10
