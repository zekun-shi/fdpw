"""Hartree problem on a warped grid: neutralizing background and exact map gradient.

Known answer. A periodic Gaussian charge in physical space has the exact
periodic Hartree energy (G = 0 excluded, i.e. with a uniform compensating background)

    E_H = (2 pi Q^2 / V) sum_{G != 0} exp(-sigma^2 G^2) / G^2 .

On a strongly warped grid the physical background ("r_uniform") reproduces it; the
xi-uniform background does not. The two agree on the identity map.

Gradient. The orbitals are |J|^{-1/2} u(xi), so rho J = sum |u|^2 is fixed when the
map changes. The Gygi form then has zero map gradient; the envelope form
(op.hartree_envelope) matches a finite difference of the true E_H.

The map is an analytic torus diffeomorphism of the 2 pi cube,
    r_i = x_i + a sin(x_i) + b sin(x_{i+1}),
whose |J| varies by a factor of about 4.6 at (a, b) = (0.25, 0.08).
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fdpw
from fdpw import operators as op
from fdpw.grids import build_fft_grids
from fdpw.laplace_beltrami import get_lb_kernels
from fdpw.poisson import (
  get_hartree_background,
  neutralized_source,
  set_hartree_background,
  solve_poisson,
)

N = 16
SIGMA = 0.7
Q = 1.0
R0 = np.array([0.4, -0.9, 1.3])
VOL = (2 * np.pi) ** 3


class WarpFlow:
  """r = x + a sin(x) + b sin(roll(x, -1)): periodic on the 2 pi cube, a diffeo for small a, b."""

  def __init__(self, a, b):
    self.a = a
    self.b = b

  def forward(self, x):
    return x + self.a * jnp.sin(x) + self.b * jnp.sin(jnp.roll(x, -1, axis=-1))

  def forward_logdet(self, x):
    jac = jax.jacfwd(self.forward)(x)
    return jnp.linalg.slogdet(jac)[1]


@pytest.fixture(autouse=True)
def _restore_background():
  saved = get_hartree_background()
  yield
  set_hartree_background(saved)


def _kernels(a, b):
  return get_lb_kernels(WarpFlow(a, b), (N, N, N))


def _grids(K):
  _, Gf = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, 3)
  return Gf


def _gaussian_on(K):
  """Periodic Gaussian (27 images) evaluated at the mapped density-grid points."""
  R = np.asarray(K.R)
  rho = np.zeros(R.shape[:-1])
  norm = Q / (2 * np.pi * SIGMA**2) ** 1.5
  for shift in itertools.product((-1, 0, 1), repeat=3):
    d = R - R0 - 2 * np.pi * np.asarray(shift)
    rho += norm * np.exp(-np.sum(d * d, axis=-1) / (2 * SIGMA**2))
  return jnp.asarray(rho)


def _exact_eh():
  n = np.arange(-9, 10)
  G = np.stack(np.meshgrid(n, n, n, indexing="ij"), -1).reshape(-1, 3).astype(float)
  G2 = np.sum(G * G, axis=-1)
  G2 = G2[G2 > 0]
  return 2 * np.pi * Q**2 / VOL * np.sum(np.exp(-SIGMA**2 * G2) / G2)


def _fdpw_eh(K, rho, mode):
  set_hartree_background(mode)
  V, info = solve_poisson(K, rho, tol=1e-12, maxiter=4000, G_grid_fine=_grids(K))
  assert bool(info.V_converged), f"PCG did not converge: rel_res={float(info.V_rel_res):.2e}"
  return float(op.hartree_energy(K, V, rho)), V


def test_set_background_rejects_unknown():
  with pytest.raises(ValueError):
    set_hartree_background("uniform")


def test_neutralized_source_sums_to_zero():
  K = _kernels(0.25, 0.08)
  rho = _gaussian_on(K)
  J = jnp.exp(K.m) * K.s
  for mode in ("r_uniform", "xi_uniform"):
    set_hartree_background(mode)
    src = neutralized_source(J, rho)
    assert abs(float(jnp.sum(src))) < 1e-10 * float(jnp.sum(jnp.abs(src)))


def test_warped_map_is_strongly_warped_and_normalized():
  K = _kernels(0.25, 0.08)
  J = np.asarray(jnp.exp(K.m) * K.s)
  assert J.max() / J.min() >= 3.0
  dxi = VOL / J.size
  np.testing.assert_allclose(J.sum() * dxi, VOL, rtol=1e-10)
  rho = _gaussian_on(K)
  np.testing.assert_allclose(float(jnp.sum(rho * J) * dxi), Q, rtol=1e-9)


def test_r_uniform_background_matches_exact_periodic_energy():
  K = _kernels(0.25, 0.08)
  rho = _gaussian_on(K)
  exact = _exact_eh()
  e_phys, _ = _fdpw_eh(K, rho, "r_uniform")
  e_xi, _ = _fdpw_eh(K, rho, "xi_uniform")
  err_phys = abs(e_phys - exact)
  err_xi = abs(e_xi - exact)
  print(f"exact={exact:.12f} r_uniform={e_phys:.12f} (err {err_phys:.2e}) "
        f"xi_uniform={e_xi:.12f} (err {err_xi:.2e})")
  assert err_phys < 1e-7
  assert err_xi > 10 * max(err_phys, 1e-7)


def test_identity_map_backgrounds_agree():
  K = _kernels(0.0, 0.0)
  rho = _gaussian_on(K)
  e_phys, _ = _fdpw_eh(K, rho, "r_uniform")
  e_xi, _ = _fdpw_eh(K, rho, "xi_uniform")
  assert abs(e_phys - e_xi) < 1e-12
  assert abs(e_phys - _exact_eh()) < 1e-7


def test_energy_independent_of_potential_constant():
  K = _kernels(0.25, 0.08)
  rho = _gaussian_on(K)
  set_hartree_background("r_uniform")
  _, V = _fdpw_eh(K, rho, "r_uniform")
  e0 = float(op.hartree_energy(K, V, rho))
  e1 = float(op.hartree_energy(K, V + 3.7, rho))
  assert abs(e1 - e0) < 1e-10 * abs(e0)


def test_envelope_equals_energy_at_solution_and_bounds_it_elsewhere():
  K = _kernels(0.25, 0.08)
  rho = _gaussian_on(K)
  Gf = _grids(K)
  for mode in ("r_uniform", "xi_uniform"):
    e, V = _fdpw_eh(K, rho, mode)
    env = float(op.hartree_envelope(K, V, rho, G_grid_fine=Gf))
    assert abs(env - e) < 1e-9 * abs(e), (mode, env, e)
    bump = 0.05 * jnp.cos(K.R[..., 0])
    assert float(op.hartree_envelope(K, V + bump, rho, G_grid_fine=Gf)) < env


def _fixed_weighted_density(K):
  """rho with rho J = S fixed (independent of the map), S a smooth positive field."""
  shape = K.grid_shape_fine
  axes = [np.arange(n) * 2 * np.pi / n for n in shape]
  x, y, z = np.meshgrid(*axes, indexing="ij")
  S = 1.0 + 0.6 * np.cos(x) * np.cos(y) + 0.3 * np.sin(2 * z + x)
  S = S / (S.sum() * VOL / S.size) * 2.0
  J = jnp.exp(K.m) * K.s
  return jnp.asarray(S) / J


def _true_eh(a, b, mode):
  K = _kernels(a, b)
  rho = _fixed_weighted_density(K)
  e, _ = _fdpw_eh(K, rho, mode)
  return e


@pytest.mark.parametrize("mode", ["r_uniform", "xi_uniform"])
def test_envelope_map_gradient_matches_finite_difference(mode):
  a0, b = 0.2, 0.06
  set_hartree_background(mode)

  def objective(a, grad_mode):
    K = _kernels(a, b)
    rho = _fixed_weighted_density(K)
    return op.hartree_for_gradient(
      K, rho, None, mode=grad_mode, n_iter=None, tol=1e-12, maxiter=4000,
      G_grid_fine=_grids(K),
    )[0]

  g_env = float(jax.grad(lambda a: objective(a, "envelope"))(a0))
  g_gygi = float(jax.grad(lambda a: objective(a, "gygi"))(a0))
  fds = []
  for h in (1e-2, 3e-3, 1e-3, 3e-4):
    fds.append((_true_eh(a0 + h, b, mode) - _true_eh(a0 - h, b, mode)) / (2 * h))
  print(f"{mode}: envelope {g_env:.10f} gygi {g_gygi:.3e} fd {['%.10f' % f for f in fds]}")
  assert abs(fds[-1] - fds[-2]) < 1e-5 * abs(fds[-1])
  assert abs(g_env - fds[-1]) < 1e-4 * abs(fds[-1])
  if mode == "xi_uniform":
    assert abs(g_gygi) < 1e-10
  assert abs(fds[-1]) > 1e-3
