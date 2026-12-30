"""Unit tests for the host-side L-BFGS outer driver.

Runs on CPU in a second:  JAX_PLATFORMS=cpu python -m pytest tests/test_outer_bfgs.py
"""

from __future__ import annotations

import numpy as np
import pytest

from fdpw.outer_bfgs import OuterBfgsConfig, run_outer_bfgs


def _quadratic(n=6, cond=50.0, seed=0):
  rng = np.random.default_rng(seed)
  Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
  lam = np.geomspace(1.0, cond, n)
  A = Q @ np.diag(lam) @ Q.T
  b = rng.normal(size=n)
  x_star = np.linalg.solve(A, b)
  F_star = -0.5 * b @ x_star

  def obj(x, noise=0.0):
    x = np.asarray(x, dtype=np.float64)
    F = 0.5 * x @ A @ x - b @ x + noise
    g = A @ x - b
    return F, g, {"E_scf": F}

  return obj, x_star, F_star


def test_quadratic_converges_monotone():
  obj, x_star, F_star = _quadratic()
  cfg = OuterBfgsConfig(memory=10, max_step=0.5, grad_tol=1e-6, energy_tol=1e-10, n_outer=200,
                        noise_tol=0.0)
  res = run_outer_bfgs(np.zeros(6), lambda x: obj(x), cfg, log=lambda *a, **k: None)
  E = np.asarray(res.history["E"])
  assert np.all(np.diff(E) <= 1e-12), "accepted energies must be non-increasing"
  assert res.stop_reason == "converged"
  assert abs(res.energy - F_star) < 1e-8
  assert np.linalg.norm(np.asarray(res.theta) - x_star) < 1e-4
  n_acc = len(E) - 1
  assert res.n_objective_evals <= 2 * n_acc + 2


def test_trust_cap_is_respected():
  obj, x_star, _ = _quadratic(cond=1000.0)
  cap = 0.05
  cfg = OuterBfgsConfig(max_step=cap, grad_tol=1e-8, energy_tol=1e-12, n_outer=30, noise_tol=0.0)
  xs = []

  def on_accept(theta, F, g, info):
    xs.append(np.asarray(theta, dtype=np.float64).copy())

  run_outer_bfgs(np.zeros(6), lambda x: obj(x), cfg, log=lambda *a, **k: None, on_accept=on_accept)
  steps = np.diff(np.stack(xs), axis=0)
  assert np.max(np.abs(steps)) <= cap * (1 + 1e-12)


def test_pytree_params_and_noise_tolerance():
  """Pytree theta, noisy objective: accepted energies are monotone up to the noise level
  and the loop stops (converged or stalled) instead of running to the cap."""
  import jax.numpy as jnp

  obj, x_star, F_star = _quadratic(n=4, cond=10.0, seed=3)
  rng = np.random.default_rng(1)
  noise = 1e-7

  def tree_obj(theta):
    x = np.concatenate([np.asarray(theta["a"]).reshape(-1), np.asarray(theta["b"]).reshape(-1)])
    F, g, info = obj(x, noise=noise * rng.normal())
    g_tree = {"a": jnp.asarray(g[:2].reshape(1, 2)), "b": jnp.asarray(g[2:])}
    return F, g_tree, info

  theta0 = {"a": jnp.zeros((1, 2)), "b": jnp.zeros((2,))}
  cfg = OuterBfgsConfig(max_step=0.5, grad_tol=1e-4, energy_tol=1e-6, n_outer=100,
                        noise_tol=10 * noise)
  res = run_outer_bfgs(theta0, tree_obj, cfg, log=lambda *a, **k: None)
  E = np.asarray(res.history["E"])
  assert np.all(np.diff(E) <= 10 * noise + 1e-12)
  assert res.stop_reason in ("converged", "line_search_stalled_twice")
  assert abs(res.energy - F_star) < 1e-4
  assert res.theta["a"].shape == (1, 2)
  summary = res.summary_dict()
  assert summary["stop_step"] == res.stop_step and "E" in summary


def test_line_search_stall_resets_and_stops():
  """An objective that never decreases: one stall resets and shrinks the trust radius,
  the second stall stops the loop (max_stalls=1 reproduces the original behaviour)."""
  calls = {"n": 0}

  def bad_obj(x):
    calls["n"] += 1
    x = np.asarray(x)
    return 1.0 + (0.0 if calls["n"] == 1 else 1.0), -np.ones_like(x), {}

  cfg = OuterBfgsConfig(max_step=0.1, max_backtracks=2, n_outer=10, noise_tol=0.0,
                        max_stalls=1, trust_shrink=0.5)
  res = run_outer_bfgs(np.zeros(3), bad_obj, cfg, log=lambda *a, **k: None)
  assert res.stop_reason == "line_search_stalled_twice"
  assert res.stop_step == 2
  assert res.history["trust"][-1] == pytest.approx(0.05)
  assert res.energy == 1.0


def test_interpolating_backtrack_finds_a_tiny_step():
  """Along a direction whose optimal step
  is ~4e-3 of the trust radius, pure halving with 4 backtracks gives up while the
  safeguarded interpolation accepts. Sharp 1-D valley: F(x) = -a.x + 0.5 x.B x with a
  huge curvature along the steepest-descent direction."""
  n = 5
  rng = np.random.default_rng(7)
  Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
  B = Q @ np.diag(np.geomspace(1.0, 1e5, n)) @ Q.T
  a = rng.normal(size=n)

  def obj(x):
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x @ B @ x - a @ x, B @ x - a, {}

  common = dict(max_step=0.5, n_outer=1, noise_tol=0.0, memory=10)
  res_halve = run_outer_bfgs(np.zeros(n), obj, OuterBfgsConfig(
    max_backtracks=4, interpolate=False, **common), log=lambda *a_, **k: None)
  res_interp = run_outer_bfgs(np.zeros(n), obj, OuterBfgsConfig(
    max_backtracks=8, interpolate=True, **common), log=lambda *a_, **k: None)
  F0 = float(obj(np.zeros(n))[0])
  assert res_halve.history["alpha"][-1] in (None, 0.0)
  assert res_halve.energy == pytest.approx(F0)
  assert res_interp.energy < F0
  assert res_interp.history["alpha"][-1] < 0.1
