"""The fold guard's floor as constraints of the L-BFGS outer solver (fdpw/fold_guard.py FoldFloor)."""

import dataclasses

import numpy as np
import pytest

import fdpw
import jax
import jax.numpy as jnp
from flax import nnx
from jax.flatten_util import ravel_pytree

from fdpw.crystal import make_crystal
from fdpw.fold_guard import (
  _follow,
  FoldFloor,
  FoldGuardConfig,
  cluster_supergradient,
  floor_cuts,
  fold_guard_points,
  fold_metrics_from_jacobians,
  local_matrices,
)
from fdpw.invpot_flow import InvariantPotentialFlow, resolve_space_group_ops
from fdpw.outer_bfgs import OuterBfgsConfig, rows_rank, run_outer_bfgs

CFG = FoldGuardConfig(sigma_floor=0.05, floor_projection=True, floor_window=0.02,
                      floor_max_points=64, floor_margin=1e-6, warm_start_min_scale=0.5)


def _ip(name="diamond", ecut=6.0, N=8):
  c = make_crystal(name, None, 0)
  A = np.asarray(c.cell_vectors)
  flow = InvariantPotentialFlow(event_shape=(3,), cell_vectors=jnp.asarray(A),
                                atom_positions=jnp.asarray(c.positions),
                                atom_charges=jnp.asarray(c.charges, dtype=float), ecut_flow=ecut,
                                ops="layout", trainable=True)
  gd, p, ot = nnx.split(flow, nnx.Param, ...)
  x0, unravel = ravel_pytree(p)
  xi = fold_guard_points((N, N, N), "triple")
  J0 = jnp.asarray(A) / (2.0 * jnp.pi)
  return gd, ot, unravel, np.asarray(x0), xi, J0


def _direction(n, seed=0):
  rng = np.random.default_rng(seed)
  return rng.normal(size=n)


def _floor(gd, ot, unravel, xi, J0, *, one_layer=True, linear=True):
  return FoldFloor(gd, ot, unravel, xi, J0, CFG, one_layer=one_layer, linear_in_scale=linear)


def _scaled_to(fl, d, lam_target):
  """theta = s d with lambda_min(theta) = lam_target (exact for the linear gradient map)."""
  lam1 = float(np.min(fl.metric(d)))
  assert lam1 < 1.0
  return (1.0 - lam_target) / (1.0 - lam1) * d


def test_point_metric_matches_the_guard_aggregate():
  gd, ot, unravel, x0, xi, J0 = _ip()
  fl = _floor(gd, ot, unravel, xi, J0)
  th = _scaled_to(fl, _direction(x0.size), 0.2)
  m = fl.metric(th)
  flow = nnx.merge(gd, unravel(jnp.asarray(th)), ot)
  J = jax.vmap(jax.jacfwd(flow.forward))(jnp.asarray(xi))
  agg = fold_metrics_from_jacobians(J, J0, one_layer=True)
  assert float(np.min(m)) == pytest.approx(float(agg["lam_min"]), abs=1e-12)
  assert float(np.min(m)) == pytest.approx(0.2, abs=1e-10)


def test_rows_are_the_derivatives_of_the_constraints():
  gd, ot, unravel, x0, xi, J0 = _ip()
  fl = _floor(gd, ot, unravel, xi, J0)
  th = _scaled_to(fl, _direction(x0.size, 1), 0.06)
  lin = fl.linearize(th)
  assert lin.c.size >= 1 and np.min(lin.c) == pytest.approx(0.06 - CFG.sigma_floor - CFG.floor_margin,
                                                            abs=1e-9)
  k0 = fl.last_kinds == 0
  idx = fl.last_points[k0]
  pts = jnp.asarray(np.asarray(xi)[idx])
  delta = _direction(x0.size, 2)
  delta /= np.linalg.norm(delta)
  h = 1e-6

  def vals(t):
    M = np.asarray(local_matrices(nnx.merge(gd, unravel(jnp.asarray(t)), ot), pts, J0, one_layer=True))
    return np.array([cluster_supergradient(Mp, np.zeros((3, 3, 1)), symmetric=True)[0] for Mp in M])

  fd = (vals(th + h * delta) - vals(th - h * delta)) / (2 * h)
  np.testing.assert_allclose(lin.A[k0] @ delta, fd, rtol=1e-4, atol=1e-6)


def test_closed_form_and_bisection_retractions():
  gd, ot, unravel, x0, xi, J0 = _ip()
  fl = _floor(gd, ot, unravel, xi, J0)
  bad = _scaled_to(fl, _direction(x0.size, 3), 0.03)
  x, info = fl.retract(bad)
  assert x is not None and 0.5 < info["scale"] < 1.0
  assert float(np.min(fl.metric(x))) == pytest.approx(CFG.sigma_floor + CFG.floor_margin, abs=1e-9)
  ok = _scaled_to(fl, _direction(x0.size, 3), 0.2)
  x, info = fl.retract(ok)
  assert np.array_equal(x, ok) and info["scale"] == 1.0
  fb = _floor(gd, ot, unravel, xi, J0, linear=False)
  x, info = fb.retract(bad)
  assert x is not None and CFG.sigma_floor <= float(np.min(fb.metric(x))) < CFG.sigma_floor + 1e-5


def test_projected_lbfgs_reaches_the_floor_optimum_on_a_real_map():
  gd, ot, unravel, x0, xi, J0 = _ip()
  fl = _floor(gd, ot, unravel, xi, J0)
  d = _direction(x0.size, 4)
  target = 3.0 * _scaled_to(fl, d, CFG.sigma_floor)
  start = 0.7 * _scaled_to(fl, d, CFG.sigma_floor) + 0.3 * _scaled_to(fl, _direction(x0.size, 5), 0.3)

  def objective(t):
    t = np.asarray(ravel_pytree(t)[0])
    if float(np.min(fl.metric(t))) < CFG.sigma_floor:
      return float("inf"), None, {}
    r = t - target
    return 0.5 * float(r @ r), unravel(jnp.asarray(r)), {}

  cfg = OuterBfgsConfig(max_step=0.5, n_outer=60, grad_tol=1e-6, energy_tol=1e-10, noise_tol=0.0)
  legacy = run_outer_bfgs(unravel(jnp.asarray(start)), objective, cfg, log=lambda *a: None)
  res = run_outer_bfgs(unravel(jnp.asarray(start)), objective, cfg, floor=fl, log=lambda *a: None)
  x_new = np.asarray(ravel_pytree(res.theta)[0])
  x_old = np.asarray(ravel_pytree(legacy.theta)[0])
  assert float(np.min(fl.metric(x_new))) >= CFG.sigma_floor
  assert res.energy <= legacy.energy + 1e-12
  assert res.stop_reason in ("converged", "constrained_optimum"), res.stop_reason
  assert res.history["pgrad_norm"][-1] < 1e-3 * max(1.0, float(np.linalg.norm(x_new - target)))
  assert float(np.min(fl.metric(x_old))) >= CFG.sigma_floor


def test_fourier_map_rows_and_retraction():
  from fdpw.fourier_flow import FourierFlow
  from fdpw.symmetrized_flow import SymmetrizedFlow

  c = make_crystal("diamond", None, 0)
  A = np.asarray(c.cell_vectors)
  W, tau = resolve_space_group_ops(A, np.asarray(c.positions), np.asarray(c.charges, dtype=float),
                                   ops="layout")
  base = FourierFlow(event_shape=(3,), cell_vectors=jnp.asarray(A), ecut_flow=4.0, trainable=True,
                     coeffs_max=None)
  flow = SymmetrizedFlow(base, A, W, tau)
  gd, p, ot = nnx.split(flow, nnx.Param, ...)
  x0, unravel = ravel_pytree(p)
  xi = fold_guard_points((8, 8, 8), "triple")
  J0 = jnp.asarray(A) / (2.0 * jnp.pi)
  fl = FoldFloor(gd, ot, unravel, xi, J0, CFG, one_layer=False, linear_in_scale=False)
  d = _direction(np.asarray(x0).size, 6) * 0.05
  m1 = float(np.min(fl.metric(d)))
  assert m1 < 1.0
  s_hi = 1.0
  while float(np.min(fl.metric(s_hi * d))) > 0.06:
    s_hi *= 1.5
  th = s_hi * d
  lin = fl.linearize(th)
  k0 = fl.last_kinds == 0
  idx = fl.last_points[k0]
  pts = jnp.asarray(np.asarray(xi)[idx])
  delta = _direction(np.asarray(x0).size, 7)
  delta /= np.linalg.norm(delta)
  h = 1e-6

  def vals(t):
    M = np.asarray(local_matrices(nnx.merge(gd, unravel(jnp.asarray(t)), ot), pts, J0, one_layer=False))
    return np.array([cluster_supergradient(Mp, np.zeros((3, 3, 1)), symmetric=False)[0] for Mp in M])

  fd = (vals(th + h * delta) - vals(th - h * delta)) / (2 * h)
  np.testing.assert_allclose(lin.A[k0] @ delta, fd, rtol=1e-4, atol=1e-6)
  bad = 1.3 * th
  if float(np.min(fl.metric(bad))) < CFG.sigma_floor:
    x, info = fl.retract(bad)
    assert x is not None and CFG.sigma_floor <= float(np.min(fl.metric(x))) < CFG.sigma_floor + 1e-5
  np.testing.assert_allclose(fl.rows_at(th, lin.keys), lin.A, rtol=1e-9, atol=1e-12)
  th2 = th + 1e-5 * delta
  fd2 = (vals(th2 + h * delta) - vals(th2 - h * delta)) / (2 * h)
  keys0 = [k for k in lin.keys if k[1] == 0]
  np.testing.assert_allclose(fl.rows_at(th2, keys0) @ delta, fd2, rtol=1e-4, atol=1e-6)
  cfg_n = dataclasses.replace(CFG, floor_retraction="normal")
  fn = FoldFloor(gd, ot, unravel, xi, J0, cfg_n, one_layer=False, linear_in_scale=False)
  s_f = 1.0
  while float(np.min(fl.metric(s_f * th))) > CFG.sigma_floor:
    s_f *= 1.02
  over = s_f * th
  x_n, info_n = fn.retract(over)
  x_s, _ = fl.retract(over)
  assert info_n.get("normal") and float(np.min(fn.metric(x_n))) >= CFG.sigma_floor
  assert np.linalg.norm(x_n - over) < np.linalg.norm(x_s - over)
  xi_s = fold_guard_points((4, 4, 4), "triple")
  fs = FoldFloor(gd, ot, unravel, xi_s, J0, cfg_n, one_layer=False, linear_in_scale=False)
  H0 = fs.strain_metric(th, n_points=100000, eps=1e-3)
  w0 = np.linalg.eigvalsh(H0)
  np.testing.assert_allclose(H0, H0.T, atol=1e-10 * w0[-1])
  assert w0[0] > 0
  B0 = np.linalg.inv(H0) - 1e-3 * np.eye(H0.shape[0])
  X = jax.jit(lambda t: local_matrices(nnx.merge(gd, unravel(t), ot), jnp.asarray(xi_s), J0, one_layer=False))
  Xi = np.linalg.inv(np.asarray(X(jnp.asarray(th))))

  def strain2(v):
    E = np.einsum("pik,pkj->pij", (np.asarray(X(jnp.asarray(th + h * v))) - np.asarray(X(jnp.asarray(th - h * v)))) / (2 * h), Xi)
    return float(np.mean(np.sum((0.5 * (E + np.transpose(E, (0, 2, 1)))) ** 2, axis=(1, 2))))

  d2 = _direction(np.asarray(x0).size, 8)
  np.testing.assert_allclose((delta @ B0 @ delta) / (d2 @ B0 @ d2), strain2(delta) / strain2(d2), rtol=1e-4)


def test_point_selection_keeps_each_basin_and_drops_symmetry_images():
  gd, ot, unravel, x0, xi, J0 = _ip()
  fl = FoldFloor(gd, ot, unravel, xi, J0, FoldGuardConfig(sigma_floor=0.05, floor_window=0.02,
                                                         floor_max_points=8),
                 one_layer=True, linear_in_scale=True, grid_shape=(24, 24, 24))
  m = np.ones((24, 24, 24))
  for p in ((2, 2, 2), (14, 14, 14)):
    m[p] = 0.050
    for dlt in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)):
      q = tuple((np.array(p) + np.array(dlt)) % 24)
      m[q] = 0.051 + 1e-4 * sum(dlt) ** 2 + 1e-5 * dlt[0]
  m[8, 20, 5] = 0.065
  idx = fl.select_points(m.reshape(-1))
  vals = m.reshape(-1)[idx]
  assert 0.065 in vals
  assert idx.size <= 8
  assert set(np.round(vals[:2], 6)) == {0.05, 0.065}


def test_cuts_bound_a_coalesced_pair_at_first_order():
  """Where two eigenvalues coalesce on the floor (the optimizer drives a pair there together) the
  cluster's mean row cannot see the off-diagonal coupling, which lowers lambda_min at FIRST order.
  The cuts z^T S z (exact for an affine S) bound it to the angular resolution."""
  E1 = np.zeros((3, 3)); E1[0, 1] = E1[1, 0] = 1.0
  E2 = np.diag([1.0, 1.0, 0.0])
  dM = np.stack([E1, E2], axis=-1)
  M = np.diag([0.05, 0.05, 0.3])
  cuts = floor_cuts(M, dM, symmetric=True, cap=0.07)
  vals = np.array([c[0] for c in cuts]); rows = np.array([c[1] for c in cuts])
  _, r_mean = cluster_supergradient(M, dM, symmetric=True)
  assert abs(r_mean[0]) < 1e-12
  for t in (1e-3, -1e-3, 2e-2):
    d = np.array([t, 0.0])
    true = float(np.linalg.eigvalsh(M + t * E1)[0])
    pred = float(np.min(vals + rows @ d))
    assert true <= pred + 1e-15
    assert pred - true <= 0.02 * abs(t)
  kinds = [c[2] for c in cuts]
  assert kinds[0] == 0 and kinds.count(1) == 2 and kinds.count(2) >= 2


def test_kelley_cut_excludes_the_failed_trial():
  """A trial that crosses the floor at a point linearize already holds: growth adds a cut along
  the trial's own lowest eigenvector there, which the trial violates (exactly, for a gradient map),
  so the re-solved step excludes it."""
  gd, ot, unravel, x0, xi, J0 = _ip()
  fl = _floor(gd, ot, unravel, xi, J0)
  th = _scaled_to(fl, _direction(x0.size, 1), 0.06)
  trial = 1.05 * th
  m_t = fl.metric(trial)
  assert float(np.min(m_t)) < CFG.sigma_floor
  lin = fl.linearize(th, extra_x=[trial])
  k3 = fl.last_kinds == 3
  assert np.any(k3)
  pred = (lin.c + lin.A @ (trial - th) + fl.target)[k3]
  np.testing.assert_allclose(pred, m_t[fl.last_points[k3]], rtol=0, atol=1e-10)
  assert float(np.min(pred)) < CFG.sigma_floor


def _compressive_theta(flow, A, pos, width=0.6, ngrid=16):
  """Star coefficients whose potential fits periodic Gaussian bumps at the nuclei (the fields sit
  at -tau, the layout frame): a map that compresses around the nuclei like the trained ones."""
  import itertools

  u = np.stack(np.meshgrid(*(np.arange(ngrid) / ngrid,) * 3, indexing="ij"), -1).reshape(-1, 3)
  r = u @ A
  tgt = np.zeros(len(u))
  shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ A
  for R in -np.asarray(pos):
    d = r[:, None, :] - R[None, None, :] - shifts[None]
    tgt += np.exp(-np.sum(d * d, -1) / (2 * width ** 2)).sum(1)
  F = np.asarray(jax.vmap(flow._features_at_point)(jnp.asarray(2 * np.pi * u)))
  th, *_ = np.linalg.lstsq(F, tgt - tgt.mean(), rcond=None)
  return th


@pytest.mark.parametrize("seed,past,start", [(0, 3.0, "zero"), (4, 3.0, "zero"), (5, 5.0, "floor")])
def test_reaches_kkt_where_eigenvalues_coalesce(seed, past, start):
  """Silicon 9 Ha (16 stars), a quadratic objective pulling 3x past the floor along a compressive
  direction: the optimum has coalesced eigenvalues at the binding nuclei.
  The cuts and the Kelley growth reach a KKT point."""
  c = make_crystal("si", None, 0)
  A = np.asarray(c.cell_vectors)
  flow = InvariantPotentialFlow(event_shape=(3,), cell_vectors=jnp.asarray(A),
                                atom_positions=jnp.asarray(c.positions),
                                atom_charges=jnp.asarray(c.charges, dtype=float), ecut_flow=9.0,
                                ops="layout", trainable=True)
  gd, p, ot = nnx.split(flow, nnx.Param, ...)
  x0, unravel = ravel_pytree(p)
  n = int(np.asarray(x0).size)
  xi = fold_guard_points((8, 8, 8), "triple")
  J0 = jnp.asarray(A) / (2.0 * jnp.pi)
  cfg = FoldGuardConfig(sigma_floor=0.05, floor_projection=True, floor_window=0.02,
                        floor_max_points=128, floor_margin=1e-9, warm_start_min_scale=0.5)
  fl = FoldFloor(gd, ot, unravel, xi, J0, cfg, one_layer=True, linear_in_scale=True,
                 grid_shape=(24, 24, 24))
  th0 = _compressive_theta(flow, A, c.positions)
  th_floor = (1.0 - (0.05 + 1e-6)) / (1.0 - float(np.min(fl.metric(th0)))) * th0
  rng = np.random.default_rng(seed)
  tang = rng.normal(size=n)
  tang *= 0.5 * np.abs(th_floor).max() / np.abs(tang).max()
  target = past * th_floor + tang
  W = np.diag(np.linspace(1.0, 30.0, n))

  def objective(t):
    t = np.asarray(ravel_pytree(t)[0])
    if float(np.min(fl.metric(t))) < cfg.sigma_floor:
      return float("inf"), None, {}
    r = t - target
    return 0.5e4 * float(r @ W @ r), unravel(jnp.asarray(1e4 * (W @ r))), {}

  ocfg = OuterBfgsConfig(max_step=0.05, n_outer=80, grad_tol=1e-3, energy_tol=1e-4, noise_tol=1e-8)
  x0 = np.zeros(n) if start == "zero" else th_floor
  res = run_outer_bfgs(unravel(jnp.asarray(x0)), objective, ocfg, floor=fl,
                       log=lambda *a: None)
  x_new = np.asarray(ravel_pytree(res.theta)[0])
  assert res.stop_reason in ("converged", "constrained_optimum"), res.stop_reason
  assert res.stop_pgrad_norm is not None and res.stop_pgrad_norm < 1e-3
  assert float(np.min(fl.metric(x_new))) >= cfg.sigma_floor


def test_growth_keeps_the_rows_binding_at_x():
  """Two trials that cross the floor at many points elsewhere: their Kelley points must not push
  the points binding at x out of the 2K candidate list."""
  gd, ot, unravel, x0, xi, J0 = _ip()
  cfg = FoldGuardConfig(sigma_floor=0.05, floor_projection=True, floor_window=0.02,
                        floor_max_points=8, floor_margin=1e-9, warm_start_min_scale=0.5)
  fl = FoldFloor(gd, ot, unravel, xi, J0, cfg, one_layer=True, linear_in_scale=True)
  th = _scaled_to(fl, _direction(x0.size, 1), cfg.sigma_floor + cfg.floor_margin)
  lin0 = fl.linearize(th)
  act = lin0.c <= 1e-4
  assert np.any(act)
  trials = [th + 3.0 * _scaled_to(fl, _direction(x0.size, k), 0.5) for k in (11, 12)]
  for t in trials:
    assert int(np.sum(fl.metric(t) < cfg.sigma_floor)) >= cfg.floor_max_points
  lin = fl.linearize(th, extra_x=trials)
  for c_i, a_i in zip(lin0.c[act], lin0.A[act]):
    same = (np.max(np.abs(lin.A - a_i[None, :]), axis=1) <= 1e-9 * max(1.0, float(np.max(np.abs(a_i))))) & (
      np.abs(lin.c - c_i) <= 1e-11)
    assert np.any(same)


def _one_point_floor(matrix, dmatrix, cfg):
  """FoldFloor at a single point with a given matrix X(x) and its derivatives."""
  fl = object.__new__(FoldFloor)
  fl.cfg, fl.one_layer, fl.grid_shape = cfg, False, None
  fl._xi_host = np.zeros((1, 3))
  fl.target = cfg.sigma_floor + cfg.floor_margin
  fl.stats = dict(max_rows=0, n_linearize=0, n_retract=0, n_retract_failed=0)
  fl._mats = lambda x, p: np.repeat(matrix(np.asarray(x))[None], len(p), axis=0)
  fl._dmats = lambda x, p: np.repeat(dmatrix(np.asarray(x))[None], len(p), axis=0)
  fl.metric = lambda x: np.array([np.linalg.svd(matrix(np.asarray(x)), compute_uv=False).min()])
  return fl


def test_crossing_directions_stay_two_constraints():
  """Two directions that coalesce at x and separate at the next map keep two independent rows, and
  the step stores no pair of negative curvature."""
  mat = lambda x: np.diag([0.0501 - x[0] + x[2] ** 2, 0.0501 - x[1], 1.0])

  def dmat(x):
    d = np.zeros((3, 3, 3))
    d[0, 0] = [-1.0, 0.0, 2.0 * x[2]]
    d[1, 1] = [0.0, -1.0, 0.0]
    return d

  cfg = FoldGuardConfig(sigma_floor=0.05, floor_projection=True, floor_margin=1e-9, floor_retraction="normal")
  fl = _one_point_floor(mat, dmat, cfg)
  x, g0 = np.zeros(3), np.array([-0.8, -1.0, -0.1])
  lin = fl.linearize(x)
  np.testing.assert_allclose(fl.rows_at(x, lin.keys), lin.A, atol=1e-12)
  keys = [k for k in lin.keys if k[1] == 0] + [k for k in lin.keys if k[1] == 1][-1:]
  new = fl.rows_at(np.array([1e-4, 1e-4, 1e-2]), keys)
  assert rows_rank(fl.rows_at(x, keys)) == 2 and rows_rank(new) == 2
  lines = []
  cfg_o = OuterBfgsConfig(n_outer=1, max_step=0.1, lagrangian_pairs=True, noise_tol=0.0)
  res = run_outer_bfgs(x, lambda v: (float(v @ g0 + 0.5 * v @ v), g0 + v, {}), cfg_o, floor=fl,
                       log=lambda f, *a: lines.append(f % a if a else f))
  assert len(res.history["E"]) == 2 and res.history["memory"][-1] == 0
  assert any("pair skipped" in l for l in lines)


def test_a_strongly_mixed_direction_has_no_successor():
  c = np.sqrt(0.5)
  G = np.diag([1.0, 2.0, 3.0])
  assert _follow(G, np.array([[c], [c], [0.0]])) is None
  np.testing.assert_allclose(np.abs(_follow(G, np.array([[0.9], [np.sqrt(0.19)], [0.0]]))[:, 0]), [1, 0, 0], atol=1e-12)
  Q = np.linalg.svd(np.ones((1, 3)))[2][1:].T
  assert _follow(G, Q) is None
  z = np.array([[0.6], [0.8], [0.0]])
  np.testing.assert_allclose(np.abs(_follow(np.diag([1.0, 1.0, 3.0]), z)), z, atol=1e-12)
  P = _follow(G, np.eye(3)[:, :2])
  np.testing.assert_allclose(P @ P.T, np.diag([1.0, 1.0, 0.0]), atol=1e-12)


def test_strain_metric_refuses_a_nonpositive_eps():
  fl = _one_point_floor(lambda x: np.eye(3), lambda x: np.zeros((3, 3, 3)), CFG)
  for eps in (0.0, -1e-3, float("nan")):
    with pytest.raises(ValueError, match="eps"):
      fl.strain_metric(np.zeros(3), eps=eps)
