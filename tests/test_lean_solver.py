"""fdpw.lean_solver, lean_opt, lean_atoms, lean_map and lean_baselines on small grids of diamond and c-BN.

  JAX_PLATFORMS=cpu python -m pytest tests/test_lean_solver.py -x -q
"""

from functools import lru_cache
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fdpw
from fdpw import lean, lean_opt
from fdpw.crystal import read_xyz_crystal
from fdpw.lean_atoms import AtomObjective
from fdpw.lean_baselines import analytical_map, anc_potential
from fdpw.lean_map import MapObjective
from fdpw.lean_solver import Problem
from fdpw.star_basis import _build_invariant_star_basis, resolve_space_group_ops

LAYERS = 2


@lru_cache
def _problem(name="diamond", n=8):
  c = read_xyz_crystal(name)
  A, pos, Z = (np.asarray(x, dtype=np.float64) for x in (c.cell_vectors, c.positions, c.charges))
  ops = resolve_space_group_ops(A, pos, Z, ops="layout")
  basis = _build_invariant_star_basis(A, ops[0], ops[1], 6.0)[:2]
  return Problem(c, n, kpts=np.zeros((1, 3)), weights=np.ones(1), basis=basis, ops=ops), basis


def _map(q, basis, low):
  """Parameters of a random map whose smallest singular value is about `low`."""
  z, scale = np.random.default_rng(1).normal(size=(LAYERS, basis[1].shape[0])), 1e-3
  limit = lean_opt.Limit(q, LAYERS, 0.03)
  while limit((scale * z).reshape(-1)).low > low:
    scale *= 1.1
  return (scale * z).reshape(-1)


def test_take():
  x = np.random.default_rng(0).normal(size=(3, 4, 5))
  for axis in (0, 1, 2, -1, -2):
    for i in (np.array([2, 0, 2]), np.array([[0, 1], [2, 2]])):
      np.testing.assert_array_equal(np.asarray(lean.take(x, i, axis)), np.take(x, i, axis))


@pytest.mark.parametrize("M", [12, 9])
def test_band_grid(M):
  g, n = lean.BandGrid(M, 4), 4
  f = np.random.default_rng(0).normal(size=(2, M, M, M))
  b, h = np.asarray(g.to_band(jnp.asarray(f))), np.fft.rfftn(f, axes=(1, 2, 3)) / M ** 3
  full = np.zeros_like(h)
  for i in range(1 - n, n):
    for j in range(1 - n, n):
      np.testing.assert_allclose(b[:, i, j], h[:, i, j, :n], atol=1e-15)
      full[:, i, j, :n] = h[:, i, j, :n]
  np.testing.assert_array_equal(np.asarray(g.pad(jnp.asarray(b))) != 0.0, full != 0.0)
  np.testing.assert_allclose(np.asarray(g.pad(jnp.asarray(b))), full, atol=1e-15)
  np.testing.assert_allclose(np.asarray(g.from_band(jnp.asarray(b))), np.fft.irfftn(full * M ** 3, s=(M,) * 3, axes=(1, 2, 3)), atol=1e-13)


@pytest.mark.parametrize("name,real", [("diamond", True), ("cbn", False)])
def test_stars_at_points(name, real):
  q, rng = _problem(name)[0], np.random.default_rng(0)
  st = q.stars
  z = np.asarray(st.average(q.bm.to_band(jnp.asarray(rng.normal(size=(q.m,) * 3)))))
  assert st.real == real and np.any(z.imag != 0.0) != real
  x, a = rng.uniform(-np.pi, np.pi, (500, 3)), rng.normal(size=500)
  b, k = np.asarray(st.expand(jnp.asarray(z))), lean.signed(2 * st.n - 1)
  e = [np.exp(1j * np.outer(x[:, i], k)) for i in range(3)]
  wave = lambda d: e[0][:, d[..., 0]] * e[1][:, d[..., 1]] * e[2][:, d[..., 2]]
  half = np.where(np.arange(st.n) > 0, 2.0, 1.0)
  f = np.asarray(jax.jit(type(st).evaluate)(st, x, z))
  np.testing.assert_allclose(f, np.einsum("pi,pj,pk,ijk,k->p", e[0], e[1], e[2][:, :st.n], b, half).real, rtol=0, atol=1e-10)
  y = np.asarray(jax.jit(type(st).analyse)(st, x, a))
  np.testing.assert_allclose(y, np.einsum("p,psg,sg->s", a, np.conj(wave(st.images)), st.phase) / st.n_ops, rtol=0, atol=1e-10)
  np.testing.assert_allclose(np.sum(st.mult * np.real(np.conj(y) * z)), a @ f, rtol=1e-11)
  np.testing.assert_allclose(np.asarray(st.average(jnp.asarray(b))), z, atol=1e-13)


@pytest.mark.parametrize("M,grid", [(45, 60), (125, 160), (48, 72)])
def test_nonuniform_fft_of_grid_points(M, grid):
  """Points of another grid: many of them lie on a grid point of the FFT, up to rounding."""
  n, sp, rng = 6, lean.Spread(12, 2.30), np.random.default_rng(0)
  x = 2.0 * np.pi * rng.integers(0, grid, (2000, 3)) / grid
  x, a, k = x - 2.0 * np.pi * np.floor(x / (2.0 * np.pi) + 0.5), rng.normal(size=2000), lean.signed(2 * n - 1)
  e = [np.exp(-1j * np.outer(x[:, i], k)) for i in range(3)]
  want = np.einsum("p,pi,pj,pk->ijk", a, e[0], e[1], e[2][:, :n], optimize=True)
  c = np.asarray(jax.jit(lambda x, a: lean.point_sum(x, a, n, M, sp))(x, a))
  np.testing.assert_allclose(c, want, rtol=0, atol=1e-11 * np.sum(np.abs(a)))
  assert not np.any(lean.point_sum(x[:9], 0.0 * a[:9], n, M, sp)) and not np.any(np.isfinite(lean.point_sum(x[:9], np.nan * a[:9], n, M, sp)))
  f = jax.jit(lambda x, c: lean.table_value_grad(lean.build_table(c, (k, k, k[:n]), M, sp), M, sp, x)[0])(x, c)
  half = np.where(np.arange(n) > 0, 2.0, 1.0)
  np.testing.assert_allclose(f, np.einsum("pi,pj,pk,ijk,k->p", e[0], e[1], e[2][:, :n], want, half, optimize=True).real, rtol=0, atol=1e-11 * np.sum(np.abs(want)))


def test_movable_nuclei_are_refused():
  """c-BN with one atom displaced along the bond, a line of its site symmetry."""
  c = read_xyz_crystal("cbn")
  A, pos, Z = (np.array(x, dtype=np.float64) for x in (c.cell_vectors, c.positions, c.charges))
  pos[1] += 0.02 * (pos[1] - pos[0])
  ops = resolve_space_group_ops(A, pos, Z, ops="layout")
  basis = _build_invariant_star_basis(A, ops[0], ops[1], 6.0)[:2]
  with pytest.raises(ValueError, match="nuclei"):
    Problem(SimpleNamespace(cell_vectors=A, positions=pos, charges=Z), 8, kpts=np.zeros((1, 3)), weights=np.ones(1), basis=basis, ops=ops)


def test_limit_and_its_derivative():
  q, basis = _problem()
  z = _map(q, basis, 0.3)
  r = lean_opt.Limit(q, LAYERS, 0.35, points=8)(z)
  x = jnp.asarray(q.orb.xi())
  X = lambda z: lean.deformation(jnp.asarray(z.reshape(LAYERS, -1)), q.S["M"], x)[0]
  np.testing.assert_allclose(r.low, float(jnp.min(lean.sigma_min(X(z)))), atol=1e-12)
  assert r.low < 0.35 and r.c.size > 0
  length = lambda z: np.linalg.norm(np.einsum("abm,mb->ma", np.asarray(X(z))[:, :, r.key], r.u), axis=1)
  np.testing.assert_allclose(length(z), r.c + 0.35, atol=1e-12)
  d = np.random.default_rng(2).normal(size=z.size)
  np.testing.assert_allclose((length(z + 1e-6 * d) - length(z - 1e-6 * d)) / 2e-6, r.A @ d, rtol=1e-6)
  low = lean_opt.Limit(q, LAYERS, 0.35)
  z1, r1 = low.restore(z, np.eye(z.size))
  assert r1.low >= 0.35 and np.linalg.norm(z1 - z) < 0.5 * np.linalg.norm(z)


def test_lowest():
  rng = np.random.default_rng(0)
  t = rng.uniform(1.0, 2.0, 5000).astype(np.float32)
  at = rng.choice(1024, 12, replace=False) + 1024 * rng.integers(0, 4, 12)
  t[at] = np.linspace(0.0, 0.5, 12)
  np.testing.assert_array_equal(np.asarray(lean_opt._lowest(jnp.asarray(t), 12)), at)


def test_multipliers():
  rng = np.random.default_rng(0)
  for _ in range(50):
    A = rng.normal(size=(8, 5))
    M, b = A @ A.T, A @ rng.normal(size=5) - rng.uniform(0.0, 1.0, 8)
    m = lean_opt._multipliers(M, b)
    s = M @ m - b
    assert m.min() >= 0.0 and s.min() > -1e-7 and abs(m @ s) < 1e-7
  assert lean_opt._multipliers(np.array([[1.0, -1.0], [-1.0, 1.0]]), np.ones(2)) is None


def test_curvature_model_and_step():
  rng, n = np.random.default_rng(0), 7
  H = rng.normal(size=(n, n))
  H, W = H @ H.T + np.eye(n), np.diag(rng.uniform(0.5, 2.0, n))
  GW, pairs = (np.eye(n), W), [(s, H @ s) for s in rng.normal(size=(5, n))]
  model, late = [lean_opt._Model(np.eye(n), 1e-3, 3) for _ in range(2)]
  model.base(GW)
  for s, y in pairs:
    model.add(s, y)
    np.testing.assert_allclose(model.B @ s, y, atol=1e-10)
  late.pairs.extend(pairs[-3:])
  late.base(GW)
  np.testing.assert_allclose(model.B, late.B, atol=1e-10)
  g, A, c = rng.normal(size=n), rng.normal(size=(3, n)), np.array([0.1, 0.0, 2.0])
  d, m, root, t = lean_opt._step(g, model, c, A, 1e3)
  assert t == 0.0 and m.min() >= 0.0 and (c + A @ d).min() > -1e-9
  np.testing.assert_allclose(g + model.B @ d, A.T @ m, atol=1e-8)
  np.testing.assert_allclose(root @ root.T @ model.B, np.eye(n), atol=1e-8)
  d, m, root, t = lean_opt._step(g, model, c, A, 0.05)
  assert t > 0.0 and 0.7 * 0.05 < np.sqrt(d @ model.W @ d) < 1.4 * 0.05
  np.testing.assert_allclose(g + (model.B + t * model.W) @ d, A.T @ m, atol=1e-8)


def test_free_atoms():
  """The derivative of S by differences, and a few steps that lower it within the limit."""
  q, basis = _problem()
  z, d = _map(q, basis, 0.3), np.random.default_rng(5).normal(size=LAYERS * basis[1].shape[0])
  obj = AtomObjective(q, (LAYERS, basis[1].shape[0]), steps=40)
  S, g, _ = obj.trial(z, None)
  h = 1e-2 * np.linalg.norm(z) / np.linalg.norm(d)
  np.testing.assert_allclose((obj.trial(z + h * d, None)[0] - obj.trial(z - h * d, None)[0]) / (2 * h), g @ d, rtol=5e-3)
  limit = lean_opt.Limit(q, LAYERS, 0.2)
  z, S, hist, _ = lean_opt.minimize(AtomObjective(q, obj.shape), limit, 0.0 * z, steps=12, radius=1.0, slack=0.002)
  assert S < 0.5 * hist[0] and limit(z).low >= 0.2 - 1e-9


@pytest.mark.parametrize("name", ["diamond", "cbn"])
def test_derivative_of_the_energy(name):
  q, basis = _problem(name)
  z, rng = _map(q, basis, 0.4), np.random.default_rng(4)
  obj = MapObjective(q, layers=LAYERS, final=(1e-11, 1e-9), steps=40, rtol=1e-3)
  F, g, state = obj.trial(z, 1e-11)
  obj.accept(state)
  X, zD, V = state["scf"]
  r = q.scf(q.geometry(state["theta"]), zD, X, V, e_nn=obj.e_nn, e_tol=1e-11, rho_tol=1e-9, steps=40, rtol=1e-3)
  np.testing.assert_allclose(r["E"], F, atol=1e-9)
  d = rng.normal(size=z.size)
  h = 3e-4 * np.linalg.norm(z) / np.linalg.norm(d)
  np.testing.assert_allclose((obj.trial(z + h * d, 1e-11)[0] - obj.trial(z - h * d, 1e-11)[0]) / (2 * h), g @ d, rtol=1e-6)


def test_transport_keeps_the_density_in_place():
  """The change of the density and the potential with the map, to first order in the parameters."""
  q, basis = _problem()
  z, d = _map(q, basis, 0.5).reshape(LAYERS, -1), np.random.default_rng(6).normal(size=(LAYERS, basis[1].shape[0]))
  obj = MapObjective(q, layers=LAYERS, final=(1e-10, 1e-8), steps=30, rtol=1e-2)
  _, _, state = obj.trial(z.reshape(-1), 1e-10)
  X, zD, V = state["scf"]
  new = obj.f_transport(q.S["M"], q.st, obj.o, jnp.asarray(z), jnp.asarray(z + 1e-4 * np.abs(z).max() * d), X, zD, V)
  same = obj.f_transport(q.S["M"], q.st, obj.o, jnp.asarray(z), jnp.asarray(z), X, zD, V)
  for a, b in zip(jax.tree.leaves(same), jax.tree.leaves((X, zD, V))):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-13 * float(jnp.max(jnp.abs(b))))
  assert abs(complex(new[1][np.argmin(q.stars.G2)]) - q.ne) < 1e-9
  assert float(jnp.max(jnp.abs(new[1] - zD))) > 1e-6


def test_minimize_with_trials_that_fail():
  n, x0 = 3, np.array([0.7, -0.4, 0.2])
  rows = lean_opt.Rows(1.0, np.zeros(0), np.zeros((0, n)), np.zeros(0, int), np.zeros((0, 3)), None)

  class Free:
    n, floor = 3, 0.0
    __call__ = lambda self, z, launched=None: rows
    launch = lambda self, z: None
    restore = lambda self, z, root, slack=0.0, low=None: (z, rows)

  class Bowl:
    """|z - x0|^2, without a solution after a step longer than 0.2."""
    z, failed = np.zeros(n), 0
    noise = lambda self, state: 0.0
    curvature = lambda self, state: (2.0 * np.eye(n), np.eye(n))

    def trial(self, z, e_tol, launched=None):
      far = np.linalg.norm(z - self.z) > 0.2
      self.failed += far
      return (np.nan, np.full(n, np.nan), z) if far else (float(np.sum((z - x0) ** 2)), 2.0 * (z - x0), z)

    def accept(self, z):
      self.z = z

  obj = Bowl()
  z, F, hist, report = lean_opt.minimize(obj, Free(), np.zeros(n), steps=40, radius=1.0)
  np.testing.assert_allclose(z, x0, atol=1e-6)
  assert obj.failed > 0 and report["rejected"] >= obj.failed and np.all(np.diff(hist) <= 0.0)
  obj.trial = lambda *a: (np.nan, None, None)
  with pytest.raises(RuntimeError):
    lean_opt.minimize(obj, Free(), np.zeros(n))


def test_grids():
  assert [lean.smooth(n, s) for n, s in ((7, 1), (11, 2), (13, 3), (61, 4), (121, 1))] == [8, 12, 15, 64, 125]
  for n, s in ((0, 1), (-3, 1), (10, 7), (10, 0)):
    with pytest.raises(ValueError):
      lean.smooth(n, s)


def test_analytical_map():
  q, basis = _problem("cbn")
  theta, how = analytical_map(q, basis)
  amplitude, low = how["amplitude"], how["smallest_eigenvalue"]
  s = lean.sigma_min(lean.deformation(jnp.asarray(theta), q.S["M"], jnp.asarray(q.orb.xi()))[0])
  assert low >= 0.05 and amplitude in (6.0, 4.0, 3.0, 2.0, 1.0, 0.5)
  np.testing.assert_allclose(low, float(jnp.min(s)), atol=1e-10)
  M, xi = q.S["M"], 2.0 * np.pi * (-q.pos) @ np.linalg.inv(q.A)
  assert float(jnp.max(lean.map_fields(jnp.asarray(theta), M, jnp.asarray(xi))[2])) < np.log(M["det0"])


def test_anc_potential():
  from scipy.integrate import quad
  from scipy.special import erf

  a, Z = 2.0, 6.0
  norm = lambda b: 4.0 * quad(lambda x: np.exp(2.0 * (-x * erf(a * x) + b * np.exp(-(a * x) ** 2))) * x * x, 0.0, 20.0, epsabs=1e-13)[0] - 1.0
  lo, hi = -1.0, 0.0
  for _ in range(50):
    b = 0.5 * (lo + hi)
    lo, hi = (lo, b) if norm(b) > 0.0 else (b, hi)
  h = lambda x: -x * erf(a * x) + b * np.exp(-(a * x) ** 2)

  def V(x, e=1e-4):
    h1, h2 = (h(x + e) - h(x - e)) / (2.0 * e), (h(x + e) - 2.0 * h(x) + h(x - e)) / e ** 2
    return -0.5 + h1 / x + 0.5 * h2 + 0.5 * h1 ** 2

  for G in (3.0, 20.0):
    f = lambda r: 4.0 * np.pi * r * np.sin(G * r) / G * (Z * Z * V(Z * r) + Z / r)
    want = quad(f, 1e-3, 6.0 / Z, limit=400)[0] - 4.0 * np.pi * Z / G ** 2
    np.testing.assert_allclose(anc_potential(np.array([G * G]), Z, a)[0], want, atol=2e-4)
