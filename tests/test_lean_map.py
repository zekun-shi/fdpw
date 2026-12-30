"""fdpw.lean: fields of the layered map and their reverse derivative against automatic differentiation.

  JAX_PLATFORMS=cpu python -m pytest tests/test_lean_map.py -x -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fdpw
from fdpw import lean

CELLS = {"fcc": 4.1 * (np.ones((3, 3)) - np.eye(3)), "general": np.array([[5.0, 0.8, 0.1], [0.8, 4.0, -0.5], [0.1, -0.5, 6.0]])}


def _setting(cell, size=0.0012, points=20):
  rng = np.random.default_rng(0)
  g = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
  N = g[(g @ [100, 10, 1] > 0) & (np.sum(g * g, axis=1) < 6)]
  V = rng.normal(size=(7, len(N))) + 1j * rng.normal(size=(7, len(N)))
  M = {k: jnp.asarray(v) for k, v in lean.star_arrays(N, V, CELLS[cell]).items()}
  return rng, M, jnp.asarray(size * rng.normal(size=(3, 7))), jnp.asarray(rng.uniform(-np.pi, np.pi, (points, 3)))


@pytest.mark.parametrize("cell", CELLS)
def test_fields_are_those_of_the_positions(cell):
  _, M, theta, x = _setting(cell)
  jac = jax.jacfwd(lambda p: lean.map_positions(theta, M, p[None])[0])
  J = np.asarray(jax.vmap(jac)(x))
  assert 0.2 < np.linalg.svd(J @ np.linalg.inv(CELLS[cell] / (2 * np.pi)), compute_uv=False).min() < 0.6
  g, ap, ld, r, _ = lean.map_fields(theta, M, x)
  a, b = np.asarray(lean.SYM).T
  np.testing.assert_allclose(np.asarray(g).T, np.linalg.inv(np.swapaxes(J, 1, 2) @ J)[:, a, b], rtol=1e-11, atol=1e-12)
  np.testing.assert_allclose(np.asarray(ld), np.linalg.slogdet(J)[1], atol=1e-12)
  slope = jax.vmap(jax.jacfwd(lambda p: 0.5 * jnp.linalg.slogdet(jac(p))[1]))(x)
  np.testing.assert_allclose(np.asarray(ap).T, np.asarray(slope), atol=1e-11)
  np.testing.assert_allclose(np.asarray(r), np.asarray(lean.map_positions(theta, M, x)), rtol=1e-14, atol=1e-13)
  C, (X, _, end) = CELLS[cell] / (2 * np.pi), lean.deformation(theta, M, x)
  np.testing.assert_allclose(np.asarray(M["out"] @ end).T, np.asarray(r), rtol=1e-14, atol=1e-13)
  np.testing.assert_allclose(np.einsum("ai,ijp,jb->pab", np.asarray(M["out"]), np.asarray(X), np.asarray(M["in"])), J, atol=1e-12)
  np.testing.assert_allclose(np.asarray(lean.sigma_min(X)), np.linalg.svd(J @ np.linalg.inv(C), compute_uv=False).min(axis=1), atol=1e-12)
  new = theta + 1e-7
  move = np.asarray(lean.map_positions(new, M, x) - lean.map_positions(theta, M, x))
  np.testing.assert_allclose(np.asarray(lean.displacement(theta, new, M, x)).T, np.linalg.solve(J, move[..., None])[..., 0], atol=1e-15)


@pytest.mark.parametrize("cell", CELLS)
def test_reverse_derivative(cell):
  rng, M, theta, x = _setting(cell)
  fields, back = jax.vjp(lambda t: lean.map_fields(t, M, x)[:4], theta)
  s = lean.map_fields(theta, M, x)[4]
  g, ap, ld, r = [jnp.asarray(rng.normal(size=a.shape)) for a in fields]
  close = lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12 * float(jnp.max(jnp.abs(b))))
  close(lean.map_pull(theta, M, s, g, ap, ld, r), back((g, ap, ld, r))[0])
  close(lean.map_pull(theta, M, s, g, ap, ld), back((g, ap, ld, 0.0 * r))[0])
  close(lean.map_positions_pull(theta, M, lean.map_points(theta, M, x)[1], r), back((0.0 * g, 0.0 * ap, 0.0 * ld, r))[0])


def test_other_cells_are_refused():
  with pytest.raises(ValueError, match="symmetric"):
    lean.star_arrays(np.eye(3), np.ones((1, 3)), np.array([[5.0, 0.3, 0.1], [-2.0, 4.0, 0.0], [0.5, 0.2, 6.0]]))


@pytest.mark.parametrize("cell", CELLS)
def test_no_parameters_is_the_undistorted_cell(cell):
  _, M, theta, x = _setting(cell, size=0.0)
  g, ap, ld, r, _ = lean.map_fields(theta, M, x)
  A = CELLS[cell] / (2 * np.pi)
  want = np.linalg.inv(A.T @ A)
  np.testing.assert_allclose(np.asarray(g), np.broadcast_to([[want[i, j]] for i, j in lean.SYM], g.shape), atol=1e-13)
  np.testing.assert_allclose(np.asarray(r), np.asarray(x) @ A.T, atol=1e-13)
  np.testing.assert_allclose(np.asarray(ld), np.log(abs(np.linalg.det(A))), atol=1e-13)
  assert float(jnp.max(jnp.abs(ap))) == 0.0
