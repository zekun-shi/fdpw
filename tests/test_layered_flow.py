"""LayeredPotentialFlow: the uncapped composition of invariant-potential layers. JAX, CPU.

  JAX_PLATFORMS=cpu python -m pytest tests/test_layered_flow.py -q
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
jax = pytest.importorskip("jax")
nnx = pytest.importorskip("flax.nnx")
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

import fdpw
from fdpw import fold_guard as FG
from fdpw.crystal import make_crystal
from fdpw.invpot_flow import (
  InvariantPotentialFlow,
  LayeredPotentialFlow,
  resolve_space_group_ops,
)

ROOT = Path(__file__).resolve().parents[1]


def _one_layer(name="diamond", ecut=6.0, amp=0.02, seed=0):
  c = make_crystal(name, None, 0)
  flow = InvariantPotentialFlow(
    event_shape=(3,), cell_vectors=jnp.asarray(c.cell_vectors), atom_positions=jnp.asarray(c.positions),
    atom_charges=jnp.asarray(c.charges), ecut_flow=ecut, trainable=True, ops="layout")
  flow.coeffs_real.value = amp * jnp.asarray(np.random.default_rng(seed).normal(size=flow.n_star))
  return c, flow


def _points(n=40, seed=1):
  return jnp.asarray(np.random.default_rng(seed).uniform(-np.pi, np.pi, (n, 3)))


@pytest.mark.parametrize("position", [0, 1])
def test_zero_layers_leave_the_trained_map_unchanged(position):
  _, one = _one_layer()
  two = LayeredPotentialFlow.from_one_layer(one, 2, position)
  xi = _points()
  y1, ld1 = one.forward_and_logdet(xi)
  y2, ld2 = two.forward_and_logdet(xi)
  np.testing.assert_allclose(y2, y1, rtol=0, atol=1e-13)
  np.testing.assert_allclose(ld2, ld1, rtol=0, atol=1e-12)
  assert two.n_params == 2 * one.n_star
  assert sum(x.size for x in jax.tree_util.tree_leaves(nnx.split(two, nnx.Param, ...)[1])) == two.n_params


def test_two_layers_are_the_composition_of_the_layers():
  _, a = _one_layer(seed=3)
  _, b = _one_layer(seed=4)
  two = LayeredPotentialFlow.from_one_layer(a, 2)
  two.coeffs_real.value = jnp.stack([a.coeffs_real.value, b.coeffs_real.value])
  xi = _points()
  J0 = np.asarray(a.cell_vectors) / (2 * np.pi)
  mid = jnp.asarray(np.asarray(a.forward(xi)) @ np.linalg.inv(J0))
  np.testing.assert_allclose(two.forward(xi), b.forward(mid), rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["diamond", "sic"])
def test_equivariance_and_logdet(name):
  c, one = _one_layer(name, amp=0.01)
  two = LayeredPotentialFlow.from_one_layer(one, 3)
  two.coeffs_real.value = 0.01 * jnp.asarray(np.random.default_rng(5).normal(size=(3, two.n_star)))
  A = np.asarray(c.cell_vectors)
  W, tau = resolve_space_group_ops(A, np.asarray(c.positions), np.asarray(c.charges), ops="layout")
  u = np.random.default_rng(6).uniform(size=(8, 3))
  f = lambda x: np.asarray(two.forward(jnp.asarray(2 * np.pi * (x - np.round(x))))) @ np.linalg.inv(A)
  g = f(u)
  for Wo, to in zip(np.asarray(W), np.asarray(tau)):
    d = f(u @ Wo + to) - (g @ Wo + to)
    assert np.abs(d - np.round(d)).max() < 1e-12
  xi = _points(6)
  J = jax.vmap(jax.jacfwd(two.forward))(xi)
  np.testing.assert_allclose(np.log(np.abs(np.linalg.det(np.asarray(J)))), two.forward_logdet(xi), atol=1e-11)


def test_the_constructor_starts_at_the_identity():
  c = make_crystal("diamond", None, 0)
  two = LayeredPotentialFlow((3,), jnp.asarray(c.cell_vectors), jnp.asarray(c.positions),
                             jnp.asarray(c.charges), 6.0, n_layers=2, ops="layout")
  xi = _points()
  np.testing.assert_allclose(two.forward(xi), np.asarray(xi) @ (np.asarray(c.cell_vectors) / (2 * np.pi)), atol=1e-13)
  assert not hasattr(two, "theta_raw") and not hasattr(two, "kappa")


def test_only_the_trainable_layered_map_passes_the_class_test():
  _, one = _one_layer()
  two = LayeredPotentialFlow.from_one_layer(one, 2)
  assert FG.is_layered_potential_map(two) and not FG.is_layered_potential_map(one)
  assert not FG.is_one_layer_gradient_map(two) and not FG.is_linear_one_layer_map(two)
  assert not FG.is_linear_fourier_map(two)


def test_the_floor_rows_are_the_derivative_of_the_smallest_stretch():
  """First-order cuts at interior points where the smallest stretch is simple."""
  _, one = _one_layer(amp=0.02)
  two = LayeredPotentialFlow.from_one_layer(one, 2)
  two.coeffs_real.value = 0.02 * jnp.asarray(np.random.default_rng(8).normal(size=(2, two.n_star)))
  gd, p, ot = nnx.split(two, nnx.Param, ...)
  x0, unravel = ravel_pytree(p)
  J0 = np.asarray(two.cell_vectors) / (2 * np.pi)
  pts = _points(5, seed=9)
  mats = lambda x: FG.local_matrices(nnx.merge(gd, unravel(x), ot), pts, J0, one_layer=False)
  M, dM = np.asarray(mats(x0)), np.asarray(jax.jacfwd(mats)(x0))
  v = np.random.default_rng(10).normal(size=x0.size)
  h = 1e-6
  sig = lambda x: np.linalg.svd(np.asarray(mats(jnp.asarray(x))), compute_uv=False)[:, -1]
  fd = (sig(x0 + h * v) - sig(x0 - h * v)) / (2 * h)
  for i in range(len(pts)):
    s, row = FG.cluster_supergradient(M[i], dM[i], symmetric=False)
    assert abs(s - sig(x0)[i]) < 1e-12
    assert abs(row @ v - fd[i]) < 1e-6 * max(1.0, abs(fd[i]))


def test_stack_layers_writes_a_loadable_map(tmp_path):
  import cloudpickle
  _, one = _one_layer()
  gd, p, ot = nnx.split(one, nnx.Param, ...)
  (tmp_path / "a").mkdir()
  with (tmp_path / "a/state.pkl").open("wb") as f:
    cloudpickle.dump({"graphdef": gd, "params": p, "others": ot}, f)
  (tmp_path / "a/config.yaml").write_text("x: 1\n")
  subprocess.run([sys.executable, str(ROOT / "examples/stack_layers.py"), str(tmp_path / "a/state.pkl"),
                  str(tmp_path / "b/state.pkl")], check=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
  with (tmp_path / "b/state.pkl").open("rb") as f:
    st = cloudpickle.load(f)
  two = nnx.merge(st["graphdef"], st["params"], st["others"])
  xi = _points()
  np.testing.assert_allclose(two.forward(xi), one.forward(xi), rtol=0, atol=1e-13)
  assert (tmp_path / "b/config.yaml").read_text() == "x: 1\n"


def test_stack_layers_appends_zero_layers_to_a_layered_map(tmp_path):
  import cloudpickle
  _, a = _one_layer(seed=0)
  _, b = _one_layer(seed=2, amp=0.01)
  two = LayeredPotentialFlow.from_one_layer(a, 2)
  two.coeffs_real.value = two.coeffs_real.value.at[1].set(b.coeffs_real.value)
  gd, p, ot = nnx.split(two, nnx.Param, ...)
  (tmp_path / "a").mkdir()
  with (tmp_path / "a/state.pkl").open("wb") as f:
    cloudpickle.dump({"graphdef": gd, "params": p, "others": ot}, f)
  (tmp_path / "a/config.yaml").write_text("x: 1\n")
  cmd = [sys.executable, str(ROOT / "examples/stack_layers.py"), str(tmp_path / "a/state.pkl")]
  env = {**os.environ, "PYTHONPATH": str(ROOT)}
  subprocess.run([*cmd, str(tmp_path / "b/state.pkl"), "--layers", "4"], check=True, env=env)
  with (tmp_path / "b/state.pkl").open("rb") as f:
    st = cloudpickle.load(f)
  four = nnx.merge(st["graphdef"], st["params"], st["others"])
  assert four.n_layers == 4 and four.n_params == 4 * a.n_star
  np.testing.assert_array_equal(four.coeffs_real.value[:2], two.coeffs_real.value)
  assert not np.any(np.asarray(four.coeffs_real.value[2:]))
  xi = _points()
  y2, ld2 = two.forward_and_logdet(xi)
  y4, ld4 = four.forward_and_logdet(xi)
  np.testing.assert_allclose(y4, y2, rtol=0, atol=1e-13)
  np.testing.assert_allclose(ld4, ld2, rtol=0, atol=1e-12)
  for extra in (["--layers", "2"], ["--layers", "4", "--position", "1"]):
    r = subprocess.run([*cmd, str(tmp_path / "c/state.pkl"), *extra], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and not (tmp_path / "c").exists()


def test_save_flow_state_replaces_the_file_with_the_new_map(tmp_path):
  import cloudpickle
  from fdpw.flow_state_io import save_flow_state
  _, one = _one_layer()
  gd, p, ot = nnx.split(one, nnx.Param, ...)
  path = tmp_path / "state_flow_latest.pkl"
  save_flow_state(path, gd, p, ot)
  p2 = jax.tree.map(lambda x: 0.5 * x, p)
  save_flow_state(path, gd, p2, ot)
  with path.open("rb") as f:
    st = cloudpickle.load(f)
  got = nnx.merge(st["graphdef"], st["params"], st["others"])
  np.testing.assert_allclose(got.forward(_points()), nnx.merge(gd, p2, ot).forward(_points()), rtol=0, atol=1e-13)
  assert [f.name for f in tmp_path.iterdir()] == ["state_flow_latest.pkl"]


@pytest.mark.parametrize("name", ["diamond", "sic"])
def test_widening_keeps_the_map_and_adds_stars(name):
  from fdpw.invpot_flow import widen_one_layer

  _, one = _one_layer(name, ecut=6.0)
  wide = widen_one_layer(one, name, 12.0)
  xi = _points()
  np.testing.assert_allclose(wide.forward(xi), one.forward(xi), rtol=0, atol=1e-11)
  assert wide.n_star > one.n_star
  with pytest.raises(ValueError, match="drops reciprocal vectors"):
    widen_one_layer(one, name, 3.0)


def test_layer_certificates_accept_a_diffeomorphism_and_refuse_a_fold():
  sys.path.insert(0, str(ROOT / "examples"))
  import certify_layers as CL
  from fdpw import certify as C

  _, one = _one_layer(ecut=4.5, amp=0.002)
  two = LayeredPotentialFlow.from_one_layer(one, 2, 0)
  two.coeffs_real.value = two.coeffs_real.value.at[1].set(-0.5 * two.coeffs_real.value[0])
  maps = CL.layer_maps(two)
  assert len(maps) == 2 and CL.composition_error(two, maps) < 1e-12
  assert all(C.cover_lambda(m)["proven"] for m in maps)
  m = maps[0]
  w, Q = np.linalg.eigh(m.B)
  Bh = Q @ np.diag(np.sqrt(w)) @ Q.T
  r = np.arange(48) * 2 * np.pi / 48 - np.pi
  X = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
  H = -2 * np.real(np.einsum("pn,ni,nj->pij", np.exp(1j * (X @ m.N.T)) * m.a, m.N, m.N))
  h = -np.linalg.eigvalsh(np.einsum("ia,pab,bj->pij", Bh, H, Bh)).min()
  for lam, invertible in ((0.05, True), (-0.05, False), (-1.0, False)):
    q = C.cover_lambda(C.OneLayerMap(Maff=m.Maff, B=m.B, N=m.N, a=(1.0 - lam) / h * m.a))
    assert q["proven"] is invertible, (lam, q["failure"])
