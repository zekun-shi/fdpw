"""LayeredFourierFlow: compositions of symmetric Fourier coordinate layers. JAX, CPU.

  JAX_PLATFORMS=cpu python -m pytest tests/test_layered_fourier_flow.py -q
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

import fdpw
from fdpw import fold_guard as FG
from fdpw.crystal import make_crystal
from fdpw.fourier_flow import FourierFlow
from fdpw.invpot_flow import InvariantPotentialFlow, LayeredPotentialFlow, resolve_space_group_ops
from fdpw.layered_fourier_flow import LayeredFourierFlow
from fdpw.symmetrized_flow import SymmetrizedFlow

ROOT = Path(__file__).resolve().parents[1]


def _trained(name="diamond", ecut=6.0, amp=0.01, seed=0):
  """A symmetrized Fourier map with random raw coefficients, as the trainer stores it."""
  c = make_crystal(name, None, 0)
  A = np.asarray(c.cell_vectors)
  W, tau = resolve_space_group_ops(A, np.asarray(c.positions), np.asarray(c.charges), ops="layout")
  base = FourierFlow(event_shape=(3,), cell_vectors=jnp.asarray(A), ecut_flow=ecut, trainable=True, coeffs_max=None)
  rng = np.random.default_rng(seed)
  base.coeffs_real.value = amp * jnp.asarray(rng.normal(size=base.coeffs_real.value.shape))
  base.coeffs_imag.value = amp * jnp.asarray(rng.normal(size=base.coeffs_imag.value.shape))
  return c, SymmetrizedFlow(base, A, W, tau)


def _points(n=24, seed=1):
  return jnp.asarray(np.random.default_rng(seed).uniform(-np.pi, np.pi, (n, 3)))


def _random_layers(name="diamond", n=2, ecut=6.0, amp=0.01, seed=5):
  c, one = _trained(name, ecut)
  flow = LayeredFourierFlow.from_one_layer(one, n)
  flow.coeffs_real.value = amp * jnp.asarray(np.random.default_rng(seed).normal(size=(n, flow.n_star)))
  return c, flow


@pytest.mark.parametrize("name,ecut,count", [("diamond", 6.0, 5), ("diamond", 9.0, 9), ("si", 6.0, 15), ("sic", 6.0, 19)])
def test_the_parameter_count_is_the_number_of_symmetric_displacements(name, ecut, count):
  """Counts from the characters of the space group."""
  _, one = _trained(name, ecut)
  assert LayeredFourierFlow.from_one_layer(one, 2).n_params == 2 * count


@pytest.mark.parametrize("name", ["diamond", "sic"])
@pytest.mark.parametrize("position", [0, 1])
def test_zero_layers_leave_the_trained_map_unchanged(name, position):
  _, one = _trained(name)
  two = LayeredFourierFlow.from_one_layer(one, 2, position)
  xi = _points()
  (y1, ld1), (y2, ld2) = one.forward_and_logdet(xi), two.forward_and_logdet(xi)
  assert np.abs(np.asarray(y1) - np.asarray(xi) @ (np.asarray(one._A) / (2 * np.pi))).max() > 1e-3
  np.testing.assert_allclose(y2, y1, rtol=0, atol=1e-12)
  np.testing.assert_allclose(ld2, ld1, rtol=0, atol=1e-11)


@pytest.mark.parametrize("name", ["diamond", "sic"])
def test_equivariance_logdet_and_inverse(name):
  c, flow = _random_layers(name, n=3)
  A = np.asarray(c.cell_vectors)
  W, tau = resolve_space_group_ops(A, np.asarray(c.positions), np.asarray(c.charges), ops="layout")
  u = np.random.default_rng(6).uniform(size=(8, 3))
  f = lambda x: np.asarray(flow.forward(jnp.asarray(2 * np.pi * (x - np.round(x))))) @ np.linalg.inv(A)
  g = f(u)
  for Wo, to in zip(np.asarray(W), np.asarray(tau)):
    d = f(u @ Wo + to) - (g @ Wo + to)
    assert np.abs(d - np.round(d)).max() < 1e-12
  xi = _points(6)
  J = jax.vmap(jax.jacfwd(flow.forward))(xi)
  np.testing.assert_allclose(np.log(np.abs(np.linalg.det(np.asarray(J)))), flow.forward_logdet(xi), atol=1e-11)
  np.testing.assert_allclose(flow.inverse(flow.forward(xi)), xi, atol=1e-9)


def test_two_layers_are_the_composition_of_the_layers():
  _, two = _random_layers()
  layers = []
  for l in range(2):
    one = LayeredFourierFlow(two.cell_vectors, *_ops("diamond"), np.asarray(two.N_pos.value), n_layers=1)
    one.C_pos.value = two.C_pos.value
    one.coeffs_real.value = two.coeffs_real.value[l:l + 1]
    layers.append(one)
  xi = _points()
  to_xi = lambda y: y @ np.linalg.inv(np.asarray(two.cell_vectors) / (2 * np.pi))
  np.testing.assert_allclose(two.forward(xi), layers[1].forward(to_xi(layers[0].forward(xi))), atol=1e-12)


def _ops(name):
  c = make_crystal(name, None, 0)
  return resolve_space_group_ops(np.asarray(c.cell_vectors), np.asarray(c.positions), np.asarray(c.charges), ops="layout")


def test_one_layer_contains_every_gradient_map():
  """The gradient of an invariant potential is one of the symmetric displacements."""
  c, flow = _random_layers(n=1)
  ip = InvariantPotentialFlow(event_shape=(3,), cell_vectors=jnp.asarray(c.cell_vectors), atom_positions=jnp.asarray(c.positions),
                              atom_charges=jnp.asarray(c.charges), ecut_flow=6.0, trainable=True, ops="layout")
  assert ip.n_star < flow.n_star
  ip.coeffs_real.value = 0.01 * jnp.asarray(np.random.default_rng(2).normal(size=ip.n_star))
  xi = _points(40)
  M = np.asarray(c.cell_vectors) / (2 * np.pi)
  target = np.asarray(ip.forward(xi)) - np.asarray(xi) @ M
  cols = []
  for s in range(flow.n_star):
    flow.coeffs_real.value = jnp.zeros((1, flow.n_star)).at[0, s].set(1.0)
    cols.append((np.asarray(flow.forward(xi)) - np.asarray(xi) @ M).ravel())
  a, *_ = np.linalg.lstsq(np.stack(cols, 1), target.ravel(), rcond=None)
  np.testing.assert_allclose(np.stack(cols, 1) @ a, target.ravel(), atol=1e-12)


def test_a_lower_cutoff_keeps_the_low_components():
  _, one = _trained("diamond", 9.0)
  low = LayeredFourierFlow.from_one_layer(one, 2, ecut=6.0)
  c = np.array(one.base.coeffs)
  G2 = np.sum((np.asarray(one.base.G_flow.value) @ (2 * np.pi * np.linalg.inv(np.asarray(one._A)).T)) ** 2, axis=1)
  c[:, 0.5 * G2 > 6.0] = 0
  one.base.coeffs_real.value, one.base.coeffs_imag.value = jnp.asarray(c.real), jnp.asarray(c.imag)
  assert low.n_params == 10
  np.testing.assert_allclose(low.forward(_points()), one.forward(_points()), atol=1e-12)


@pytest.mark.parametrize("name", ["diamond", "sic"])
def test_a_layered_gradient_map_is_a_layered_fourier_map(name):
  c = make_crystal(name, None, 0)
  ip = LayeredPotentialFlow((3,), jnp.asarray(c.cell_vectors), jnp.asarray(c.positions), jnp.asarray(c.charges),
                            6.0, n_layers=2, ops="layout")
  ip.coeffs_real.value = 0.01 * jnp.asarray(np.random.default_rng(4).normal(size=(2, ip.n_star)))
  same = LayeredFourierFlow.from_layered_potential(ip, *_ops(name))
  (y1, ld1), (y2, ld2) = ip.forward_and_logdet(_points()), same.forward_and_logdet(_points())
  np.testing.assert_allclose(y2, y1, rtol=0, atol=1e-12)
  np.testing.assert_allclose(ld2, ld1, rtol=0, atol=1e-11)
  assert same.n_params > ip.n_params


def test_the_guard_treats_it_as_a_layered_map():
  _, flow = _random_layers()
  assert FG.is_layered_potential_map(flow)
  assert not FG.is_one_layer_gradient_map(flow) and not FG.is_linear_one_layer_map(flow) and not FG.is_linear_fourier_map(flow)


def test_stack_layers_writes_a_loadable_fourier_map(tmp_path):
  import cloudpickle
  _, one = _trained()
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
  assert type(two).__name__ == "LayeredFourierFlow"
  np.testing.assert_allclose(two.forward(_points()), one.forward(_points()), rtol=0, atol=1e-12)
