"""Space-group operations on the xi-grid and canonical k images."""

from pathlib import Path

import numpy as np
import pytest
from ase.io import read

import fdpw
from fdpw.invpot_flow import resolve_space_group_ops
from fdpw.symmetry_grid import (
  canonical_kpoint_images,
  grid_permutations,
  symmetrize_scalar,
  symmetrize_scalar_ops,
)

XYZ = Path(__file__).resolve().parents[1] / "xyz"


def _ops(name, spec="layout"):
  atoms = read(XYZ / f"{name}.xyz")
  A = np.asarray(atoms.cell[:], dtype=float)
  W, tau = resolve_space_group_ops(A, np.asarray(atoms.positions), np.asarray(atoms.numbers, float), ops=spec)
  return A, W, tau


@pytest.mark.parametrize("name", ["diamond", "si", "cbn", "mgo"])
def test_permutations_form_a_group(name):
  _, W, tau = _ops(name)
  perms = grid_permutations(W, tau, (8, 8, 8))
  M = 8**3
  keys = {p.tobytes() for p in perms}
  assert len(keys) == len(perms)
  for p in perms:
    assert np.array_equal(np.sort(p), np.arange(M))
  for a in perms[:6]:
    for b in perms[:6]:
      assert a[b].tobytes() in keys


def test_non_integer_translation_is_refused():
  _, W, tau = _ops("diamond1", spec="auto")
  with pytest.raises(ValueError):
    grid_permutations(W, tau, (6, 6, 6))


@pytest.mark.parametrize("name", ["diamond", "si"])
def test_symmetrize_is_an_invariant_projection(name):
  _, W, tau = _ops(name)
  shape = (12, 12, 12)
  perms = grid_permutations(W, tau, shape)
  rng = np.random.default_rng(0)
  f = rng.random((2,) + shape)
  s = np.asarray(symmetrize_scalar(f, perms))
  np.testing.assert_allclose(s.mean(axis=(1, 2, 3)), f.mean(axis=(1, 2, 3)), rtol=1e-13)
  s2 = np.asarray(symmetrize_scalar(s, perms))
  np.testing.assert_allclose(s2, s, atol=1e-14)
  flat = s.reshape(2, -1)
  for p in perms:
    np.testing.assert_allclose(flat[:, p], flat, atol=1e-14)


def test_canonical_images_are_shortest_unique_and_image_independent():
  A, _, _ = _ops("diamond")
  B = 2 * np.pi * np.linalg.inv(A).T
  rng = np.random.default_rng(1)
  mesh = np.stack(np.meshgrid(*[np.arange(4) / 4] * 3, indexing="ij"), -1).reshape(-1, 3)
  c = canonical_kpoint_images(mesh, B)
  shifted = canonical_kpoint_images(mesh + rng.integers(-3, 4, size=mesh.shape), B)
  np.testing.assert_allclose(c, shifted, atol=1e-12)
  for k in c:
    L = np.sum((k @ B) ** 2)
    for m in np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3):
      assert L <= np.sum(((k - m) @ B) ** 2) * (1 + 1e-10) + 1e-14
  d = c - mesh
  np.testing.assert_allclose(d, np.rint(d), atol=1e-12)


@pytest.mark.parametrize("name", ["diamond", "si", "cbn", "mgo"])
@pytest.mark.parametrize("shape", [(8, 8, 8), (12, 12, 12)])
def test_on_the_fly_symmetrization_is_bit_identical(name, shape):
  """symmetrize_scalar_ops (no index table, for large grids) equals the table version exactly,
  with leading batch axes too."""
  _, W, tau = _ops(name)
  rng = np.random.default_rng(3)
  f = rng.standard_normal((2,) + shape)
  ref = np.asarray(symmetrize_scalar(f, grid_permutations(W, tau, shape)))
  got = np.asarray(symmetrize_scalar_ops(f, W, tau, shape))
  assert np.array_equal(got, ref)
