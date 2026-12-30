"""V_ext reciprocal box and gauge."""

import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from ase.io import read
from scipy.integrate import quad

import fdpw
from fdpw.grids import g_vectors, inscribed_sphere_radius, r_vectors, reciprocal_sphere_mask
from fdpw.invpot_flow import resolve_space_group_ops
from fdpw.potential import sr_mask_radius, translation_vectors, vext
from fdpw.vext_recipe import resolve_vext_box, vext_continuum_mean, vext_gauge_constant

XYZ = Path(__file__).resolve().parents[1] / "xyz"


def _cell(name):
  atoms = read(XYZ / f"{name}.xyz")
  return (np.asarray(atoms.cell[:], dtype=float), np.asarray(atoms.positions, dtype=float),
          np.asarray(atoms.numbers, dtype=float))


def test_fcc_inscribed_radius():
  A, _, _ = _cell("diamond")
  a = 2 * A[0, 1]
  for M in (16, 24, 32):
    r = inscribed_sphere_radius(A, (M, M, M))
    assert abs(r - math.sqrt(2) * math.pi * M / a) < 1e-12
    assert abs(0.5 * r * r - math.pi**2 * M * M / a**2) < 1e-9


@pytest.mark.parametrize("name", ["diamond", "si", "mgo"])
@pytest.mark.parametrize("M", [12, 16, 20, 24])
def test_sphere_mask_is_whole_shells_and_point_group_invariant(name, M):
  A, pos, z = _cell(name)
  mask = reciprocal_sphere_mask(A, (M, M, M))
  axes = [np.fft.fftfreq(M) * M for _ in range(3)]
  n = np.rint(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)).astype(int)
  keep = mask.reshape(-1)
  kept = {tuple(v) for v in n[keep]}
  assert np.max(np.abs(n[keep])) < M // 2
  W_all, _ = resolve_space_group_ops(A, pos, z)
  for W in W_all:
    image = {tuple(int(round(x)) for x in np.asarray(v) @ np.asarray(W).T) for v in kept}
    assert image == kept
  B = 2 * np.pi * np.linalg.inv(A).T
  r = inscribed_sphere_radius(A, (M, M, M))
  G2 = np.sum((n @ B) ** 2, axis=-1)
  assert keep.sum() == int(np.sum(G2 < r * r * (1 - 1e-9)))


def test_resolve_box_legacy_is_unchanged():
  A, _, _ = _cell("diamond")
  G, mask, box, _ = resolve_vext_box(A, (16, 16, 16), (32, 32, 32), ewald=True)
  assert box == (24, 24, 24) and mask is None
  np.testing.assert_array_equal(np.asarray(G), np.asarray(g_vectors(jnp.asarray(A), (24, 24, 24))))
  G, mask, box, _ = resolve_vext_box(A, (16, 16, 16), (32, 32, 32), ewald=False)
  assert box == (32, 32, 32) and mask is None
  G, mask, box, _ = resolve_vext_box(A, (16, 16, 16), (32, 32, 32), ewald=True,
                                     gbox_factor=4, gshape="sphere")
  assert box == (64, 64, 64) and mask is not None


def test_continuum_mean_closed_form():
  A, _, z = _cell("si")
  assert vext_continuum_mean(z, A, bandwidth=None, ewald=False) == 0.0
  with pytest.raises(ValueError):
    vext_continuum_mean(z, A, bandwidth=0.1, ewald=True, anc_a=2)
  for bw in (1e-3, 0.05, 0.3):
    eta = 1.0 / bw
    r_m = float(np.asarray(sr_mask_radius(bw)))
    integral, _ = quad(lambda r: r * math.erfc(eta * r), r_m, np.inf, limit=200)
    vol = abs(np.linalg.det(A))
    expected = -4 * math.pi * z.sum() / vol * integral
    got = vext_continuum_mean(z, A, bandwidth=bw, ewald=True)
    assert abs(got - expected) < 1e-12 + 1e-9 * abs(expected), (bw, got, expected)


@pytest.mark.parametrize("ewald", [False, True])
def test_identity_map_xi_mean_equals_analytic_constant(ewald):
  A, pos, z = _cell("diamond")
  N = 12
  fine = (2 * N,) * 3
  G, mask, _, _ = resolve_vext_box(A, (N,) * 3, fine, ewald=ewald, gbox_factor=2, gshape="sphere")
  r = r_vectors(jnp.asarray(A), fine).reshape(-1, 3)
  if ewald:
    bw = 1e-3
    R = translation_vectors(jnp.asarray(A), float(np.sqrt(np.sum(np.linalg.norm(A, axis=1) ** 2))))
    v = vext(r, jnp.asarray(A), jnp.asarray(pos), jnp.asarray(z), G_grid_fine=G, R_grid=R,
             bandwidth=bw, use_nufft=False, g_mask=mask)
  else:
    bw = None
    v = vext(r, jnp.asarray(A), jnp.asarray(pos), jnp.asarray(z), G_grid_fine=G,
             use_nufft=False, g_mask=mask)
  c = vext_continuum_mean(z, A, bandwidth=bw, ewald=ewald)
  assert abs(float(jnp.mean(v)) - c) < 1e-12 * max(1.0, float(jnp.max(jnp.abs(v))))
  assert float(vext_gauge_constant("analytic", v, analytic_mean=c)) == c
