"""The nuclear Ewald energy E_nn: converged, split-independent, right for unequal charges.

The translation sphere of the real-space sum must cover the kernel cutoff and the pair
separation |tau_a - tau_b|. References: an independent Ewald sum (two splits)
and the rocksalt Madelung constant.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp

import fdpw
from fdpw.crystal import make_crystal
from fdpw.potential import (
  compute_ewald_grid_alt,
  compute_ewald_grids,
  ewald_pair_pad_covers,
  get_ewald_bw_analytic,
  nuclear_repulsion_energy_periodic,
)

MADELUNG_NACL = 1.747564594633182
E_NN_REF = {"mgo": -73.084281794, "diamond": -28.771849305, "cbn": -28.941187647}


def _e_nn(A, pos, Z, bw=None, *, eps=1e-12):
  A = np.asarray(A, float)
  vol = abs(float(np.linalg.det(A)))
  bw = get_ewald_bw_analytic(A, eps=1e-8) if bw is None else float(bw)
  R, G = compute_ewald_grid_alt(A, bw, eps=eps)
  return float(nuclear_repulsion_energy_periodic(jnp.asarray(pos), jnp.asarray(Z, dtype=jnp.float64),
                                                 vol, bw, R, G))


def test_rocksalt_madelung_constant():
  h = 1.3
  A = np.array([[0, h, h], [h, 0, h], [h, h, 0]], float)
  pos = np.array([[0, 0, 0], [h, h, h]], float)
  e = _e_nn(A, pos, [1.0, -1.0])
  assert -e * h == pytest.approx(MADELUNG_NACL, abs=1e-9)


@pytest.mark.parametrize("name", sorted(E_NN_REF))
def test_cells_match_the_independent_sum(name):
  c = make_crystal(name, None, 0)
  A, pos, Z = np.asarray(c.cell_vectors), np.asarray(c.positions), np.asarray(c.charges, float)
  ok, dmax, pad = ewald_pair_pad_covers(A, pos)
  assert ok and dmax <= pad
  e = _e_nn(A, pos, Z)
  assert e == pytest.approx(E_NN_REF[name], abs=1e-7)
  for bw in (0.7 * get_ewald_bw_analytic(A), 1.5, 2.0):
    assert _e_nn(A, pos, Z, bw) == pytest.approx(e, abs=1e-8), bw
  vol = abs(float(np.linalg.det(A)))
  R, G = compute_ewald_grids(A, jnp.asarray(Z), bandwidth=1.5, atol=1e-10)
  e2 = float(nuclear_repulsion_energy_periodic(jnp.asarray(pos), jnp.asarray(Z), vol, 1.5, R, G))
  assert e2 == pytest.approx(e, abs=5e-7)


def test_pad_check_flags_atoms_spanning_more_than_a_cell():
  h = 1.0
  A = np.array([[0, h, h], [h, 0, h], [h, h, 0]], float)
  ok, _, _ = ewald_pair_pad_covers(A, np.array([[0, 0, 0], [5 * h, 5 * h, 5 * h]], float))
  assert not ok
