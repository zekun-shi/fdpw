"""The flow's space-group ops must leave the nuclear potential, as this code builds it,
invariant.

fdpw.potential builds every nuclear field around the NEGATED positions (structure
factor exp(-i G.R) evaluated with exp(-i G.r)). On a cell that is not symmetric about
the origin and whose group is nonsymmorphic with the origin on an atom (diamond1: C at 0
and a/4 (1,1,1)), the ops of the positions as written ("auto") are the ops of the mirror
image and V_ext is not invariant under them. "layout" takes the ops of the fields.
Origin-centred cells (diamond.xyz, si.xyz) and symmorphic cells with an atom at the
origin (cBN, MgO) are unaffected.
"""

from pathlib import Path

import numpy as np
import pytest
from ase.io import read

import fdpw
from fdpw.invpot_flow import ops_digest, resolve_space_group_ops, vext_frame_residual

XYZ = Path(__file__).resolve().parents[1] / "xyz"


def _cell(name):
  atoms = read(XYZ / f"{name}.xyz")
  return (np.asarray(atoms.cell[:], dtype=float), np.asarray(atoms.positions, dtype=float),
          np.asarray(atoms.numbers, dtype=float))


def _residual(name, ops):
  A, pos, z = _cell(name)
  W, tau = resolve_space_group_ops(A, pos, z, ops=ops)
  return vext_frame_residual(A, pos, z, W, tau), W, tau


def test_diamond1_auto_ops_are_those_of_the_mirror_image():
  res_auto, W, _ = _residual("diamond1", "auto")
  res_layout, W2, _ = _residual("diamond1", "layout")
  print(f"diamond1: auto {res_auto:.2e} layout {res_layout:.2e} n_ops {len(W)} {len(W2)}")
  assert len(W) == len(W2) == 48
  assert res_auto > 1e-3
  assert res_layout < 1e-10


@pytest.mark.parametrize("name", ["diamond", "si", "cbn", "mgo"])
def test_unaffected_cells(name):
  res_auto, W, tau = _residual(name, "auto")
  res_layout, W2, tau2 = _residual(name, "layout")
  print(f"{name}: auto {res_auto:.2e} layout {res_layout:.2e} n_ops {len(W)}")
  assert res_auto < 1e-10 and res_layout < 1e-10
  assert ops_digest(W, tau) == ops_digest(W2, tau2)


def test_trivial_group_is_always_consistent():
  A, pos, z = _cell("diamond1")
  W, tau = resolve_space_group_ops(A, pos, z, ops="trivial")
  assert len(W) == 1
  assert vext_frame_residual(A, pos, z, W, tau) < 1e-14


def test_ops_digest_is_order_independent():
  A, pos, z = _cell("diamond")
  W, tau = resolve_space_group_ops(A, pos, z)
  perm = np.random.default_rng(3).permutation(len(W))
  assert ops_digest(W, tau) == ops_digest(W[perm], tau[perm])
