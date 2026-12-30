"""Regression tests for multi-k FDPW band density setup."""

from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from fdpw._vendor.io import save_state
from tasks.fdpw.band_structure import (
  _density_symmetrization_like_ground_state,
  _load_ground_state_kpoint_weights,
  _tile_occupation_with_kpoint_weights,
)


def test_weighted_occupation_uses_nonuniform_ibz_weights():
  occ_gamma = jnp.array([[[2.0, 2.0, 0.0]]])
  weights = jnp.array([0.125, 0.375, 0.5])

  occ = _tile_occupation_with_kpoint_weights(occ_gamma, weights)

  np.testing.assert_allclose(np.asarray(occ.sum(axis=(0, 2))), weights * 4.0)
  np.testing.assert_allclose(np.asarray(occ.sum()), 4.0)


def test_stored_kpoint_weights_take_precedence(tmp_path: Path):
  state_path = tmp_path / "state_fdpw.pkl"
  state_path.touch()
  save_state(
    {"weights": np.array([0.25, 0.75])},
    tmp_path / "kpoints_fdpw.pkl",
  )

  weights, source = _load_ground_state_kpoint_weights(
    state_path, None, crystal=None, num_kpts=2
  )

  np.testing.assert_allclose(np.asarray(weights), [0.25, 0.75])
  assert source == "stored artifact kpoints_fdpw.pkl"


def test_legacy_full_mesh_reconstructs_uniform_weights(tmp_path: Path):
  cfg = OmegaConf.create(
    {
      "ground_state": {
        "dft": {
          "k_grid_sizes": [2, 2, 2],
          "k_mesh_mode": "full",
        }
      }
    }
  )
  crystal = SimpleNamespace(cell_vectors=np.eye(3))

  weights, source = _load_ground_state_kpoint_weights(
    tmp_path / "state_fdpw.pkl", cfg, crystal, num_kpts=8
  )

  np.testing.assert_allclose(np.asarray(weights), np.full(8, 0.125))
  assert source == "full-mesh config [2, 2, 2]"


def test_negative_mesh_has_no_implicit_shift_convention(tmp_path: Path):
  cfg = OmegaConf.create(
    {
      "ground_state": {
        "dft": {
          "k_grid_sizes": [-2, -2, -2],
          "k_mesh_mode": "ibz",
        }
      }
    }
  )
  crystal = SimpleNamespace(cell_vectors=np.eye(3))

  try:
    _load_ground_state_kpoint_weights(
      tmp_path / "state_fdpw.pkl", cfg, crystal, num_kpts=3
    )
  except ValueError as exc:
    assert "does not use a negative-size convention" in str(exc)
  else:
    raise AssertionError("negative k_grid_sizes should be rejected")


def test_density_symmetrized_exactly_when_the_ground_state_did():
  def gs(**dft):
    cfg = OmegaConf.create({"ground_state": {"dft": dft}})
    return lambda path, default: OmegaConf.select(cfg, f"ground_state.{path}", default=default)

  rule = _density_symmetrization_like_ground_state
  on = {"k_mesh_mode": "ibz", "ibz_symmetrize_density": True}
  assert rule(gs(**on), 8) == "symmetrize"
  assert rule(gs(k_mesh_mode="ibz"), 8) == "legacy_unsymmetrized"
  assert rule(gs(ibz_symmetrize_density=True), 8) == "symmetrize"
  assert rule(gs(**on), 1) == "none"
  assert rule(gs(k_mesh_mode="full", ibz_symmetrize_density=True), 64) == "none"
  assert rule(gs(k_mesh_mode="full", symmetrize_density_always=True), 64) == "symmetrize"
  assert rule(gs(symmetrize_density_always=True), 1) == "symmetrize"
  assert rule(lambda path, default: default, 8) == "legacy_unsymmetrized"
