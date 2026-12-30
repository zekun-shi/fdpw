"""Identity coordinates and loading of fitted periodic maps."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax.numpy as jnp

from fdpw.affine import AffineTransform


class IdentityFlow(nnx.Module):
  """Take angular coordinates to Cartesian coordinates in the simulation cell."""

  def __init__(self, cell):
    self.affine_transform = AffineTransform(jnp.asarray(cell) / (2 * jnp.pi))

  def forward(self, xi):
    return self.affine_transform.forward(xi)[0]

  def forward_logdet(self, xi):
    return self.affine_transform.forward(xi)[1]
def reconstruct_crystal_from_cfg_dict(cfg_dict: dict) -> Any:
  from fdpw.crystal import make_crystal

  system_cfg = dict(
    cfg_dict.get("fit_flow", {}).get("system", {})
    or cfg_dict.get("ground_state", {}).get("system", {})
    or cfg_dict.get("band_structure", {}).get("system", {})
    or cfg_dict.get("system", {})
    or {}
  )
  if system_cfg.get("finite_enabled"):
    raise ValueError("A periodic crystal is required")
  return make_crystal(
    system_cfg.get("crystal"),
    system_cfg.get("crystal_file"),
    system_cfg.get("spin", 0),
  )


def geometry_matches(
  saved_cfg_dict: dict, current_crystal: Any, *, atol: float = 1e-6, rtol: float = 1e-6
) -> bool:
  saved_crystal = reconstruct_crystal_from_cfg_dict(saved_cfg_dict)

  def _allclose(a, b):
    return bool(jnp.allclose(jnp.asarray(a), jnp.asarray(b), atol=atol, rtol=rtol))

  return (
    _allclose(saved_crystal.cell_vectors, current_crystal.cell_vectors)
    and _allclose(saved_crystal.positions, current_crystal.positions)
    and _allclose(saved_crystal.charges, current_crystal.charges)
  )


def assert_geometry_match(
  saved_cfg_dict: dict, current_crystal: Any, *, atol: float = 1e-6, rtol: float = 1e-6
) -> None:
  if not geometry_matches(saved_cfg_dict, current_crystal, atol=atol, rtol=rtol):
    raise ValueError("Pretrained flow geometry mismatch with current crystal")


def is_identity_flow_path(path_like: str | Path) -> bool:
  """Check if path refers to an identity flow cache."""
  path = Path(path_like)
  return path.name == "identity" or path.name == "identity.pkl"


def load_pretrained_flow(path_like: str | Path, rngs: nnx.Rngs, *, crystal: Any | None = None):
  """Read the graph, parameters and configuration of a trusted saved map."""
  from fdpw._vendor.io import load_state_and_config

  state, cfg_dict = load_state_and_config(path_like)

  if isinstance(state, dict) and {"graphdef", "params", "others"}.issubset(state):
    return state["graphdef"], state["params"], state["others"], cfg_dict

  raise ValueError("Expected a map with graphdef, params and others")
