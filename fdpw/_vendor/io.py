"""Read and write run configurations, checkpoints and results."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cloudpickle as pickle
import yaml
from omegaconf import DictConfig, OmegaConf


def get_uuid(size: int = 8) -> str:
  """Generate a random identifier for a run."""
  import uuid
  return uuid.uuid4().hex[:size]
def save_state(state: Any, path: str | Path) -> None:
  """Serialize *state* to *path* using cloudpickle."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("wb") as fh:
    pickle.dump(state, fh)


def load_state(path: str | Path) -> Any:
  """Load a previously saved state object.
  """
  path = Path(path)
  with path.open("rb") as fh:
    return pickle.load(fh)


def resolve_model_dir_and_paths(path_like: str | Path) -> tuple[Path, Path, Path]:
  """Return ``(model_dir, state_path, config_path)`` for *path_like*."""
  path = Path(path_like)
  if path.is_file():
    model_dir = path.parent
    return model_dir, path, model_dir / "config.yaml"
  model_dir = path
  return model_dir, model_dir / "state_flow.pkl", model_dir / "config.yaml"


def load_state_and_config(path_like: str | Path) -> tuple[Any, dict]:
  """Load a state pickle and its config dictionary."""
  _, state_path, cfg_path = resolve_model_dir_and_paths(path_like)
  if not state_path.exists():
    raise FileNotFoundError(f"Missing state file: {state_path}")
  if not cfg_path.exists():
    raise FileNotFoundError(f"Missing config file: {cfg_path}")
  state = load_state(state_path)
  cfg = OmegaConf.load(cfg_path)
  return state, OmegaConf.to_container(cfg, resolve=False)


def write_config(config: Any, output_path: str | Path) -> Path:
  """Write *config* to *output_path* and return the path.

  Args:
    config: OmegaConf config or dict to write
    output_path: Full path to the output file (e.g., output_dir/config.yaml)

  Returns:
    Path to the written config file
  """
  output_path = Path(output_path)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  if isinstance(config, DictConfig):
    cfg_dict = OmegaConf.to_container(config, resolve=True)
  else:
    cfg_dict = config
  with output_path.open("w") as fh:
    yaml.safe_dump(cfg_dict, fh)
  return output_path


@dataclass
class SetupContext:
  """Context returned by setup_stage with config, directories, and PRNG state."""

  cfg: Any
  output_root: Path
  output_dir: Path
  rng_model: Any
  rng_train: Any
  rngs: Any
  run_id: str


def set_env_params(cfg: dict) -> None:
  """Set JAX and logging environment parameters from config.

  Config is expected to have been merged with structured defaults.

  Args:
    cfg: Dictionary with configuration values. Expected keys:
      - absl_verbosity: Optional[int] - logging verbosity level
      - jax_enable_x64: bool - enable 64-bit precision (default True)
      - jax_debug_nans: bool - debug NaN values (default False)
  """
  import jax
  from absl import logging

  from fdpw._vendor.logging_utils import ensure_plain_absl_logging

  verbosity = cfg.get("absl_verbosity")
  if verbosity is not None:
    logging.set_verbosity(verbosity)

  jax.config.update("jax_enable_x64", cfg.get("jax_enable_x64", True))
  jax.config.update("jax_debug_nans", cfg.get("jax_debug_nans", False))

  ensure_plain_absl_logging()


def setup_stage(
  cfg: Any,
  *,
  task_name: str,
  output_dir_override: Path | str | None = None,
  log_filename: str | None = None,
) -> SetupContext:
  """Standardized setup for FDPW stages (env, PRNG, output directories, logging).

  Args:
    cfg: OmegaConf configuration
    task_name: Name of the task (for logging and tracking)
    output_dir_override: Override output directory (otherwise uses Hydra's)
    log_filename: Optional log filename for file logging

  Returns:
    SetupContext with resolved config, directories, and PRNG state
  """
  import flax.nnx as nnx
  import jax

  from absl import logging as absl_logging
  from omegaconf import DictConfig as _DictConfig
  from omegaconf import OmegaConf as _OC

  from fdpw._vendor.logging_utils import add_file_handler_to_absl

  cfg_res = cfg if isinstance(cfg, _DictConfig) else _OC.create(cfg)
  _OC.set_struct(cfg_res, False)

  if output_dir_override:
    output_root = Path(output_dir_override)
  else:
    try:
      from hydra.core.hydra_config import HydraConfig

      hydra_cfg = HydraConfig.get()
      output_root = Path(hydra_cfg.runtime.output_dir)
    except Exception:
      output_root = Path.cwd()

  output_root.mkdir(parents=True, exist_ok=True)

  run_section = _OC.select(cfg_res, "run", default=None)
  if run_section is None:
    cfg_res.run = {"seed": 0, "run_id": None, "jax_cache_dir": None}
  run_id = str(cfg_res.run.run_id) if cfg_res.run.run_id else get_uuid(8)
  cfg_res.run.run_id = run_id
  output_dir = output_root

  run_cfg = _OC.to_container(_OC.select(cfg_res, "run", default={}), resolve=True)
  set_env_params(run_cfg)

  if log_filename:
    log_path = output_dir / log_filename
    add_file_handler_to_absl(log_path)
    absl_logging.info("[%s] run directory: %s (id=%s)", task_name, output_dir, run_id)

  cache_dir_cfg = cfg_res.run.jax_cache_dir
  if cache_dir_cfg:
    cache_path = Path(os.path.expanduser(str(cache_dir_cfg))).resolve()
    cache_path.mkdir(parents=True, exist_ok=True)

  key = jax.random.PRNGKey(cfg_res.run.seed)
  rng_model, rng_train = jax.random.split(key)
  rngs = nnx.Rngs(params=rng_model)

  return SetupContext(
    cfg=cfg_res,
    output_root=output_root,
    output_dir=output_dir,
    rng_model=rng_model,
    rng_train=rng_train,
    rngs=rngs,
    run_id=run_id,
  )


def finalize_stage(
  *,
  ctx: Any,
  stage_name: str,
  artifacts: dict[str, Any],
  log_filename: str | None = None,
  repo_root: Path | None = None,
) -> None:
  """Save artifacts to the output directory.

  Args:
    ctx: SetupContext with output_dir, run_id, cfg
    stage_name: Stage name for organizing artifacts
    artifacts: Dict mapping artifact names to values
    log_filename: Unused
    repo_root: Unused
  """
  import json
  from datetime import UTC, datetime

  from omegaconf import OmegaConf as _OC

  artifacts_dir = Path(ctx.output_dir)
  artifacts_dir.mkdir(parents=True, exist_ok=True)

  cfg_dict = _OC.to_container(ctx.cfg, resolve=False)
  write_config(cfg_dict, artifacts_dir / "config.yaml")

  saved_paths: dict[str, Path] = {}
  for name, value in artifacts.items():
    if isinstance(value, Path):
      saved_paths[name] = value
      continue
    if isinstance(value, dict) and all(
      v is None or isinstance(v, int | float | str) for v in value.values()
    ):
      artifact_path = artifacts_dir / f"{name}.json"
      artifact_path.write_text(json.dumps(value, indent=2))
    else:
      artifact_path = artifacts_dir / f"{name}.pkl"
      save_state(value, artifact_path)
    saved_paths[name] = artifact_path

  metadata = {
    "run_id": ctx.run_id,
    "stage": stage_name,
    "created_at": datetime.now(UTC).isoformat(),
    "output_dir": str(artifacts_dir.resolve()),
    "artifacts": {k: str(v.resolve()) for k, v in saved_paths.items()},
  }
  (artifacts_dir / "run.json").write_text(json.dumps(metadata, indent=2))


__all__ = [
  "get_uuid",
  "save_state",
  "load_state",
  "resolve_model_dir_and_paths",
  "load_state_and_config",
  "write_config",
  "SetupContext",
  "setup_stage",
  "finalize_stage",
]
