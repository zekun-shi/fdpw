"""Write a flow map in the format that ``ground_state.load_flow_from`` reads."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cloudpickle
from flax import nnx


def save_flow_state(path: Path, graphdef: Any, params: Any, others: Any) -> None:
  """Save the map to path. The file is replaced in one step, so a stopped run leaves a whole file."""
  flow = nnx.merge(graphdef, params, others)
  graphdef, params, others = nnx.split(flow, nnx.Param, ...)
  tmp = Path(f"{path}.tmp")
  with tmp.open("wb") as f:
    cloudpickle.dump({"graphdef": graphdef, "params": params, "others": others}, f)
  os.replace(tmp, path)
