#!/usr/bin/env python
"""Invertibility of a composed flow map, layer by layer.

A composition of diffeomorphisms of the torus is a diffeomorphism, so a LayeredPotentialFlow is
proven invertible by certifying each layer xi -> xi + B grad phi_l(xi) with the one-layer
lambda_min covering of fdpw.certify. One JSON line per map:

  python examples/certify_layers.py RUN_DIR [RUN_DIR ...]

RUN_DIR holds state_flow_adapted.pkl or state_flow.pkl, or is such a file (one-layer InvariantPotentialFlow maps are
accepted too).
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import cloudpickle
import numpy as np
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fdpw
from fdpw import certify as C


def layer_maps(flow) -> list:
  """One OneLayerMap (identity affine part) per layer."""
  val = C._param_value
  theta = np.atleast_2d(val(flow.coeffs_real).astype(np.float64))
  V, N, B = val(flow.V_pos).astype(np.complex128), val(flow.N_pos), val(flow.B_raise)
  return [C.OneLayerMap(Maff=np.eye(3), B=B, N=N, a=t @ V) for t in theta]


def composition_error(flow, maps, n: int = 32) -> float:
  """max |f(xi) - Maff (m_L o ... o m_1)(xi)|: the certified layers are the map that was used."""
  import jax.numpy as jnp

  xi = np.random.default_rng(0).uniform(-np.pi, np.pi, size=(n, 3))
  x = xi.copy()
  for m in maps:
    ph = np.exp(1j * (x @ m.N.T))
    x = x + (2.0 * np.real(1j * (ph * m.a) @ m.N)) @ m.B.T
  want = x @ C._param_value(flow.affine_transform.M).astype(np.float64).T
  out = flow.forward(jnp.asarray(xi))
  got = np.asarray(out[0] if isinstance(out, tuple) else out).reshape(-1, 3)
  return float(np.max(np.abs(got - want)))


def certify(run_dir, max_cells: int) -> dict:
  p = Path(run_dir)
  files = [p] if p.is_file() else [x for x in (p / "state_flow_adapted.pkl", p / "state_flow.pkl") if x.exists()]
  if not files:
    raise SystemExit(f"{run_dir}: no state_flow_adapted.pkl or state_flow.pkl")
  with files[0].open("rb") as f:
    st = cloudpickle.load(f)
  flow = nnx.merge(st["graphdef"], st["params"], st["others"])
  if type(flow).__name__ not in ("LayeredPotentialFlow", "InvariantPotentialFlow"):
    raise SystemExit(f"{run_dir}: {type(flow).__name__} is not a stack of potential layers")
  maps = layer_maps(flow)
  res = [C.cover_lambda(m, max_cells=max_cells) for m in maps]
  err = composition_error(flow, maps)
  return {"run": str(run_dir), "n_layers": len(maps), "n_params": int(flow.n_star) * len(maps),
          "composition_error": err, "invertible": bool(err < 1e-10 and all(r["proven"] for r in res)),
          "layers": [{k: r[k] for k in ("proven", "lower_bound", "failure", "reason")} for r in res]}


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("runs", nargs="+")
  ap.add_argument("--max-cells", type=int, default=10_000_000)
  a = ap.parse_args(argv)
  for r in a.runs:
    print("LAYERS", json.dumps(C._jsonable(certify(r, a.max_cells))), flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
