#!/usr/bin/env python3
"""Append zero layers to a trained one-layer map or LayeredPotentialFlow: a warm start for a deeper
LayeredPotentialFlow, or for a LayeredFourierFlow when the trained map is a symmetrized Fourier map.

  python examples/stack_layers.py RUN_DIR/state_flow_adapted.pkl OUT_DIR/state_flow_adapted.pkl --layers 2

The new map equals the old one, so a run started from it can only lower the energy. config.yaml
(read by load_flow_from for the geometry check) is copied from the folder of the input."""
import argparse
import os
import shutil
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
import cloudpickle
import numpy as np
from flax import nnx

from fdpw.invpot_flow import LayeredPotentialFlow
from fdpw.layered_fourier_flow import LayeredFourierFlow

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--position", type=int, default=0, help="layer that holds the trained map (one-layer maps)")
ap.add_argument("--ecut", type=float, default=None,
                help="Fourier maps: keep only the components below this coordinate cutoff (Ha); the map then changes")
ap.add_argument("--to-fourier", action="store_true",
                help="write a trained LayeredPotentialFlow as the equal LayeredFourierFlow (--layers is ignored)")
ap.add_argument("--crystal", default=None, help="with --to-fourier: the crystal, for its space group (layout frame)")
ap.add_argument("--widen", type=float, default=None,
                help="one-layer flow maps: the same map on the stars up to this coordinate cutoff (Ha), the new ones zero")
args = ap.parse_args()
with args.src.open("rb") as f:
  st = cloudpickle.load(f)
flow = nnx.merge(st["graphdef"], st["params"], st["others"])
if args.widen is not None:
  if args.to_fourier or args.ecut is not None or type(flow).__name__ != "InvariantPotentialFlow":
    raise SystemExit("[stack_layers] --widen needs a one-layer InvariantPotentialFlow and no other option")
  from fdpw.invpot_flow import widen_one_layer
  new = widen_one_layer(flow, args.crystal, args.widen)
elif args.to_fourier:
  from fdpw.crystal import make_crystal
  from fdpw.invpot_flow import resolve_space_group_ops
  c = make_crystal(args.crystal, None, 0)
  if np.abs(np.asarray(c.cell_vectors) - np.asarray(flow.cell_vectors)).max() > 1e-9:
    raise SystemExit("[stack_layers] the crystal's cell is not the cell of the map")
  W, tau = resolve_space_group_ops(np.asarray(c.cell_vectors), np.asarray(c.positions), np.asarray(c.charges), ops="layout")
  new = LayeredFourierFlow.from_layered_potential(flow, W, tau, ecut=args.ecut)
elif type(flow).__name__ == "SymmetrizedFlow":
  new = LayeredFourierFlow.from_one_layer(flow, args.layers, args.position, ecut=args.ecut)
elif args.ecut is not None:
  raise SystemExit("[stack_layers] --ecut is for Fourier maps")
elif type(flow).__name__ == "LayeredPotentialFlow":
  if args.position:
    raise SystemExit("[stack_layers] --position is for one-layer maps; the trained layers of a layered map come first")
  new = LayeredPotentialFlow.append_zero_layers(flow, args.layers)
else:
  new = LayeredPotentialFlow.from_one_layer(flow, args.layers, args.position)
xi = np.random.default_rng(0).uniform(-np.pi, np.pi, (256, 3))
err = float(np.abs(np.asarray(new.forward(xi)) - np.asarray(flow.forward(xi))).max())
if args.ecut is None and err > 1e-11:
  raise SystemExit(f"[stack_layers] the stacked map differs from the source by {err:.2e} bohr")
graphdef, params, others = nnx.split(new, nnx.Param, ...)
args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("xb") as f:
  cloudpickle.dump({"graphdef": graphdef, "params": params, "others": others}, f)
shutil.copy2(args.src.parent / "config.yaml", args.out.parent / "config.yaml")
print(f"[stack_layers] {args.src} -> {args.out}: {getattr(new, "n_layers", 1)} layers x {new.n_star} stars, max difference {err:.1e} bohr")
