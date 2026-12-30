#!/usr/bin/env python3
"""Start map for the symmetry ablation: one Fourier layer, scalar potential or vector field, with or
without the space group. The nuclei are fixed points of all four, as the point-nucleus quadrature needs.

  python examples/make_fourier_map.py OUT_DIR/state_flow_adapted.pkl --crystal diamond --ecut 9 \\
    --kind potential --symmetry on

--rms R (bohr) starts from random coefficients with that root-mean-square displacement (--seed)."""
import argparse
import os
import shutil
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
import cloudpickle
import jax.numpy as jnp
import numpy as np
from flax import nnx

from fdpw.crystal import make_crystal
from fdpw.invpot_flow import resolve_space_group_ops
from fdpw.layered_fourier_flow import LayeredFourierFlow


def half_space(A: np.ndarray, ecut: float) -> np.ndarray:
  """One integer vector of every pair (n, -n), n != 0, with |G_n|^2 / 2 <= ecut."""
  B = 2.0 * np.pi * np.linalg.inv(A).T
  m = int(np.ceil(np.sqrt(2.0 * ecut) * np.linalg.norm(A, axis=1).max() / (2.0 * np.pi))) + 1
  n = np.stack(np.meshgrid(*[np.arange(-m, m + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
  n = n[0.5 * np.sum((n @ B) ** 2, axis=1) <= ecut + 1e-9]
  first = np.where(n[:, 0] != 0, n[:, 0], np.where(n[:, 1] != 0, n[:, 1], n[:, 2]))
  return n[first > 0]


def build(crystal: str, ecut: float, kind: str, symmetry: bool, rms: float = 0.0, seed: int = 0):
  c = make_crystal(crystal, None, 0)
  A, pos, Z = (np.asarray(x) for x in (c.cell_vectors, c.positions, c.charges))
  W, tau = resolve_space_group_ops(A, pos, Z, ops="layout" if symmetry else "none")
  sites = -pos @ np.linalg.inv(A)
  flow = LayeredFourierFlow(A, W, tau, half_space(A, ecut), n_layers=1,
                            gradient=kind == "potential", fixed_sites=sites)
  if rms > 0.0:
    x = np.random.default_rng(seed).normal(size=flow.n_star)
    flow.coeffs_real.value = jnp.asarray(x * rms / np.sqrt(2.0 * np.sum(x**2)))[None, :]
  return flow


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("out", type=Path)
  ap.add_argument("--crystal", required=True)
  ap.add_argument("--ecut", type=float, required=True)
  ap.add_argument("--kind", choices=("potential", "vector"), required=True)
  ap.add_argument("--symmetry", choices=("on", "off"), required=True)
  ap.add_argument("--rms", type=float, default=0.0)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--like", type=Path, default=None, help="run directory whose config.yaml names the crystal (default: a new one)")
  a = ap.parse_args()
  flow = build(a.crystal, a.ecut, a.kind, a.symmetry == "on", a.rms, a.seed)
  graphdef, params, others = nnx.split(flow, nnx.Param, ...)
  a.out.parent.mkdir(parents=True, exist_ok=True)
  with a.out.open("xb") as f:
    cloudpickle.dump({"graphdef": graphdef, "params": params, "others": others}, f)
  if a.like:
    shutil.copy2(a.like / "config.yaml", a.out.parent / "config.yaml")
  else:
    (a.out.parent / "config.yaml").write_text(f"ground_state:\n  system: {{crystal: {a.crystal}, crystal_file: null, spin: 0, dim: 3}}\n")
  print(f"[make_fourier_map] {a.out}: {a.kind}, symmetry {a.symmetry}, {flow.n_star} parameters, rms {a.rms} bohr")


if __name__ == "__main__":
  main()
