"""A map of tasks/fdpw/lean_run.py as the state_flow.pkl that tasks/fdpw/ground_state_energy.py loads.

  python examples/lean_map_to_pickle.py CRYSTAL MAP.npz OUT_DIR [ECUT]

The star functions of a shell differ between linear algebra libraries: those of the map go with it.
"""

import sys
from pathlib import Path

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from flax import nnx

from fdpw.crystal import read_xyz_crystal
from fdpw.invpot_flow import InvariantPotentialFlow, LayeredPotentialFlow
from fdpw.lean_map import load_map
from fdpw.star_basis import resolve_space_group_ops

name, file, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
c = read_xyz_crystal(name)
theta, (N_pos, V_pos) = load_map(file, c)
A, pos, Z = (np.asarray(x, dtype=np.float64) for x in (c.cell_vectors, c.positions, c.charges))
ops = resolve_space_group_ops(A, pos, Z, ops="layout")
one = InvariantPotentialFlow((3,), jnp.asarray(A), jnp.asarray(pos), jnp.asarray(Z), float(sys.argv[4]) if len(sys.argv) > 4 else 9.0,
                             trainable=True, theta_max=None, hidden=0, ops=ops)
if not np.array_equal(np.asarray(one.N_pos.value), N_pos) or one.V_pos.value.shape != V_pos.shape:
  raise ValueError("the map belongs to another cutoff")
flow = LayeredPotentialFlow.from_one_layer(one, theta.shape[0])
flow.V_pos.value, flow.coeffs_real.value = jnp.asarray(V_pos), jnp.asarray(theta)
graphdef, params, others = nnx.split(flow, nnx.Param, ...)
out.mkdir(parents=True, exist_ok=True)
with (out / "state_flow.pkl").open("wb") as f:
  cloudpickle.dump({"graphdef": graphdef, "params": params, "others": others}, f)
(out / "config.yaml").write_text(f"ground_state:\n  system: {{crystal: {name}, crystal_file: null, spin: 0, dim: 3}}\n")
print(out / "state_flow.pkl", "layers", *theta.shape)
