"""The constructed map (examples/make_analytical_map.py): closed form, and the grid is concentrated at every nucleus.

  JAX_PLATFORMS=cpu python -m pytest tests/test_constructed_map.py -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("flax")
import cloudpickle
import fdpw
import flax.nnx as nnx
import jax.numpy as jnp

from fdpw.crystal import make_crystal

ROOT = Path(__file__).resolve().parents[1]
SIGMA, ECUT, ALPHA = 0.6, 6.0, 2.0


@pytest.fixture(scope="module", params=["diamond", "cbn", "sic", "mgo"])
def built(request, tmp_path_factory):
  out = tmp_path_factory.mktemp(request.param) / "state_flow_adapted.pkl"
  subprocess.run([sys.executable, "examples/make_analytical_map.py", request.param, str(ECUT), str(out), "--amp-frac", str(ALPHA),
                  "--sigma", str(SIGMA), "--weighting", "z"], cwd=ROOT, check=True, capture_output=True,
                 env={**os.environ, "PYTHONPATH": str(ROOT), "JAX_PLATFORMS": "cpu"})
  st = cloudpickle.loads(out.read_bytes())
  c = make_crystal(request.param, None, 0)
  return (nnx.merge(st["graphdef"], st["params"], st["others"]), np.asarray(c.cell_vectors, float),
          -np.atleast_2d(np.asarray(c.positions, float)), np.asarray(c.charges, float),
          json.loads((out.parent / "prior_metadata.json").read_text()))


def test_every_nucleus_gets_a_finer_grid(built):
  flow, A, centres, _, _ = built
  M = A / (2 * np.pi)
  J = np.asarray(jax.vmap(jax.jacfwd(flow.forward))(jnp.asarray(centres @ np.linalg.inv(M)))) @ np.linalg.inv(M).T
  assert np.linalg.svd(J, compute_uv=False).max() < 0.9


def test_map_equals_its_closed_form(built):
  """f(xi) = x - lam sum_G G exp(-sigma^2 G^2 / 2) / G^2 sum_a Z_a sin(G.(x - R_a)), lam = alpha / (V K)."""
  flow, A, centres, Z, meta = built
  n = np.stack(np.meshgrid(*[np.arange(-12, 13)] * 3, indexing="ij"), -1).reshape(-1, 3)
  G = 2 * np.pi * n @ np.linalg.inv(A).T
  g2 = np.sum(G * G, -1)
  keep = (g2 > 1e-10) & (g2 <= 2 * ECUT)
  G, g2 = G[keep], g2[keep]
  lam = ALPHA / (abs(np.linalg.det(A)) * meta["raw_curvature_l1"])
  xi = np.random.default_rng(0).uniform(-np.pi, np.pi, (64, 3))
  x = xi @ A / (2 * np.pi)
  s = sum(z * np.sin((x - c) @ G.T) for z, c in zip(Z, centres))
  want = x - lam * (s * np.exp(-0.5 * SIGMA**2 * g2) / g2) @ G
  assert np.max(np.abs(np.asarray(flow.forward(jnp.asarray(xi))) - want)) < 1e-11
