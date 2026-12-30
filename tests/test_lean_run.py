"""tasks/fdpw/lean_run.py as it is run: programs lowered by the process itself and by children.

  python -m pytest tests/test_lean_run.py -x -q
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path, *args, code=0):
  """The record of a small run."""
  out = tmp_path / "out.json"
  env = os.environ | {"JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT), "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false"}
  r = subprocess.run([sys.executable, "tasks/fdpw/lean_run.py", "--crystal", "diamond", "--n", "8", "--mesh", "2", "--out", str(out), *args],
                     cwd=ROOT, env=env, timeout=600, check=False)
  assert r.returncode == code
  return json.loads(out.read_text(), parse_constant=lambda x: pytest.fail(f"{x} in the record"))


@pytest.mark.parametrize("args", [("--method", "pw"), ("--train", "--layers", "2", "--map-ecut", "6", "--outer-steps", "2")], ids=["pw", "flow"])
def test_children_change_nothing(tmp_path, args):
  a, b = (_run(tmp_path, "--forks", x, "--repeat", "2", *args, *(("--map", str(tmp_path / f"{x}.npz")) if "--train" in args else ())) for x in "02")
  assert abs(a["E"] - b["E"]) < 1e-9
  for r in (a, b):
    assert r["again"][0]["E"] == r["E"] and r["again"][0]["same_map"] and r["again"][0]["converged"]
    assert r["converged"] and r["last_density_residual"] < 1e-4 and 0.0 < r["largest_state_residual_Ha"] < 0.05
  if "--train" in args:
    assert a["map_found"]["crystal"]["steps"] == 2 and a["map_found"]["crystal"]["end"] == "steps"
    r = _run(tmp_path, "--map", str(tmp_path / "2.npz"))
    assert abs(r["E"] - b["E"]) < 1e-7 and r["map_sha256"] == b["map_sha256"] and not r["trained_here"]


def test_not_converged(tmp_path):
  r = _run(tmp_path, "--method", "pw", "--rho-tol", "1e-30", code=1)
  assert not r["converged"] and r["largest_state_residual_Ha"] is None


@pytest.mark.parametrize("args", ["--method pw --train", "--method pw --map x.npz", "--method flow", "--train --steps 0", "--train --map-steps 0",
                                  "--train --rtol 1", "--train --map-rtol -0.1", "--train --n 0", "--train --repeat 0", "--train --e-tol 0", "--train --forks -1",
                                  "--train --dealias 0"])
def test_arguments_that_make_no_sense(args, monkeypatch, capsys):
  spec = importlib.util.spec_from_file_location("lean_run", ROOT / "tasks" / "fdpw" / "lean_run.py")
  m = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(m)
  monkeypatch.setattr(sys, "argv", ["lean_run.py", *args.split()])
  with pytest.raises(SystemExit) as e:
    m.arguments()
  assert e.value.code == 2


def test_maps_belong_to_a_crystal(tmp_path):
  from fdpw.crystal import read_xyz_crystal
  from fdpw.lean_map import load_map, map_digest, save_map

  c, f = read_xyz_crystal("diamond"), tmp_path / "map.npz"
  theta, basis = np.ones((2, 3)), (np.arange(12).reshape(4, 3), np.ones((3, 4), complex))
  save_map(f, theta, basis, c)
  theta1, basis1 = load_map(f, c)
  assert map_digest(theta1, basis1) == map_digest(theta, basis) != map_digest(theta + 1e-15, basis)
  with pytest.raises(ValueError, match="another crystal"):
    load_map(f, read_xyz_crystal("si"))
  for theta1, basis1 in ((theta * np.nan, basis), (theta, (basis[0], basis[1] * np.inf)), (theta, (basis[0] + 0.5, basis[1])),
                         (theta, (basis[0] * np.inf, basis[1]))):
    save_map(f, theta1, basis1, c)
    with pytest.raises(ValueError):
      load_map(f, c)
  np.savez(f, theta=theta, N_pos=basis[0], V_pos=basis[1])
  with pytest.raises(ValueError):
    load_map(f, c)


CHILDREN = """
import os, sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from fdpw.lean_compile import Compiled, Job, Queue
from fdpw.lean_fork import Forks

parent, how, x = os.getpid(), sys.argv[1], np.arange(3.0)

def square(x):
  return jnp.sum(jnp.abs(jnp.fft.fft(x)) ** 2)

def more(x):
  return x + 1.0

f, g = Compiled(square), Compiled(more)

def set_up(queue):
  child = os.getpid() != parent
  if child and how == "dies":
    raise RuntimeError("as the test wants")
  jobs = [Job(f, (x,)), Job(g, (x,))]
  queue.submit(*(jobs[::-1] if child and how == "other order" else jobs))

def tell(*x):
  raise BrokenPipeError("as the test wants")

set_up(Queue(4, Forks(set_up, 2, "cpu", tell if how == "helper gone" else None)))
assert abs(float(f(x)) - 15.0) < 1e-12 and list(g(x)) == [1.0, 2.0, 3.0]
"""


@pytest.mark.parametrize("how", ["works", "dies", "other order", "helper gone"])
def test_children_that_fail(how):
  env = os.environ | {"JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)}
  r = subprocess.run([sys.executable, "-c", CHILDREN, how], cwd=ROOT, env=env, timeout=120, check=True, capture_output=True, text=True)
  assert {"works": not r.stderr, "dies": "has failed" in r.stderr, "other order": "lowered again" in r.stderr,
          "helper gone": "BrokenPipeError" in r.stderr}[how], r.stderr


def test_timing_table(tmp_path):
  """examples/lean_timing.py with two rounds of a small case, then with records that must not enter."""
  d, cases = tmp_path / "runs", tmp_path / "cases.txt"
  cases.write_text("diamond pw 8   # small\n")

  def timing(what, *args):
    env = os.environ | {"JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "examples/lean_timing.py", what, str(d), "--list", str(cases), "--mesh", "2", "--again", "1", *args],
                       cwd=ROOT, env=env, timeout=300, check=False, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr

  assert timing("run", "--rounds", "2") == (0, "diamond_pw_N8_0 ok\ndiamond_pw_N8_1 ok\ndiamond_pw_N8_again ok\n", "")
  assert timing("run", "--rounds", "2") == (0, "", "")
  code, out, err = timing("table", "--rounds", "2")
  assert code == 0 and not err and out.splitlines()[1].split()[:5] == ["diamond", "pw", "8", "169", "2"]
  assert timing("table", "--rounds", "2", "--latex")[0] == 0
  code, out, err = timing("table", "--rounds", "3")
  assert code == 1 and err == "diamond_pw_N8_2: missing\n"
  f, warm = d / "diamond_pw_N8_0.json", d / "diamond_pw_N8_again.json"
  good, last = json.loads(f.read_text()), json.loads(warm.read_text())
  for change, what, runs in (({"converged": False, "E": None}, "not converged", "1"), ({"E": good["E"] + 1e-3}, "no row", None),
                             ({"device": "x"}, "differ in device", None), ({"code": "x"}, "differ in code", None),
                             ({"settings": good["settings"] | {"e_tol": 1e-3}}, "differ in e_tol", None),
                             ({"settings": good["settings"] | {"method": "flow", "train": True}}, "other settings", "1"),
                             ({"driver": "1.2", "kernel_cache_of_this_run": False}, "earlier run", "1")):
    f.write_text(json.dumps(good | change))
    code, out, err = timing("table", "--rounds", "2")
    assert code == 1 and what in err
    assert [x.split()[4] for x in out.splitlines()[1:]] == ([runs] if runs else [])
  f.write_text(json.dumps(good))
  warm.write_text(json.dumps(last | {"again": [last["again"][0] | {"converged": False}]}))
  assert timing("run", "--rounds", "2") == (0, "diamond_pw_N8_again ok\n", "")
  f.write_text(json.dumps(good | {"code": "x"}))
  assert timing("run", "--rounds", "2")[0] == 1
