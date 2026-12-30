"""Wall times of tasks/fdpw/lean_run.py for plane waves, plane waves with the ANC potential, the analytical map and the flow.

  python examples/lean_timing.py run DIR            every case 5 times, each time a new process with an empty compilation
                                                    cache, and once with 3 more calculations in the same process
  python examples/lean_timing.py table DIR          medians, ranges, errors; what is missing or wrong goes to stderr
  python examples/lean_timing.py table DIR --latex

All methods go through the same program and settings. A time runs from the start of the interpreter to the converged k-mesh
run; for the flow it contains the optimization of the map from nothing. The cases follow each other on one GPU, one
round after the other, so a slow drift of the machine meets all methods alike. Every record names its program, machine and
settings: a table is made from records that share them, and a record that failed any of its tests is left out.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

REFERENCE = {"diamond": -76.165989027688, "cbn": -79.658850123196, "sic": -327.50548327555, "mgo": -275.33746007034,
             "si": -578.80499643776}
NAME = {"diamond": "Diamond", "cbn": "c-BN", "sic": "3C-SiC", "mgo": "MgO", "si": "Silicon"}
METHOD = {"pw": "PW", "anc": "PW, ANC", "analytical": "Analytical", "flow": "Flow"}
SAME = 1e-7
FLOW_N = {"diamond": 20, "cbn": 20, "sic": 24, "mgo": 20, "si": 32}


def cases(path):
  """(crystal, method, N): the lines of a file, or those of the table."""
  if path:
    lines = [x.split("#")[0].split() for x in Path(path).read_text().splitlines()]
    return [(c, m, int(n)) for c, m, n in filter(None, lines)]
  return [(c, m, n) for c in FLOW_N for m, n in (("pw", 48), ("anc", 48), ("analytical", 32), ("flow", FLOW_N[c]))]


def rounds(a) -> list:
  return [*range(a.rounds), *(["again"] if a.again else [])]


def options(a, case, r) -> dict:
  """The settings that the record of this case and round must have."""
  c, m, n = case
  return {"crystal": c, "method": m, "n": n, "mesh": a.mesh, "train": m == "flow", "repeat": a.again + 1 if r == "again" else 1}


def problems(d, want) -> list:
  """What is wrong with the record d by itself; want: its `options`."""
  s, out = d["settings"], []
  if any(s[k] != x for k, x in want.items()):
    return ["other settings"]
  if d["driver"] and not d["kernel_cache_of_this_run"]:
    out.append("kernels from an earlier run")
  if len(d["again"]) != want["repeat"] - 1:
    out.append(f"{len(d['again'])} of {want['repeat'] - 1} calculations without compilation")
  for x in (d, *d["again"]):
    if not x["converged"]:
      out.append("not converged")
      continue
    if d["converged"] and abs(x["E"] - d["E"]) > SAME:
      out.append("its calculations give different energies")
    if want["train"]:
      m = x["map_found"]
      if m["crystal"]["end"] != "stop" or m["failed SCFs"]:
        out.append(f"optimization of the map: end '{m['crystal']['end']}', failed SCFs {m['failed SCFs']}")
      if not x.get("same_map", True):
        out.append("its calculations give different maps")
  if want["train"] and not (d["smallest_singular_value"] or 0.0) >= s["limit"] - 1e-6:
    out.append("map below its limit")
  return out


def common(d) -> dict:
  """What the records of one table share: program, machine, settings that no case changes."""
  own = ("crystal", "method", "n", "train", "repeat", "out", "map", "dealias")
  return ({k: d[k] for k in ("code", "python", "jax", "jaxlib", "device", "driver", "cpus", "XLA_FLAGS")}
          | {k: x for k, x in d["settings"].items() if k not in own})


def run(a):
  """The records DIR/<crystal>_<method>_N<n>_<round>.json; the round `again` has the calculations without compilation."""
  out, failed, program = Path(a.dir), 0, Path(__file__).resolve().parents[1] / "tasks" / "fdpw" / "lean_run.py"
  out.mkdir(parents=True, exist_ok=True)
  sys.path.insert(0, str(program.parent))
  from lean_run import code_digest

  code = code_digest()
  for f in out.glob("*.json"):
    if json.loads(f.read_text()).get("code") != code:
      sys.exit(f"{f} is not from this version of the program")
  outside = ("JAX_", "XLA_", "TF_", "CUDA_CACHE", "OPENBLAS_", "OMP_", "MKL_")
  env = {k: v for k, v in os.environ.items() if k == "JAX_PLATFORMS" or not k.startswith(outside)}
  for r in rounds(a):
    for case in cases(a.list):
      name, o = out / "{}_{}_N{}_{}".format(*case, r), options(a, case, r)
      record = Path(f"{name}.json")
      if record.exists():
        if not problems(json.loads(record.read_text()), o):
          continue
        record.unlink()
      command = [sys.executable, str(program), "--out", str(record)]
      for k, x in o.items():
        command += (["--train", "--map", f"{name}.npz"] if x else []) if k == "train" else [f"--{k}", str(x)]
      with open(f"{name}.log", "w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False, env=env).returncode
      failed += status != 0
      print(name.name, "ok" if status == 0 else f"FAILED ({status})", flush=True)
  return int(failed > 0)


def summary(a) -> tuple:
  """(one dict per case: medians and ranges in seconds, memory in GB, error in meV/atom; what is missing or wrong)."""
  good, bad, rows = {}, [], []
  for case in cases(a.list):
    for r in rounds(a):
      f = Path(a.dir) / "{}_{}_N{}_{}.json".format(*case, r)
      d = json.loads(f.read_text()) if f.exists() else None
      x = ["missing"] if d is None else problems(d, options(a, case, r))
      if x:
        bad += [f"{f.stem}: {y}" for y in x]
      else:
        good.setdefault(case, {})[r] = d
  shared = [common(d) for runs in good.values() for d in runs.values()]
  mixed = [k for k in (shared[0] if shared else ()) if any(x[k] != shared[0][k] for x in shared)]
  if mixed:
    return [], [*bad, f"no table from records that differ in {', '.join(mixed)}"]
  for (c, m, n), runs in good.items():
    energy = [d["E"] for d in runs.values()]
    if max(energy) - min(energy) > SAME or len({d["settings"]["dealias"] for d in runs.values()}) > 1:
      bad.append(f"{c} {m} {n}: runs with different energies or product grids, no row")
      continue
    again, runs = runs.pop("again", None), list(runs.values())
    if not runs:
      continue
    total, memory = [d["seconds"] for d in runs], [d["peak_memory_GB"] for d in runs]
    row = {"crystal": c, "method": m, "n": n, "runs": len(runs), "E": energy[0], "spread": max(energy) - min(energy),
           "total": statistics.median(total), "low": min(total), "high": max(total), "memory": None if None in memory else max(memory),
           "basis": runs[0]["basis"], "limit": runs[0]["smallest_singular_value"], "residual": runs[0]["largest_state_residual_Ha"],
           "error": (energy[0] - REFERENCE[c]) * 27211.386245988 / 2.0 if a.mesh == 10 else None}
    if m == "flow":
      row["map"] = statistics.median(d["stages"]["map"] for d in runs)
      row["rest"] = statistics.median(d["seconds"] - d["stages"]["map"] for d in runs)
    if again:
      row["again"] = statistics.median(x["end"] for x in again["again"])
      if m == "flow":
        row["map again"] = statistics.median(x["map"] for x in again["again"])
    rows.append(row)
  return rows, bad


def table(a):
  rows, bad = summary(a)
  for x in bad:
    print(x, file=sys.stderr)
  num = lambda x, f: format(x, f) if x is not None else "-"
  if a.latex:
    last = None
    for r in rows:
      if last not in (None, r["crystal"]):
        print("\\midrule")
      first, m, e = NAME[r["crystal"]] if r["crystal"] != last else "", r.get("map"), r["error"]
      cells = [f"${r['n']}$", f"${m:.1f}$" if m else "--", f"${r.get('rest', r['total']):.1f}$", f"${r['total']:.1f}$",
               f"${r['again']:.2f}$" if "again" in r else "--", f"${num(r['memory'], '.1f')}$",
               "--" if e is None else f"${e:.{0 if e >= 100 else 1}f}$"]
      print(f"{first} & {METHOD[r['method']]} & " + " & ".join(cells) + "\\\\")
      last = r["crystal"]
    return int(bool(bad))
  print(f"{'crystal':8s} {'method':10s} {'N':>3s} {'basis':>6s} {'runs':>4s} {'map':>6s} {'total':>6s} {'(least - most)':>15s} "
        f"{'compiled: map':>13s} {'total':>6s} {'GB':>6s} {'E / Ha':>16s} {'spread':>8s} {'meV/atom':>10s} {'s_min':>7s} {'residual':>8s}")
  for r in rows:
    print(f"{r['crystal']:8s} {r['method']:10s} {r['n']:3d} {r['basis']:6d} {r['runs']:4d} {num(r.get('map'), '.2f'):>6s} "
          f"{r['total']:6.2f} {'(%.2f - %.2f)' % (r['low'], r['high']):>15s} {num(r.get('map again'), '.3f'):>13s} "
          f"{num(r.get('again'), '.3f'):>6s} {num(r['memory'], '.2f'):>6s} {r['E']:16.10f} {r['spread']:8.1e} {num(r['error'], '.1f'):>10s} "
          f"{num(r['limit'], '.4f'):>7s} {num(r['residual'], '.1e'):>8s}")
  return int(bool(bad))


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("command", choices=["run", "table"])
  p.add_argument("dir")
  p.add_argument("--list", default=None, help="file with lines `crystal method N` instead of the cases of the table")
  p.add_argument("--rounds", type=int, default=5)
  p.add_argument("--again", type=int, default=3)
  p.add_argument("--mesh", type=int, default=10)
  p.add_argument("--latex", action="store_true")
  a = p.parse_args()
  sys.exit(run(a) if a.command == "run" else table(a))


if __name__ == "__main__":
  main()
