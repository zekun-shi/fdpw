"""Ground state of a crystal in one process: optimize the map at Gamma, then run the k-mesh.

  python tasks/fdpw/lean_run.py --crystal sic --n 24 --mesh 10 --train
  python tasks/fdpw/lean_run.py --crystal sic --n 48 --mesh 10 --method pw

Every line carries the seconds since the start of the interpreter. The kernels and the
discretization are described in fdpw/lean.py and fdpw/lean_solver.py.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import glob
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path


def seconds_since_start() -> float:
  """Seconds since this process started (Linux)."""
  with open("/proc/self/stat") as f:
    ticks = int(f.read().rsplit(")", 1)[1].split()[19])
  with open("/proc/uptime") as f:
    return float(f.read().split()[0]) - ticks / os.sysconf("SC_CLK_TCK")


_T0 = time.perf_counter() - seconds_since_start()


def now() -> float:
  return time.perf_counter() - _T0


def log(*a):
  print(f"[{now():8.2f}]", *a, flush=True)


def wake_driver():
  """Starts the CUDA driver in a process of its own, which lives until we end. Returns the function that writes a line
  to it: see make_plans.

  cuInit takes 0.5 s, but 0.03 s while another process has done it. It is done here next to the import of
  jax, and not by a thread: the children that trace are made from a process without threads."""
  lines, ours = os.pipe()
  pid = os.fork()
  if pid == 0:
    os.close(ours)
    try:
      ctypes.CDLL("libcuda.so.1").cuInit(0)
      with open(lines) as f:
        make_plans(f)
    except OSError:
      pass
    finally:
      os._exit(0)
  os.close(lines)

  def stop():
    os.close(ours)
    os.waitpid(pid, 0)

  def tell(*x):
    try:
      os.write(ours, (" ".join(map(str, x)) + "\n").encode())
    except OSError:
      pass

  atexit.register(stop)
  return tell


def make_plans(lines):
  """Makes a cuFFT plan for every `type, bytes of a number of the input, lengths` in the lines, once the line `start` has come.

  cuFFT compiles a kernel for every type and length when it makes a plan, 0.02 s each, one after the other, and the
  driver keeps it in CUDA_CACHE_PATH. Made in this process while the programs compile, the kernels are there for
  the first runs."""
  kinds = {("FFT", 8): 0x29, ("IFFT", 8): 0x29, ("RFFT", 4): 0x2a, ("IRFFT", 8): 0x2c,
           ("FFT", 16): 0x69, ("IFFT", 16): 0x69, ("RFFT", 8): 0x6a, ("IRFFT", 16): 0x6c}
  before = list(itertools.takewhile(lambda x: x != "start\n", lines))
  lib, done = ctypes.CDLL("libcufft.so.12"), set()
  for line in itertools.chain(before, lines):
    kind, size, *n = line.split()
    key = kinds[kind, int(size)], *map(int, n)
    if key in done:
      continue
    done.add(key)
    plan, work = ctypes.c_int(), ctypes.c_size_t()
    error = (lib.cufftCreate(ctypes.byref(plan))
             or lib.cufftSetAutoAllocation(plan, 0)
             or lib.cufftMakePlanMany(plan, len(n), (ctypes.c_int * len(n))(*key[1:]), None, 1, 0, None, 1, 0, key[0], 2,
                                      ctypes.byref(work)))
    if error:
      print(f"cuFFT error {error} for the plan {line.strip()}: the first runs make the plans", file=sys.stderr, flush=True)
      return


def start_runtime(helper=None, no_driver=None):
  """The GPU runtime of jax. Afterwards the helper of wake_driver may start with its plans, and the processes that XLA
  starts find the empty libcuda.so.1 in the directory `no_driver`: nvlink, which joins the kernels of a program,
  starts the driver, 0.05 s or more each time, and does not need it."""
  import jax

  log("devices", jax.devices())
  if helper:
    helper("start")
  if no_driver:
    os.environ["LD_LIBRARY_PATH"] = no_driver + ":" + os.environ.get("LD_LIBRARY_PATH", "")


def cpu_ticks() -> dict:
  """Clock ticks that every CPU has been busy since the machine started."""
  with open("/proc/stat") as f:
    lines = [x[3:].split() for x in f if x[:3] == "cpu" and x[3].isdigit()]
  return {int(x[0]): sum(int(x[i]) for i in (1, 2, 3, 6, 7, 8)) for x in lines}


def gpu_cpus() -> set:
  """The CPUs next to the first GPU that has a device file here."""
  for name in sorted(glob.glob("/proc/driver/nvidia/gpus/*/information")):
    with open(name) as f:
      minor = re.search(r"Device Minor:\s*(\d+)", f.read())
    if minor and os.path.exists("/dev/nvidia" + minor[1]):
      with open(f"/sys/bus/pci/devices/{name.split('/')[-2].lower()}/local_cpulist") as f:
        ends = [x.split("-") for x in f.read().split(",")]
      return {c for x in ends for c in range(int(x[0]), int(x[-1]) + 1)}
  return set()


def limit_cpus(before: dict):
  """Keep this process on as many CPUs as the quota of the container allows, near the GPU, the least busy
  since before = cpu_ticks(). Libraries start a thread for every CPU they see; with a
  smaller quota these are throttled. Threads and processes inherit the choice: to be called before they start."""
  try:
    with open("/sys/fs/cgroup/cpu.max") as f:
      quota, period = f.read().split()
    seen, count = os.sched_getaffinity(0), int(quota) // int(period)
    if 0 < count < len(seen):
      near, busy = gpu_cpus(), cpu_ticks()
      order = sorted(seen, key=lambda c: (c not in near, busy[c] - before[c], c))
      os.sched_setaffinity(0, order[:count])
  except (OSError, ValueError, KeyError):
    pass


def gpu_settings() -> str:
  """Environment of the runtime, to be set before jax is imported; what the caller set wins. Returns a directory of
  this run, removed at its end.

  BLAS on one thread: our matrices on the host are small.

  Compilation: no trial runs of alternative kernels, LLVM in parallel, matrix products by cuBLAS and not by kernels that
  XLA would make for them. cuFFT compiles its kernels when
  a plan is made and the driver keeps them in CUDA_CACHE_PATH. Where the default directory cannot be
  written every transform of every program compiles again (23 ms per dimension), so a run uses its own."""
  os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
  os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
  flags = ("--xla_gpu_autotune_level=0 --xla_gpu_enable_llvm_module_compilation_parallelism=true "
           "--xla_gpu_force_compilation_parallelism=8 --xla_gpu_enable_triton_gemm=false")
  os.environ["XLA_FLAGS"] = flags + " " + os.environ.get("XLA_FLAGS", "")
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  d = tempfile.mkdtemp(prefix="lean_run.", dir="/dev/shm" if os.access("/dev/shm", os.W_OK) else None)
  atexit.register(shutil.rmtree, d, ignore_errors=True)
  os.environ.setdefault("CUDA_CACHE_PATH", d)
  open(os.path.join(d, "libcuda.so.1"), "w").close()
  return d


def kpoints(crystal, mesh: int):
  """Irreducible points of a Gamma-centred mesh in the coordinate xi, and their weights."""
  import numpy as np

  if mesh == 1:
    return np.zeros((1, 3)), np.ones(1)
  import spglib

  from fdpw.symmetry_grid import canonical_kpoint_images

  A = np.asarray(crystal.cell_vectors, dtype=np.float64)
  cell = (A, np.asarray(crystal.positions) @ np.linalg.inv(A), np.asarray(crystal.charges))
  point, grid = spglib.get_ir_reciprocal_mesh([mesh] * 3, cell, is_shift=[0, 0, 0], is_time_reversal=True, symprec=1e-5)
  first, count = np.unique(point, return_counts=True)
  return canonical_kpoint_images(np.mod(grid[first], mesh) / mesh, 2.0 * np.pi * np.linalg.inv(A).T), count / point.size


def imports(fast: bool = True):
  """All modules of a run, see fdpw.lean_fork; fast: jax traces the functions of jax.numpy without programs of their own."""
  import jax

  jax.config.update("jax_enable_x64", True)
  import jax._src.hijax
  import jax.experimental.multihost_utils
  import jax.scipy.special

  from fdpw import fast_trace

  if fast:
    fast_trace.install()


def set_up(a, c, queue, log=lambda *x: None):
  """Problems and maps of the run a for the crystal c, made on the host by numpy. All programs go to `queue`: the
  children of lean_fork come through here as well, so nothing may depend on the results of a program."""
  import numpy as np

  from fdpw.lean_solver import Problem
  from fdpw.star_basis import _build_invariant_star_basis, resolve_space_group_ops

  A, pos, Z = (np.asarray(x, dtype=np.float64) for x in (c.cell_vectors, c.positions, c.charges))
  ops = resolve_space_group_ops(A, pos, Z, ops="layout")
  opts = dict(dealias=a.dealias, ops=ops, inner=a.inner, prepare=False)
  s = types.SimpleNamespace(basis=None, theta=None, q=None, atoms=None, lim=None, obj=None)
  log("operations", ops[0].shape[0])
  if a.train:
    from fdpw.lean_atoms import AtomObjective
    from fdpw.lean_map import MapObjective
    from fdpw.lean_opt import Limit

    s.basis = _build_invariant_star_basis(A, ops[0], ops[1], a.map_ecut)[:2]
    theta0 = np.zeros((a.layers, s.basis[1].shape[0]))
    s.q = q = Problem(c, a.n, kpts=np.zeros((1, 3)), weights=np.ones(1), basis=s.basis, **opts)
    s.atoms = None
    if a.start == "atoms":
      s.atoms = AtomObjective(q, theta0.shape)
      queue.submit(*s.atoms.jobs().values(), run=False)
    s.lim = Limit(q, a.layers, a.limit)
    queue.submit(s.lim.job(), run=False)
    s.p = q.at_kpoints(*kpoints(c, a.mesh))
    j, k = q.jobs(theta0), s.p.jobs(theta0)
    queue.submit(k["eigen"], run=False)
    queue.submit(*(j[x] for x in ("eigen", "potential", "energy", "xc", "first", "change", "local", "density", "stress")))
    q.prepare(queue)
    describe(q, log)
    j = q.jobs(theta0)
    queue.submit(*(j[x] for x in ("geometry", "external", "pull", "pull_ext")))
    s.obj = MapObjective(q, layers=a.layers, steps=a.map_steps, rtol=a.map_rtol, log=log if a.verbose else None, atoms=s.atoms)
    s.e_nn, m = s.obj.e_nn, s.obj.jobs()
    if s.atoms is None:
      queue.submit(m["curvature"])
    queue.submit(m["transport"], j["atoms"], j["grid"], j["atom_density"])
    queue.submit(k["atoms"], k["first"], k["change"], k["density"], run=False)
  else:
    if a.method == "analytical":
      s.basis = _build_invariant_star_basis(A, ops[0], ops[1], a.map_ecut)[:2]
      s.theta = np.zeros((1, s.basis[1].shape[0]))
    elif a.method == "flow":
      from fdpw.lean_map import load_map

      s.theta, s.basis = load_map(a.map, c)
    k, w = kpoints(c, a.mesh)
    s.p = p = Problem(c, a.n, kpts=k, weights=w, basis=s.basis, anc=2.0 if a.method == "anc" else None, **opts)
    j = p.jobs(s.theta)
    queue.submit(j["eigen"], j["first"], j["change"], j["density"], run=False)
    queue.submit(j["xc"], j["potential"], j["local"], j["atoms"], j["atom_density"])
    p.prepare(queue, once=True)
    if s.basis is not None:
      j = p.jobs(s.theta)
      queue.submit(j["geometry"], j["external"], j["grid"])
    describe(p, log)
    s.e_nn = p.nuclear_energy()
  return s


def arguments(add=lambda parser: None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--crystal", default="diamond")
  p.add_argument("--n", type=int, default=20, help="points per axis of the orbital basis")
  p.add_argument("--mesh", type=int, default=10, help="k-points per axis of the final run")
  p.add_argument("--method", choices=["flow", "pw", "anc", "analytical"], default="flow",
                 help="pw: plane waves; anc: these with the analytic norm-conserving potential; analytical: a constructed map")
  p.add_argument("--map", default=None, help="npz file of a trained map: written with --train, read otherwise")
  p.add_argument("--train", action="store_true", help="optimize the map at Gamma first")
  p.add_argument("--layers", type=int, default=4)
  p.add_argument("--map-ecut", type=float, default=9.0, help="cutoff of the map in Ha")
  p.add_argument("--limit", type=float, default=0.01, help="compression limit")
  p.add_argument("--start", choices=["atoms", "layer"], default="atoms", help="the map of free atoms, or the first layer alone")
  p.add_argument("--first-steps", type=int, default=30, help="most steps of the first layer alone")
  p.add_argument("--atom-mev", type=float, default=50.0, help="free atoms: stop at a fall of less than X meV/atom in 10 steps")
  p.add_argument("--outer-steps", type=int, default=120)
  p.add_argument("--stop", default="10.0,3", help="stop when the energy falls by less than X meV/atom in Y steps")
  p.add_argument("--map-steps", type=int, default=12, help="eigensolver steps per SCF iteration of the map loop")
  p.add_argument("--map-rtol", type=float, default=0.1)
  p.add_argument("--threads", type=int, default=32, help="functions that compile side by side")
  p.add_argument("--forks", type=int, default=8, help="child processes that trace; 0: this process does, in the plain way of jax")
  p.add_argument("--verbose", action="store_true")
  p.add_argument("--dealias", type=float, default=None, help="product grid in units of n (default: 3, plane waves 2)")
  p.add_argument("--inner", type=int, default=None, help="CG steps of the preconditioner (default: by the problem)")
  p.add_argument("--steps", type=int, default=24)
  p.add_argument("--rtol", type=float, default=0.1)
  p.add_argument("--eta", type=float, default=0.1)
  p.add_argument("--beta", type=float, default=0.7)
  p.add_argument("--e-tol", type=float, default=1e-6, help="stop at a change of the energy below X Ha ...")
  p.add_argument("--rho-tol", type=float, default=1e-4, help="... and a residual of the density below X per electron")
  p.add_argument("--repeat", type=int, default=1, help="calculate X times: from the second time on without start and compilation")
  p.add_argument("--out", default=None)
  add(p)
  a = p.parse_args()
  if a.dealias is None:
    a.dealias = 2.0 if a.method in ("pw", "anc") else 3.0
  if a.method != "flow" and (a.train or a.map):
    p.error("--train and --map are for --method flow")
  if a.method == "flow" and not (a.train or a.map):
    p.error("--method flow: --train to optimize a map, or --map FILE")
  for k in ("n", "mesh", "layers", "outer_steps", "map_steps", "steps", "threads", "repeat", "map_ecut", "dealias", "e_tol", "rho_tol", "beta"):
    if not getattr(a, k) > 0:
      p.error(f"--{k.replace('_', '-')} must be positive")
  if a.forks < 0:
    p.error("--forks must not be negative")
  for k in ("rtol", "map_rtol", "eta", "limit"):
    if not 0.0 <= getattr(a, k) < 1.0:
      p.error(f"--{k.replace('_', '-')} must be at least 0 and below 1")
  return a


def main():
  a = arguments()
  own = gpu_settings()
  ticks, cpu = cpu_ticks(), os.environ.get("JAX_PLATFORMS") == "cpu"
  helper = None if cpu else wake_driver()
  imports(a.forks > 0)
  import jax

  from fdpw.crystal import read_xyz_crystal
  from fdpw.lean_compile import Queue
  from fdpw.lean_fork import Forks

  c = read_xyz_crystal(a.crystal)
  limit_cpus(ticks)
  log("imports, crystal", a.crystal, " CPUs", len(os.sched_getaffinity(0)))
  forks = Forks(lambda queue: set_up(a, c, queue), a.forks, "cpu" if cpu else "cuda", helper) if a.forks else None
  threading.Thread(target=start_runtime, args=(helper, own)).start()
  sys.setswitchinterval(2e-4)
  s = set_up(a, c, Queue(a.threads, forks), log)
  log("set-up done, k-points", s.p.nk)
  for x in (s.q, s.p, s.atoms, s.lim, s.obj):
    if x is not None:
      x.to_device()
  log("arrays on the device")
  import numpy as np

  p = s.p

  def calculate(first=True):
    """The map, if the method has one to find, then the k-mesh run with it: (result, map, how the map was found, fields of
    the map, end of every stage in seconds)."""
    theta, how, at = s.theta, None, {}
    if a.train:
      from fdpw.lean_map import save_map, train

      tol, window = a.stop.split(",")
      theta, _, how = train(s.obj, s.lim, atoms=s.atoms, first_steps=a.first_steps, atom_mev=a.atom_mev, steps=a.outer_steps,
                            stop_mev=float(tol), stop_steps=int(window), log=log, trace=log if a.verbose else None)
      if a.map and first:
        save_map(a.map, theta, s.basis, c, n=a.n, limit=a.limit)
      at["map"] = now()
      log("map_saved, peak memory GB", peak_memory())
    elif a.method == "analytical":
      from fdpw.lean_baselines import analytical_map

      theta, how = analytical_map(p, s.basis)
      log(f"analytical map: amplitude {how['amplitude']}, smallest eigenvalue {how['smallest_eigenvalue']:.4f}")
    p.finish()
    geo = p.geometry(theta)
    X, zD = p.start(theta)
    jax.block_until_ready(X)
    at["start of the mesh"] = now()
    log("start of the k-mesh run")
    r = p.scf(geo, zD, X, e_nn=s.e_nn, e_tol=a.e_tol, rho_tol=a.rho_tol, steps=a.steps, rtol=a.rtol, eta=a.eta,
              beta=a.beta, log=log)
    at["end"] = now()
    log(f"{'scf_converged' if r['converged'] else 'NOT CONVERGED'} E {r['E']:.10f} Ha, iterations {r['iterations']}, "
        f"eigensolver steps {r['eig_steps']}, Poisson steps {r['pcg']}")
    return r, theta, how, geo, at

  begin = now()
  r, theta, how, geo, at = calculate()
  memory = peak_memory()
  log("peak memory GB", memory)
  again = []
  for i in range(1, a.repeat):
    t = now()
    x, z, report, _, t1 = calculate(False)
    again.append({"E": x["E"], "converged": x["converged"], "same_map": bool(np.array_equal(z, theta)), "map_found": report,
                  **{k: v - t for k, v in t1.items()}})
    log(f"calculated again in {again[-1]['end']:.3f} s")
  if a.out:
    low = None
    if theta is not None:
      from fdpw.lean_map import map_digest
      from fdpw.lean_opt import Limit

      low = float((s.lim or Limit(p, len(theta), a.limit))(np.asarray(theta).reshape(-1)).low)
      if a.method == "flow" and low < a.limit - 1e-6:
        log(f"NOTE the smallest singular value {low:.4f} of the map is below the limit {a.limit}")
    import jaxlib

    record = {"crystal": a.crystal, "method": a.method, "trained_here": a.train, "E": r["E"], "converged": r["converged"],
              "seconds": at["end"], "stages": {"set-up": begin, **at}, "again": again,
              "peak_memory_GB": memory,
              "iterations": r["iterations"], "eigensolver_steps": r["eig_steps"], "poisson_steps": r["pcg"],
              "last_dE": r["dE"], "last_density_residual": r["drho"], "last_poisson_residual": r["poisson"],
              "largest_state_residual_Ha": p.residual(geo, r) if r["converged"] else None,
              "basis": p.G.shape[0], "orbital_grid": p.m, "product_grid": p.F, "k_points": p.nk,
              "smallest_singular_value": low, "map_found": how, "map_parameters": 0 if theta is None else int(np.size(theta)),
              "map_sha256": None if theta is None else map_digest(theta, s.basis),
              "code": code_digest(), "python": sys.version, "device": jax.devices()[0].device_kind, "driver": driver_version(), "jax": jax.__version__, "jaxlib": jaxlib.__version__,
              "cpus": len(os.sched_getaffinity(0)), "XLA_FLAGS": os.environ.get("XLA_FLAGS"),
              "kernel_cache_of_this_run": os.environ.get("CUDA_CACHE_PATH") == own, "settings": vars(a)}
    record = json.dumps(finite(record), indent=1, allow_nan=False)
    with open(a.out, "w") as f:
      f.write(record)
  if not (r["converged"] and all(x["converged"] for x in again)):
    sys.exit(1)


def code_digest() -> str:
  """sha256 of the sources of a run."""
  root, h = Path(__file__).resolve().parents[2], hashlib.sha256()
  for f in [*sorted((root / "fdpw").rglob("*.py")), Path(__file__)]:
    h.update(f.read_bytes())
  return h.hexdigest()


def finite(x):
  """x with None for numbers that JSON does not have."""
  if isinstance(x, dict):
    return {k: finite(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [finite(v) for v in x]
  return None if isinstance(x, float) and not math.isfinite(x) else x


def driver_version():
  try:
    with open("/proc/driver/nvidia/version") as f:
      return re.search(r"\s(\d+\.\d+[.\d]*)\s", f.read())[1]
  except (OSError, TypeError):
    return None


def peak_memory():
  """Most memory in GB that jax had in use on the first device, or None where it does not count."""
  import jax

  stats = jax.devices()[0].memory_stats() or {}
  return round(stats["peak_bytes_in_use"] / 1e9, 2) if "peak_bytes_in_use" in stats else None


def describe(p, log):
  log("problem: basis", p.G.shape[0], "bands", p.nb, "orbital grid", p.m, "product grid", p.F, "stars", p.stars.size,
      "V_ext points", 0 if p.uniform else p.S["x"].shape[0])


if __name__ == "__main__":
  main()
