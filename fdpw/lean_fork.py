"""Programs traced and lowered in forked processes.

Tracing and lowering hold the interpreter lock: the programs of a run take seconds one after the other,
while XLA compiles them side by side. `Forks` makes children right after the imports, before there are
threads. Every child goes through the same set-up as the parent (numpy, and jax on the CPU platform) with
a queue that lowers its share of the programs for the GPU and sends the StableHLO modules. The parent
compiles them and never traces the programs. Children and parent submit the same programs in the same
order; a module comes with the name and the argument types of its function, and the parent lowers a
program itself when they differ, or when no child has done it.

A child should find every module imported and every file read: when processes open the same file on NFS
4.1 at the same time, one of them can wait five seconds for a reply out of order.
"""

from __future__ import annotations

import os
import pickle
import struct
import sys
import threading
import time
import traceback
from concurrent.futures import Future

import jax
import numpy as np
from jax._src import compiler, core, stages, xla_bridge
from jax._src.interpreters import mlir, pxla

from fdpw.lean_compile import abstract

MOST = 100
TIMES = []


def signature(job) -> tuple:
  """What tells the programs of a run apart: name of the function, shapes and types of the arguments."""
  return job.f.__name__, *((x.shape, x.dtype) if hasattr(x, "shape") else x for x in jax.tree.leaves(abstract(job.args)))


def lower(job, platform: str):
  """((StableHLO module, shapes of the results), Fourier transforms) of a lean_compile.Job, for another platform than ours."""
  f = jax.jit(job.f.fun, keep_unused=True).trace(*abstract(job.args))
  low = f.lower(lowering_platforms=(platform,))
  out = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in low._lowering.compile_args["global_out_avals"]]
  return (mlir.module_to_bytecode(low._lowering.stablehlo()), jax.tree.unflatten(low.out_tree, out)), transforms(f.jaxpr.jaxpr)


def transforms(jaxpr) -> set:
  """(type, bytes of a number of the input, lengths...) of the Fourier transforms in a jaxpr."""
  out = set()
  for e in jaxpr.eqns:
    if e.primitive.name == "fft":
      out.add((e.params["fft_type"].name, e.invars[0].aval.dtype.itemsize, *e.params["fft_lengths"]))
    for p in e.params.values():
      for x in p if isinstance(p, (tuple, list)) else (p,):
        x = getattr(x, "jaxpr", x)
        if hasattr(x, "eqns"):
          out |= transforms(x)
  return out


class Module:
  """What jax.jit(f).lower(*args) gives for a job, made from the result of `lower`.

  `compile` hands the module to the compiler as it is and makes the function that calls the executable. The
  public way would lower a function with the same arguments and results again: 20 ms with the interpreter lock for
  every program. This uses the insides of jax 0.8; a Queue without children does not."""

  def __init__(self, job, module: bytes, out):
    self.name, self.args, self.module, self.out = job.f.__name__, abstract(job.args), module, out

  def compile(self):
    (x, tree), (y, out) = jax.tree.flatten((self.args, {})), jax.tree.flatten(self.out)
    x, y = [core.shaped_abstractify(a) for a in x], [core.shaped_abstractify(a) for a in y]
    device = jax.local_devices()[0]
    client, one = device.client, jax.sharding.SingleDeviceSharding(device)
    options = compiler.get_compile_options(1, 1, np.array([[device]]), backend=client)
    program = client.compile_and_load(self.module, [device], options)
    program = pxla.UnloadedMeshExecutable(
        program, pxla._create_device_list((device,)), client, x, [one] * len(x), y, [one] * len(y), False, self.name, [], [], [],
        [], set(range(len(x))), None, False, [None] * len(x), [None] * len(x), [None] * len(y), None, None).load()
    return stages.Compiled(program, [], stages.make_args_info(tree, x, ()), out, no_kwargs=True)


def _write(fd, x):
  x = pickle.dumps(x, protocol=5)
  x = memoryview(struct.pack("<q", len(x)) + x)
  while x:
    x = x[os.write(fd, x):]


def _read(fd):
  def take(n):
    parts = []
    while n:
      x = os.read(fd, min(n, 1 << 20))
      if not x:
        raise EOFError
      parts.append(x)
      n -= len(x)
    return b"".join(parts)

  return pickle.loads(take(struct.unpack("<q", take(8))[0]))


class _Child:
  """The queue of a child: takes the next program that nobody has, and lowers it when it comes by."""

  def __init__(self, todo, out, platform):
    self.todo, self.out, self.platform, self.count, self.next = todo, out, platform, 0, None
    self.start = time.perf_counter()

  def report(self, name, start):
    _write(self.out, (0, None, (name, start, time.perf_counter()), ()))

  def submit(self, *jobs, run=True):
    if self.start is not None:
      self.report("(set-up of a child)", self.start)
      self.start = None
    for job in jobs:
      if self.next is None:
        self.next = os.read(self.todo, 1)[0]
      if self.count == self.next:
        t = time.perf_counter()
        data, ffts = lower(job, self.platform)
        _write(self.out, (self.next, (signature(job), data), (job.f.__name__, t, time.perf_counter()), ffts))
        self.next = None
      self.count += 1


class Forks:
  """`count` children that run set_up(queue) and lower the programs it submits, for a lean_compile.Queue.
  tell(*x) is called for every Fourier transform x of a program, see `transforms`."""

  def __init__(self, set_up, count: int, platform: str = "cuda", tell=None):
    self.data, self.lock, self.platform, self.tell = [Future() for _ in range(MOST)], threading.Lock(), platform, tell
    todo, w = os.pipe()
    os.write(w, bytes(range(MOST)))
    pipes = []
    for _ in range(count):
      r, out = os.pipe()
      pid = os.fork()
      if pid == 0:
        code = 1
        try:
          jax.config.update("jax_platforms", "cpu")
          xla_bridge._plugins_registered = True
          known, queue = set(sys.modules), _Child(todo, out, platform)
          set_up(queue)
          queue.report("imported by a child: " + " ".join(sorted(set(sys.modules) - known)), time.perf_counter())
          code = 0
        except BaseException:
          traceback.print_exc()
        finally:
          os._exit(code)
      os.close(out)
      pipes.append((pid, r))
    os.close(w)
    os.close(todo)
    self.alive = len(pipes)
    for p in pipes:
      threading.Thread(target=self._receive, args=p, daemon=True).start()

  def _receive(self, pid, fd):
    try:
      while True:
        i, data, times, ffts = _read(fd)
        TIMES.append(times)
        if data is not None:
          self.data[i].set_result(data)
        for x in sorted(ffts if self.tell else ()):
          self.tell(*x)
    except EOFError:
      pass
    except Exception:
      traceback.print_exc()
    finally:
      os.close(fd)
      if os.waitpid(pid, 0)[1]:
        print("a child that lowers programs has failed: the others and the parent take its share", file=sys.stderr, flush=True)
      with self.lock:
        self.alive -= 1
        if not self.alive:
          for f in self.data:
            if not f.done():
              f.set_result(None)

  def lowered(self, i: int, job):
    """The lowered program number i."""
    key, data = (self.data[i].result() if i < MOST else None) or (None, None)
    if data is not None and key != signature(job):
      print(f"program {i}: a child lowered {key[0]}, here it is {job.f.__name__}; lowered again", file=sys.stderr, flush=True)
      data = None
    if data is not None:
      if self.platform == "cpu":
        from jaxlib import lapack

        lapack._lapack.initialize()
      return Module(job, *data)
    with self.lock:
      return job.f.f.lower(*abstract(job.args))


__all__ = [
  "Forks",
  "Module",
  "lower",
  "signature",
]
