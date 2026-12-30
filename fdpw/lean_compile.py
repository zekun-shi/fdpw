"""Compilation ahead of use."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp


def to_device(x: dict) -> dict:
  """Moves the arrays of a dictionary (or of dictionaries in it) to the device, in place. The set-up of a run is
  done in numpy: it does not wait for the device, and the jobs it submits see the arrays when they have moved."""
  for k, v in x.items():
    if isinstance(v, dict):
      to_device(v)
    elif hasattr(v, "shape") and not isinstance(v, Later):
      x[k] = jnp.asarray(v)
  return x


class Compiled:
  """jax.jit(f); a call waits for the compilation that a Queue has started."""

  def __init__(self, f):
    self.fun, self.f, self.__name__, self.job = f, jax.jit(f), f.__name__, None

  def __call__(self, *args):
    if self.job is not None:
      self.f, self.job = self.job.result(), None
    return self.f(*args)


class Later:
  """An array that a queued function will return; its shape is known now."""

  def __init__(self, shape, dtype=float):
    self.shape, self.dtype, self.value = tuple(shape), dtype, Future()

  def get(self):
    return self.value.result()


class Job(NamedTuple):
  f: Compiled
  args: tuple
  to: Any = None


def abstract(x):
  """Shapes and types instead of the arrays in x."""
  return jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype) if hasattr(a, "shape") else a, x)


class Queue:
  """Compiles functions and runs them once (cuFFT makes its plans at the first run), unless told not to: a
  long run would keep the device from what is needed now.

  Tracing holds the interpreter lock: one function after the other, in the order of submission, or in the
  children of `forks` (lean_fork.Forks). It needs shapes only. XLA works without the lock: side by side.
  The first run waits for arguments that are Later; there is one at a time, so that the peak of the memory
  is that of one function."""

  def __init__(self, threads: int = 32, forks=None):
    self.pool, self.turn, self.count, self.lock = ThreadPoolExecutor(threads), 0, 0, threading.Condition()
    self.forks, self.first, self.times = forks, threading.Lock(), []

  def submit(self, *jobs, run=True):
    for job in jobs:
      job.f.job = self.pool.submit(self._run, self.count, job, run)
      self.count += 1

  def _lower(self, i, job):
    if self.forks is not None:
      return self.forks.lowered(i, job)
    try:
      with self.lock:
        self.lock.wait_for(lambda: self.turn == i)
      return job.f.f.lower(*abstract(job.args))
    finally:
      with self.lock:
        self.turn = i + 1
        self.lock.notify_all()

  def _run(self, i, job, run):
    """The compiled program."""
    try:
      f = self._lower(i, job)
      times = [time.perf_counter()]
      f = f.compile()
      times.append(time.perf_counter())
      if not run:
        self.times.append((job.f.__name__, *times, times[-1], times[-1]))
        if job.to is not None:
          job.to.value.set_exception(RuntimeError(job.f.__name__ + " did not run"))
        return f
      args = jax.tree.map(lambda x: x.get() if isinstance(x, Later) else x, job.args)
      with self.first:
        times.append(time.perf_counter())
        r = jax.block_until_ready(f(*args))
      self.times.append((job.f.__name__, *times, time.perf_counter()))
      if job.to is not None:
        job.to.value.set_result(r)
      return f
    except BaseException as e:
      if job.to is not None:
        job.to.value.set_exception(e)
      raise


__all__ = [
  "Compiled",
  "Job",
  "Later",
  "Queue",
  "abstract",
  "to_device",
]
