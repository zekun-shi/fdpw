"""Faster tracing of our programs: no jit inside jit.

Every operator and function of jax.numpy (a * b, x[i], jnp.where, jnp.sum, ...) is itself a jitted
function. While a program is traced each call therefore traces a small program first and then copies its
equations, or leaves it as a function of its own that has to be lowered. `install` lets these functions
run their Python body directly while a trace is active; outside of one they stay compiled. The equations
are the same.
"""

from __future__ import annotations

import sys

import jax
import jax.numpy.fft
import jax.numpy.linalg
import jax.scipy.special
from jax._src import core
from jax._src.numpy import ufunc_api


def _direct(f):
  raw = f.__wrapped__

  def g(*args, **kwargs):
    return (f if core.trace_ctx.trace is core.eval_trace else raw)(*args, **kwargs)

  g.__name__, g.__doc__, g.__wrapped__ = getattr(f, "__name__", "f"), f.__doc__, raw
  return g


def install() -> int:
  """Replace the jitted functions in the modules of jax.numpy; returns their number (0: nothing done)."""
  if getattr(ufunc_api, "_fdpw_direct", False):
    return 0
  jitted, seen, props = type(jax.jit(lambda x: x)), {}, "_ufunc__static_props"
  for name, module in list(sys.modules.items()):
    if module is None or not name.startswith(("jax.numpy", "jax._src.numpy", "jax._src.scipy", "jax.scipy")):
      continue
    for key, f in list(vars(module).items()):
      if type(f) is jitted and hasattr(f, "__wrapped__"):
        if id(f) not in seen:
          seen[id(f)] = (_direct(f), f)
        setattr(module, key, seen[id(f)][0])
      elif isinstance(f, ufunc_api.ufunc) and type(getattr(f, props, {}).get("call")) is jitted:
        getattr(f, props)["call"] = _direct(getattr(f, props)["call"])
        seen[id(f)] = (f, f)
  ufunc_api._fdpw_direct = True
  return len(seen)


__all__ = [
  "install",
]
