"""Orbital state passed between SCF solves."""

from __future__ import annotations


from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp


@dataclass
class SolveState:
  """Container for solver state."""

  params: Any
  opt_state: Any
  rng: jax.Array
  step: jax.Array = field(default_factory=lambda: jnp.array(0, dtype=jnp.int32))


def _solve_state_flatten(state: SolveState):
  children = (state.params, state.opt_state, state.rng)
  return children, state.step


def _solve_state_unflatten(step: int, children: tuple[Any, Any, jax.Array]):
  params, opt_state, rng = children
  return SolveState(params=params, opt_state=opt_state, rng=rng, step=step)


jax.tree_util.register_pytree_node(SolveState, _solve_state_flatten, _solve_state_unflatten)


__all__ = [
  "SolveState",
]
