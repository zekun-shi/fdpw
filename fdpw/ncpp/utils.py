# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Utility functions for NCPP module."""

from functools import wraps
from typing import List, Callable, Any


def map_over_atoms(fun: Callable[..., Any]) -> Callable[..., List]:
  """A wrapper function that extends a single-atom operation to apply to all
  atoms in a collection.

  If f is a function that operates on an array x representing a single atom,
  then map_over_atoms(f) transforms f to operate on a list of arrays x_list,
  applying the function f to each array in the list, representing a series of
  atoms, and return a list of the outputs for all the atoms.

  Args:
    fun: Function operating on a single atom's data.

  Returns:
    Wrapped function operating on lists of atoms' data.
  """

  @wraps(fun)
  def map_fun(*arrays, **kwargs):
    num_atoms = len(arrays[0])
    output = [
      fun(*(arr[i] for arr in arrays), **kwargs) for i in range(num_atoms)
    ]
    return output

  return map_fun


__all__ = [
  "map_over_atoms",
]
