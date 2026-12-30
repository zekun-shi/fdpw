# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Minimal crystal utilities for FDPW workflows."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANGSTROM2BOHR = 1.8897259886
_XYZ_ROOT = Path(__file__).resolve().parent.parent / "xyz"


@dataclass
class Crystal:
  charges: np.ndarray
  positions: np.ndarray
  cell_vectors: np.ndarray
  spin: int
  symbols: Sequence[str] | None = None

  @property
  def num_electron(self) -> float:
    return float(np.sum(self.charges))

  @property
  def vol(self) -> float:
    return float(np.abs(np.linalg.det(self.cell_vectors)))


_SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr").split()


def read_xyz_crystal(name: str) -> Crystal:
  """The crystal of xyz/<name>.xyz, an extended XYZ file with a Lattice entry and lines "symbol x y z".

  The same numbers as make_crystal(name, None, 0) without the import of ase."""
  lines = (_XYZ_ROOT / f"{name.lower()}.xyz").read_text().splitlines()
  n = int(lines[0])
  cell = np.array(lines[1].split('Lattice="')[1].split('"')[0].split(), dtype=np.float64).reshape(3, 3)
  atoms = [l.split()[:4] for l in lines[2:2 + n]]
  return Crystal(charges=np.array([_SYMBOLS.index(a[0]) + 1 for a in atoms]),
                 positions=np.array([a[1:] for a in atoms], dtype=np.float64) * ANGSTROM2BOHR,
                 cell_vectors=cell * ANGSTROM2BOHR, spin=0, symbols=[a[0] for a in atoms])


def _atoms_from_config(crystal: str | None, crystal_file: str | None):
  from ase.io import read

  if crystal_file:
    return read(crystal_file)
  if not crystal:
    raise ValueError("Crystal identifier must be provided when crystal_file is None")

  lower = crystal.lower()
  candidate = _XYZ_ROOT / f"{lower}.xyz"
  if candidate.exists():
    return read(candidate)

  if lower.endswith(".xyz"):
    candidate = _XYZ_ROOT / lower
    if candidate.exists():
      return read(candidate)

  raise ValueError(
    "Unsupported crystal specification "
    f"'{crystal}'. Provide a crystal_file or add a matching xyz in xyz."
  )


def make_crystal(crystal: str | None, crystal_file: str | None, spin: int) -> Crystal:
  atoms = _atoms_from_config(crystal, crystal_file)
  cell = np.asarray(atoms.get_cell()) * ANGSTROM2BOHR
  pos = np.asarray(atoms.get_positions()) * ANGSTROM2BOHR
  charges = np.asarray(atoms.get_atomic_numbers())
  if spin is None:
    total = np.sum(charges)
    spin = int(total % 2)
  symbols: Iterable[str] | None = atoms.get_chemical_symbols()
  return Crystal(
    charges=charges,
    positions=pos,
    cell_vectors=cell,
    spin=int(spin),
    symbols=list(symbols) if symbols is not None else None,
  )


def make_crystal_from_config(cfg) -> Crystal:
  """Create a periodic crystal from its configuration."""
  from omegaconf import OmegaConf

  if OmegaConf.select(cfg, "system.finite_enabled", default=False):
    raise ValueError("The crystal must be periodic")
  else:
    return make_crystal(
      OmegaConf.select(cfg, "system.crystal", default="diamond"),
      OmegaConf.select(cfg, "system.crystal_file", default=None),
      OmegaConf.select(cfg, "system.spin", default=None),
    )


def proper_grid_size(grid_sizes: Sequence[int], *, backend: str | None = None) -> tuple[int, ...]:
  """Map requested grid sizes to backend-friendly FFT sizes.

  Uses heuristics based on the compute backend (GPU/CPU/TPU) to pick
  lengths composed of small primes. Avoids hard-coded CUFFT tables by
  delegating to ``fdpw.fft_utils.next_fast_len`` with an appropriate
  radix set.

  Args:
    grid_sizes: per-dimension requested sizes
    backend: optional explicit backend hint ("gpu", "cpu", "tpu").

  Returns:
    Tuple of adjusted sizes, each >= requested.
  """
  from fdpw.fft_utils import fft_radices_for_backend, next_fast_len

  rad = fft_radices_for_backend(backend)
  out = []
  for n in grid_sizes:
    n_int = int(n)
    out.append(int(next_fast_len(n_int, radices=rad)))
  return tuple(out)
