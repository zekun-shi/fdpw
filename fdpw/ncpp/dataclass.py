# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Pseudopotential data containers."""

from typing import List, Optional, Union
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float, Array, Int

from .load import parse_upf, find_upf


@dataclass
class Pseudopotential:
  """Base pseudopotential container format."""

  num_atom: int
  positions: Float[Array, "atom 3"]
  charges: Int[Array, "atom"]
  atomic_symbols: List[str]
  valence_charges: List[int]


@dataclass
class NormConservingPseudopotential(Pseudopotential):
  """Norm Conserving Pseudopotential Container.

  Attributes:
    num_atom: Number of atoms.
    positions: Atom positions in fractional coordinates.
    charges: Atomic numbers.
    atomic_symbols: Atomic symbols (e.g., ["C", "C"]).
    valence_charges: Number of valence electrons per atom type.
    r_grid: Radial grid for each atom type.
    r_ab: Radial integration weights.
    r_cutoff: Cutoff radii (may be None).
    l_max: Maximum angular momentum per atom type.
    l_max_rho: Maximum angular momentum for density.
    local_potential_grid: Local potential on radial grid (in Hartree).
    local_potential_charge: Charge for local potential (equals valence charge).
    num_beta: Number of beta functions per atom type.
    nonlocal_beta_grid: Beta projector functions on radial grid.
    nonlocal_beta_cutoff_radius: Cutoff radii for beta functions.
    nonlocal_d_matrix: D matrix for nonlocal potential (in Hartree).
    nonlocal_angular_momentum: Angular momentum of each beta function.
    nonlocal_valence_configuration: Valence configuration from PP file.

  Note:
    Unlike Quantum Espresso where beta functions are multiplied by r,
    here the beta functions are the original projectors as defined in literature.
  """

  r_grid: List[Float[Array, "num_r"]]
  r_ab: List[Float[Array, "num_r"]]
  r_cutoff: List[float]
  l_max: List[int]
  l_max_rho: List[int]
  local_potential_grid: List[Float[Array, "num_r"]]
  local_potential_charge: List[int]
  num_beta: List[int]
  nonlocal_beta_grid: List[Float[Array, "num_beta num_r"]]
  nonlocal_beta_cutoff_radius: List[List[float]]
  nonlocal_d_matrix: List[Float[Array, "num_beta num_beta"]]
  nonlocal_angular_momentum: List[List[int]]
  nonlocal_valence_configuration: List[List[dict]]
  r_zero_dropped: Optional[List[bool]] = None

  @staticmethod
  def create(
    positions: Float[Array, "atom 3"],
    charges: Int[Array, "atom"],
    symbols: List[str],
    pp_dir: Union[str, None] = None,
  ) -> "NormConservingPseudopotential":
    """Create NCPP from atomic positions and symbols.

    Args:
      positions: Atomic positions in fractional coordinates.
      charges: Atomic numbers.
      symbols: List of unique atomic symbols (one per atom type).
      pp_dir: Directory containing UPF files.

    Returns:
      NormConservingPseudopotential instance.
    """
    num_atom = len(charges)

    pp_dict_list = []
    for symbol in symbols:
      pp_path = find_upf(pp_dir, symbol)
      pp_dict = parse_upf(pp_path)
      pp_dict_list.append(pp_dict)

    valence_charges = []
    r_grid = []
    r_ab = []
    r_cutoff = []
    l_max = []
    l_max_rho = []
    local_potential_grid = []
    local_potential_charge = []
    nonlocal_num_beta = []
    nonlocal_beta_grid = []
    nonlocal_beta_cutoff_radius = []
    nonlocal_d_matrix = []
    nonlocal_angular_momentum = []
    nonlocal_valence_configuration = []
    r_zero_dropped = []

    for pp in pp_dict_list:
      valence_charges.append(int(float(pp["PP_HEADER"]["z_valence"])))

      _r_grid = np.array(pp["PP_MESH"]["PP_R"])
      r_grid.append(_r_grid[_r_grid > 0])
      r_ab.append(np.array(pp["PP_MESH"]["PP_RAB"])[_r_grid > 0])
      r_zero_dropped.append(bool(np.any(_r_grid <= 0)))
      r_cutoff.append(None)

      l_max.append(int(pp["PP_HEADER"]["l_max"]))
      if "l_max_rho" in pp["PP_HEADER"] and pp["PP_HEADER"]["l_max_rho"] is not None:
        l_max_rho.append(int(pp["PP_HEADER"]["l_max_rho"]))
      else:
        l_max_rho.append(None)

      local_potential_grid.append(np.array(pp["PP_LOCAL"])[_r_grid > 0] / 2)
      local_potential_charge.append(valence_charges[-1])

      beta = []
      if "PP_BETA" in pp["PP_NONLOCAL"]:
        num_beta = len(pp["PP_NONLOCAL"]["PP_BETA"])
        nonlocal_num_beta.append(num_beta)
        beta_angular_momentum = []

        for beta_i in pp["PP_NONLOCAL"]["PP_BETA"]:
          beta.append(
            np.divide(beta_i["values"], _r_grid, where=(_r_grid > 0))
          )
          beta_angular_momentum.append(int(beta_i["angular_momentum"]))

        nonlocal_beta_grid.append(np.stack(beta)[:, _r_grid > 0])
        nonlocal_beta_cutoff_radius.append(beta_i["cutoff_radius"])

        d_mat = np.array(pp["PP_NONLOCAL"]["PP_DIJ"])
        d_mat = np.reshape(d_mat, [num_beta, num_beta])
        nonlocal_d_matrix.append(d_mat / 2)
      else:
        nonlocal_num_beta.append(1)
        beta_angular_momentum = [0]
        beta.append(np.zeros_like(r_grid[-1]))
        nonlocal_beta_grid.append(np.stack(beta))
        nonlocal_beta_cutoff_radius.append(0)
        d_mat = np.zeros([1, 1])
        nonlocal_d_matrix.append(d_mat)

      nonlocal_angular_momentum.append(np.array(beta_angular_momentum))
      nonlocal_valence_configuration.append(
        pp["PP_INFO"].get("Valence configuration", [])
      )

    return NormConservingPseudopotential(
      num_atom=num_atom,
      positions=positions,
      charges=charges,
      atomic_symbols=symbols,
      valence_charges=valence_charges,
      r_grid=r_grid,
      r_ab=r_ab,
      r_cutoff=r_cutoff,
      l_max=l_max,
      l_max_rho=l_max_rho,
      local_potential_grid=local_potential_grid,
      local_potential_charge=local_potential_charge,
      num_beta=nonlocal_num_beta,
      nonlocal_beta_grid=nonlocal_beta_grid,
      nonlocal_beta_cutoff_radius=nonlocal_beta_cutoff_radius,
      nonlocal_d_matrix=nonlocal_d_matrix,
      nonlocal_angular_momentum=nonlocal_angular_momentum,
      nonlocal_valence_configuration=nonlocal_valence_configuration,
      r_zero_dropped=r_zero_dropped,
    )

  @staticmethod
  def from_crystal(crystal, pp_dir: str) -> "NormConservingPseudopotential":
    """Create NCPP from a Crystal object.

    Args:
      crystal: Crystal object with positions, charges, and symbols.
      pp_dir: Directory containing UPF files.

    Returns:
      NormConservingPseudopotential instance.
    """
    return NormConservingPseudopotential.create(
      positions=crystal.positions,
      charges=crystal.charges,
      symbols=crystal.symbols,
      pp_dir=pp_dir,
    )


__all__ = [
  "Pseudopotential",
  "NormConservingPseudopotential",
]
