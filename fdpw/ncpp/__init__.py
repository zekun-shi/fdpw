"""Norm-Conserving Pseudopotential (NCPP) module for FDPW.

This module provides support for norm-conserving pseudopotentials in the
FDPW (Fourier-Distorted Plane Wave) framework, including:

- UPF file parsing and data structures
- Local potential in reciprocal space
- Nonlocal projectors and energy
- Integration with distorted coordinates

Example usage:

  from fdpw.ncpp import NormConservingPseudopotential
  from fdpw.ncpp.local import potential_local_reciprocal
  from fdpw.ncpp.nonlocal import (
      potential_nonlocal_psi_reciprocal,
      energy_nonlocal,
  )

  # Create NCPP from crystal and PP directory
  ncpp = NormConservingPseudopotential.from_crystal(crystal, pp_dir)

  # Compute local potential in reciprocal space
  v_loc_g = potential_local_reciprocal(ncpp, positions, G_grid, vol)

  # Compute nonlocal projectors
  psi_nl_g = potential_nonlocal_psi_reciprocal(ncpp, positions, G_grid, kpts)

  # Compute nonlocal energy
  e_nl = energy_nonlocal(c, occ, psi_nl_g, vol)
"""

from .dataclass import NormConservingPseudopotential

__all__ = [
  "NormConservingPseudopotential",
]
