"""
Geometry context: container for geometry-dependent precomputations.

Includes:
- LBKernels (metric-dependent kernels on ξ-grid)
- Grids (Fourier wavevectors for base and embed grids, and Ewald grids)
- Precomputed external potential V_ext on the ξ-grid (vext_xi)
"""

from __future__ import annotations

from dataclasses import dataclass

from jaxtyping import Array, Float

from fdpw.grids import Grids
from fdpw.laplace_beltrami import LBKernels


@dataclass
class GeometryContext:
  lb_kernels: LBKernels
  grid: Grids
  vext_xi: Float[Array, "Gx Gy Gz"] | None = None
