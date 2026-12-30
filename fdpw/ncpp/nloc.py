# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Nonlocal pseudopotential functions.

This module provides functions for calculating nonlocal pseudopotential
contributions in plane wave basis sets, including beta projector overlaps
and energy calculations.
"""

from typing import List, NamedTuple, Optional

import jax.numpy as jnp
import numpy as np
from einops import einsum
from jaxtyping import Array, Complex, Float
from scipy.linalg import block_diag

from .beta import beta_sbt_grid
from .spherical import batch_sph_harm_real, cartesian_to_spherical
from .dataclass import NormConservingPseudopotential


class NonlocalProjectors(NamedTuple):
  """Container for nonlocal pseudopotential projectors and D matrix.

  The projectors are raw beta projectors (without D matrix), and the D matrix
  is stored separately as a block-diagonal matrix. This allows correct handling
  of indefinite D matrices (with negative eigenvalues), which is common in
  ONCV pseudopotentials.

  The nonlocal energy is computed as:
    E_nl = sum_{nk,m} f_nk * sum_{ij} D_ij * conj(<c_nk|beta_i,m>) * <c_nk|beta_j,m> / vol

  Attributes:
    beta_proj_g: Raw beta projectors (no D), shape (kpt, nbeta, m, Gx, Gy, Gz).
      Each projector is: 4pi * i^l * beta(|G+k|) * Y_lm(G+k) * exp(-i(G+k).R)
    d_matrix: Block-diagonal D matrix, shape (nbeta, nbeta).
  """
  beta_proj_g: Complex[Array, "kpt nbeta m Gx Gy Gz"]
  d_matrix: Float[Array, "nbeta nbeta"]


def _compute_spherical_harmonics(
  r_vector_grid: Float[Array, "*n 3"], l_max: int
) -> Complex[Array, "l *n m"]:
  """Compute spherical harmonics for all angular momenta up to l_max.

  Args:
    r_vector_grid: Cartesian coordinates, shape (*n, 3).
    l_max: Maximum angular momentum.

  Returns:
    Spherical harmonics array, shape (l_max+1, *n, 2*l_max+1).
    First dimension is l = 0, 1, ..., l_max.
    Last dimension is m = -l, ..., l (padded with zeros for l < l_max).
  """
  ndims = r_vector_grid.shape[:-1]
  r_sph = cartesian_to_spherical(r_vector_grid)
  _, r_theta, r_phi = r_sph[..., 0], r_sph[..., 1], r_sph[..., 2]

  y_lm = jnp.zeros((l_max + 1, *ndims, 2 * l_max + 1)) + 0.0j
  for i in range(l_max + 1):
    y_lm = y_lm.at[i, ..., : (2 * i + 1)].set(batch_sph_harm_real(i, r_theta, r_phi))

  return y_lm


def potential_nonlocal_psi_reciprocal(
  ncpp: NormConservingPseudopotential,
  positions: Float[Array, "atom 3"],
  g_vector_grid: Float[Array, "x y z 3"],
  kpts: Float[Array, "kpt 3"],
  beta_gk: Optional[List[Float[Array, "kpt beta x y z"]]] = None,
  beta_tables: Optional[list] = None,
) -> NonlocalProjectors:
  """Compute nonlocal pseudopotential projectors in reciprocal space.

  Returns raw beta projectors (without D matrix absorption) and the
  block-diagonal D matrix. This correctly handles indefinite D matrices
  with negative eigenvalues.

  The nonlocal energy is:
    E_nl = sum_{nk,m} f_nk * overlap_m^dag @ D @ overlap_m / vol
  where overlap_{i,m} = <c_nk | beta_proj_{i,m}>

  Args:
    ncpp: Norm-conserving pseudopotential container.
    positions: Atomic positions in Cartesian coordinates.
    g_vector_grid: Reciprocal space grid, shape (Nx, Ny, Nz, 3).
    kpts: K-points (Cartesian, 1/bohr), shape (nk, 3).
    beta_gk: Optional precomputed beta functions in reciprocal space.
    beta_tables: Optional per-atom BetaRadialTable (fdpw.ncpp.beta.build_beta_tables)
      so the radial SBT is built once and splined at |G+k| (band task, k-meshes).

  Returns:
    NonlocalProjectors namedtuple with:
      beta_proj_g: shape (nk, total_nbeta, m_max, Nx, Ny, Nz)
      d_matrix: shape (total_nbeta, total_nbeta), block-diagonal.
  """
  gk_vector_grid = (
    jnp.expand_dims(kpts, axis=(1, 2, 3)) + jnp.expand_dims(g_vector_grid, 0)
  )

  if beta_gk is None:
    beta_gk = beta_sbt_grid(
      ncpp.r_grid,
      ncpp.nonlocal_beta_grid,
      ncpp.nonlocal_angular_momentum,
      np.asarray(g_vector_grid),
      np.asarray(kpts),
      r_ab=ncpp.r_ab,
      tables=beta_tables,
      r_zero_dropped=getattr(ncpp, "r_zero_dropped", None),
    )

  l_max = int(np.max(np.hstack(ncpp.nonlocal_angular_momentum)))
  y_lm = _compute_spherical_harmonics(gk_vector_grid, l_max)

  def _get_raw_projector(
    position, nonlocal_angular_momentum, beta_gk_single_atom
  ):
    """Compute raw beta projector for a single atom (no D matrix)."""
    y_lm_atom = y_lm[nonlocal_angular_momentum]

    output = einsum(
      y_lm_atom,
      jnp.array(beta_gk_single_atom),
      "b kpt x y z m, kpt b x y z -> kpt b m x y z",
    )

    structure_factor = jnp.exp(
      -1.0j * jnp.matmul(gk_vector_grid, position)
    )
    output = einsum(
      output, structure_factor, "kpt beta m x y z, kpt x y z -> kpt beta m x y z"
    )

    imag_factor = (1.0j) ** jnp.array(nonlocal_angular_momentum)
    output = einsum(output, imag_factor, "kpt beta m x y z, beta -> kpt beta m x y z")

    return output * 4 * jnp.pi

  num_atoms = len(positions)
  proj_list = []
  d_blocks = []
  for i in range(num_atoms):
    proj_i = _get_raw_projector(
      positions[i],
      ncpp.nonlocal_angular_momentum[i],
      beta_gk[i],
    )
    proj_list.append(proj_i)
    d_blocks.append(np.asarray(ncpp.nonlocal_d_matrix[i]))

  beta_proj_g = jnp.concatenate(proj_list, axis=1)

  d_matrix = jnp.array(block_diag(*d_blocks))

  return NonlocalProjectors(beta_proj_g=beta_proj_g, d_matrix=d_matrix)


def fold_points_to_cell(cell_vectors, r_flat):
  """Fold points into the cell [-1/2, 1/2)^d (reduced) by per-point lattice vectors.

  Exact for any lattice-periodic evaluator (Fourier series, NUFFT), unlike
  fdpw.grids.post_proc_r_grid which translates the whole grid by one
  non-lattice vector.
  """
  A = jnp.asarray(cell_vectors, dtype=r_flat.dtype)
  red = jnp.linalg.solve(A.T, r_flat.T).T
  n = jnp.floor(red + 0.5)
  return r_flat - n @ A


def _pad_coeff_to_shape(c, from_shape, to_shape, grid_axes):
  """Spectrally zero-pad coefficients (zero-first ordering) to a finer grid.

  Adds no variational degrees of freedom; mirrors operators._pad_to_fine
  (duplicated here to avoid a circular import with fdpw.operators).
  """
  dim = len(from_shape)
  c_zc = jnp.fft.fftshift(c, axes=grid_axes)
  pads = []
  for i in range(dim):
    total = int(to_shape[i] - from_shape[i])
    before = int(total // 2)
    after = int(total - before)
    pads.append((before, after))
  n_batch = len(c.shape) - dim
  pad_spec = [(0, 0)] * n_batch + pads
  return jnp.fft.ifftshift(jnp.pad(c_zc, pad_spec), axes=grid_axes)


def energy_nonlocal(
  c: Complex[Array, "s k n Gx Gy Gz"],
  occ: Float[Array, "s k n"],
  projectors: NonlocalProjectors,
  vol: float,
  K=None,
  beta_xi: Complex[Array, "kpt nbeta m ..."] | None = None,
  grid: str = "coarse",
) -> Float:
  """Compute nonlocal pseudopotential energy.

  Computes E_nl = sum_{nk,m} f_nk * overlap_m^dag @ D @ overlap_m / vol

  where overlap_{i,m} = <c_nk | beta_proj_{i,m}> and D is the Kleinman-Bylander
  D matrix. This correctly handles indefinite D matrices.

  Two modes:
    - PW mode (K=None): reciprocal-space Parseval overlap Σ_G c*_G β_G
    - FDPW mode (K provided): real-space overlap Σ_ξ ψ*(ξ) β(r(ξ)) |J(ξ)| dV

  Args:
    c: Plane wave coefficients, shape (spin, kpt, band, Gx, Gy, Gz).
    occ: Occupation numbers, shape (spin, kpt, band).
    projectors: NonlocalProjectors with raw beta projectors and D matrix.
    vol: Unit cell volume.
    K: LBKernels for FDPW mode. None for PW mode.
    beta_xi: Precomputed β on ξ-grid for FDPW mode, shape (kpt, nbeta, m, *grid).
    grid: "coarse" (default, production) or "fine" — quadrature grid for the
      FDPW overlap. With "fine", the coefficients are spectrally zero-padded
      to K.grid_shape_fine (no added variational freedom) and beta_xi must be
      evaluated on the fine grid (evaluate_beta_on_xi_grid(grid="fine")).
      Used by the refinement of the quadrature.

  Returns:
    Nonlocal energy (real scalar).
  """
  d_mat = projectors.d_matrix

  if K is None:
    beta_proj_g = projectors.beta_proj_g
    overlap = einsum(
      c, jnp.conj(beta_proj_g), "s k n Gx Gy Gz, k beta m Gx Gy Gz -> s k n beta m"
    )
  else:
    dim = int(K.dim)
    grid_axes = tuple(range(3, 3 + dim))
    if grid == "fine":
      tgt_shape = tuple(int(x) for x in K.grid_shape_fine)
      c_use = _pad_coeff_to_shape(
        c, tuple(int(x) for x in K.grid_shape_coarse), tgt_shape, grid_axes
      )
      s_jac = K.s
    elif grid == "coarse":
      tgt_shape = tuple(int(x) for x in K.grid_shape_coarse)
      c_use = c
      s_jac = K.s_coarse
    else:
      raise ValueError(f"grid must be 'coarse' or 'fine', got {grid!r}")
    M = int(np.prod(tgt_shape))
    xi_vol = (2 * np.pi) ** dim
    dxi = xi_vol / M

    prefac = M / jnp.sqrt(xi_vol)
    S_xi = jnp.fft.ifftn(c_use, axes=grid_axes) * prefac

    sqrt_J = jnp.sqrt(jnp.exp(K.m) * s_jac)

    overlap = jnp.einsum(
      "skn..., kbm..., ... -> sknbm",
      S_xi, jnp.conj(beta_xi), sqrt_J
    ) * (dxi / jnp.sqrt(vol))

  d_contraction = jnp.einsum(
    "sknbm,bB,sknBm->sknm",
    jnp.conj(overlap), d_mat, overlap
  )

  energy = jnp.sum(occ[..., None] * d_contraction)
  return jnp.real(energy / vol)


def hamiltonian_nonlocal(
  c: Complex[Array, "spin kpt band x y z"],
  projectors: NonlocalProjectors,
  vol: float,
  K=None,
  beta_xi: Complex[Array, "kpt nbeta m ..."] | None = None,
  grid: str = "coarse",
) -> Complex[Array, "spin kpt band band"]:
  """Compute nonlocal Hamiltonian matrix elements.

  Computes H_nl[n1,n2] = sum_{ij,m} D_ij * conj(<c_n1|beta_i,m>) * <c_n2|beta_j,m> / vol

  Two modes:
    - PW mode (K=None): reciprocal-space Parseval overlap
    - FDPW mode (K provided): real-space overlap with Jacobian

  Args:
    c: Plane wave coefficients.
    projectors: NonlocalProjectors with raw beta projectors and D matrix.
    vol: Unit cell volume.
    K: LBKernels for FDPW mode. None for PW mode.
    beta_xi: Precomputed β on ξ-grid for FDPW mode.
    grid: "coarse" (default) or "fine": quadrature grid for the FDPW overlap
      (same semantics as energy_nonlocal; beta_xi must match).

  Returns:
    Hamiltonian matrix, shape (spin, kpt, band, band).
  """
  d_mat = projectors.d_matrix

  if K is None:
    beta_proj_g = projectors.beta_proj_g
    f_matrix = einsum(
      c, jnp.conj(beta_proj_g), "s k band x y z, k beta m x y z -> s k band beta m"
    )
  else:
    dim = int(K.dim)
    grid_axes = tuple(range(3, 3 + dim))
    if grid == "fine":
      tgt_shape = tuple(int(x) for x in K.grid_shape_fine)
      c_use = _pad_coeff_to_shape(
        c, tuple(int(x) for x in K.grid_shape_coarse), tgt_shape, grid_axes
      )
      s_jac = K.s
    elif grid == "coarse":
      tgt_shape = tuple(int(x) for x in K.grid_shape_coarse)
      c_use = c
      s_jac = K.s_coarse
    else:
      raise ValueError(f"grid must be 'coarse' or 'fine', got {grid!r}")
    M = int(np.prod(tgt_shape))
    xi_vol = (2 * np.pi) ** dim
    dxi = xi_vol / M

    prefac = M / jnp.sqrt(xi_vol)
    S_xi = jnp.fft.ifftn(c_use, axes=grid_axes) * prefac
    sqrt_J = jnp.sqrt(jnp.exp(K.m) * s_jac)

    f_matrix = jnp.einsum(
      "skn..., kbm..., ... -> sknbm",
      S_xi, jnp.conj(beta_xi), sqrt_J
    ) * (dxi / jnp.sqrt(vol))

  df_matrix = jnp.einsum("ij,sknjm->sknim", d_mat, f_matrix)
  return jnp.einsum(
    "sknim,skNim->sknN",
    jnp.conj(f_matrix), df_matrix
  ) / vol


def evaluate_beta_on_xi_grid(
  projectors: NonlocalProjectors,
  K,
  cell_vectors: Float[Array, "3 3"],
  g_grid_phys: Float[Array, "Gx Gy Gz 3"],
  *,
  grid: str = "coarse",
  use_nufft: bool = True,
  kpts: Float[Array, "kpt 3"] | None = None,
  rs_tables=None,
) -> Complex[Array, "kpt nbeta m ..."]:
  """Evaluate β projectors at physical r(ξ) on the ξ-grid.

  For FDPW, the overlap <ψ|β> must be computed in real space because
  ψ lives in ξ-space while β lives in physical G-space. This function
  evaluates β(r) = Σ_G β_G exp(+iG·r) at each flow-mapped point r(ξ).

  Two backends:
  - NUFFT (default, `use_nufft=True`): jax-finufft type-2; memory ~ O(N³)
    where N is the largest of N_coarse and N_fine. Required for any
    realistic system size; the einsum path scales as O(N⁶) and runs out of
    40 GB from N = 24 on.
  - Direct einsum (fallback): explicit phase tensor (n_r × N_G) followed
    by einsum. Useful for small grids and for verifying NUFFT.

  Args:
    projectors: NonlocalProjectors with beta_proj_g in reciprocal space.
    K: LBKernels containing flow grid information.
    cell_vectors: Unit cell vectors, shape (3, 3).
    g_grid_phys: Physical reciprocal G-vectors, shape (Gx, Gy, Gz, 3).
      (Used for sign / shape only; NUFFT recomputes phases internally.)
    grid: Which flow grid to use: "coarse" or "fine".
    use_nufft: if True (default), use jax-finufft type-2. If False, use
      the explicit einsum (O(N⁶) memory; only safe at small N).
    kpts: Cartesian k-points (nk, 3) matching projectors.beta_proj_g. Needed
      for k != 0 on a distorted grid: the Fourier sum Σ_G β_G(k) e^{iG·r(ξ)}
      equals e^{-ik·r(ξ)} Φ_k(r(ξ)) (Φ_k Bloch-periodic), whereas the FDPW
      Bloch basis is e^{i k_ξ·ξ} = e^{ik·r_id(ξ)} (Hamann PRB 51, 9508 Eq. 9,
      r_id = Aᵀξ/2π). The pulled-back projector is therefore multiplied by
      exp(+i k·u(ξ)), u = r(ξ) - r_id(ξ) (periodic; identity flow: u = 0).
      None skips the phase and is only correct at Γ or for identity flow.
    rs_tables: optional RealSpaceBetaTables (fdpw.ncpp.beta_realspace). When
      given, β is evaluated DIRECTLY in real space at |r(ξ) - R - L| from the UPF
      radial table (Hamann PRB 51, 9508, the paragraph after Eq. 9) instead of
      being reconstructed from its truncated coarse-G Fourier series. Same output
      object, so nothing downstream changes. Selected by
      `ground_state.fdpw.ncpp_beta_realspace`.

  Returns:
    Beta projectors on ξ-grid, shape (kpt, nbeta, m, *grid_shape).
  """
  from fdpw.grids import r_vectors

  if rs_tables is not None:
    if kpts is None:
      raise ValueError("rs_tables path needs explicit kpts (Bloch phase e^{-i k.r_id})")
    from .beta_realspace import evaluate_beta_realspace
    return evaluate_beta_realspace(rs_tables, K, kpts, grid=grid)

  R = K.R_coarse if grid == "coarse" else K.R
  target_shape = tuple(int(x) for x in R.shape[:-1])
  r_raw = R.reshape(-1, R.shape[-1])

  bloch_phase = None
  if kpts is not None:
    kpts = jnp.asarray(kpts, dtype=r_raw.dtype).reshape(-1, r_raw.shape[-1])
    dim = int(r_raw.shape[-1])
    xi_flat = r_vectors(jnp.eye(dim) * (2.0 * jnp.pi), target_shape).reshape(-1, dim)
    r_id = xi_flat @ jnp.asarray(cell_vectors, dtype=r_raw.dtype) / (2.0 * jnp.pi)
    u_flat = r_raw - r_id
    bloch_phase = jnp.exp(1j * (kpts @ u_flat.T))
    bloch_phase = bloch_phase.reshape((kpts.shape[0], 1, 1) + target_shape)

  r_flat = fold_points_to_cell(cell_vectors, r_raw)

  beta_g = projectors.beta_proj_g
  nk, nb, nm = beta_g.shape[:3]

  if use_nufft:
    try:
      from jax_finufft import nufft2
    except ImportError:
      use_nufft = False

  if use_nufft:
    B = jnp.linalg.inv(cell_vectors).T
    x = (r_flat @ B) * (2.0 * jnp.pi)
    grid_axes = tuple(range(beta_g.ndim - 3, beta_g.ndim))
    beta_g_zc = jnp.fft.fftshift(beta_g, axes=grid_axes)
    bzc_flat = beta_g_zc.reshape((-1,) + beta_g_zc.shape[-3:])
    result_flat = nufft2(
      bzc_flat, x[:, 0], x[:, 1], x[:, 2], iflag=+1, eps=_nufft_eps_nl()
    )
    beta_xi = result_flat.reshape((nk, nb, nm) + target_shape)
    if bloch_phase is not None:
      beta_xi = beta_xi * bloch_phase
    return beta_xi

  phase = jnp.exp(1j * jnp.einsum("rd, ...d -> r...", r_flat, g_grid_phys))

  beta_flat = jnp.einsum(
    "kbm..., r... -> kbmr", beta_g, phase
  )

  beta_xi = beta_flat.reshape(nk, nb, nm, *target_shape)
  if bloch_phase is not None:
    beta_xi = beta_xi * bloch_phase
  return beta_xi


__all__ = [
  "NonlocalProjectors",
  "potential_nonlocal_psi_reciprocal",
  "energy_nonlocal",
  "hamiltonian_nonlocal",
  "evaluate_beta_on_xi_grid",
  "fold_points_to_cell",
]


def _nufft_eps_nl() -> float:
  """NUFFT tolerance for the projectors: fdpw.potential.set_nufft_eps, else 1e-6."""
  from fdpw.potential import _get_nufft_eps

  return _get_nufft_eps(None)
