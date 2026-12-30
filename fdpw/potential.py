"""
External potential (Vext) via Ewald decomposition and ANC real-space evaluation.

Functional, minimal, and JAX-friendly. No OOP, no global state.

Main features
- Ewald split: short-range erfc/r (real space) + long-range (reciprocal space)
- Real-space ANC potential: sum of V_ANC(|r−R_i−R|) over periodic images

"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from absl import logging
from jax.scipy.special import erf, erfc
from jaxtyping import Array, Float

from fdpw._vendor.anc import v_anc, v_anc_zerofreq_approx

from .grids import g_vectors

A_TO_B_TABLE = jnp.array(
  [
    0.0,
    -3.6442293856e-01,
    -1.9653418982e-01,
    -1.3433604753e-01,
    -1.0200558466e-01,
    -8.2208091118e-02,
    -6.8842555167e-02,
    -5.9213652850e-02,
    -5.1947028250e-02,
    -4.6268559218e-02,
    -4.1708913494e-02,
    -3.7967227308e-02,
    -3.4841573775e-02,
  ]
)


def _b_from_a_jax(a: int) -> jax.Array:
  """Pure-JAX mapping a -> b using a small lookup table.

  Clips a to [0, 12]; index 0 is unused and returns 0.0.
  """
  idx = jnp.clip(jnp.asarray(a, dtype=jnp.int32), 0, A_TO_B_TABLE.shape[0] - 1)
  return A_TO_B_TABLE[idx]


_NUFFT_EPS_DEFAULT: float | None = None


def set_nufft_eps(eps: float | None) -> None:
  """Set the NUFFT tolerance used wherever a call site does not pass one explicitly.

  NUFFT evaluates the V_ext and NCPP local series at the mapped points; its relative
  tolerance bounds their accuracy (1e-6 relative is ~1e-4 Ha in E_ext of diamond).
  None gives the default 1e-6 (or FDPW_NUFFT_EPS).
  """
  global _NUFFT_EPS_DEFAULT
  _NUFFT_EPS_DEFAULT = None if eps is None else float(eps)


def _get_nufft_eps(eps: float | None = None) -> float:
  """Resolve NUFFT eps: explicit arg, then set_nufft_eps, then FDPW_NUFFT_EPS, then 1e-6."""
  if eps is not None:
    return float(eps)
  if _NUFFT_EPS_DEFAULT is not None:
    return _NUFFT_EPS_DEFAULT
  import os as _os

  return float(_os.environ.get("FDPW_NUFFT_EPS", "1e-6"))


def translation_vectors(
  cell_vectors: Float[Array, "3 3"], cutoff: float, dimension: int = 3
) -> Float[Array, "nR 3"]:
  """Real-space lattice translations R within a sphere of radius `cutoff`.

  Builds a uniform integer grid and filters by ||R|| <= cutoff.

  Args:
    cell_vectors: Lattice vectors, shape (3, 3).
    cutoff: Cutoff radius for translations.
    dimension: Periodic dimensionality (0, 1, 2, or 3). Default 3.
      For dimension < 3, translations in non-periodic directions are set to 0.

  Returns:
    Lattice translation vectors within cutoff, shape (nR, 3).
  """
  A = np.asarray(cell_vectors)
  spatial_dim = A.shape[0]

  if dimension == 0:
    return jnp.zeros((1, 3))

  vol = abs(np.linalg.det(A))
  n_max = []
  for i in range(spatial_dim):
    if i >= dimension:
      n_max.append(0)
    else:
      j, k = (i + 1) % 3, (i + 2) % 3
      cross = np.cross(A[j, :], A[k, :])
      h_i = vol / np.linalg.norm(cross)
      n_i = int(np.ceil(cutoff / h_i)) + 1
      n_max.append(n_i)

  ranges = []
  for i in range(spatial_dim):
    n = n_max[i]
    ranges.append(np.arange(-n, n + 1))

  grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1)
  grid = grid.reshape((-1, spatial_dim))
  R = grid @ A
  mask = np.linalg.norm(R, axis=1) <= cutoff + 1e-12
  return jnp.asarray(R[mask])


def tau_R_norm_grid(
  r: Float[Array, 3], positions: Float[Array, "na 3"], R_grid: Float[Array, "nR 3"]
) -> Float[Array, "na nR"]:
  """Distances ||r − (τ_i + R)|| for all atoms i and translations R."""
  tau_R = positions[:, None, :] + R_grid[None, :, :]
  d = r[None, None, :] - tau_R
  return jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-20)


def ewald_short_range_kernel(r: Float[Array, "*"], bandwidth: float) -> Float[Array, "*"]:
  return erfc(r / bandwidth) / r


def ewald_long_range_kernel(
  r: Float[Array, "*"], bandwidth: float, epsilon: float = 1e-8
) -> Float[Array, "*"]:
  return jnp.where(r <= epsilon, 2.0 / (jnp.sqrt(jnp.pi) * bandwidth), erf(r / bandwidth) / r)


SR_MASK_N_SIGMA = 6.0


def sr_mask_radius(bandwidth):
  """Radius below which the short-range Ewald kernel is masked out.

  Applies ONLY to the electron-nucleus potential sampled on a quadrature grid.
  The nuclear lattice sum in `nuclear_repulsion_energy_periodic` uses a balanced
  Ewald bandwidth of order 1 Bohr and is an exact sum, not a quadrature: there
  only the exact self-pair may be removed, and widening the mask there deletes
  real neighbour pairs. `bandwidth` may be a traced array (it is a jit argument
  on the vext path), so the maximum is taken with jnp, not Python.
  """
  if bandwidth is None:
    return 1e-9
  return jnp.maximum(1e-9, SR_MASK_N_SIGMA * jnp.asarray(bandwidth))


def remove_singularity(
  r: Float[Array, "na nR"], mask_radius=1e-9
) -> Float[Array, "na nR"]:
  """Mask the kernel inside `mask_radius`. Default: the exact singular point only."""
  return jnp.where(r <= mask_radius, 1e20, r)


def ewald_short_range_pot(
  r: Float[Array, 3],
  bandwidth: float,
  positions: Float[Array, "na 3"],
  charges: Float[Array, " na"],
  vol: float,
  R_grid: Float[Array, "nR 3"],
  *,
  include_g0_correction: bool = True,
) -> Float[Array, ""]:
  """Compute short-range Ewald potential at point r.

  Args:
    include_g0_correction: If True, subtract the G=0 background correction.
      Should be True for E_nn computation, False for vext computation.
  """
  r_tau_R = tau_R_norm_grid(r, positions, R_grid)
  V_sr = (
    ewald_short_range_kernel(remove_singularity(r_tau_R, sr_mask_radius(bandwidth)), bandwidth)
    * charges[:, None]
  ).sum(
    (-1, -2)
  )
  if include_g0_correction:
    eta = 1.0 / bandwidth
    V_sr -= jnp.sum(charges) * jnp.pi / (eta * eta) / vol
  return V_sr


def gaussian_comp_charge_dist_recp(
  G: Float[Array, "Gx Gy Gz 3"],
  bandwidth: float,
  positions: Float[Array, "na 3"],
  charges: Float[Array, " na"],
  vol: float,
) -> Float[Array, "Gx Gy Gz"]:
  Gnorm2 = jnp.sum(G * G, axis=-1)
  eta = 1.0 / bandwidth
  n_g_G = jnp.exp(-Gnorm2 / (4.0 * eta * eta))
  z = (charges * jnp.exp(1j * jnp.einsum("...d,nd->...n", G, -positions))).sum(-1)
  return (1.0 / vol) * z * n_g_G


def ewald_long_range_pot_recp(
  G: Float[Array, "Gx Gy Gz 3"],
  bandwidth: float,
  positions: Float[Array, "na 3"],
  charges: Float[Array, " na"],
  vol: float,
) -> Float[Array, "Gx Gy Gz"]:
  Gnorm2 = jnp.sum(G * G, axis=-1)
  n_tot_G = gaussian_comp_charge_dist_recp(G, bandwidth, positions, charges, vol)
  return 4.0 * jnp.pi * n_tot_G / (Gnorm2 + 1e-20)


def ewald_lr_self_interaction(charges: Float[Array, " na"], bandwidth: float) -> Float[Array, ""]:
  eta = 1.0 / bandwidth
  return jnp.sum(charges * charges) * 2.0 * eta / jnp.sqrt(jnp.pi)


def ewald_pair_pad(cell_vectors: Float[Array, "3 3"]) -> float:
  """Longest diagonal of the cell parallelepiped, max over s in {+-1}^3 of |s . A| (rows of A are
  the lattice vectors).

  The real-space Ewald sums run over pair distances |tau_a - tau_b + R| with R from a sphere of
  translations, so the sphere must reach the kernel cutoff PLUS the largest |tau_a - tau_b|; this
  bounds it for atoms whose fractional coordinates span less than one cell per axis (the task
  checks it, see ewald_pair_pad_covers). Without it the nuclear
  energy of MgO (O at a/2 (1,1,1), 6.9 bohr from Mg) would come out 8.4 mHa too low,
  diamond and c-BN (second atom at a/4 (1,1,1) or +-a/8) about 6 microHa.
  """
  import itertools

  A = np.asarray(cell_vectors, dtype=float)
  return float(max(np.linalg.norm(np.asarray(sg, float) @ A)
                   for sg in itertools.product((-1.0, 1.0), repeat=3)))


def ewald_pair_pad_covers(cell_vectors, positions) -> tuple[bool, float, float]:
  """(ok, max_ab |tau_a - tau_b|, pad): whether ewald_pair_pad bounds the actual pairs."""
  P = np.asarray(positions, dtype=float)
  d = P[:, None, :] - P[None, :, :]
  dmax = float(np.sqrt(np.max(np.sum(d * d, axis=-1)))) if P.shape[0] else 0.0
  pad = ewald_pair_pad(cell_vectors)
  return dmax <= pad, dmax, pad


def get_ewald_bw_analytic(cell_vectors: Float[Array, "3 3"], eps: float = 1e-8) -> float:
  """Heuristic analytic bandwidth for Ewald split (fast, search-free)."""
  A = np.asarray(cell_vectors, dtype=float)
  Ls = np.linalg.norm(A, axis=0)
  L_min = float(np.min(Ls)) if Ls.size else 1.0
  bw = max(0.5 * L_min, 1e-3)
  return float(bw)


def compute_ewald_grid_alt(
  cell_vectors: Float[Array, "3 3"],
  bandwidth: float,
  eps: float = 1e-8,
  min_odd: int = 9,
) -> tuple[Float[Array, "nR 3"], Float[Array, "Gx Gy Gz 3"]]:
  """Alternative fast sizing for (R_grid, G_grid) from analytic cutoffs.

  - Real cutoff R_cut ~ bw * sqrt(log(1/eps))
  - Reciprocal cutoff |G|_max ~ 2/bw * sqrt(log(1/eps)); per-axis sizes are
    the smallest odd integers >= min_odd that cover |G|_max along each axis.
  """
  A = np.asarray(cell_vectors, dtype=float)
  L = float(np.log(max(1.0 / float(eps), 1.0)))
  bw = float(bandwidth)
  rc = bw * np.sqrt(L)
  eta = 1.0 / bw
  gcut = 2.0 * eta * np.sqrt(L)

  R_grid = translation_vectors(A, rc + ewald_pair_pad(A))

  B = 2.0 * np.pi * np.linalg.inv(A).T
  sizes = []
  for i in range(3):
    bi = float(np.linalg.norm(B[i]))
    if bi <= 1e-12:
      n = min_odd
    else:
      n = int(np.ceil(gcut / bi))
      n = 2 * max(n, (min_odd - 1) // 2) + 1
      if n % 2 == 0:
        n += 1
      n = max(n, min_odd)
    sizes.append(int(n))
  G_grid = g_vectors(A, (sizes[0], sizes[1], sizes[2]))
  return R_grid, G_grid


def nuclear_repulsion_energy_periodic(
  positions: Float[Array, "na 3"],
  charges: Float[Array, " na"],
  vol: float,
  bandwidth: float,
  R_ewald_grid: Float[Array, "nR 3"],
  G_ewald_grid: Float[Array, "Gx Gy Gz 3"],
) -> Float[Array, ""]:
  def tau_R_norm_grid_for_tau(tau):
    return tau_R_norm_grid(tau, positions, R_ewald_grid)

  tau_tau_R = jax.vmap(tau_R_norm_grid_for_tau)(positions)
  V_sr_tau = (
    ewald_short_range_kernel(remove_singularity(tau_tau_R), bandwidth) * charges[:, None]
  ).sum((-1, -2))
  e_sr = jnp.sum(charges * V_sr_tau)
  eta = 1.0 / bandwidth
  e_sr -= (jnp.sum(charges) ** 2) * jnp.pi / (eta * eta) / vol

  V_lr_G = ewald_long_range_pot_recp(G_ewald_grid, bandwidth, positions, charges, vol)
  V_lr_G = V_lr_G.at[0, 0, 0].set(0.0)
  n_atom_G = (charges * jnp.exp(1j * jnp.einsum("...d,nd->...n", G_ewald_grid, positions))).sum(-1)
  e_lr = jnp.real(jnp.sum(V_lr_G * n_atom_G))

  e_self = ewald_lr_self_interaction(charges, bandwidth)
  return 0.5 * (e_sr + e_lr - e_self)


def eval_fourier_func_nufft(
  f_G,
  rs: Float[Array, "m 3"],
  cell_vectors: Float[Array, "3 3"],
  nufft_eps: float | None = None,
  *,
  row_angles: bool = False,
):
  """Evaluate Re sum_n f_n exp(-i n . x) at the NUFFT angles x of the points rs (one type-2 NUFFT).

  f_G lives on the zero-first index grid of fdpw.grids.g_vectors(cell_vectors, shape): mode n is
  the reciprocal vector G = n @ B, B = 2 pi A^{-T}, the lattice vectors being the ROWS of A
  (a_i . b_j = 2 pi delta_ij). Two angle conventions:

    row_angles=False (default): x = rs @ B, used where the series is sampled point by point (V_ext,
      the NCPP local potential, the Ewald evaluator).
    row_angles=True: x = rs @ B.T, i.e. x_j = b_j . r, so n . x = G . r and the result is
      Re sum_G f_G exp(-i G . r) at the physical points r on any cell. This is the convention
      of _cotangent_to_G and fdpw.forces._nufft_angles, used by the projected V_ext
      (make_vext_fourier_with_analytic_grad).

  The two agree when the lattice matrix is symmetric (B = B^T: the fcc and simple cubic
  cells). On a non-symmetric cell (hexagonal, triclinic) they differ by O(1). There the
  default angles do not evaluate the series at r, but for a point the flows embed by the
  COLUMNS of A, r = (xi / 2 pi) @ A^T (their affine part), they give x = xi exactly, so V o r
  stays periodic on the xi torus; the kinetic metric of identity_lb_kernels,
  (2 pi)^2 (A^T A)^{-1}, is that column convention too. The code mixes the row and column
  conventions, which agree only on symmetric cells, so the projected V_ext refuses the others
  (fdpw.vext_recipe.projected_mode_blockers).

  Calls jax-finufft nufft2 (iflag = -1, zero-centred modes) directly on the current device.
  """
  from jax_finufft import nufft2

  B = 2.0 * jnp.pi * jnp.linalg.inv(cell_vectors).T
  x = rs @ B.T if row_angles else rs @ B
  f_G_zc = jnp.fft.fftshift(f_G, axes=(0, 1, 2))

  result = nufft2(f_G_zc, x[:, 0], x[:, 1], x[:, 2], eps=_get_nufft_eps(nufft_eps))
  return jnp.real(result)


def eval_fourier_func_direct(
  f_G,
  rs: Float[Array, "m 3"],
  g_grid: Float[Array, "Gx Gy Gz 3"],
):
  """Evaluate Fourier series via direct summation (pure JAX)."""

  def at_r(r):
    return jnp.real(jnp.sum(f_G * jnp.exp(-1j * jnp.einsum("...d,d->...", g_grid, r))))

  return jax.vmap(at_r)(rs)


def _as_bool(x) -> bool:
  try:
    import numpy as _np

    return bool(_np.asarray(x))
  except Exception:
    return bool(x)


def vext_fourier(
  cell_vectors: Float[Array, "3 3"],
  positions: Float[Array, "na 3"],
  charges: Float[Array, " na"],
  G_grid_fine: Float[Array, "Gx Gy Gz 3"],
) -> Float[Array, " m"]:
  """
  Naive periodic Coulomb potential via pure reciprocal sum (no Ewald).

  This does not support the usage of local pseudopotentials.

  Builds V_G = 4π/Ω S(G)/G² on a spherical G grid (with V_G[G=0]=0), then
  evaluates at points rs either via NUFFT (fast) or direct dense accumulation.
  """
  vol = jnp.abs(jnp.linalg.det(cell_vectors))
  Gnorm2 = jnp.sum(G_grid_fine * G_grid_fine, axis=-1)

  S_G = (charges * jnp.exp(-1j * jnp.einsum("...d,nd->...n", G_grid_fine, positions))).sum(-1)
  V_G = (4.0 * jnp.pi / vol) * S_G / (Gnorm2 + 1e-20)
  V_G = V_G.at[0, 0, 0].set(0.0)

  return V_G


def ewald_long_range_zerofreq_approx(bandwidth: float, charge: float = 1.0, R: float = 10.0):
  """Zero-frequency (k→0) approximation of the Ewald long-range kernel for charge Z.

  Matches the closed form used to estimate the DC component for ANC-Ewald
  decomposition.
  """
  eta = 1.0 / jnp.asarray(bandwidth)
  Z = jnp.asarray(charge)
  R = jnp.asarray(R)
  res = (
    -Z
    / 4.0
    * (
      2.0 * jnp.exp(-(R**2) * eta**2) * R / eta / jnp.sqrt(jnp.pi)
      + (2.0 * R * R - 1.0 / (eta * eta)) * erf(eta * R)
    )
  )
  return res


def _eval_fourier_field(
  V_G,
  rs: Float[Array, "m 3"],
  g_grid: Float[Array, "Gx Gy Gz 3"],
  cell_vectors: Float[Array, "3 3"],
  *,
  use_nufft: bool,
  nufft_eps: float | None,
  chunk_size: int | None,
):
  """Evaluate Fourier series at sample points (NUFFT or direct)."""
  is_sparse = g_grid.ndim == 2
  if _as_bool(use_nufft) and not is_sparse:
    try:
      return eval_fourier_func_nufft(V_G, rs, cell_vectors, nufft_eps)
    except (ModuleNotFoundError, NotImplementedError, ValueError):
      logging.warning(
        "NUFFT requested but jax-finufft is not installed; falling back to direct sum"
      )
    except Exception as exc:
      logging.warning("NUFFT evaluation failed (%s); falling back to direct summation", exc)
  return eval_fourier_func_direct(V_G, rs, g_grid)


def _ewald_short_range_at_points(
  rs: Float[Array, "m 3"],
  cell_vectors: Float[Array, "3 3"],
  positions: Float[Array, "na 3"],
  charges: Float[Array, " na"],
  R_grid: Float[Array, "nR 3"],
  bandwidth: float,
  *,
  a: int = -1,
  b: float | None = None,
  add_zero_freq: bool = False,
  zero_freq_R: float | None = None,
):
  vol = jnp.abs(jnp.linalg.det(cell_vectors))
  if a == -1:
    return -jax.vmap(
      lambda r: ewald_short_range_pot(
        r, bandwidth, positions, charges, vol, R_grid, include_g0_correction=False
      )
    )(rs)

  bb = jnp.asarray(b) if (b is not None) else _b_from_a_jax(a)

  def diff_at_r(r):
    d = tau_R_norm_grid(r, positions, R_grid)
    vanc = v_anc(d, charges[:, None], a=a, b=bb)
    vlr = charges[:, None] * (-ewald_long_range_kernel(d, bandwidth))
    return jnp.sum(vanc - vlr)

  V_sr = jax.vmap(diff_at_r)(rs)
  if add_zero_freq:
    R0 = (
      jnp.max(jnp.linalg.norm(R_grid, axis=-1)) if zero_freq_R is None else jnp.asarray(zero_freq_R)
    )
    Zs = jnp.asarray(charges)
    v0_anc = jax.vmap(lambda Zi: v_anc_zerofreq_approx(a=a, b=bb, R=R0, Z=Zi))(Zs)
    v0_lr = jax.vmap(lambda Zi: ewald_long_range_zerofreq_approx(bandwidth, charge=Zi, R=R0))(Zs)
    V_sr = V_sr + jnp.sum(v0_anc - v0_lr)
  return V_sr


def vext(
  rs: Float[Array, "m 3"],
  cell_vectors: Float[Array, "3 3"],
  positions: Float[Array, "na 3"],
  charges: Float[Array, " na"],
  *,
  G_grid_fine: Float[Array, "Gx Gy Gz 3"],
  R_grid: Float[Array, "nR 3"] | None = None,
  bandwidth: float | None = None,
  nufft_eps: float | None = None,
  use_nufft: bool = True,
  a: int = -1,
  b: float | None = None,
  add_zero_freq: bool = False,
  zero_freq_R: float | None = None,
  finite: bool = False,
  chunk_size: int | None = None,
  g_mask: Array | None = None,
) -> Float[Array, " m"]:
  """Evaluate V_ext at points rs (finite or periodic; optional Ewald/NUFFT).

  g_mask (optional, shape G_grid_fine.shape[:-1]): multiplies the reciprocal-space
  coefficients, e.g. to truncate the series to a sphere of reciprocal vectors instead of
  the full index box (see fdpw.grids.reciprocal_sphere_mask). None keeps the box.

  Simpler, DRY implementation:
  - finite: direct real-space (Coulomb or ANC)
  - periodic, no Ewald: Fourier only
  - periodic, Ewald: real-space short-range + Fourier long-range
  NUFFT evaluation is always CPU-pinned and never jitted; direct is JAX-friendly.
  """
  if finite:
    R = jnp.asarray(positions)
    Z = jnp.asarray(charges)
    if a == -1:

      def at_r(r):
        d = r[None, :] - R
        inv = 1.0 / jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-12)
        return -jnp.sum(Z * inv)

      return jax.vmap(at_r)(rs)
    bb = jnp.asarray(b) if (b is not None) else _b_from_a_jax(a)

    def at_r(r):
      d = r[None, :] - R
      distances = jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-12)
      return jnp.sum(v_anc(distances, Z, a=a, b=bb))

    return jax.vmap(at_r)(rs)

  if R_grid is None:
    V_G = vext_fourier(cell_vectors, positions, charges, G_grid_fine)
    if g_mask is not None:
      V_G = V_G * g_mask
    V = _eval_fourier_field(
      V_G,
      rs,
      G_grid_fine,
      cell_vectors,
      use_nufft=_as_bool(use_nufft),
      nufft_eps=nufft_eps,
      chunk_size=chunk_size,
    )
    return -V

  if bandwidth is None:
    raise ValueError("Ewald requires a non-None bandwidth")
  V_sr = _ewald_short_range_at_points(
    rs,
    cell_vectors,
    positions,
    charges,
    R_grid,
    bandwidth,
    a=a,
    b=b,
    add_zero_freq=add_zero_freq,
    zero_freq_R=zero_freq_R,
  )
  vol = jnp.abs(jnp.linalg.det(cell_vectors))
  V_G = ewald_long_range_pot_recp(G_grid_fine, bandwidth, positions, charges, vol)

  if G_grid_fine.ndim == 4:
    V_G = V_G.at[0, 0, 0].set(0.0)
  elif G_grid_fine.ndim == 2:
    G_norms_sq = jnp.sum(G_grid_fine**2, axis=-1)
    g0_mask = G_norms_sq < 1e-14
    g0_idx = jnp.where(g0_mask, size=1, fill_value=-1)[0][0]
    V_G = jnp.where(g0_idx >= 0, V_G.at[g0_idx].set(0.0), V_G)
  if g_mask is not None:
    V_G = V_G * g_mask

  V_lr = _eval_fourier_field(
    V_G,
    rs,
    G_grid_fine,
    cell_vectors,
    use_nufft=_as_bool(use_nufft),
    nufft_eps=nufft_eps,
    chunk_size=None,
  )
  return V_sr - V_lr


def compute_cutoff(fn: Callable[[Array], Array], atol: float, init: float = 1.0) -> float:
  """Find r where a positive, monotone-decreasing fn(r) ~= atol using JAXopt.

  Uses a bracketing bisection: find hi so that fn(hi) <= atol, then bisect.
  """
  import jaxopt

  lo = 1e-6
  hi = max(init, lo * 2)
  for _ in range(32):
    val = float(fn(jnp.asarray(hi)))
    if val <= float(atol):
      break
    hi *= 2.0

  def g(x):
    return fn(x) - atol

  bisect_tol = min(atol * 1e-3, 1e-12)
  bisect = jaxopt.Bisection(optimality_fun=g, lower=lo, upper=hi, tol=bisect_tol)
  r_star = bisect.run().params
  return float(r_star)


def _odd_at_least(n: int, at_least: int) -> int:
  n = max(n, at_least)
  return n if (n % 2 == 1) else (n + 1)


def compute_ewald_grids(
  cell_vectors: Float[Array, "3 3"],
  charges: Float[Array, " na"],
  *,
  bandwidth: float,
  atol: float = 1e-12,
) -> tuple[Float[Array, "nR 3"], Float[Array, "Gx Gy Gz 3"]]:
  """Return (R_grid, G_grid) for a given Ewald bandwidth.

  Uses kernel-magnitude cutoffs in real and reciprocal space to size the grids.

  Args:
    cell_vectors: lattice vectors A.
    charges: atomic charges.
    bandwidth: Ewald bandwidth parameter.
    atol: tolerance for cutoff determination.
  """
  A = np.asarray(cell_vectors)
  vol = float(abs(np.linalg.det(A)))
  B = 2.0 * np.pi * np.linalg.inv(A).T

  R_cut_kernel = compute_cutoff(
    lambda r: jnp.sum(jnp.abs(charges)[:, None] * ewald_short_range_kernel(r, bandwidth)),
    atol,
    init=1.0,
  )
  lattice_norms = np.linalg.norm(A, axis=1)
  R_cut_min = float(np.sqrt(np.sum(lattice_norms**2)))
  R_cut = max(R_cut_kernel + ewald_pair_pad(A), R_cut_min)
  R_grid = translation_vectors(cell_vectors, R_cut)

  def v_lr_axis(Gmag):
    g = jnp.asarray(Gmag)
    G2 = g * g
    eta = 1.0 / bandwidth
    n_g = jnp.exp(-G2 / (4.0 * eta * eta))
    S_abs = jnp.sum(jnp.abs(charges))
    return (4.0 * jnp.pi / vol) * S_abs * n_g / (G2 + 1e-20)

  G_cuts = [compute_cutoff(v_lr_axis, atol, init=1.0) for _ in range(3)]
  sizes = []
  for i in range(3):
    b_norm = float(np.linalg.norm(B[i]))
    N_axis = int(np.ceil(G_cuts[i] / b_norm)) if b_norm > 0 else 9
    sizes.append(_odd_at_least(N_axis, 9))
  gshape = (int(sizes[0]), int(sizes[1]), int(sizes[2]))
  G_grid = g_vectors(cell_vectors, gshape)

  from absl import logging

  Rpts = R_grid.shape[0]
  Gpts = gshape[0] * gshape[1] * gshape[2]
  logging.debug(
    f"[compute_ewald_grids] bw={bandwidth:.4f} R_cut={R_cut:.4f} G_cut={G_cuts[0]:.4f} "
    f"gshape={gshape} Rpts={Rpts} Gpts={Gpts}"
  )

  return R_grid, G_grid


def _cotangent_to_G(vbar, rs, G_grid, cell_vectors, use_nufft: bool, nufft_eps: float | None):
  """W(G) = sum_k vbar_k exp(-i G . r_k), matching the exp(-iG.r) convention above."""
  shape = tuple(int(x) for x in G_grid.shape[:-1])
  dim = int(G_grid.shape[-1])
  if use_nufft:
    try:
      from jax_finufft import nufft1

      B = 2.0 * jnp.pi * jnp.linalg.inv(cell_vectors).T
      x = rs @ B.T
      W_zc = nufft1(
        shape, vbar.astype(jnp.complex128), x[:, 0], x[:, 1], x[:, 2],
        eps=_get_nufft_eps(nufft_eps), iflag=-1,
      )
      return jnp.fft.ifftshift(W_zc, axes=tuple(range(dim)))
    except (ModuleNotFoundError, NotImplementedError, ValueError):
      pass
  G_flat = G_grid.reshape(-1, dim)
  out = jnp.zeros(G_flat.shape[0], dtype=jnp.complex128)
  chunk = 4096
  for s0 in range(0, G_flat.shape[0], chunk):
    s1 = min(s0 + chunk, G_flat.shape[0])
    phase = jnp.exp(-1j * (G_flat[s0:s1] @ rs.T))
    out = out.at[s0:s1].set(phase @ vbar.astype(jnp.complex128))
  return out.reshape(shape)


def make_vext_coulomb_with_analytic_grad(
  cell_vectors, charges, G_grid_fine, R_grid, bandwidth, *,
  use_nufft: bool = True, nufft_eps: float | None = None, chunk_size=None,
  g_mask=None,
):
  """Return f(rs, positions) -> V_ext, with an analytic VJP in BOTH arguments.

  Bare-Coulomb Ewald split only (ANC a = -1), which is the case geo_opt supports.
  g_mask: optional reciprocal-space truncation, applied identically to the forward
  series and to its derivative.
  """
  vol = jnp.abs(jnp.linalg.det(cell_vectors))
  eta = 1.0 / bandwidth
  dim = int(G_grid_fine.shape[-1])
  _mask_r = sr_mask_radius(bandwidth)

  def _forward(rs, positions):
    return vext(
      rs, cell_vectors, positions, charges,
      G_grid_fine=G_grid_fine, R_grid=R_grid, bandwidth=bandwidth,
      use_nufft=use_nufft, a=-1, finite=False, chunk_size=chunk_size,
      g_mask=g_mask,
    )

  @jax.custom_vjp
  def f(rs, positions):
    return _forward(rs, positions)

  def f_fwd(rs, positions):
    return _forward(rs, positions), (rs, positions)

  def f_bwd(res, vbar):
    rs, positions = res
    vbar = vbar.astype(jnp.float64)

    tau = positions[:, None, :] + R_grid[None, :, :]
    d_vec = rs[:, None, None, :] - tau[None, :, :, :]
    r2 = jnp.sum(d_vec * d_vec, axis=-1)
    masked = r2 < _mask_r * _mask_r
    r = jnp.where(masked, 1e20, jnp.sqrt(r2 + 1e-30))
    g = erfc(eta * r) / (r2 * r + 1e-300) + (
      2.0 * eta / jnp.sqrt(jnp.pi)
    ) * jnp.exp(-(eta * eta) * r2) / (r2 + 1e-300)
    g = jnp.where(masked, 0.0, g)
    zg = charges[None, :, None] * g
    dVsr_dr = jnp.einsum("kan,kand->kd", zg, d_vec)
    rs_bar = vbar[:, None] * dVsr_dr
    pos_bar = -jnp.einsum("k,kan,kand->ad", vbar, zg, d_vec)

    G_flat = G_grid_fine.reshape(-1, dim)
    G2 = jnp.sum(G_flat * G_flat, axis=-1)
    safe = jnp.where(G2 < 1e-20, 1.0, G2)
    P = jnp.where(
      G2 < 1e-20, 0.0,
      4.0 * jnp.pi * jnp.exp(-G2 / (4.0 * eta * eta)) / (vol * safe),
    )
    if g_mask is not None:
      P = P * jnp.asarray(g_mask).reshape(-1)
    S = (charges[None, :] * jnp.exp(-1j * (G_flat @ positions.T))).sum(-1)
    V_G = (P * S).reshape(G_grid_fine.shape[:-1])

    for i in range(dim):
      coeff = (V_G.reshape(-1) * (1j * G_flat[:, i])).reshape(G_grid_fine.shape[:-1])
      field = _eval_fourier_field(
        coeff, rs, G_grid_fine, cell_vectors,
        use_nufft=use_nufft, nufft_eps=nufft_eps, chunk_size=chunk_size,
      )
      rs_bar = rs_bar.at[:, i].add(vbar * field)

    W = _cotangent_to_G(vbar, rs, G_grid_fine, cell_vectors, use_nufft, nufft_eps).reshape(-1)
    phase_R = jnp.exp(-1j * (G_flat @ positions.T))
    pos_bar = pos_bar + jnp.real(
      jnp.einsum("g,ga,gi->ai", P * W, phase_R, 1j * G_flat)
    ) * charges[:, None]

    return rs_bar, pos_bar

  f.defvjp(f_fwd, f_bwd)
  return f


def make_vext_fourier_with_analytic_grad(
  A, charges, G_grid, bandwidth, *,
  g_mask=None, nufft_eps: float | None = None, position_grad: bool = False,
):
  """Return f(r_flat, positions) -> (P,) real: the long-range part of `vext`, Fourier only.

  This is the evaluator of the projected V_ext (fdpw.vext_recipe.project_vext), which samples
  the series at M_V^3 mapped points (13.8M at M_V = 240).

  Forward. EXACTLY the long-range term of `vext` on the Ewald path, built by the same code:
      V_G  = 4 pi n(G) / G^2,   n(G) = (1/Omega) exp(-G^2 bw^2 / 4) sum_a Z_a exp(-i G . R_a),
      V_G  = 0 at G = 0, then V_G * g_mask (e.g. the f-sphere of vext_recipe.resolve_vext_box),
      f(r) = -Re sum_G V_G exp(-i G . r),
  i.e. Gaussian nuclei of width bw centred at -R_a (the -tau convention of this module) and the
  sign with which the long-range term enters `vext` (which returns V_sr - V_lr). The series is
  evaluated with one type-2 NUFFT at the angles r @ B.T (eval_fourier_func_nufft with
  row_angles=True: the physical phase G . r on any cell, the convention of _cotangent_to_G and
  fdpw.forces._nufft_angles; `vext` keeps r @ B, the same for a symmetric lattice
  matrix), tolerance _get_nufft_eps(nufft_eps).

  No short-range term. At the protocol width (fdpw.ewald_bw_vext = 1e-3) the short-range kernel
  erfc(d/bw)/d is below 3.6e-15/bw outside the 6 bw mask ball and masked inside it, so this
  equals `vext` to about 1e-14 Ha. Dropping it also drops the (P, n_atoms, n_images, 3) arrays
  of make_vext_coulomb_with_analytic_grad's backward pass, 28.5 GB at 240^3 points.

  VJP (jax.custom_vjp; the NUFFT itself is never differentiated, see the note above
  make_vext_coulomb_with_analytic_grad):
      d f / d r^i   = Re sum_G V_G (i G^i) exp(-i G . r)                 three type-2 NUFFTs,
      d f / d R_a^i = Re sum_G P(G) Z_a (i G^i) exp(-i G . R_a) exp(-i G . r),
  P(G) = 4 pi exp(-G^2 bw^2 / 4) / (Omega G^2). The positions cotangent (one type-1 NUFFT,
  called directly: no direct-sum fallback, whose (4096, P) phase blocks would not fit at M_V^3
  points) exists only with position_grad=True. With position_grad=False, differentiating in
  the positions raises ValueError at trace time instead of returning a silent zero force (the
  rule is registered with symbolic zeros, so it knows which inputs are being differentiated).

  G_grid must be a regular (Gx, Gy, Gz, 3) grid in zero-first order (fdpw.grids.g_vectors), which
  the NUFFT needs; bandwidth must be positive (bw = 0 is `vext_fourier`, a different functional).
  """
  try:
    import jax_finufft
  except ModuleNotFoundError as exc:
    raise ImportError(
      "make_vext_fourier_with_analytic_grad needs jax-finufft: the series is evaluated with "
      "NUFFTs at every sample point, and a direct sum costs O(N_G x P)"
    ) from exc
  if bandwidth is None or not float(bandwidth) > 0.0:
    raise ValueError(
      "make_vext_fourier_with_analytic_grad is the long-range part of the Ewald V_ext and needs "
      f"a positive Gaussian width (fdpw.ewald_bw_vext); got {bandwidth!r}"
    )
  G_grid = jnp.asarray(G_grid)
  if G_grid.ndim != 4 or int(G_grid.shape[-1]) != 3:
    raise ValueError(
      "make_vext_fourier_with_analytic_grad needs a regular (Gx, Gy, Gz, 3) reciprocal grid in "
      f"zero-first order (fdpw.grids.g_vectors); got shape {tuple(G_grid.shape)}"
    )
  mask = None if g_mask is None else jnp.asarray(g_mask)
  if mask is not None and tuple(mask.shape) != tuple(G_grid.shape[:-1]):
    raise ValueError(
      f"g_mask shape {tuple(mask.shape)} does not match the reciprocal grid "
      f"{tuple(G_grid.shape[:-1])}"
    )
  from jax.custom_derivatives import SymbolicZero

  cell = jnp.asarray(A)
  charges = jnp.asarray(charges)
  bw = float(bandwidth)
  eta = 1.0 / bw
  vol = jnp.abs(jnp.linalg.det(cell))
  dim = 3

  def _coefficients(positions):
    """V_G as `vext` builds its long-range series on the Ewald path (same calls, same order)."""
    V_G = ewald_long_range_pot_recp(G_grid, bw, positions, charges, vol)
    V_G = V_G.at[0, 0, 0].set(0.0)
    if mask is not None:
      V_G = V_G * mask
    return V_G

  def _series(coeff, r_flat):
    """Re sum_G coeff_G exp(-i G . r) at every point: one type-2 NUFFT at the angles r @ B.T."""
    return eval_fourier_func_nufft(coeff, r_flat, cell, nufft_eps, row_angles=True)

  def _cotangent(vbar, r_flat):
    """W(G) = sum_k vbar_k exp(-i G . r_k) on the zero-first grid: one type-1 NUFFT.

    The NUFFT branch of _cotangent_to_G, called directly: its direct-sum fallback would build
    (4096, P) phase blocks, about 0.9 TB at P = 240^3.
    """
    from jax_finufft import nufft1

    B = 2.0 * jnp.pi * jnp.linalg.inv(cell).T
    x = r_flat @ B.T
    W_zc = nufft1(
      tuple(int(n) for n in G_grid.shape[:-1]), vbar.astype(jnp.complex128),
      x[:, 0], x[:, 1], x[:, 2], eps=_get_nufft_eps(nufft_eps), iflag=-1,
    )
    return jnp.fft.ifftshift(W_zc, axes=tuple(range(dim)))

  @jax.custom_vjp
  def f(r_flat, positions):
    return -_series(_coefficients(positions), r_flat)

  def f_fwd(r_flat, positions):
    if positions.perturbed and not position_grad:
      raise ValueError(
        "make_vext_fourier_with_analytic_grad(position_grad=False) is being differentiated in "
        "the nuclear positions: it has no positions cotangent and would return a zero force. "
        "Build it with position_grad=True."
      )
    r_val, p_val = r_flat.value, positions.value
    V_G = _coefficients(p_val)
    return -_series(V_G, r_val), (r_val, p_val, V_G)

  def f_bwd(res, vbar):
    r_flat, positions, V_G = res
    if type(vbar) is SymbolicZero:
      return None, None
    vbar = jnp.real(vbar)

    r_bar = jnp.stack(
      [vbar * _series(V_G * (1j * G_grid[..., i]), r_flat) for i in range(dim)], axis=-1
    ).astype(r_flat.dtype)
    if not position_grad:
      return r_bar, None

    G_flat = G_grid.reshape(-1, dim)
    G2 = jnp.sum(G_flat * G_flat, axis=-1)
    safe = jnp.where(G2 < 1e-20, 1.0, G2)
    P = jnp.where(
      G2 < 1e-20, 0.0,
      4.0 * jnp.pi * jnp.exp(-G2 / (4.0 * eta * eta)) / (vol * safe),
    )
    if mask is not None:
      P = P * mask.reshape(-1)
    W = _cotangent(vbar, r_flat).reshape(-1)
    phase_R = jnp.exp(-1j * (G_flat @ positions.T))
    pos_bar = jnp.real(
      jnp.einsum("g,ga,gi->ai", P * W, phase_R, 1j * G_flat)
    ) * charges[:, None]
    return r_bar, pos_bar.astype(positions.dtype)

  f.defvjp(f_fwd, f_bwd, symbolic_zeros=True)
  return f
