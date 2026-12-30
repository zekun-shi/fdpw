# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Density mixing, Kerker preconditioning and plane-wave Hamiltonian operations.

The DIIS extrapolation uses residuals of the density. See Pulay,
J. Comput. Chem. 3, 556 (1982), and Hamann, Phys. Rev. B 51, 7337 (1995).
"""

from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np


def _diis_solve_alpha(errors, size, eps=1e-12):
  """Pulay coefficients α from the residual Gram matrix B[i,j] = ⟨R_i, R_j⟩.

  Solves the constrained min-norm problem
    min_α ||Σ α_i R_i||²   s.t.  Σ α_i = 1
  via the bordered linear system. Returns α of length m, with α_k = 0
  for k ≥ size (these slots haven't been filled yet).
  """
  m = errors.shape[0]
  mask = (jnp.arange(m) < size).astype(jnp.float64)
  mask_mat = mask[:, None] * mask[None, :]
  E = errors.reshape((m, -1)).astype(jnp.complex128)
  B = jnp.real(jnp.matmul(jnp.conj(E), jnp.transpose(E)))
  B = B * mask_mat
  diag_pad = (1.0 - mask) * 1.0e30
  B_padded = B + jnp.diag(diag_pad)
  A = jnp.zeros((m + 1, m + 1), dtype=jnp.float64)
  A = A.at[:m, :m].set(B_padded + 1e-14 * jnp.eye(m, dtype=jnp.float64))
  A = A.at[:m, m].set(mask)
  A = A.at[m, :m].set(mask)
  rhs = jnp.zeros((m + 1,), dtype=jnp.float64).at[m].set(1.0)
  sol = jnp.linalg.solve(A, rhs)
  alpha = sol[:m] * mask
  alpha = alpha / (jnp.sum(alpha) + 1e-30)
  return alpha


def density_diis_init(max_hist: int, density_shape: tuple, dtype=jnp.float32):
  zeros = jnp.zeros((max_hist,) + tuple(density_shape), dtype=dtype)
  return {
    "densities": zeros,
    "outputs": zeros,
    "errors": zeros,
    "size": jnp.array(0, dtype=jnp.int32),
    "head": jnp.array(0, dtype=jnp.int32),
  }


def density_diis_update(state, density_in, density_out, mixing_beta,
                        precond=None, eps=1e-12):
  """GPAW/Pulay density mixing step.

  Given current input density ρ_in and output density ρ_out (from one
  SCF cycle), pushes the new (ρ_in, ρ_out, R=ρ_out−ρ_in) to history and
  returns the next input density:

      ρ_new = Σ_i α_i ρ_in_i  +  β · M · Σ_i α_i R_i

  where α minimizes ||Σ_i α_i R_i|| s.t. Σα_i = 1, and M is an optional
  preconditioner (e.g. Kerker) applied to the residual extrapolation.

  Refs: Pulay (1980); GPAW gpaw/mixer.py BaseMixer.mix_density.
  """
  residual = density_out - density_in
  densities = jax.lax.dynamic_update_index_in_dim(
    state["densities"], density_in, state["head"], axis=0,
  )
  outputs = jax.lax.dynamic_update_index_in_dim(
    state["outputs"], density_out, state["head"], axis=0,
  )
  errors = jax.lax.dynamic_update_index_in_dim(
    state["errors"], residual, state["head"], axis=0,
  )
  max_hist = densities.shape[0]
  head = (state["head"] + 1) % max_hist
  size = jnp.minimum(state["size"] + 1, max_hist)
  new_state = {
    "densities": densities,
    "outputs": outputs,
    "errors": errors,
    "size": size,
    "head": head,
  }

  def _first_step():
    r = density_out - density_in
    r_pc = precond(r) if precond is not None else r
    return density_in + mixing_beta * r_pc

  def _full_diis():
    alpha = _diis_solve_alpha(errors, size, eps=eps)
    rho_extrap = jnp.tensordot(alpha.astype(densities.dtype), densities, axes=(0, 0))
    res_extrap = jnp.tensordot(alpha.astype(errors.dtype), errors, axes=(0, 0))
    res_pc = precond(res_extrap) if precond is not None else res_extrap
    return rho_extrap + mixing_beta * res_pc

  mixed = jax.lax.cond(size < 2, _first_step, _full_diis)
  return new_state, mixed


def make_kerker_precond(K_lb, cell_vectors, num_electrons, q0_sq=None):
  """Kerker density-residual preconditioner with Thomas-Fermi screening:
    δρ(G) ← δρ(G) · |G|² / (|G|² + q₀²)
  where q₀² ~ k_F² is the TF screening wave vector. Damps long-wavelength
  components — the main cause of slow SCF convergence.

  We operate on the FINE grid (where ρ lives in our impl).
  """
  fine_shape = tuple(int(s) for s in K_lb.grid_shape_fine)
  cell = jnp.asarray(cell_vectors)
  B_recip = 2 * jnp.pi * jnp.linalg.inv(cell).T
  freqs = [jnp.fft.fftfreq(s, d=1.0 / s) for s in fine_shape]
  Gx, Gy, Gz = jnp.meshgrid(*freqs, indexing="ij")
  G_frac = jnp.stack([Gx, Gy, Gz], axis=-1)
  G_cart = G_frac @ B_recip
  G2 = jnp.sum(G_cart ** 2, axis=-1)
  G2_safe = jnp.where(G2 < 1e-12, 1.0, G2)

  if q0_sq is None:
    vol = float(jnp.abs(jnp.linalg.det(cell)))
    rs = (3.0 * vol / (4.0 * float(jnp.pi) * float(num_electrons))) ** (1.0 / 3.0)
    q0_sq = float((12.0 / float(jnp.pi)) ** (2.0 / 3.0) / rs)

  q0_sq_arr = jnp.asarray(q0_sq, dtype=G2.dtype)

  def _apply(R):
    R_g = jnp.fft.fftn(R)
    factor = G2_safe / (G2_safe + q0_sq_arr)
    factor = jnp.where(G2 < 1e-12, 1.0, factor)
    R_g_pc = R_g * factor
    return jnp.real(jnp.fft.ifftn(R_g_pc))

  return _apply


def _make_h_pot_matvec(K, V_eff_xi, freq_flat_idx, grid_shape_coarse):
  """Build a *matrix-free* V_eff matvec in the compact PW basis.

  Action on (n_basis, n_cols) coefficient block:
    1. Expand compact coefficients to coarse G-grid (zero-fill outside mask).
    2. IFFT to fine real-space grid (zero-padding embedding).
    3. Multiply pointwise by V_eff(x) on the fine grid.
    4. FFT back, project onto compact basis (read off active G indices).

  Avoids materializing the n_basis × n_basis matrix — critical at large N
  (at N=48 the dense matrix is ~100 GB and OOMs immediately).
  """
  dim = int(K.dim)
  fine_shape = tuple(int(s) for s in K.grid_shape_fine)
  coarse_shape = tuple(int(s) for s in grid_shape_coarse)

  pads = []
  for i in range(3):
    total = fine_shape[i] - coarse_shape[i]
    before = int(total // 2)
    after = int(total - before)
    pads.append((before, after))
  pad_spec = [(0, 0), (0, 0), (0, 0)] + pads
  axes = list(range(3, 6))
  flat_size_coarse = int(np.prod(coarse_shape))
  n_fine = int(np.prod(fine_shape))
  scale_to_real = (n_fine / jnp.sqrt((2 * jnp.pi) ** dim)).astype(jnp.complex64)
  scale_to_g = (jnp.sqrt((2 * jnp.pi) ** dim) / n_fine).astype(jnp.complex64)

  def _apply(C):
    """C: (n_basis, n_cols) complex; returns (n_basis, n_cols)."""
    n_cols = C.shape[-1]
    C_full = jnp.zeros((1, 1, n_cols, flat_size_coarse), dtype=C.dtype)
    C_full = C_full.at[..., :, freq_flat_idx].set(C.T)
    C_full = C_full.reshape((1, 1, n_cols) + coarse_shape)

    C_zc = jnp.fft.fftshift(C_full, axes=axes)
    C_pad = jnp.fft.ifftshift(jnp.pad(C_zc, pad_spec), axes=axes)
    psi_xi = jnp.fft.ifftn(C_pad, s=fine_shape, axes=axes) * scale_to_real

    V_psi = V_eff_xi[None, None, None] * psi_xi

    V_psi_g = jnp.fft.fftn(V_psi, axes=axes) * scale_to_g
    V_psi_g_zc = jnp.fft.fftshift(V_psi_g, axes=axes)
    crops = []
    for i in range(3):
      start = pads[i][0]
      crops.append(slice(start, start + coarse_shape[i]))
    V_psi_g_coarse = V_psi_g_zc[(slice(None),) * 3 + tuple(crops)]
    V_psi_g_coarse = jnp.fft.ifftshift(V_psi_g_coarse, axes=axes)

    V_psi_flat = V_psi_g_coarse.reshape((1, 1, n_cols, flat_size_coarse))
    out = V_psi_flat[0, 0][:, freq_flat_idx]
    return out.T

  return _apply


def _build_t_diag(K, G_grid_coarse, freq_flat_idx, kvec):
  """Exact diagonal of the LB kinetic in compact PW basis.

  Derivation:
  the diagonal Pauli kinetic submatrix at G'=G in ξ-space simplifies to a
  position-averaged metric (the Bosonic and Unitary contributions vanish
  on the diagonal under the equal-density constraint):

      T_{G,G} = ½ · (G+k)ᵀ ⟨g_inv⟩_ξ (G+k)

  where ⟨g_inv⟩_ξ = (1/N_ξ) ∑_ξ J⁻¹(ξ) J⁻ᵀ(ξ) is the mean inverse-metric
  over the coarse ξ-grid (a single 3×3 matrix). At identity flow J=I and
  this reduces to ½|G+k|² (standard PW kinetic). For non-identity flow
  the average — not a single grid-point lookup — is the exact diagonal.
  """
  dim = int(K.dim)
  G_active = jnp.asarray(G_grid_coarse).reshape(-1, dim)[freq_flat_idx]
  g_inv_avg = jnp.mean(jnp.asarray(K.g_inv_coarse), axis=tuple(range(dim)))
  Gk = G_active + kvec.reshape(1, dim)
  return 0.5 * jnp.real(jnp.einsum("ga,ab,gb->g", Gk, g_inv_avg, Gk))


def _make_fdpw_kinetic_matvec(K, G_grid_coarse, freq_flat_idx, grid_shape_coarse, kvec):
  """Matrix-free FDPW kinetic operator T̂ in compact PW basis.

  Implements (½) (W† g_inv W) ψ where W = ∇ξS − A'S on the ξ-grid (LB kinetic
  with minimal coupling). For non-identity flow g_inv and A' vary in space.
  For identity flow this reduces to the diagonal kinetic (G+k)ᵀg_inv(G+k)/2.

  Action on C: (n_basis, n_cols):
    1. Expand to coarse G grid (zero-fill outside mask).
    2. Multiply by 1j(G+k) → grad in G space, IFFT both to xi-space → S, ∇ξS.
    3. W = ∇ξS − A'·S on coarse grid.
    4. Contract with g_inv_coarse: M[a,b] = Σ_a' g_inv[a,a'] W[a']
       Compute T̂ψ_xi = -i div(g_inv W) + (A'·g_inv W)/2  --- via the
       adjoint of the W operator (½ ⟨W,g_inv W⟩ = ½ ⟨S, T̂ S⟩).
    5. FFT back and read off compact G indices.
  """
  dim = int(K.dim)
  coarse_shape = tuple(int(s) for s in grid_shape_coarse)
  M_coarse = int(np.prod(coarse_shape))
  flat_size_coarse = M_coarse
  axes = list(range(3, 6))
  prefac = (M_coarse / jnp.sqrt((2 * jnp.pi) ** dim)).astype(jnp.complex64)
  prefac_inv = (jnp.sqrt((2 * jnp.pi) ** dim) / M_coarse).astype(jnp.complex64)

  G_coarse = jnp.asarray(G_grid_coarse)
  kvec_arr = jnp.asarray(kvec, dtype=G_coarse.dtype).reshape(*([1] * dim), dim)
  Gk = G_coarse + kvec_arr
  Aprime = jnp.asarray(K.Aprime)
  g_inv = jnp.asarray(K.g_inv_coarse)

  def _apply(C):
    """C: (n_basis, n_cols). Returns T̂ C on the compact PW basis."""
    n_cols = C.shape[-1]
    C_full = jnp.zeros((1, 1, n_cols, flat_size_coarse), dtype=C.dtype)
    C_full = C_full.at[..., :, freq_flat_idx].set(C.T)
    C_g = C_full.reshape((1, 1, n_cols) + coarse_shape)

    S_xi = jnp.fft.ifftn(C_g, axes=axes) * prefac
    grad_hat = 1j * Gk[None, None, None, ...] * C_g[..., None]
    gradS_xi = jnp.fft.ifftn(grad_hat, axes=axes) * prefac

    W = gradS_xi - Aprime[None, None, None, ...] * S_xi[..., None]

    M = jnp.einsum("xyzab,sknxyzb->sknxyza", g_inv, W)
    M_g = jnp.fft.fftn(M, axes=axes) * prefac_inv
    Gk_M = jnp.einsum("xyza,sknxyza->sknxyz", Gk, M_g)
    AM_xi = jnp.einsum("xyza,sknxyza->sknxyz", Aprime, M)
    AM_g = jnp.fft.fftn(AM_xi, axes=axes) * prefac_inv
    T_C_g = -0.5 * (1j * Gk_M + AM_g)
    T_C_flat = T_C_g.reshape((1, 1, n_cols, flat_size_coarse))
    out = T_C_flat[0, 0][:, freq_flat_idx]
    return out.T

  return _apply
