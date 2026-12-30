"""Closed-form Hellmann-Feynman ionic forces for FDPW (Coulomb / ANC a=-1).

Implements Gygi 1993 Eq. 22:

    F_n^i = ∫ ρ(x) ∂V_n(x - R_n)/∂x^i d^3 x

with the kinetic / Hartree / xc terms making no explicit contribution
because the basis (the ξ-grid + flow) does not depend on R (Sec. II-C,
paragraph after Eq. 21). For Ewald-split V_ext we use:

  - SR (real-space):  jax.grad on a closed-form scalar that sums
    `Σ_{k,n,L} ρ_k · J_k · dV · -Z_n · erfc(η|x_k − R_n − L|)/|x_k − R_n − L|`
    with the singular self-pair masked out (matches `ewald_short_range_pot`).

  - LR (reciprocal):  jax.grad on a closed-form scalar
    `−4π · Re Σ_G S(G) · n_g(G)/G^2 · ρ̃(G)*` with ρ̃(G) precomputed via
    forward NUFFT (no autograd through it). The structure factor uses
    `S(G) = Σ_n Z_n exp(+iG·R_n)`, matching the inverse-FT
    sign convention in `eval_fourier_func_direct` (which uses `exp(-iG·r)`
    rather than the standard `exp(+iG·r)`). This makes the analytical force
    a *drop-in* replacement for `jax.grad(vext + E_nn)`.

The point is to (a) avoid storing the full vext autograd tape (no NUFFT in
the position-gradient graph) and (b) avoid manual derivative bookkeeping
(jax.grad takes the derivative of a small Σ_G/Σ_k expression). Currently
only the bare-Coulomb case (ANC a = -1) is implemented.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jaxtyping import Array, Float

from fdpw.grids import post_proc_r_grid
from fdpw.laplace_beltrami import LBKernels


def _compute_rho_G(
  rho_grid: Float[Array, "Gx Gy Gz"],
  K: LBKernels,
  A: Float[Array, "3 3"],
  G_grid: Float[Array, "Kx Ky Kz 3"],
  *,
  use_nufft: bool,
  nufft_eps: float = 1e-6,
) -> Float[Array, "Kx Ky Kz"]:
  """Compute ρ̃(G) = (1/Ω) ∫ ρ(x) exp(-iG·x) d^3 x on ``G_grid``.

  The real-space density quadrature grid and reciprocal Ewald grid need not
  have the same shape. Forward only (no autograd): the LR force code below
  differentiates a closed-form scalar that treats ρ̃(G) as a constant.
  """
  dim = int(K.dim)
  rho_spatial = rho_grid
  if rho_spatial.ndim > dim:
    rho_spatial = jnp.sum(
      rho_spatial, axis=tuple(range(rho_spatial.ndim - dim))
    )
  grid_shape = tuple(int(x) for x in rho_spatial.shape[-dim:])
  if tuple(grid_shape) == tuple(K.grid_shape_fine):
    J = jnp.exp(K.m) * K.s
    r_flat = K.R.reshape(-1, K.R.shape[-1])
  elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
    J = jnp.exp(K.m) * K.s_coarse
    r_flat = K.R_coarse.reshape(-1, K.R_coarse.shape[-1])
  else:
    raise ValueError(f"_compute_rho_G: unexpected grid shape {grid_shape}")
  r_flat = post_proc_r_grid(A, r_flat)

  vol = jnp.abs(jnp.linalg.det(A))
  real_dtype = jnp.result_type(
    rho_spatial.dtype, J.dtype, A.dtype, G_grid.dtype
  )
  dV = jnp.asarray(
    (2.0 * np.pi) ** dim / float(np.prod(grid_shape)), dtype=real_dtype
  )
  weighted_rho = (
    rho_spatial.reshape(-1).astype(real_dtype)
    * J.reshape(-1).astype(real_dtype)
  ) * dV
  reciprocal_shape = tuple(int(x) for x in G_grid.shape[:-1])

  if use_nufft:
    try:
      from jax_finufft import nufft1
      x = _nufft_angles(r_flat, A)
      rho_G_zc = nufft1(
        reciprocal_shape,
        weighted_rho.astype(jnp.complex128),
        x[:, 0], x[:, 1], x[:, 2],
        eps=nufft_eps,
        iflag=-1,
      )
      rho_G = jnp.fft.ifftshift(rho_G_zc, axes=tuple(range(dim))) / vol
      return rho_G
    except (ModuleNotFoundError, NotImplementedError, ValueError):
      pass

  G_flat = G_grid.reshape(-1, dim)
  chunk = 4096
  nG = G_flat.shape[0]
  rho_G_acc = jnp.zeros(nG, dtype=jnp.complex128)
  for start in range(0, nG, chunk):
    end = min(start + chunk, nG)
    phase = jnp.exp(-1j * (G_flat[start:end] @ r_flat.T))
    rho_G_acc = rho_G_acc.at[start:end].set(phase @ weighted_rho.astype(jnp.complex128))
  rho_G = (1.0 / vol) * rho_G_acc
  return rho_G.reshape(reciprocal_shape)


def _nufft_angles(
  r_flat: Float[Array, "n 3"],
  A: Float[Array, "3 3"],
) -> Float[Array, "n 3"]:
  """Return dimensionless reciprocal angles for row-vector cell conventions."""
  B = 2.0 * jnp.pi * jnp.linalg.inv(A).T
  return r_flat @ B.T
