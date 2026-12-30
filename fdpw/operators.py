import jax
import jax.numpy as jnp
import numpy as np

from jaxtyping import Array, Float

from fdpw.laplace_beltrami import LBKernels
from fdpw.poisson import get_hartree_background, neutralized_source, solve_poisson
from fdpw.types import Coeff, KPoint, Occ
from fdpw.xc import (
  lda_x_energy_density,
  lda_x_potential,
  lda_xc_energy_density,
  lda_xc_potential,
  pbe_c_energy_density,
  pbe_x_energy_density,
  pbe_xc_energy_density,
)

from .grids import g_vectors


def _xi_vol(dim: int) -> float:
  return float((2 * np.pi) ** dim)


def validate_k_vector(c: Coeff, k: KPoint | None, dim: int, fock: bool = False) -> jnp.ndarray:
  """Normalize/validate k-vector to shape (nk, dim) dynamically."""
  if k is None:
    k = jnp.zeros((1, dim), dtype=c.real.dtype)
  else:
    k = jnp.asarray(k)
    if k.ndim == 1:
      if k.shape[-1] != dim:
        raise ValueError(f"k must have size {dim}; got {k.shape}")
      k = k.reshape(1, dim)
    elif k.ndim != 2 or k.shape[-1] != dim:
      raise ValueError(f"k must be (dim,) or (nk,dim); got {k.shape}")
  nk = int(k.shape[0])
  if c.shape[1] != nk and c.shape[1] != 1:
    raise ValueError(f"c's k-axis (size={c.shape[1]}) must equal nk={nk} or be 1.")
  if fock and nk != 1:
    raise AssertionError("Fock mode only supports single k-point for now.")
  return k


def _pad_to_fine(c, grid_shape_coarse, grid_shape_fine, axes):
  """Zero-pad Fourier coefficients from coarse to fine grid for dealiasing."""
  dim = len(grid_shape_coarse)
  c_zc = jnp.fft.fftshift(c, axes=axes)
  pads = []
  for i in range(dim):
    total = int(grid_shape_fine[i] - grid_shape_coarse[i])
    before = int(total // 2)
    after = int(total - before)
    pads.append((before, after))
  n_batch = len(c.shape) - dim
  pad_spec = [(0, 0)] * n_batch + pads
  c_pad = jnp.fft.ifftshift(jnp.pad(c_zc, pad_spec), axes=axes)
  return c_pad


def _kinetic_dealiased_energy_chunked(
  K: LBKernels, c: Coeff, occ: Occ, k, pauli: bool, col_chunk: int
) -> Float:
  """Dealiased kinetic ENERGY, evaluated column by column in blocks of ``col_chunk``.

  Same quantity as kinetic(dealiased=True, fock=False): 1/2 sum_occ <W, g^-1 W> on the
  kinetic quadrature grid, W = grad S - A' S. The (spin, k, band) columns are
  independent, so they are processed in fixed-size blocks with lax.map, each block under
  jax.checkpoint: peak memory is one block of fine-grid fields instead of all of them,
  and reverse-mode AD (the DIIS matvec, the flow gradient) recomputes a block instead of
  storing it.
  """
  dim = int(K.dim)
  fine_shape = tuple(int(s) for s in K.kin_grid_shape)
  coarse_shape = tuple(int(s) for s in K.grid_shape_coarse)
  M_fine = int(np.prod(fine_shape))
  ns, nkc, nb = (int(x) for x in c.shape[:3])
  nk = int(k.shape[0])
  if nkc == 1 and nk > 1:
    c = jnp.broadcast_to(c, (ns, nk, nb) + tuple(c.shape[3:]))
  occ = jnp.broadcast_to(occ, (ns, nk, nb))
  n_col = ns * nk * nb
  c_cols = c.reshape((n_col,) + coarse_shape)
  k_cols = jnp.broadcast_to(k[None, :, None, :], (ns, nk, nb, dim)).reshape(n_col, dim)
  occ_cols = occ.reshape(n_col)
  chunk = max(1, min(int(col_chunk), n_col))
  n_blk = -(-n_col // chunk)
  pad = n_blk * chunk - n_col
  if pad:
    c_cols = jnp.concatenate([c_cols, jnp.zeros((pad,) + coarse_shape, c_cols.dtype)], 0)
    k_cols = jnp.concatenate([k_cols, jnp.zeros((pad, dim), k_cols.dtype)], 0)
    occ_cols = jnp.concatenate([occ_cols, jnp.zeros((pad,), occ_cols.dtype)], 0)

  xi_cell = np.eye(dim) * 2 * np.pi
  G_fine = g_vectors(xi_cell, fine_shape)
  grid_axes = tuple(range(1, 1 + dim))
  prefac = M_fine / np.sqrt(_xi_vol(dim))
  dV_fine = _xi_vol(dim) / M_fine
  if not pauli:
    Ap_fine = getattr(K, "Aprime_fine", None)
    if Ap_fine is None or tuple(Ap_fine.shape[:dim]) != fine_shape:
      raise ValueError(
        "kinetic column chunking needs the exact A' on the kinetic quadrature grid; build "
        "the kernels with kin_dealias_method (fdpw.kinetic_dealias_method)."
      )
  g_inv_fine = K.g_inv_on_kin
  if tuple(g_inv_fine.shape[:dim]) != fine_shape:
    raise ValueError(
      f"kinetic(dealiased=True): g_inv has grid shape {tuple(g_inv_fine.shape[:dim])} but the "
      f"kinetic quadrature grid is {fine_shape}."
    )

  @jax.checkpoint
  def _block(args):
    cb, kb = args
    c_fine = _pad_to_fine(cb, coarse_shape, fine_shape, grid_axes)
    Gk = G_fine[None, ...] + kb.reshape((chunk,) + (1,) * dim + (dim,))
    S = jnp.fft.ifftn(c_fine, axes=grid_axes) * prefac
    gradS = jnp.fft.ifftn(1j * Gk * c_fine[..., None], axes=grid_axes) * prefac
    W = gradS if pauli else gradS - Ap_fine[None, ...] * S[..., None]
    dens = jnp.einsum("...a,...ab,...b->...", jnp.conj(W), g_inv_fine, W)
    return jnp.real(jnp.sum(dens, axis=grid_axes)) * dV_fine

  lapl = jax.lax.map(
    _block,
    (c_cols.reshape((n_blk, chunk) + coarse_shape), k_cols.reshape(n_blk, chunk, dim)),
  ).reshape(-1)
  return 0.5 * jnp.sum(occ_cols * lapl)


def kinetic(
  K: LBKernels,
  c: Coeff,
  occ: Occ,
  G_grid_coarse,
  k: KPoint | None = None,
  fock: bool = False,
  pauli: bool = False,
  dealiased: bool = False,
  col_chunk: int = 0,
) -> Float:
  """Kinetic via minimal coupling on ξ-grid.

  Implements W = ∇ξ S − A' S, and returns 0.5 * Σ_occ ⟨W, P W⟩_ξ.
  Uses zero-first ordering consistently (no fftshift) to match K.P/Aprime.

  Args:
    pauli: if true, computes only the pauli part of the kinetic energy
    dealiased: if true, evaluate W† g_inv W on the KINETIC QUADRATURE grid
      (K.kin_grid_shape, which is K.grid_shape_fine unless the kernels were
      built with a separate kin_dealias_method) instead of the coarse grid.
      REQUIRED for non-identity flows: the coarse-grid form samples g_inv and
      A' pointwise on a grid the wavefunction already fills to its Nyquist, so
      the triple product wraps (Gygi PRB 48, 11692: "care must be taken to
      insure that no FFT aliasing errors appear in the representation of the
      metric tensor and of its determinant"). The wrap is one-sided negative
      and the outer flow optimizer descends on it. For identity flows
      (constant g_inv, A'=0) the coarse grid is exact and this flag is a no-op.
  """
  k = validate_k_vector(c, k, K.dim, fock)

  if dealiased and not fock and int(col_chunk) > 0:
    return _kinetic_dealiased_energy_chunked(K, c, occ, k, pauli, int(col_chunk))

  nk = int(k.shape[0])
  dim = int(K.dim)
  grid_axes = tuple(range(3, 3 + dim))

  if dealiased:
    fine_shape = tuple(int(s) for s in K.kin_grid_shape)
    M_fine = int(np.prod(fine_shape))

    xi_cell = np.eye(dim) * 2 * np.pi
    G_fine = g_vectors(xi_cell, fine_shape)
    Gk_fine = G_fine[None, None, None, ...] + k.reshape(1, nk, 1, *([1] * dim), dim)

    c_fine = _pad_to_fine(c, tuple(int(s) for s in K.grid_shape_coarse), fine_shape, grid_axes)
    grad_hat_fine = 1j * Gk_fine * c_fine[..., None]

    prefac_fine = (M_fine / jnp.sqrt(_xi_vol(dim))).astype(c_fine.real.dtype)
    S_fine = jnp.fft.ifftn(c_fine, axes=grid_axes) * prefac_fine
    gradS_fine = jnp.fft.ifftn(grad_hat_fine, axes=grid_axes) * prefac_fine

    W_fine = gradS_fine
    if not pauli:
      if getattr(K, "Aprime_fine", None) is not None:
        Ap_fine = K.Aprime_fine
        if tuple(Ap_fine.shape[:dim]) != fine_shape:
          raise ValueError(
            f"kinetic(dealiased=True): Aprime_fine has grid shape "
            f"{tuple(Ap_fine.shape[:dim])} but the kinetic quadrature grid is {fine_shape}."
          )
      else:
        spatial_axes_Ap = tuple(range(dim))
        Ap_hat = jnp.fft.fftn(K.Aprime, axes=spatial_axes_Ap)
        Ap_zc = jnp.fft.fftshift(Ap_hat, axes=spatial_axes_Ap)
        coarse_s = tuple(int(s) for s in K.grid_shape_coarse)
        ap_pads = [(0, 0)] * (dim + 1)
        for i in range(dim):
          total = int(fine_shape[i] - coarse_s[i])
          ap_pads[i] = (total // 2, total - total // 2)
        Ap_fine_hat = jnp.fft.ifftshift(jnp.pad(Ap_zc, ap_pads), axes=spatial_axes_Ap)
        scale_Ap = int(np.prod(fine_shape)) / int(np.prod(coarse_s))
        Ap_fine = jnp.fft.ifftn(Ap_fine_hat, axes=spatial_axes_Ap).real * scale_Ap
      W_fine = W_fine - Ap_fine[None, None, None, ...] * S_fine[..., None]

    g_inv_fine = K.g_inv_on_kin
    if tuple(g_inv_fine.shape[:dim]) != fine_shape:
      raise ValueError(
        f"kinetic(dealiased=True): g_inv has grid shape {tuple(g_inv_fine.shape[:dim])} "
        f"but the kinetic quadrature grid is {fine_shape}. Build the LB kernels with "
        f"kin_dealias_method set so g_inv_kin is evaluated on that grid."
      )

    if fock:
      kin_dens = jnp.einsum("skn...a,...ab,skm...b->sknm...", jnp.conj(W_fine), g_inv_fine, W_fine)
    else:
      kin_dens = jnp.einsum("...a,...ab,...b->...", jnp.conj(W_fine), g_inv_fine, W_fine)

    dV_fine = _xi_vol(dim) / M_fine
    if fock:
      red_axes = tuple(range(3 + 1, 3 + 1 + dim))
      H = 0.5 * jnp.sum(kin_dens, axis=red_axes) * dV_fine
      H = 0.5 * (H + jnp.swapaxes(jnp.conj(H), -1, -2))
      return H
    else:
      red_axes = tuple(range(3, 3 + dim))
      lapl = jnp.sum(kin_dens, axis=red_axes) * dV_fine
      e = 0.5 * jnp.sum(occ * lapl)
      return jnp.real(e)
  else:
    Gk = G_grid_coarse[None, None, None, ...] + k.reshape(1, nk, 1, *([1] * dim), dim)
    grad_hat = 1j * Gk * c[..., None]

    M_used = int(np.prod(K.grid_shape_coarse))
    S_xi = jnp.fft.ifftn(c, axes=grid_axes)
    gradS_xi = jnp.fft.ifftn(grad_hat, axes=grid_axes)
    prefac = (M_used / jnp.sqrt(_xi_vol(dim))).astype(S_xi.real.dtype)
    S_xi = S_xi * prefac
    gradS_xi = gradS_xi * prefac

    W = gradS_xi
    if not pauli:
      W -= K.Aprime[None, None, None, ...] * S_xi[..., None]

    g_inv_used = K.g_inv_coarse

  if fock:
    kin_dens = jnp.einsum("skn...a,...ab,skm...b->sknm...", jnp.conj(W), g_inv_used, W)
  else:
    kin_dens = jnp.einsum("...a,...ab,...b->...", jnp.conj(W), g_inv_used, W)

  dV = _xi_vol(dim) / M_used
  if fock:
    red_axes = tuple(range(3 + 1, 3 + 1 + dim))
    H = 0.5 * jnp.sum(kin_dens, axis=red_axes) * dV
    H = 0.5 * (H + jnp.swapaxes(jnp.conj(H), -1, -2))
    return H
  else:
    red_axes = tuple(range(3, 3 + dim))
    lapl = jnp.sum(kin_dens, axis=red_axes) * dV
    e = 0.5 * jnp.sum(occ * lapl)
    return jnp.real(e)


def kinetic_components(
  K: LBKernels,
  c: Coeff,
  occ: Occ,
  G_grid_coarse,
  k: KPoint | None = None,
) -> tuple:
  """Decompose kinetic energy into Bosonic, Unitary, Pauli components.

  Expands W = ∇S - A'S and decomposes 0.5 W†·g⁻¹·W into:
    E_pauli   = 0.5 ∫ (∇S)†·g⁻¹·(∇S)         (standard Laplacian part)
    E_bosonic = 0.5 ∫ (A'S)†·g⁻¹·(A'S)         (gauge/scalar part)
    E_unitary = 0.5 ∫ [-(∇S)†·g⁻¹·(A'S) - (A'S)†·g⁻¹·(∇S)]  (cross terms)

  Returns:
    (e_pauli, e_bosonic, e_unitary) — three real scalars summing to E_kin.
  """
  k = validate_k_vector(c, k, K.dim, fock=False)

  nk = int(k.shape[0])
  dim = int(K.dim)
  grid_axes = tuple(range(3, 3 + dim))
  Gk = G_grid_coarse[None, None, None, ...] + k.reshape(1, nk, 1, *([1] * dim), dim)
  grad_hat = 1j * Gk * c[..., None]

  M = int(np.prod(K.grid_shape_coarse))
  S_xi = jnp.fft.ifftn(c, axes=grid_axes)
  gradS_xi = jnp.fft.ifftn(grad_hat, axes=grid_axes)
  prefac = (M / jnp.sqrt(_xi_vol(dim))).astype(S_xi.real.dtype)
  S_xi = S_xi * prefac
  gradS_xi = gradS_xi * prefac

  A_S = K.Aprime[None, None, None, ...] * S_xi[..., None]

  g_inv = K.g_inv_coarse
  dV = _xi_vol(dim) / M
  red_axes = tuple(range(3, 3 + dim))

  pauli_dens = jnp.einsum("...a,...ab,...b->...", jnp.conj(gradS_xi), g_inv, gradS_xi)
  e_pauli = 0.5 * jnp.real(jnp.sum(occ * jnp.sum(pauli_dens, axis=red_axes) * dV))

  bosonic_dens = jnp.einsum("...a,...ab,...b->...", jnp.conj(A_S), g_inv, A_S)
  e_bosonic = 0.5 * jnp.real(jnp.sum(occ * jnp.sum(bosonic_dens, axis=red_axes) * dV))

  cross1 = jnp.einsum("...a,...ab,...b->...", jnp.conj(gradS_xi), g_inv, A_S)
  cross2 = jnp.einsum("...a,...ab,...b->...", jnp.conj(A_S), g_inv, gradS_xi)
  unitary_dens = -(cross1 + cross2)
  e_unitary = 0.5 * jnp.real(jnp.sum(occ * jnp.sum(unitary_dens, axis=red_axes) * dV))

  return e_pauli, e_bosonic, e_unitary


def kinetic_fourier(
  K: LBKernels, c: Coeff, occ: Occ, G_grid_coarse, k: KPoint | None = None
) -> Float:
  """Kinetic energy via explicit plane-wave formula on the coarse grid.

  Computes 0.5 * Σ_occ |k+G|^2 |c|^2 summed over spatial grid and bands.

  Args:
    K: LBKernels (unused; kept for signature consistency).
    c: Coefficients on base grid, shape (s, k, nb, Nx, Ny, Nz).
    occ: Occupations, shape (s, k, nb).
    G_grid_coarse: Fourier grid for base cell, shape (Nx, Ny, Nz, 3).
    k: Optional k-point(s); shape (3,) or (nk,3). If None, uses Γ.

  Returns:
    Scalar kinetic energy (real).
  """
  k = validate_k_vector(c, k, K.dim, fock=False)

  dim = int(K.dim)
  grid_axes = tuple(range(3, 3 + dim))
  _g = G_grid_coarse[None, None, None, ...]
  _k = k.reshape(1, -1, 1, *([1] * dim), dim)
  e2 = jnp.sum((_g + _k) ** 2, axis=-1)
  e_grid = e2 * (jnp.abs(c) ** 2)
  e = jnp.sum(e_grid, axis=grid_axes)
  e = jnp.sum(e * occ) / 2.0
  return jnp.real(e)


def hartree(
  K: LBKernels,
  density: Float[Array, "Gx Gy Gz"],
  V0: Float[Array, "m m m"] | None = None,
  kohn_sham: bool = False,
  tol: float = 1e-8,
  maxiter: int = 200,
  n_iter: int | None = None,
  G_grid_fine: Array | None = None,
):
  """
  Computes the Hartree energy in FDPW basis.

  Note: This computes the density from coefficients and solves the Poisson equation
  to get the potential, then computes the Hartree energy.
  """
  rho = density
  V, info = solve_poisson(
    K, rho, V0, tol=tol, maxiter=maxiter, n_iter=n_iter, G_grid_fine=G_grid_fine
  )
  V = jax.lax.stop_gradient(V) if kohn_sham else V
  result = hartree_energy(K, V, rho)
  result = 2 * result if kohn_sham else result
  return result, V, info


def hartree_energy(
  K: LBKernels, V: Float[Array, "Gx Gy Gz"], density: Float[Array, "Gx Gy Gz"]
) -> Float:
  """Compute Hartree energy via the FDPW real-space integral.

  In FDPW we evaluate the regularized integral

      E_H = 0.5 * integral_{Omega} V_H(xi) S(xi) dxi,

  where ``S = |J| * rho`` is the metric-weighted density on the uniform xi-grid and
  ``|J| = exp(m) * s`` is assembled from the cached Laplace-Beltrami kernels.
  ``density`` may include leading batch/spin axes; these are summed prior to the
  integration.
  """

  dim = int(K.dim)
  rho = jnp.asarray(density)
  if rho.ndim > dim:
    sum_axes = tuple(range(rho.ndim - dim))
    rho = jnp.sum(rho, axis=sum_axes)

  grid_shape = tuple(int(x) for x in V.shape[-dim:])
  if tuple(grid_shape) == tuple(K.grid_shape_fine):
    J = jnp.exp(K.m) * K.s
  elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
    J = jnp.exp(K.m) * K.s_coarse
  else:
    raise ValueError(f"hartree_energy: unexpected grid shape {grid_shape}")
  cell_measure = (2 * jnp.pi) ** dim
  grid_size = float(np.prod(grid_shape))
  dxi = cell_measure / grid_size

  if get_hartree_background() == "r_uniform":
    energy = 0.5 * jnp.sum(V * neutralized_source(J, rho)) * dxi
  else:
    energy = 0.5 * jnp.sum(V * rho * J) * dxi
  return jnp.real(energy)


def hartree_envelope(
  K: LBKernels,
  V: Float[Array, "Gx Gy Gz"],
  density: Float[Array, "..."],
  G_grid_fine: Array | None = None,
) -> Float:
  """Hartree energy in the variational (envelope) form, for exact gradients.

      L[V] = ∫ V (rho - n_bar) J dxi - 1/(8 pi) ∫ J g^{ab} d_a V d_b V dxi.

  L is concave in V and its maximum, reached at the Poisson solution V_H, is E_H
  (Gygi 1993; the same identity underlies field_energy). By the envelope theorem the
  gradient of E_H with respect to anything else (the map, through J and g; the
  orbitals, through rho) is the partial gradient of L at V = V_H held fixed. V is
  therefore treated as a constant here.

  This matters for the map: the orbitals are |J|^{-1/2} u(xi), so rho J = sum |u|^2
  does not depend on the map, and the Kohn-Sham form 1/2 ∫ V rho J with V frozen has
  zero map gradient. The field-energy term carries the map dependence.

  Fine grid only (field_energy is defined there).
  """
  dim = int(K.dim)
  rho = jnp.asarray(density)
  if rho.ndim > dim:
    rho = jnp.sum(rho, axis=tuple(range(rho.ndim - dim)))
  grid_shape = tuple(int(x) for x in V.shape[-dim:])
  if tuple(grid_shape) != tuple(K.grid_shape_fine):
    raise ValueError(
      f"hartree_envelope: V must be on the fine grid {K.grid_shape_fine}, got {grid_shape}"
    )
  V = jax.lax.stop_gradient(V)
  J = jnp.exp(K.m) * K.s
  dxi = (2 * jnp.pi) ** dim / float(np.prod(grid_shape))
  source_term = jnp.sum(V * neutralized_source(J, rho)) * dxi
  return jnp.real(source_term - field_energy(K, V, G_grid_fine=G_grid_fine))


HARTREE_GRADIENT_MODES = ("gygi", "envelope", "ad_through_pcg")


def hartree_for_gradient(
  K: LBKernels,
  density: Float[Array, "..."],
  V0: Float[Array, "..."] | None,
  *,
  mode: str,
  n_iter: int | None,
  tol: float = 1e-8,
  maxiter: int = 200,
  G_grid_fine: Array | None = None,
):
  """Hartree energy whose gradient is taken with respect to the map and the orbitals.

  Returns (E_H, V_H, PCGInfo). The VALUE is E_H in every mode; the modes differ in the
  gradient:
    "envelope"       exact: the variational form hartree_envelope at the converged V_H.
                     Requires a converged solve, so n_iter must be None (tolerance-driven).
    "gygi"           1/2 ∫ V rho J with V frozen and the value corrected by
                     -stop_gradient(E/2). Exact for the orbitals, ZERO for the map.
    "ad_through_pcg" differentiate through a fixed number of PCG iterations.
  """
  mode = str(mode).lower()
  if mode == "envelope":
    if n_iter is not None:
      raise ValueError(
        "hartree_gradient=envelope needs a converged Poisson solve; set "
        "fdpw.poisson_n_iter=0 (tolerance-driven) instead of a fixed iteration count"
      )
    V, info = solve_poisson(K, density, V0, tol=tol, maxiter=maxiter, n_iter=None,
                            G_grid_fine=G_grid_fine)
    V = jax.lax.stop_gradient(V)
    return hartree_envelope(K, V, density, G_grid_fine=G_grid_fine), V, info
  if mode == "gygi":
    e_h_ks, V, info = hartree(K, density, V0=V0, kohn_sham=True, tol=tol, maxiter=maxiter,
                              n_iter=n_iter, G_grid_fine=G_grid_fine)
    return e_h_ks - jax.lax.stop_gradient(0.5 * e_h_ks), V, info
  if mode == "ad_through_pcg":
    return hartree(K, density, V0=V0, kohn_sham=False, tol=tol, maxiter=maxiter,
                   n_iter=n_iter, G_grid_fine=G_grid_fine)
  raise ValueError(f"hartree gradient mode must be one of {HARTREE_GRADIENT_MODES}, got {mode!r}")


def field_energy(K: LBKernels, V: Float[Array, "..."], G_grid_fine: Array | None = None) -> Float:
  """Electrostatic field energy: E = 1/(8π) ∫ |∇V|² dξ."""
  dim = int(K.dim)
  axes = tuple(range(dim))
  V_hat = jnp.fft.fftn(V.astype(jnp.complex128), axes=axes)
  if G_grid_fine is None:
    xi_cell_vectors = np.eye(dim) * 2 * np.pi
    G = g_vectors(xi_cell_vectors, K.grid_shape_fine)
  else:
    G = G_grid_fine
  grad_V_hat = 1j * G * V_hat[..., None]
  grad_V = jnp.fft.ifftn(grad_V_hat, axes=axes)
  grad_V_squared = jnp.real(jnp.einsum("...a,...ab,...b", grad_V.conj(), K.g_inv, grad_V))
  J = jnp.exp(K.m) * K.s
  dV = (2 * jnp.pi) ** dim / float(np.prod(K.grid_shape_fine))
  weighted = J * grad_V_squared
  E_field = jnp.sum(weighted) * dV / (8 * jnp.pi)
  return E_field


def external(
  K: LBKernels,
  density: Float[Array, "Gx Gy Gz"],
  vext_xi: Float[Array, "Gx Gy Gz"],
) -> Float:
  """External energy from precomputed V_ext on ξ-grid."""
  dim = int(K.dim)
  grid_shape = tuple(int(x) for x in density.shape[-dim:])
  dV = (2 * jnp.pi) ** dim / np.prod(grid_shape)
  if tuple(grid_shape) == tuple(K.grid_shape_fine):
    J = jnp.exp(K.m) * K.s
  elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
    J = jnp.exp(K.m) * K.s_coarse
  else:
    raise ValueError(f"external: unexpected grid shape {grid_shape}")
  e_ext = jnp.sum(vext_xi * density * J) * dV
  return jnp.real(e_ext)


def external_split(
  K: LBKernels,
  density: Float[Array, "Gx Gy Gz"],
  v_sr_xi: Float[Array, "Gx Gy Gz"],
  positions: Float[Array, "na 3"],
  charges: Float[Array, " na"],
  G_grid_phys: Float[Array, "Gx Gy Gz 3"],
  bandwidth: float,
  A: Float[Array, "3 3"],
  return_components: bool = False,
) -> Float:
  """E_ext = SR (real-space ξ-quadrature) + LR (closed-form physical-PW Fourier).

  Mirrors how V_H is solved in curvilinear coords (Hamann 1995a/b PDE solver):
  the long-range Coulomb is summed in physical-space PW basis without ever
  evaluating it on the warped ξ-grid; the short-range piece is bounded so its
  ξ-quadrature error is small. Eliminates the integration-aliasing pathway
  that lets the optimizer drive ρ to single-grid-point spikes.

  Args:
    K: LB kernels.
    density: ρ on the fine grid (any leading batch axes summed inside).
    v_sr_xi: precomputed SR potential on the fine grid (V_ANC − V_η or −Z·erfc/r).
    positions, charges: nuclei.
    G_grid_phys: ignored (kept for signature stability); G-grid built from density shape.
    bandwidth: Ewald bandwidth (η = 1/bandwidth).
    A: cell vectors.
  """
  from fdpw.forces import _compute_rho_G
  from fdpw.grids import g_vectors

  e_sr = external(K, density, v_sr_xi)

  rho_total = density
  if rho_total.ndim > 3:
    sum_axes = tuple(range(rho_total.ndim - 3))
    rho_total = jnp.sum(rho_total, axis=sum_axes)
  spatial_shape = tuple(int(x) for x in rho_total.shape[-3:])
  G_grid_for_rho = g_vectors(A, spatial_shape)
  rho_G = _compute_rho_G(rho_total, K, A, G_grid_for_rho, use_nufft=True, nufft_eps=1e-6)
  dim = G_grid_for_rho.shape[-1]
  G_flat = G_grid_for_rho.reshape(-1, dim)
  G_norm2 = jnp.sum(G_flat * G_flat, axis=-1)
  G_safe = jnp.where(G_norm2 < 1e-20, 1.0, G_norm2)
  inv_G2 = jnp.where(G_norm2 < 1e-20, 0.0, 1.0 / G_safe)
  eta = 1.0 / bandwidth
  smear = jnp.exp(-G_norm2 / (4.0 * eta * eta))
  S_G = (charges * jnp.exp(+1j * jnp.einsum("Gd,nd->Gn", G_flat, positions))).sum(-1)
  rho_G_flat = rho_G.reshape(-1)
  e_lr = -4.0 * jnp.pi * jnp.real(jnp.sum(S_G * smear * inv_G2 * jnp.conj(rho_G_flat)))

  total = jnp.real(e_sr + e_lr)
  if return_components:
    return total, jnp.real(e_sr), jnp.real(e_lr)
  return total


def _build_xi_g_grid(grid_shape: tuple[int, ...]) -> Array:
  """Reciprocal-space ξ-grid (integer-valued) for a given shape.

  In our convention ξ ∈ [-π, π]^d periodic, so the dual reciprocal grid
  is integer indices (period 2π → reciprocal step 1). Returns shape
  (Nx, Ny, Nz, dim) matching the FFT layout.
  """
  axes = [jnp.fft.fftfreq(int(n)) * int(n) for n in grid_shape]
  mesh = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)
  return mesh


def exc_lda(
  K: LBKernels,
  density: Float[Array, "Gx Gy Gz"],
  *,
  functional: str = "lda_x",
  kohn_sham: bool = True,
) -> Float:
  """LDA exchange(-correlation) energy for a given density (S or ρ).

  Args:
    functional: "lda_x" for exchange-only, "lda" for exchange + PW92 correlation.
  """
  dim = int(K.dim)
  n = jnp.maximum(density, 0.0)
  grid_shape = tuple(int(x) for x in n.shape[-dim:])
  dV = (2 * jnp.pi) ** dim / np.prod(grid_shape)
  if tuple(grid_shape) == tuple(K.grid_shape_fine):
    J = jnp.exp(K.m) * K.s
  elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
    J = jnp.exp(K.m) * K.s_coarse
  else:
    raise ValueError(f"exc_lda: unexpected grid shape {grid_shape}")

  if functional == "lda_x":
    if kohn_sham:
      v_x = lda_x_potential(jax.lax.stop_gradient(n))
      return jnp.sum(v_x * n * J) * dV
    else:
      return jnp.sum(lda_x_energy_density(n) * J) * dV
  elif functional == "lda":
    if kohn_sham:
      v_xc = lda_xc_potential(jax.lax.stop_gradient(n))
      return jnp.sum(v_xc * n * J) * dV
    else:
      return jnp.sum(lda_xc_energy_density(n) * J) * dV
  elif functional in ("pbe", "pbe_x", "pbe_c"):
    if functional == "pbe_x":
      e_density_fn = pbe_x_energy_density
    elif functional == "pbe_c":
      e_density_fn = pbe_c_energy_density
    else:
      e_density_fn = pbe_xc_energy_density

    if tuple(grid_shape) == tuple(K.grid_shape_fine):
      g_inv_arr = K.g_inv
    elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
      g_inv_arr = K.g_inv_coarse
    else:
      raise ValueError(f"exc_lda: unexpected grid shape for PBE: {grid_shape}")

    G_grid = _build_xi_g_grid(grid_shape).astype(jnp.complex128)
    axes_fft = tuple(range(n.ndim - dim, n.ndim))

    def pbe_total_energy(rho):
      """E_xc^PBE = ∫ e_xc^PBE(ρ, |∇_x ρ|²) |J| dξ."""
      rho_c = rho.astype(jnp.complex128)
      rho_hat = jnp.fft.fftn(rho_c, axes=axes_fft)
      grad_xi = jnp.fft.ifftn(
        1j * G_grid * rho_hat[..., None], axes=axes_fft
      ).real
      sigma = jnp.einsum("...a,...ab,...b->...", grad_xi, g_inv_arr.real, grad_xi)
      e_xc = e_density_fn(rho, sigma)
      return jnp.sum(e_xc * J) * dV

    if kohn_sham:
      n_frozen = jax.lax.stop_gradient(n)
      g_xc = jax.grad(pbe_total_energy)(n_frozen)
      return jnp.sum(g_xc * n)
    else:
      return pbe_total_energy(n)
  else:
    raise NotImplementedError(
      f"Unsupported functional: {functional!r}. "
      "Use 'lda_x', 'lda', 'pbe', 'pbe_x', or 'pbe_c'."
    )


def vxc_on_grid(
  K: LBKernels,
  density: Float[Array, "Gx Gy Gz"],
  *,
  functional: str = "lda_x",
) -> Float[Array, "Gx Gy Gz"]:
  """XC potential v_xc(xi) on the grid for a FIXED density (NSCF band use).

  LDA flavours use the closed forms. For PBE the potential is obtained by
  differentiating the DISCRETE E_xc with respect to the density — the same
  AD route the ground-state solver uses (see exc_lda) — and dividing out the
  quadrature measure |J| dV. At a frozen density the GGA v_xc is a plain
  scalar field, so the band NSCF needs no vector-operator machinery
  (Hamann, PRB 54, 1568 (1996)); the chain rule through sigma generates the
  divergence term exactly.
  """
  dim = int(K.dim)
  n = jnp.maximum(density, 0.0)
  grid_shape = tuple(int(x) for x in n.shape[-dim:])
  dV = (2 * jnp.pi) ** dim / np.prod(grid_shape)
  if tuple(grid_shape) == tuple(K.grid_shape_fine):
    J = jnp.exp(K.m) * K.s
    g_inv_arr = K.g_inv
  elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
    J = jnp.exp(K.m) * K.s_coarse
    g_inv_arr = K.g_inv_coarse
  else:
    raise ValueError(f"vxc_on_grid: unexpected grid shape {grid_shape}")

  if functional == "lda_x":
    return lda_x_potential(n)
  if functional == "lda":
    return lda_xc_potential(n)
  if functional in ("pbe", "pbe_x", "pbe_c"):
    if functional == "pbe_x":
      e_density_fn = pbe_x_energy_density
    elif functional == "pbe_c":
      e_density_fn = pbe_c_energy_density
    else:
      e_density_fn = pbe_xc_energy_density
    G_grid = _build_xi_g_grid(grid_shape).astype(jnp.complex128)
    axes_fft = tuple(range(n.ndim - dim, n.ndim))

    def _exc_discrete(rho):
      rho_hat = jnp.fft.fftn(rho.astype(jnp.complex128), axes=axes_fft)
      grad_xi = jnp.fft.ifftn(
        1j * G_grid * rho_hat[..., None], axes=axes_fft
      ).real
      sigma = jnp.einsum("...a,...ab,...b->...", grad_xi, g_inv_arr.real, grad_xi)
      return jnp.sum(e_density_fn(rho, sigma) * J) * dV

    g_xc = jax.grad(_exc_discrete)(n)
    return g_xc / (J * dV)
  raise NotImplementedError(f"vxc_on_grid: unsupported functional {functional!r}")


def ncpp_local(
  K: LBKernels,
  density: Float[Array, "Gx Gy Gz"],
  v_loc_xi: Float[Array, "Gx Gy Gz"],
) -> Float:
  """Local NCPP energy from precomputed V_loc on xi-grid.

  Computes E_loc = integral rho(xi) V_loc(r(xi)) |J(xi)| dxi

  This is the local pseudopotential contribution to the total energy.
  The local potential should be precomputed in reciprocal space and
  transformed to the xi-grid.

  Args:
    K: LBKernels containing metric information.
    density: Electron density on xi-grid.
    v_loc_xi: Local pseudopotential on xi-grid.

  Returns:
    Local pseudopotential energy (real scalar).
  """
  dim = int(K.dim)
  grid_shape = tuple(int(x) for x in density.shape[-dim:])
  dV = (2 * jnp.pi) ** dim / np.prod(grid_shape)

  if tuple(grid_shape) == tuple(K.grid_shape_fine):
    J = jnp.exp(K.m) * K.s
  elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
    J = jnp.exp(K.m) * K.s_coarse
  else:
    raise ValueError(f"ncpp_local: unexpected grid shape {grid_shape}")

  e_loc = jnp.sum(v_loc_xi * density * J) * dV
  return jnp.real(e_loc)


def ncpp_nonlocal(
  K: LBKernels,
  c: Coeff,
  occ: Occ,
  projectors,
  vol: float,
  beta_xi=None,
  grid: str = "coarse",
) -> Float:
  """Nonlocal NCPP energy from precomputed projectors.

  Computes E_nl = sum_{nk,m} f_nk * overlap_m^dag @ D @ overlap_m / vol

  The D matrix is applied explicitly (not absorbed into projectors), correctly
  handling indefinite D matrices with negative eigenvalues.

  Two modes:
    - PW mode (beta_xi=None): reciprocal-space Parseval overlap
    - FDPW mode (beta_xi provided): real-space overlap at r(ξ) with Jacobian

  Args:
    K: LBKernels containing metric information. Passed to energy_nonlocal for FDPW mode.
    c: Plane wave coefficients, shape (spin, kpt, band, Gx, Gy, Gz).
    occ: Occupation numbers, shape (spin, kpt, band).
    projectors: NonlocalProjectors namedtuple with beta_proj_g and d_matrix.
    vol: Unit cell volume.
    beta_xi: Precomputed β on ξ-grid for FDPW mode, or None for PW mode.

  Returns:
    Nonlocal pseudopotential energy (real scalar).
  """
  from fdpw.ncpp.nloc import energy_nonlocal
  return energy_nonlocal(c, occ, projectors, vol, K=K, beta_xi=beta_xi, grid=grid)
