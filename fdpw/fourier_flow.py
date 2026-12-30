"""Hamann/Gygi-style Fourier-series global coordinate transformation.

Implements the Gygi 1993 (Phys. Rev. B 48, 11692) / Hamann 1995 truncated
Fourier coordinate field:

    r_j(xi) = affine(xi_j + Re[ sum_G c_{j,G} * exp(i G . xi) ])

where the sum is over reciprocal lattice vectors G with |G|^2 <= 2*ecut_flow
(excluding G=0).

This module is deliberately interface-aligned with ToriFlow:
  - same signatures: forward, forward_and_logdet, forward_logdet, inverse,
    inverse_and_logdet, base_range, event_shape, affine_transform
  - log|det J| is computed ANALYTICALLY (3x3 det per grid point) rather
    than via jax.jacfwd. This matches ToriFlow's pattern (each bijector
    returns log_det analytically) and makes the AD-through-flow_adapt
    gradient cheaper, more numerically stable, and free of the
    second-order autodiff that jacfwd-based code paths require.
  - periodic wrapping is OFF by default (matches ToriFlow's
    enable_periodic_wrapping=False), so the AD chain doesn't pass through
    jnp.mod() with its discontinuous derivatives at period boundaries.

The underlying flow function (truncated Fourier series in G-space) is the
only thing that mathematically distinguishes this from ToriFlow's
RQS-bijector-on-torus.

References:
  F. Gygi, Phys. Rev. B 48, 11692 (1993) -- Eq. 13 for the coordinate
    field, Eq. 24 for the elastic regularizer.
  D. R. Hamann, Phys. Rev. B 51, 7337 (1995).
"""

from __future__ import annotations


import flax.nnx as nnx
import jax
import jax.numpy as jnp
import os
import numpy as np

from jax import Array

from fdpw.affine import AffineTransform


def _build_flow_g_vectors(cell_vectors: Array, ecut_flow: float) -> Array:
  """Build POSITIVE-HALF G-vectors for flow coefficients.

  Returns G with |G|^2 <= 2*ecut_flow, |G| > 0, AND in the positive half
  of reciprocal space (one of each ±G pair). The negative-half is then
  reconstructed as conj at evaluation time, enforcing the Hermitian
  constraint c_{−G} = c_{+G}* required for a real-valued distortion.

  Without this constraint the +G/−G pair gives 4 trainable real DOFs per pair but only 2
  independent ones — Adam random-walks along the gauge directions until
  the coefficient magnitudes blow up.

  Args:
    cell_vectors: Lattice vectors (dim, dim).
    ecut_flow: Energy cutoff for flow G-vectors in Hartree.

  Returns:
    G-vectors array (n_G_pos, dim) — about half the size of the full
    cutoff sphere (excluding G=0).
  """
  dim = cell_vectors.shape[0]
  recip = 2.0 * np.pi * np.linalg.inv(np.asarray(cell_vectors)).T

  g_norms = np.linalg.norm(recip, axis=1)
  g_max = np.sqrt(2.0 * ecut_flow)
  n_max = np.ceil(g_max / g_norms).astype(int) + 1

  ranges = [np.arange(-n, n + 1) for n in n_max]
  miller = np.array(np.meshgrid(*ranges, indexing='ij')).reshape(dim, -1).T

  G_all = miller @ recip

  G_sq = np.sum(G_all**2, axis=-1)
  mask_cutoff = (G_sq > 1e-10) & (G_sq <= 2.0 * ecut_flow)

  tol = 1e-10
  if dim >= 1:
    pos = (G_all[:, 0] > tol)
  if dim >= 2:
    pos = pos | ((np.abs(G_all[:, 0]) < tol) & (G_all[:, 1] > tol))
  if dim >= 3:
    pos = pos | (
      (np.abs(G_all[:, 0]) < tol)
      & (np.abs(G_all[:, 1]) < tol)
      & (G_all[:, 2] > tol)
    )

  sel = mask_cutoff & pos
  return jnp.asarray(miller[sel].astype(np.float64))


class FourierFlow(nnx.Module):
  """Truncated Fourier coordinate-field flow (Gygi 1993 / Hamann 1995).

  The coordinate transformation is:

      r_j(xi) = affine( xi_j + Re[ sum_G c_{j,G} * exp(i G . xi) ] )

  Interface-compatible drop-in for ToriFlow: identical method signatures
  for forward, forward_and_logdet, forward_logdet, inverse,
  inverse_and_logdet. The only mathematical difference is that ToriFlow
  uses an autoregressive RQS bijector while FourierFlow uses a truncated
  Fourier series in G-space.
  """

  def __init__(
    self,
    event_shape: tuple[int],
    cell_vectors: Array,
    ecut_flow: float,
    trainable: bool = False,
    base_range: tuple[float, float] = (-jnp.pi, jnp.pi),
    coeffs: Array | None = None,
    A_trainable: bool = False,
    enable_periodic_wrapping: bool = False,
    coeffs_max: float | None = 0.05,
  ):
    """Initialize FourierFlow.

    Args:
      event_shape: Shape of the event (dim,).
      cell_vectors: Lattice vectors (dim, dim).
      ecut_flow: Energy cutoff for flow G-vectors in Hartree.
      trainable: Whether Fourier coefficients are trainable.
      base_range: Range for the latent space (default: [-pi, pi]).
      coeffs: Initial Fourier coefficients (dim, n_G) complex. If None, zero-init.
      A_trainable: Whether affine matrix is trainable.
      enable_periodic_wrapping: If True, wrap input ξ to [base_range] via
        jnp.mod before applying the flow. Default False (matches ToriFlow);
        wrapping introduces discontinuous derivatives at period boundaries.
      coeffs_max: when ``trainable=True``, cap each real/imag coefficient
        at ±coeffs_max via tanh reparam. Prevents Adam from making
        coefficients large enough to produce singular Jacobian (the
        analog of the cap in `analytic_flow.py`). Set
        to None to disable cap. Default 0.05 — picked so distortion
        stays << cell size at typical n_G.
    """
    self.event_shape = event_shape
    self.event_dim = int(np.prod(event_shape))
    self.base_range = base_range
    self.enable_periodic_wrapping = enable_periodic_wrapping
    self._coeffs_max = coeffs_max
    dim = self.event_dim

    self.cell_vectors = jnp.asarray(cell_vectors)

    self.G_flow = nnx.Variable(_build_flow_g_vectors(np.asarray(cell_vectors), ecut_flow))
    n_G = self.G_flow.value.shape[0]

    if coeffs is not None:
      c = jnp.asarray(coeffs)
    else:
      c = jnp.zeros((dim, n_G), dtype=jnp.complex128)

    if trainable:
      if coeffs_max is not None:
        cm = float(coeffs_max)
        scale = jnp.clip(c.real / cm, -0.99, 0.99)
        scale_im = jnp.clip(c.imag / cm, -0.99, 0.99)
        self.coeffs_real = nnx.Param(jnp.arctanh(scale))
        self.coeffs_imag = nnx.Param(jnp.arctanh(scale_im))
      else:
        self.coeffs_real = nnx.Param(c.real)
        self.coeffs_imag = nnx.Param(c.imag)
    else:
      self.coeffs_real = nnx.Variable(c.real)
      self.coeffs_imag = nnx.Variable(c.imag)

    self.trainable = trainable

    M = self.cell_vectors / (2.0 * jnp.pi)
    self.affine_transform = AffineTransform(M, trainable=A_trainable)

  @property
  def coeffs(self) -> Array:
    """Complex Fourier coefficients (dim, n_G).

    When trainable + `_coeffs_max` set, applies `c_max * tanh(raw)` so
    each component stays in (-c_max, c_max). Prevents Adam from making
    coefficients explode (which produces a singular Jacobian).
    """
    if self.trainable and self._coeffs_max is not None:
      cm = self._coeffs_max
      cr = cm * jnp.tanh(self.coeffs_real.value)
      ci = cm * jnp.tanh(self.coeffs_imag.value)
    else:
      cr = self.coeffs_real.value
      ci = self.coeffs_imag.value
    return cr + 1j * ci

  def _distortion_and_grad_at_point(self, xi: Array) -> tuple[Array, Array]:
    """Compute distortion d(ξ) and its spatial Jacobian ∂d/∂ξ at one point.

    With Hermitian-enforced positive-half G storage:
      distortion[i] = 2 · Re[ Σ_{G in pos half} c[i,G] · exp(i G·ξ) ]
      grad_dist[i,k] = ∂distortion[i]/∂ξ_k
                     = 2 · Re[ Σ_{G in pos half} c[i,G] · (i G_k) · exp(i G·ξ) ]
                     = -2 · Im[ Σ_{G in pos half} c[i,G] · G_k · exp(i G·ξ) ]

    The factor of 2 accounts for the implicit −G companion of each
    positive-half G (which contributes the conjugate complex). For a
    real-valued distortion this factor exactly compensates the halved
    G-set: Σ_{all G} c·exp(iGξ) = c_+G·exp(iGξ) + c*_+G·exp(-iGξ) =
    2·Re(c_+G·exp(iGξ)).

    Both quantities computed without autodiff — closed-form in the
    Fourier coefficients and G-vectors.
    """
    G = self.G_flow.value
    c = self.coeffs
    phase = jnp.exp(1j * (G @ xi))

    distortion = 2.0 * jnp.real(c @ phase)
    z = jnp.einsum('ik,k,kj->ij', c, phase, G)
    grad_dist = -2.0 * jnp.imag(z)
    return distortion, grad_dist

  def forward_and_logdet(self, xi: Array) -> tuple[Array, Array]:
    """Transform from latent to data space; return (y, log|det dy/dxi|).

    log_det is computed analytically: log|det(I + ∂distortion/∂ξ)| + log|det(M)|
    where M = cell/(2π) is the affine matrix. No jax.jacfwd anywhere.
    """
    xi = jnp.asarray(xi)

    if self.enable_periodic_wrapping:
      period = self.base_range[1] - self.base_range[0]
      xi = jnp.mod(xi - self.base_range[0], period) + self.base_range[0]

    eye = jnp.eye(self.event_dim)

    if xi.ndim == 1:
      distortion, grad_dist = self._distortion_and_grad_at_point(xi)
      J = eye + grad_dist
      log_det = jnp.log(jnp.abs(jnp.linalg.det(J)))
      y = xi + distortion
    else:
      batch_shape = xi.shape[: -len(self.event_shape)]
      xi_flat = xi.reshape(-1, self.event_dim)
      _env = os.environ.get("FDPW_FLOW_GRID_CHUNK")
      if _env is not None and _env.strip() != "":
        _chunk = int(_env or 0)
      else:
        _n_g = int(self.G_flow.value.shape[0])
        _chunk = int(max(512, min(32768, (4 * 2**30) // max(1, _n_g * 256))))
      if 0 < _chunk < xi_flat.shape[0]:
        _n = xi_flat.shape[0]
        _nc = -(-_n // _chunk)
        _pad = _nc * _chunk - _n
        _padded = (jnp.concatenate([xi_flat, jnp.zeros((_pad, self.event_dim), xi_flat.dtype)], 0)
                   if _pad else xi_flat)
        distortion_flat, grad_dist_flat = jax.lax.map(
          jax.vmap(self._distortion_and_grad_at_point),
          _padded.reshape(_nc, _chunk, self.event_dim),
        )
        distortion_flat = distortion_flat.reshape(-1, self.event_dim)[:_n]
        grad_dist_flat = grad_dist_flat.reshape(-1, self.event_dim, self.event_dim)[:_n]
      else:
        distortion_flat, grad_dist_flat = jax.vmap(
          self._distortion_and_grad_at_point
        )(xi_flat)
      J_flat = eye + grad_dist_flat
      log_det_flat = jnp.log(jnp.abs(jnp.linalg.det(J_flat)))
      y_flat = xi_flat + distortion_flat
      y = y_flat.reshape(xi.shape)
      log_det = log_det_flat.reshape(batch_shape)

    y, ld_affine = self.affine_transform.forward(y)
    log_det = log_det + ld_affine

    return y, log_det

  def forward(self, xi: Array) -> Array:
    return self.forward_and_logdet(xi)[0]

  def forward_logdet(self, xi: Array) -> Array:
    return self.forward_and_logdet(xi)[1]

  def inverse(self, y: Array) -> Array:
    """Transform from data to latent space via Newton iteration.

    Newton update uses the analytical Jacobian J = I + grad_dist (not
    the "small-distortion" approximation J ≈ I), so this is
    quadratically convergent for any reasonable distortion magnitude.
    """
    y = jnp.asarray(y)

    y_lat, _ = self.affine_transform.inverse(y)

    xi = y_lat

    for _ in range(5):
      if self.enable_periodic_wrapping:
        period = self.base_range[1] - self.base_range[0]
        xi_in = jnp.mod(xi - self.base_range[0], period) + self.base_range[0]
      else:
        xi_in = xi

      eye = jnp.eye(self.event_dim)
      if xi.ndim == 1:
        distortion, grad_dist = self._distortion_and_grad_at_point(xi_in)
        J = eye + grad_dist
        f = xi_in + distortion - y_lat
        delta = jnp.linalg.solve(J, f)
        xi = xi - delta
      else:
        xi_flat = xi_in.reshape(-1, self.event_dim)
        distortion_flat, grad_dist_flat = jax.vmap(
          self._distortion_and_grad_at_point
        )(xi_flat)
        J_flat = eye + grad_dist_flat
        f_flat = xi_flat + distortion_flat - y_lat.reshape(-1, self.event_dim)
        delta_flat = jnp.linalg.solve(J_flat, f_flat[..., None]).squeeze(-1)
        xi = (xi.reshape(-1, self.event_dim) - delta_flat).reshape(xi.shape)

    return xi

  def inverse_and_logdet(self, y: Array) -> tuple[Array, Array]:
    """Inverse transform with log-determinant."""
    xi = self.inverse(y)
    _, log_det_fwd = self.forward_and_logdet(xi)
    return xi, -log_det_fwd

  def inverse_logdet(self, y: Array) -> Array:
    return self.inverse_and_logdet(y)[1]


def init_fourier_from_gygi(
  analytic_flow,
  cell_vectors: Array,
  ecut_flow: float,
  grid_shape: tuple[int, ...],
  trainable: bool = False,
) -> FourierFlow:
  """Initialize FourierFlow coefficients by projecting AnalyticFlow distortion via FFT.

  Evaluates the Gygi distortion on a uniform xi-grid, takes FFT, and extracts
  coefficients for G-vectors within the cutoff.

  Args:
    analytic_flow: An AnalyticFlow instance to project from.
    cell_vectors: Lattice vectors (dim, dim).
    ecut_flow: Energy cutoff for flow G-vectors in Hartree.
    grid_shape: Grid shape for FFT evaluation.
    trainable: Whether the resulting FourierFlow coefficients are trainable.

  Returns:
    FourierFlow with Gygi-projected coefficients.
  """
  dim = len(grid_shape)
  event_shape = (dim,)

  xi_cell = np.eye(dim) * 2 * np.pi
  from fdpw.grids import r_vectors, post_proc_r_grid
  xi_grid = r_vectors(xi_cell, grid_shape)
  xi_grid = post_proc_r_grid(jnp.asarray(xi_cell), xi_grid)
  xi_flat = xi_grid.reshape(-1, dim)

  period = analytic_flow.base_range[1] - analytic_flow.base_range[0]
  xi_wrapped = jnp.mod(xi_flat - analytic_flow.base_range[0], period) + analytic_flow.base_range[0]
  distortion = jax.vmap(analytic_flow._distortion_at_point)(xi_wrapped)
  distortion_grid = distortion.reshape(grid_shape + (dim,))

  G_flow = _build_flow_g_vectors(np.asarray(cell_vectors), ecut_flow)
  n_G = G_flow.shape[0]

  coeffs = jnp.zeros((dim, n_G), dtype=jnp.complex128)
  N_total = int(np.prod(grid_shape))

  for j in range(dim):
    d_hat = jnp.fft.fftn(distortion_grid[..., j]) / N_total

    for ig in range(n_G):
      miller = np.round(np.asarray(G_flow[ig])).astype(int)
      idx = tuple(int(m) % int(grid_shape[d]) for d, m in enumerate(miller))
      coeffs = coeffs.at[j, ig].set(d_hat[idx])

  return FourierFlow(
    event_shape=event_shape,
    cell_vectors=cell_vectors,
    ecut_flow=ecut_flow,
    trainable=trainable,
    base_range=analytic_flow.base_range,
    coeffs=coeffs,
  )
