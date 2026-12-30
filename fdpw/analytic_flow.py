"""Analytic atom-centered coordinate transform (Gygi/Hamann-style baseline).

This implements a fixed (non-trainable) coordinate transformation that
concentrates grid resolution near atoms, following the spirit of Gygi's
adaptive curvilinear coordinates (ACC).

Unlike ToriFlow which learns the transformation, this uses a fixed functional
form with explicit parameters (amplitude, decay length) that can be tuned.
"""

from __future__ import annotations

from collections.abc import Sequence

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from jax import Array

from fdpw.affine import AffineTransform


def _build_fourier_filtered_radial_kernel(
  f_unit_func, e_coord: float, r_max: float = 20.0, n_pts: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
  """Apply Hamann 2001 §III.B coordinate Fourier filter to a radial kernel.

  The 3D radial Fourier transform of a radial f(r) is:
      f̂(G) = (4π/G) ∫_0^∞ r f(r) sin(Gr) dr

  We band-limit by zeroing |G| > sqrt(2 E_coord), then inverse:
      f̃(r) = (1/(2π² r)) ∫_0^∞ G f̂(G) sin(Gr) dG

  The result is a radial kernel with explicit Fourier-content cap. Use
  `jnp.interp(r, r_grid, f_grid)` at runtime to look up f̃(r).

  Args:
    f_unit_func: a function r -> f(r) for the unit-amplitude kernel (the
      amplitude is applied separately as a multiplicative scaling outside).
    e_coord: Hartree-units cutoff. Hamann recommends ≈ 3 × E_w.
    r_max: maximum radius to tabulate.
    n_pts: number of radial sample points.

  Returns:
    (r_grid, f_grid) numpy arrays of shape (n_pts,).
  """
  r = np.linspace(1e-6, r_max, n_pts)
  f_vals = np.asarray(f_unit_func(r))

  G_max = np.sqrt(2.0 * e_coord) * 1.5
  G = np.linspace(1e-6, G_max, n_pts)
  dr = r[1] - r[0]

  sin_GR = np.sin(np.outer(G, r))
  f_g = (4.0 * np.pi / G) * (sin_GR @ (r * f_vals)) * dr

  G_cut = np.sqrt(2.0 * e_coord)
  mask = (G <= G_cut).astype(f_g.dtype)
  f_g_filt = f_g * mask

  dG = G[1] - G[0]
  sin_RG = np.sin(np.outer(r, G))
  f_r_filt = (1.0 / (2.0 * np.pi**2 * r)) * (sin_RG @ (G * f_g_filt)) * dG

  return r, f_r_filt


def _gaussian_distortion_kernel(r: Array, sigma: float, **kwargs) -> Array:
  """Radial kernel for Gaussian-based distortion.

  g(r) = exp(-r^2 / (2*sigma^2))

  This pulls grid points toward atoms - the distortion amplitude
  is maximum at the atom and decays with distance.
  """
  del kwargs
  return jnp.exp(-(r**2) / (2 * sigma**2))


def _gygi_deformation_function(r: Array, A: float, a: float, b: float) -> Array:
  """Gygi's deformation function from PRB 52, R2229 (1995), Eq. 2.

  f(r) = A * (a/r) * tanh(r/a) * exp[-(r/b)²]

  This creates adaptive coordinates that concentrate resolution near atoms.
  - At r=0: f(0) = A (smooth limit via L'Hopital)
  - For small r: f(r) ≈ A (plateau)
  - For large r: f(r) → 0 exponentially

  The local grid spacing reduction at atom center: h_eff/h_0 = 1/(1 + A)

  Args:
    r: Radial distance from atom
    A: Amplitude parameter (A=1 means grid spacing halved at atom)
    a: Range of enhanced resolution around atom
    b: Distance over which Euclidean coordinates are recovered

  Returns:
    Deformation function value
  """
  eps = 1e-6
  r_reg = jnp.sqrt(r**2 + eps**2)

  x = r_reg / a
  ratio = jnp.tanh(x) / x

  return A * ratio * jnp.exp(-((r_reg / b) ** 2))


def _hamann2001_deformation_function(
  r: Array, a: float, b: float, c: float
) -> Array:
  """Hamann 2001 (PRB 63, 075107) Eq. 10 rational deformation function.

  f(r) = a · [(1 - (br)⁴)³ · θ(1 - br)] /
         [1 + 0.5031·(c·r²) + 0.039_06·(c·r²)² + 0.001_92·(c·r²)³]

  where θ is the unit step. The denominator is a Padé approximation of
  Gygi's sech function (accurate for 0 < c·r² < 2). The numerator is a
  smooth (1 - (br)⁴)³ cutoff that hits zero exactly at r = 1/b.

  - At r=0:        f(0) = a (smooth)
  - For r < 1/b:   bounded between 0 and a, decays smoothly
  - For r ≥ 1/b:   f(r) ≡ 0 (compact support)

  Hamann 2001 optimizes a, c per atom species (e.g. for O in SiO₂:
  a = 0.918, c = 1.127). b is a "cutoff" parameter (~0.1 → support
  out to ~10 Bohr) and was found to have minimal effect for b ≲ 0.1.

  Args:
    r: Radial distance from atom (Bohr)
    a: Amplitude (Hamann's "a", maximum value of f at atom center)
    b: Cutoff parameter (1/Bohr); compact support out to r = 1/b
    c: Local range parameter (controls decay shape inside the cutoff)

  Returns:
    Deformation function value
  """
  eps = 1e-6
  r_reg = jnp.sqrt(r**2 + eps**2)

  br = b * r_reg
  cr2 = c * r_reg**2

  inside = br < 1.0
  one_minus_br4 = 1.0 - br**4
  numerator = a * jnp.where(inside, one_minus_br4**3, 0.0)

  denom = (
    1.0
    + 0.5031 * cr2
    + 0.039_06 * cr2**2
    + 0.001_92 * cr2**3
  )

  return numerator / denom


class AnalyticFlow(nnx.Module):
  """Analytic atom-centered coordinate transform (Gygi/Hamann ACC baseline).

  Implements Gygi's adaptive curvilinear coordinates from:
  - Gygi & Galli, PRB 52, R2229 (1995): Real-space ACC
  - Gygi, PRB 48, 11692 (1993): Plane-wave ACC

  The coordinate transformation is (Eq. 1 in Gygi 1995):

    ξ^i = x^i + Σ_α (x^i - R^i_α) * f_α(|x - R_α|)

  where f_α(r) is the deformation function (Eq. 2):

    f_α(r) = A_α * (a_α/r) * tanh(r/a_α) * exp[-(r/b_α)²]

  Key properties:
  - Fixed functional form (no training required)
  - Local grid spacing reduction: h_eff/h_0 = 1/(1 + A_α) at atom center
  - Respects periodic boundary conditions
  - Parameters: A (amplitude), a (resolution range), b (decay length)

  Hamann's papers extend this to solids with Bloch phases and GGA.
  """

  def __init__(
    self,
    event_shape: tuple[int],
    rngs: nnx.Rngs,
    atom_positions: Array,
    cell_vectors: Array,
    amplitude: float = 0.5,
    a_range: float | None = None,
    b_decay: float | None = None,
    c_decay: float | None = None,
    kernel: str = "gygi",
    base_range: tuple[float, float] = (-jnp.pi, jnp.pi),
    A_trainable: bool = False,
    per_atom_amplitudes: Array | None = None,
    flow_trainable: bool = False,
    fourier_filter_ecoord: float | None = None,
    per_atom_amp_max: Array | float | None = None,
    implicit_position_grad: bool = False,
  ):
    """Initialize Gygi-style analytic flow.

    Args:
      event_shape: Shape of the event (dim,)
      rngs: Random number generators (unused, for API compatibility)
      atom_positions: Atomic positions (na, dim) in Cartesian coordinates
      cell_vectors: Lattice vectors (dim, dim)
      amplitude: For 'gygi'/'gaussian': Gygi's A parameter
                 (h_eff/h_0 = 1/(1+A) at atom; A=0 is identity).
                 For 'hamann2001': Hamann's `a` (amplitude in Eq 10).
      a_range: For 'gygi': Gygi's 'a' (resolution-enhancement range).
               If None, uses 0.3 * nearest-neighbor distance.
               For 'hamann2001': unused (the cutoff is set by `b_decay`).
      b_decay: For 'gygi': Gygi's 'b' (decay distance to Euclidean).
               If None, uses 4 * a_range.
               For 'hamann2001': Hamann's `b` (cutoff parameter, 1/Bohr;
               compact support out to r = 1/b). If None, uses 0.1.
      c_decay: For 'hamann2001' only: Hamann's `c` (local range
               parameter in the rational denominator). If None, uses
               1.127 (Hamann 2001 averaged optimum for O in SiO₂).
               Ignored for other kernels.
      kernel: 'gygi' (Gygi & Galli 1995, PRB 52, R2229, Eq 2 - sech form),
              'hamann2001' (Hamann 2001, PRB 63, 075107, Eq 10 - rational
              with compact support), or 'gaussian' (simple exponential).
      base_range: Range for the latent space (default: [-pi, pi])
      A_trainable: Whether affine matrix is trainable
      per_atom_amplitudes: Per-atom amplitude array (n_atoms,). If None,
                           uses uniform amplitude for all atoms. Use this
                           to skip selected species (e.g., set Si entries
                           to 0 to apply f only to O atoms a la Hamann 2001).
    """
    del rngs

    self.event_shape = event_shape
    self.event_dim = np.prod(event_shape)
    self.base_range = base_range

    self._atom_positions = nnx.Variable(jnp.asarray(atom_positions))
    self.implicit_position_grad = bool(implicit_position_grad)
    self.cell_vectors = jnp.asarray(cell_vectors)
    self.amplitude = float(amplitude)
    self.kernel_type = kernel

    n_atoms = self.atom_positions.shape[0]
    if per_atom_amplitudes is not None:
      per_atom_amps = jnp.asarray(per_atom_amplitudes, dtype=jnp.float32)
    else:
      per_atom_amps = jnp.full(n_atoms, self.amplitude, dtype=jnp.float32)

    if a_range is None:
      try:
        a_range = float(self._compute_default_a_range_static())
      except Exception as _exc:
        raise ValueError(
          "AnalyticFlow: a_range was not given and cannot be derived from traced atom "
          "positions. Pass ground_state.analytic_flow_a_range explicitly when the map is "
          "rebuilt inside a gradient with respect to the nuclei (Gygi & Galli use "
          "a_C = 1.10 bohr with b = 4a for carbon)."
        ) from _exc
    a_range_val = jnp.asarray(float(a_range), dtype=jnp.float32)

    if b_decay is None:
      if kernel == "hamann2001":
        b_decay = 0.1
      else:
        b_decay = 4.0 * float(a_range)
    b_decay_val = jnp.asarray(float(b_decay), dtype=jnp.float32)

    if c_decay is None:
      c_decay = 1.127
    c_decay_val = jnp.asarray(float(c_decay), dtype=jnp.float32)

    def _softplus_inv(y):
      y = jnp.asarray(y)
      return jnp.where(y > 20.0, y, jnp.log(jnp.expm1(jnp.maximum(y, 1e-6))))

    def _sigmoid_inv(y):
      y = jnp.clip(y, 1e-6, 1 - 1e-6)
      return jnp.log(y / (1.0 - y))

    def _min_nn_or_cell():
      try:
        return float(self._compute_default_a_range_static() / 0.3)
      except Exception:
        return float(np.min(np.linalg.norm(np.asarray(cell_vectors), axis=1))) / 2.0

    _min_nn = _min_nn_or_cell()
    self._a_range_max = max(0.4 * _min_nn, 1e-3)
    self._b_decay_max = max(0.6 * _min_nn, 1e-3)
    if per_atom_amp_max is None:
      self._amp_max = 0.1
    elif jnp.isscalar(per_atom_amp_max) or (hasattr(per_atom_amp_max, "ndim") and per_atom_amp_max.ndim == 0):
      self._amp_max = float(per_atom_amp_max)
    else:
      self._amp_max = jnp.asarray(per_atom_amp_max, dtype=jnp.float32)

    self.flow_trainable = bool(flow_trainable)
    if flow_trainable:
      amp_init_clipped = jnp.clip(per_atom_amps / self._amp_max, 1e-3, 1 - 1e-3)
      self.per_atom_amplitudes = nnx.Param(_sigmoid_inv(amp_init_clipped))
      a_init_clipped = jnp.clip(a_range_val / self._a_range_max, 1e-3, 1 - 1e-3)
      b_init_clipped = jnp.clip(b_decay_val / self._b_decay_max, 1e-3, 1 - 1e-3)
      self.a_range = nnx.Param(_sigmoid_inv(a_init_clipped))
      self.b_decay = nnx.Param(_sigmoid_inv(b_init_clipped))
      self.c_decay = nnx.Param(_softplus_inv(c_decay_val))
    else:
      self.per_atom_amplitudes = per_atom_amps
      self.a_range = float(a_range)
      self.b_decay = float(b_decay)
      self.c_decay = float(c_decay)

    self.sigma = float(a_range) if not flow_trainable else a_range_val

    self._fourier_filter_ecoord = (
      float(fourier_filter_ecoord) if fourier_filter_ecoord is not None else None
    )
    self._filter_table = None
    if (fourier_filter_ecoord is not None) and (not flow_trainable):
      a_r_f = float(a_range)
      b_d_f = float(b_decay)
      c_d_f = float(c_decay)
      kt = kernel
      def _f_unit(r_arr):
        r_arr = np.asarray(r_arr, dtype=np.float64)
        if kt == "hamann2001":
          br = b_d_f * r_arr
          cr2 = c_d_f * r_arr ** 2
          inside = br < 1.0
          numer = np.where(inside, (1.0 - br ** 4) ** 3, 0.0)
          denom = (
            1.0
            + 0.5031 * cr2
            + 0.039_06 * cr2 ** 2
            + 0.001_92 * cr2 ** 3
          )
          return numer / denom
        elif kt == "gaussian":
          return np.exp(-(r_arr ** 2) / (2.0 * a_r_f ** 2))
        else:
          x = np.maximum(r_arr / a_r_f, 1e-12)
          return (np.tanh(x) / x) * np.exp(-(r_arr / b_d_f) ** 2)
      r_grid, f_grid = _build_fourier_filtered_radial_kernel(
        _f_unit, e_coord=float(fourier_filter_ecoord)
      )
      self._filter_table = (
        jnp.asarray(r_grid, dtype=jnp.float32),
        jnp.asarray(f_grid, dtype=jnp.float32),
      )

    M = self.cell_vectors / (2.0 * jnp.pi)
    self.affine_transform = AffineTransform(M, trainable=A_trainable)

  @property
  def atom_positions(self) -> Array:
    """Nuclear positions the map is centred on (see `_atom_positions`)."""
    return self._atom_positions.value

  @staticmethod
  def _p(x):
    """Read the value of x: extract `.value` if x is an nnx.Param (and apply
    softplus to enforce positivity for trainable params), else return x.

    Trainable params are stored as raw (unconstrained) values; the kernel
    visible value is `softplus(raw) = log(1 + exp(raw))`, which is always
    > 0. This prevents Adam from driving b_decay/c_decay/amplitudes negative
    (which is unphysical and breaks variational bounds).
    """
    if hasattr(x, "value"):
      return jax.nn.softplus(x.value)
    return x

  @staticmethod
  def _p_capped(x, max_val):
    """Read x with a sigmoid cap at max_val: visible = max_val * sigmoid(raw).

    Used for a_range and b_decay in the trainable case to prevent atom warps
    from overlapping (which breaks the AF variational energy formula). For
    non-trainable case, returns x as-is (assumed already in valid range).
    """
    if hasattr(x, "value"):
      return max_val * jax.nn.sigmoid(x.value)
    return x

  def _compute_default_a_range_static(self) -> float:
    """Pre-trainable-wrap version (returns plain float for use during init)."""
    return self._compute_default_a_range()

  def _compute_default_a_range(self) -> float:
    """Compute default Gygi 'a' parameter from nearest-neighbor distance.

    Following Gygi 1995: a is the range of enhanced resolution around atom.
    Typical values: a_C = 1.10 a.u., a_O = 0.60 a.u. for CO2.
    """
    pos = self.atom_positions
    na = pos.shape[0]
    if na <= 1:
      L = jnp.linalg.norm(self.cell_vectors, axis=1)
      return float(0.25 * jnp.min(L))

    inv_cell = jnp.linalg.inv(self.cell_vectors)
    frac = pos @ inv_cell.T
    ds = frac[:, None, :] - frac[None, :, :]
    ds_wrapped = ds - jnp.round(ds)
    dr = ds_wrapped @ self.cell_vectors
    dist = jnp.linalg.norm(dr, axis=-1)
    dist = dist + jnp.eye(na) * 1e9
    min_dist = float(jnp.min(dist))
    return 0.3 * min_dist

  def _compute_default_sigma(self) -> float:
    """Alias for backward compatibility."""
    return self._compute_default_a_range()

  def _distortion_at_point(self, xi: Array) -> Array:
    """Compute total distortion at a single point using Gygi's formula.

    Implements Eq. 1 from Gygi & Galli PRB 52, R2229 (1995):
      ξ^i = x^i + Σ_α (x^i - R^i_α) * f_α(|x - R_α|)

    Args:
      xi: Single point in latent space (dim,)

    Returns:
      Distortion vector (dim,) to add to xi
    """
    period = self.base_range[1] - self.base_range[0]
    xi_frac = (xi - self.base_range[0]) / period

    x_cart = xi_frac @ self.cell_vectors

    inv_cell = jnp.linalg.inv(self.cell_vectors)

    dr_raw = x_cart[None, :] - self.atom_positions

    dr_frac = dr_raw @ inv_cell.T
    dr_frac_wrapped = dr_frac - jnp.round(dr_frac)
    dx_all = dr_frac_wrapped @ self.cell_vectors

    r_all = jnp.sqrt(jnp.sum(dx_all**2, axis=-1) + 1e-12)

    amps = self._p_capped(self.per_atom_amplitudes, self._amp_max)
    a_r = self._p_capped(self.a_range, self._a_range_max)
    b_d = self._p_capped(self.b_decay, self._b_decay_max)
    c_d = self._p(self.c_decay)
    if self._filter_table is not None:
      r_grid, f_grid = self._filter_table
      f_unit = jnp.interp(r_all, r_grid, f_grid)
      f_all = amps * f_unit
    elif self.kernel_type == "hamann2001":
      f_all = _hamann2001_deformation_function(r_all, a=amps, b=b_d, c=c_d)
    elif self.kernel_type == "gaussian":
      f_all = amps * _gaussian_distortion_kernel(r_all, sigma=a_r)
    else:
      f_all = _gygi_deformation_function(r_all, A=amps, a=a_r, b=b_d)

    distortion_all = dx_all * f_all[:, None]

    total_distortion_cart = jnp.sum(distortion_all, axis=0)

    distortion_frac = total_distortion_cart @ inv_cell.T
    distortion_xi = distortion_frac * period

    return distortion_xi

  def _eq2_value_at_point(self, x: Array) -> Array:
    """Hamann/Gygi Eq 2 at a single xi-space point:

      eq2(x) = x + Σ_α (x - R_α) f_α(|x - R_α|)

    This is the *inverse* of the proper adaptive map (per Hamann 2001 §II
    and Gygi & Galli 1995): given a uniform ξ-grid one must INVERT this
    formula via Newton to obtain physical x (denser near atoms). The
    `forward()` method does so.
    """
    return x + self._distortion_at_point(x)

  def _newton_solve_x_at_point(self, xi_target: Array, n_iters: int = 10) -> Array:
    """Newton-solve eq2(x) = xi_target for x (single point).

    Hamann 2001 §II Eq 3-5: solves the inverse of Gygi's Eq 2 to map a
    uniform ξ-grid to physical (denser-near-atom) x. Quadratic convergence;
    10 iterations is comfortable at A ≤ 1.

    Gradients with respect to the ATOMIC POSITIONS, which the map depends on
    through `self.atom_positions`, are what the coordinate (Pulay) force needs:

        F^Pulay_{a,j} = - integral (d xi^q / d R^s_a) (delta E / delta xi^q) d^3 xi
                                                        [Gygi PRB 51, 11190 Eq. 8]

    Reverse-differentiating the Newton iteration itself would work (a static-trip
    `fori_loop` lowers to `scan`) but costs one jacfwd and one linear solve per
    iteration per grid point. Instead close the loop implicitly. Write the root as
    x*(R) with eq2(x*(R); R) = xi. Differentiating,

        d x*/d R = - [d eq2/d x]^{-1} (d eq2/d R),

    which is exactly what one Newton step applied to a detached iterate reproduces:

        x = stop_gradient(x_newton) + J^{-1} (xi - eq2(stop_gradient(x_newton); R)).

    The added term is zero in VALUE at convergence, so nothing about the forward
    calculation changes, and its derivative is the correct implicit one. One extra
    jacfwd and solve, no differentiation through the loop.
    """
    eq2 = self._eq2_value_at_point

    def body(_, x):
      residual = eq2(x) - xi_target
      J = jax.jacfwd(eq2)(x)
      delta = jnp.linalg.solve(J, residual)
      return x - delta

    x_root = jax.lax.fori_loop(0, n_iters, body, xi_target)
    if not self.implicit_position_grad:
      return x_root
    x_sg = jax.lax.stop_gradient(x_root)
    J_sg = jax.jacfwd(eq2)(x_sg)
    return x_sg + jnp.linalg.solve(J_sg, xi_target - eq2(x_sg))

  def forward(self, xi: Array) -> Array:
    """Map latent xi (uniform FFT grid) to physical x (denser near atoms).

    Implements Hamann's adaptive curvilinear transformation by INVERTING
    Gygi's Eq 2 (Gygi & Galli PRB 52, R2229 (1995); Hamann PRB 63, 075107
    (2001) Eq 2):

      ξ(x) = x + Σ_α (x - R_α) f_α(|x - R_α|)

    Eq 2 is the *inverse* direction (x → ξ); we solve for x given uniform
    ξ via Newton. At atom centers, |∂x/∂ξ| ≈ 1/(1+A), giving the intended
    denser-near-atom physical grid spacing.

    Args:
      xi: Latent points (..., dim) in [base_range[0], base_range[1]].

    Returns:
      Physical Cartesian positions (..., dim).
    """
    xi = jnp.asarray(xi)

    period = self.base_range[1] - self.base_range[0]
    xi = jnp.mod(xi - self.base_range[0], period) + self.base_range[0]

    if xi.ndim == 1:
      x = self._newton_solve_x_at_point(xi)
    else:
      x_flat = jax.vmap(self._newton_solve_x_at_point)(
        xi.reshape(-1, self.event_dim)
      )
      x = x_flat.reshape(xi.shape)

    y, _ = self.affine_transform.forward(x)

    return y

  def forward_and_logdet(self, xi: Array) -> tuple[Array, Array]:
    """Forward + log|det(∂y/∂xi)|.

    Uses the inverse-function-theorem identity
      |det(∂x/∂xi)| = 1 / |det(∂eq2/∂x)|
    evaluated at the Newton-solved x, which avoids autodiff through the
    Newton iteration and is exact when the iteration has converged.
    """
    xi = jnp.asarray(xi)
    period = self.base_range[1] - self.base_range[0]
    xi_wrapped = jnp.mod(xi - self.base_range[0], period) + self.base_range[0]
    eq2 = self._eq2_value_at_point

    if xi.ndim == 1:
      x = self._newton_solve_x_at_point(xi_wrapped)
      J_eq2 = jax.jacfwd(eq2)(x)
      logdet_pre = -jnp.log(jnp.abs(jnp.linalg.det(J_eq2)))
    else:
      xi_flat = xi_wrapped.reshape(-1, self.event_dim)
      x_flat = jax.vmap(self._newton_solve_x_at_point)(xi_flat)
      J_flat = jax.vmap(jax.jacfwd(eq2))(x_flat)
      logdet_flat = -jnp.log(jnp.abs(jnp.linalg.det(J_flat)))
      x = x_flat.reshape(xi.shape)
      logdet_pre = logdet_flat.reshape(xi.shape[:-1])

    y, logdet_affine = self.affine_transform.forward(x)
    return y, logdet_pre + logdet_affine

  def forward_logdet(self, xi: Array) -> Array:
    """Return just the log-determinant of the Jacobian."""
    return self.forward_and_logdet(xi)[1]

  def inverse(self, y: Array) -> Array:
    """Map physical x back to latent xi via literal Eq 2 evaluation.

    The inverse of the new `forward` is just `eq2(affine⁻¹(y))` — no
    iteration needed (Newton was applied in forward; here we evaluate
    the closed-form direction).
    """
    y = jnp.asarray(y)
    x_pre, _ = self.affine_transform.inverse(y)

    if x_pre.ndim == 1:
      return self._eq2_value_at_point(x_pre)

    x_flat = x_pre.reshape(-1, self.event_dim)
    xi_flat = jax.vmap(self._eq2_value_at_point)(x_flat)
    return xi_flat.reshape(y.shape)

  def inverse_and_logdet(self, y: Array) -> tuple[Array, Array]:
    """Inverse + log|det(∂xi/∂y)|."""
    y = jnp.asarray(y)
    x_pre, logdet_affine_inv = self.affine_transform.inverse(y)
    eq2 = self._eq2_value_at_point

    if x_pre.ndim == 1:
      xi = eq2(x_pre)
      J_eq2 = jax.jacfwd(eq2)(x_pre)
      logdet_eq2 = jnp.log(jnp.abs(jnp.linalg.det(J_eq2)))
    else:
      x_flat = x_pre.reshape(-1, self.event_dim)
      xi_flat = jax.vmap(eq2)(x_flat)
      J_flat = jax.vmap(jax.jacfwd(eq2))(x_flat)
      xi = xi_flat.reshape(y.shape)
      logdet_eq2 = jnp.log(jnp.abs(jnp.linalg.det(J_flat))).reshape(y.shape[:-1])

    return xi, logdet_eq2 + logdet_affine_inv

  def log_prob(self, x: Array) -> Array:
    """Compute log probability (for API compatibility).

    Note: AnalyticFlow doesn't have a well-defined probability density
    in the same sense as ToriFlow. Returns uniform log-prob.
    """
    x = jnp.asarray(x)
    batch_shape = x.shape[:-1]
    period = self.base_range[1] - self.base_range[0]
    log_vol = self.event_dim * jnp.log(period)
    return jnp.full(batch_shape, -log_vol)

  def sample(self, seed: jax.random.PRNGKey, sample_shape: Sequence[int]) -> Array:
    """Sample from the distribution (uniform in latent, transformed)."""
    shape = tuple(sample_shape) + self.event_shape
    xi = jax.random.uniform(seed, shape, minval=self.base_range[0], maxval=self.base_range[1])
    return self.forward(xi)

  def sample_and_log_prob(
    self, seed: jax.random.PRNGKey, sample_shape: Sequence[int]
  ) -> tuple[Array, Array]:
    """Sample and compute log probability."""
    x = self.sample(seed, sample_shape)
    log_prob = self.log_prob(x)
    return x, log_prob
