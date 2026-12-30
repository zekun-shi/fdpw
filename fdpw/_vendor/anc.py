"""
Analytic Norm Conserving (ANC) potentials for all-electron calculations.

Based on Gygi, F. (2023) "All-electron plane-wave electronic structure calculations"
and Lehtola, S. (2023) "On the Accuracy of a Recent Regularized Nuclear Potential"
"""

import jax.numpy as jnp
import numpy as np

from jax.scipy.special import erf
from jaxtyping import Array, Float


PI_SQRT = np.sqrt(np.pi)
SQRT2 = np.sqrt(2)

A_TO_B_ANC = {
  1: -3.6442293856e-01,
  2: -1.9653418982e-01,
  3: -1.3433604753e-01,
  4: -1.0200558466e-01,
  5: -8.2208091118e-02,
  6: -6.8842555167e-02,
  7: -5.9213652850e-02,
  8: -5.1947028250e-02,
  9: -4.6268559218e-02,
  10: -4.1708913494e-02,
  11: -3.7967227308e-02,
  12: -3.4841573775e-02,
}


def get_anc_params(a: int) -> tuple[int, float]:
  """
  Get ANC parameters (a, b) where b enforces norm conservation.

  Args:
      a: ANC parameter controlling smoothness (larger a → closer to Coulomb)

  Returns:
      Tuple of (a, b) where b is from lookup table
  """
  if a not in A_TO_B_ANC:
    raise ValueError(
      f"ANC parameter a={a} not in lookup table. Available: {list(A_TO_B_ANC.keys())}"
    )
  return a, A_TO_B_ANC[a]


def v_anc(
  r: Float[Array, "*batch"], Z: float | Float[Array, "*atoms"], a: int = 4, b: float | None = None
) -> Float[Array, "*batch"]:
  """
  Compute ANC potential V(r) at distance r from nucleus.

  The ANC potential is a smooth, all-electron pseudopotential that:
  - Is C^∞ smooth everywhere (no singularity at r=0)
  - Recovers -Z/r behavior as r→∞
  - Conserves the norm (total charge)
  - Has analytical derivatives for forces

  Formula from Gygi 2023:
    V_ANC(r; 1) = -1/2 + (1/r)h'(r) + (1/2)h''(r) + (1/2)h'(r)²
    h(r; a,b) = -r * erf(ar) + b * exp(-a²r²)
    V_ANC(r; Z) = Z² * V_ANC(Zr; 1)

  Args:
      r: Distance(s) from nucleus
      Z: Nuclear charge(s)
      a: ANC smoothness parameter (default: 4)
      b: ANC normalization parameter (auto-determined from a if None)

  Returns:
      ANC potential value(s) at distance r
  """
  if b is None:
    _, b = get_anc_params(a)

  Zr = r * Z

  erf_term = erf(a * Zr)
  exp_term = jnp.exp(-(a**2) * Zr**2)

  dh_dr_t1 = -erf_term
  dh_dr_t2_over_r = -2 * (a**2 * b + a / PI_SQRT) * exp_term
  dh_dr_over_r = dh_dr_t1 / Zr + dh_dr_t2_over_r
  dh_dr = dh_dr_t1 + Zr * dh_dr_t2_over_r

  d2h_dr2 = (
    -2 * a**2 * b - 4 * a / PI_SQRT + (4 * a**4 * b + 4 * a**3 / PI_SQRT) * Zr**2
  ) * exp_term

  dh_dr_sqr = dh_dr**2

  v_r = -0.5 + dh_dr_over_r + 0.5 * d2h_dr2 + 0.5 * dh_dr_sqr

  return v_r * Z**2


def v_anc_zerofreq_approx_z1(a: int = 4, b: float | None = None, R: float = 10.0) -> Float:
  """
  Approximate zero-frequency value of the Fourier transform (k→0) for Z=1.

  Approximates 4π ∫_0^∞ r^2 V_ANC(r; Z=1) dr by integrating up to cutoff R using
  the analytic expression.
  """
  if b is None:
    _, b = get_anc_params(a)
  res = PI_SQRT * SQRT2 * (9 * np.pi * a**2 * b**2 + 78 * PI_SQRT * a * b + 49) * erf(SQRT2 * a * R)
  res += 16 * np.pi * a**3 * R**3 * (erf(a * R) ** 2 - 1)
  res += -48 * np.pi * a**3 * R**2 * erf(a * R)
  res += (
    -4 * a * R * jnp.exp(-2 * a**2 * R**2) * (9 * np.pi * a**2 * b**2 + 30 * PI_SQRT * a * b + 17)
  )
  res += -48 * a**3 * R**3 * jnp.exp(-2 * a**2 * R**2) * (PI_SQRT * a * b + 1) ** 2
  res += (
    -32
    * PI_SQRT
    * jnp.exp(-(a**2) * R**2)
    * (
      (3 * PI_SQRT * a * b + 2) * (a**2 * R**2 + 1) * erf(a * R)
      + 3 * a**4 * R**3 * (PI_SQRT * a * b + 1)
    )
  )
  res = res / (96 * np.pi * a**3)
  return res


def v_anc_zerofreq_approx(
  a: int = 4, b: float | None = None, R: float = 10.0, Z: float = 1.0
) -> Float:
  """Scaling-aware zero-frequency approximation for general Z.

  Uses the relation V_Z(r) = Z^2 V_1(Z r) → V̂_Z(0) = (1/Z) V̂_1(0) and rescales R accordingly.
  """
  if b is None:
    _, b = get_anc_params(a)
  return v_anc_zerofreq_approx_z1(a=a, b=b, R=R * Z) / Z
