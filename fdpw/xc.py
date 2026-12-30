"""
LDA exchange-correlation functionals (spin-unpolarized).

Exchange: Dirac formula
  Cx = (3/pi)^(1/3)
  eps_x(n)   = -3/4 * Cx * n^(1/3)
  E_x(n)     = n * eps_x(n) = -3/4 * Cx * n^(4/3)
  v_x(n)     = d e_x / dn   = -Cx * n^(1/3)

Correlation: Perdew-Wang 1992 (PW92) paramagnetic case
  Phys. Rev. B 45, 13244 (1992), Table I.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from jaxtyping import Array, Float


def _n13(n: Float[Array, ...]) -> Float[Array, ...]:
  """Numerically stable n^(1/3) for n>=0; returns 0 at n<=0."""
  n = jnp.asarray(n)
  return jnp.where(n > 0, jnp.power(n, 1.0 / 3.0), 0.0)


def lda_x_energy_density(n: Float[Array, ...]) -> Float[Array, ...]:
  """LDA exchange energy density e_x(n) = -3/4 * (3/pi)^(1/3) * n^(4/3)."""
  Cx = jnp.power(3.0 / jnp.pi, 1.0 / 3.0)
  return -0.75 * Cx * jnp.power(jnp.maximum(n, 0.0), 4.0 / 3.0)


def lda_x_potential(n: Float[Array, ...]) -> Float[Array, ...]:
  """Kohn-Sham LDA exchange potential v_x(n) = - (3/pi)^(1/3) n^(1/3)."""
  Cx = jnp.power(3.0 / jnp.pi, 1.0 / 3.0)
  return -Cx * _n13(n)


_PW92_A = 0.031091
_PW92_alpha1 = 0.21370
_PW92_beta1 = 7.5957
_PW92_beta2 = 3.5876
_PW92_beta3 = 1.6382
_PW92_beta4 = 0.49294


def _rs_from_n(n: Float[Array, ...]) -> Float[Array, ...]:
  """Wigner-Seitz radius rs = (3/(4 pi n))^(1/3)."""
  n_safe = jnp.maximum(n, 1e-30)
  return jnp.power(3.0 / (4.0 * jnp.pi * n_safe), 1.0 / 3.0)


def _pw92_ec_rs(rs: Float[Array, ...]) -> Float[Array, ...]:
  """PW92 correlation energy per electron ec(rs) for paramagnetic case.

  ec(rs) = -2A(1 + alpha1*rs) * ln(1 + 1/(2A * Q(rs)))
  Q(rs) = beta1*sqrt(rs) + beta2*rs + beta3*rs^(3/2) + beta4*rs^2
  """
  rs_half = jnp.sqrt(jnp.maximum(rs, 0.0))
  Q = (_PW92_beta1 * rs_half
       + _PW92_beta2 * rs
       + _PW92_beta3 * rs * rs_half
       + _PW92_beta4 * rs * rs)
  denom = 2.0 * _PW92_A * Q
  log_term = jnp.log1p(1.0 / denom)
  ec = -2.0 * _PW92_A * (1.0 + _PW92_alpha1 * rs) * log_term
  return ec


def pw92_correlation_energy_density(n: Float[Array, ...]) -> Float[Array, ...]:
  """PW92 correlation energy density: n * ec(rs(n))."""
  n_safe = jnp.maximum(n, 0.0)
  rs = _rs_from_n(n_safe)
  ec = _pw92_ec_rs(rs)
  return jnp.where(n > 0, n_safe * ec, 0.0)


def pw92_correlation_potential(n: Float[Array, ...]) -> Float[Array, ...]:
  """PW92 Kohn-Sham correlation potential vc(n) = d(n*ec)/dn.

  Computed via automatic differentiation for correctness.
  """
  def _n_ec_scalar(n_val):
    n_safe = jnp.maximum(n_val, 1e-30)
    rs = jnp.power(3.0 / (4.0 * jnp.pi * n_safe), 1.0 / 3.0)
    return n_safe * _pw92_ec_rs(rs)

  vc_fn = jax.grad(_n_ec_scalar)
  n_flat = jnp.asarray(n).ravel()
  vc_flat = jax.vmap(vc_fn)(n_flat)
  return jnp.where(n.ravel() > 0, vc_flat, 0.0).reshape(n.shape)


def lda_xc_energy_density(n: Float[Array, ...]) -> Float[Array, ...]:
  """Full LDA XC energy density: exchange + PW92 correlation."""
  return lda_x_energy_density(n) + pw92_correlation_energy_density(n)


def lda_xc_potential(n: Float[Array, ...]) -> Float[Array, ...]:
  """Full LDA XC potential: v_x + v_c (PW92)."""
  return lda_x_potential(n) + pw92_correlation_potential(n)


_PBE_KAPPA = 0.804
_PBE_BETA = 0.066725
_PBE_MU = _PBE_BETA * (jnp.pi ** 2) / 3.0
_PBE_GAMMA = (1.0 - math.log(2.0)) / (math.pi ** 2)


def pbe_x_energy_density(
  n: Float[Array, ...], sigma: Float[Array, ...]
) -> Float[Array, ...]:
  """PBE exchange energy density e_x = n ε_x^LDA F_x(s).

  Args:
    n: Electron density (≥0).
    sigma: |∇n|² in physical (Cartesian) coordinates.
  """
  n_safe = jnp.maximum(n, 1e-30)
  sigma_safe = jnp.maximum(sigma, 0.0)
  prefactor = 4.0 * jnp.power(3.0 * jnp.pi ** 2, 2.0 / 3.0)
  s2 = sigma_safe / (prefactor * jnp.power(n_safe, 8.0 / 3.0))
  Fx = 1.0 + _PBE_KAPPA - _PBE_KAPPA / (1.0 + _PBE_MU * s2 / _PBE_KAPPA)
  return jnp.where(n > 0, lda_x_energy_density(n) * Fx, 0.0)


def pbe_c_energy_density(
  n: Float[Array, ...], sigma: Float[Array, ...]
) -> Float[Array, ...]:
  """PBE correlation energy density e_c = n (ε_c^LDA + H) for ζ = 0.

  Args:
    n: Electron density (≥0).
    sigma: |∇n|² in physical (Cartesian) coordinates.
  """
  n_safe = jnp.maximum(n, 1e-30)
  sigma_safe = jnp.maximum(sigma, 0.0)
  rs = jnp.power(3.0 / (4.0 * jnp.pi * n_safe), 1.0 / 3.0)
  eps_c = _pw92_ec_rs(rs)
  kF = jnp.power(3.0 * (jnp.pi ** 2) * n_safe, 1.0 / 3.0)
  t2 = jnp.pi * sigma_safe / (16.0 * kF * n_safe ** 2)
  expm1_neg = jnp.expm1(-eps_c / _PBE_GAMMA)
  A = (_PBE_BETA / _PBE_GAMMA) / jnp.where(jnp.abs(expm1_neg) < 1e-30, 1e-30, expm1_neg)
  At2 = A * t2
  At2_sq = At2 * At2
  inner = (_PBE_BETA / _PBE_GAMMA) * t2 * (1.0 + At2) / (1.0 + At2 + At2_sq)
  H = _PBE_GAMMA * jnp.log1p(inner)
  return jnp.where(n > 0, n_safe * (eps_c + H), 0.0)


def pbe_xc_energy_density(
  n: Float[Array, ...], sigma: Float[Array, ...]
) -> Float[Array, ...]:
  """PBE exchange-correlation energy density e_xc = e_x + e_c."""
  return pbe_x_energy_density(n, sigma) + pbe_c_energy_density(n, sigma)


def pbe_xc_with_derivatives(n: Float[Array, ...], sigma: Float[Array, ...]):
  """(e, de/dn, de/dsigma) of pbe_xc_energy_density in closed form: about a third of the operations of
  the program that jax.vjp makes, with one cube root and no power."""
  a, b1, b2, b3, b4, al = _PW92_A, _PW92_beta1, _PW92_beta2, _PW92_beta3, _PW92_beta4, _PW92_alpha1
  ga, be, ka, mu = _PBE_GAMMA, _PBE_BETA, _PBE_KAPPA, _PBE_BETA * math.pi ** 2 / 3.0
  third = 1.0 / 3.0
  ok = n > 0.0
  n = jnp.where(ok, n, 1.0)
  sigma = jnp.maximum(sigma, 0.0)
  c = jnp.cbrt(n)

  x = -0.75 * (3.0 / math.pi) ** third * c
  u = 1.0 / (4.0 * (3.0 * math.pi ** 2) ** (2.0 * third) * (n * c) ** 2)
  s2 = sigma * u
  d = 1.0 / (1.0 + (mu / ka) * s2)
  F, Fs = 1.0 + ka - ka * d, mu * d * d
  e = x * F
  en = x * (4.0 * third * F - 8.0 * third * Fs * s2)
  es = n * x * Fs * u

  rs = (3.0 / (4.0 * math.pi)) ** third / c
  r = jnp.sqrt(rs)
  q = 2.0 * a * r * (b1 + r * (b2 + r * (b3 + r * b4)))
  log, lin = jnp.log1p(1.0 / q), 1.0 + al * rs
  ec = -2.0 * a * lin * log
  p = 2.0 * a * third * (al * rs * log - lin * a * r * (b1 + r * (2.0 * b2 + r * (3.0 * b3 + r * 4.0 * b4))) / (q * (q + 1.0)))

  w = math.pi / (16.0 * (3.0 * math.pi ** 2) ** third * c * n * n)
  t2 = sigma * w
  E = jnp.expm1(-ec / ga)
  y = (be / ga) * t2 / E
  m = 1.0 / (1.0 + y + y * y)
  h = 1.0 + (be / ga) * t2 * (1.0 + y) * m
  H = ga * jnp.log(h)
  Ht = be * (1.0 + 2.0 * y) * m * m / h
  Hc = -(E + 1.0) * y ** 3 * (2.0 + y) * m * m / h
  e = n * (e + ec + H)
  en = en + ec + H + p * (1.0 + Hc) - 7.0 * third * Ht * t2
  es = es + n * Ht * w
  zero = lambda f: jnp.where(ok, f, 0.0)
  return zero(e), zero(en), zero(es)


__all__ = [
  "lda_x_energy_density",
  "lda_x_potential",
  "pw92_correlation_energy_density",
  "pw92_correlation_potential",
  "lda_xc_energy_density",
  "lda_xc_potential",
  "pbe_x_energy_density",
  "pbe_c_energy_density",
  "pbe_xc_energy_density",
  "pbe_xc_with_derivatives",
]
