"""What the optimized map is compared with, for fdpw.lean_solver.

analytical_map  one layer that follows from a prescribed density of grid points, as in
                examples/make_analytical_map.py;
anc_potential   the analytic norm-conserving potential, plane waves for all electrons
                (F. Gygi, J. Chem. Theory Comput. 2023, 19, 1300)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

AMPLITUDES = (6.0, 4.0, 3.0, 2.0, 1.0, 0.5)


def analytical_map(q, basis, *, sigma: float = 0.6, limit: float = 0.05, amplitudes=AMPLITUDES):
  """(theta (1, stars), record of the construction) for a fdpw.lean_solver.Problem with this basis.

  The density of grid points is a sum of Gaussians of width sigma at the nuclei with their charges as
  weights; the potential phi solves div(B grad phi) = mean - density, and theta is its projection on the
  stars of the map, scaled to the sum `amplitude` of the bounds of all second derivatives. The largest
  amplitude counts whose map has no eigenvalue of dr/dxi below `limit` on the product grid."""
  N, V = np.asarray(basis[0], dtype=np.float64), np.asarray(basis[1])
  G = 2.0 * np.pi * N @ np.linalg.inv(q.A).T
  g2 = np.sum(G * G, axis=1)
  f = np.exp(-0.5 * sigma ** 2 * g2) * (np.exp(1j * G @ q.pos.T) @ q.Z)
  theta = np.real(np.conj(V) @ (f / np.where(g2 > 0.0, g2, np.inf)))
  theta /= np.sum(np.abs(theta) * (2.0 * np.abs(V) @ g2))
  ph = q.orb.xi() @ N.T
  c = theta @ V
  H = 2.0 * (c.real * np.cos(ph) - c.imag * np.sin(ph)) @ (G[:, :, None] * G[:, None]).reshape(-1, 9)
  low = 1.0 - np.linalg.eigvalsh(H.reshape(-1, 3, 3))[:, -1].max() * np.asarray(amplitudes)
  ok = np.flatnonzero(low >= limit)
  if not ok.size:
    raise ValueError(f"no analytical map with eigenvalues above {limit}: {low}")
  return amplitudes[ok[0]] * theta[None], {"amplitude": amplitudes[ok[0]], "sigma": sigma, "limit": limit, "grid": q.F,
                                           "smallest_eigenvalue": float(low[ok[0]])}


@lru_cache
def _anc_unit(a: float):
  """(x, weights, x V(x) + 1) of the potential for Z = 1 on a radial quadrature: V = -1/2 + h'/x + h''/2 +
  h'^2 / 2 with h = -x erf(a x) + b exp(-a^2 x^2), the potential whose 1s orbital is proportional to exp(h);
  b conserves the norm of exp(-x)."""
  x, w = leggauss(400)
  x, w = 3.25 * (x + 1.0), 3.25 * w
  e, erf = np.exp(-(a * x) ** 2), np.array([math.erf(a * t) for t in x])

  def norm(b):
    return 4.0 * np.sum(w * np.exp(2.0 * (-x * erf + b * e)) * x * x) - (1.0 - math.exp(-13.0) * (1.0 + 13.0 + 84.5))

  lo, hi = -1.0, 0.0
  for _ in range(60):
    b = 0.5 * (lo + hi)
    lo, hi = (lo, b) if norm(b) > 0.0 else (b, hi)
  c = a * a * b + a / math.sqrt(math.pi)
  h1 = -erf - 2.0 * c * x * e
  h2 = (-2.0 * a * a * b - 4.0 * a / math.sqrt(math.pi) + 4.0 * a * a * c * x * x) * e
  return x, w, x * (-0.5 + 0.5 * h2 + 0.5 * h1 ** 2) + h1 + 1.0


def anc_potential(G2, Z: float, a: float = 2.0):
  """Fourier integral over space of V_Z(r) = Z^2 V(Z r) at the squared wave vectors G2; at 0 without the
  divergent part, -4 pi Z / G2, that the electrons and the other nuclei cancel."""
  g, back = np.unique(np.round(np.sqrt(G2), 10), return_inverse=True)
  x, w, f = _anc_unit(float(a))
  k = g[:, None] / Z
  v = 4.0 * np.pi / Z * (np.where(k > 0.0, np.sin(k * x) / np.where(k > 0.0, k, 1.0), x) @ (w * f))
  return (v - np.where(g > 0.0, 4.0 * np.pi * Z / np.where(g > 0.0, g * g, 1.0), 0.0))[back.reshape(np.shape(G2))]


__all__ = [
  "analytical_map",
  "anc_potential",
]
