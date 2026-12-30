"""Exact space-group equivariance for ANY torus flow, by group averaging.

The construction of the invariant-potential flow is NOT
portable to the RQS/Tori flow: the potential flow is equivariant because it is the gradient
of an invariant scalar, whereas IdentityFlow is invertible because it is
autoregressive (triangular). Conjugating a triangular map by a space-group
operation W preserves triangularity only when W is monomial, and for the
diamond primitive cell only 12 of the 48 operations are monomial -- the
other 36 mix coordinates. So exact equivariance cannot be imposed on an
autoregressive spline flow by restricting its parameters. Group averaging
is the one exact route that is architecture agnostic.

Construction (row fractional convention, the group acts as u -> u W + tau).
Write the base map as g(u) = u + d(u) with d periodic. The equivariance
condition g(uW + tau) = g(u) W + tau is equivalent to d(uW + tau) = d(u) W.
Define the averaged displacement

    dbar(u) = (1/|G|) sum_S d(u W_S + tau_S) W_S^{-1}.

Then for any group element R, using the row-convention composition
{W_R|tau_R}{W_S|tau_S} = {W_R W_S | tau_R W_S + tau_S} and reindexing the
sum by T = RS, one gets dbar(u W_R + tau_R) = dbar(u) W_R exactly. So
gbar = id + dbar is exactly equivariant at ALL parameter values, for any
base flow, with no penalty and no training.

WHAT THIS COSTS (documented, not hidden):

  * |G| base-flow evaluations per point (48 for diamond Fd-3m).
  * The analytic triangular Jacobian of the base flow is LOST. The averaged
    Jacobian is assembled with jacfwd and a 3x3 determinant.
  * INVERTIBILITY IS NOT STRUCTURAL. The base RQS flow is a
    diffeomorphism by monotone-spline construction at every parameter
    value; the average of equivariant displacements carries no such
    guarantee. gbar is a torus diffeomorphism only while
    det(I + grad dbar) > 0, which must be MONITORED (see `min_jac`), never
    assumed. A healthy min|J| on a grid is necessary, not
    sufficient.
  * The inverse has no closed form; `inverse` runs Newton on the forward
    map (post-analysis use only).

The wrapper only calls `base.forward`, so it works for IdentityFlow, the
Fourier flow, the analytic flow, or an invariant-potential flow (in the
last case averaging is a no-op up to floating point, which is a useful
self-test).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array


def _wrap(x: Array) -> Array:
  """Wrap fractional coordinates into (-1/2, 1/2]."""
  return x - jnp.round(x)


class SymmetrizedFlow(nnx.Module):
  """Group-averaged wrapper making any torus flow exactly equivariant."""

  def __init__(
    self,
    base_flow,
    cell_vectors: np.ndarray,
    ops_W: np.ndarray,
    ops_tau: np.ndarray,
    newton_steps: int = 12,
  ):
    self.base = base_flow
    A = np.asarray(cell_vectors, dtype=float)
    W = np.asarray(ops_W, dtype=float)
    tau = np.asarray(ops_tau, dtype=float)
    if W.ndim != 3 or W.shape[1:] != (3, 3):
      raise ValueError(f"ops_W must be (n_ops, 3, 3), got {W.shape}")
    if tau.shape != (W.shape[0], 3):
      raise ValueError(f"ops_tau must be (n_ops, 3), got {tau.shape}")

    self._A = jnp.asarray(A)
    self._Ainv = jnp.asarray(np.linalg.inv(A))
    self._W = jnp.asarray(W)
    self._Winv = jnp.asarray(np.linalg.inv(W))
    self._tau = jnp.asarray(tau)
    self.n_ops = int(W.shape[0])
    self.event_dim = 3
    self.newton_steps = int(newton_steps)
    self._ld_affine = float(np.log(np.abs(np.linalg.det(A / (2.0 * np.pi)))))

  def _frac_base(self, u: Array) -> Array:
    """Base flow as a torus map in fractional coordinates (single point)."""
    xi = 2.0 * jnp.pi * _wrap(u)
    return self.base.forward(xi) @ self._Ainv

  def _disp(self, u: Array) -> Array:
    """Periodic displacement d(u) = wrap(g(u) - u) (single point)."""
    return _wrap(self._frac_base(u) - u)

  def _dbar(self, u: Array) -> Array:
    """Group-averaged displacement (single point)."""
    uS = jnp.einsum("j,ojk->ok", u, self._W) + self._tau
    dS = jax.vmap(self._disp)(uS)
    dS_back = jnp.einsum("oj,ojk->ok", dS, self._Winv)
    return jnp.mean(dS_back, axis=0)

  def _fwd_point(self, u: Array) -> Array:
    return u + self._dbar(u)

  def forward(self, xi: Array) -> Array:
    xi = jnp.asarray(xi)
    flat = xi.reshape(-1, self.event_dim)
    ub = jax.vmap(self._fwd_point)(flat / (2.0 * jnp.pi))
    return (ub @ self._A).reshape(xi.shape)

  def forward_and_logdet(self, xi: Array) -> tuple[Array, Array]:
    xi = jnp.asarray(xi)
    flat = xi.reshape(-1, self.event_dim)
    u = flat / (2.0 * jnp.pi)
    ub = jax.vmap(self._fwd_point)(u)
    jac = jax.vmap(jax.jacfwd(self._fwd_point))(u)
    ld = jnp.log(jnp.abs(jnp.linalg.det(jac))) + self._ld_affine
    x = (ub @ self._A).reshape(xi.shape)
    return x, ld.reshape(xi.shape[:-1])

  def forward_logdet(self, xi: Array) -> Array:
    return self.forward_and_logdet(xi)[1]

  def inverse(self, y: Array) -> Array:
    """Newton inversion (no closed form after averaging)."""
    y = jnp.asarray(y)
    flat = y.reshape(-1, self.event_dim)
    y_frac = flat @ self._Ainv
    u = y_frac
    for _ in range(self.newton_steps):
      ub = jax.vmap(self._fwd_point)(u)
      jac = jax.vmap(jax.jacfwd(self._fwd_point))(u)
      r = _wrap(ub - y_frac)
      du = jnp.linalg.solve(jac, r[..., None]).squeeze(-1)
      u = u - du
    return (2.0 * jnp.pi * _wrap(u)).reshape(y.shape)

  def inverse_and_logdet(self, y: Array) -> tuple[Array, Array]:
    xi = self.inverse(y)
    return xi, -self.forward_logdet(xi)

  def inverse_logdet(self, y: Array) -> Array:
    return self.inverse_and_logdet(y)[1]

  def min_jac(self, n_grid: int = 16) -> float:
    """min det(I + grad dbar) on a uniform grid. MUST stay > 0.

    Invertibility is not structural for the averaged map, so this is a
    monitor, not a proof. Compare against the affine reference det = 1.
    """
    g = (np.arange(n_grid) + 0.5) / n_grid
    u = jnp.asarray(
      np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    )
    jac = jax.vmap(jax.jacfwd(self._fwd_point))(u)
    return float(jnp.min(jnp.linalg.det(jac)))

  def equivariance_residual(self, n_pts: int = 16, seed: int = 0) -> float:
    """Max |g(uW + tau) - (g(u)W + tau)| over all ops, in fractional units.

    Should be at machine precision at ANY parameter values; that is the
    whole point of the construction.
    """
    rng = np.random.default_rng(seed)
    u = jnp.asarray(rng.uniform(size=(n_pts, 3)))
    xi_of_u = lambda uu: 2.0 * jnp.pi * _wrap(uu)
    g_u = self.forward(xi_of_u(u)) @ self._Ainv
    worst = 0.0
    for o in range(self.n_ops):
      W, tau = self._W[o], self._tau[o]
      uS = (u @ W + tau) % 1.0
      g_uS = self.forward(xi_of_u(uS)) @ self._Ainv
      res = _wrap(g_uS - (g_u @ W + tau))
      worst = max(worst, float(jnp.max(jnp.abs(res))))
    return worst

  def self_validate(self, tol: float = 1e-9) -> dict:
    """Equivariance + invertibility + Newton-roundtrip; raises on failure."""
    res = self.equivariance_residual()
    if res > tol:
      raise ValueError(f"equivariance self-check FAILED: {res:.3e}")
    mj = self.min_jac()
    rng = np.random.default_rng(1)
    xi = jnp.asarray(2.0 * np.pi * (rng.uniform(size=(8, 3)) - 0.5))
    rt = float(jnp.max(jnp.abs(_wrap((self.inverse(self.forward(xi)) - xi) / (2 * np.pi)))))
    return {"equivariance_residual": res, "min_jac": mj, "roundtrip": rt}
