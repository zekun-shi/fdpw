"""Invariant-potential coordinate flow with exact space-group equivariance.

The coordinate map is a gradient flow of a space-group-INVARIANT scalar
potential:

    r(xi) = affine( xi + d(xi) ),   d(xi) = (grad_xi phi)(xi) @ B

where phi is expanded in symmetrized plane-wave stars

    phi(xi) = 2 Re[ sum_{n in pos half} a_n exp(i n . xi) ],
    a = theta @ V_pos,  theta real trainable, V_pos = invariant star basis,

and B = (2pi)^2 g^{-1} raises the covector grad(phi) to a vector with the
fractional metric g = A A^T. Because phi(uW + tau) = phi(u) for every
space-group op {W|tau} and B = W^T B W for every isometry, the displacement
satisfies the exact equivariance condition d(uW + tau) = d(u) W, so the FDPW
basis is closed under the little group at every k and band degeneracies are
exact at ANY finite basis and ANY training state. No penalty, no averaging.

Interface-aligned with IdentityFlow/FourierFlow (forward, forward_and_logdet,
forward_logdet, inverse, inverse_and_logdet, base_range, event_shape,
affine_transform). log|det J| is closed-form (J = I + B^T H with H the
analytic Hessian of phi), differentiable in both xi and theta; the map is
curl-free in the metric sense (Brenier/optimal-transport structure), so
invertibility can later be certified via a Hessian bound. Exposes
`coeffs_real`/`coeffs`/`G_flow` so the generic G^4 elastic regularizer in
flow_adapt applies unchanged.

Equivariance and the closed-form Jacobian are numerically self-validated at
construction; a convention mismatch raises instead of silently breaking the
symmetry claim.
"""

from __future__ import annotations

import os

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from jax import Array

from fdpw.affine import AffineTransform
from fdpw.star_basis import _build_invariant_star_basis, ops_digest as ops_digest, resolve_space_group_ops


def _hess_from_phase(ap: Array, N: Array) -> Array:
  """Re sum_n ap_n n_j n_k, without the (3, n_pos) per-point intermediate.

  The direct spelling `jnp.einsum("n,nj,nk->jk", ap, N, N)` is contracted by
  opt_einsum as (ap, N) first, which keeps the summed index alive and so
  materialises an "nj"-shaped temporary. Under the grid `vmap` in
  `get_lb_kernels` that temporary becomes c128[n_grid, 3, n_pos]: 5.6 GiB at a
  48^3 fine grid with n_pos = 1138, and several are live at once inside the
  flow-energy gradient. Pre-forming the xi-INDEPENDENT outer product
  NN[n, jk] = N[n,j] N[n,k] (a constant (n_pos, 9) array, 82 kiB) reduces the
  whole thing to one (n_grid, n_pos) @ (n_pos, 9) matmul with no large
  temporary.

  Numerically identical up to at most 1 ulp: N holds small integer Miller
  components exactly in float64, so N[n,j]*N[n,k] is exact and the only
  difference is that ap is multiplied by one exact product instead of by two
  exact factors in sequence. The contraction over n is unchanged.
  """
  dim = N.shape[-1]
  NN = (N[:, :, None] * N[:, None, :]).reshape(N.shape[0], dim * dim)
  return jnp.real(ap @ NN).reshape(dim, dim)


def vext_frame_residual(
  cell_vectors: np.ndarray,
  positions: np.ndarray,
  charges: np.ndarray,
  ops_W: np.ndarray,
  ops_tau: np.ndarray,
  *,
  n_index: int = 4,
  n_points: int = 24,
  seed: int = 0,
) -> float:
  """How far the nuclear potential, as this code builds it, is from invariant under the ops.

  Returns max over ops and random points u of |V(u @ W + tau) - V(u)| / max|V|, where V
  is the bare Coulomb series of fdpw.potential.vext_fourier (the production phase
  convention) restricted to a small SPHERE of reciprocal vectors. The sphere keeps the
  truncation itself point-group invariant, so a nonzero residual measures the frame
  alone: with correct ops it is round-off (~1e-14); with the ops of the mirrored
  structure (the "auto" ops on a cell that is not symmetric about the origin, see
  resolve_space_group_ops) it is O(1).
  """
  from fdpw.grids import g_vectors
  from fdpw.potential import eval_fourier_func_direct, vext_fourier

  A = np.asarray(cell_vectors, dtype=np.float64)
  shape = (2 * n_index + 1,) * 3
  G = g_vectors(A, shape)
  G2 = np.asarray(jnp.sum(G * G, axis=-1))
  g_cut2 = (np.pi * (shape[0] - 1) / np.max(np.linalg.norm(A, axis=1))) ** 2
  V_G = vext_fourier(jnp.asarray(A), jnp.asarray(positions), jnp.asarray(charges), G)
  V_G = jnp.where(jnp.asarray(G2) <= g_cut2 * (1 - 1e-9), V_G, 0.0)

  def field(r):
    return np.asarray(-eval_fourier_func_direct(V_G, jnp.asarray(r), G))

  rng = np.random.default_rng(seed)
  u = rng.random((n_points, A.shape[0]))
  f0 = field(u @ A)
  scale = max(float(np.max(np.abs(f0))), 1e-300)
  worst = 0.0
  for W, t in zip(np.asarray(ops_W), np.asarray(ops_tau)):
    fg = field(((u @ W + t) % 1.0) @ A)
    worst = max(worst, float(np.max(np.abs(fg - f0))) / scale)
  return worst


class InvariantPotentialFlow(nnx.Module):
  """Gradient flow of an invariant scalar: exact little-group equivariance.

  Trainable parameters: `coeffs_real` = theta (n_star,) real star
  coefficients (named for compatibility with the generic G^4 elastic
  regularizer guard in flow_adapt, which checks for `coeffs_real`/`G_flow`
  and evaluates `elastic_g4_energy(flow.coeffs, flow.G_flow.value)`).
  """

  def __init__(
    self,
    event_shape: tuple[int],
    cell_vectors: Array,
    atom_positions: Array,
    atom_charges: Array,
    ecut_flow: float,
    trainable: bool = True,
    base_range: tuple[float, float] = (-jnp.pi, jnp.pi),
    ops=None,
    theta_init: Array | None = None,
    theta_max: float | None = None,
    hidden: int = 0,
    validate: bool = True,
    rngs: nnx.Rngs | None = None,
  ):
    del rngs
    self.event_shape = event_shape
    self.event_dim = int(np.prod(event_shape))
    if self.event_dim != 3:
      raise ValueError("InvariantPotentialFlow is 3D-only")
    self.base_range = base_range
    self.enable_periodic_wrapping = False
    self._theta_max = theta_max

    A_np = np.asarray(cell_vectors, dtype=np.float64)
    self.cell_vectors = jnp.asarray(A_np)

    ops_W, ops_tau = resolve_space_group_ops(
      A_np, np.asarray(atom_positions), np.asarray(atom_charges), ops=ops
    )
    self._n_ops = int(ops_W.shape[0])

    N_pos, V_pos, G_phys = _build_invariant_star_basis(
      A_np, ops_W, ops_tau, float(ecut_flow)
    )
    self.N_pos = nnx.Variable(jnp.asarray(N_pos, dtype=jnp.float64))
    self.V_pos = nnx.Variable(jnp.asarray(V_pos))
    self.G_flow = nnx.Variable(jnp.asarray(G_phys))
    self.n_star = int(V_pos.shape[0])

    B_np = (2.0 * np.pi) ** 2 * np.linalg.inv(A_np @ A_np.T)
    self.B_raise = nnx.Variable(jnp.asarray(B_np))

    theta0 = (
      jnp.zeros((self.n_star,), dtype=jnp.float64)
      if theta_init is None
      else jnp.asarray(theta_init, dtype=jnp.float64)
    )
    self.trainable = trainable
    if trainable:
      if theta_max is not None:
        tm = float(theta_max)
        self.coeffs_real = nnx.Param(jnp.arctanh(jnp.clip(theta0 / tm, -0.99, 0.99)))
      else:
        self.coeffs_real = nnx.Param(theta0)
    else:
      self.coeffs_real = nnx.Variable(theta0)

    self._hidden = int(hidden)
    if self._hidden > 0:
      _hrng = np.random.default_rng(0)
      w1 = _hrng.standard_normal((self.n_star, self._hidden)) / np.sqrt(self.n_star)
      cls = nnx.Param if trainable else nnx.Variable
      self.mlp_w1 = cls(jnp.asarray(w1))
      self.mlp_b1 = cls(jnp.zeros((self._hidden,), dtype=jnp.float64))
      self.mlp_w2 = cls(jnp.zeros((self._hidden,), dtype=jnp.float64))
      self.n_params = self.n_star + self.n_star * self._hidden + 2 * self._hidden
    else:
      self.n_params = self.n_star

    M = self.cell_vectors / (2.0 * jnp.pi)
    self.affine_transform = AffineTransform(M, trainable=False)

    if validate:
      self._self_validate(A_np, ops_W, ops_tau)

  @property
  def theta(self) -> Array:
    if self.trainable and self._theta_max is not None:
      return self._theta_max * jnp.tanh(self.coeffs_real.value)
    return self.coeffs_real.value

  @property
  def a_pos(self) -> Array:
    """Complex positive-half potential coefficients (n_pos,)."""
    return self.theta @ self.V_pos.value

  @property
  def coeffs(self) -> Array:
    """Effective displacement Fourier coefficients (dim, n_pos).

    d_i(xi) = 2 Re[ sum_n (i a_n (n @ B)_i) exp(i n.xi) ]  =>
    c_{i,n} = i a_n (N_pos @ B)[n, i]. Feeds elastic_g4_energy unchanged.
    """
    nB = self.N_pos.value @ self.B_raise.value
    return (1j * self.a_pos)[None, :] * nB.T

  def _phi_grad_hess_at_point(self, xi: Array) -> tuple[Array, Array, Array]:
    """phi, grad phi, Hessian of phi at one point — closed form (linear part)."""
    N = self.N_pos.value
    a = self.a_pos
    phase = jnp.exp(1j * (N @ xi))
    ap = a * phase
    phi = 2.0 * jnp.real(jnp.sum(ap))
    grad = -2.0 * jnp.imag(ap @ N)
    hess = -2.0 * _hess_from_phase(ap, N)
    return phi, grad, hess

  def _features_at_point(self, xi: Array) -> Array:
    """Invariant star features f_s(xi) = 2 Re[sum_n V_pos[s,n] e^{i n.xi}]."""
    phase = jnp.exp(1j * (self.N_pos.value @ xi))
    return 2.0 * jnp.real(self.V_pos.value @ phase)

  def _phi_scalar(self, xi: Array) -> Array:
    """Full potential at one point: linear stars + optional MLP head."""
    f = self._features_at_point(xi)
    phi = jnp.dot(self.theta, f)
    if getattr(self, "_hidden", 0) > 0:
      h = jnp.tanh(f @ self.mlp_w1.value + self.mlp_b1.value)
      phi = phi + jnp.dot(h, self.mlp_w2.value)
    return phi

  def _distortion_and_grad_at_point(self, xi: Array) -> tuple[Array, Array]:
    """d(xi) and grad_dist[i,k] = d d_i / d xi_k (FourierFlow convention)."""
    B = self.B_raise.value
    if getattr(self, "_hidden", 0) > 0:
      grad = jax.grad(self._phi_scalar)(xi)
      hess = jax.jacfwd(jax.grad(self._phi_scalar))(xi)
    else:
      _, grad, hess = self._phi_grad_hess_at_point(xi)
    d = grad @ B
    grad_dist = B.T @ hess
    return d, grad_dist

  def potential(self, xi: Array) -> Array:
    """Invariant scalar phi at xi (single point or batch)."""
    xi = jnp.asarray(xi)
    if xi.ndim == 1:
      return self._phi_scalar(xi)
    flat = xi.reshape(-1, self.event_dim)
    return jax.vmap(self._phi_scalar)(flat).reshape(xi.shape[: -1])

  def forward_and_logdet(self, xi: Array) -> tuple[Array, Array]:
    xi = jnp.asarray(xi)
    eye = jnp.eye(self.event_dim)
    if xi.ndim == 1:
      d, gd = self._distortion_and_grad_at_point(xi)
      log_det = jnp.log(jnp.abs(jnp.linalg.det(eye + gd)))
      y = xi + d
    else:
      batch_shape = xi.shape[: -1]
      xi_flat = xi.reshape(-1, self.event_dim)
      d_flat, gd_flat = jax.vmap(self._distortion_and_grad_at_point)(xi_flat)
      log_det = jnp.log(jnp.abs(jnp.linalg.det(eye + gd_flat))).reshape(batch_shape)
      y = (xi_flat + d_flat).reshape(xi.shape)
    y, ld_affine = self.affine_transform.forward(y)
    return y, log_det + ld_affine

  def forward(self, xi: Array) -> Array:
    return self.forward_and_logdet(xi)[0]

  def forward_logdet(self, xi: Array) -> Array:
    return self.forward_and_logdet(xi)[1]

  def inverse(self, y: Array) -> Array:
    """Newton inversion with the analytic Jacobian (post-analysis only)."""
    y = jnp.asarray(y)
    y_lat, _ = self.affine_transform.inverse(y)
    xi = y_lat
    eye = jnp.eye(self.event_dim)
    for _ in range(8):
      if xi.ndim == 1:
        d, gd = self._distortion_and_grad_at_point(xi)
        xi = xi - jnp.linalg.solve(eye + gd, xi + d - y_lat)
      else:
        xi_flat = xi.reshape(-1, self.event_dim)
        d_flat, gd_flat = jax.vmap(self._distortion_and_grad_at_point)(xi_flat)
        f = xi_flat + d_flat - y_lat.reshape(-1, self.event_dim)
        delta = jnp.linalg.solve(eye + gd_flat, f[..., None]).squeeze(-1)
        xi = (xi_flat - delta).reshape(xi.shape)
    return xi

  def inverse_and_logdet(self, y: Array) -> tuple[Array, Array]:
    xi = self.inverse(y)
    return xi, -self.forward_logdet(xi)

  def inverse_logdet(self, y: Array) -> Array:
    return self.inverse_and_logdet(y)[1]

  def distortion_and_grad(self, xi: Array) -> tuple[Array, Array]:
    """Public single-point (d, grad_dist) — used by the deep stack."""
    return self._distortion_and_grad_at_point(xi)

  def _self_validate(self, A_np: np.ndarray, ops_W: np.ndarray, ops_tau: np.ndarray):
    """Equivariance + closed-form-Jacobian checks; raise on failure.

    Run with a temporary random theta (equivariance is linear in theta, so
    exactness at one random theta implies it for all).
    """
    rng = np.random.default_rng(0)
    saved = np.asarray(self.coeffs_real.value)
    saved_w2 = np.asarray(self.mlp_w2.value) if self._hidden > 0 else None
    try:
      self.coeffs_real.value = jnp.asarray(
        1e-3 * rng.standard_normal(self.n_star)
      )
      if self._hidden > 0:
        self.mlp_w2.value = jnp.asarray(1e-3 * rng.standard_normal(self._hidden))
      Ainv = jnp.asarray(np.linalg.inv(A_np))
      u = jnp.asarray(rng.uniform(size=(16, 3)))
      xi_of_u = lambda uu: 2.0 * jnp.pi * (uu - jnp.round(uu))
      g_u = self.forward(xi_of_u(u)) @ Ainv
      max_res = 0.0
      for o in range(ops_W.shape[0]):
        W = jnp.asarray(ops_W[o])
        tau = jnp.asarray(ops_tau[o])
        uS = (u @ W + tau) % 1.0
        g_uS = self.forward(xi_of_u(uS)) @ Ainv
        res = g_uS - (g_u @ W + tau)
        res = res - jnp.round(res)
        max_res = max(max_res, float(jnp.max(jnp.abs(res))))
      if max_res > 1e-9:
        raise ValueError(
          f"equivariance self-check FAILED: max residual {max_res:.3e} over "
          f"{ops_W.shape[0]} ops (convention mismatch between B_raise and the "
          "space-group rep?)"
        )
      xi_t = xi_of_u(u[:4])
      J_ad = jax.vmap(jax.jacfwd(self.forward))(xi_t)
      ld_ad = jnp.log(jnp.abs(jnp.linalg.det(J_ad)))
      ld_cf = self.forward_logdet(xi_t)
      err = float(jnp.max(jnp.abs(ld_ad - ld_cf)))
      if err > 1e-9:
        raise ValueError(f"closed-form logdet self-check FAILED: {err:.3e}")
    finally:
      self.coeffs_real.value = jnp.asarray(saved)
      if saved_w2 is not None:
        self.mlp_w2.value = jnp.asarray(saved_w2)


CAP_MODES = ("normalize", "project")


def project_weighted_l1_ball(v, kappa, radius: float):
  """Euclidean projection of v onto {x : sum_s kappa_s |x_s| <= radius}, kappa_s > 0.

  Returns (x, lam): x_s = sign(v_s) max(|v_s| - lam kappa_s, 0) with lam >= 0 the multiplier
  of the constraint (0 when v is already inside). lam solves the piecewise-linear equation
  sum_s kappa_s max(|v_s| - lam kappa_s, 0) = radius; its breakpoints are |v_s| / kappa_s,
  and with them sorted in decreasing order the active set is the longest prefix j for which
  |v_j| / kappa_j exceeds the candidate lam_j = (sum_{i<=j} kappa_i |v_i| - radius) /
  sum_{i<=j} kappa_i^2 (the weighted form of Duchi et al., ICML 2008).
  """
  v = np.asarray(v, dtype=np.float64)
  kappa = np.asarray(kappa, dtype=np.float64)
  if radius <= 0.0:
    raise ValueError(f"radius must be positive, got {radius}")
  if np.any(kappa <= 0.0):
    raise ValueError("kappa must be positive")
  a = np.abs(v)
  if float(np.sum(kappa * a)) <= radius:
    return v.copy(), 0.0
  r = a / kappa
  order = np.argsort(-r, kind="stable")
  a_s, k_s, r_s = a[order], kappa[order], r[order]
  lam_j = (np.cumsum(k_s * a_s) - radius) / np.cumsum(k_s * k_s)
  j = int(np.nonzero(r_s > lam_j)[0][-1])
  lam = float(lam_j[j])
  return np.sign(v) * np.maximum(a - lam * kappa, 0.0), lam


class DeepInvariantPotentialFlow(nnx.Module):
  """Stack of L certified invariant-potential layers.

  The symmetric analog of how RQS-based TF obtains safety: capacity from
  DEPTH of structurally-safe layers, not from an unconstrained net. Each
  layer is x -> x + B grad(phi_l)(x) with phi_l in the (band-limited) star
  basis and a CERTIFIED one-sided curvature cap: the raw coefficients v are
  normalized so that sum_s |theta_s| kappa_s <= 1 - delta, where
  kappa_s = 2 sum_n |V_pos[s,n]| (n B n^T) bounds the layer Hessian spectrum
  in the B-metric. That makes every layer a strictly monotone (Brenier)
  gradient map at ALL parameter values, hence a torus diffeomorphism; the
  composition is then structurally bijective and exactly equivariant
  (equivariant o equivariant), while per-layer amplitude caps bound the
  spectral tails quantitatively. Nonlinear in parameters (compositions of
  gradient maps are not gradient maps), unlike a single linear IP layer.

  log|det J| accumulates the closed-form per-layer logdets along the orbit.
  """

  def __init__(
    self,
    event_shape: tuple[int],
    cell_vectors: Array,
    atom_positions: Array,
    atom_charges: Array,
    ecut_flow: float,
    n_layers: int = 4,
    delta: float = 0.05,
    trainable: bool = True,
    base_range: tuple[float, float] = (-jnp.pi, jnp.pi),
    ops=None,
    validate: bool = True,
    rngs: nnx.Rngs | None = None,
    cap_mode: str = "normalize",
  ):
    del rngs
    self.event_shape = event_shape
    self.event_dim = int(np.prod(event_shape))
    self.base_range = base_range
    self.enable_periodic_wrapping = False
    self.n_layers = int(n_layers)
    self._delta = float(delta)
    if cap_mode not in CAP_MODES:
      raise ValueError(f"cap_mode must be one of {CAP_MODES}, got {cap_mode!r}")
    self._cap_mode = str(cap_mode)

    A_np = np.asarray(cell_vectors, dtype=np.float64)
    self.cell_vectors = jnp.asarray(A_np)
    ops_W, ops_tau = resolve_space_group_ops(
      A_np, np.asarray(atom_positions), np.asarray(atom_charges), ops=ops
    )
    self._n_ops = int(ops_W.shape[0])
    N_pos, V_pos, G_phys = _build_invariant_star_basis(
      A_np, ops_W, ops_tau, float(ecut_flow)
    )
    self.N_pos = nnx.Variable(jnp.asarray(N_pos, dtype=jnp.float64))
    self.V_pos = nnx.Variable(jnp.asarray(V_pos))
    self.G_flow = nnx.Variable(jnp.asarray(G_phys))
    self.n_star = int(V_pos.shape[0])

    B_np = (2.0 * np.pi) ** 2 * np.linalg.inv(A_np @ A_np.T)
    self.B_raise = nnx.Variable(jnp.asarray(B_np))

    nBn = np.einsum("ni,ij,nj->n", N_pos.astype(np.float64), B_np, N_pos)
    kappa = 2.0 * np.abs(np.asarray(V_pos)) @ nBn
    if self._cap_mode == "project" and np.any(kappa <= 0.0):
      raise ValueError("cap_mode='project' needs kappa_s > 0 for every star")
    self.kappa = nnx.Variable(jnp.asarray(kappa))

    v0 = jnp.zeros((self.n_layers, self.n_star), dtype=jnp.float64)
    self.trainable = trainable
    self.theta_raw = nnx.Param(v0) if trainable else nnx.Variable(v0)
    self.n_params = self.n_layers * self.n_star

    M = self.cell_vectors / (2.0 * jnp.pi)
    self.affine_transform = AffineTransform(M, trainable=False)

    if validate:
      self._self_validate(A_np, ops_W, ops_tau)

  def layer_theta(self, l) -> Array:
    """Certified-cap coefficients: sum_s |theta_s| kappa_s <= 1 - delta."""
    v = self.theta_raw.value[l]
    one = 1.0 - self._delta
    if getattr(self, "_cap_mode", "normalize") == "project":
      S = jnp.sum(jnp.abs(v))
      over = S > one * (1.0 + 1e-9)
      S_safe = jnp.where(over, S, one)
      w = jnp.where(over, v * (one / S_safe), v)
      return w / self.kappa.value
    S = jnp.sum(jnp.abs(v) * self.kappa.value)
    return v * one / (one + S)

  @property
  def cap_mode(self) -> str:
    return getattr(self, "_cap_mode", "normalize")

  def cap_usage(self) -> list[float]:
    """Per layer, sum_s |theta_s| kappa_s / (1 - delta): 1 means the cap is active."""
    kap = np.asarray(self.kappa.value)
    one = 1.0 - self._delta
    out = []
    for l in range(self.n_layers):
      th = np.asarray(self.layer_theta(l))
      out.append(float(np.sum(np.abs(th) * kap) / one))
    return out

  def project_raw(self, v) -> tuple[np.ndarray, list[float]]:
    """Project budget coordinates w (n_layers, n_star) onto sum_s |w_s| <= 1-delta, per layer.

    Returns the projected array and the per-layer multipliers (0 where w is inside).
    Only meaningful for cap_mode="project".
    """
    v = np.asarray(v, dtype=np.float64)
    ones = np.ones(v.shape[-1])
    out = np.empty_like(v)
    lams = []
    for l in range(v.shape[0]):
      out[l], lam = project_weighted_l1_ball(v[l], ones, 1.0 - self._delta)
      lams.append(lam)
    return out, lams

  def theta_to_raw(self, theta) -> np.ndarray:
    """Raw coefficients that give the certified coefficients theta (n_layers, n_star)."""
    theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    kap = np.asarray(self.kappa.value)
    if self.cap_mode == "project":
      return theta * kap
    one = 1.0 - self._delta
    S_theta = np.sum(np.abs(theta) * kap, axis=-1, keepdims=True)
    if np.any(S_theta >= one):
      raise ValueError("theta is outside the certified cap")
    return theta * (one + S_theta * one / (one - S_theta)) / one

  def _layer_dist_grad(self, l, xi: Array) -> tuple[Array, Array]:
    """(d, grad_dist) of layer l at one point — closed form in the stars."""
    a = self.layer_theta(l) @ self.V_pos.value
    N = self.N_pos.value
    B = self.B_raise.value
    phase = jnp.exp(1j * (N @ xi))
    ap = a * phase
    grad = -2.0 * jnp.imag(ap @ N)
    hess = -2.0 * _hess_from_phase(ap, N)
    return grad @ B, B.T @ hess

  def _forward_and_logdet_point(self, xi: Array) -> tuple[Array, Array]:
    x = xi
    ld = 0.0
    eye = jnp.eye(self.event_dim)
    for l in range(self.n_layers):
      d, gd = self._layer_dist_grad(l, x)
      ld = ld + jnp.log(jnp.abs(jnp.linalg.det(eye + gd)))
      x = x + d
    return x, ld

  def _chunked_forward_logdet(self, flat: Array, chunk: int) -> tuple[Array, Array]:
    """vmap the per-point map in fixed-size chunks, scanning over them.

    The per-point work materializes a (batch, n_pos) complex128 phase array. Over a whole fine grid
    that is enormous: at a 128^3 grid with 427 stars in the positive half it is 13.34 GiB in one
    allocation. Chunking bounds it at
    (chunk, n_pos). lax.map scans rather than unrolling, so a small chunk costs time and not compile
    size, and the result is identical to the unchunked path.
    """
    n = flat.shape[0]
    n_chunks = -(-n // chunk)
    pad = n_chunks * chunk - n
    if pad:
      flat = jnp.concatenate([flat, jnp.zeros((pad, flat.shape[-1]), flat.dtype)], axis=0)
    blocks = flat.reshape(n_chunks, chunk, flat.shape[-1])
    y_b, ld_b = jax.lax.map(jax.vmap(self._forward_and_logdet_point), blocks)
    return y_b.reshape(-1, flat.shape[-1])[:n], ld_b.reshape(-1)[:n]

  def forward_and_logdet(self, xi: Array) -> tuple[Array, Array]:
    xi = jnp.asarray(xi)
    if xi.ndim == 1:
      y, ld = self._forward_and_logdet_point(xi)
    else:
      batch_shape = xi.shape[: -1]
      flat = xi.reshape(-1, self.event_dim)
      _env = os.environ.get("FDPW_FLOW_GRID_CHUNK")
      if _env is not None and _env.strip() != "":
        chunk = int(_env or 0)
      else:
        _n_pos = int(self.N_pos.value.shape[0]) * int(self.n_layers)
        chunk = int(max(512, min(32768, (4 * 2**30) // max(1, _n_pos * 256))))
      if 0 < chunk < flat.shape[0]:
        y_flat, ld_flat = self._chunked_forward_logdet(flat, chunk)
      else:
        y_flat, ld_flat = jax.vmap(self._forward_and_logdet_point)(flat)
      y = y_flat.reshape(xi.shape)
      ld = ld_flat.reshape(batch_shape)
    y, ld_affine = self.affine_transform.forward(y)
    return y, ld + ld_affine

  def forward(self, xi: Array) -> Array:
    return self.forward_and_logdet(xi)[0]

  def forward_logdet(self, xi: Array) -> Array:
    return self.forward_and_logdet(xi)[1]

  def inverse(self, y: Array) -> Array:
    """Layerwise Newton inversion (post-analysis only)."""
    y = jnp.asarray(y)
    y_lat, _ = self.affine_transform.inverse(y)
    eye = jnp.eye(self.event_dim)
    x = y_lat
    for l in range(self.n_layers - 1, -1, -1):
      target = x
      x_l = target
      for _ in range(12):
        if x_l.ndim == 1:
          d, gd = self._layer_dist_grad(l, x_l)
          x_l = x_l - jnp.linalg.solve(eye + gd, x_l + d - target)
        else:
          flat = x_l.reshape(-1, self.event_dim)
          d_f, gd_f = jax.vmap(lambda p: self._layer_dist_grad(l, p))(flat)
          f = flat + d_f - target.reshape(-1, self.event_dim)
          x_l = (flat - jnp.linalg.solve(gd_f + eye, f[..., None]).squeeze(-1)).reshape(x_l.shape)
      x = x_l
    return x

  def inverse_and_logdet(self, y: Array) -> tuple[Array, Array]:
    xi = self.inverse(y)
    return xi, -self.forward_logdet(xi)

  def _self_validate(self, A_np, ops_W, ops_tau):
    rng = np.random.default_rng(0)
    saved = np.asarray(self.theta_raw.value)
    try:
      self.theta_raw.value = jnp.asarray(
        0.5 * rng.standard_normal((self.n_layers, self.n_star))
      )
      Ainv = jnp.asarray(np.linalg.inv(A_np))
      u = jnp.asarray(rng.uniform(size=(16, 3)))
      xi_of_u = lambda uu: 2.0 * jnp.pi * (uu - jnp.round(uu))
      g_u = self.forward(xi_of_u(u)) @ Ainv
      max_res = 0.0
      for o in range(ops_W.shape[0]):
        W = jnp.asarray(ops_W[o]); tau = jnp.asarray(ops_tau[o])
        uS = (u @ W + tau) % 1.0
        res = self.forward(xi_of_u(uS)) @ Ainv - (g_u @ W + tau)
        res = res - jnp.round(res)
        max_res = max(max_res, float(jnp.max(jnp.abs(res))))
      if max_res > 1e-9:
        raise ValueError(f"deep IP equivariance FAILED: {max_res:.3e}")
      for l in range(self.n_layers):
        S = float(jnp.sum(jnp.abs(self.layer_theta(l)) * self.kappa.value))
        if S >= 1.0:
          raise ValueError(f"layer {l} cap violated: {S:.4f} >= 1")
      xi_t = xi_of_u(u[:4])
      J_ad = jax.vmap(jax.jacfwd(self.forward))(xi_t)
      err = float(jnp.max(jnp.abs(
        jnp.log(jnp.abs(jnp.linalg.det(J_ad))) - self.forward_logdet(xi_t)
      )))
      if err > 1e-9:
        raise ValueError(f"deep IP logdet FAILED: {err:.3e}")
    finally:
      self.theta_raw.value = jnp.asarray(saved)


class LayeredPotentialFlow(DeepInvariantPotentialFlow):
  """A composition of n_layers uncapped invariant-potential layers.

  Each layer is xi -> xi + B grad phi_l(xi) with phi_l = sum_s coeffs_real[l, s] f_s(xi) on one
  star basis, as in InvariantPotentialFlow; the affine cell map follows the last layer. Without
  the a-priori curvature cap of DeepInvariantPotentialFlow, admissibility is enforced during
  training by fdpw.fold_guard (sigma_min of the composition) and proven afterwards. All
  coefficients zero is the identity. At that point the layers have equal gradients, so an
  optimizer started there keeps them equal: start from a trained map with zero layers appended
  (from_one_layer).
  """

  def __init__(self, event_shape, cell_vectors, atom_positions, atom_charges, ecut_flow,
               n_layers: int = 2, trainable: bool = True, ops=None, basis_from=None):
    if basis_from is None:
      super().__init__(event_shape, cell_vectors, atom_positions, atom_charges, ecut_flow,
                       n_layers=n_layers, trainable=False, ops=ops, validate=False)
      del self.theta_raw, self.kappa, self._delta, self._cap_mode
    else:
      flow = basis_from
      self.event_shape, self.event_dim = flow.event_shape, flow.event_dim
      self.base_range = flow.base_range
      self.enable_periodic_wrapping = False
      self.n_layers, self.n_star, self._n_ops = int(n_layers), int(flow.n_star), int(flow._n_ops)
      self.n_params = self.n_layers * self.n_star
      self.cell_vectors = flow.cell_vectors
      for name in ("N_pos", "V_pos", "G_flow", "B_raise"):
        setattr(self, name, nnx.Variable(jnp.asarray(getattr(flow, name).value)))
      self.affine_transform = AffineTransform(self.cell_vectors / (2.0 * jnp.pi), trainable=False)
    c0 = jnp.zeros((self.n_layers, self.n_star), dtype=jnp.float64)
    self.trainable = trainable
    self.coeffs_real = nnx.Param(c0) if trainable else nnx.Variable(c0)

  def layer_theta(self, l) -> Array:
    return self.coeffs_real.value[l]

  @classmethod
  def from_one_layer(cls, flow, n_layers: int = 2, position: int = 0):
    """The map of a trained one-layer InvariantPotentialFlow with n_layers - 1 zero layers."""
    if type(flow).__name__ != "InvariantPotentialFlow" or flow._theta_max is not None or (
        int(getattr(flow, "_hidden", 0) or 0)):
      raise ValueError("from_one_layer needs an uncapped InvariantPotentialFlow without an MLP head")
    if not 0 <= position < n_layers:
      raise ValueError(f"position must be in [0, {n_layers}), got {position}")
    new = cls(flow.event_shape, flow.cell_vectors, None, None, 0.0, n_layers=n_layers, basis_from=flow)
    new.coeffs_real.value = new.coeffs_real.value.at[position].set(jnp.asarray(flow.coeffs_real.value))
    return new

  @classmethod
  def append_zero_layers(cls, flow, n_layers: int):
    """The map of a trained LayeredPotentialFlow with zero layers appended after its last, up to n_layers."""
    if type(flow).__name__ != "LayeredPotentialFlow":
      raise ValueError("append_zero_layers needs a LayeredPotentialFlow")
    if n_layers <= flow.n_layers:
      raise ValueError(f"the map has {flow.n_layers} layers already, got n_layers = {n_layers}")
    new = cls(flow.event_shape, flow.cell_vectors, None, None, 0.0, n_layers=n_layers, basis_from=flow)
    new.coeffs_real.value = new.coeffs_real.value.at[:flow.n_layers].set(jnp.asarray(flow.coeffs_real.value))
    return new


def widen_one_layer(flow, crystal: str, ecut: float):
  """The map of a trained uncapped InvariantPotentialFlow on the larger star basis of ``ecut``.

  The new stars start at zero, so the map is unchanged: the width counterpart of
  LayeredPotentialFlow.from_one_layer.
  """
  from fdpw.crystal import make_crystal

  if type(flow).__name__ != "InvariantPotentialFlow" or flow._theta_max is not None or (
      int(getattr(flow, "_hidden", 0) or 0)):
    raise ValueError("widen_one_layer needs an uncapped InvariantPotentialFlow without an MLP head")
  c = make_crystal(crystal, None, 0)
  if np.abs(np.asarray(c.cell_vectors) - np.asarray(flow.cell_vectors)).max() > 1e-9:
    raise ValueError("the crystal's cell is not the cell of the map")
  new = InvariantPotentialFlow(
    event_shape=(3,), cell_vectors=jnp.asarray(c.cell_vectors), atom_positions=jnp.asarray(c.positions),
    atom_charges=jnp.asarray(c.charges), ecut_flow=float(ecut), trainable=True, ops="layout")
  a_old = np.asarray(flow.coeffs_real.value) @ np.asarray(flow.V_pos.value)
  a_of = {}
  for n, a in zip(np.rint(np.asarray(flow.N_pos.value)).astype(int), a_old):
    a_of[tuple(n)], a_of[tuple(-n)] = a, np.conj(a)
  N_new = [tuple(n) for n in np.rint(np.asarray(new.N_pos.value)).astype(int)]
  if not {k for k, a in a_of.items() if abs(a) > 0} <= set(N_new) | {tuple(-x for x in n) for n in N_new}:
    raise ValueError(f"cutoff {ecut} drops reciprocal vectors of the map")
  a_new = np.array([a_of.get(n, 0.0) for n in N_new], dtype=np.complex128)
  V = np.asarray(new.V_pos.value).T
  theta = np.linalg.lstsq(np.concatenate([V.real, V.imag]), np.concatenate([a_new.real, a_new.imag]), rcond=None)[0]
  if np.abs(V @ theta - a_new).max() > 1e-12:
    raise ValueError("the map is not in the span of the larger star basis")
  new.coeffs_real.value = jnp.asarray(theta)
  return new
