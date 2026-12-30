"""The exact point-nucleus V_ext of the projected quadrature (fdpw.vext_nucleus = point).

Why. The projected quadrature (fdpw.vext_recipe.project_vext) samples a
Gaussian-nucleus Coulomb series cut to the sphere |G| < f G_b. An uncapped map compresses the
cores until its smallest stretch lambda_min is about 1/f (f = 4: 0.274 for diamond, Si and MgO at
every N; f = 6 / 8 / 12: 0.208 / 0.178 / 0.156 for diamond at N = 20): the map sees a nucleus
smeared over h / f and gains nothing by resolving it further, and the point-nucleus energy it
gives away is large (silicon 2x2x2, N = 24: Delta_nuc = 17.2 Ha at f = 4; training at f = 8 lands
27.8 Ha lower). A wider sphere does not scale: the mapped samples need M_V of about
(1 + sigma_max f / 2) N points per axis, and f = 12 at N = 48 / 64 does not fit a 40 GB card.

What. The xi-density S = rho J = sum f |u|^2 is band-limited in xi (the density band
|n_i| <= N_i - 1), and
    E_ext = int_cell S(xi) V(r(xi)) dxi,    V(r) = -sum_a Z_a phi(r - c_a),
phi the periodic Coulomb potential with its G = 0 term removed and c_a = -R_a the field centres
(the -tau convention of fdpw.potential). V is evaluated at any point by the Ewald split of width
rc,
    V(r) = V_lr(r) - sum_a Z_a sum_L erfc(|r - c_a - L| / rc) / |r - c_a - L| + pi rc^2 sum_a Z_a / Omega,
V_lr the series of fdpw.potential.make_vext_fourier_with_analytic_grad at bandwidth rc (its
f-sphere truncation costs exp(-(f G_b rc)^2 / 4), 7e-18 at f = 4 and rc = h); the constant keeps
the cell mean of V at zero, as for the series (the mean of the erfc term is pi rc^2 Z / Omega).
The singular part is integrated with a partition of unity in the identity coordinates
x = (xi / 2 pi) @ A^T (equal to xi @ A / 2 pi for a symmetric lattice matrix):
    chi_a(x) = chi(|x - c_a|), exactly 1 for s <= b1 and exactly 0 for s >= b2, C-infinity,
    E_ext = int S V (1 - sum_a chi_a) dxi  +  sum_a int S V chi_a dxi.
FAR term: V(r(xi)) (1 - sum_a chi_a) is smooth (the singularity sits inside the region where
1 - chi vanishes identically) and is sampled on the uniform M_V grid of project_vext, exactly as
the series is. NEAR term: around each centre, a polar quadrature in x (Gauss-Legendre in s on
[0, b1], tanh-sinh on [b1, b2] where the edge of chi lives, Gauss-Legendre in cos(theta), uniform
phi); the s^2 of the volume element cancels the 1/s of the Coulomb kernel, and the map, which
fixes the field centres (the equivariant maps fix every site of their group), is smooth along
each ray, so the integrand is smooth on the polar grid. Its xi Fourier coefficients on the
density band,
    c_n = (1 / Omega) sum_q w_q exp(-i n . xi_q) V(r(xi_q)) chi(s_q),
are one type-1 NUFFT and are added to the projected field with the convention of
vext_band_crop. The result is the projection of the POINT nucleus: no width, no sphere and no
Delta_nuc beyond the quadrature residuals, which the refinement
of the quadrature measures. The map gradient comes out of JAX: through the mapped points of both
grids, the analytic VJP of the long-range evaluator, the short-range kernel and the custom VJP
of the band transform (whose adjoint is one type-2 NUFFT at the polar points).

Choices (from a periodic unit charge, h = 1): b1 = 0.08 d_min and
b2 = 0.45 d_min, d_min the shortest distance between two field centres or a centre and its
image, with the step S(t) = psi(1 - t) / (psi(t) + psi(1 - t)), psi(u) = exp(-1/u): the far term
integrates to 2e-8 (5 points per h, M_V = 5N), 2e-9 (6) and 3e-11 (8) of a 32 Ha integral. The
centres must be fixed points of the map (fixed_point_residual) and the nuclei do not move: the
geometry optimizer is refused in this mode.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erfc as _jerfc

VEXT_NUCLEI = ("series", "point")

POINT_DEFAULTS = {
  "rc_h": 1.0,
  "b1_dmin": 0.08,
  "b1_h": 1.0,
  "b2_dmin": 0.45,
  "order_scale": 1.0,
  "canary_order_scale": 1.3,
}
POINT_PAD = 8192
SR_CUTOFF_RC = 6.0
LR_TRUNCATION_MIN = 11.4


@dataclasses.dataclass(frozen=True)
class PointNucleus:
  """Static data of the point-nucleus V_ext, built once per run (build_point_nucleus).

  centres  (na, 3) field centres c_a = -positions (bohr), charges (na,), A the lattice matrix
           (rows = lattice vectors; symmetric in the projected mode).
  rc, b1, b2  Ewald width and the inner / outer radius of chi (bohr).
  xi_q     (Q, 3) the xi of the polar points of every centre, wrapped to [-pi, pi) (a jax
           array; Q is padded to a multiple of POINT_PAD with copies of the first point at
           weight zero, so any chunk the map pass picks divides it).
  w_q      (Q,) their x-space weights (bohr^3) times chi(s_q) (jax array).
  images   (nL, 3) lattice translations of the short-range sum around the minimum image
           (just the zero vector when the minimum image is exact for every point within
           SR_CUTOFF_RC rc of a centre).
  """

  A: np.ndarray
  centres: np.ndarray
  charges: np.ndarray
  rc: float
  b1: float
  b2: float
  xi_q: np.ndarray
  w_q: np.ndarray
  images: np.ndarray
  info: dict

  @property
  def n_points(self) -> int:
    return int(self.w_q.shape[0])

  @property
  def const(self) -> float:
    """pi rc^2 sum_a Z_a / Omega: keeps the cell mean of V at zero."""
    vol = abs(float(np.linalg.det(self.A)))
    return math.pi * self.rc * self.rc * float(np.sum(self.charges)) / vol


def coarse_spacing(A, grid_shape_coarse) -> float:
  """h (bohr): the smallest spacing |a_i| / N_i of the coarse grid along a lattice vector."""
  A = np.asarray(A, dtype=np.float64)
  N = np.asarray([int(x) for x in np.broadcast_to(grid_shape_coarse, (A.shape[0],))], dtype=np.float64)
  return float(np.min(np.linalg.norm(A, axis=1) / N))


def min_image_safe_radius(A) -> float:
  """Distance below which rounding the fractional coordinates finds the NEAREST image.

  A displacement whose nearest image lies within D of zero has fractional coordinates of
  magnitude at most D |b_i| / (2 pi); rounding returns that image while they stay below 1/2,
  i.e. for D < pi / max_i |b_i| (b_i = 2 pi A^{-T} rows). 1 % margin.
  """
  B = 2.0 * np.pi * np.linalg.inv(np.asarray(A, dtype=np.float64)).T
  return 0.99 * math.pi / float(np.max(np.linalg.norm(B, axis=1)))


def centre_distance(A, centres) -> float:
  """d_min (bohr): the shortest distance between two field centres or a centre and an image."""
  A = np.asarray(A, dtype=np.float64)
  c = np.asarray(centres, dtype=np.float64)
  rng = np.arange(-2, 3)
  L = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3) @ A
  best = math.inf
  for a in range(c.shape[0]):
    for b in range(c.shape[0]):
      d = np.linalg.norm(c[a] - c[b] + L, axis=1)
      if a == b:
        d = d[np.linalg.norm(L, axis=1) > 1e-9]
      best = min(best, float(np.min(d)))
  return best


def x_of_xi(xi, A):
  """Identity coordinates x = (xi / 2 pi) @ A^T of xi points (the flows' column embedding)."""
  return xi @ (jnp.asarray(A).T / (2.0 * jnp.pi))


def xi_of_x(x, A):
  """Inverse of x_of_xi: xi = 2 pi x @ A^{-T}."""
  return 2.0 * jnp.pi * (x @ jnp.linalg.inv(jnp.asarray(A).T))


def _min_image(d, A):
  """d minus the lattice vector that rounding its fractional coordinates finds."""
  A = jnp.asarray(A)
  u = d @ jnp.linalg.inv(A)
  return d - jnp.round(u) @ A


def smooth_step(t, xp=jnp):
  """1 for t <= 0, 0 for t >= 1, psi(1 - t) / (psi(t) + psi(1 - t)) between, psi(u) = exp(-1/u).

  C-infinity with every derivative zero at both ends. xp is jnp (traced, differentiable: the
  double where keeps the masked branches finite) or np (building the polar weights).
  """
  tt = xp.clip(t, 0.0, 1.0)
  inside = (tt > 0.0) & (tt < 1.0)
  ts = xp.where(inside, tt, 0.5)
  a = xp.exp(-1.0 / ts)
  b = xp.exp(-1.0 / (1.0 - ts))
  return xp.where(tt <= 0.0, 1.0, xp.where(tt >= 1.0, 0.0, b / (a + b)))


def chi_radial(s, b1, b2, xp=jnp):
  """chi(s): 1 for s <= b1, 0 for s >= b2, smooth_step in between."""
  return smooth_step((s - b1) / (b2 - b1), xp=xp)


def tanh_sinh(a: float, b: float, step: float, half_count: int):
  """Tanh-sinh nodes and weights on [a, b]: x = tanh(pi/2 sinh(k step)), |k| <= half_count."""
  k = np.arange(-half_count, half_count + 1, dtype=np.float64) * step
  u = 0.5 * np.pi * np.sinh(k)
  x = np.tanh(u)
  w = 0.5 * np.pi * step * np.cosh(k) / np.cosh(u) ** 2
  keep = (np.abs(x) < 1.0) & (w > 0.0)
  x, w = x[keep], w[keep]
  return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def polar_orders(K: float, b1: float, b2: float, scale: float = 1.0) -> dict:
  """Orders of the polar rule for plane waves up to |k| = K on the ball of radius b2.

  inner: Gauss-Legendre points on [0, b1] (chi = 1, analytic integrand along each ray);
  edge:  tanh-sinh on [b1, b2] (chi's edge has every derivative vanishing at both ends, which
         tanh-sinh integrates at its exponential rate), step min(0.08, 2 / (K (b2 - b1))) and
         |k step| <= 3.2. smooth_step's poles solve (2t - 1) / (t (1 - t)) = i pi (2m + 1); the
         nearest are at t = (pi +- 2.423) / (2 pi) +- i / pi (0.114 +- 0.318 i, 0.886 +- 0.318 i),
         and further poles near t ~ i / p and 1 + i / p (p = (2m + 1) pi) pile up at both ends,
         approaching the real axis after the tanh-sinh map (height about pi / (2 ln p)). So the
         step has no exact pole-distance bound; the small residues of those poles keep the
         actual error small. step = 0.08 is set by measurement:
         test_polar_weights_integrate_the_chi_ball (chi volume against chi_volume_exact, rel
         1e-12) and by orders larger by the factor 1.5 (1e-11 to 3e-10 Ha);
  mu:    Gauss-Legendre points in cos(theta), exact to degree 2 n_mu - 1 >= K b2 + 23;
  phi:   2 n_mu uniform points.
  """
  scale = float(scale)
  n_inner = int(math.ceil(scale * (0.6 * K * b1 + 12.0)))
  step = min(0.08, 2.0 / max(K * (b2 - b1), 1e-12)) / scale
  half = int(math.ceil(3.2 / step))
  n_mu = int(math.ceil(scale * (0.5 * K * b2 + 12.0)))
  return {"n_inner": n_inner, "edge_step": step, "edge_half_count": half,
          "n_edge": 2 * half + 1, "n_mu": n_mu, "n_phi": 2 * n_mu}


def polar_grid(b1: float, b2: float, orders: dict):
  """Unit-ball polar rule: (s (n_s,), ws (n_s,), omega (n_ang, 3), wo (n_ang,)), x = c + s omega.

  ws holds the radial weight times s^2 times chi(s); wo the solid-angle weights (sum 4 pi).
  """
  s_in, w_in = np.polynomial.legendre.leggauss(int(orders["n_inner"]))
  s_in = 0.5 * b1 * (s_in + 1.0)
  w_in = 0.5 * b1 * w_in
  s_ed, w_ed = tanh_sinh(b1, b2, float(orders["edge_step"]), int(orders["edge_half_count"]))
  s = np.concatenate([s_in, s_ed])
  ws = np.concatenate([w_in, w_ed]) * s * s * np.asarray(chi_radial(s, b1, b2, xp=np), dtype=np.float64)
  keep = ws > 0.0
  s, ws = s[keep], ws[keep]
  mu, wmu = np.polynomial.legendre.leggauss(int(orders["n_mu"]))
  n_phi = int(orders["n_phi"])
  phi = (np.arange(n_phi) + 0.5) * (2.0 * np.pi / n_phi)
  st = np.sqrt(1.0 - mu * mu)
  omega = np.stack(
    [st[:, None] * np.cos(phi)[None, :], st[:, None] * np.sin(phi)[None, :],
     np.broadcast_to(mu[:, None], (mu.shape[0], n_phi))], axis=-1,
  ).reshape(-1, 3)
  wo = np.broadcast_to((wmu * (2.0 * np.pi / n_phi))[:, None], (mu.shape[0], n_phi)).reshape(-1)
  return s, ws, omega, np.asarray(wo, dtype=np.float64)


def build_point_nucleus(
  A, positions, charges, grid_shape_coarse, *, gbox_factor: float, G_b: float,
  rc_h: float = POINT_DEFAULTS["rc_h"], b1_dmin: float = POINT_DEFAULTS["b1_dmin"],
  b1_h: float = POINT_DEFAULTS["b1_h"], b2_dmin: float = POINT_DEFAULTS["b2_dmin"],
  order_scale: float = POINT_DEFAULTS["order_scale"], device: bool = True,
) -> PointNucleus:
  """The static point-nucleus data for a cell, its nuclei and the coarse grid.

  rc = rc_h h; b1 = max(b1_dmin d_min, b1_h h), b2 = b2_dmin d_min (centre_distance). The far
  term's factor 1 - chi is C-infinity but not analytic at s = b1 and s = b2 (psi = exp(-1/u) is
  flat there, Gevrey class 2), so the far term's alias error beyond the M_V alias distance
  (12 G_b at 5N, G_b about pi / h) falls asymptotically like exp(-sqrt(2 k_alias (b2 - b1))):
  it is set by the edge width L = b2 - b1, not by b1. Raising b1 shrinks L and makes the far
  term worse. If tighter far-term convergence is ever needed, widen L: lower b1 (both b1_h and
  b1_dmin, since b1 is the max of the two; on diamond N = 24 the d_min term already sets b1),
  or raise b2_dmin up to the minimum-image limit; raising M_V also works. The M_V ladder (ratio
  about e^-3 per rung at 5N -> 7N) remains the estimator. The polar rule follows from
  K = 2 G_b (the Cartesian radius of the density band: orbital products hold |G| < 2 G_b) and
  b2 (polar_orders). Raises when the long-range sphere is not converged at rc
  (f G_b rc < LR_TRUNCATION_MIN), when b2 does not leave the minimum image exact for chi, when
  b1 >= b2, or when the short-range cutoff SR_CUTOFF_RC rc reaches 3 pi / max|b_i| (beyond it
  the 27-image ring around the rounded minimum image misses images inside the erfc cutoff).
  """
  A = np.asarray(A, dtype=np.float64)
  centres = -np.asarray(positions, dtype=np.float64).reshape(-1, 3)
  charges = np.asarray(charges, dtype=np.float64).reshape(-1)
  h = coarse_spacing(A, grid_shape_coarse)
  rc = float(rc_h) * h
  x_lr = float(gbox_factor) * float(G_b) * rc
  if x_lr < LR_TRUNCATION_MIN:
    raise ValueError(
      f"fdpw.vext_nucleus=point: the long-range sphere is not converged at rc = {rc:.4f} bohr "
      f"({rc_h:g} h): f G_b rc = {x_lr:.3f} < {LR_TRUNCATION_MIN} (exp(-x^2/4) > 1e-14). Raise "
      "fdpw.vext_point.rc_h or fdpw.vext_gbox_factor."
    )
  d_min = centre_distance(A, centres)
  b1 = max(float(b1_dmin) * d_min, float(b1_h) * h)
  b2 = float(b2_dmin) * d_min
  if not 0.0 < b1 < b2:
    raise ValueError(f"fdpw.vext_point: need 0 < b1 < b2, got b1 = {b1:.4f}, b2 = {b2:.4f} bohr")
  safe = min_image_safe_radius(A)
  if b2 >= safe:
    raise ValueError(
      f"fdpw.vext_point: b2 = {b2:.4f} bohr reaches the minimum-image radius {safe:.4f} bohr of "
      "this cell; lower fdpw.vext_point.b2_dmin"
    )
  if SR_CUTOFF_RC * rc < safe:
    images = np.zeros((1, 3))
  else:
    ring_limit = 3.0 * safe
    if SR_CUTOFF_RC * rc >= ring_limit:
      raise ValueError(
        f"fdpw.vext_point: the cell is too small for the short-range image ring at rc = "
        f"{rc:.4f} bohr: cutoff {SR_CUTOFF_RC:g} rc = {SR_CUTOFF_RC * rc:.4f} bohr reaches "
        f"{ring_limit:.4f} bohr (0.99 x 3 pi / max|b_i|); lower fdpw.vext_point.rc_h or raise N"
      )
    rng = np.arange(-1, 2)
    images = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3) @ A
  K = 2.0 * float(G_b)
  orders = polar_orders(K, b1, b2, order_scale)
  s, ws, omega, wo = polar_grid(b1, b2, orders)
  x_unit = (s[:, None, None] * omega[None, :, :]).reshape(-1, 3)
  w_unit = (ws[:, None] * wo[None, :]).reshape(-1)
  x_q = np.concatenate([c[None, :] + x_unit for c in centres], axis=0)
  w_q = np.tile(w_unit, centres.shape[0])
  n_real = int(w_q.shape[0])
  n_pad = (-n_real) % POINT_PAD
  if n_pad:
    x_q = np.concatenate([x_q, np.broadcast_to(x_q[:1], (n_pad, 3))], axis=0)
    w_q = np.concatenate([w_q, np.zeros(n_pad)])
  xi_q = np.mod(2.0 * np.pi * (x_q @ np.linalg.inv(A.T)) + np.pi, 2.0 * np.pi) - np.pi
  put = jnp.asarray if device else np.asarray
  info = {
    "rc": rc, "rc_h": float(rc_h), "h": h, "b1": b1, "b2": b2, "d_min": d_min,
    "b1_dmin": float(b1_dmin), "b1_h": float(b1_h), "b2_dmin": float(b2_dmin), "K": K,
    "G_b": float(G_b),
    "lr_truncation_x": x_lr, "orders": orders, "order_scale": float(order_scale),
    "n_radial": int(s.shape[0]), "n_angular": int(omega.shape[0]),
    "points_per_centre": int(w_unit.shape[0]), "n_points": n_real,
    "n_points_padded": int(w_q.shape[0]),
    "n_images": int(images.shape[0]), "min_image_safe_radius": safe,
    "chi_volume": float(np.sum(w_unit)),
  }
  return PointNucleus(A=A, centres=centres, charges=charges, rc=rc, b1=b1, b2=b2, xi_q=put(xi_q),
                      w_q=put(w_q), images=images, info=info)


def chi_volume_exact(b1: float, b2: float, step: float = 0.004) -> float:
  """4 pi int_0^b2 s^2 chi(s) ds with a fine tanh-sinh rule on [b1, b2] (tests, provenance).

  Gauss-Legendre converges only like exp(-c sqrt(n)) on chi's edge (every derivative vanishes
  at both ends), about 1e-9 relative at 4000 points; tanh-sinh at this step is exact to round-off.
  """
  s, w = tanh_sinh(b1, b2, step, int(math.ceil(3.6 / step)))
  inner = 4.0 * math.pi * b1 ** 3 / 3.0
  return inner + 4.0 * math.pi * float(np.sum(w * s * s * chi_radial(s, b1, b2, xp=np)))


def short_range(r_flat, pn: PointNucleus, *, keep=None):
  """-sum_a Z_a sum_L erfc(d / rc) / d at the points r_flat (P, 3), d = |r - c_a - L|.

  The minimum image of r - c_a, plus pn.images around it when the minimum image is not exact
  within SR_CUTOFF_RC rc (small cells). keep (P,) bool, when given, marks the points where the
  value is used: elsewhere a safe distance is substituted, so neither the value nor its
  gradient becomes inf or nan at a centre.
  """
  A = jnp.asarray(pn.A)
  out = jnp.zeros(r_flat.shape[:-1], dtype=r_flat.dtype)
  images = jnp.asarray(pn.images)
  for a in range(pn.centres.shape[0]):
    d0 = _min_image(r_flat - jnp.asarray(pn.centres[a]), A)
    dv = d0[..., None, :] - images
    d2 = jnp.sum(dv * dv, axis=-1)
    ok = d2 > 1e-24
    if keep is not None:
      ok = ok & keep[..., None]
    ds = jnp.sqrt(jnp.where(ok, d2, 1.0))
    term = jnp.where(ok & (ds < SR_CUTOFF_RC * pn.rc), _jerfc(ds / pn.rc) / ds, 0.0)
    out = out - float(pn.charges[a]) * jnp.sum(term, axis=-1)
  return out


def far_weight(x_flat, pn: PointNucleus):
  """1 - sum_a chi_a(x) at identity coordinates x_flat (P, 3); exactly 0 near every centre."""
  A = jnp.asarray(pn.A)
  w = jnp.ones(x_flat.shape[:-1], dtype=x_flat.dtype)
  for a in range(pn.centres.shape[0]):
    d = _min_image(x_flat - jnp.asarray(pn.centres[a]), A)
    s = jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-300)
    w = w - chi_radial(s, pn.b1, pn.b2)
  return w


def point_potential(r_flat, pn: PointNucleus, lr_eval, positions, *, keep=None):
  """V(r) of the point nuclei at r_flat: V_lr + short range + const (see the module docstring).

  lr_eval(r_flat, positions) is make_vext_fourier_with_analytic_grad built at bandwidth pn.rc.
  """
  return lr_eval(r_flat, positions) + short_range(r_flat, pn, keep=keep) + pn.const


def far_short_range(r_flat, xi_flat, pn: PointNucleus, chunk: int):
  """(1 - sum chi, short range) at the M_V points, in rematerialised chunks of `chunk` points.

  The far term needs both at every one of the M_V^3 points (32.8M at N = 64, M_V = 5N), where
  whole-array temporaries of the minimum-image displacements would cost GBs per centre; the
  long-range part stays one NUFFT over all points (project_vext). Returns (w (P,), sr (P,)),
  sr evaluated with safe distances where w = 0.
  """
  from fdpw.laplace_beltrami import _n_chunks

  A = jnp.asarray(pn.A)

  def _block(rb, xib):
    w = far_weight(x_of_xi(xib, A), pn)
    keep = jnp.abs(w) > 0.0
    return w, short_range(rb, pn, keep=keep)

  n = int(r_flat.shape[0])
  k = _n_chunks(n, int(chunk))
  if k == 1:
    return _block(r_flat, xi_flat)
  rb = r_flat.reshape((k, n // k, 3))
  xb = xi_flat.reshape((k, n // k, 3))
  w, sr = jax.lax.map(jax.checkpoint(lambda t: _block(t[0], t[1])), (rb, xb))
  return w.reshape(n), sr.reshape(n)


def make_band_transform(xi_q, grid_shape_coarse, fine_shape, *, nufft_eps: float | None = None):
  """a (Q,) real -> W (fine_shape) real, W(xi_j) = sum_{|n_i| <= N_i - 1} c_n e^{i n . xi_j},
  c_n = sum_q a_q e^{-i n . xi_q}: the near term's coefficients on the density band.

  The placement follows vext_band_crop (coefficient c_n at frequency n of the zero-first fine
  grid, every other entry zero, Nyquist planes included). Linear in a, with a custom VJP
  W_bar -> a_bar_q = Re sum_n fftn(W_bar)_n e^{i n . xi_q} (one type-2 NUFFT at the polar points),
  so the NUFFT itself is never differentiated.
  """
  from fdpw.potential import _get_nufft_eps
  from fdpw.vext_recipe import _band_gather, _band_scatter

  coarse = tuple(int(x) for x in grid_shape_coarse)
  fine = tuple(int(x) for x in fine_shape)
  dim = len(coarse)
  modes = tuple(2 * n - 1 for n in coarse)
  xq = jnp.asarray(xi_q)
  eps = _get_nufft_eps(nufft_eps)
  scale = float(np.prod(fine))

  def _forward(a):
    from jax_finufft import nufft1

    c_zc = nufft1(modes, a.astype(jnp.complex128), xq[:, 0], xq[:, 1], xq[:, 2], eps=eps, iflag=-1)
    spec = jnp.fft.ifftshift(c_zc, axes=tuple(range(dim))) * scale
    for axis in range(dim):
      spec = _band_scatter(spec, axis, coarse[axis], fine[axis])
    return jnp.real(jnp.fft.ifftn(spec))

  @jax.custom_vjp
  def transform(a):
    return _forward(a)

  def fwd(a):
    return _forward(a), None

  def bwd(_, w_bar):
    from jax_finufft import nufft2

    spec = jnp.fft.fftn(jnp.reshape(w_bar, fine).astype(jnp.complex128))
    for axis in range(dim):
      spec = _band_gather(spec, axis, coarse[axis], fine[axis])
    f_zc = jnp.fft.fftshift(spec, axes=tuple(range(dim)))
    a_bar = jnp.real(nufft2(f_zc, xq[:, 0], xq[:, 1], xq[:, 2], eps=eps, iflag=1))
    return (a_bar,)

  transform.defvjp(fwd, bwd)
  return transform


def polar_orbits(pn: PointNucleus, ops_W, ops_tau, *, tol: float = 1e-9):
  """fdpw.symmetry_grid.PointOrbits of the polar points, or None when no op but the identity
  maps the rule onto itself (polar_images)."""
  from fdpw.symmetry_grid import _pad_orbits

  image = polar_images(pn, ops_W, ops_tau, tol=tol)
  if image is None:
    return None
  best, op, kept = image
  return _pad_orbits(best, op, np.asarray(ops_W, dtype=np.float64)[kept], 1024)


def polar_images(pn: PointNucleus, ops_W, ops_tau, *, tol: float = 1e-9):
  """(the smallest image of every polar point under the ops that keep the rule, the op that gives it as
  an index into the third entry, those ops), or None when only the identity keeps the rule.

  Only the ops that permute the polar points of all centres are used: the product rule (Gauss in
  cos theta, uniform in phi with n_phi a multiple of 4) is invariant under the point-group ops
  that keep its z axis, 8 of the 24 at a zincblende site, and an op may exchange the centres.
  Those ops form a group (the stabiliser of the point set). The radial nodes are common to all
  centres, so an op acts on the pair (centre, direction) alone.
  """
  A = np.asarray(pn.A, dtype=np.float64)
  Ai = np.linalg.inv(A)
  c = np.asarray(pn.centres, dtype=np.float64)
  na, n_ang, n_rad = c.shape[0], int(pn.info["n_angular"]), int(pn.info["n_radial"])
  n_real = na * n_rad * n_ang
  if n_real != int(pn.info["n_points"]):
    raise ValueError("polar_orbits: the point count does not match centres x radial x angular")
  _, _, omega, wo = polar_grid(pn.b1, pn.b2, pn.info["orders"])
  charges = np.asarray(pn.charges, dtype=np.float64)
  uc = c @ Ai
  W_all = np.asarray(ops_W, dtype=np.float64)
  tau_all = np.asarray(ops_tau, dtype=np.float64)
  kept, maps = [], []
  heights = np.sort(omega[:, 2])
  probe = np.array([0.3178, 0.5561, 0.7682])
  order = np.argsort(omega @ probe)
  sorted_p = (omega @ probe)[order]
  for g in range(W_all.shape[0]):
    O = Ai @ W_all[g] @ A
    turned = omega @ O
    if np.max(np.abs(np.sort(turned[:, 2]) - heights)) > tol:
      continue
    at = np.searchsorted(sorted_p, turned @ probe)
    near = order[np.clip(at[:, None] + np.arange(-2, 3), 0, n_ang - 1)]
    ang = near[np.arange(n_ang), np.argmin(np.max(np.abs(omega[near] - turned[:, None]), axis=2), axis=1)]
    if np.max(np.abs(turned - omega[ang])) > tol:
      ang = np.argmax(turned @ omega.T, axis=1)
    if (np.max(np.abs(turned - omega[ang])) > tol or np.unique(ang).size != n_ang
        or np.max(np.abs(wo[ang] - wo)) > tol):
      continue
    d = (uc @ W_all[g] + tau_all[g])[:, None, :] - uc[None, :, :]
    miss = np.max(np.abs(d - np.rint(d)), axis=-1)
    cen = np.argmin(miss, axis=1)
    if (np.max(np.min(miss, axis=1)) > 1e-6 or np.unique(cen).size != na
        or np.any(charges[cen] != charges)):
      continue
    kept.append(g)
    maps.append((cen, ang))
  if len(kept) < 2:
    return None
  s_idx = np.arange(n_rad)
  best = best_op = None
  for k, (cen, ang) in enumerate(maps):
    j = ((cen[:, None, None] * n_rad + s_idx[None, :, None]) * n_ang + ang[None, None, :]).reshape(-1)
    if best is None:
      best, best_op = j, np.full(j.shape, k, dtype=np.int32)
      continue
    less = j < best
    best = np.where(less, j, best)
    best_op = np.where(less, np.int32(k), best_op)
  n_all = int(pn.n_points)
  if n_all > n_real:
    best = np.concatenate([best, np.full(n_all - n_real, best[0], dtype=best.dtype)])
    best_op = np.concatenate([best_op, np.full(n_all - n_real, best_op[0], dtype=best_op.dtype)])
  return best, best_op, kept


def near_field(r_fn, pn: PointNucleus, lr_eval, positions, grid_shape_coarse, fine_shape, *,
               chunk: int, nufft_eps: float | None = None, orbits=None, direct: bool = False):
  """The near term on the density grid fine_shape: the band of sum_a V chi_a (module docstring).

  orbits (polar_orbits): the potential is evaluated at the representatives only and copied to
  their images; the band transform still sums every polar point. direct: that transform by
  fdpw.direct_series instead of a NUFFT."""
  from fdpw.grids import post_proc_r_grid
  from fdpw.laplace_beltrami import _grid_map

  xq = pn.xi_q if orbits is None else jnp.asarray(pn.xi_q)[jnp.asarray(orbits.rep)]
  r_q = _grid_map(r_fn, xq, int(chunk))
  r_q = post_proc_r_grid(jnp.asarray(pn.A), r_q, mode="lattice")
  v_q = point_potential(r_q, pn, lr_eval, positions)
  if orbits is not None:
    v_q = orbits.expand(v_q)
  vol = abs(float(np.linalg.det(pn.A)))
  a = v_q * (pn.w_q / vol)
  if direct:
    from fdpw.direct_series import make_band_transform_direct

    return make_band_transform_direct(pn.xi_q, grid_shape_coarse, fine_shape)(a)
  return make_band_transform(pn.xi_q, grid_shape_coarse, fine_shape, nufft_eps=nufft_eps)(a)


def fixed_point_residual(r_fn, pn: PointNucleus) -> float:
  """max_a |r(xi_a) - c_a| modulo the lattice (bohr): the near term needs the map to fix c_a."""
  xi_a = xi_of_x(jnp.asarray(pn.centres), pn.A)
  r_a = jax.vmap(r_fn)(xi_a)
  d = _min_image(r_a - jnp.asarray(pn.centres), pn.A)
  return float(jnp.max(jnp.sqrt(jnp.sum(d * d, axis=-1))))


def point_settings_from_config(select, default_scale: float | None = None) -> dict:
  """fdpw.vext_point.* through select(path, default) (OmegaConf.select or a band task's _ham)."""
  out = {}
  for key, value in POINT_DEFAULTS.items():
    out[key] = float(select(f"fdpw.vext_point.{key}", value))
  if default_scale is not None:
    out["order_scale"] = float(default_scale)
  return out
