"""Training-time fold guard for coordinate maps without an a-priori invertibility bound.

Why this module exists. The capped class
(DeepInvariantPotentialFlow) is invertible by construction: its weighted-L1 cap keeps
every layer a contraction-perturbed identity. The cap is very loose, though: with the cap
fully used the one-layer diamond map only reaches sigma_min 0.70-0.76 and stops at
-74.2746 Ha (N = 20), while the UNCAPPED one-layer map at 6 Ha reaches -74.6738. The
uncapped map has no a-priori bound at all, and at high cutoffs (r = 1, about 86 Ha at
N = 20) it folds at the first Adam step; a folded basis can give an unphysically low
energy that keep_best would pick.

The existing diagnostics cannot see a fold: invpot_flow.py:554/560 return log|det J|, and
the sigma_min that _vq_sigma_range derives from g^-1 = (J^T J)^-1 is a singular value, so
a point with eigenvalues (-0.5, 0.8, 1.2) logs sigma_min 0.5. The guard therefore uses
the SIGNED Jacobian on the density grid the rebuild uses (same points, same
J0 = A / 2 pi), so its sigma_min equals the one the next rebuild logs:

  - every map: det L = det(J J0^-1) must stay above det_floor at every point;
  - one-layer gradient maps (L = I + B Hess phi): lambda_min of the symmetric
    S = B^-1/2 L B^1/2 must stay >= sigma_floor. On the torus det L > 0 everywhere is
    equivalent to lambda_min > 0 everywhere (S >= I at the minimum of phi and the
    eigenvalues are real and continuous), and on a grid the lambda test also catches a
    point with two negative eigenvalues, which the det sign misses;
  - every other class (deep stacks, Fourier/Hamann, ToriFlow): sigma_min >= sigma_floor.

This is a training-time admissibility test on a grid, not a proof; the a-posteriori
invertibility proof of a reported map is the certificate (fdpw/certify.py covering).

Warm starts (coarse-to-fine continuation). A map trained at N and loaded at a
finer N' is checked on the finer N' density grid, which samples the same map more densely
and can find a slightly smaller lambda_min: the silicon N = 20 map, 0.0501 at N = 20 (ON the
floor: a constrained optimum), has 0.0492 at N = 24, and the start-up check refused it. For
the uncapped one-layer gradient map r = Maff (xi + B grad(theta . f)) the symmetric
S(s) = I + s B^1/2 Hess phi B^1/2 at theta -> s theta, so on a fixed grid
lambda_min(s) = 1 - s (1 - lambda_min(1)) exactly for s >= 0 (warm_start_scale). The
task scales such a warm start toward the identity by the largest admissible s, provided
s >= warm_start_min_scale (default 0.9; 1 disables it), the map trains, and it is unfolded
on the grid (det L > det_floor and lambda_min > 0); the projection is recorded in
flow_adapt.json -> fold_guard.startup_projection.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

from fdpw.grids import post_proc_r_grid, r_vectors
from fdpw.laplace_beltrami import _fine_shape_for_dealias, _flow_grid_chunk, _grid_map

FOLD_BLOCK = 1 << 18

_TRUE_STRINGS = ("true", "1", "yes", "on")
_KEYS = ("enabled", "det_floor", "sigma_floor", "max_backtracks", "lr_decay", "max_rejections",
         "warm_start_min_scale", "floor_projection", "floor_window", "floor_max_points", "floor_margin",
         "floor_min_scale", "floor_retraction", "refuse")


@dataclasses.dataclass(frozen=True)
class FoldGuardConfig:
  """Floors and step control of the fold guard (ground_state.flow_adapt.fold_guard.*)."""

  det_floor: float = 0.0
  sigma_floor: float = 0.05
  max_backtracks: int = 8
  lr_decay: float = 0.5
  max_rejections: int = 3
  warm_start_min_scale: float = 0.9
  floor_projection: bool = False
  floor_window: float = 0.02
  floor_max_points: int = 128
  floor_margin: float = 1e-6
  floor_min_scale: float = 0.5
  refuse: bool = True
  floor_retraction: str = "scale"

  def to_dict(self) -> dict:
    return dataclasses.asdict(self)


def _truthy(v) -> bool:
  return str(v).strip().lower() in _TRUE_STRINGS


def _as_float(key: str, v) -> float:
  if isinstance(v, bool):
    raise ValueError(f"flow_adapt.fold_guard.{key}: expected a number, got {v!r}")
  try:
    x = float(v)
  except (TypeError, ValueError):
    raise ValueError(f"flow_adapt.fold_guard.{key}: expected a number, got {v!r}") from None
  if not math.isfinite(x):
    raise ValueError(f"flow_adapt.fold_guard.{key}: must be finite, got {v!r}")
  return x


def _as_int(key: str, v) -> int:
  if isinstance(v, bool):
    raise ValueError(f"flow_adapt.fold_guard.{key}: expected an int, got {v!r}")
  if isinstance(v, (int, np.integer)):
    return int(v)
  if isinstance(v, (float, np.floating)) and math.isfinite(float(v)) and float(v).is_integer():
    return int(v)
  raise ValueError(f"flow_adapt.fold_guard.{key}: expected an int, got {v!r}")


def fold_guard_config(node) -> FoldGuardConfig | None:
  """The guard settings of a config node, or None when the guard is off.

  `node` is None, a bool/str scalar, or a plain mapping (the task passes
  OmegaConf.to_container(node, resolve=True)). Unknown keys raise, so a typo in a floor
  never silently falls back to the default.
  """
  if node is None:
    return None
  if not isinstance(node, dict) and not hasattr(node, "keys"):
    return FoldGuardConfig() if _truthy(node) else None
  d = dict(node)
  for k in d:
    if k not in _KEYS:
      raise ValueError(f"flow_adapt.fold_guard.{k}: unknown key")
  if "enabled" not in d or not _truthy(d["enabled"]):
    return None
  base = FoldGuardConfig()
  det_floor = _as_float("det_floor", d.get("det_floor", base.det_floor))
  if det_floor < 0.0:
    raise ValueError(f"flow_adapt.fold_guard.det_floor: must be >= 0, got {det_floor!r}")
  sigma_floor = _as_float("sigma_floor", d.get("sigma_floor", base.sigma_floor))
  if not 0.0 <= sigma_floor < 1.0:
    raise ValueError(f"flow_adapt.fold_guard.sigma_floor: must be in [0, 1), got {sigma_floor!r}")
  max_backtracks = _as_int("max_backtracks", d.get("max_backtracks", base.max_backtracks))
  if max_backtracks < 0:
    raise ValueError(f"flow_adapt.fold_guard.max_backtracks: must be >= 0, got {max_backtracks!r}")
  lr_decay = _as_float("lr_decay", d.get("lr_decay", base.lr_decay))
  if not 0.0 < lr_decay <= 1.0:
    raise ValueError(f"flow_adapt.fold_guard.lr_decay: must be in (0, 1], got {lr_decay!r}")
  max_rejections = _as_int("max_rejections", d.get("max_rejections", base.max_rejections))
  if max_rejections < 1:
    raise ValueError(f"flow_adapt.fold_guard.max_rejections: must be >= 1, got {max_rejections!r}")
  warm_start_min_scale = _as_float(
    "warm_start_min_scale", d.get("warm_start_min_scale", base.warm_start_min_scale))
  if not 0.0 < warm_start_min_scale <= 1.0:
    raise ValueError("flow_adapt.fold_guard.warm_start_min_scale: must be in (0, 1], got "
                     f"{warm_start_min_scale!r}")
  fp_raw = d.get("floor_projection", base.floor_projection)
  if not isinstance(fp_raw, (bool, str)):
    raise ValueError(f"flow_adapt.fold_guard.floor_projection: expected a bool, got {fp_raw!r}")
  floor_projection = _truthy(fp_raw)
  floor_window = _as_float("floor_window", d.get("floor_window", base.floor_window))
  if not 0.0 < floor_window < 1.0:
    raise ValueError(f"flow_adapt.fold_guard.floor_window: must be in (0, 1), got {floor_window!r}")
  floor_max_points = _as_int("floor_max_points", d.get("floor_max_points", base.floor_max_points))
  if floor_max_points < 1:
    raise ValueError(f"flow_adapt.fold_guard.floor_max_points: must be >= 1, got {floor_max_points!r}")
  floor_margin = _as_float("floor_margin", d.get("floor_margin", base.floor_margin))
  if not 1e-12 <= floor_margin < 0.01:
    raise ValueError("flow_adapt.fold_guard.floor_margin: must be in [1e-12, 0.01) (it absorbs the "
                     f"round-off of the retraction's floor check), got {floor_margin!r}")
  floor_min_scale = _as_float("floor_min_scale", d.get("floor_min_scale", base.floor_min_scale))
  if not 0.0 < floor_min_scale < 1.0:
    raise ValueError(f"flow_adapt.fold_guard.floor_min_scale: must be in (0, 1), got {floor_min_scale!r}")
  floor_retraction = str(d.get("floor_retraction", base.floor_retraction)).strip().lower()
  if floor_retraction not in ("scale", "normal"):
    raise ValueError("flow_adapt.fold_guard.floor_retraction: must be scale or normal, "
                     f"got {floor_retraction!r}")
  rf_raw = d.get("refuse", base.refuse)
  if not isinstance(rf_raw, (bool, str)):
    raise ValueError(f"flow_adapt.fold_guard.refuse: expected a bool, got {rf_raw!r}")
  refuse = _truthy(rf_raw)
  if floor_projection and not refuse:
    raise ValueError("flow_adapt.fold_guard: refuse=false needs floor_projection=false")
  return FoldGuardConfig(
    refuse=refuse, det_floor=det_floor, sigma_floor=sigma_floor, max_backtracks=max_backtracks,
    lr_decay=lr_decay, max_rejections=max_rejections,
    warm_start_min_scale=warm_start_min_scale, floor_projection=floor_projection,
    floor_window=floor_window, floor_max_points=floor_max_points, floor_margin=floor_margin,
    floor_min_scale=floor_min_scale, floor_retraction=floor_retraction,
  )


def warm_start_scale(lam_min: float, sigma_floor: float, *, margin: float = 1e-9) -> float:
  """The ray scale s that puts an uncapped one-layer gradient map at the sigma floor.

  With theta -> s theta, S(s) = I + s B^1/2 Hess phi B^1/2 at every point, so on a fixed
  grid lambda_min(s) = 1 - s (1 - lambda_min) exactly for s >= 0, and the largest s with
  lambda_min(s) >= sigma_floor + margin is (1 - sigma_floor - margin) / (1 - lambda_min).
  Returns 1.0 when the map already passes (lambda_min >= sigma_floor)."""
  lam, floor = float(lam_min), float(sigma_floor)
  if not (math.isfinite(lam) and 0.0 <= floor < 1.0):
    raise ValueError(f"warm_start_scale: lambda_min {lam_min!r}, sigma_floor {sigma_floor!r}")
  if lam >= floor:
    return 1.0
  return (1.0 - floor - float(margin)) / (1.0 - lam)


def is_linear_one_layer_map(flow) -> bool:
  """True for the uncapped, MLP-free, trainable InvariantPotentialFlow, whose map
  displacement is linear in its only parameter theta (so theta -> s theta is the ray to the
  identity that warm_start_scale assumes)."""
  return (type(flow).__name__ == "InvariantPotentialFlow"
          and getattr(flow, "_theta_max", None) is None
          and int(getattr(flow, "_hidden", 0) or 0) == 0
          and bool(getattr(flow, "trainable", False)))


def is_linear_fourier_map(flow) -> bool:
  """True for a trainable Fourier coordinate map (Hamann; fdpw/fourier_flow.py) without the tanh
  coefficient cap and with a fixed affine part, bare or wrapped in SymmetrizedFlow. Its
  displacement is linear in its only parameters, the coefficients (the group average of
  SymmetrizedFlow is linear too), so c -> s c is the ray to the identity. Unlike lambda_min of
  a gradient map, sigma_min along that ray is not linear in s: the task finds the warm-start
  scale by bisection on the guard's own check (warm_start_bisect)."""
  base = flow.base if type(flow).__name__ == "SymmetrizedFlow" else flow
  if type(base).__name__ != "FourierFlow":
    return False
  aff = getattr(base, "affine_transform", None)
  return (bool(getattr(base, "trainable", False))
          and getattr(base, "_coeffs_max", None) is None
          and not bool(getattr(aff, "trainable", False)))


def warm_start_bisect(passes, lo: float, *, hi: float = 1.0, rel_tol: float = 1e-7,
                      max_steps: int = 40) -> tuple[float | None, int]:
  """The largest scale s in [lo, hi) at which passes(s) holds, by bisection.

  passes(hi) is known to fail and passes(lo) must hold (else (None, 1)): the bracket shrinks
  until hi - lo <= rel_tol * hi, keeping lo admissible. Returns (s, number of evaluations).
  The admissible set need not be an interval, so s is A largest admissible scale of the
  bracket, which is all a warm start needs: the guard re-checks the map it installs."""
  n = 1
  if not passes(lo):
    return None, n
  for _ in range(int(max_steps)):
    if hi - lo <= rel_tol * hi:
      break
    mid = 0.5 * (lo + hi)
    n += 1
    if passes(mid):
      lo = mid
    else:
      hi = mid
  return lo, n


def is_layered_potential_map(flow) -> bool:
  """True for a trainable uncapped composition of invariant-potential or symmetric Fourier
  layers (LayeredPotentialFlow, LayeredFourierFlow). Its displacement is
  not linear in the coefficients: the floor cuts are first order (as for Fourier maps) and a
  trial is retracted by bisection along c -> s c, which ends at the identity for s = 0."""
  return (type(flow).__name__ in ("LayeredPotentialFlow", "LayeredFourierFlow")
          and bool(getattr(flow, "trainable", False)))


def is_one_layer_gradient_map(flow) -> bool:
  """True for the maps r = Maff (xi + B grad phi(xi)) with a scalar potential phi.

  The class test of fdpw.certify.one_layer_spec, done by class name so this module
  imports no flow class."""
  cls = type(flow).__name__
  if cls == "InvariantPotentialFlow":
    return int(getattr(flow, "_hidden", 0) or 0) == 0
  if cls == "DeepInvariantPotentialFlow":
    return int(flow.n_layers) == 1
  return False


def fold_guard_points(grid_shape_coarse, dealias_method):
  """The xi points of the density (fine) grid, exactly as get_lb_kernels_fn builds
  xi_flat_fine (laplace_beltrami.py:313-317), so the guard and the rebuild see the same
  points."""
  fine = _fine_shape_for_dealias(tuple(int(n) for n in grid_shape_coarse), dealias_method)
  dim = len(fine)
  cell = np.eye(dim) * 2 * np.pi
  return post_proc_r_grid(jnp.asarray(cell), r_vectors(cell, fine)).reshape(-1, dim)


def fold_metrics_from_jacobians(J, J0, *, one_layer: bool, block: int = FOLD_BLOCK) -> dict:
  """Signed fold metrics of the Jacobians J = dr/dxi (n, 3, 3) against J0 = A / 2 pi.

  fdpw/affine.py has r = Maff y, so J = Maff L and X = J J0^-1 = Maff L Maff^-1; det X is
  the det L of fdpw.certify because det Maff > 0. sigma is the singular value of X, the
  quantity _vq_sigma_range gets from g^-1. For one-layer gradient maps lam_min is the
  smallest eigenvalue of the symmetric S = B^-1/2 L B^1/2 with L = J0^-1 J and
  B = (J0 J0^T)^-1 (= B_raise); S is similar to L and to X.

  Jittable; `one_layer` and `block` are Python values. Blocks of `block` points keep the
  batched eigensolver within the cuSolver limit; padding repeats J[0], which leaves the
  extremes unchanged, and a validity mask keeps it out of the count.
  """
  J = jnp.asarray(J)
  J0 = jnp.asarray(J0, dtype=J.dtype)
  dim = int(J0.shape[0])
  n = int(J.shape[0])
  blk = max(1, min(int(block), n))
  n_pad = (-n) % blk
  valid = jnp.arange(n + n_pad) < n
  if n_pad:
    J = jnp.concatenate([J, jnp.broadcast_to(J[:1], (n_pad, dim, dim))], axis=0)
  n_blk = (n + n_pad) // blk
  J0_inv = jnp.linalg.inv(J0)
  if one_layer:
    Bm = jnp.linalg.inv(J0 @ J0.T)
    w, V = jnp.linalg.eigh(Bm)
    B_half = (V * jnp.sqrt(w)) @ V.T
    B_mhalf = (V / jnp.sqrt(w)) @ V.T
  else:
    B_half = B_mhalf = None

  def _block(args):
    Jb, vb = args
    X = Jb @ J0_inv
    det = jnp.linalg.det(X)
    ev = jnp.linalg.eigvalsh(jnp.swapaxes(X, -2, -1) @ X)
    out = [
      jnp.min(det), jnp.max(det),
      jnp.min(ev[:, 0]), jnp.max(ev[:, -1]),
      jnp.sum(jnp.where(vb & (det <= 0), 1, 0)).astype(jnp.int32),
    ]
    if one_layer:
      L = J0_inv @ Jb
      S = B_mhalf @ L @ B_half
      lam = jnp.linalg.eigvalsh(0.5 * (S + jnp.swapaxes(S, -2, -1)))
      out.append(jnp.min(lam[:, 0]))
    return tuple(out)

  res = jax.lax.map(_block, (J.reshape((n_blk, blk, dim, dim)), valid.reshape((n_blk, blk))))
  ev_min = jnp.maximum(jnp.min(res[2]), 0.0)
  return {
    "detL_min": jnp.min(res[0]),
    "detL_max": jnp.max(res[1]),
    "sigma_min": jnp.sqrt(ev_min),
    "sigma_max": jnp.sqrt(jnp.max(res[3])),
    "lam_min": jnp.min(res[5]) if one_layer else jnp.asarray(jnp.nan, dtype=J.dtype),
    "n_nonpositive": jnp.sum(res[4]).astype(jnp.int32),
    "n_points": jnp.asarray(n, dtype=jnp.int32),
  }


def flow_fold_metrics(flow, xi, J0, *, one_layer, chunk=None, block=FOLD_BLOCK) -> dict:
  """fold_metrics_from_jacobians of the flow on the points xi. Jittable; the Jacobians are
  built in the memory-safe chunks of get_lb_kernels_fn (laplace_beltrami.py:337)."""
  J = _grid_map(jax.jacfwd(flow.forward), xi, _flow_grid_chunk(flow) if chunk is None else chunk)
  return fold_metrics_from_jacobians(J, J0, one_layer=one_layer, block=block)


def make_fold_metrics_fn(graphdef, others, xi, J0, *, one_layer, chunk=None, block=FOLD_BLOCK):
  """A compiled fp -> metrics function for the flow nnx.merge(graphdef, fp, others).

  The grid and J0 are passed as arguments rather than baked into the program as
  constants, so a 3N grid at N = 48 (3.2 M points) does not end up in the HLO."""
  from flax import nnx

  impl = jax.jit(lambda fp, xi_, J0_: flow_fold_metrics(
    nnx.merge(graphdef, fp, others), xi_, J0_, one_layer=one_layer, chunk=chunk, block=block,
  ))
  return lambda fp: impl(fp, xi, J0)


def fold_verdict(metrics, cfg: FoldGuardConfig, *, one_layer: bool) -> dict:
  """Host-side verdict on a metrics mapping; returns a JSON-safe record.

  The det floor is strict (det L must be > det_floor); the sigma floor admits equality
  (lambda_min or sigma_min >= sigma_floor)."""
  detL_min = float(metrics["detL_min"])
  detL_max = float(metrics["detL_max"])
  sigma_min = float(metrics["sigma_min"])
  sigma_max = float(metrics["sigma_max"])
  lam_min = float(metrics["lam_min"]) if one_layer else None
  n_nonpositive = int(metrics["n_nonpositive"])
  n_points = int(metrics["n_points"])
  finite = [detL_min, detL_max, sigma_min, sigma_max] + ([lam_min] if one_layer else [])
  if not all(math.isfinite(x) for x in finite):
    ok, reason = False, "non-finite Jacobian on the guard grid"
  elif detL_min <= cfg.det_floor:
    ok, reason = False, (
      f"det L min {detL_min:.4e} <= det_floor {cfg.det_floor:g} "
      f"({n_nonpositive} of {n_points} points with det L <= 0)"
    )
  elif one_layer and lam_min < cfg.sigma_floor:
    ok, reason = False, f"lambda_min {lam_min:.4f} < sigma_floor {cfg.sigma_floor:g}"
  elif not one_layer and sigma_min < cfg.sigma_floor:
    ok, reason = False, f"sigma_min {sigma_min:.4f} < sigma_floor {cfg.sigma_floor:g}"
  else:
    ok, reason = True, ""
  if not ok and not cfg.refuse and all(math.isfinite(x) for x in finite):
    ok = True
  return {
    "ok": bool(ok),
    "reason": reason,
    "test": "lambda_min" if one_layer else "sigma_min",
    "detL_min": detL_min,
    "detL_max": detL_max,
    "sigma_min": sigma_min,
    "sigma_max": sigma_max,
    "lam_min": lam_min,
    "n_nonpositive": n_nonpositive,
    "n_points": n_points,
  }


def point_metrics_from_jacobians(J, J0, *, one_layer: bool, block: int = FOLD_BLOCK):
  """Per-point guard metric (n,) of the Jacobians J (n, 3, 3) against J0 = A / 2 pi: lambda_min
  of the symmetric S (one-layer gradient maps) or sigma_min of X = J J0^-1 (every other
  class), the quantities fold_verdict tests. Jittable; blocks as fold_metrics_from_jacobians."""
  J = jnp.asarray(J)
  J0 = jnp.asarray(J0, dtype=J.dtype)
  dim = int(J0.shape[0])
  n = int(J.shape[0])
  blk = max(1, min(int(block), n))
  n_pad = (-n) % blk
  if n_pad:
    J = jnp.concatenate([J, jnp.broadcast_to(J[:1], (n_pad, dim, dim))], axis=0)
  J0_inv = jnp.linalg.inv(J0)
  if one_layer:
    Bm = jnp.linalg.inv(J0 @ J0.T)
    w, V = jnp.linalg.eigh(Bm)
    B_half = (V * jnp.sqrt(w)) @ V.T
    B_mhalf = (V / jnp.sqrt(w)) @ V.T

  def _block(Jb):
    if one_layer:
      S = B_mhalf @ (J0_inv @ Jb) @ B_half
      return jnp.linalg.eigvalsh(0.5 * (S + jnp.swapaxes(S, -2, -1)))[:, 0]
    X = Jb @ J0_inv
    ev = jnp.linalg.eigvalsh(jnp.swapaxes(X, -2, -1) @ X)
    return jnp.sqrt(jnp.maximum(ev[:, 0], 0.0))

  out = jax.lax.map(_block, J.reshape(((n + n_pad) // blk, blk, dim, dim)))
  return out.reshape(-1)[:n]


def local_matrices(flow, pts, J0, *, one_layer: bool):
  """S (one-layer gradient maps) or X = J J0^-1 at the points pts (k, 3) of the flow: (k, 3, 3)."""
  J0 = jnp.asarray(J0, dtype=jnp.float64)
  J0_inv = jnp.linalg.inv(J0)
  J = jax.vmap(jax.jacfwd(flow.forward))(pts)
  if one_layer:
    Bm = jnp.linalg.inv(J0 @ J0.T)
    w, V = jnp.linalg.eigh(Bm)
    B_half = (V * jnp.sqrt(w)) @ V.T
    B_mhalf = (V / jnp.sqrt(w)) @ V.T
    return B_mhalf @ (J0_inv @ J) @ B_half
  return J @ J0_inv


def cluster_supergradient(M, dM, *, symmetric: bool, rel_tol: float = 1e-7):
  """(value, row) at one point: lambda_min of sym(M) (symmetric) or sigma_min of M, and the
  gradient row (n,) of the MEAN of the eigenvalues in the smallest cluster, from dM (3, 3, n).

  The cluster mean is smooth where lambda_min is not (the cubic site of a nucleus makes S a
  multiple of I), and it is a supergradient of the concave lambda_min: P / q is a convex
  combination of the cluster's v v^T. For sigma_min the same is done on M^T M (divided by
  2 sigma)."""
  M = np.asarray(M, dtype=np.float64)
  dM = np.asarray(dM, dtype=np.float64)
  if symmetric:
    G = 0.5 * (M + M.T)
    dG = 0.5 * (dM + np.transpose(dM, (1, 0, 2)))
  else:
    G = M.T @ M
    dG = np.einsum("kin,kj->ijn", dM, M) + np.einsum("ki,kjn->ijn", M, dM)
  w, V = np.linalg.eigh(G)
  cl = (w - w[0]) <= rel_tol * max(1.0, abs(float(w[0])))
  P = V[:, cl]
  row = np.einsum("ik,ijn,jk->n", P, dG, P) / float(P.shape[1])
  if symmetric:
    return float(w[0]), row
  sigma = math.sqrt(max(float(w[0]), 0.0))
  return sigma, row / (2.0 * max(sigma, 1e-300))


FLOOR_CUT_ANGLES = 12


def _cut_value_row(G, dG, z, symmetric: bool):
  """(value, row) of the cut along the unit vector z: z^T G z >= t (one-layer gradient maps:
  exact and linear in theta) or sqrt(z^T G z) = |M z| >= t (G = M^T M, first order)."""
  q = float(z @ G @ z)
  r = np.einsum("i,ijn,j->n", z, dG, z)
  if symmetric:
    return q, r
  sig = math.sqrt(max(q, 0.0))
  return sig, r / (2.0 * max(sig, 1e-300))


def _gram(M, dM, symmetric: bool):
  M = np.asarray(M, dtype=np.float64)
  dM = np.asarray(dM, dtype=np.float64)
  if symmetric:
    return 0.5 * (M + M.T), 0.5 * (dM + np.transpose(dM, (1, 0, 2)))
  return M.T @ M, np.einsum("kin,kj->ijn", dM, M) + np.einsum("ki,kjn->ijn", M, dM)


def floor_cuts(M, dM, *, symmetric: bool, cap: float, rel_tol: float = 1e-7,
               n_angles: int = FLOOR_CUT_ANGLES, extra_z=(), directions: list | None = None):
  """Cuts at one point: a list of (value, row, kind). kind 0: the smallest eigenvalue cluster's
  mean row (cluster_supergradient's); 1: an in-window eigenvector; 2: a rotation of an in-window
  pair; 3: a direction from extra_z (the driver's failed trials: Kelley cuts).

  symmetric (one-layer gradient maps): G = sym(M) and the cut along a unit z is z^T G z >= t,
  exact and linear in theta (row z^T dG z); lambda_min(G) >= t is the intersection of all of
  them. Otherwise G = M^T M and the cut is |M z| >= t (value sqrt(z^T G z), first order).
  Eigenvectors: every eigenvector whose value is <= cap (always the smallest), each on its own:
  where eigenvalues coalesce (the optimizer drives a pair onto the floor together) the cluster's
  mean row alone lets the pair split at FIRST order. Pairs: z = cos(a) u + sin(a) w for every two
  in-window eigenvectors u, w (also inside a degenerate cluster), a = j pi / n_angles, kept when
  the value is <= cap. extra_z: directions always cut (the lowest eigenvector of a trial that
  crossed the floor here: the cut it violates, so re-solving excludes it). directions: a list that
  receives the direction of every cut: a unit vector, for kind 0 the cluster's basis (3, q)."""
  G, dG = _gram(M, dM, symmetric)
  w, V = np.linalg.eigh(G)

  def _metric(q):
    return float(q) if symmetric else math.sqrt(max(float(q), 0.0))

  out = []
  dirs = [] if directions is None else directions
  for z in extra_z:
    z = np.asarray(z, dtype=np.float64)
    z = z / max(float(np.linalg.norm(z)), 1e-300)
    v, row = _cut_value_row(G, dG, z, symmetric)
    out.append((v, row, 3))
    dirs.append(z)
  k = 0
  while k + 1 < w.size and (w[k + 1] - w[0]) <= rel_tol * max(1.0, abs(float(w[0]))):
    k += 1
  P = V[:, : k + 1]
  rmean = np.einsum("ik,ijn,jk->n", P, dG, P) / float(P.shape[1])
  q0 = float(np.mean(w[: k + 1]))
  dirs.append(P)
  if symmetric:
    out.append((q0, rmean, 0))
  else:
    sig = math.sqrt(max(q0, 0.0))
    out.append((sig, rmean / (2.0 * max(sig, 1e-300)), 0))
  inwin = [i for i in range(w.size) if i == 0 or _metric(w[i]) <= cap]
  for i in inwin:
    v, row = _cut_value_row(G, dG, V[:, i], symmetric)
    out.append((v, row, 1))
    dirs.append(V[:, i])
  for a_i in range(len(inwin)):
    for b_i in range(a_i + 1, len(inwin)):
      u, ww = V[:, inwin[a_i]], V[:, inwin[b_i]]
      for jj in range(1, int(n_angles)):
        ang = math.pi * jj / float(n_angles)
        z = math.cos(ang) * u + math.sin(ang) * ww
        v, row = _cut_value_row(G, dG, z, symmetric)
        if v <= cap:
          out.append((v, row, 2))
          dirs.append(z)
  return out


_FOLLOW = 0.75


def _follow(G, P, rel_tol: float = 1e-7):
  """The orthonormal basis (3, q) of the eigenspace of G that continues span(P): the projection of P
  on the eigenvalue clusters of G that hold at least three quarters of it (_FOLLOW). None when they
  do not hold P to that share (a crossing with strong mixing): then the constraint has no unique
  successor. Two orthogonal directions never follow into the same simple eigenvector, since its
  overlaps with them sum to at most 1."""
  w, V = np.linalg.eigh(G)
  q = int(P.shape[1])
  Pi, i = np.zeros((3, 3)), 0
  while i < w.size:
    k = i + 1
    while k < w.size and (w[k] - w[i]) <= rel_tol * max(1.0, abs(float(w[i]))):
      k += 1
    C = V[:, i:k]
    if float(np.sum((C.T @ P) ** 2)) >= _FOLLOW * min(q, k - i):
      Pi += C @ C.T
    i = k
  Z = Pi @ P
  if float(np.sum(Z * Z)) < _FOLLOW * q:
    return None
  U, sv, _ = np.linalg.svd(Z, full_matrices=False)
  return U if float(sv[-1]) > 1e-3 else None


class FoldFloor:
  """The fold guard's floor as constraints for fdpw.outer_bfgs.run_outer_bfgs(floor=...).

  graphdef / others / unravel: the flow split as the outer loop splits it (nnx.Param, ...)
  and the unravel of the flat parameter vector (jax.flatten_util.ravel_pytree of the same
  params); xi, J0: the guard's points and J0. linear_in_scale: theta -> s theta scales every
  point's lambda_min as 1 - s (1 - lambda_min) (the uncapped one-layer gradient map), so the
  retraction is closed form; otherwise (Fourier maps) a secant guess is checked and, if it
  fails, bisected below on s >= floor_min_scale (and above the driver's distance bound).
  """

  def __init__(self, graphdef, others, unravel, xi, J0, cfg: FoldGuardConfig, *, one_layer: bool,
               linear_in_scale: bool, chunk=None, grid_shape=None, invariant_params: bool = True):
    from flax import nnx

    self.cfg = cfg
    self.one_layer = bool(one_layer)
    self.linear_in_scale = bool(linear_in_scale)
    self.target = float(cfg.sigma_floor) + float(cfg.floor_margin)
    self._xi = jnp.asarray(xi)
    self._xi_host = np.asarray(xi)
    J0 = jnp.asarray(J0, dtype=jnp.float64)

    def _metric(theta, xi_):
      fl = nnx.merge(graphdef, unravel(theta), others)
      J = _grid_map(jax.jacfwd(fl.forward), xi_, _flow_grid_chunk(fl) if chunk is None else chunk)
      return point_metrics_from_jacobians(J, J0, one_layer=self.one_layer)

    def _mats(theta, pts):
      return local_matrices(nnx.merge(graphdef, unravel(theta), others), pts, J0,
                            one_layer=self.one_layer)

    self._metric = jax.jit(_metric)
    self._mats = jax.jit(_mats)
    self._dmats = jax.jit(jax.jacfwd(_mats, argnums=0))
    self.invariant_params = bool(invariant_params)
    self.grid_shape = None if grid_shape is None else tuple(int(n) for n in grid_shape)
    if self.grid_shape is not None and int(np.prod(self.grid_shape)) != int(self._xi_host.shape[0]):
      raise ValueError(f"FoldFloor: grid_shape {self.grid_shape} does not hold {self._xi_host.shape[0]} points")
    self._cache_key = None
    self._cache_m = None
    self.stats = {"n_linearize": 0, "max_rows": 0, "n_retract": 0, "n_retracted": 0,
                  "n_retract_failed": 0, "min_retract_scale": 1.0, "n_metric": 0}

  def metric(self, x_flat) -> np.ndarray:
    x_flat = np.asarray(x_flat, dtype=np.float64)
    key = x_flat.tobytes()
    if key != self._cache_key:
      self.stats["n_metric"] += 1
      self._cache_m = np.asarray(jax.device_get(self._metric(jnp.asarray(x_flat), self._xi)))
      self._cache_key = key
    return self._cache_m

  def select_points(self, m: np.ndarray, limit: int | None = None) -> np.ndarray:
    """Candidate grid points to linearize: the discrete local minima of m within floor_window of
    the floor first (each nucleus's minimum is represented), then the smallest values; at most
    `limit` (default floor_max_points). No merging here: distinct active points can share a
    value to 1e-10 at a constrained optimum, so linearize merges duplicates on value AND row."""
    cap = float(self.cfg.sigma_floor) + float(self.cfg.floor_window)
    K = int(self.cfg.floor_max_points) if limit is None else int(limit)
    cand = np.flatnonzero(m <= cap)
    if cand.size == 0:
      return cand
    order = cand[np.argsort(m[cand], kind="stable")]
    chosen: list[int] = []
    seen: set[int] = set()

    def take(idx_list, limit):
      for i in idx_list:
        if len(chosen) >= limit:
          return
        key = int(i)
        if key in seen:
          continue
        seen.add(key)
        chosen.append(int(i))

    if self.grid_shape is not None:
      g = m.reshape(self.grid_shape)
      loc = np.ones(self.grid_shape, dtype=bool)
      for ax in range(g.ndim):
        loc &= g <= np.roll(g, 1, axis=ax)
        loc &= g <= np.roll(g, -1, axis=ax)
      loc_idx = order[loc.reshape(-1)[order]]
      first, seen_v = [], set()
      for i in loc_idx:
        kv = int(np.rint(float(m[i]) / 1e-11))
        if kv not in seen_v:
          seen_v.add(kv)
          first.append(int(i))
      take(first, max(1, K // 2))
      take(loc_idx, max(1, K // 2))
    take(order, K)
    return np.asarray(chosen, dtype=np.int64)

  def linearize(self, x_flat, extra_x=None):
    """The constraints near the floor at x_flat, linearized there (floor_cuts at every selected
    point; at most 4 floor_max_points rows after merging duplicates on value AND row). extra_x:
    a trial point, or a list of them, that crossed the floor: the points each violates come FIRST
    with a Kelley cut along the trial's own lowest eigenvector there (a constraint the trial
    violates, linearized at x_flat; exact for gradient maps), so a re-solved step excludes it (the
    driver grows the active set from failed trials, cumulatively within a step)."""
    from fdpw.outer_bfgs import FloorLinearization

    x_flat = np.asarray(x_flat, dtype=np.float64)
    self.stats["n_linearize"] += 1
    K = int(self.cfg.floor_max_points)
    row_cap = 4 * K
    Kp = 2 * K
    cap = float(self.cfg.sigma_floor) + float(self.cfg.floor_window)

    def _pad(ii):
      ii = np.asarray(ii, dtype=np.int64)
      return np.concatenate([ii, np.full(Kp - ii.size, ii[0], dtype=np.int64)]) if ii.size < Kp else ii[:Kp]

    m_x = np.array(self.metric(x_flat), copy=True)
    idx = self.select_points(m_x, limit=2 * K)
    kelley: dict[int, list] = {}
    if extra_x is not None:
      extras = extra_x if isinstance(extra_x, (list, tuple)) else [extra_x]
      for xe in extras:
        xe = np.asarray(xe, dtype=np.float64)
        m_t = self.metric(xe)
        viol = self.select_points(np.where(m_t < float(self.cfg.sigma_floor), m_t, np.inf), limit=K)
        if viol.size == 0:
          continue
        Mt = np.asarray(jax.device_get(self._mats(jnp.asarray(xe), jnp.asarray(self._xi_host[_pad(viol)]))))
        for p, Mp in zip(viol.tolist(), Mt[: viol.size]):
          G = 0.5 * (Mp + Mp.T) if self.one_layer else Mp.T @ Mp
          _, Vt = np.linalg.eigh(G)
          kelley.setdefault(int(p), []).append(Vt[:, 0])
      if kelley:
        self.stats["n_augment"] = int(self.stats.get("n_augment", 0)) + 1
        bind = [int(i) for i in idx.tolist() if float(m_x[int(i)]) <= self.target + 1e-4]
        bset = set(bind)
        front = bind + [p for p in kelley if p not in bset]
        fset = set(front)
        rest = [int(i) for i in idx.tolist() if int(i) not in fset]
        idx = np.asarray(front + rest, dtype=np.int64)[: 2 * K]
    if idx.size == 0:
      self.last_points = np.zeros(0, dtype=np.int64)
      self.last_kinds = np.zeros(0, dtype=np.int64)
      return FloorLinearization(c=np.zeros(0), A=np.zeros((0, x_flat.size)))
    th = jnp.asarray(x_flat)
    pts = jnp.asarray(self._xi_host[_pad(idx)])
    M = np.asarray(jax.device_get(self._mats(th, pts)))[: idx.size]
    dM = np.asarray(jax.device_get(self._dmats(th, pts)))[: idx.size]
    n_par = int(x_flat.size)
    V = np.empty(row_cap)
    R = np.empty((row_cap, n_par))
    Rmax = np.empty(row_cap)
    nk = 0
    kept, kinds, zs = [], [], []
    for p in range(int(idx.size)):
      zp: list = []
      cuts = floor_cuts(M[p], dM[p], symmetric=self.one_layer, cap=cap,
                        extra_z=kelley.get(int(idx[p]), ()), directions=zp)
      for (v, r, kind), z_dir in zip(cuts, zp):
        if nk:
          same_v = np.abs(V[:nk] - v) <= 1e-11 * max(1.0, abs(v))
          if np.any(same_v):
            cand = np.flatnonzero(same_v)
            dif = np.max(np.abs(R[cand] - r[None, :]), axis=1)
            if np.any(dif <= 1e-9 * np.maximum(1.0, Rmax[cand])):
              continue
        V[nk], R[nk], Rmax[nk] = v, r, float(np.max(np.abs(r), initial=0.0))
        nk += 1
        kept.append(int(idx[p]))
        kinds.append(int(kind))
        zs.append(z_dir)
        if nk >= row_cap:
          break
      if nk >= row_cap:
        break
    vals, rows = V[:nk], R[:nk]
    self.last_points = np.asarray(kept, dtype=np.int64)
    self.last_kinds = np.asarray(kinds, dtype=np.int64)
    self.stats["max_rows"] = max(int(self.stats["max_rows"]), int(nk))
    return FloorLinearization(c=np.asarray(vals) - self.target, A=np.asarray(rows).reshape(-1, n_par),
                              keys=list(zip(kept, kinds, zs)))

  def rows_at(self, x_flat, keys) -> np.ndarray:
    """The rows of the constraints `keys` (linearize's: grid point, kind, direction) at another map
    x_flat: the mean of a cluster and an eigenvector are followed as eigenspaces (_follow), a fixed
    direction stays. A row that cannot be followed uniquely is nan."""
    x_flat = np.asarray(x_flat, dtype=np.float64)
    Kp = 2 * int(self.cfg.floor_max_points)
    out = np.empty((len(keys), x_flat.size))
    for a in range(0, len(keys), Kp):
      part = keys[a : a + Kp]
      ii = np.asarray([k[0] for k in part], dtype=np.int64)
      ii = np.concatenate([ii, np.full(Kp - ii.size, ii[0], dtype=np.int64)])
      th, pts = jnp.asarray(x_flat), jnp.asarray(self._xi_host[ii])
      M, dM = np.asarray(jax.device_get(self._mats(th, pts))), np.asarray(jax.device_get(self._dmats(th, pts)))
      for j, (_p, kind, z) in enumerate(part):
        G, dG = _gram(M[j], dM[j], self.one_layer)
        P = np.asarray(z, dtype=np.float64).reshape(3, -1)
        if kind in (0, 1):
          P = _follow(G, P)
        if P is None:
          out[a + j] = np.nan
          continue
        row = np.einsum("ik,ijn,jk->n", P, dG, P) / float(P.shape[1])
        if not self.one_layer:
          q = float(np.einsum("ik,ij,jk->", P, G, P)) / float(P.shape[1])
          row = row / (2.0 * max(math.sqrt(max(q, 0.0)), 1e-300))
        out[a + j] = row
    return out

  def strain_metric(self, x_flat, *, n_points: int = 4096, eps: float = 1e-3, seed: int = 0) -> np.ndarray:
    """Inverse of W + eps mean(diag W) I (scaled by it), W_ij = mean over grid points of e_i : e_j with
    e_i = sym(dX_i X^-1) the local strain coefficient i makes at the map x_flat (X = J J0^-1). The
    energy responds to strain, whose size grows with |G|^2 and the star's multiplicity: this is the
    shape of its Hessian before any step (starting matrix of the outer L-BFGS solver)."""
    if not (math.isfinite(float(eps)) and float(eps) > 0.0):
      raise ValueError(f"strain_metric: eps must be positive and finite, got {eps!r}")
    x_flat = np.asarray(x_flat, dtype=np.float64)
    Kp = 2 * int(self.cfg.floor_max_points)
    n_all = int(self._xi_host.shape[0])
    ii = np.random.default_rng(seed).choice(n_all, size=min(int(n_points), n_all), replace=False)
    n = int(x_flat.size)
    W, n_used = np.zeros((n, n)), 0
    th = jnp.asarray(x_flat)
    for a in range(0, ii.size, Kp):
      part = ii[a : a + Kp]
      pts = jnp.asarray(self._xi_host[np.concatenate([part, np.full(Kp - part.size, part[0])])])
      M = np.asarray(jax.device_get(self._mats(th, pts)))[: part.size]
      dM = np.asarray(jax.device_get(self._dmats(th, pts)))[: part.size]
      E = np.einsum("pikn,pkj->pijn", dM, np.linalg.inv(M))
      E = (0.5 * (E + np.transpose(E, (0, 2, 1, 3)))).reshape(-1, n)
      W += E.T @ E
      n_used += int(part.size)
    W /= max(n_used, 1)
    scale = float(np.trace(W)) / n
    w, V = np.linalg.eigh(W / max(scale, 1e-300))
    return (V / (np.maximum(w, 0.0) + float(eps))) @ V.T

  def commit(self, info: dict) -> None:
    """Record a retraction the driver evaluates (retract itself counts only attempts)."""
    s = float(info.get("scale", 1.0))
    if info.get("normal"):
      self.stats["n_retracted"] += 1
      self.stats["n_retracted_normal"] = int(self.stats.get("n_retracted_normal", 0)) + 1
    elif s < 1.0:
      self.stats["n_retracted"] += 1
      self.stats["min_retract_scale"] = min(float(self.stats["min_retract_scale"]), s)

  def _retract_normal(self, x_flat, max_dist: float | None):
    """x_flat moved by the smallest steps that restore the linearized floor at its violated points
    (Newton on the active constraints); None when four steps or max_dist do not suffice."""
    from fdpw.outer_bfgs import solve_floor_qp

    x = x_flat
    for _ in range(4):
      lin = self.linearize(x)
      if lin.c.size == 0:
        return None
      try:
        dx, _mu = solve_floor_qp(np.zeros_like(x), lin.c, lin.A, lambda v: np.asarray(v, dtype=np.float64))
      except Exception:
        return None
      x = x + dx
      if not np.all(np.isfinite(x)) or (max_dist is not None and float(np.max(np.abs(x - x_flat))) > float(max_dist)):
        return None
      if float(np.min(self.metric(x))) >= float(self.cfg.sigma_floor):
        return x
    return None

  def retract(self, x_flat, max_dist: float | None = None):
    """A feasible point near x_flat on the ray to the identity: (x, info) or (None, info).

    max_dist bounds |s x - x|_inf = (1 - s) |x|_inf, so s >= 1 - max_dist / |x|_inf (the driver
    rejects a farther retraction anyway; the bound also stops the bisection early)."""
    x_flat = np.asarray(x_flat, dtype=np.float64)
    self.stats["n_retract"] += 1
    m_min = float(np.min(self.metric(x_flat)))
    if m_min >= float(self.cfg.sigma_floor):
      return x_flat, {"scale": 1.0, "m_min": m_min}
    if self.cfg.floor_retraction == "normal":
      x_n = self._retract_normal(x_flat, max_dist)
      if x_n is not None:
        return x_n, {"scale": 1.0, "normal": True, "m_min": m_min}
    s_lo = float(self.cfg.floor_min_scale)
    if max_dist is not None:
      xmax = float(np.max(np.abs(x_flat))) if x_flat.size else 0.0
      if xmax > 0.0:
        s_lo = max(s_lo, 1.0 - float(max_dist) / xmax)
      if not s_lo < 1.0:
        self.stats["n_retract_failed"] += 1
        return None, {"m_min": m_min, "reason": "far"}
    floor = float(self.cfg.sigma_floor)
    s = None
    if m_min < 1.0:
      s1 = (1.0 - self.target) / (1.0 - m_min)
      if s_lo <= s1 < 1.0 and float(np.min(self.metric(s1 * x_flat))) >= floor:
        s = s1
      elif s_lo < s1 < 1.0:
        s, _n = warm_start_bisect(lambda sc: float(np.min(self.metric(sc * x_flat))) >= floor,
                                  s_lo, hi=s1)
    ok = s is not None
    if not ok:
      self.stats["n_retract_failed"] += 1
      return None, {"m_min": m_min}
    return s * x_flat, {"scale": float(s), "m_min": m_min}
