"""Hamann-style outer loop for the FDPW map parameters.

Host-side limited-memory BFGS on the flow parameters with an Armijo
backtracking line search on the TRUE self-consistent objective

    F(theta) = E_scf(theta) + penalties(theta) + regularizer(theta),

where E_scf(theta) is the total energy after the inner SCF has been
re-converged at the map theta, and the gradient is the Hellmann-Feynman
derivative of the energy expression at the converged orbitals (the flow
gradient the Adam loop already uses) plus the analytic penalty and
regularizer gradients. Hamann (PRB 51, 7337, 1995) moved the map with a
line-searched conjugate-gradient step on the self-consistent energy; this
is the same idea with curvature memory.

Design points:
  * The objective is a black box ``objective(theta) -> (F, grad, info)``;
    it is expected to run an SCF (warm-started from the last ACCEPTED map)
    and is therefore expensive, so the number of evaluations per accepted
    step is what matters (target: <= 2).
  * Per-component trust cap: every trial step satisfies
    max_i |alpha d_i| <= trust (initially ``max_step``), so a bad curvature
    model can never throw the map out of its certified region.
  * Curvature guard: an (s, y) pair is stored only when s.y > eps |s||y|.
  * Non-descent direction (g.d >= 0, or non-finite): memory reset,
    steepest descent.
  * Armijo test with an additive noise tolerance (the SCF energy is only
    known to ``noise_tol``): F(x + a d) <= F(x) + c1 a g.d + noise_tol.
  * Line-search stall (all backtracks fail): reset the memory and halve the
    trust radius ONCE; a second stall stops the loop.
  * Convergence: |g| < grad_tol AND |dF| < energy_tol on two consecutive
    accepted steps. ``n_outer`` is only a cap on the number of iterations.
  * Floor constraints (optional ``floor``): an inequality-constrained
    problem m_i(theta) >= floor (the fold guard's lambda_min / sigma_min at the grid
    points). Without it a map ON the floor stalls: the guard scores every trial that
    crosses the floor +inf, and when the search direction pushes into the floor every
    step length does. With it, every direction is projected onto the linearized
    constraints c + A delta >= 0 that the floor object returns (the active points' values
    above the target and their (super)gradients; a small active-set QP), a trial that the
    curvature of m still takes across the floor is retracted onto it (``floor.retract``),
    the Armijo test uses the actual displacement, and convergence uses the PROJECTED
    gradient (the KKT residual), so a constrained optimum ends as ``converged`` and a point
    with no feasible descent direction as ``constrained_optimum``.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

try:
  import jax
  from jax.flatten_util import ravel_pytree as _ravel_pytree
except Exception:
  jax = None
  _ravel_pytree = None


@dataclass
class OuterBfgsConfig:
  memory: int = 10
  max_step: float = 0.05
  c1: float = 1e-4
  max_backtracks: int = 8
  noise_tol: float = 1e-5
  grad_tol: float = 1e-3
  energy_tol: float = 1e-4
  n_outer: int = 50
  curvature_eps: float = 1e-10
  min_step: float = 1e-5
  trust_grow: float = 1.3
  trust_shrink: float = 0.25
  max_stalls: int = 3
  interpolate: bool = True
  bt_min_frac: float = 0.1
  bt_max_frac: float = 0.5
  sd_step_frac: float = 1.0
  c2: float = 0.9
  max_expansions: int = 2
  floor_active_tol: float = 1e-4
  retract_frac: float = 1.0
  floor_max_augment: int = 6
  window_tol: float = 0.0
  window_frac: float = 0.5
  window_min: int = 40
  lagrangian_pairs: bool = False
  h0_every: int = 0


@dataclass
class OuterBfgsResult:
  theta: Any
  energy: float
  grad_norm: float
  stop_step: int
  stop_reason: str
  n_objective_evals: int
  history: dict[str, list] = field(default_factory=dict)
  stop_pgrad_norm: float | None = None
  stop_model_decrease: float | None = None

  def summary_dict(self) -> dict[str, Any]:
    """JSON-serializable summary (scalars + per-step histories)."""
    out = {
      "outer_solver": "bfgs",
      "energy": float(self.energy),
      "grad_norm": float(self.grad_norm),
      "stop_step": int(self.stop_step),
      "stop_reason": str(self.stop_reason),
      "n_objective_evals": int(self.n_objective_evals),
      "stop_pgrad_norm": None if self.stop_pgrad_norm is None else float(self.stop_pgrad_norm),
      "stop_model_decrease": None if self.stop_model_decrease is None else float(self.stop_model_decrease),
    }
    for k, v in self.history.items():
      out[k] = [
        (None if x is None else (float(x) if isinstance(x, (int, float, np.floating, np.integer)) else x))
        for x in v
      ]
    return out


def _noise_of(info, cfg) -> float:
  """noise_tol of one trial: the configured value, or the trial's own `energy_noise` if larger."""
  extra = info.get("energy_noise") if isinstance(info, dict) else None
  return float(cfg.noise_tol) if extra is None else max(float(cfg.noise_tol), float(extra))


def window_converged(E, tol: float, frac: float = 0.5, min_steps: int = 40) -> bool:
  """Whether the last max(min_steps, frac x step) entries of the energy history E (one entry per
  step, E[0] the start) lowered the energy by less than tol. False when tol <= 0 or the history
  is shorter than the window."""
  if not float(tol) > 0.0:
    return False
  k = len(E) - 1
  w = max(int(min_steps), int(float(frac) * k), 1)
  return bool(k >= w and float(E[k - w]) - float(E[k]) < float(tol))


def trial_scf_tolerances(eta, last_dF, trials_since_accept, final, loose):
  """(energy_tol, density_tol) of a trial SCF, tied to the progress of the outer loop.

  The energy tolerance is eta |dF| of the last accepted step (the loose one before the first),
  ten times tighter for every trial after the first since the last accepted step, and kept
  between final[0] and loose[0]. The density tolerance follows it linearly from final[1], up to
  loose[1]. final, loose: (energy, density) pairs; a loose value below the final one is ignored.
  """
  e_fin, rho_fin = float(final[0]), float(final[1])
  e_max, rho_max = max(float(loose[0]), e_fin), max(float(loose[1]), rho_fin)
  e_tol = e_max if last_dF is None else float(eta) * abs(float(last_dF))
  e_tol *= 0.1 ** max(0, int(trials_since_accept) - 1)
  e_tol = min(max(e_tol, e_fin), e_max)
  return e_tol, min(max(rho_fin * e_tol / e_fin, rho_fin), rho_max)


def _ravel(tree):
  if _ravel_pytree is None:
    arr = np.asarray(tree, dtype=np.float64).reshape(-1)
    return arr, (lambda v: v.reshape(np.shape(tree)))
  flat, unravel = _ravel_pytree(tree)
  return np.asarray(flat, dtype=np.float64), (lambda v: unravel(np.asarray(v, dtype=np.float64)))


def _two_loop(g: np.ndarray, S: deque, Y: deque, H0: np.ndarray | None = None) -> np.ndarray:
  """L-BFGS two-loop recursion: returns H g with H the inverse-Hessian model, started from gamma I
  or, with a symmetric positive definite H0, from gamma H0 (gamma from the last pair)."""
  q = g.copy()
  alphas = []
  rhos = []
  for s, y in zip(reversed(S), reversed(Y)):
    rho = 1.0 / float(np.dot(y, s))
    a = rho * float(np.dot(s, q))
    q = q - a * y
    alphas.append(a)
    rhos.append(rho)
  if len(S) > 0:
    s_last, y_last = S[-1], Y[-1]
    Hy = y_last if H0 is None else H0 @ y_last
    gamma = float(np.dot(s_last, y_last)) / max(float(np.dot(y_last, Hy)), 1e-300)
  else:
    gamma = 1.0
  r = gamma * (q if H0 is None else H0 @ q)
  for (s, y), a, rho in zip(zip(S, Y), reversed(alphas), reversed(rhos)):
    b = rho * float(np.dot(y, r))
    r = r + s * (a - b)
  return r


@dataclass
class FloorLinearization:
  """Linearized inequality constraints at a point: c + A delta >= 0.

  c: (m,) values of the constraints above their target (>= 0 at a feasible point);
  A: (m, n) their gradients (supergradients for a concave constraint) in the flat
  parameter space of the driver."""
  c: np.ndarray
  A: np.ndarray
  keys: Any = None


def _ldp(G, h):
  """Least-distance programming: min |z| s.t. G z >= h (Lawson and Hanson, Solving Least Squares
  Problems, ch. 23): NNLS on E = [G^T; h^T], f = e_{n+1}; with r = E u - f, z = -r[:n] / r[n].
  Finite and exact up to round-off (scipy.optimize.nnls is Lawson-Hanson's active-set method).
  Rows are scaled to unit length first (the solution does not change). Returns (z, lam) with lam
  >= 0 the multipliers of the ORIGINAL rows (z = G^T lam), or (None, None) when G z >= h has no
  solution."""
  from scipy.optimize import nnls

  G = np.asarray(G, dtype=np.float64)
  h = np.asarray(h, dtype=np.float64).reshape(-1)
  m, n = G.shape
  if m == 0:
    return np.zeros(n), np.zeros(0)
  nrm = np.linalg.norm(G, axis=1)
  keep = nrm > 0.0
  if not np.all(h[~keep] <= 0.0):
    return None, None
  Gn = np.zeros_like(G)
  Gn[keep] = G[keep] / nrm[keep, None]
  hn = np.where(keep, h / np.where(keep, nrm, 1.0), -1.0)
  E = np.vstack([Gn.T, hn[None, :]])
  f = np.zeros(n + 1)
  f[n] = 1.0
  u, _ = nnls(E, f, maxiter=max(100, 30 * (n + m + 1)))
  r = E @ u - f
  if not np.all(np.isfinite(r)) or r[n] > -1e-14:
    return None, None
  z = -r[:n] / r[n]
  lam = np.where(keep, (-u / r[n]) / np.where(keep, nrm, 1.0), 0.0)
  return z, lam


def _h_matrix(h_mul, n: int) -> np.ndarray:
  """The inverse-Hessian model as a symmetric matrix, from n applications of h_mul."""
  Hm = np.column_stack([np.asarray(h_mul(e), dtype=np.float64) for e in np.eye(n)])
  return 0.5 * (Hm + Hm.T)


def _chol_psd(Hm: np.ndarray) -> np.ndarray:
  """Cholesky factor L (H = L L^T) of a symmetric positive (semi)definite matrix, with the
  smallest diagonal shift that makes it succeed (the L-BFGS model is positive definite up to
  round-off)."""
  n = Hm.shape[0]
  shift = 0.0
  scale = max(float(np.max(np.abs(np.diag(Hm)))), 1e-300)
  for _ in range(30):
    try:
      return np.linalg.cholesky(Hm + shift * np.eye(n))
    except np.linalg.LinAlgError:
      shift = max(2.0 * shift, 1e-14 * scale)
  raise np.linalg.LinAlgError("inverse-Hessian model is not positive definite")


def _refine_active_set(G, h, u, W0, *, tol: float = 1e-12, max_iter: int = 50):
  """Exact solution of min |w + u| s.t. G w >= h (see solve_floor_qp) by
  equality-constrained solves on an active set started at W0 (from the LDP): w = -(I - V V^T) u
  + (minimum-norm particular part), with V an orthonormal basis of the active rows (SVD, so
  duplicate rows from symmetry images are fine). Only the projector touches u, so the result is
  as accurate as the cancellation u - V V^T u allows (|u| eps), not the NNLS augmented system.
  Rows are added while violated and dropped while their multiplier is negative; returns
  (w, lam) or None when the iteration does not settle (the caller keeps the LDP result)."""
  m, n = G.shape
  W = sorted(set(int(i) for i in W0))
  scale = max(1.0, float(np.max(np.abs(h), initial=0.0)), float(np.linalg.norm(u)))
  for _ in range(int(max_iter)):
    if W:
      GW = G[W]
      U_, sv, Vt = np.linalg.svd(GW, full_matrices=False)
      rank = int(np.sum(sv > 1e-12 * max(1.0, float(sv[0]))))
      U_, sv, Vt = U_[:, :rank], sv[:rank], Vt[:rank]
      w = -(u - Vt.T @ (Vt @ u)) + Vt.T @ ((U_.T @ h[W]) / sv)
      lam_W = U_ @ ((Vt @ (w + u)) / sv)
    else:
      w = -u.copy()
      lam_W = np.zeros(0)
    r = G @ w - h
    viol = [i for i in range(m) if i not in W and r[i] < -tol * scale]
    if W and lam_W.size and float(np.min(lam_W)) < -tol * scale:
      W.pop(int(np.argmin(lam_W)))
      continue
    if viol:
      W.append(min(viol, key=lambda i: r[i]))
      continue
    lam = np.zeros(m)
    lam[W] = np.maximum(lam_W, 0.0)
    return w, lam
  return None


def solve_floor_qp(g, c, A, h_mul: Callable[[np.ndarray], np.ndarray], *, tol: float = 1e-12):
  """delta minimizing g.delta + 1/2 delta^T H^-1 delta subject to c + A delta >= 0.

  H (applied by h_mul) is the quasi-Newton inverse-Hessian model, symmetric positive definite.
  With H = L L^T, u = L^T g and delta = L w the problem is min |w + u| s.t. (A L) w >= -c
  (equivalently the least-distance program of z = w + u). The active set comes from Lawson and
  Hanson's LDP through NNLS (finite, cannot cycle); the step is then computed exactly on that
  set by an orthogonal null-space projector (_refine_active_set), whose only cancellation is the
  unavoidable u - V V^T u: the step at a floor-bound point is the small difference of two
  O(|g|) vectors, and the NNLS augmented system alone lost far more digits than that.
  c >= 0 (a feasible point) makes delta = 0 feasible, and whenever delta != 0,
  g.delta = -delta^T H^-1 delta - mu.c < 0: a descent direction. With H = I and g = -d this is
  the Euclidean projection of d. Returns (delta, mu), mu >= 0 (delta = -H (g - A^T mu)).
  """
  g = np.asarray(g, dtype=np.float64).reshape(-1)
  c = np.asarray(c, dtype=np.float64).reshape(-1)
  m = int(c.size)
  Hg = np.asarray(h_mul(g), dtype=np.float64)
  if m == 0:
    return -Hg, np.zeros(0)
  A = np.asarray(A, dtype=np.float64).reshape(m, g.size)
  delta0 = -Hg
  if np.all(c + A @ delta0 >= -tol * (1.0 + np.abs(c))):
    return delta0, np.zeros(m)
  L = _chol_psd(_h_matrix(h_mul, g.size))
  u = L.T @ g
  G = A @ L
  z, lam = _ldp(G, G @ u - c)
  if z is None:
    if np.any(c < -tol * (1.0 + np.abs(c))):
      raise FloatingPointError("floor QP: the linearized constraints have no solution")
    ref = _refine_active_set(G, -c, u, np.flatnonzero(c <= tol * (1.0 + np.abs(c))))
    if ref is None:
      return np.zeros_like(g), np.zeros(m)
    w, lam = ref
    return _checked_floor_step(g, c, A, L @ w, lam, tol, Hg)
  W0 = np.flatnonzero(lam > 1e-12 * max(1.0, float(np.max(lam, initial=0.0))))
  ref = _refine_active_set(G, -c, u, W0)
  if ref is not None:
    w, lam = ref
    return _checked_floor_step(g, c, A, L @ w, lam, tol, Hg)
  return _checked_floor_step(g, c, A, L @ (z - u), lam, tol, Hg)


def _checked_floor_step(g, c, A, delta, lam, tol, Hg):
  """The QP result only if it is feasible for the linearization (to round-off) and not an
  ascent direction: the exact QP never is, so anything else is a numerical failure, raised for
  the driver's fallback. Round-off is measured on the scale of the unconstrained step Hg: at a
  floor-bound point delta is the small difference of two O(|Hg|) vectors (|g| ~ 3e4 of normal
  force against |delta| ~ 1e-8 at a constrained optimum), and a g.delta ~ 0 there is left to
  the driver's constrained-optimum test."""
  Hg_abs = np.abs(np.asarray(Hg, dtype=np.float64))
  slack = c + A @ delta
  scale = 1.0 + np.abs(c) + np.abs(A) @ (Hg_abs + np.abs(delta))
  if not np.all(np.isfinite(delta)) or np.any(slack < -1e-9 * scale):
    raise FloatingPointError(
      f"floor QP: the step violates its linearization by {float(-np.min(slack / scale)):.3e}")
  gdel = float(np.dot(g, delta))
  if gdel > 1e-9 * float(np.linalg.norm(g)) * (float(np.linalg.norm(Hg_abs)) + float(np.linalg.norm(delta))):
    raise FloatingPointError(f"floor QP: the step is an ascent direction (g.delta={gdel:.3e})")
  return delta, lam


def kkt_residual(g, A_active):
  """|P_K(-g)| for the cone K = {delta : A_active delta >= 0}: by Moreau, the residual of the
  nonnegative least squares min_{mu >= 0} |A_active^T mu - g| (rows scaled to unit length, which
  leaves the cone unchanged); |g| when there are no rows. Computed directly, never through
  solve_floor_qp: a fallback step there (delta = 0 on a degenerate NNLS) is safe for a step but
  would certify a false KKT point here. If NNLS itself fails, |g| (never a false certificate)."""
  from scipy.optimize import nnls

  g = np.asarray(g, dtype=np.float64).reshape(-1)
  A_active = np.asarray(A_active, dtype=np.float64).reshape(-1, g.size)
  gn = float(np.linalg.norm(g))
  if A_active.shape[0] == 0:
    return gn
  nrm = np.linalg.norm(A_active, axis=1)
  An = A_active[nrm > 0.0] / nrm[nrm > 0.0, None]
  if An.shape[0] == 0:
    return gn
  try:
    mu, res = nnls(An.T, g, maxiter=100 * (An.shape[0] + g.size))
  except Exception:
    return gn
  res = float(res)
  if not np.isfinite(res):
    return gn
  W = mu > 0.0
  if np.any(W):
    U, sv, _ = np.linalg.svd(An[W].T, full_matrices=False)
    U = U[:, sv > 1e-12 * max(1.0, float(sv[0]))]
    rv = float(np.linalg.norm(g - U @ (U.T @ g)))
    if abs(rv - res) <= 1e-9 * gn:
      return rv
  return res


_RANK_TOL = 1e-8


def rows_rank(rows) -> int:
  """The number of independent rows, by the rule of tangential."""
  rows = np.asarray(rows, dtype=np.float64)
  nrm = np.linalg.norm(rows, axis=1)
  rows = rows[nrm > 0.0] / nrm[nrm > 0.0, None]
  if rows.shape[0] == 0:
    return 0
  sv = np.linalg.svd(rows, compute_uv=False)
  return int(np.count_nonzero(sv > _RANK_TOL * float(sv[0])))


def tangential(g, rows):
  """g without its component in the span of rows (m, n); g itself when there are none."""
  g = np.asarray(g, dtype=np.float64).reshape(-1)
  rows = np.asarray(rows, dtype=np.float64).reshape(-1, g.size)
  nrm = np.linalg.norm(rows, axis=1)
  rows = rows[nrm > 0.0] / nrm[nrm > 0.0, None]
  if rows.shape[0] == 0:
    return g
  U, sv, _ = np.linalg.svd(rows.T, full_matrices=False)
  U = U[:, sv > _RANK_TOL * float(sv[0])]
  r = g - U @ (U.T @ g)
  return r - U @ (U.T @ r)


def _has_new_rows(lin_new, lin_old, *, rtol: float = 1e-9) -> bool:
  """Whether lin_new holds a (value, row) that lin_old lacks (rows compared to rtol)."""
  if lin_new is None or int(np.asarray(lin_new.c).size) == 0:
    return False
  if lin_old is None or int(np.asarray(lin_old.c).size) == 0:
    return True
  A_old = np.asarray(lin_old.A, dtype=np.float64)
  c_old = np.asarray(lin_old.c, dtype=np.float64)
  for c_i, a_i in zip(np.asarray(lin_new.c, dtype=np.float64), np.asarray(lin_new.A, dtype=np.float64)):
    tol = rtol * max(1.0, float(np.max(np.abs(a_i), initial=0.0)))
    same = (np.max(np.abs(A_old - a_i[None, :]), axis=1) <= tol) & (np.abs(c_old - c_i) <= 1e-11 * max(1.0, abs(float(c_i))))
    if not np.any(same):
      return True
  return False


def _merge_rows(lin_old, lin_new, *, rtol: float = 1e-9):
  """lin_old's rows plus the rows of lin_new it lacks (same comparison as _has_new_rows)."""
  if lin_old is None or int(np.asarray(lin_old.c).size) == 0:
    return lin_new
  A_old = np.asarray(lin_old.A, dtype=np.float64)
  c_old = np.asarray(lin_old.c, dtype=np.float64)
  keep_c, keep_A, keep_i = [], [], []
  for i, (c_i, a_i) in enumerate(zip(np.asarray(lin_new.c, dtype=np.float64),
                                     np.asarray(lin_new.A, dtype=np.float64))):
    tol = rtol * max(1.0, float(np.max(np.abs(a_i), initial=0.0)))
    same = (np.max(np.abs(A_old - a_i[None, :]), axis=1) <= tol) & (np.abs(c_old - c_i) <= 1e-11 * max(1.0, abs(float(c_i))))
    if not np.any(same):
      keep_c.append(c_i)
      keep_A.append(a_i)
      keep_i.append(i)
  if not keep_c:
    return lin_old
  keys = None
  if lin_old.keys is not None and lin_new.keys is not None:
    keys = list(lin_old.keys) + [lin_new.keys[i] for i in keep_i]
  return FloorLinearization(c=np.concatenate([c_old, np.asarray(keep_c)]),
                            A=np.vstack([A_old, np.asarray(keep_A)]), keys=keys)


def _is_ascent(g, d, Hg) -> bool:
  """Whether g.d is positive beyond round-off: g.d is computed from vectors of size |Hg| (the
  unconstrained step) that cancel at a floor-bound point, so its sign within 64 eps |g| (|Hg| +
  |d|) carries no information."""
  gd = float(np.dot(g, d))
  scale = float(np.linalg.norm(g)) * (float(np.linalg.norm(Hg)) + float(np.linalg.norm(d)))
  return gd > 64.0 * np.finfo(np.float64).eps * scale


def run_outer_bfgs(
  theta0,
  objective: Callable[[Any], tuple[float, Any, dict[str, Any]]],
  cfg: OuterBfgsConfig,
  *,
  log: Callable[..., None] | None = None,
  on_accept: Callable[[Any, float, Any, dict[str, Any]], None] | None = None,
  initial: tuple[float, Any, dict[str, Any]] | None = None,
  project_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
  floor: Any | None = None,
  h0: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
  report_initial: bool = True,
) -> OuterBfgsResult:
  """Minimize ``objective`` over the pytree ``theta0``.

  Args:
    theta0: initial flow parameters (any pytree of float arrays).
    objective: theta -> (F, grad_pytree, info). ``info`` is passed to
      ``on_accept`` and its float-valued entries are recorded in the history
      of accepted steps. Non-finite F is treated as a rejected trial.
    cfg: OuterBfgsConfig.
    log: logging callable (default logging.info).
    on_accept: called as on_accept(theta, F, grad, info) after every accepted
      step and once for the initial point (step 0).
    initial: optional precomputed (F, grad, info) at theta0 (saves one SCF).
    project_fn: optional (x_flat, v_flat) -> v_flat that removes directions the
      parametrization cannot really move along. Applied to every gradient and to
      every search direction, so the whole method runs inside the projected
      subspace. Used by the FDPW flow to kill the radial gauge direction of the
      certified-cap normalisation theta = v (1-delta)/(1-delta+S(v)), along which
      the map changes only by a factor ((1-delta)/(1-delta+S))^2 (1e-4 once the
      cap is saturated) while a quasi-Newton method, seeing a flat direction,
      takes 1/curvature-sized steps down it.
    floor: optional floor-constraint object with ``linearize(x_flat) ->
      FloorLinearization | None`` (the constraints near the floor at x, rows with c > 0
      allowed) and ``retract(x_flat) -> (x_flat | None, info)`` (x itself when it satisfies
      the true constraint, else a feasible point near it, None when there is none). See the
      module docstring.
    h0: optional symmetric positive definite matrix (flat parameter space), the shape of the
      starting inverse Hessian (its scale is set here); identity by default. Or a function of x
      that returns it (cfg.h0_every).
    report_initial: whether on_accept is called for the starting map (False when an earlier stage
      has reported it, as run_leading_block does).
  """
  h0_fn = h0 if callable(h0) else None
  h0 = None if h0 is None or h0_fn is not None else np.asarray(h0, dtype=np.float64)

  def _pre(v):
    return v if h0 is None else h0 @ v

  def _proj(x_flat, v_flat):
    if project_fn is None:
      return v_flat
    out = np.asarray(project_fn(x_flat, v_flat), dtype=np.float64)
    return out if np.all(np.isfinite(out)) else v_flat
  log = logging.info if log is None else log
  x, unravel = _ravel(theta0)
  n_evals = 0

  if initial is None:
    F, g_tree, info = objective(theta0)
    n_evals += 1
  else:
    F, g_tree, info = initial
  F = float(F)
  g, _ = _ravel(g_tree)
  g = _proj(x, g)
  if not np.isfinite(F) or not np.all(np.isfinite(g)):
    raise FloatingPointError("[outer_bfgs] non-finite objective or gradient at the initial map")

  hist: dict[str, list] = {
    "step": [0], "E": [F], "grad_norm": [float(np.linalg.norm(g))], "alpha": [None],
    "n_backtracks": [0], "n_expansions": [0], "trust": [float(cfg.max_step)], "memory": [0],
    "dE": [None], "n_scf_this_step": [0 if initial is not None else 1],
  }
  info_keys = [k for k, v in info.items() if isinstance(v, (int, float, np.floating, np.integer))]
  for k in info_keys:
    hist["info_" + k] = [float(info[k])]
  if on_accept is not None and report_initial:
    on_accept(theta0, F, g_tree, info)

  S: deque = deque(maxlen=int(cfg.memory))
  Y: deque = deque(maxlen=int(cfg.memory))
  _lin_cache: dict[str, Any] = {"x": None, "lin": None}

  def _linearize(xv):
    if floor is None:
      return None
    if _lin_cache["x"] is not None and np.array_equal(_lin_cache["x"], xv):
      return _lin_cache["lin"]
    lin = floor.linearize(xv)
    if lin is not None:
      lin = FloorLinearization(c=np.maximum(np.asarray(lin.c, dtype=np.float64).reshape(-1), 0.0),
                               A=np.asarray(lin.A, dtype=np.float64).reshape(-1, xv.size),
                               keys=getattr(lin, "keys", None))
    _lin_cache["x"], _lin_cache["lin"] = xv.copy(), lin
    return lin

  def _pgrad_norm(xv, gv) -> tuple[float, int]:
    """|P(-g)|: -g projected onto the cone of the constraints active at xv (KKT residual)."""
    lin = _linearize(xv)
    if lin is None or lin.c.size == 0:
      return float(np.linalg.norm(gv)), 0
    act = lin.c <= float(cfg.floor_active_tol)
    if not np.any(act):
      return float(np.linalg.norm(gv)), 0
    return kkt_residual(gv, lin.A[act]), int(np.sum(act))

  if floor is not None:
    hist["pgrad_norm"] = [_pgrad_norm(x, g)[0]]
    hist["floor_active"] = [_pgrad_norm(x, g)[1]]
  trust = float(cfg.max_step)
  n_stalls = 0
  stall_slopes: list = []
  stall_retracted = False
  stop_model_dec = None
  n_conv = 0
  stop_reason = "n_outer_cap"
  stop_step = 0
  log(
    "[outer_bfgs] start: F=%.8f |g|=%.4e n_params=%d memory=%d trust=%.3g c1=%.1e "
    "noise_tol=%.1e grad_tol=%.1e energy_tol=%.1e n_outer<=%d",
    F, float(np.linalg.norm(g)), x.size, cfg.memory, trust, cfg.c1, cfg.noise_tol,
    cfg.grad_tol, cfg.energy_tol, cfg.n_outer,
  )

  it = 0
  while it < int(cfg.n_outer):
    it += 1
    stop_step = it
    if h0_fn is not None and (h0 is None or (int(cfg.h0_every) > 0 and (it - 1) % int(cfg.h0_every) == 0)):
      h0 = np.asarray(h0_fn(x), dtype=np.float64)
    used_sd = False
    if len(S) > 0:
      d = -_two_loop(g, S, Y, h0)
    else:
      d = -_pre(g)
      used_sd = True
    gd = float(np.dot(g, d))
    if (not np.all(np.isfinite(d))) or gd >= 0.0:
      log("[outer_bfgs] step %d: non-descent direction (g.d=%.3e); memory reset", it, gd)
      S.clear()
      Y.clear()
      d = -_pre(g)
      used_sd = True
      gd = float(np.dot(g, d))
    d = _proj(x, d)
    gd = float(np.dot(g, d))
    dmax = float(np.max(np.abs(d))) if d.size else 0.0
    if dmax <= 0.0:
      stop_reason = "zero_gradient"
      log("[outer_bfgs] step %d: zero gradient; stopping", it)
      break
    if used_sd:
      d = d * (float(cfg.sd_step_frac) * trust / dmax)
    elif dmax > trust:
      d = d * (trust / dmax)
    gd = float(np.dot(g, d))
    n_floor_rows = 0
    floor_aug = 0
    stop_now = False
    binding: dict[str, Any] = {"A": np.zeros((0, x.size)), "keys": None}

    def _floor_step(lin_f):
      """(d, n_rows, stop): the step of the constrained quasi-Newton model for the linearization
      lin_f (min g.delta + 1/2 delta^T B delta under it, B the L-BFGS model; steepest descent
      scaled to the trust radius without memory), cut to the trust radius; or a stop reason.
      A Euclidean projection of the L-BFGS step is often not a descent direction on the floor;
      this step is, whenever it is not zero."""
      gmax = float(np.max(np.abs(_pre(g)))) if g.size else 0.0
      h_sd = float(cfg.sd_step_frac) * trust / gmax if gmax > 0 else 1.0
      if len(S) > 0:
        h_mul = lambda v: _two_loop(np.asarray(v, dtype=np.float64), S, Y, h0)
      else:
        h_mul = lambda v: h_sd * _pre(np.asarray(v, dtype=np.float64))
      def _sd_qp():
        try:
          return solve_floor_qp(g, lin_f.c, lin_f.A, lambda v: h_sd * _pre(np.asarray(v, dtype=np.float64)))
        except Exception as exc2:
          log("[outer_bfgs] step %d: projected steepest descent QP failed too (%s)", it, exc2)
          return None, None

      try:
        d_qp, mu_qp = solve_floor_qp(g, lin_f.c, lin_f.A, h_mul)
      except Exception as exc:
        log("[outer_bfgs] step %d: floor QP failed (%s); projected steepest descent, curvature "
            "memory reset", it, exc)
        d_qp, mu_qp = _sd_qp()
        S.clear()
        Y.clear()
        if d_qp is None:
          pgn_e, nact_e = _pgrad_norm(x, g)
          if pgn_e < float(cfg.grad_tol):
            log("[outer_bfgs] step %d: constrained optimum: |P(-g)|=%.3e < %.1e (%d active rows) "
                "at F=%.8f", it, pgn_e, cfg.grad_tol, nact_e, F)
            return None, 0, "constrained_optimum"
          return None, 0, "floor_qp_failed"
      Hg_k = np.asarray(h_mul(g), dtype=np.float64)
      tiny = 1e-12 * max(1.0, float(np.max(np.abs(Hg_k))))
      if (not np.all(np.isfinite(d_qp))) or not float(np.dot(g, d_qp)) < 0.0 or float(
          np.max(np.abs(d_qp), initial=0.0)) <= tiny:
        pgn_k, nact_k = _pgrad_norm(x, g)
        if pgn_k < float(cfg.grad_tol):
          log("[outer_bfgs] step %d: constrained optimum: |P(-g)|=%.3e < %.1e (%d active rows) "
              "at F=%.8f |g|=%.4e", it, pgn_k, cfg.grad_tol, nact_k, F, float(np.linalg.norm(g)))
          return None, 0, "constrained_optimum"
        log("[outer_bfgs] step %d: the quasi-Newton floor step is not a descent direction "
            "(|P(-g)|=%.3e); projected steepest descent, curvature memory reset", it, pgn_k)
        S.clear()
        Y.clear()
        d_qp, mu_qp = _sd_qp()
        if d_qp is None or (not np.all(np.isfinite(d_qp))) or _is_ascent(g, d_qp, h_sd * _pre(g)) or float(
            np.max(np.abs(d_qp), initial=0.0)) <= tiny:
          log("[outer_bfgs] step %d: no descent direction from the floor QP although "
              "|P(-g)|=%.3e; stopping", it, pgn_k)
          return None, 0, "floor_qp_failed"
      n_rows = int(np.sum(mu_qp > 1e-10 * max(1.0, float(np.max(mu_qp, initial=0.0)))))
      if bool(cfg.lagrangian_pairs):
        W = np.flatnonzero(mu_qp > 1e-10 * max(1.0, float(np.max(mu_qp, initial=0.0))))
        binding["A"] = np.asarray(lin_f.A, dtype=np.float64).reshape(-1, g.size)[W]
        binding["keys"] = None if lin_f.keys is None else [lin_f.keys[int(i)] for i in W]
      dmax_q = float(np.max(np.abs(d_qp))) if d_qp.size else 0.0
      if dmax_q > trust:
        d_qp = d_qp * (trust / dmax_q)
      return d_qp, n_rows, None

    if floor is not None:
      lin = _linearize(x)
      if lin is not None and lin.c.size:
        d_f, n_floor_rows, stop_f = _floor_step(lin)
        if stop_f is not None:
          stop_reason = stop_f
          break
        gd_free = gd
        d = d_f
        gd = float(np.dot(g, d))
        if n_floor_rows:
          log("[outer_bfgs] step %d: quasi-Newton step constrained by %d floor rows (slope "
              "%.3e unconstrained, %.3e taken)", it, n_floor_rows, gd_free, gd)
    dmax_used = float(np.max(np.abs(d)))

    alpha = 1.0
    accepted = False
    n_bt = 0
    n_scf_this = 0
    min_abs_dF = np.inf
    F_t = g_t_tree = info_t = None
    x_t = x
    step_retracted = False
    extra_trials: list = []
    n_growth_refused = 0
    def _try_grow(x_trial):
      """Grow the active set from a trial that crossed the floor (cumulative within the step):
      Kelley cuts at the points it violates, merged with every row already held. Returns the new
      (d, n_rows, stop) or None when nothing new was added."""
      nonlocal floor_aug, n_growth_refused
      if not (floor_aug < int(cfg.floor_max_augment) and n_growth_refused < int(cfg.floor_max_augment)):
        return None
      extra_trials.append(np.array(x_trial, copy=True))
      try:
        lin_aug = floor.linearize(x, extra_x=list(extra_trials))
      except TypeError:
        lin_aug = None
      lin_now = _linearize(x)
      if lin_aug is not None:
        lin_aug = FloorLinearization(
          c=np.maximum(np.asarray(lin_aug.c, dtype=np.float64).reshape(-1), 0.0),
          A=np.asarray(lin_aug.A, dtype=np.float64).reshape(-1, x.size),
          keys=getattr(lin_aug, "keys", None))
      if lin_aug is None or not _has_new_rows(lin_aug, lin_now):
        extra_trials.pop()
        n_growth_refused += 1
        return None
      merged = _merge_rows(lin_now, lin_aug)
      floor_aug += 1
      _lin_cache["x"], _lin_cache["lin"] = x.copy(), merged
      n_now = 0 if lin_now is None else int(lin_now.c.size)
      d_f, n_rows_f, stop_f = _floor_step(merged)
      return d_f, n_rows_f, stop_f, n_now, int(merged.c.size)

    while n_bt <= int(cfg.max_backtracks):
      x_t = x + alpha * d
      x_raw = x_t
      retracted = False
      if floor is not None:
        max_dist = float(cfg.retract_frac) * max(alpha * dmax_used, float(cfg.min_step))
        try:
          x_r, _rinfo = floor.retract(x_t, max_dist=max_dist)
        except TypeError:
          x_r, _rinfo = floor.retract(x_t)
        far = x_r is not None and float(np.max(np.abs(np.asarray(x_r).reshape(x.shape) - x_t))) > max_dist
        if x_r is None or far:
          gr = _try_grow(x_t)
          if gr is not None:
            d_f, n_floor_rows, stop_f, n_was, n_new = gr
            if stop_f is not None:
              stop_reason = stop_f
              stop_now = True
              break
            log("[outer_bfgs] step %d: trial alpha=%.5f crossed the floor outside the linearized "
                "points; active set grown %d -> %d rows (%d binding), step solved again", it,
                alpha, n_was, n_new, n_floor_rows)
            d = d_f
            gd = float(np.dot(g, d))
            dmax_used = float(np.max(np.abs(d)))
            alpha = 1.0
            continue
          F_t = float("inf")
          n_bt += 1
          log("[outer_bfgs] step %d: trial alpha=%.5f %s; next alpha=%.5f", it, alpha,
              "has no feasible retraction" if x_r is None else "needs a retraction larger than "
              "the step", 0.5 * alpha)
          alpha *= 0.5
          if alpha * dmax_used < float(cfg.min_step):
            break
          continue
        x_r = np.asarray(x_r, dtype=np.float64).reshape(x.shape)
        retracted = not np.array_equal(x_r, x_t)
        step_retracted = step_retracted or retracted
        if retracted and not float(np.dot(g, x_r - x)) < 0.0:
          gr = _try_grow(x_raw)
          if gr is not None:
            d_f, n_floor_rows, stop_f, n_was, n_new = gr
            if stop_f is not None:
              stop_reason = stop_f
              stop_now = True
              break
            log("[outer_bfgs] step %d: trial alpha=%.5f retracts to a first-order ascent; active "
                "set grown %d -> %d rows (%d binding), step solved again", it, alpha, n_was, n_new,
                n_floor_rows)
            d = d_f
            gd = float(np.dot(g, d))
            dmax_used = float(np.max(np.abs(d)))
            alpha = 1.0
            continue
          n_bt += 1
          log("[outer_bfgs] step %d: trial alpha=%.5f is a first-order ascent after its "
              "retraction (g.dx=%.3e); not evaluated, next alpha=%.5f", it, alpha,
              float(np.dot(g, x_r - x)), 0.5 * alpha)
          alpha *= 0.5
          if alpha * dmax_used < float(cfg.min_step):
            break
          continue
        x_t = x_r
        if hasattr(floor, "commit"):
          floor.commit(_rinfo)
      F_t, g_t_tree, info_t = objective(unravel(x_t))
      n_evals += 1
      n_scf_this += 1
      F_t = float(F_t)
      bound = F + float(cfg.c1) * float(np.dot(g, x_t - x)) + _noise_of(info_t, cfg)
      if np.isfinite(F_t) and F_t <= bound:
        accepted = True
        break
      if retracted and floor is not None:
        gr = _try_grow(x_raw)
        if gr is not None:
          d_f, n_floor_rows, stop_f, n_was, n_new = gr
          if stop_f is not None:
            stop_reason = stop_f
            stop_now = True
            break
          log("[outer_bfgs] step %d: trial alpha=%.5f was retracted and rejected (dF=%+.3e); "
              "active set grown %d -> %d rows (%d binding), step solved again", it, alpha,
              F_t - F, n_was, n_new, n_floor_rows)
          d = d_f
          gd = float(np.dot(g, d))
          dmax_used = float(np.max(np.abs(d)))
          alpha = 1.0
          continue
      n_bt += 1
      if np.isfinite(F_t) and not retracted:
        min_abs_dF = min(min_abs_dF, abs(F_t - F))
      frac = 0.5
      if bool(cfg.interpolate) and np.isfinite(F_t):
        denom = 2.0 * (F_t - F - gd * alpha)
        if denom > 0.0:
          a_star = -gd * alpha * alpha / denom
          frac = float(np.clip(a_star / alpha, float(cfg.bt_min_frac), float(cfg.bt_max_frac)))
      log(
        "[outer_bfgs] step %d: trial alpha=%.5f rejected (F=%.8f > bound %.8f, dF=%+.3e); "
        "next alpha=%.5f", it, alpha, F_t, bound, F_t - F, alpha * frac,
      )
      alpha *= frac
      if alpha * dmax_used < float(cfg.min_step):
        log(
          "[outer_bfgs] step %d: trial step below min_step (%.2e < %.1e); giving up on this "
          "direction", it, alpha * dmax_used, float(cfg.min_step),
        )
        break

    if stop_now:
      break
    if not accepted:
      gn_stall = float(np.linalg.norm(g)) if floor is None else _pgrad_norm(x, g)[0]
      _floor = max(float(cfg.energy_tol), float(cfg.noise_tol))
      if gn_stall < float(cfg.grad_tol) or (floor is None and min_abs_dF < _floor):
        stop_reason = "converged"
        log(
          "[outer_bfgs] step %d: line search cannot improve on the noise floor "
          "(min|dF|=%.3e < %.1e or |g|=%.3e < %.1e); converged at F=%.8f",
          it, min_abs_dF, _floor, gn_stall, cfg.grad_tol, F,
        )
        break
      n_stalls += 1
      stall_slopes.append(abs(float(gd)))
      stall_retracted = stall_retracted or step_retracted
      if n_stalls >= 2:
        S.clear()
        Y.clear()
      trust = max(trust * float(cfg.trust_shrink), float(cfg.min_step))
      if n_stalls > int(cfg.max_stalls) or trust <= float(cfg.min_step) * (1.0 + 1e-12):
        stop_reason = (
          "trust_radius_collapsed" if trust <= float(cfg.min_step) * (1.0 + 1e-12)
          else "line_search_stalled_twice"
        )
        if (floor is not None and stall_slopes and not stall_retracted
            and max(stall_slopes) < 0.1 * float(cfg.energy_tol)):
          stop_model_dec = float(max(stall_slopes))
          stop_reason = "converged"
          log(
            "[outer_bfgs] step %d: converged (noise-limited): every one of %d stalled retries "
            "predicted a decrease < %.1e (max %.3e) and no trial needed a retraction; F=%.8f",
            it, n_stalls, 0.1 * float(cfg.energy_tol), stop_model_dec, F,
          )
          break
        log(
          "[outer_bfgs] step %d: line search stalled %d time(s) in a row (%s); stopping at "
          "F=%.8f |g|=%.4e", it, n_stalls, stop_reason, F, float(np.linalg.norm(g)),
        )
        break
      log(
        "[outer_bfgs] step %d: line search stalled (%d trials, %d in a row); memory %s, "
        "trust radius -> %.3g", it, n_scf_this, n_stalls,
        "kept (%d pairs)" % len(S) if n_stalls < 2 else "reset", trust,
      )
      hist["step"].append(it)
      hist["E"].append(F)
      hist["grad_norm"].append(float(np.linalg.norm(g)))
      hist["alpha"].append(0.0)
      hist["n_backtracks"].append(n_bt)
      hist["n_expansions"].append(0)
      hist["trust"].append(trust)
      hist["memory"].append(len(S))
      hist["dE"].append(0.0)
      hist["n_scf_this_step"].append(n_scf_this)
      if floor is not None:
        pgn_s, nact_s = _pgrad_norm(x, g)
        hist["pgrad_norm"].append(pgn_s)
        hist["floor_active"].append(nact_s)
      for k in info_keys:
        hist["info_" + k].append(float(info[k]))
      continue

    n_exp = 0
    if n_bt == 0 and int(cfg.max_expansions) > 0 and n_floor_rows == 0:
      while n_exp < int(cfg.max_expansions):
        g_t_now = _proj(x + alpha * d, _ravel(g_t_tree)[0])
        gd_t = float(np.dot(g_t_now, d))
        if not (np.isfinite(gd_t) and gd_t < float(cfg.c2) * gd):
          break
        alpha_new = 2.0 * alpha
        if alpha_new * float(np.max(np.abs(d))) > trust * (1.0 + 1e-12):
          break
        x_e = x + alpha_new * d
        if floor is not None:
          try:
            x_er, _ = floor.retract(x_e, max_dist=0.0)
          except TypeError:
            x_er, _ = floor.retract(x_e)
          if x_er is None or not np.array_equal(np.asarray(x_er).reshape(x.shape), x_e):
            log("[outer_bfgs] step %d: expansion alpha=%.3f would cross the floor; keeping "
                "alpha=%.3f", it, alpha_new, alpha)
            break
        F_e, g_e_tree, info_e = objective(unravel(x_e))
        n_evals += 1
        n_scf_this += 1
        n_exp += 1
        F_e = float(F_e)
        bound_e = F + float(cfg.c1) * alpha_new * gd + _noise_of(info_e, cfg)
        g_e_ok = g_e_tree is not None and bool(np.all(np.isfinite(_ravel(g_e_tree)[0])))
        if np.isfinite(F_e) and F_e <= bound_e and F_e < F_t and g_e_ok:
          log(
            "[outer_bfgs] step %d: expansion alpha=%.3f accepted (F=%.8f < %.8f)",
            it, alpha_new, F_e, F_t,
          )
          alpha, F_t, g_t_tree, info_t = alpha_new, F_e, g_e_tree, info_e
          x_t = x_e
        else:
          log(
            "[outer_bfgs] step %d: expansion alpha=%.3f rejected (F=%.8f); keeping alpha=%.3f",
            it, alpha_new, F_e, alpha,
          )
          break

    s = (x_t - x) if floor is not None else alpha * d
    g_t = _proj(x + s, _ravel(g_t_tree)[0])
    if not np.all(np.isfinite(g_t)):
      stop_reason = "nonfinite_gradient"
      log("[outer_bfgs] step %d: non-finite gradient at the accepted point; stopping at the "
          "previous map F=%.8f", it, F)
      break
    y = g_t - g
    if bool(cfg.lagrangian_pairs) and binding["A"].shape[0]:
      A_t = binding["A"]
      if binding["keys"] is not None and hasattr(floor, "rows_at"):
        A_t = np.asarray(floor.rows_at(x + s, binding["keys"]), dtype=np.float64).reshape(-1, x.size)
      if np.all(np.isfinite(A_t)) and rows_rank(A_t) == rows_rank(binding["A"]):
        y = tangential(g_t, A_t) - tangential(g, binding["A"])
      else:
        y = np.full_like(g, np.nan)
    sy = float(np.dot(s, y))
    if np.all(np.isfinite(y)) and sy > float(cfg.curvature_eps) * float(
      np.linalg.norm(s) * np.linalg.norm(y)
    ):
      S.append(s)
      Y.append(y)
    else:
      log("[outer_bfgs] step %d: curvature pair skipped (s.y=%.3e)", it, sy)
    dF = F_t - F
    if n_bt == 0:
      trust = min(trust * float(cfg.trust_grow), float(cfg.max_step))
    else:
      trust = float(np.clip(2.0 * alpha * dmax_used, float(cfg.min_step), float(cfg.max_step)))
    n_stalls = 0
    stall_slopes = []
    stall_retracted = False
    x, F, g, info = x + s, F_t, g_t, info_t
    gn = float(np.linalg.norm(g))
    if floor is not None:
      pgn, n_act = _pgrad_norm(x, g)
      hist["pgrad_norm"].append(pgn)
      hist["floor_active"].append(n_act)
    hist["step"].append(it)
    hist["E"].append(F)
    hist["grad_norm"].append(gn)
    hist["alpha"].append(alpha)
    hist["n_backtracks"].append(n_bt)
    hist["n_expansions"].append(n_exp)
    hist["trust"].append(trust)
    hist["memory"].append(len(S))
    hist["dE"].append(dF)
    hist["n_scf_this_step"].append(n_scf_this)
    for k in info_keys:
      hist["info_" + k].append(float(info.get(k, np.nan)))
    log(
      "[outer_bfgs] step %d: accepted alpha=%.4f (%d backtracks) F=%.8f dF=%+.3e |g|=%.4e "
      "max|s|=%.3e memory=%d", it, alpha, n_bt, F, dF, gn, float(np.max(np.abs(s))), len(S),
    )
    if on_accept is not None:
      on_accept(unravel(x), F, g_t_tree, info)

    gn_test = gn if floor is None else hist["pgrad_norm"][-1]
    if gn_test < float(cfg.grad_tol) and abs(dF) < float(cfg.energy_tol):
      n_conv += 1
    else:
      n_conv = 0
    if n_conv >= 2:
      stop_reason = "converged"
      log(
        "[outer_bfgs] converged at step %d: %s=%.4e < %.1e and |dF|=%.3e < %.1e on two "
        "consecutive accepted steps", it, "|g|" if floor is None else "|P(-g)|", gn_test,
        cfg.grad_tol, abs(dF), cfg.energy_tol,
      )
      break
    if window_converged(hist["E"], cfg.window_tol, cfg.window_frac, cfg.window_min):
      stop_reason = "window_converged"
      _w = max(int(cfg.window_min), int(float(cfg.window_frac) * (len(hist["E"]) - 1)), 1)
      log(
        "[outer_bfgs] window converged at step %d: the last %d steps lowered F by %.3e < %.3e",
        it, _w, hist["E"][-1 - _w] - hist["E"][-1], float(cfg.window_tol),
      )
      break

  stop_pgn = None
  if floor is not None:
    try:
      stop_pgn = float(_pgrad_norm(x, g)[0])
    except Exception:
      stop_pgn = None
  return OuterBfgsResult(
    theta=unravel(x),
    energy=F,
    grad_norm=float(np.linalg.norm(g)),
    stop_step=stop_step,
    stop_reason=stop_reason,
    n_objective_evals=n_evals,
    history=hist,
    stop_pgrad_norm=stop_pgn,
    stop_model_decrease=stop_model_dec,
  )


__all__ = [
  "FloorLinearization",
  "OuterBfgsConfig",
  "OuterBfgsResult",
  "kkt_residual",
  "run_outer_bfgs",
  "solve_floor_qp",
  "trial_scf_tolerances",
  "window_converged",
]


def run_leading_block(
  theta0: Any,
  m: int,
  objective: Callable[[Any], tuple[float, Any, dict]],
  cfg: OuterBfgsConfig,
  *,
  on_accept: Callable[[Any, float, Any, dict], None] | None = None,
  initial: tuple[float, Any, dict] | None = None,
  floor: Any | None = None,
  h0: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
  log: Callable[..., None] | None = None,
):
  """run_outer_bfgs on the first m entries of the flat parameter vector, the others fixed.

  Used for a layered map whose later layers are zero: the first stage optimizes the first layer
  alone, i.e. the one-layer map, without a program of its own. objective, on_accept and initial are
  those of the full problem; floor and h0 act on the m leading entries. Returns (theta, last, res):
  the full parameters, the accepted (F, full gradient, info) to start the next stage from, and the
  OuterBfgsResult of this one."""
  x0, unravel = _ravel(theta0)
  m = int(m)
  if not 0 < m < x0.size:
    raise ValueError(f"run_leading_block: m must be in (0, {x0.size}), got {m}")
  tail = x0[m:].copy()

  def full(z):
    return unravel(np.concatenate([np.asarray(z, dtype=np.float64).reshape(-1), tail]))

  def head(g_tree):
    return None if g_tree is None else _ravel(g_tree)[0][:m]

  def objective_m(z):
    F, g_tree, info = objective(full(z))
    return F, head(g_tree), dict(info, full_grad=g_tree)

  last: dict[str, Any] = {}

  def on_accept_m(z, F, _g, info):
    last["v"] = (float(F), info["full_grad"], {k: v for k, v in info.items() if k != "full_grad"})
    if on_accept is not None:
      on_accept(full(z), F, info["full_grad"], last["v"][2])

  init_m = None if initial is None else (initial[0], head(initial[1]), dict(initial[2], full_grad=initial[1]))
  res = run_outer_bfgs(x0[:m].copy(), objective_m, cfg, on_accept=on_accept_m, initial=init_m,
                       floor=floor, h0=h0, log=log)
  return full(res.theta), last["v"], res
