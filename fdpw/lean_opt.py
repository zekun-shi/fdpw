"""Minimization over the parameters z of a layered map under the compression limit.

Limit      sigma_min(dr/dxi A^-1) >= floor on the product grid, linearized at its lowest points;
minimize   sequential quadratic programming with a trust region. The quadratic model is the curvature
           of the truncation error (lean_map.make_metric) corrected by secant pairs of the
           Lagrangian; the length of a step is the root mean square, over the electrons, of the
           phase by which it moves the shortest plane wave of the basis.
"""

from __future__ import annotations

from collections import deque
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from fdpw import lean
from fdpw.lean_compile import Compiled, Job, to_device


class Rows(NamedTuple):
  """Linearized limit at a map: |X_p u| for the points p and directions u, and its derivative."""
  low: float
  c: Any
  A: Any
  key: Any
  u: Any
  mats: Any


def _lowest(t, count: int, groups: int = 1024):
  """Indices of the `count` lowest values of t: the lowest of every group of 1 in `groups`, ranked by counting
  who is lower. Two of the lowest may share a group, then one is missed. (The kernels of jax.lax.top_k are compiled by
  the driver at the first run, 0.09 s.)"""
  rows = -(-t.size // groups)
  t = jnp.concatenate([t, jnp.full(rows * groups - t.size, jnp.inf, t.dtype)]).reshape(rows, groups)
  i, t, k = jnp.argmin(t, axis=0), jnp.min(t, axis=0), jnp.arange(groups)
  rank = jnp.sum((t[None] < t[:, None]) | (t[None] == t[:, None]) & (k[None] < k[:, None]), axis=1)
  return jnp.sum(jnp.where(rank[None] == jnp.arange(count)[:, None], i * groups + k, 0), axis=1)


class Limit:
  """The compression limit of maps of one Problem."""

  def __init__(self, q, layers: int, floor: float, *, points: int = 32, window: float = 0.02, margin: float = 1e-9):
    self.shape = (int(layers), int(q.S["M"]["Vr"].shape[0]))
    self.n, self.floor, self.window, self.margin = self.shape[0] * self.shape[1], float(floor), window, margin
    F, inv = q.F, np.asarray(q.orb.inv).reshape((q.F,) * 3)
    u = np.stack(np.unravel_index(q.orb.rep, (F,) * 3), axis=-1)
    e = np.eye(3, dtype=int)
    nb = np.stack([inv[tuple(np.mod(u + s * e[a], F).T)] for a in range(3) for s in (1, -1)])
    K, Vr, Vi = (np.asarray(q.S["M"][k]) for k in ("K", "Vr", "Vi"))
    r, s = K[:9, None, :Vr.shape[1]], K[:9, None, Vr.shape[1]:]
    D = np.concatenate([r * Vr + s * Vi, s * Vr - r * Vi], axis=2).reshape(-1, 2 * Vr.shape[1])
    self.const = {"M": q.S["M"], "x": q.orb.xi(), "nb": nb.astype(np.int32), "w": q.orb.size / F ** 3, "D": D}
    half, shape, self.probe = int(points) // 2, self.shape, np.cos(np.arange(self.n) + 1.0)

    def lowest(c, z):
      """min sigma_min; the volume of the cell from det X, which is 1 for a map that the grid resolves; and at the
      points of the lowest local minima of sigma_min and the lowest other points: index, sigma_min, X, and for
      each layer the derivatives of its potential and those of the second and first ones by its parameters. In
      one array."""
      M, th = c["M"], z.reshape(shape)
      X, y, _ = lean.deformation(th, M, c["x"])
      det = lean._det(X)
      s = lean.sigma_min(X) * jnp.sign(det)
      local, t = jnp.all(s[None] <= s[c["nb"]], axis=0), s.astype(jnp.float32)
      a = _lowest(jnp.where(local, t, 1e3), half)
      i = jnp.concatenate([a, _lowest(t.at[a].set(1e3), half)])
      ph = M["n"] @ y[:, :, i].transpose(1, 2, 0).reshape(3, -1)
      a, b = jnp.tile((th @ M["Vr"]).T, (1, 2 * half)), jnp.tile((th @ M["Vi"]).T, (1, 2 * half))
      waves = jnp.concatenate([jnp.cos(ph), jnp.sin(ph)])
      u, v = waves[:ph.shape[0]], waves[ph.shape[0]:]
      p = M["K"] @ jnp.concatenate([a * u - b * v, a * v + b * u])
      return jnp.concatenate([jnp.stack([jnp.min(s), c["w"] @ det]), i.astype(s.dtype), s[i], X.reshape(9, -1)[:, i].T.reshape(-1),
                              p.T.reshape(-1), (waves.T @ c["D"].T).reshape(-1)])

    self.f, self.points = Compiled(lowest), 2 * half

  def job(self) -> Job:
    return Job(self.f, (self.const, np.zeros(self.n)))

  def to_device(self):
    to_device(self.const)

  def launch(self, z):
    """The array that __call__ takes apart, on its way."""
    return self.f(self.const, z)

  def __call__(self, z, launched=None) -> Rows:
    out, p, (layers, stars) = np.asarray(self.launch(z) if launched is None else launched), self.points, self.shape
    (low, vol), i, s, X, P, D = np.split(out, 2 + np.cumsum([0, p, p, 9 * p, 27 * p * layers]))
    if not low >= 0.0 or abs(vol - 1.0) > 0.02:
      return Rows(-np.inf, None, None, None, None, None)
    mats = i, X, P, D = i.astype(int), X.reshape(p, 3, 3), P.reshape(p, layers, 27), D.reshape(p, layers, 9, stars)
    near = np.flatnonzero(s < self.floor + self.window)
    if near.size == 0:
      return Rows(float(low), np.zeros(0), np.zeros((0, self.n)), np.zeros(0, int), np.zeros((0, 3)), mats)
    _, V = np.linalg.eigh(np.swapaxes(X[near], 1, 2) @ X[near])
    v = np.swapaxes(V, 1, 2)
    pairs = [(v[:, a] + s * v[:, b]) / np.sqrt(2.0) for a, b in ((0, 1), (0, 2), (1, 2)) for s in (1, -1)]
    U = np.concatenate([v, np.stack(pairs, axis=1)], axis=1)
    val = np.linalg.norm(U @ np.swapaxes(X[near], 1, 2), axis=2)
    p, d = np.nonzero(val < self.floor + self.window)
    c, u, p = val[p, d], U[p, d], near[p]
    A = self.derivative(mats, p, u)
    keep = np.unique(np.round(c, 9) + 1e3j * np.round(A @ self.probe, 9), return_index=True)[1]
    return Rows(float(low), c[keep] - self.floor, A[keep], i[p[keep]], u[keep], mats)

  @staticmethod
  def derivative(mats, at, u):
    """(m, n): d|X u|/dz for the lowest points `at` (m,) and directions u (m, 3), backwards through the layers."""
    _, _, P, D = mats
    P, X, before = P[at], np.broadcast_to(np.eye(3), (at.size, 3, 3)), []
    second = P[:, :, lean._S9].reshape(at.size, -1, 3, 3)
    m = second + np.eye(3)
    for l in range(m.shape[1]):
      before.append(np.swapaxes(X, 1, 2))
      X = m[:, l] @ X
    Xu = X @ u[:, :, None]
    dX, dy, out = Xu / np.linalg.norm(Xu, axis=1, keepdims=True) * u[:, None], np.zeros((at.size, 1, 3)), []
    a, b = np.asarray(lean.SYM).T
    for l in reversed(range(m.shape[1])):
      E = dX @ before[l]
      d = ((E[:, a, b] + E[:, b, a]) * np.asarray([0.5, 1.0, 1.0, 0.5, 1.0, 0.5]))[:, None]
      out.append((np.concatenate([d, dy], axis=2) @ D[at, l])[:, 0])
      dX, dy = m[:, l] @ dX, dy + dy @ second[:, l] + d @ P[:, l, 9:].reshape(-1, 6, 3)
    return np.concatenate(out[::-1], axis=1)

  def restore(self, z, root, slack: float = 0.0, launched=None, tries: int = 6):
    """(z', rows at z') with z' on the allowed side, or not more than `slack` off it, from steps of least length in
    the norm H^-1, H = root root^T."""
    for _ in range(tries):
      r = self(z, launched)
      launched = None
      if r.low >= self.floor - slack:
        return z, r
      if r.c is None:
        return None, r
      R = r.A @ root
      m = _multipliers(R @ R.T, self.margin - r.c)
      if m is None:
        return None, r
      z = z + root @ (R.T @ m)
    return None, r

  def follow(self, old: Rows, act, new: Rows):
    """Derivatives at the map of `new` of the constraints `act` of `old`: same point, and the singular
    direction there that continues the old one. None when a point is no longer among the lowest."""
    i, X = new.mats[:2]
    at, u = np.empty(len(act), dtype=int), np.empty((len(act), 3))
    for k, a in enumerate(act):
      p = np.flatnonzero(i == old.key[a])
      if p.size == 0:
        return None
      at[k] = p = p[0]
      w, V = np.linalg.eigh(X[p].T @ X[p])
      t = V.T @ old.u[a]
      same = np.abs(w - w[np.argmax(np.abs(t))]) < 1e-6 * w[-1]
      v = V[:, same] @ t[same]
      u[k] = v / np.linalg.norm(v)
    return self.derivative(new.mats, at, u)


def _multipliers(M, b):
  """m >= 0 with s = M m - b >= 0 and m . s = 0 for a positive semidefinite M: the multipliers of the rows of a
  quadratic program, by the active sets of Lawson and Hanson. None where the rows contradict each other."""
  n, scale = b.size, np.sqrt(np.maximum(np.diag(M), 1e-300))
  M, b = M / np.outer(scale, scale) + 1e-12 * np.eye(n), b / scale
  m, on, size = np.zeros(n), np.zeros(n, dtype=bool), float(np.max(np.abs(b), initial=1e-300))
  for _ in range(4 * n + 20):
    r = np.where(on, -np.inf, b - M @ m)
    if np.max(r, initial=-np.inf) <= 1e-10 * size:
      return m / scale if np.max(m, initial=0.0) < 1e8 * size else None
    on[np.argmax(r)] = True
    while on.any():
      new = np.zeros(n)
      new[on] = np.linalg.solve(M[np.ix_(on, on)], b[on])
      out = on & (new <= 0.0)
      if not out.any():
        m = new
        break
      m = m + np.min(m[out] / (m[out] - new[out])) * (new - m)
      on &= m > 1e-15 * np.max(m, initial=0.0)
      m[~on] = 0.0
  return None


class _Model:
  """The curvature model of `minimize` in the span P: B = (G + G^T) / 2 + mu W with a BFGS update for every pair
  (s, y), oldest first; a pair of too little curvature is damped to the fraction `damp` of the model's (Powell)."""

  def __init__(self, P, mu: float, memory: int, damp: float = 0.2):
    self.P, self.mu, self.damp, self.pairs, self.key = P, mu, damp, deque(maxlen=int(memory)), None

  def base(self, GW):
    """New G and W, unless they are the last ones."""
    if GW is self.key:
      return
    self.key, (G, W) = GW, (self.P.T @ np.asarray(x) @ self.P for x in GW)
    self.W = W + 1e-3 * float(np.trace(W)) / W.shape[0] * np.eye(W.shape[0])
    self.B = 0.5 * (G + G.T) + self.mu * self.W
    self.root = np.linalg.inv(np.linalg.cholesky(self.W)).T
    for pair in self.pairs:
      self._update(*pair)

  def add(self, s, y):
    full = len(self.pairs) == self.pairs.maxlen
    self.pairs.append((s, y))
    if full:
      key, self.key = self.key, None
      self.base(key)
    else:
      self._update(s, y)

  def _update(self, s, y):
    Bs = self.B @ s
    sBs, sy = float(s @ Bs), float(s @ y)
    if not (sBs > 0.0 and np.isfinite(sy)):
      return
    if sy < self.damp * sBs:
      t = (1.0 - self.damp) * sBs / (sBs - sy)
      y = t * y + (1.0 - t) * Bs
      sy = float(s @ y)
    self.B = self.B - np.outer(Bs, Bs) / sBs + np.outer(y, y) / sy


def _step(g, model, c, A, radius):
  """(d, multipliers of the rows, root, shift): min g.d + d.B.d / 2 with c + A d >= 0 and |d|_W about radius
  at most, by a shift of B along W; shift 0: the radius does not hold the step. root root^T = (B + shift W)^-1. None
  if the rows contradict each other."""
  lam, Q = np.linalg.eigh(model.root.T @ model.B @ model.root)
  lam, S = np.maximum(lam, 1e-12 * lam[-1]), model.root @ Q
  gy, Ay = S.T @ g, A @ S
  length = lambda t: float(np.linalg.norm(gy / (lam + t)))

  def solve(t):
    w = 1.0 / (lam + t)
    m = _multipliers((Ay * w) @ Ay.T, Ay @ (w * gy) - c) if c.size else np.zeros(0)
    return None if m is None else (w * (Ay.T @ m - gy), m, t)

  t, least = 0.0, 1e-9 * float(lam[-1])
  if length(0.0) > radius:
    lo, hi = least, float(np.linalg.norm(gy)) / radius
    while hi > 1.2 * lo:
      t = np.sqrt(lo * hi)
      lo, hi = (t, hi) if length(t) > radius else (lo, t)
    t = hi
  lo, hi, r = 0.0, np.inf, None
  for _ in range(10):
    r = solve(t)
    if r is None:
      return None
    size = float(np.linalg.norm(r[0]))
    if size > 1.4 * radius:
      lo = t
    elif t > 0.0 and size < 0.7 * radius:
      hi = t
    else:
      break
    if lo > 0.0 and hi < np.inf:
      t = np.sqrt(lo * hi)
    elif hi < np.inf:
      t = 0.1 * hi if hi > least else 0.0
    else:
      t = max(10.0 * lo, least)
    if hi < 1.1 * lo:
      break
  y, m, t = r
  return S @ y, m, S / np.sqrt(lam + t), t


def minimize(obj, limit, z, *, steps: int = 300, eta: float = 0.1, mu: float = 1e-3, memory: int = 40,
             radius: float = 0.3, slack: float = 0.0, stop=None, span=None, log=None):
  """(z, F, history, report) of min F(z) under the limit. report: accepted steps, trials, those that failed or did not
  lower F, and what ended the loop: "stop", the test; "steps", their number; "no step", none was found.

  obj.trial(z, e_tol, launched) -> (F, dF/dz, state) solves the problem at z to an energy error of about e_tol, F not
  finite when that fails;
  obj.accept(state) makes it the start of the next ones; obj.curvature(state) -> (G, W): the curvature
  model and the measure of a step, both quadratic forms. span: orthonormal columns, the directions in which z
  varies (all). radius: first bound of the length of a step. stop(history, held) -> bool, held: the bound
  shortened the last step.

  slack: maps may be this much below the limit on the way, not at the end. A step is then allowed most of the
  time, and obj.launch(z) starts the work for it before the limit is known."""
  z = np.array(z, dtype=np.float64).reshape(-1)
  P = np.eye(limit.n) if span is None else np.asarray(span)
  F, g, state = obj.trial(z, None)
  if not np.isfinite(F):
    raise RuntimeError("no solution at the first map")
  obj.accept(state)
  g, rows, model = P.T @ g, limit(z), _Model(P, mu, memory)
  hist, reason, root, trials, bad = [F], "steps", P, 0, 0
  for it in range(1, int(steps) + 1):
    model.base(obj.curvature(state))
    done = False
    for trial in range(10):
      r = _step(g, model, rows.c, rows.A @ P, radius)
      if r is None:
        radius *= 0.3
        continue
      d, lam, root, shift = r
      pred, size = -float(g @ d + 0.5 * d @ model.B @ d), float(np.sqrt(d @ model.W @ d))
      z0 = z + P @ d
      low = limit.launch(z0)
      ready = obj.launch(z0) if slack else None
      root = P @ root
      z1, r1 = limit.restore(z0, root, slack, low)
      s = None if z1 is None else P.T @ (z1 - z)
      if s is None or float(g @ s) >= 0.0:
        if log:
          log(f"step {it}: no allowed point near the step, length {size:.2e}")
        radius = 0.3 * size
        if radius < 1e-7:
          break
        continue
      F1, g1, st1 = obj.trial(z1, eta * max(pred, 0.0), ready if z1 is z0 else None)
      trials += 1
      if not np.isfinite(F1):
        if log:
          log(f"step {it}.{trial}: no solution, length {size:.4f}")
        radius, bad = 0.25 * size, bad + 1
        continue
      g1 = P.T @ g1
      y = g1 - g
      act = np.flatnonzero(lam > 1e-10 * max(1.0, float(np.max(lam, initial=0.0))))
      if act.size:
        A1 = limit.follow(rows, act, r1)
        y = None if A1 is None else y - lam[act] @ (A1 - rows.A[act]) @ P
      if y is not None:
        model.add(s, y)
      gain, slope = F - F1, float(g @ s)
      ok = F1 <= F + 1e-4 * slope + obj.noise(st1)
      if log:
        log(f"step {it}.{trial}: F {F1:.8f} gain {gain:+.2e} predicted {pred:.2e} length {size:.4f} of {radius:.4f} "
            f"{'held' if shift else 'free'} active {act.size} lowest {r1.low:.4f}" + ("" if ok else " rejected"))
      if not ok:
        bad += 1
        radius = max(0.25, min(0.5, 0.5 * slope / min(gain + slope, -1e-300))) * size
      elif gain < 0.25 * pred:
        radius = 0.7 * size
      elif gain > 0.6 * pred and shift:
        radius = 2.0 * max(radius, size)
      if ok:
        done = True
        break
      if pred < 0.1 * obj.noise(st1):
        break
    if not done:
      reason = "no step"
      break
    z, F, g, state, rows = z1, F1, g1, st1, r1
    obj.accept(state)
    hist.append(F)
    if stop is not None and stop(hist, shift > 0.0):
      reason = "stop"
      break
  if rows.low < limit.floor:
    z = limit.restore(z, root)[0]
    if z is None:
      raise RuntimeError("no allowed map near the last one")
  if log:
    log(f"{len(hist) - 1} steps, {reason}, F {F:.8f}")
  return z, F, hist, {"steps": len(hist) - 1, "trials": trials, "rejected": bad, "end": reason}


__all__ = [
  "Limit",
  "Rows",
  "minimize",
]
