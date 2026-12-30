"""A first map from free atoms, before anything of the crystal is solved.

The map is good when its basis holds the orbitals of the crystal. Near the nuclei, where the map has its
work, these are the orbitals of free atoms, which we know: Slater orbitals u_i with occupations f_i. The
basis misses

  S(theta) = min_y sum_i f_i <u_i - y_i | T | u_i - y_i> / <u_i | u_i>,   y_i in the basis,

the error of the best approximation in the norm of the kinetic energy. It takes a few FFTs and no
self-consistency. The minimum of S is the start for the minimum of the energy of the crystal."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from fdpw import lean
from fdpw.lean_compile import Compiled, Job, to_device
from fdpw.lean_map import make_metric
from fdpw.lean_solver import slater_shells


def orbital_table(q):
  """([(atom, n, l, component, exponent)], C, occupations, weight): primitive Slater orbitals, the matrix that makes
  orbitals of them which are orthonormal within each atom and scaled by the square root of their occupation, and
  the weights of the orbitals. They are the smallest set that stands for all in sums with the symmetry of the
  crystal: one of equivalent atoms, one component of a p shell that the site does not split."""
  ao, occ, weight = [], [], []
  Ai = np.linalg.inv(q.A)
  frac = -q.pos @ Ai
  to = np.einsum("ai,gij->gaj", frac, q.W) + q.tau[:, None]
  d = to[:, :, None] - frac[None, None]
  image = np.argmin(np.sum((d - np.rint(d)) ** 2, axis=-1), axis=-1)
  R = Ai @ q.W @ q.A
  for a, Z in enumerate(q.Z):
    first, count = image[:, a].min() == a, np.unique(image[:, a]).size
    site = R[image[:, a] == a][:, :, 2]
    one = np.allclose(site.T @ site / site.shape[0], np.eye(3) / 3.0, atol=1e-6)
    for n, l, f, z in slater_shells(Z):
      for c in range(0 if f == 0 else 1 if l == 0 else 3):
        ao.append((a, n, l, c, z))
        occ.append(f if l == 0 else f / 3.0)
        weight.append(count * (3.0 if l and one else 1.0) * (first and (l == 0 or c == 2 or not one)))
  norm = [math.sqrt((2.0 * z) ** (2 * n + 1) / math.factorial(2 * n)) for _, n, _, _, z in ao]
  S = np.eye(len(ao))
  for i, (a, n, l, c, z) in enumerate(ao):
    for j, (b, m, k, d, y) in enumerate(ao[:i]):
      if (a, l, c) == (b, k, d):
        S[i, j] = S[j, i] = norm[i] * norm[j] * math.factorial(n + m) / (z + y) ** (n + m + 1)
  angular = [math.sqrt((1.0 if l == 0 else 3.0) / (4.0 * math.pi)) for _, _, l, _, _ in ao]
  C = np.linalg.inv(np.linalg.cholesky(S)) * (np.asarray(norm) * np.asarray(angular))
  occ, weight = np.asarray(occ), np.asarray(weight)
  pick = np.flatnonzero(weight)
  C = np.sqrt(occ[pick])[:, None] * C[pick]
  use = np.flatnonzero(np.abs(C).max(axis=0) > 1e-14 * np.abs(C).max())
  return [ao[i] for i in use], C[:, use], occ[pick], weight[pick]


def _pairs(u):
  """Real functions (n, ...) two by two in complex ones."""
  if u.shape[0] % 2:
    u = jnp.concatenate([u, jnp.zeros_like(u[:1])])
  return jax.lax.complex(u[0::2], u[1::2]).astype(jnp.complex64)


class AtomObjective:
  """S(theta) and its derivative for fdpw.lean_opt.minimize. steps: conjugate gradient steps on y in each
  evaluation, from the y of the last accepted map. every: accepted maps between two curvatures, all of
  the first `always` have their own.

  An evaluation is six small programs, which compile side by side: the fields of the map at one point per
  orbit; the orbitals; S; its derivatives in fields and orbitals; the derivatives folded back to one point per
  orbit; and their pull back to theta."""

  def __init__(self, q, shape, steps: int = 8, every: int = 4, always: int = 10):
    self.q, self.shape, m = q, shape, q.m
    self.every, self.always = every, always
    ao, C, occ, weight = orbital_table(q)
    n, small = occ.size, (occ.size + 1) // 2
    orb = q.orb_m
    o = {k: v for k, v in orb.arrays().items() if k != "x"}
    o["turn"] = np.linalg.inv(q.A) @ orb.W @ q.A
    o["move"] = -np.einsum("ga,gab->gb", q.tau, orb.W) @ q.A
    k = lean.signed(m).astype(np.float32)
    if m % 2 == 0:
      k[m // 2] = 0.0
    kk = [k.reshape(-1, 1, 1), k.reshape(1, -1, 1), k.reshape(1, 1, -1)]
    at = np.ravel_multi_index(tuple(np.mod(q.G, m).T), (m,) * 3)
    inside = np.zeros(m ** 3, dtype=bool)
    inside[at] = True
    T0 = sum(q.g0[a, b] * kk[a] * kk[b] for a in range(3) for b in range(3))
    o.update(at=at, inside=inside.reshape((m,) * 3), K=(1.0 / (T0 + 1.0)).astype(np.float32), C=C,
             scale=np.sqrt(weight)[:, None], occ=occ[:, None],
             ik=np.stack([np.ones((m,) * 3)] + [1j * np.broadcast_to(x, (m,) * 3) for x in kk]).astype(np.complex64))
    self.o = o | {"x": orb.xi()}
    axes, sym, vol, (a6, b6) = (-3, -2, -1), lean._S, float(m) ** 3, np.asarray(lean.SYM).T
    shells = [(a, [(i, *x[1:]) for i, x in enumerate(ao) if x[0] == a]) for a in sorted({x[0] for x in ao})]

    def primitives(r, back=None):
      """The primitive orbitals (orbitals, P) at the points r (P, 3); with the derivatives `back` of
      something in them, its derivative (P, 3) in r."""
      out = []
      for a, shell in shells:
        v, d, _, _ = q._images(r, a)
        radial, slope = {}, {}
        for i, n, l, c, z in shell:
          if (n, l, z) not in radial:
            radial[n, l, z] = jnp.exp(-z * d) * d ** (n - 1 - l)
            slope[n, l, z] = radial[n, l, z] * ((n - 1.0 - l) / d - z) / d
        if back is None:
          out += [jnp.sum(radial[n, l, z] * (v[..., c] if l else 1.0), axis=1) for i, n, l, c, z in shell]
          continue
        s = sum(back[i][:, None] * slope[n, l, z] * (v[..., c] if l else 1.0) for i, n, l, c, z in shell)
        e = [sum(back[i][:, None] * radial[n, l, z] for i, n, l, c, z in shell if l and c == x) for x in range(3)]
        out.append(jnp.stack([jnp.sum(s * v[..., x] + e[x], axis=1) for x in range(3)], axis=1))
      return jnp.stack(out) if back is None else sum(out)

    root = lambda ld: jnp.sqrt(jnp.exp(ld) * (2.0 * jnp.pi) ** 3)

    def fields(M, x, theta):
      g, ap, ld, r, states = lean.map_fields(theta, M, x)
      return (g, ap, root(ld), r.T), states

    def pull(M, theta, states, s, back):
      return lean.map_pull(theta, M, states, back[0], back[1], 0.5 * s * back[2], back[3].T)

    def orbitals(o, g, ap, s, r):
      """At all grid points: (inverse metric, A') and (positions, s, orbitals without s, 1 / norm); the
      coefficients of the orbitals times the root of their weights: all, and those in the basis."""
      turn = lean.take(jnp.transpose(o["turn"], (1, 2, 0)), o["op"], axis=2)
      r = jnp.sum(turn * lean.take(r, o["inv"], axis=1)[:, None], axis=0).T + lean.take(o["move"], o["op"], axis=0)
      s = lean.expand_scalar(o, s)
      v = o["C"] @ primitives(r)
      norm = (jnp.sum((v * s) ** 2, axis=1, keepdims=True) / vol / o["occ"]) ** -0.5
      c = jnp.fft.fftn(_pairs(o["scale"] * v * s * norm).reshape(small, m, m, m), axes=axes) / np.float32(vol)
      X = lean.take(c.reshape(small, -1), o["at"], axis=1).T * np.float32(math.sqrt(0.5))
      g = lean.expand_sym6(o, g).astype(jnp.float32).reshape(6, m, m, m)
      return (g, lean.expand_covector(o, ap).astype(jnp.float32).reshape(3, m, m, m)), (r, s, v, norm), c, X

    def miss(o, metric, c, y):
      """(S, y, (T x, (x, grad x) on the grid)) for x = c - y"""
      g, ap = metric
      g = lean.take(g, np.asarray(sym), axis=0)
      L = np.eye(4, 3, -1, np.float32)[..., None, None, None] - np.eye(4, 1, 0, np.float32)[..., None, None, None] * ap
      H = jnp.sum(L[:, None] * jnp.sum(g[None] * L[:, None], axis=2)[None], axis=2)
      ik = o["ik"][:, None]

      def T(c):
        """Coefficients c -> (T c, z)"""
        z = jnp.fft.ifftn(ik * c, axes=axes) * np.float32(vol)
        t = jnp.fft.fftn(jnp.sum(H[:, :, None] * z, axis=1), axes=axes) / np.float32(vol)
        return jnp.sum(jnp.conj(ik) * t, axis=0), z

      dot = lambda a, b: jnp.sum(jnp.real(jnp.conj(a) * b), axis=axes, keepdims=True)
      x = jnp.where(o["inside"], y, c)

      def step(carry, i):
        """Conjugate gradients from 0; the first step goes to x."""
        state, p, rz = carry
        r = jnp.where(o["inside"], -state[1], 0.0)
        h = o["K"] * r
        new = dot(r, h)
        p = jnp.where(i > 0, h + new / jnp.maximum(rz, 1e-30) * p, p)
        t = T(p)
        a = jnp.minimum(new / jnp.maximum(dot(p, t[0]), 1e-30), 1e3)
        a = jnp.where(i > 0, a, 1.0)
        return (jax.tree.map(lambda v, w: v + a * w, state, (p,) + t), p, jnp.where(i > 0, new, 1e30)), None

      zero = jnp.zeros_like(x), jnp.zeros_like(x), jnp.zeros((4,) + x.shape, x.dtype)
      first = zero, x, jnp.full((small, 1, 1, 1), 1e30, jnp.float32)
      ((x, t, z), _, _), _ = jax.lax.scan(step, first, jnp.arange(steps + 1))
      return 0.5 * jnp.sum(jnp.real(jnp.conj(x) * t).astype(jnp.float64)), jnp.where(o["inside"], x, 0.0), (t, z)

    def slopes(o, metric, tz):
      """(dS / d(inverse metric), dS / dA', dS / d orbitals) at the fixed y"""
      (g, ap), (t, z) = metric, tz
      e = z - jnp.concatenate([jnp.zeros_like(ap[:1]), ap])[:, None] * z[:1]
      P = jnp.sum(jnp.real(jnp.conj(e)[:, None] * e), axis=2).reshape(4, 4, -1).astype(jnp.float64) / vol
      dg = P[1:, 1:][a6, b6] * np.where(a6 == b6, 0.5, 1.0)[:, None]
      da = -jnp.sum(lean.take(g, np.asarray(sym), axis=0).reshape(3, 3, -1) * P[0, 1:], axis=1)
      f = jnp.fft.ifftn(jnp.where(o["inside"], 0.0, t), axes=axes).reshape(small, -1)
      f = jnp.stack([jnp.real(f), jnp.imag(f)], axis=1).reshape(2 * small, -1)[:n].astype(jnp.float64) * o["scale"]
      return dg, da, f

    def fold(o, grid, dg, da, f):
      """The derivatives in the fields at the representative points."""
      r, s, v, norm = grid
      e = v * s * norm
      f = (f - jnp.sum(f * e, axis=1, keepdims=True) / o["occ"] / vol * e) * norm
      dr = primitives(r, (o["C"].T @ f) * s)
      dr = o["w"] * jnp.einsum("jrg,gij->ir", lean.take(dr.T, o["img"], axis=1), o["turn"])
      return lean.fold_sym6(o, dg), lean.fold_covector(o, da), lean.fold_scalar(o, jnp.sum(f * v, axis=0)), dr

    curvature, self.D = make_metric(q, shape)
    self.f = {f.__name__: Compiled(f) for f in (fields, orbitals, miss, slopes, fold, pull, curvature)}
    self.one = np.ones(small)
    self.restart()

  def restart(self):
    """Forget the maps so far."""
    self.y, self.G = np.zeros((self.one.size,) + (self.q.m,) * 3, dtype=np.complex64), None
    self.count = self.accepted = 0

  def to_device(self):
    to_device(self.o)
    to_device(self.D)

  def jobs(self) -> dict:
    """Compiled functions with arguments for a lean_compile.Queue."""
    M, theta, R, P, m, f = self.q.S["M"], np.zeros(self.shape), self.o["x"].shape[0], self.q.m ** 3, self.q.m, self.f
    n, X = self.o["C"].shape[0], np.zeros((self.q.G.shape[0], self.one.size), np.complex64)
    back, states = (np.zeros((6, R)), np.zeros((3, R)), np.ones(R), np.zeros((3, R))), np.zeros((self.shape[0], 24, R))
    metric = np.zeros((6, m, m, m), np.float32), np.zeros((3, m, m, m), np.float32)
    grid = np.ones((P, 3)), np.ones(P), np.ones((n, P)), np.ones((n, 1))
    args = {"curvature": (M, self.D, theta, X, self.one, states), "pull": (M, theta, states, np.ones(R), back), "miss": (self.o, metric, self.y, self.y),
            "slopes": (self.o, metric, (self.y, np.zeros((4,) + self.y.shape, np.complex64))),
            "orbitals": (self.o, *back), "fold": (self.o, grid, np.zeros((6, P)), np.zeros((3, P)), np.zeros((n, P))),
            "fields": (M, self.o["x"], theta)}
    return {k: Job(f[k], a) for k, a in args.items()}

  def launch(self, z):
    """S, its derivative and the state of a trial, on their way."""
    M, theta, f = self.q.S["M"], jnp.asarray(z.reshape(self.shape)), self.f
    x, states = f["fields"](M, self.o["x"], theta)
    metric, grid, c, X = f["orbitals"](self.o, *x)
    S, y, tz = f["miss"](self.o, metric, c, self.y)
    g = f["pull"](M, theta, states, x[2], f["fold"](self.o, grid, *f["slopes"](self.o, metric, tz)))
    return S, g, (theta, y, (X, states))

  def trial(self, z, e_tol, launched=None):
    S, g, state = self.launch(z) if launched is None else launched
    self.count += 1
    S, g = jax.device_get((S, g))
    return float(S), np.asarray(g).reshape(-1), state

  def accept(self, state):
    theta, self.y, orbitals = state
    if self.accepted < self.always or self.accepted % self.every == 0:
      self.G = self.metric(theta, orbitals)
    self.accepted += 1

  def metric(self, theta, orbitals=None):
    """(G, W) of lean_map.make_metric for the free atoms at the map theta."""
    M, f = self.q.S["M"], self.f
    if orbitals is None:
      x, states = f["fields"](M, self.o["x"], theta)
      orbitals = f["orbitals"](self.o, *x)[-1], states
    return f["curvature"](M, self.D, theta, orbitals[0], self.one, orbitals[1])

  def curvature(self, state):
    return self.G

  def noise(self, state):
    return 1e-6


__all__ = [
  "AtomObjective",
  "orbital_table",
]
