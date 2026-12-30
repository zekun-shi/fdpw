"""The Kohn-Sham problem of a crystal on a distorted (or uniform) grid, built from fdpw.lean.

  Stars     symmetric real functions in the density band, one complex number per orbit of reciprocal
            vectors. The density and every potential are such vectors, a few thousand numbers.
  Problem   the static data of one crystal, basis and k-mesh, and the compiled functions behind
              geometry(theta)               fields of a map: metric, kinetic fields, V_ext
              potential(geo, D, V, tol)     Hartree and exchange-correlation potential of a density
              energy(theta, geo, X, D, V)   Kohn-Sham energy and its derivative in the map
              start(theta)                  orbitals and density of free atoms
              scf(geo, D, X, ...)           the self-consistent loop for the occupied states, all k-points at once

E_ext and the matrix of V_ext are sums over points r: u_s = sum_r w_r V(r) K_s(x_r), K_s the
symmetrized plane wave of star s. A type-1 nonuniform FFT makes them, a type-2 one the charge at the points.
"""

from __future__ import annotations

import copy
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cached_property
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from fdpw import lean
from fdpw._vendor.compact_h import CompactH, grid4
from fdpw.lean import SYM, TWO_PI3, BandGrid
from fdpw.lean_baselines import anc_potential
from fdpw.lean_compile import Compiled, Job, Later, to_device
from fdpw.lean_matrix import Field, Matrix, lobpcg, rotate
from fdpw.xc import pbe_xc_with_derivatives


def _sym_dot(g, a):
  """g^{ab} a_b for six components g and a list (or array) of three."""
  return [g[0] * a[0] + g[1] * a[1] + g[2] * a[2], g[1] * a[0] + g[3] * a[1] + g[4] * a[2],
          g[2] * a[0] + g[4] * a[1] + g[5] * a[2]]


def slater_shells(Z):
  """[(n, l, electrons, exponent)] of a free atom up to Z = 18, exponents by Slater's rules."""
  Z = int(round(float(Z)))
  s1, s2, s3 = min(Z, 2), min(max(Z - 2, 0), 8), min(max(Z - 10, 0), 8)
  out = [(1, 0, float(s1), Z - 0.30 * (s1 - 1))]
  if s2:
    z = (Z - 0.35 * (s2 - 1) - 0.85 * s1) / 2.0
    out += [(2, 0, float(min(s2, 2)), z), (2, 1, float(max(s2 - 2, 0)), z)]
  if s3:
    z = (Z - 0.35 * (s3 - 1) - 0.85 * s2 - s1) / 3.0
    out += [(3, 0, float(min(s3, 2)), z), (3, 1, float(max(s3 - 2, 0)), z)]
  return out


@jax.tree_util.register_pytree_node_class
class Stars:
  """Real functions with the symmetry of the crystal and frequencies in the ball |G| <= radius.

  f(x) = sum_d c_d e^{i d.x}, c at the images d W_g^T of a representative d_s is z_s e^{2 pi i d_s.tau_g}
  and c_{-d} = conj c_d: one complex number z_s per orbit (of the group and d -> -d)."""

  def __init__(self, A, W, tau, n: int, radius: float):
    W, tau = np.rint(np.asarray(W)).astype(np.int64), np.asarray(tau, dtype=np.float64)
    self.n, s = int(n), 2 * int(n) - 1
    B = 2.0 * np.pi * np.linalg.inv(np.asarray(A, dtype=np.float64)).T
    g, (x, y, z) = B @ B.T, np.ogrid[1 - n:1, 1 - n:n, 1 - n:n]
    G2 = g[0, 0] * x * x + g[1, 1] * y * y + g[2, 2] * z * z + 2.0 * (g[0, 1] * x * y + g[0, 2] * x * z + g[1, 2] * y * z)
    d = np.stack(np.nonzero(G2 <= radius * radius * (1.0 + 1e-9)), axis=1) - (n - 1)
    order = np.array([s * s, s, 1])
    at = d @ order
    d, at = d[at <= 0], at[at <= 0]
    for g in range(W.shape[0]):
      keep = np.abs(d @ (W[g].T @ order)) <= -at
      d, at = d[keep], at[keep]
    v = np.einsum("sa,gba->sgb", d, W)
    keep = np.all(np.abs(v) < n, axis=(1, 2))
    d, v, at = d[keep], v[keep], at[keep]
    self.d0, self.size, self.n_ops = d, int(d.shape[0]), int(W.shape[0])
    self.mult = 2.0 * self.n_ops / np.sum(np.abs(v @ order) == -at[:, None], axis=1) / np.where(at == 0, 2.0, 1.0)
    ph = np.exp(-2j * np.pi * (self.d0 @ tau.T))
    neg = v[..., 2] < 0
    u = np.where(neg[..., None], -v, v)
    self.images, self.phase = v, ph
    self.take = (((u[..., 0] % s) * s + u[..., 1] % s) * n + u[..., 2]).astype(np.int32)
    self.neg = neg
    star = np.full(s * s * n, self.size, dtype=np.int32)
    flag, fac = np.zeros(star.size, dtype=bool), np.zeros(star.size, dtype=np.complex128)
    sid = np.broadcast_to(np.arange(self.size)[:, None], neg.shape)
    for sign in (1, -1):
      m = sign * v[..., 2] >= 0
      w = sign * v[m]
      at = ((w[:, 0] % s) * s + w[:, 1] % s) * n + w[:, 2]
      star[at], flag[at] = sid[m], sign < 0
      fac[at] = np.conj(ph[m]) if sign > 0 else ph[m]
    self.star, self.flag, self.fac = star, flag, fac
    self.G2 = np.sum((self.d0 @ B) ** 2, axis=1)
    self.G = self.d0 @ B
    self.real = bool(np.any(np.all(W == -np.eye(3, dtype=int), axis=(1, 2)) & np.all(np.abs(tau - np.rint(tau)) < 1e-9, axis=1)))

  _LEAVES = ("mult", "phase", "take", "neg", "star", "flag", "fac", "G", "G2")

  def tree_flatten(self):
    return [getattr(self, k) for k in self._LEAVES], (self.n, self.size, self.n_ops, self.real)

  @classmethod
  def tree_unflatten(cls, aux, leaves):
    s = object.__new__(cls)
    s.n, s.size, s.n_ops, s.real = aux
    for k, v in zip(cls._LEAVES, leaves):
      setattr(s, k, v)
    return s

  def expand(self, z):
    """Band coefficients (…, 2 n - 1, 2 n - 1, n) of star vectors (…, size)."""
    s = 2 * self.n - 1
    z = jnp.concatenate([z, jnp.zeros(z.shape[:-1] + (1,), z.dtype)], axis=-1)
    b = lean.take(z, jnp.asarray(self.star), axis=-1)
    b = jnp.where(jnp.asarray(self.flag), jnp.conj(b), b) * jnp.asarray(self.fac)
    return b.reshape(z.shape[:-1] + (s, s, self.n))

  def average(self, band):
    """The symmetric part of a real field given by its band coefficients."""
    f = lean.take(band.reshape(band.shape[:-3] + (-1,)), jnp.asarray(self.take), axis=-1)
    z = jnp.mean(jnp.where(jnp.asarray(self.neg), jnp.conj(f), f) * jnp.asarray(self.phase), axis=-1)
    return jnp.real(z) + 0j if self.real else z

  def dot(self, a, b):
    """Cell average of the product of two functions."""
    return jnp.sum(jnp.asarray(self.mult) * jnp.real(jnp.conj(a) * b))

  def _fine(self):
    """Points per axis and kernel of the nonuniform FFTs."""
    return lean.smooth(4 * self.n - 2), lean.Spread(12, 2.30)

  def analyse(self, x, a):
    """z_s = sum_r a_r K_s(x_r), K_s(x) the average of e^{-i d.x} over the images d of the star with their phases."""
    return self.average(lean.point_sum(x, a, self.n, *self._fine()))

  def evaluate(self, x, z):
    """f(x_r), the transpose of `analyse` in the cell average."""
    (M, sp), k = self._fine(), lean.signed(2 * self.n - 1)
    return lean.table_value_grad(lean.build_table(jnp.conj(self.expand(z)), (k, k, k[:self.n]), M, sp), M, sp, x)[0]


class External(NamedTuple):
  """V_ext of one map: its stars, its values v and gradients dv at the quadrature points, and y, these points
  before each layer of the map."""

  stars: Any
  v: Any
  dv: Any
  y: Any


class Geometry(NamedTuple):
  """Fields of one map. g (6, F, F, F) inverse metric, J (F, F, F) (a uniform map: None and a
  number), P (lean_matrix.Metric) the kinetic fields of the Kohn-Sham matrix and U (stars) its potential from
  the kinetic energy, ap (3, F, F, F) the gradient of log J / 2, Jh the half spectrum of J, states those of
  lean.map_fields, ext: External."""

  g: Any
  J: Any
  P: Any
  U: Any
  ap: Any = None
  Jh: Any = None
  states: Any = None
  ext: Any = None

  def grid(self):
    """The fields on the product grid."""
    return self._replace(P=None, U=None, states=None, ext=None)


class Potential(NamedTuple):
  v: Any
  VH: Any
  e_dc: Any
  e_h: Any
  e_xc: Any
  n_pcg: Any
  miss: Any


class Mixer:
  """Pulay mixing of star vectors, D <- D + sum c_i dD_i + beta (R + sum c_i dR_i) with the c that make
  |R + sum c_i dR_i| least, over the last `history` iterates."""

  def __init__(self, stars, beta: float = 0.7, history: int = 8):
    self.w, self.beta, self.history, self.now = np.sqrt(np.asarray(stars.mult)), float(beta), int(history), []

  def real(self, z):
    z = z * self.w
    return np.concatenate([z.real, z.imag])

  def add(self, D, R):
    """The density D that went into an iteration, and what came out minus D."""
    self.now = (self.now + [(D, R)])[-self.history:]

  def next(self):
    """The next density."""
    R, c = self.now[-1][1], np.zeros(len(self.now) - 1)
    if len(c):
      B = np.stack([self.real(b - R) for _, b in self.now[:-1]])
      K = B @ B.T
      n = np.sqrt(np.maximum(np.diag(K), 1e-300))
      c = -np.linalg.solve(K / n[:, None] / n[None, :] + 1e-12 * np.eye(len(c)), (B @ self.real(R)) / n) / n
    D, R = (sum(x * t[i] for x, t in zip(np.append(c, 1.0 - np.sum(c)), self.now)) for i in (0, 1))
    return D + self.beta * R


class Problem:
  """One crystal, basis and set of k-points. `basis` = (N_pos, V_pos) of the stars of a layered
  potential map (theta: layers x stars), or None for a uniform grid (plane waves).

  The arrays of the map, of its symmetry orbits and of V_ext are in S, those of the k-points in kd.
  at_kpoints(...) gives the same problem on other k-points: it shares S and the compiled functions
  that do not depend on them. At Gamma alone the orbitals are real functions and two of them are
  stored in one complex column. inner: steps of the preconditioner (lean_matrix.Matrix.correction).
  anc: plane waves with the analytic norm-conserving potential of this parameter a, not with the nuclei."""

  def __init__(self, crystal, N: int, *, kpts, weights, dealias: float = 4, basis=None, mv_factor: int = 5,
               ops=None, inner: int | None = None, prepare: bool = True, anc: float | None = None):
    from fdpw.grids import inscribed_sphere_radius, reciprocal_sphere_mask

    self.A = A = np.asarray(crystal.cell_vectors, dtype=np.float64)
    self.pos = np.asarray(crystal.positions, dtype=np.float64)
    self.Z = np.asarray(crystal.charges, dtype=np.float64)
    self.vol, self.N, self.uniform, self.anc = abs(np.linalg.det(A)), int(N), basis is None, anc
    self.B = 2.0 * np.pi * np.linalg.inv(A).T
    self.g0 = self.B @ self.B.T
    self.J0 = self.vol / TWO_PI3
    self.W, self.tau = np.asarray(ops[0], dtype=np.float64), np.asarray(ops[1], dtype=np.float64)
    step = next((s for s in range(1, 13) if np.all(np.abs(self.tau * s - np.rint(self.tau * s)) < 1e-8)), None)
    if step is None:
      raise ValueError("the translations of the space group fit no grid: move the origin of the cell")
    self.F, self.MV = lean.smooth(int(round(dealias * N)), step), -(-int(round(mv_factor * N)) // step) * step
    mask = reciprocal_sphere_mask(A, (N,) * 3)
    self.compact = CompactH(np.flatnonzero(mask.reshape(-1)), (N,) * 3)
    if len(set(self.compact.grid.n)) != 1 or any(-lo != hi // 2 for lo, hi in zip(self.compact.grid.lo, self.compact.grid.n)):
      raise ValueError("the driver expects the same symmetric frequency range on the three axes")
    self.n = self.compact.grid.n[0]
    self.m = lean.smooth(2 * self.n - 1, step)
    self.compact.grid = replace(self.compact.grid, m=(self.m,) * 3)
    self.G = self.compact.G
    self.Gb = float(inscribed_sphere_radius(A, (N,) * 3))
    self.bm, self.bf = BandGrid(self.m, self.n), BandGrid(self.F, self.n)
    self.ne = float(np.sum(self.Z))
    self.n_occ = int(round(self.ne / 2))
    if abs(self.ne - 2 * self.n_occ) > 1e-9:
      raise ValueError(f"{self.ne} electrons: only an even number, two in every occupied state")
    self.nb = 2 * ((self.n_occ + 1) // 2)
    f = lean.signed(self.F).astype(np.float64)
    keep = np.ones(self.F)
    if self.F % 2 == 0:
      f[self.F // 2] = keep[self.F // 2] = 0.0
    h = self.F // 2 + 1
    self.d = [f.reshape(-1, 1, 1), f.reshape(1, -1, 1), (np.arange(h) * keep[:h]).reshape(1, 1, -1)]
    self.keep = [keep.reshape(-1, 1, 1), keep.reshape(1, -1, 1), keep[:h].reshape(1, 1, -1)]
    s = 2 * self.n - 1
    b = np.where(np.arange(s) < self.n, np.arange(s), np.arange(s) - s).astype(np.float64)
    self.db = [b.reshape(-1, 1, 1), b.reshape(1, -1, 1), np.arange(self.n, dtype=np.float64).reshape(1, 1, -1)]
    self.inner = inner
    self.ao = [(a, n, l, c, z) for a in range(len(self.Z)) for n, l, _, z in slater_shells(self.Z[a])
               for c in range(2 * l + 1)]
    self.nb0 = 2 * ((max(len(self.ao), self.nb) + 1) // 2)
    self.S = {}
    if not self.uniform:
      self.basis = np.asarray(basis[0], dtype=np.float64), np.asarray(basis[1])
      self.S["M"] = lean.star_arrays(*self.basis, A)
      self.points = ThreadPoolExecutor(1).submit(self._points)
    self.f_geometry, self.f_external, self.f_grid = Compiled(self._geometry), Compiled(self._external), Compiled(self._grid)
    self.f_xc, self.f_potential, self.f_local = Compiled(self._xc_potential), Compiled(self._potential), Compiled(self._local)
    self.f_atom_density, self.f_energy = Compiled(self._atom_density), Compiled(self._energy)
    self.f_pull, self.f_pull_ext = Compiled(self._pull), Compiled(self._pull_ext)
    self._set_kpoints(kpts, weights)
    if prepare:
      self.prepare()
      self.to_device()

  @cached_property
  def stars(self) -> Stars:
    return Stars(self.A, self.W, self.tau, self.n, 2.0 * np.sqrt(np.max(np.sum((self.G @ self.B) ** 2, axis=1))))

  @cached_property
  def st(self) -> Stars:
    """The same for the compiled functions, on the device after `to_device`."""
    st = copy.copy(self.stars)
    del st.images
    return st

  @cached_property
  def orb(self) -> lean.GridOrbits:
    return lean.GridOrbits(self.W, self.tau, self.F)

  @cached_property
  def orb_m(self) -> lean.GridOrbits:
    """The same for the grid of the orbitals."""
    return lean.GridOrbits(self.W, self.tau, self.m)

  @cached_property
  def kd(self) -> dict:
    """The arrays that depend on the k-points."""
    return {"k": self.kpts, "occ": self.occ, "col": self.occ[:, ::2] if self.gamma else self.occ, "t": self.H.tables(self.kpts)}

  def to_device(self):
    """Moves the static arrays, which are numpy after the set-up."""
    to_device(self.S)
    to_device(self.kd)
    to_device(self.st.__dict__)

  def prepare(self, queue=None, once: bool = False):
    """The arrays of the symmetry orbits and of the nuclear potential. With a lean_compile.Queue the
    last one is on its way at the return (Later) and `finish` puts it in place. once: V_ext is needed for one map, and
    not its derivative."""
    if self.uniform:
      return
    self.once, self.S["orb"], (self.S["x"], self.S["w"]) = once, self.orb.arrays(), self.points.result()
    table = self._table()
    if queue is None:
      self.S["T"] = table.f(*table.args)
    else:
      queue.submit(table)

  def finish(self):
    self.S.update({k: v.get() for k, v in self.S.items() if isinstance(v, Later)})

  def _set_kpoints(self, kpts, weights):
    self.kpts, self.wk = np.asarray(kpts, dtype=np.float64).reshape(-1, 3), np.asarray(weights, dtype=np.float64)
    self.nk = self.kpts.shape[0]
    self.occ = np.where(np.arange(self.nb) < self.n_occ, 2.0, 0.0)[None, :] * self.wk[:, None]
    real = self.nk == 1 and not np.any(self.kpts) and self.n_occ % 2 == 0
    self.gamma, self.H = real, Matrix(self.G, self.g0, self.m, self.N, real, inner=self.inner)
    self.__dict__.pop("kd", None)
    self.f_first, self.f_change, self.f_eigen = Compiled(self._first), Compiled(self._change), Compiled(self._eigen)
    self.f_density, self.f_stress, self.f_atoms = Compiled(self._density), Compiled(self._stress), Compiled(self._atoms)
    self.rest = np.zeros((self.nk, self.G.shape[0], (self.nb0 - self.nb) // (2 if real else 1)), complex)

  def at_kpoints(self, kpts, weights) -> "Problem":
    q = copy.copy(self)
    q._set_kpoints(kpts, weights)
    return q

  def _points(self):
    """Quadrature of V_ext at one point per orbit: (points, weights)."""
    from fdpw import vext_point as vp

    N, V = self.basis
    slope = np.abs(((V * np.exp(-1j * (self.pos @ np.linalg.inv(self.A) * 2.0 * np.pi) @ N.T)[:, None]) @ N).imag)
    if slope.max() > 1e-8 * np.max(np.abs(V) @ np.abs(N)):
      raise ValueError("a symmetric map can move the nuclei of this crystal: not possible in this program")

    self.pn = pn = vp.build_point_nucleus(self.A, self.pos, self.Z, (self.N,) * 3, gbox_factor=4.0, G_b=self.Gb, device=False)
    MV = self.MV
    rep, size = lean.orbits(self.W, self.tau, MV)
    u = np.stack(np.unravel_index(rep, (MV,) * 3), axis=-1) / float(MV)
    u = u - np.floor(u + 0.5)
    wf = self._far_weight(u @ self.A) * size / float(MV) ** 3
    keep = np.abs(wf) > 0.0
    xf, wf = 2.0 * np.pi * u[keep], wf[keep]
    image = vp.polar_images(pn, self.W, self.tau)
    xq, wq = pn.xi_q, pn.w_q / self.vol
    if image is not None:
      rep, inv = np.unique(image[0], return_inverse=True)
      wq = np.bincount(inv, weights=wq, minlength=rep.size)
      xq = xq[rep]
    nz = wq > 0.0
    return np.concatenate([xf, xq[nz]]), np.concatenate([wf, wq[nz]])

  def _far_weight(self, x):
    from fdpw.vext_point import chi_radial

    w = np.ones(x.shape[0])
    Ai = np.linalg.inv(self.A)
    for c in self.pn.centres:
      d = x - c
      d = d - np.rint(d @ Ai) @ self.A
      w -= chi_radial(np.sqrt(np.sum(d * d, axis=1)), self.pn.b1, self.pn.b2, xp=np)
    return w

  def _table(self, width: int = 10):
    """Job that makes S["T"], the table of the long-range potential, oversampled twice."""
    box = 4 * self.N
    f = lean.signed(box)
    k, k3 = f[np.abs(f) < box // 2], np.arange(box // 2)
    G = [k[:, None] * self.B[0], k[:, None] * self.B[1], k3[:, None] * self.B[2]]
    self.Mt = lean.smooth(2 * box)
    self.spread = lean.Spread(width, 2.30)

    def table(G0, G1, G2, pos, Z):
      g = G0[:, None, None] + G1[None, :, None] + G2[None, None, :]
      g2 = jnp.sum(g * g, axis=-1)
      ph = sum(z * jnp.exp(-1j * (g @ p)) for z, p in zip(Z, pos))
      ok = (g2 > 0) & (g2 < (4.0 * self.Gb) ** 2 * (1.0 - 1e-9))
      v = jnp.where(ok, 4.0 * jnp.pi / self.vol * jnp.exp(-0.25 * g2 * self.pn.rc ** 2) / jnp.where(ok, g2, 1.0), 0.0)
      return lean.build_table(-v * ph, (k, k, k3), self.Mt, self.spread)

    self.S["T"] = Later((self.Mt + self.spread.w,) * 3)
    return Job(Compiled(table), (*G, self.pos, self.Z), self.S["T"])

  def nuclear_energy(self) -> float:
    """Ewald energy of the point nuclei in the neutralizing background."""
    A, B, pos, Z = self.A, self.B, self.pos, self.Z
    eta = math.sqrt(math.pi) / self.vol ** (1.0 / 3.0)
    cut_r, cut_g = 6.2 / eta, 2.0 * eta * 6.2
    nr = np.ceil(cut_r * np.linalg.norm(B, axis=1) / (2 * np.pi)).astype(int) + 1
    ng = np.ceil(cut_g * np.linalg.norm(A, axis=1) / (2 * np.pi)).astype(int)
    grid = lambda k: np.stack(np.meshgrid(*[np.arange(-x, x + 1) for x in k], indexing="ij"), -1).reshape(-1, 3)
    d = (pos[:, None, None, :] - pos[None, :, None, :]) + (grid(nr) @ A)[None, None]
    r = np.sqrt(np.sum(d * d, axis=-1))
    erfc = np.vectorize(math.erfc)
    near = (r > 1e-9) & (r < cut_r)
    t = np.zeros_like(r)
    t[near] = erfc(eta * r[near]) / r[near]
    e = 0.5 * np.einsum("a,b,abl->", Z, Z, t)
    G = grid(ng) @ B
    G2 = np.sum(G * G, axis=1)
    G, G2 = G[G2 > 1e-12], G2[G2 > 1e-12]
    s = np.exp(1j * G @ pos.T) @ Z
    e += 2.0 * np.pi / self.vol * np.sum(np.exp(-G2 / (4 * eta * eta)) / G2 * np.abs(s) ** 2)
    return float(e - eta / math.sqrt(math.pi) * np.sum(Z * Z) - math.pi * np.sum(Z) ** 2 / (2 * self.vol * eta ** 2))

  def v_nuclear(self, S, r):
    """V(r) at the points r (P, 3), and its gradient."""
    from jax.scipy.special import erfc

    v, dt = lean.table_value_grad(S["T"], self.Mt, self.spread, r @ self.B.T)
    v, dv = v + self.pn.const, dt @ self.B
    A, Ai, rc, images = self.A, np.linalg.inv(self.A), self.pn.rc, np.asarray(self.pn.images)
    for c, Z in zip(self.pn.centres, self.Z):
      d = r - c
      d = d - jnp.round(d @ Ai) @ A
      d = d[:, None, :] - images
      s2 = jnp.sum(d * d, axis=-1)
      ok = (s2 > 1e-24) & (s2 < (6.0 * rc) ** 2)
      s = jnp.sqrt(jnp.where(ok, s2, 1.0))
      e = jnp.where(ok, erfc(s / rc) / s, 0.0)
      f = jnp.where(ok, (e + 2.0 / (math.sqrt(math.pi) * rc) * jnp.exp(-s2 / rc ** 2)) / s2, 0.0)
      v, dv = v - Z * jnp.sum(e, axis=1), dv + Z * jnp.sum(f[..., None] * d, axis=1)
    return v, dv

  def uniform_potential(self):
    """V_ext on plane waves: of the point nuclei, -4 pi Z / (Omega G^2) times the structure factor, or the
    analytic norm-conserving potential."""
    G, G2 = self.stars.G, self.stars.G2
    s = np.exp(1j * (G @ self.pos.T))
    if self.anc is not None:
      return sum(s[:, self.Z == Z].sum(axis=1) * anc_potential(G2, Z, self.anc) for Z in np.unique(self.Z)) / self.vol
    return np.where(G2 > 1e-12, -4.0 * np.pi / self.vol * (s @ self.Z) / np.where(G2 > 1e-12, G2, 1.0), 0.0)

  def _grad_band(self, b):
    return [1j * d * b for d in self.db]

  def _expand_fields(self, o, g, ap, ld):
    """(inverse metric, A', J) on the product grid from their values at the representatives."""
    F = (self.F,) * 3
    return (lean.expand_sym6(o, g).reshape((6,) + F), lean.expand_covector(o, ap).reshape((3,) + F),
            lean.expand_scalar(o, jnp.exp(ld)).reshape(F))

  def _geometry(self, S, st, theta):
    g, ap, ld, _, states = lean.map_fields(theta, S["M"], S["orb"]["x"])
    g, ap, J = self._expand_fields(S["orb"], g, ap, ld)
    f = jnp.stack(_sym_dot(g, ap))
    h = self._rfft(jnp.concatenate([g, f, jnp.sum(f * ap, axis=0)[None], J[None]]), nyquist=True)
    b, Jh = self.bf.crop(h[:10]), h[10]
    U = st.average(0.5 * b[9] + 0.5 * sum(1j * d * x for d, x in zip(self.db, b[6:9])))
    return Geometry(g, J, self.H.metric(0.5 * self.bm.from_band(b[:6])), U, ap, Jh, states)

  def _external(self, S, st, theta):
    r, y = lean.map_points(theta, S["M"], S["x"])
    v, dv = self.v_nuclear(S, r)
    u = st.analyse(S["x"], S["w"] * v)
    return External(u, None, None, None) if self.once else External(u, v, dv, y)

  def _rfft(self, f, nyquist: bool = False):
    h = jnp.fft.rfftn(f, axes=(-3, -2, -1)) * f.dtype.type(1.0 / float(self.F) ** 3)
    if nyquist or self.F % 2:
      return h
    k = [x.astype(f.dtype) for x in self.keep]
    return h * k[0] * k[1] * k[2]

  def _irfft(self, h):
    f = jnp.fft.irfftn(h, s=(self.F,) * 3, axes=(-3, -2, -1))
    return f * f.dtype.type(float(self.F) ** 3)

  def _dot(self, a, b):
    """Cell average of the product of two real fields given by their half spectra."""
    w = np.where(np.arange(self.F // 2 + 1) > 0, 2.0, 1.0)
    return jnp.sum(w * jnp.sum(jnp.real(a) * jnp.real(b) + jnp.imag(a) * jnp.imag(b), axis=(-3, -2), dtype=jnp.float64))

  def _q0(self):
    d, g = self.d, self.g0
    return sum(g[a, b] * d[a] * d[b] for a in range(3) for b in range(3))

  def _poisson(self, c, b, x, tol, maxiter):
    """-d_a c^ab d_b V = b for the half spectra b, V (cell average zero): (V, b - A V, steps, |b - A V| / |b|).

    c = J g^-1 varies over orders of magnitude where the map compresses the grid. With s = (trace of
    c in the metric of the cell / 3)^(-1/2) the preconditioner s (-lap)^-1 s takes the isotropic part
    of that out: for c = s^-2 the operator is s^-1 (-lap + (lap s^-1) / s^-1) s^-1.
    Conjugate gradients in single precision for the correction, residuals in double precision. Each
    operator stands at one place of the program, see grid4."""
    gi = np.linalg.inv(self.g0)
    s = 1.0 / jnp.sqrt(sum((1.0 if a == e else 2.0) * gi[a, e] * c[i] for i, (a, e) in enumerate(SYM)) / 3.0)
    q0 = self._q0()
    zero = np.where(q0 > 0, 1.0, 0.0) * self.keep[0] * self.keep[1] * self.keep[2]
    qi, one, s = (zero / np.where(q0 > 0, q0, 1.0)).astype(np.float32), zero.astype(np.float32), s.astype(jnp.float32)
    size = lambda r: jnp.sqrt(self._dot(r, r))

    def operator(c, rt):
      d = [x.astype(rt) for x in self.d]

      def A(v):
        f = self._rfft(jnp.stack(_sym_dot(c, self._irfft(jnp.stack([1j * k * v for k in d])))))
        return -(1j * d[0] * f[0] + 1j * d[1] * f[1] + 1j * d[2] * f[2])

      return A

    A, A1 = operator(c, np.float64), operator(c.astype(jnp.float32), np.float32)
    M = lambda r: self._rfft(s * self._irfft(qi * self._rfft(s * self._irfft(r)))) * one

    def body(t):
      y, r, p, rz, _, i = t
      z = M(r)
      new = self._dot(r, z)
      p = z + jnp.where(i > 0, new / rz, 0.0).astype(jnp.float32) * p
      Ap = A1(p)
      a = (new / self._dot(p, Ap)).astype(jnp.float32)
      y, r = y + a * p, r - a * Ap
      return y, r, p, new, size(r), i + 1

    b = b * zero
    norm = size(b)

    def correct(t):
      x, _, n, k, _ = t
      r = b - A(x) * zero
      rn = size(r)
      done = (rn <= tol * norm) | (n >= maxiter) | (k >= 8)
      scale = jnp.where(rn > 0, rn, 1.0)
      goal = jnp.maximum(0.7 * tol * norm / scale, 1e-5)
      go = lambda t: ~done & (t[4] > goal) & (n + t[5] < maxiter)
      r1 = (r / scale).astype(jnp.complex64)
      o = jnp.zeros_like(r1)
      y, _, _, _, _, i = jax.lax.while_loop(go, body, (o, r1, o, jnp.ones(()), jnp.ones(()), jnp.array(0)))
      return x + scale * y.astype(x.dtype), r, n + i, k + 1, done

    x, r, n, _, _ = jax.lax.while_loop(lambda t: ~t[4], correct, (x, b, jnp.array(0), jnp.array(0), jnp.array(False)))
    return x, r, n, size(r) / jnp.where(norm > 0, norm, 1.0)

  def _hartree(self, geo, Db, x0, tol, maxiter=400):
    """(V_H, E_H, steps, relative residual) for the band coefficients Db of D. L = int V (rho J - n J) - 1/(8 pi) int J
    g^ab V_a V_b is stationary in V, so its value at the V found is second order in the error of V."""
    b = 4.0 * jnp.pi / TWO_PI3 * self.bf.pad(Db)
    if geo.g is None:
      q = self._q0() * geo.J
      V = jnp.where(q > 0, b / jnp.where(q > 0, q, 1.0), 0.0)
      return V, 0.5 * TWO_PI3 * self._dot(V, b) / (4.0 * jnp.pi), jnp.array(0), jnp.zeros(())
    n = jnp.real(b[0, 0, 0]) / jnp.real(geo.Jh[0, 0, 0])
    b = b - n * geo.Jh
    V, r, i, miss = self._poisson(geo.J * geo.g, b, x0, tol, maxiter)
    return V, TWO_PI3 / (8.0 * jnp.pi) * (self._dot(V, b) + self._dot(V, r)), i, miss

  def _xc(self, geo, D, dD):
    """PBE of rho = D / ((2 pi)^3 J) from D and its gradient on the product grid: (rho, s, g^-1 s, e,
    e_rho, e_sigma), s the gradient of rho and e the energy density. Both are exact at the points of
    the grid: D is a trigonometric polynomial, and grad rho = (grad D - 2 A' D) / ((2 pi)^3 J)."""
    g = [self.g0[a, b] for a, b in SYM] if geo.g is None else geo.g
    J = TWO_PI3 * geo.J
    rho, s = D / J, (dD if geo.ap is None else dD - 2.0 * geo.ap * D) / J
    up = _sym_dot(g, s)
    f = pbe_xc_with_derivatives(rho, up[0] * s[0] + up[1] * s[1] + up[2] * s[2])
    return (rho, s, up) + jax.lax.optimization_barrier(f)

  def _xc_potential(self, st, geo, zD):
    """(stars of v_xc, E_xc)"""
    Db = st.expand(zD)
    f = self.bf.from_band(jnp.stack([Db] + self._grad_band(Db)))
    _, _, up, e, er, es = self._xc(geo, f[0], f[1:])
    h = 2.0 * es * jnp.stack(up)
    v = er if geo.ap is None else er - 2.0 * jnp.sum(geo.ap * h, axis=0)
    v = self.bf.to_band(jnp.concatenate([v[None], h]))
    return st.average(v[0] - sum(1j * d * x for d, x in zip(self.db, v[1:]))), TWO_PI3 * jnp.mean(geo.J * e)

  def _potential(self, st, geo, zD, V0, tol, xc):
    """V_H + v_xc of the density zD, with xc from _xc_potential."""
    V, e_h, i, miss = self._hartree(geo, st.expand(zD), V0, tol)
    z = st.average(self.bf.crop(V)) + xc[0]
    return Potential(z, V, e_h + xc[1] - st.dot(z, zD), e_h, xc[1], i, miss)

  def potential(self, geo, zD, V0, tol) -> Potential:
    grid = geo.grid()
    return self.f_potential(self.st, grid, zD, V0, tol, self.f_xc(self.st, grid, zD))

  def _local(self, st, U, v, old):
    """The potential of the Kohn-Sham matrix, the sum of the stars U and v, as a Field, and its change v - old on the
    grid m, in single precision."""
    U, dU = jax.vmap(lambda z: self.bm.from_band(st.expand(z)))(jnp.stack([sum(U) + v, v - old]))
    return self.H.potential(U), (dU * (1.0 / self.m ** 3)).astype(jnp.float32)

  def _box(self, X):
    """conj of the coefficients in the frequency box, (nk columns, n, n, n)."""
    cp = self.compact
    c = jnp.where(jnp.asarray(cp.mask)[None, :, None], lean.take(X, jnp.asarray(cp.inv), axis=1), 0.0)
    return jnp.conj(jnp.swapaxes(c, 1, 2)).reshape((-1,) + cp.grid.n)

  def _to_grid(self, c):
    """Forward transform of the padded box, axis by axis: (…, z, y, x) order at the end."""
    n, m = self.n, self.m
    pad = lambda x: jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, m - n)])
    fft = lambda x: jax.lax.fft(x, jax.lax.FftType.FFT, (m,))
    a = jnp.swapaxes(fft(pad(c)), 2, 3)
    a = jnp.moveaxis(fft(pad(a)), 1, 3)
    return fft(pad(a))

  def _first(self, kd, F, P, X, rest):
    """The lowest states in the span of the columns X and `rest`."""
    y = self.H.rows(kd["t"], jnp.concatenate([X, rest], axis=2))
    return rotate(y, self.H.h(kd["t"], F, P, kd["k"], y), self.nb)

  def _change(self, kd, dU, y, Hy):
    """Those in the span of the rows y for a potential that is dU larger than that of Hy. The product with dU is
    in single precision: its error in H y is of the order of 1e-7 times the change. So it is for the
    corrections in _eigen."""
    single = y.astype(jnp.float32 if self.gamma else jnp.complex64)
    return rotate(y, Hy + self.H.local(kd["t"], dU, single), self.nb)

  def _eigen(self, kd, F, P, lam, y, Hy, max_iter, rtol):
    """(eigenvalues, y, H y, steps)"""
    H, t, k = self.H, kd["t"], kd["k"]
    h = lambda w: H.h(t, F, P, k, w.astype(jnp.float32 if self.gamma else jnp.complex64)).astype(w.dtype)
    return lobpcg(h, *H.correction(t, F, P, k, kd["occ"]), lam, y, Hy, max_iter=max_iter, rtol=rtol)

  def _density(self, st, kd, y):
    """(columns, stars of the density) of the rows y. The density is D = sum occ |psi|^2 (cell average: the number of
    electrons)."""
    H, t = self.H, kd["t"]
    return H.columns(t, y), st.average(self.bm.to_band(H.density(t, kd["occ"], y)))

  def _stress(self, kd, X):
    """K_ab, the band coefficients of sum occ Re conj(u_a) u_b, u = (grad + i k) psi."""
    s = grid4(self.compact.grid, self._box(X))
    u = s[1:]
    if not self.gamma:
      k = jnp.repeat(kd["k"], X.shape[2], axis=0)
      u = u - 1j * k.T[:, :, None, None, None] * s[:1]
    occ = kd["col"].reshape(-1)
    dot = lambda a, b: jnp.einsum("b,bzyx->xyz", occ, jnp.real(a) * jnp.real(b) + jnp.imag(a) * jnp.imag(b))
    return self.bm.to_band(jnp.stack([dot(u[a], u[b]) for a, b in SYM]))

  def _energy(self, st, geo, K, zD, V):
    """Kinetic energy of the orbitals and the derivatives of the total energy, without E_ext, in the
    fields (inverse metric, A', log J) of the map on the product grid, from K (see _stress), density and Hartree
    potential of the orbitals."""
    F3 = float(self.F) ** 3
    Db = st.expand(zD)
    f = self._irfft(jnp.concatenate([self.bf.pad(jnp.concatenate([K, Db[None], jnp.stack(self._grad_band(Db))])),
                                     V[None], jnp.stack([1j * k * V for k in self.d])]))
    K, D, dD, V, dV = f[:6], f[6], f[7:10], f[10], f[11:]
    g, ap, J = geo.g, geo.ap, geo.J
    f = _sym_dot(g, ap)
    e_kin = jnp.mean(sum((0.5 if a == b else 1.0) * g[i] * K[i] for i, (a, b) in enumerate(SYM))
                     + 0.5 * sum(f[a] * (ap[a] * D - dD[a]) for a in range(3)))
    gD = _sym_dot(g, dD)
    rho, s, up, e, er, es = self._xc(geo, D, dD)
    w = TWO_PI3 / F3 * J
    q = sum(x * y for x, y in zip(_sym_dot(g, dV), dV)) / (8.0 * jnp.pi)
    n = jnp.mean(D) / (TWO_PI3 * jnp.mean(J))
    sigma = up[0] * s[0] + up[1] * s[1] + up[2] * s[2]
    c_J = w * (e - er * rho - 2.0 * es * sigma + n * (jnp.sum(V * J) / jnp.sum(J) - V) - q)
    c_ap = jnp.stack([(f[a] * D - 0.5 * gD[a]) / F3 - 4.0 * w * rho * es * up[a] for a in range(3)])
    c_g = jnp.stack([(0.5 if a == b else 1.0) * (K[i] + ap[a] * ap[b] * D - 0.5 * (ap[a] * dD[b] + ap[b] * dD[a])) / F3
                     + (1.0 if a == b else 2.0) * w * (es * s[a] * s[b] - dV[a] * dV[b] / (8.0 * jnp.pi))
                     for i, (a, b) in enumerate(SYM)])
    return e_kin, (c_g, c_ap, c_J)

  def _pull(self, S, theta, states, back, ext):
    """The derivative in theta from the derivatives in the fields of the map; ext: that of E_ext, added."""
    o, flat = S["orb"], lambda x: x.reshape(x.shape[:-3] + (-1,))
    back = (lean.fold_sym6(o, flat(back[0])), lean.fold_covector(o, flat(back[1])), lean.fold_scalar(o, flat(back[2])))
    return lean.map_pull(theta, S["M"], states, *back) + ext

  def _pull_ext(self, S, st, theta, zD, ext):
    """E_ext and its derivative: the charges at the quadrature points times the gradient of the potential."""
    q = S["w"] * st.evaluate(S["x"], zD)
    return jnp.sum(q * ext.v), lean.map_positions_pull(theta, S["M"], ext.y, q[:, None] * ext.dv)

  def energy(self, theta, geo, X, zD, V, tol=1e-8):
    """(parts of the Kohn-Sham energy, derivative in theta, V_H, Poisson steps, Poisson residual) of the orbitals X
    with the density zD, V the start of the Hartree potential."""
    pot = self.potential(geo, zD, V, tol)
    kin, back = self.f_energy(self.st, geo.grid(), self.f_stress(self.kd, X), zD, pot.VH)
    ext, g = self.f_pull_ext(self.S, self.st, theta, zD, geo.ext._replace(stars=None))
    g = self.f_pull(self.S, theta, geo.states, back, g)
    return {"kin": kin, "ext": ext, "h": pot.e_h, "xc": pot.e_xc}, g, pot.VH, pot.n_pcg, pot.miss

  def _images(self, r, a):
    """Vectors (P, 27, 3) and distances from the nearest images of atom a, and their cells."""
    A, Ai = self.A, np.linalg.inv(self.A)
    L = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float64)
    d = r + jnp.asarray(self.pos)[a]
    n0 = jnp.round(d @ Ai)
    v = (d - n0 @ A)[:, None, :] - L @ A
    return v, jnp.sqrt(jnp.sum(v * v, axis=-1) + 1e-20), n0, L

  def _grid(self, M, theta):
    """Positions and Jacobian determinants at the points of the grid of the orbitals."""
    ld, r = lean.map_fields(theta, M, jnp.asarray(self._xi()))[2:4]
    return r, jnp.exp(ld)

  def _xi(self):
    m = self.m
    return 2.0 * np.pi * np.stack(np.meshgrid(*[np.arange(m) / m] * 3, indexing="ij"), axis=-1).reshape(-1, 3)

  def _atoms(self, kd, grid):
    """The orbitals to start from: Bloch sums of a minimal set of Slater orbitals."""
    if self.uniform:
      return self._load(jax.vmap(self._bloch)(kd["k"]))
    return self._load(self._bloch_sums(jnp.asarray(self._xi()), *grid, kd["k"]))

  def _bloch(self, k):
    """Bloch sums of plane waves (n_basis, orbitals) at one k (3,), in closed form."""
    q = (self.G + k) @ self.B
    s = jnp.maximum(jnp.sqrt(jnp.sum(q * q, axis=1)), 1e-7)
    out = []
    for a, n, l, c, z in self.ao:
      w = 1.0 / (z - 1j * s)
      if l == 0:
        f = math.factorial(n) * jnp.imag(w ** (n + 1)) / s
      else:
        f = (math.factorial(n - 1) * jnp.imag(w ** n) / s - math.factorial(n) * jnp.real(w ** (n + 1))) / s
        f = -1j * f * q[:, c] / s
      out.append(f * jnp.exp(1j * (q @ self.pos[a])))
    x = jnp.stack(out, axis=1)
    return x / jnp.linalg.norm(x, axis=0)

  def _bloch_sums(self, xi, r, J, k):
    """Bloch sums (nk, n_basis, orbitals) from the values at the points xi, where the map gives r and J."""
    m, wave = self.m, lambda x: jnp.exp(2j * jnp.pi * (x @ k.T))
    back = jnp.conj(wave(xi / (2.0 * jnp.pi))) * jnp.sqrt(J)[:, None]
    at = jnp.asarray(np.ravel_multi_index(tuple((self.G % m).T), (m,) * 3))

    def one(t):
      a, n, l, c, z = t
      v, q, n0, L = self._images(r, a)
      f = q ** (n - 1.0) * jnp.exp(-z * q) * jnp.where(l == 0, 1.0, v[..., c] / q)
      g = wave(n0) * (f @ wave(jnp.asarray(L))) * back
      x = jax.lax.fft(g.T.reshape((-1,) + (m,) * 3), jax.lax.FftType.FFT, (m,) * 3).reshape(k.shape[0], -1)[:, at]
      return x / jnp.linalg.norm(x, axis=1, keepdims=True)

    return jnp.moveaxis(jax.lax.map(one, tuple(jnp.asarray(v) for v in zip(*self.ao))), 0, 2)

  def _atom_density(self, st, grid):
    """Stars of the density of free atoms, scaled to the number of electrons."""
    norm = lambda z: z * self.ne / jnp.real(z[int(np.argmin(self.stars.G2))])
    if self.uniform:
      s, z = jnp.maximum(jnp.sqrt(st.G2), 1e-7), 0.0
      for a in range(len(self.Z)):
        f = 0.0
        for n, _, o, e in slater_shells(self.Z[a]):
          f = f + o * jnp.imag((2.0 * e - 1j * s) ** (-2 * n)) / s * (2.0 * e) ** (2 * n + 1) / (2 * n)
        z = z + f * jnp.exp(1j * (st.G @ self.pos[a]))
      return norm(z)
    D, (r, J) = 0.0, grid
    for a in range(len(self.Z)):
      _, q, _, _ = self._images(r, a)
      for n, l, o, z in slater_shells(self.Z[a]):
        c = (2.0 * z) ** (2 * n + 1) / math.factorial(2 * n) / (4.0 * math.pi)
        D = D + o * c * jnp.sum(q ** (2 * n - 2) * jnp.exp(-2.0 * z * q), axis=1)
    D = D * J * TWO_PI3
    return norm(st.average(self.bm.to_band(D.reshape((self.m,) * 3))))

  def _load(self, x):
    """Orbitals in the layout of the solver from (nk, n_basis, orbitals), the first nb and the rest: at Gamma their
    real parts, two in a column. Missing ones are the lowest plane waves."""
    miss = self.nb0 - x.shape[2]
    if self.gamma:
      at = {tuple(g): i for i, g in enumerate(self.G.tolist())}
      neg = np.array([at[tuple(g)] for g in (-self.G).tolist()], dtype=np.int32)
    if miss > 0:
      low = np.argsort(np.sum((self.G @ self.B) ** 2, axis=1), kind="stable")[: miss]
      e = (np.arange(self.G.shape[0])[:, None] == low).astype(complex)
      if self.gamma:
        e = e * np.where(np.arange(self.G.shape[0]) <= neg, 1.0, 1j)[:, None]
      x = jnp.concatenate([x, jnp.broadcast_to(jnp.asarray(e), (x.shape[0],) + e.shape)], axis=2)
    if self.gamma:
      x = 0.5 * (x + jnp.conj(lean.take(x, jnp.asarray(neg), axis=1)))
      x = x[:, :, 0::2] + 1j * x[:, :, 1::2]
    b = self.nb // 2 if self.gamma else self.nb
    return x[:, :, :b], x[:, :, b:]

  def start(self, theta=None):
    """(X, stars of D) of free atoms. The orbitals that X has no room for are kept: `scf` looks for the first states in
    the span of all."""
    grid = None if self.uniform else self.f_grid(self.S["M"], theta)
    X, self.rest = self.f_atoms(self.kd, grid)
    return X, self.f_atom_density(self.st, grid)

  def flat(self):
    """(Geometry, stars of a uniform density, V_H = 0) of the identity map without V_ext, from numpy."""
    st, h, grid = self.stars.size, self.F // 2 + 1, (self.F,) * 3
    zD, V, U = np.zeros(st, complex), np.zeros((self.F, self.F, h), complex), np.zeros(st, complex)
    zD[int(np.argmin(self.stars.G2))] = self.ne
    if self.uniform:
      return Geometry(None, self.J0, None, U), zD, V
    g0, Jh = np.asarray([self.g0[a, b] for a, b in SYM]).reshape(6, 1, 1, 1), np.zeros(V.shape, complex)
    P, Jh[0, 0, 0] = self.H.flat_metric(), self.J0
    return Geometry(np.broadcast_to(g0, (6,) + grid), np.full(grid, self.J0), P, U, np.zeros((3,) + grid), Jh), zD, V

  def jobs(self, theta=None) -> dict:
    """The compiled functions with arguments for a lean_compile.Queue: atoms, first, change, eigen, density and stress
    depend on the k-points; geometry, external, pull and pull_ext (map only) need `prepare`."""
    S, st, kd, M = self.S, self.st, self.kd, self.S.get("M")
    geo, zD, V = self.flat()
    z = zD.copy()
    z[-1] += 1e-3
    n, half, m = self.G.shape[0], 2 if self.gamma else 1, (self.m,) * 3
    X, u = np.broadcast_to(np.eye(n, self.nb // half, dtype=complex), (self.nk, n, self.nb // half)), np.zeros(m, np.float32)
    F, lam = Field(np.zeros(m), u, np.zeros((self.N,) * 3, np.float32)), np.zeros((self.nk, self.nb))
    y = np.zeros((self.nk, self.nb, n), float if self.gamma else complex)
    grid = None if self.uniform else (np.zeros((self.m ** 3, 3)), np.ones(self.m ** 3))
    out = {"first": Job(self.f_first, (kd, F, geo.P, X, self.rest)), "change": Job(self.f_change, (kd, u, y, y)),
           "eigen": Job(self.f_eigen, (kd, F, geo.P, lam, y, y + 1e-3, 1, 0.0)), "density": Job(self.f_density, (st, kd, y)),
           "local": Job(self.f_local, (st, (zD,) if self.uniform else (zD, zD), zD, zD)), "xc": Job(self.f_xc, (st, geo.grid(), z)),
           "potential": Job(self.f_potential, (st, geo.grid(), z, V, 1e-2, (zD, 0.0))),
           "atoms": Job(self.f_atoms, (kd, grid)), "atom_density": Job(self.f_atom_density, (st, grid))}
    if not self.uniform:
      F, b = (self.F,) * 3, 2 * self.n - 1
      out["grid"], out["stress"] = Job(self.f_grid, (M, theta)), Job(self.f_stress, (kd, X))
      out["energy"] = Job(self.f_energy, (st, geo.grid(), np.zeros((6, b, b, self.n), complex), zD, V))
    if "orb" in S:
      out["geometry"], out["external"] = Job(self.f_geometry, (S, st, theta)), Job(self.f_external, (S, st, theta))
      states, back = np.zeros((len(theta), 24, self.orb.size.size)), (np.zeros((6,) + F), np.zeros((3,) + F), np.zeros(F))
      out["pull"] = Job(self.f_pull, (S, theta, states, back, np.zeros_like(theta)))
      x = S["x"]
      ext = External(None, np.zeros(len(x)), np.zeros(x.shape), np.zeros((len(theta),) + x.T.shape))
      out["pull_ext"] = Job(self.f_pull_ext, (S, st, theta, zD, ext))
    return out

  def geometry(self, theta=None):
    if self.uniform:
      return Geometry(None, self.J0, None, jnp.asarray(self.uniform_potential()))
    theta = jnp.asarray(theta)
    return self.f_geometry(self.S, self.st, theta)._replace(ext=self.f_external(self.S, self.st, theta))

  def scf(self, geo, zD, X, V=None, *, e_tol=1e-8, rho_tol=1e-6, max_iter=60, steps=24, rtol=1e-2,
          eta=0.1, beta=0.7, history=8, p_tol=1e-2, e_nn=0.0, again=1e-2, log=None):
    """Self-consistent density by Pulay mixing of the star coefficients of D, until the energy changes by less than
    e_tol and the residual of D is below rho_tol per electron with a Poisson equation solved to its tolerance
    ("converged" in the result), or for max_iter iterations. p_tol: relative tolerance of the first Poisson
    solution, the later ones follow the residual of the density. again: H y, updated in single precision, is
    calculated anew when this residual has fallen by this factor."""
    w, mixer = np.asarray(self.stars.mult), Mixer(self.stars, beta, history)
    V = np.zeros((self.F, self.F, self.F // 2 + 1), dtype=complex) if V is None else V
    zD = np.asarray(zD)
    U, y = (geo.U,) if geo.ext is None else (geo.U, geo.ext.stars), None
    v = Hy = E_old = None
    ptol, limit, converged = float(p_tol), 0.0, False
    n_eig = n_pcg = 0
    for it in range(1, max_iter + 1):
      pot = self.potential(geo, zD, V, ptol)
      F, dU = self.f_local(self.st, U, pot.v, pot.v if y is None else v)
      for seed in range(3):
        s = self.f_first(self.kd, F, geo.P, X, self.rest) if y is None else self.f_change(self.kd, dU, y, Hy)
        lam, y, Hy, i = self.f_eigen(self.kd, F, geo.P, *s, steps, rtol)
        new, zO = self.f_density(self.st, self.kd, y)
        lam_h, zO, e_dc, i, j, miss = jax.device_get((lam, zO, pot.e_dc, i, pot.n_pcg, pot.miss))
        if np.all(np.isfinite(lam_h)):
          break
        X, y = np.asarray(X) * (1.0 + 1e-9 * np.random.default_rng(seed).normal(size=X.shape)), None
      X, v, V = new, pot.v, pot.VH
      n_eig, n_pcg = n_eig + int(i), n_pcg + int(j)
      E = float(np.sum(self.occ * lam_h) + e_dc + e_nn)
      R = zO - zD
      dr = float(np.sqrt(np.sum(w * np.abs(R) ** 2)) / self.ne)
      dE = None if E_old is None else E - E_old
      if log:
        log(f"  scf {it:2d}  E {E:.10f}  dE {0.0 if dE is None else dE:+.2e}  drho {dr:.2e}  eig {int(i)}  pcg {int(j)}")
      if not np.isfinite(E):
        break
      mixer.add(zD, R)
      converged = dE is not None and abs(dE) < e_tol and dr < rho_tol and float(miss) <= 1.01 * ptol
      if converged:
        break
      E_old = E
      limit = limit or again * dr
      if dr < limit:
        y, limit = None, again * dr
      ptol = min(1e-2, max(1e-10, eta * dr))
      zD = mixer.next()
    return {"E": E, "lam": lam, "X": X, "zD": zO, "V": V, "iterations": it, "eig_steps": n_eig, "pcg": n_pcg,
            "drho": dr, "dE": dE, "poisson": float(miss), "converged": converged}

  def residual(self, geo, r) -> float:
    """The largest |H x - lam x| in Ha of the states that scf returned in r, with H of the density they give, all
    products in double precision."""
    pot = self.potential(geo, r["zD"], r["V"], 1e-8)
    F, _ = self.f_local(self.st, (geo.U,) if geo.ext is None else (geo.U, geo.ext.stars), pot.v, pot.v)
    lam, y, Hy = map(np.asarray, self.f_first(self.kd, F, geo.P, r["X"], 0.0 * self.rest))
    return float(np.sqrt(np.max(np.sum(np.abs(Hy - lam[..., None] * y) ** 2, axis=-1))))


__all__ = [
  "Geometry",
  "Mixer",
  "Potential",
  "Problem",
  "Stars",
]
