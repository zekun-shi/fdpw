"""Optimization of the coordinate map with fdpw.lean_solver.

make_metric     the curvature of the energy in the parameters of the map, from the part of the moved
                orbitals that the basis cannot hold;
make_transport  orbitals, density and potential carried along with a change of the map;
MapObjective    parameters -> (energy, derivative): the self-consistent solution at the trial map,
                started from that of the last accepted map;
train           the first layer alone, then all layers, by fdpw.lean_opt;
save_map, load_map   files of maps.
"""

from __future__ import annotations

import hashlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from fdpw import lean
from fdpw.lean_compile import Compiled, Job, to_device


def make_transport(q):
  """(transport, o): transport(M, st, o, theta0, theta1, X, D, V) -> (X, D, V) in the new map, and its constant arrays.
  The orbitals, density and potential stay in place to first order in the displacement of the grid points.

  With xi moved by d = (dr/dxi)^-1 (r_1 - r_0) a half-density changes by (d.grad + div d / 2), the
  density D by div(d D) and a scalar by d.grad. Orbitals at Gamma only."""
  m, n = q.m, q.n
  d = lean.signed(m).astype(np.float64)
  h = [d.reshape(-1, 1, 1), d.reshape(1, -1, 1), np.arange(m // 2 + 1, dtype=np.float64).reshape(1, 1, -1)]
  pos = np.ravel_multi_index(tuple((q.compact.G - np.asarray(q.compact.grid.lo)).T), (m,) * 3)

  def transport(M, st, o, th0, th1, X, zD, V):
    v = lean.expand_vector(o, lean.displacement(th0, th1, M, o["x"])).reshape(3, m, m, m)
    ft = lambda f: jnp.fft.rfftn(f, axes=(-3, -2, -1)) / float(m) ** 3
    bt = lambda f: jnp.fft.irfftn(f, s=(m,) * 3, axes=(-3, -2, -1)) * float(m) ** 3
    div = bt(sum(1j * k * w for k, w in zip(h, ft(v))))
    c = q._box(X)
    g = np.arange(n) + q.compact.grid.lo[0]
    ax = [g.reshape(-1, 1, 1), g.reshape(-1, 1), g]
    t = lambda f: jnp.transpose(f, (2, 1, 0))
    w = 0.5 * t(div) * q._to_grid(c)
    for i, a in enumerate(ax):
      w = w + t(v[i]) * q._to_grid(-1j * a * c)
    y = jnp.fft.fftn(jnp.conj(jnp.transpose(w, (0, 3, 2, 1))), axes=(1, 2, 3)) / float(m) ** 3
    dX = lean.take(y.reshape(y.shape[0], -1), jnp.asarray(pos), axis=1)
    X = X + dX.T[None]
    D = q.bm.from_band(st.expand(zD))
    zD = zD + st.average(q.bm.crop(sum(1j * a * w for a, w in zip(h, ft(v * D)))))
    dV = jnp.sum(v * q.bm.from_band(jnp.stack(q._grad_band(q.bf.crop(V)))), axis=0)
    return X, zD, V + q.bf.pad(q.bm.to_band(dV))

  return transport, {k: v for k, v in q.orb_m.arrays().items() if k in ("x", "inv", "op", "R")}


def make_metric(q, shape):
  """(M, D, theta, X, f, states) -> (G, W), matrices in the parameters of the map, and D, its constant arrays.

  G: the curvature of the truncation error of the orbitals X at Gamma, with occupations 2 f.

  With the physical orbitals fixed, d theta_j moves the half-densities psi by
  d_j psi = (v_j . grad + div v_j / 2) psi, v_j = (dr/dxi)^-1 dr/dtheta_j. The part of d_j psi outside the
  orbital basis is lost, which costs its kinetic energy:
  G_jk = sum_i 2 f_i Re <Q d_j psi_i | T | Q d_k psi_i>, Q the projector on the rest of the double grid.
  This is the Gauss-Newton part of the second derivative of the energy: it leaves out the terms with the
  residual of the orbitals and the response of the orbitals inside the basis, which lowers it.

  W: the mean over the electrons of g_max v_j . g_max v_k, the squared phase by which a step of the map
  moves the highest plane wave of the basis. G holds as long as this is small."""
  m, (L, ns) = q.m, shape
  orb = q.orb_m
  o = orb.arrays()
  k = lean.signed(m).astype(np.float32)
  keep = np.ones(m, dtype=bool)
  if m % 2 == 0:
    k[m // 2], keep[m // 2] = 0.0, False
  gather = np.full(m ** 3, q.G.shape[0], dtype=np.int32)
  gather[np.ravel_multi_index(tuple(np.mod(q.G, m).T), (m,) * 3)] = np.arange(q.G.shape[0])
  outside = (gather == q.G.shape[0]) & (keep[:, None, None] & keep[None, :, None] & keep[None, None, :]).reshape(-1)
  D = {"x": o["x"], "inv": o["inv"], "op": o["op"], "rep": orb.rep.astype(np.int32),
       "w": np.sqrt(orb.size / float(m) ** 3).astype(np.float32), "gather": gather, "out": outside.reshape((m,) * 3),
       "R": o["R"].astype(np.float32)}
  n, (K, Vr, Vi) = q.S["M"]["n"].shape[0], (np.asarray(q.S["M"][x]) for x in ("K", "Vr", "Vi"))
  first, second = K[6:9, None, n:], K[:6, None, :n]
  D["K"] = np.concatenate([np.concatenate([first * Vi, first * Vr], axis=2),
                           np.concatenate([second * Vr, -second * Vi], axis=2)]).reshape(9 * ns, 2 * n).astype(np.float32)
  kk = [k.reshape(-1, 1, 1), k.reshape(1, -1, 1), k.reshape(1, 1, -1)]
  axes, scale = (-3, -2, -1), np.float32(float(m) ** 3)
  length = np.linalg.cholesky(q.A @ q.A.T / (2.0 * np.pi) ** 2).astype(np.float32) * q.Gb

  def velocities(M, D, states):
    """v and div v, (4, ns, L, P), from the states of lean.map_fields: a parameter of layer l moves the points after it by dy,
    so xi by v = Q^-1 dy, and div v = d log det Q / dtheta - v . grad log det Q = tr(m^-1 dm) - 2 v . A'."""
    y, Q, Qi, a = lean.unpack(states)
    ph = M["n"] @ y.reshape(3, -1)
    waves = jnp.concatenate([jnp.cos(ph), jnp.sin(ph)]).astype(jnp.float32)
    d = (D["K"] @ waves).reshape((9, ns) + y.shape[1:])
    i, j = np.asarray(lean.SYM).T
    c = (np.where(i == j, 1.0, 2.0).reshape(6, 1, 1) * lean._mm(Q, Qi)[i, j]).astype(jnp.float32)
    v = jnp.sum(Qi.astype(jnp.float32)[:, :, None] * d[None, :3], axis=1)
    div = jnp.sum(c[:, None] * d[3:], axis=0) - 2.0 * jnp.sum(v * a.astype(jnp.float32)[:, None], axis=0)
    return jnp.concatenate([v, div[None]])

  def curvature(M, D, theta, X, f, states=None):
    states = lean.map_fields(theta, M, D["x"])[4] if states is None else states
    v = velocities(M, D, states)
    _, _, Qi, a = lean.unpack(states)
    l, ap = (Qi[:, :, -1] * D["w"]).astype(jnp.float32), a[:, -1].astype(jnp.float32)
    X = (X * jnp.sqrt(f)).astype(jnp.complex64).T
    nb = X.shape[0]
    X = jnp.concatenate([X, jnp.zeros((nb, 1), X.dtype)], axis=1)
    c = lean.take(X, D["gather"], axis=1).reshape(nb, m, m, m)
    psi = jnp.fft.ifftn(jnp.stack([c] + [1j * a * c for a in kk]), axes=axes) * scale
    R3 = lean.take(jnp.transpose(D["R"], (1, 2, 0)), D["op"], axis=2)

    def one(v):
      v = lean.take(v, D["inv"], axis=2)
      w, div = jnp.sum(R3[:, :, None] * v[None, :3], axis=1).reshape(3, ns, m, m, m), v[3].reshape(ns, m, m, m)
      d = 0.5 * div[:, None] * psi[0] + sum(w[i][:, None] * psi[i + 1] for i in range(3))
      y = jnp.where(D["out"], jnp.fft.fftn(d, axes=axes) / scale, 0.0)
      z = jnp.fft.ifftn(jnp.stack([y] + [1j * a * y for a in kk]), axes=axes) * scale
      z = lean.take(z.reshape(4, ns, nb, -1), D["rep"], axis=3)
      z = z[1:] - ap[:, None, None] * z[0]
      r = jnp.stack([sum(l[i, j] * z[i] for i in range(3)) for j in range(3)], axis=1).reshape(ns, -1)
      return jnp.concatenate([jnp.real(r), jnp.imag(r)], axis=1)

    r = jax.lax.map(one, jnp.transpose(v, (2, 0, 1, 3))).reshape(L * ns, -1).astype(jnp.float64)
    e = jnp.sum(jnp.abs(lean.take(psi[0].reshape(nb, -1), D["rep"], axis=1)) ** 2, axis=0) * D["w"] ** 2
    z = jnp.einsum("aslp,ab->lsbp", v[:3], length) * jnp.sqrt(e / jnp.sum(e))
    z = z.reshape(L * ns, -1).astype(jnp.float64)
    return 2.0 * (r @ r.T), z @ z.T

  return curvature, D


class MapObjective:
  """The self-consistent energy at Gamma as a function of the parameters of the map, for
  fdpw.lean_opt.minimize: trial, accept, curvature, noise."""

  def __init__(self, q, *, layers=4, final=(1e-8, 1e-6), loose=(1e-4, 3e-3), steps=12, rtol=3e-2, log=None, atoms=None):
    self.q, self.shape = q, (int(layers), int(q.S["M"]["Vr"].shape[0]))
    self.final, self.loose, self.steps, self.rtol, self.log = final, loose, steps, rtol, log
    transport, self.o = make_transport(q)
    self.f_transport = Compiled(transport)
    self.occ = q.occ[0, ::2 if q.gamma else 1] / 2.0
    self.e_nn = q.nuclear_energy()
    self.restart()
    self.atoms = atoms
    if atoms is None:
      curvature, self.D = make_metric(q, self.shape)
      self.f_curvature = Compiled(curvature)

  def restart(self):
    """Forget the maps so far."""
    self.state = None
    self.n_scf = self.n_iter = self.n_eig = self.n_pcg = self.failed = 0
    self.seconds = {"start": 0.0, "scf": 0.0, "grad": 0.0}

  def to_device(self):
    to_device(self.o)
    if self.atoms is None:
      to_device(self.D)

  def jobs(self) -> dict:
    """Compiled functions with arguments for a lean_compile.Queue."""
    q, theta = self.q, np.zeros(self.shape)
    _, zD, V = q.flat()
    X = np.eye(q.G.shape[0], q.nb // 2 if q.gamma else q.nb, dtype=complex)
    jobs = {"transport": Job(self.f_transport, (q.S["M"], q.st, self.o, theta, theta, X[None], zD, V))}
    if self.atoms is None:
      jobs["curvature"] = Job(self.f_curvature, (q.S["M"], self.D, theta, X, self.occ))
    return jobs

  def trial(self, z, e_tol, launched=None):
    """(F, dF/dz, state) with the self-consistent energy converged to about e_tol; F is NaN if it does not converge."""
    q, t0 = self.q, time.perf_counter()
    th = jnp.asarray(z.reshape(self.shape))
    geo = q.geometry(th)
    if self.state is None:
      (X, zD), V = q.start(th), None
    else:
      X, zD, V = self.f_transport(q.S["M"], q.st, self.o, self.state["theta"], th, *self.state["scf"])
    e_tol = 1e-5 if e_tol is None else min(max(e_tol, self.final[0]), self.loose[0])
    rho_tol = min(max(self.final[1] * e_tol / self.final[0], self.final[1]), self.loose[1])
    t1 = time.perf_counter()
    r = q.scf(geo, zD, X, V, e_nn=self.e_nn, e_tol=e_tol, rho_tol=rho_tol, steps=self.steps, rtol=self.rtol)
    t2 = time.perf_counter()
    zD = jnp.asarray(r["zD"])
    tol = 3e-6
    e, g, V, i, miss = q.energy(th, geo, r["X"], zD, r["V"], tol)
    e, g, i, miss = jax.device_get((e, g, i, miss))
    good = r["converged"] and miss <= 1.01 * tol
    F, self.failed = float(sum(e.values())) + self.e_nn if good else np.nan, self.failed + (not good)
    t3 = time.perf_counter()
    self.seconds["start"] += t1 - t0
    self.seconds["scf"] += t2 - t1
    self.seconds["grad"] += t3 - t2
    self.n_scf, self.n_iter = self.n_scf + 1, self.n_iter + r["iterations"]
    self.n_eig, self.n_pcg = self.n_eig + r["eig_steps"], self.n_pcg + r["pcg"] + int(i)
    if self.log:
      self.log(f"  trial {self.n_scf:3d}  F {F:.8f}  scf {r['iterations']} eig {r['eig_steps']} pcg {r['pcg']}+{int(i)}"
               f"  drho {r['drho']:.1e}  tol {rho_tol:.1e}  {1e3 * (t3 - t0):.0f} ms")
    return F, np.asarray(g).reshape(-1), {"theta": th, "scf": (r["X"], zD, V), "e_tol": e_tol}

  def accept(self, state):
    self.state, th = state, state["theta"]
    if self.atoms is None:
      self.G = self.f_curvature(self.q.S["M"], self.D, th, state["scf"][0][0], self.occ)
    else:
      self.G = self.atoms.metric(th)

  def curvature(self, state):
    return self.G

  def noise(self, state):
    return 2.0 * state["e_tol"]


def train(obj, limit, *, atoms=None, first_steps=30, first_ha=0.1, atom_steps=100, atom_mev=50.0, slack=0.002, steps=120,
          stop_mev=10.0, stop_steps=3, log=None, trace=None, **opts):
  """(theta, F, stages) of the optimized map. With `atoms`, a lean_atoms.AtomObjective: first the map for free
  atoms. Its first layer alone moves until S is below first_ha per atom or falls by less than a tenth in 5 steps
  (at most first_steps); then all layers, until S per atom falls by less than atom_mev in 10 steps. The crystal
  follows from there (without atoms: from first_steps steps of the first layer) until its energy per atom falls
  by less than stop_mev in stop_steps steps. stages: what `minimize` reports about each."""
  from fdpw.lean_opt import minimize

  for x in (obj, atoms):
    if x is not None:
      x.restart()
  atom, z, t0, stages = len(obj.q.Z) / 27211.386245988, np.zeros(limit.n), time.perf_counter(), {}
  first = dict(steps=first_steps, span=np.eye(limit.n, obj.shape[1]), log=trace, **opts)
  stop = lambda mev, k: lambda h, held: len(h) > k and h[-1 - k] - h[-1] < mev * atom
  if atoms is not None:
    near = lambda h, held: h[-1] < first_ha * len(obj.q.Z) or len(h) > 5 and h[-6] - h[-1] < 0.1 * h[-1]
    z, S, _, stages["free atoms, first layer"] = minimize(atoms, limit, z, radius=1.0, slack=slack, stop=near, **first)
    z, S, _, stages["free atoms"] = minimize(atoms, limit, z, steps=atom_steps, radius=1.0, slack=slack, stop=stop(atom_mev, 10),
                                             log=trace, **opts)
    opts["radius"] = 0.05
    if log:
      log(f"free atoms: {atoms.count} maps, {1e3 * (time.perf_counter() - t0) / atoms.count:.1f} ms each, S {S:.6f}")
  elif first_steps:
    obj.q.finish()
    z, F, h, stages["first layer"] = minimize(obj, limit, z, **first)
    if log:
      log(f"first layer: {len(h) - 1} steps, F {F:.8f}, SCFs {obj.n_scf}")
  obj.q.finish()
  t0 = time.perf_counter()
  for k in obj.seconds:
    obj.seconds[k] = 0.0
  z, F, h, stages["crystal"] = minimize(obj, limit, z, steps=steps, stop=stop(stop_mev, stop_steps), log=trace, **opts)
  stages["failed SCFs"] = obj.failed
  if log:
    t, busy = time.perf_counter() - t0, sum(obj.seconds.values())
    log(f"crystal: {len(h) - 1} steps, F {F:.8f}, SCFs {obj.n_scf}, SCF iterations {obj.n_iter}, eigensolver steps "
        f"{obj.n_eig}, Poisson steps {obj.n_pcg}, seconds " + " ".join(f"{k} {v:.2f}" for k, v in obj.seconds.items())
        + f" rest {t - busy:.2f}")
    if stages["crystal"]["end"] != "stop" or obj.failed:
      log(f"NOTE the optimization ended by '{stages['crystal']['end']}' and not by its test; SCFs that failed: {obj.failed}")
  return z.reshape(obj.shape), F, stages


def map_digest(theta, basis) -> str:
  """sha256 of the numbers of a map."""
  h = hashlib.sha256()
  for x, t in ((theta, np.float64), (basis[0], np.int64), (basis[1], np.complex128)):
    h.update(np.ascontiguousarray(x, dtype=t).tobytes())
  return h.hexdigest()


def save_map(file, theta, basis, crystal, **more):
  """Writes a map with the crystal it belongs to. The star functions go with it: those of a shell differ between linear
  algebra libraries."""
  with open(file, "wb") as f:
    np.savez(f, theta=theta, N_pos=basis[0], V_pos=basis[1], A=crystal.cell_vectors, positions=crystal.positions,
             charges=crystal.charges, **more)


def load_map(file, crystal):
  """(theta, basis) of a file of `save_map`, if it belongs to this crystal."""
  m = dict(np.load(file))
  try:
    for k, x in (("A", crystal.cell_vectors), ("positions", crystal.positions), ("charges", crystal.charges)):
      if np.shape(m[k]) != np.shape(x) or not np.allclose(m[k], x, rtol=0.0, atol=1e-8):
        raise ValueError(f"{file} belongs to another crystal: {k}")
    theta, N, V = m["theta"], m["N_pos"], m["V_pos"]
  except KeyError as e:
    raise ValueError(f"{file} is not a map of save_map: no {e}") from None
  if (theta.ndim != 2 or V.shape != (theta.shape[1], len(N)) or N.shape[1:] != (3,) or not np.array_equal(N, np.rint(N))
      or not all(np.all(np.isfinite(x)) for x in (theta, N, V))):
    raise ValueError(f"{file}: arrays that make no map")
  return theta, (N, V)


__all__ = [
  "MapObjective",
  "load_map",
  "make_metric",
  "make_transport",
  "map_digest",
  "save_map",
  "train",
]
