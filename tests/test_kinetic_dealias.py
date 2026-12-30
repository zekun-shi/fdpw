"""Pins the DEALIASED Laplace-Beltrami kinetic energy against an independent oracle.

  JAX_PLATFORMS=cpu python -m pytest tests/test_kinetic_dealias.py -x -q

WHY. The production kinetic term is a quadrature of

    E_kin = 1/2 integral W^dag g^-1 W dxi,     W = grad S - A' S

on the COARSE grid, i.e. the same grid whose full FFT cube the wavefunction
already occupies (`freq_mask_method: cubic` keeps every bin, so the wavefunction
bandwidth equals the coarse Nyquist in every direction). The triple product
therefore wraps for ANY spatially varying metric: this is precisely the aliasing
Gygi PRB 48, 11692 warns about ("care must be taken to insure that no fast
Fourier transform (FFT) aliasing errors appear in the representation of the
metric tensor and of its determinant"). The sign of the wrap is the phase of the
aliased Fourier component and is therefore map-dependent; on the converged
silicon NCPP map it is NEGATIVE (E_kin 3.041073 Ha reported against a converged
6.833960 Ha), so the outer optimizer that adapts the map descends on the
artefact and drove the total below the converged plane-wave floor.

The quadratic form itself is NOT wrong: g^-1 is SPD, A' is exact autodiff, the
frequency labels and the FFT normalisation match between branches. What follows
checks exactly that -- that the defect is quadrature and nothing else -- with an
oracle that shares NO code with the operator under test:

  * the oracle evaluates S and grad S by DIRECT Fourier summation at random xi
    points (no FFT, no grid, no padding) and takes g^-1 and A' from the flow by
    autodiff AT THOSE POINTS (no interpolation), then Monte-Carlo integrates;
  * the dealiased operator must agree with it, the coarse one must be further off;
  * refining the kinetic quadrature grid must converge (Cauchy).

It also pins the guarantees the fix has to keep: identity flows are unaffected,
and kernels built without `kin_dealias_method` behave exactly as before.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
import flax.nnx as nnx

import fdpw
from fdpw import operators as op
from fdpw.analytic_flow import AnalyticFlow
from fdpw.grids import build_fft_grids, g_vectors, make_frequency_mask
from fdpw.laplace_beltrami import (
  get_lb_kernels, identity_lb_kernels, kin_shape_for_dealias,
)

N_COARSE = 8
DIM = 3
XI_VOL = (2.0 * np.pi) ** DIM


class BandedGradientFlow(nnx.Module):
  """x(xi) = M (xi + grad phi(xi)) with phi = -sum_q a_q cos(Q_q . xi).

  A Brenier gradient map whose metric bandwidth is set EXACTLY by the chosen Q,
  which is what makes it the right probe for Gygi's aliasing warning. The
  Jacobian in xi is J = I + sum_q a_q Q_q Q_q^T cos(Q_q . xi), symmetric and
  positive definite whenever sum_q |a_q| |Q_q|^2 < 1, so the map is a torus
  diffeomorphism at every parameter value and nothing here tests a broken map.

  Putting |Q| at (or near) a multiple of the coarse grid size N reproduces the
  production failure: those Fourier components of the metric and of
  A' = 1/2 grad log|J| alias straight down to LOW frequencies, where the
  orbitals carry all their weight, so the coarse quadrature is wrong at first
  order rather than in some far tail.
  """

  def __init__(self, cell, Q, amps):
    self.M = jnp.asarray(np.asarray(cell, dtype=np.float64)) / (2.0 * jnp.pi)
    self.Q = jnp.asarray(np.asarray(Q, dtype=np.float64))
    self.a = jnp.asarray(np.asarray(amps, dtype=np.float64))

  def _u(self, xi):
    return jnp.sum(self.a[:, None] * jnp.sin(self.Q @ xi)[:, None] * self.Q, axis=0)

  def forward(self, xi):
    return self.M @ (xi + self._u(xi))

  def forward_logdet(self, xi):
    Jd = jax.jacfwd(lambda z: z + self._u(z))(xi)
    return jnp.log(jnp.abs(jnp.linalg.det(self.M))) + jnp.log(jnp.abs(jnp.linalg.det(Jd)))


def _cell():
  return np.eye(3) * 6.0


def _banded_flow(fill=0.6, q=4):
  """Metric power placed at |n| = q, hence beats at 2q = N_COARSE, which aliases to DC."""
  Q = np.array([[q, 0, 0], [0, q, 0], [0, 0, q]], dtype=np.float64)
  n2 = (Q ** 2).sum(1)
  a = fill / n2.sum() * np.ones(len(Q))
  return BandedGradientFlow(_cell(), Q, a)


def _analytic_flow(amplitude=0.5):
  """Gygi's analytic atom-centred map (PRB 48, 11692 / PRB 52, R2229)."""
  A = jnp.asarray(_cell())
  pos = jnp.asarray([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]])
  return AnalyticFlow(
    event_shape=(3,), rngs=nnx.Rngs(0), atom_positions=pos, cell_vectors=A,
    amplitude=amplitude, kernel="gygi", A_trainable=False, flow_trainable=False,
  )


MAPS = {"banded": _banded_flow, "gygi_analytic": _analytic_flow}


def _setup(num_bands=3, seed=0):
  """Coefficient grid on the FULL cubic mask (production `freq_mask_method`)."""
  grid = (N_COARSE,) * DIM
  mask = make_frequency_mask(grid, mode="cubic")
  flat_idx = np.flatnonzero(np.asarray(mask).ravel())
  key = jax.random.PRNGKey(seed)
  kr, ki = jax.random.split(key)
  M = (jax.random.normal(kr, (len(flat_idx), num_bands))
       + 1j * jax.random.normal(ki, (len(flat_idx), num_bands)))
  Q, _ = jnp.linalg.qr(M)
  c = np.zeros((1, 1, num_bands, int(np.prod(grid))), dtype=np.complex128)
  for b in range(num_bands):
    c[0, 0, b, flat_idx] = np.asarray(Q[:, b])
  c = jnp.asarray(c.reshape((1, 1, num_bands) + grid))
  occ = jnp.ones((1, 1, num_bands), dtype=jnp.float64)
  return grid, c, occ


def _mc_oracle(flow, grid, c, occ, k_xi, strata=16, reps=6, seed=7):
  """E_kin by stratified Monte-Carlo over xi, every ingredient evaluated pointwise.

  Shares no code with operators.kinetic: S and grad S come from an explicit sum
  over G (no FFT, no padding, no grid), g^-1 and A' come from autodiff of the
  flow AT the same random points (no interpolation, no sampling onto a lattice),
  and the integral is a plain mean times the cell measure (2 pi)^3. Sampling is
  jittered over a strata^3 partition, which keeps the estimator unbiased while
  cutting the variance far below plain MC; the error bar is the spread over
  `reps` independent replicates.

  Returns (mean, standard error of the mean).
  """
  G = np.asarray(g_vectors(np.eye(DIM) * 2 * np.pi, grid)).reshape(-1, DIM)
  c_flat = np.asarray(c).reshape(c.shape[2], -1)
  Gk = G + np.asarray(k_xi).reshape(1, DIM)
  occ_np = np.asarray(occ).reshape(-1)
  norm = 1.0 / np.sqrt(XI_VOL)

  ax = np.arange(strata)
  cells = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), axis=-1).reshape(-1, DIM)
  h = 2.0 * np.pi / strata
  rng = np.random.default_rng(seed)

  est = []
  for _ in range(reps):
    xi = (cells + rng.random(cells.shape)) * h
    xi_j = jnp.asarray(xi)

    jac = jax.vmap(jax.jacfwd(flow.forward))(xi_j)
    g = jnp.swapaxes(jac, -2, -1) @ jac
    g_inv = np.asarray(jnp.linalg.inv(g))
    Ap = 0.5 * np.asarray(jax.vmap(jax.grad(flow.forward_logdet))(xi_j))

    phase = np.exp(1j * (xi @ G.T))
    acc = np.zeros(xi.shape[0], dtype=np.float64)
    for b in range(c_flat.shape[0]):
      S = norm * (phase @ c_flat[b])
      dS = norm * (phase @ (1j * Gk * c_flat[b][:, None]))
      W = dS - Ap * S[:, None]
      acc += occ_np[b] * np.real(np.einsum("na,nab,nb->n", np.conj(W), g_inv, W))
    est.append(0.5 * XI_VOL * acc.mean())

  est = np.asarray(est)
  return float(est.mean()), float(est.std(ddof=1) / np.sqrt(len(est)))


@pytest.mark.parametrize("map_name", ["banded", "gygi_analytic"])
def test_dealiased_kinetic_matches_independent_oracle(map_name):
  """The dealiased kinetic reproduces the oracle; the coarse one is decisively off."""
  flow = MAPS[map_name]()
  grid, c, occ = _setup()
  k = jnp.zeros((1, DIM), dtype=jnp.float64)

  K = get_lb_kernels(flow, grid, dealias_method="double", kin_dealias_method="quadruple")
  assert tuple(K.kin_grid_shape) == kin_shape_for_dealias(grid, "double", "quadruple")
  assert K.Aprime_fine is not None, "exact A' on the kinetic grid must be built"
  assert K.g_inv_kin is not None, "metric on the kinetic grid must be built"

  G_coarse, _ = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim=DIM)
  e_coarse = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=False))
  e_deal = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=True))
  mc, se = _mc_oracle(flow, grid, c, occ, [0.0, 0.0, 0.0])

  assert abs(e_deal - mc) < 5.0 * se + 2e-4 * abs(mc), (
    f"[{map_name}] dealiased {e_deal:.6f} vs oracle {mc:.6f} +- {se:.6f}"
  )
  assert abs(e_coarse - mc) > 2.0 * abs(e_deal - mc), (
    f"[{map_name}] coarse {e_coarse:.6f} is no worse than dealiased {e_deal:.6f} "
    f"against oracle {mc:.6f} +- {se:.6f}"
  )
  assert e_coarse > 0.0 and e_deal > 0.0


def test_banded_map_pins_the_aliasing_magnitude():
  """Pin the numbers for the map whose metric bandwidth is known exactly.

  Q = 4 against a coarse grid of 8 puts the metric's second harmonic exactly on
  the grid's alias frequency, so the coarse quadrature is wrong at first order.
  """
  flow = MAPS["banded"]()
  grid, c, occ = _setup()
  k = jnp.zeros((1, DIM), dtype=jnp.float64)
  K = get_lb_kernels(flow, grid, dealias_method="double", kin_dealias_method="quadruple")
  G_coarse, _ = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim=DIM)

  e_coarse = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=False))
  e_deal = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=True))

  assert e_coarse == pytest.approx(30.89574, abs=2e-4)
  assert e_deal == pytest.approx(29.53093, abs=2e-4)
  assert abs(e_coarse - e_deal) > 1.0

  mc, se = _mc_oracle(flow, grid, c, occ, [0.0, 0.0, 0.0])
  assert abs(e_deal - mc) < 5.0 * se + 2e-4 * abs(mc), (
    f"dealiased {e_deal:.6f} vs oracle {mc:.6f} +- {se:.6f}"
  )
  assert abs(e_coarse - mc) > 20.0 * se, (
    f"coarse {e_coarse:.6f} vs oracle {mc:.6f} +- {se:.6f}"
  )

  J = np.exp(np.asarray(K.m)) * np.asarray(K.s)
  assert J.min() > 0.4 and J.max() < 1.6


def test_kinetic_quadrature_converges_under_refinement():
  """Refining the kinetic grid is Cauchy; the coarse value sits far off the limit."""
  flow = MAPS["banded"]()
  grid, c, occ = _setup()
  k = jnp.zeros((1, DIM), dtype=jnp.float64)

  vals = {}
  for method in ("double", "triple", "quadruple"):
    K = get_lb_kernels(flow, grid, dealias_method="double", kin_dealias_method=method)
    G_coarse, _ = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim=DIM)
    vals[method] = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=True))
    if method == "double":
      vals["coarse"] = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=False))

  d_tq = abs(vals["quadruple"] - vals["triple"])
  d_dt = abs(vals["triple"] - vals["double"])
  gap = abs(vals["quadruple"] - vals["coarse"])
  assert d_tq < d_dt, f"not converging: |q-t|={d_tq:.3e} vs |t-d|={d_dt:.3e}"
  assert d_tq < 0.01 * gap, (
    f"|quadruple-triple|={d_tq:.3e} must be small against the coarse gap {gap:.3e}"
  )


def test_identity_flow_is_unaffected():
  """Constant metric, A' = 0: the fix must be an exact no-op."""
  grid, c, occ = _setup()
  k = jnp.zeros((1, DIM), dtype=jnp.float64)
  K = identity_lb_kernels(grid, _cell(), "double", kin_dealias_method="quadruple")
  G_coarse, _ = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim=DIM)
  e_coarse = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=False))
  e_deal = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=True))
  assert abs(e_deal - e_coarse) < 1e-10 * max(1.0, abs(e_coarse)), (
    f"identity flow must be exact on the coarse grid: {e_coarse!r} vs {e_deal!r}"
  )


def test_default_build_is_bit_identical_to_legacy():
  """Omitting kin_dealias_method must change nothing that is already running."""
  flow = MAPS["banded"]()
  grid, c, occ = _setup()
  k = jnp.zeros((1, DIM), dtype=jnp.float64)

  K_default = get_lb_kernels(flow, grid, dealias_method="double")
  assert K_default.grid_shape_kin is None
  assert K_default.g_inv_kin is None
  assert K_default.Aprime_fine is None
  assert tuple(K_default.kin_grid_shape) == tuple(K_default.grid_shape_fine)

  K_kin = get_lb_kernels(flow, grid, dealias_method="double", kin_dealias_method="double")
  G_coarse, _ = build_fft_grids(K_default.grid_shape_coarse, K_default.grid_shape_fine, DIM)

  e_a = float(op.kinetic(K_default, c, occ, G_coarse, k=k, dealiased=False))
  e_b = float(op.kinetic(K_kin, c, occ, G_coarse, k=k, dealiased=False))
  assert e_a == e_b, f"coarse path perturbed by the new fields: {e_a!r} vs {e_b!r}"

  leaves, treedef = jax.tree_util.tree_flatten(K_kin)
  K_rt = jax.tree_util.tree_unflatten(treedef, leaves)
  assert tuple(K_rt.kin_grid_shape) == tuple(K_kin.kin_grid_shape)
  assert float(op.kinetic(K_rt, c, occ, G_coarse, k=k, dealiased=True)) == float(
    op.kinetic(K_kin, c, occ, G_coarse, k=k, dealiased=True)
  )


def test_exact_aprime_on_the_quadrature_grid_is_required():
  """Refining the grid alone is not the fix: A' must be exact on that grid.

  The shipped dealiased=True path spectrally interpolates the COARSE A' when no
  exact one is supplied. That is adequate only while A' is resolved by the coarse
  grid; once the map puts connection power above the coarse Nyquist -- 95.7% of
  it on the converged silicon NCPP map, and by construction on the banded map
  here -- the coarse samples are themselves aliased, the interpolant is not the
  function, and on the SAME quadrature grid it misses the oracle by far more than
  the exact-A' evaluation does. (It does not merely under-correct: on this map it
  overshoots. That is why the fix supplies A' from the flow rather than trying to
  repair the coarse samples.) The mild analytic Gygi map is deliberately not
  tested here: its A' IS resolved at the coarse grid, so interpolation is fine
  there and asserting otherwise would pin a falsehood.
  """
  import dataclasses

  map_name = "banded"
  flow = MAPS[map_name]()
  grid, c, occ = _setup()
  k = jnp.zeros((1, DIM), dtype=jnp.float64)
  K = get_lb_kernels(flow, grid, dealias_method="double", kin_dealias_method="quadruple")
  G_coarse, _ = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim=DIM)

  e_exact = float(op.kinetic(K, c, occ, G_coarse, k=k, dealiased=True))
  K_interp = dataclasses.replace(K, Aprime_fine=None)
  e_interp = float(op.kinetic(K_interp, c, occ, G_coarse, k=k, dealiased=True))
  mc, se = _mc_oracle(flow, grid, c, occ, [0.0, 0.0, 0.0])

  assert abs(e_exact - mc) < 5.0 * se + 2e-4 * abs(mc)
  assert abs(e_interp - mc) > 5.0 * abs(e_exact - mc), (
    f"[{map_name}] interpolated-A' {e_interp:.6f} is as good as exact-A' "
    f"{e_exact:.6f} against oracle {mc:.6f} +- {se:.6f}; if this ever holds, the "
    "exact-A' build could be dropped"
  )


def test_mismatched_kinetic_grid_is_rejected():
  """A kernel set whose kin arrays disagree with the kin grid must fail loudly."""
  import dataclasses

  flow = MAPS["banded"]()
  grid, c, occ = _setup()
  k = jnp.zeros((1, DIM), dtype=jnp.float64)
  K = get_lb_kernels(flow, grid, dealias_method="double", kin_dealias_method="quadruple")
  G_coarse, _ = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim=DIM)
  bad = dataclasses.replace(K, g_inv_kin=None)
  with pytest.raises(ValueError, match="kinetic quadrature grid"):
    op.kinetic(bad, c, occ, G_coarse, k=k, dealiased=True)
