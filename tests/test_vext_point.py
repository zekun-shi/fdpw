"""Point-nucleus V_ext (fdpw.vext_point; project_vext(point=...), fdpw.vext_nucleus = point).

  JAX_PLATFORMS=cpu python -m pytest tests/test_vext_point.py -q

The point mode replaces the Gaussian-nucleus f-sphere series of the projected quadrature by the
point nuclei: an Ewald potential (the f = 4 series at width rc, the short-range erfc sum and the
constant pi rc^2 sum Z / Omega), a partition of unity chi_a around the field centres (-tau), the
far term V (1 - sum chi) on the M_V grid and the near term V chi on atom-centred polar grids,
transformed to the density band by a type-1 NUFFT (module docstring of fdpw.vext_point).

What is pinned here, and why each check is a real check:
  * chi: exactly 1 inside b1 and 0 outside b2, monotone, smooth_step(1/2) = 1/2; the polar weights
    integrate the ball volume of chi (the radial and angular rules);
  * the band transform: the custom VJP is the adjoint of the forward map (a dot-product test,
    which a wrong sign, scale or mode placement fails);
  * the Ewald point potential does not depend on rc (a wrong constant, sign or centre moves it)
    and has cell mean zero (the G = 0 convention of the series; the short range is integrated
    on a radial rule, not taken from the formula of const);
  * the build refuses a cell too small for the 27-image short-range ring at its rc;
  * plane waves (identity map): the coefficients of W in the density sphere |G| < 2 G_b equal the
    closed-form POINT-nucleus coefficients (fdpw.certify.vext_coefficients, bw = 0), on the
    centrosymmetric diamond cell and on c-BN, which pins the -tau convention of the centres;
  * the energy of a band-limited density does not move with rc, with the polar orders, or with
    M_V on a warped (uncapped invariant-potential) map, and the map gradient through the whole
    construction matches central differences;
  * fixed_point_residual: zero for the identity and for an equivariant map, not for a shift.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("flax")

import fdpw
import flax.nnx as nnx
import jax.numpy as jnp

from fdpw import potential
from fdpw.certify import vext_coefficients
from fdpw.crystal import make_crystal
from fdpw.grids import get_r_grid_fold_mode, reciprocal_sphere_mask, set_r_grid_fold_mode
from fdpw.invpot_flow import InvariantPotentialFlow
from fdpw.potential import make_vext_fourier_with_analytic_grad, set_nufft_eps
from fdpw.vext_point import (
  POINT_DEFAULTS,
  SR_CUTOFF_RC,
  build_point_nucleus,
  chi_radial,
  chi_volume_exact,
  fixed_point_residual,
  make_band_transform,
  point_potential,
  short_range,
  smooth_step,
)
from fdpw.vext_recipe import basis_radius, project_vext, resolve_vext_box

try:
  import jax_finufft

  HAVE_NUFFT = True
except ImportError:
  HAVE_NUFFT = False

needs_nufft = pytest.mark.skipif(not HAVE_NUFFT, reason="the point mode needs jax_finufft")

EPS = 1e-12
F = 4.0
VOL_XI = (2.0 * math.pi) ** 3


@pytest.fixture(autouse=True)
def _nufft_eps_and_lattice_fold():
  saved_eps = potential._NUFFT_EPS_DEFAULT
  saved_fold = get_r_grid_fold_mode()
  set_nufft_eps(EPS)
  set_r_grid_fold_mode("lattice")
  yield
  set_nufft_eps(saved_eps)
  set_r_grid_fold_mode(saved_fold)


@functools.lru_cache(maxsize=None)
def _cell(name):
  c = make_crystal(name, None, None)
  return (np.asarray(c.cell_vectors, dtype=np.float64), np.asarray(c.positions, dtype=np.float64),
          np.asarray(c.charges, dtype=np.float64))


def _identity(A):
  M = jnp.asarray(np.asarray(A, dtype=np.float64) / (2.0 * np.pi))
  return lambda xi: xi @ M


def _pn(cell, coarse, **kw):
  A, pos, Z = cell
  opts = {k: v for k, v in POINT_DEFAULTS.items()
          if k in ("rc_h", "b1_dmin", "b1_h", "b2_dmin", "order_scale")}
  opts.update(kw)
  return build_point_nucleus(A, pos, Z, coarse, gbox_factor=F, G_b=basis_radius(A, coarse), **opts)


def _lr(cell, coarse, rc):
  A, _, Z = cell
  fine = tuple(2 * n for n in coarse)
  G, mask, _, _ = resolve_vext_box(A, coarse, fine, ewald=True, gbox_factor=F, gshape="sphere")
  return make_vext_fourier_with_analytic_grad(jnp.asarray(A), jnp.asarray(Z), G, rc, g_mask=mask,
                                              nufft_eps=EPS)


def _project_point(r_fn, cell, coarse, fine, M, pn):
  A, pos, Z = cell
  W = project_vext(r_fn, jnp.asarray(A), jnp.asarray(pos), jnp.asarray(Z), gbox_factor=F,
                   grid_shape_coarse=coarse, fine_shape=fine, sample_shape=(M, M, M),
                   bandwidth=pn.rc, vext_eval=_lr(cell, coarse, pn.rc), point=pn)
  return np.asarray(W)


def _labels(shape):
  return np.stack(np.meshgrid(*[np.rint(np.fft.fftfreq(int(n)) * int(n)).astype(np.int64)
                                for n in shape], indexing="ij"), axis=-1)


def _orbital_density(A, coarse, shape, rng, n_bands=4):
  """S = sum_b 2 |u_b|^2 / (2 pi)^3 for random orthonormal orbitals of the basis sphere |G| < G_b."""
  lab = _labels(coarse)[reciprocal_sphere_mask(A, coarse)]
  w = rng.standard_normal((len(lab), n_bands)) + 1j * rng.standard_normal((len(lab), n_bands))
  c = np.linalg.qr(w)[0]
  S = np.zeros(tuple(shape))
  for b in range(n_bands):
    out = np.zeros(tuple(shape), dtype=np.complex128)
    np.add.at(out, tuple(np.mod(lab[:, i], shape[i]) for i in range(3)), c[:, b])
    S += 2.0 * np.abs(np.fft.ifftn(out) * out.size) ** 2 / VOL_XI
  return S


def _inner(S, W):
  return float(np.sum(np.asarray(S) * np.asarray(W)) * VOL_XI / np.asarray(S).size)


def _warped_flow(cell, ecut=6.0, amp=0.03, seed=1):
  """An uncapped one-layer invariant-potential map with small random theta."""
  A, pos, Z = cell
  flow = InvariantPotentialFlow(event_shape=(3,), cell_vectors=jnp.asarray(A),
                                atom_positions=jnp.asarray(pos), atom_charges=jnp.asarray(Z),
                                ecut_flow=ecut, trainable=True, ops="layout")
  th = np.random.default_rng(seed).standard_normal(flow.n_star)
  flow.coeffs_real.value = jnp.asarray(amp * th / np.max(np.abs(th)))
  return flow


def test_chi_profile():
  b1, b2 = 0.3, 1.2
  s = np.linspace(0.0, 1.5, 3001)
  c = np.asarray(chi_radial(s, b1, b2, xp=np))
  assert np.all(c[s <= b1] == 1.0) and np.all(c[s >= b2] == 0.0)
  assert np.all(np.diff(c) <= 1e-15)
  assert float(smooth_step(np.asarray(0.5), xp=np)) == pytest.approx(0.5, abs=1e-15)
  cj = np.asarray(chi_radial(jnp.asarray(s), b1, b2))
  np.testing.assert_allclose(cj, c, atol=1e-15)
  g = jax.vmap(jax.grad(lambda x: chi_radial(x, b1, b2)))(jnp.asarray(s))
  assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("coarse", [(12, 12, 12), (20, 20, 20)])
def test_polar_weights_integrate_the_chi_ball(coarse):
  pn = _pn(_cell("diamond"), coarse)
  exact = chi_volume_exact(pn.b1, pn.b2)
  assert pn.info["chi_volume"] == pytest.approx(exact, rel=1e-12)
  assert _pn(_cell("diamond"), coarse, order_scale=2.0).info["chi_volume"] == pytest.approx(
    pn.info["chi_volume"], rel=1e-13)
  assert pn.info["n_points_padded"] % 8192 == 0
  w = np.asarray(pn.w_q)
  assert np.count_nonzero(w) <= pn.info["n_points"]


def test_build_refuses_unconverged_long_range():
  with pytest.raises(ValueError, match="long-range sphere is not converged"):
    _pn(_cell("diamond"), (12, 12, 12), rc_h=0.5)


def test_build_refuses_an_incomplete_short_range_image_ring():
  """The 27-image ring around the rounded minimum image holds every image within D only while
  D < 3 pi / max|b_i|; a cutoff SR_CUTOFF_RC rc beyond it would silently drop images."""
  cell = _cell("diamond")
  A = cell[0]
  coarse = (6, 6, 6)
  h = float(np.min(np.linalg.norm(A, axis=1) / 6.0))
  b_max = float(np.max(np.linalg.norm(2.0 * np.pi * np.linalg.inv(A).T, axis=1)))
  assert SR_CUTOFF_RC * 1.5 * h > 3.0 * np.pi / b_max
  with pytest.raises(ValueError, match="too small for the short-range image ring"):
    _pn(cell, coarse, rc_h=1.5)
  assert SR_CUTOFF_RC * 1.0 * h < 0.99 * 3.0 * np.pi / b_max
  _pn(cell, coarse)


@needs_nufft
def test_band_transform_is_adjoint():
  rng = np.random.default_rng(3)
  coarse, fine = (6, 6, 6), (12, 12, 12)
  xq = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(500, 3)))
  T = make_band_transform(xq, coarse, fine, nufft_eps=EPS)
  a = jnp.asarray(rng.standard_normal(500))
  wbar = jnp.asarray(rng.standard_normal(fine))
  W, vjp = jax.vjp(T, a)
  (abar,) = vjp(wbar)
  lhs = float(jnp.sum(W * wbar))
  rhs = float(jnp.sum(a * abar))
  assert lhs == pytest.approx(rhs, rel=1e-10)
  n = _labels(fine)
  band = np.all(np.abs(n) <= np.asarray(coarse) - 1, axis=-1)
  nb = n[band]
  c = np.exp(-1j * (nb @ np.asarray(xq).T)) @ np.asarray(a)
  xi = 2 * np.pi * np.stack(np.meshgrid(*[np.arange(m) / m for m in fine], indexing="ij"), -1)
  direct = np.real(np.exp(1j * (xi.reshape(-1, 3) @ nb.T)) @ c).reshape(fine)
  np.testing.assert_allclose(np.asarray(W), direct, atol=1e-9 * np.max(np.abs(direct)))


@needs_nufft
def test_point_potential_is_rc_independent():
  cell = _cell("diamond")
  A = cell[0]
  coarse = (16, 16, 16)
  rng = np.random.default_rng(5)
  pn_a, pn_b = _pn(cell, coarse, rc_h=0.95), _pn(cell, coarse, rc_h=1.3)
  r = rng.uniform(0, 1, size=(400, 3)) @ A
  pos = jnp.asarray(cell[1])
  va = np.asarray(point_potential(jnp.asarray(r), pn_a, _lr(cell, coarse, pn_a.rc), pos))
  vb = np.asarray(point_potential(jnp.asarray(r), pn_b, _lr(cell, coarse, pn_b.rc), pos))
  np.testing.assert_allclose(va, vb, rtol=1e-10, atol=1e-10)


@needs_nufft
def test_point_potential_has_zero_cell_mean():
  """The cell mean of V = V_lr + short_range + const vanishes (the G = 0 rule of the series).

  V_lr has no G = 0 term, so its mean on a fine offset grid is ~0. The short range is measured
  on V itself, not taken from the formula of const: around each centre (one-centre copies of
  the PointNucleus, so the other centres do not enter) short_range is integrated over the ball
  of radius SR_CUTOFF_RC rc with Gauss-Legendre in s and weight s^2 (which removes the 1/s
  spike, so the rule converges spectrally) times an octahedral angular design (exact here: the
  one-centre short range is radial while the minimum image is exact). The sum of those
  integrals over Omega must equal -const; a wrong sign, cutoff or image sum fails this.
  """
  cell = _cell("diamond")
  A = cell[0]
  coarse = (16, 16, 16)
  pn = _pn(cell, coarse)
  assert pn.images.shape[0] == 1
  lr = _lr(cell, coarse, pn.rc)
  M = 64
  u = (np.stack(np.meshgrid(*[np.arange(M) / M] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5 / M)
  r = jnp.asarray(u @ A)
  mean_lr = float(jnp.mean(lr(r, jnp.asarray(cell[1]))))
  assert abs(mean_lr) < 1e-8
  vol = abs(np.linalg.det(A))
  t, wt = np.polynomial.legendre.leggauss(80)
  R = SR_CUTOFF_RC * pn.rc
  s = 0.5 * R * (t + 1.0)
  ws = 0.5 * R * wt * s * s
  dirs = np.concatenate([np.eye(3), -np.eye(3)], axis=0)
  wdir = np.full(6, 4.0 * np.pi / 6.0)
  integral = 0.0
  for a in range(pn.centres.shape[0]):
    one = dataclasses.replace(pn, centres=pn.centres[a:a + 1], charges=pn.charges[a:a + 1])
    pts = pn.centres[a][None, None, :] + s[:, None, None] * dirs[None, :, :]
    v = np.asarray(short_range(jnp.asarray(pts.reshape(-1, 3)), one)).reshape(s.size, 6)
    integral += float(np.sum(ws[:, None] * wdir[None, :] * v))
  sr_mean = integral / vol
  assert sr_mean == pytest.approx(-pn.const, rel=1e-10)
  assert abs(mean_lr + sr_mean + pn.const) < 1e-8


@needs_nufft
@pytest.mark.parametrize("name", ["diamond", "cbn"])
def test_identity_map_gives_the_point_nucleus_coefficients(name):
  cell = _cell(name)
  A, pos, Z = cell
  coarse = (12, 12, 12)
  fine = (24, 24, 24)
  pn = _pn(cell, coarse)
  W = _project_point(_identity(A), cell, coarse, fine, 8 * 12, pn)
  c = np.fft.fftn(W) / W.size
  V = vext_coefficients(A, pos, Z, fine, bw=0.0)
  G = _labels(fine) @ (2 * np.pi * np.linalg.inv(A).T)
  G_b = basis_radius(A, coarse)
  sphere = np.sum(G * G, -1) < (2 * G_b) ** 2 * (1 - 1e-9)
  err = np.max(np.abs(c[sphere] - V[sphere]))
  scale = np.max(np.abs(V[sphere]))
  assert err < 1e-8 * scale, (err, scale)


@needs_nufft
def test_energy_independent_of_rc_and_polar_orders():
  cell = _cell("diamond")
  A = cell[0]
  coarse = (12, 12, 12)
  fine = (24, 24, 24)
  S = _orbital_density(A, coarse, fine, np.random.default_rng(7))
  flow = _warped_flow(cell)
  E = {}
  for key, kw in {"base": {}, "rc": {"rc_h": 1.3}, "orders": {"order_scale": 1.6}}.items():
    pn = _pn(cell, coarse, **kw)
    E[key] = _inner(S, _project_point(flow.forward, cell, coarse, fine, 8 * 12, pn))
  assert E["rc"] == pytest.approx(E["base"], rel=1e-9, abs=1e-9)
  assert E["orders"] == pytest.approx(E["base"], rel=1e-9, abs=1e-9)


@needs_nufft
def test_energy_converged_in_mv_on_a_warped_map():
  cell = _cell("diamond")
  A = cell[0]
  coarse = (16, 16, 16)
  fine = (32, 32, 32)
  S = _orbital_density(A, coarse, fine, np.random.default_rng(9))
  flow = _warped_flow(cell, amp=0.05)
  pn = _pn(cell, coarse)
  e6 = _inner(S, _project_point(flow.forward, cell, coarse, fine, 6 * 16, pn))
  e8 = _inner(S, _project_point(flow.forward, cell, coarse, fine, 8 * 16, pn))
  assert e6 == pytest.approx(e8, rel=1e-8, abs=1e-8)


@needs_nufft
def test_map_gradient_matches_central_differences():
  cell = _cell("diamond")
  A, pos, Z = cell
  coarse = (10, 10, 10)
  fine = (20, 20, 20)
  S = jnp.asarray(_orbital_density(A, coarse, fine, np.random.default_rng(11)))
  flow = _warped_flow(cell, amp=0.04)
  pn = _pn(cell, coarse)
  lr = _lr(cell, coarse, pn.rc)
  graphdef, params, others = nnx.split(flow, nnx.Param, ...)

  def energy(p):
    fm = nnx.merge(graphdef, p, others)
    W = project_vext(fm.forward, jnp.asarray(A), jnp.asarray(pos), jnp.asarray(Z), gbox_factor=F,
                     grid_shape_coarse=coarse, fine_shape=fine, sample_shape=(80, 80, 80),
                     bandwidth=pn.rc, vext_eval=lr, point=pn)
    return jnp.sum(S * W) * VOL_XI / S.size

  g = jax.grad(energy)(params)
  leaves, treedef = jax.tree_util.tree_flatten(params)
  gl = jax.tree_util.tree_leaves(g)
  rng = np.random.default_rng(13)
  d = [jnp.asarray(rng.standard_normal(np.shape(x))) for x in leaves]
  def central(h):
    plus = jax.tree_util.tree_unflatten(treedef, [x + h * di for x, di in zip(leaves, d)])
    minus = jax.tree_util.tree_unflatten(treedef, [x - h * di for x, di in zip(leaves, d)])
    return (float(energy(plus)) - float(energy(minus))) / (2 * h)

  fd = (4.0 * central(1e-4) - central(2e-4)) / 3.0
  an = float(sum(jnp.sum(gi * di) for gi, di in zip(gl, d)))
  assert an == pytest.approx(fd, rel=2e-8, abs=1e-8)


def test_fixed_point_residual():
  cell = _cell("diamond")
  A = cell[0]
  coarse = (12, 12, 12)
  pn = _pn(cell, coarse)
  assert fixed_point_residual(_identity(A), pn) < 1e-12
  assert fixed_point_residual(_warped_flow(cell, amp=0.05).forward, pn) < 1e-9
  shift = jnp.asarray([0.01, 0.0, 0.0])
  assert fixed_point_residual(lambda xi: _identity(A)(xi) + shift, pn) > 5e-3
