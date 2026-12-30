"""How the nuclear potential V_ext is represented: reciprocal box, gauge, quadrature.

Every site that builds V_ext (the SCF, the flow objectives, the analytic VJP, the
coordinate force, the refinement, the band task) must use the SAME reciprocal
series, the SAME constant and the SAME quadrature, or they compute different functionals.

Box. V_ext on a warped grid is a truncated Coulomb series evaluated at the mapped points.
The default is a (1.5N)^3 index box with the Ewald split and a 2N box without it, both
cubes in index space, which the point group does not preserve. `fdpw.vext_gbox_factor`
sets the box explicitly, M = factor * N per axis, and `fdpw.vext_gshape: sphere` keeps
only |G| below the inscribed-sphere radius of that box, which is point-group invariant.
Factor 2 with the sphere contains every Fourier component of a density built from the
spherical plane-wave basis, so it is exact for plane waves.

Gauge. The G = 0 part of the nuclear Coulomb series is fixed by the compensating
background, and V_ext is defined only up to a constant that multiplies N_e in E_ext:
  xi_mean      mean over xi-grid points (default). On a warped grid this is dominated by
               the points piled near the nuclei and depends on the map.
  volume_mean  |J|-weighted mean: the spatial mean of the sampled field.
  none         no shift.
  analytic     subtract the CONTINUUM spatial mean of the series as constructed, computed
               in closed form: zero for the pure Fourier series, the masked short-range
               Ewald integral otherwise. Independent of the map and the geometry, and
               consistent with the Ewald E_nn and the neutral Hartree term (all G = 0
               parts excluded).

Quadrature (`fdpw.vext_quadrature`, VEXT_QUADRATURES).
  pointwise    (default) geom['vext_xi'] is the series SAMPLED at the mapped
               density-grid points r(xi), 2N per axis. The modes of a sphere wider than that
               grid alias into the density band: plane waves at N = 20 fell 11.9 Ha with the
               6N sphere.
  projected    the series (Gaussian nuclei of width ewald_bw_vext at -tau, the f-sphere of
               resolve_vext_box) is sampled at the mapped points of a finer uniform xi grid,
               M_V points per axis (vext_quadrature_shape), and only the xi modes the density
               can carry, |n_i| <= N_i - 1 of the coarse grid N, are kept on the density grid
               (project_vext). The density S = |J| rho and every orbital product lie in that
               band, so by Parseval the density-grid sum of S * vext_xi IS the M_V-grid
               quadrature of S * V(r(xi)): the energy, the DIIS Hamiltonian (the gradient of
               op.external), the KS residual, the map gradient and the bands all see the M_V
               quadrature, at no cost per SCF iteration. For plane waves the M_V samples do not
               alias inside the density band once the alias distance of the M_V grid is at
               least 2 G_b + R_V, R_V the radius of the f-sphere (f G_b when f N is whole), so
               the result is exact for every f >= 2 and every N. What the projection covers (the capped maps and the identity, the spherical
               basis, the lattice fold, a symmetric lattice matrix, ...) is listed by
               projected_mode_blockers, which both tasks call before any work is done.
"""

from __future__ import annotations

import math
import os

import jax
import jax.numpy as jnp
import numpy as np

from fdpw.grids import (
  g_vectors,
  inscribed_sphere_radius,
  post_proc_r_grid,
  r_vectors,
  reciprocal_sphere_mask,
)

VEXT_GAUGES = ("xi_mean", "volume_mean", "none", "analytic")
VEXT_GSHAPES = ("cube", "sphere")
VEXT_QUADRATURES = ("pointwise", "projected")

_FFT_PRIMES = (2, 3, 5, 7)
_TAU_TOL = 1e-8
_MAX_SAMPLE_MULTIPLE = 64
_RULE_RTOL = 1e-12
_DEFAULT_VEXT_QUAD_CHUNK = 8192
_SYMMETRIC_CELL_RTOL = 1e-12


class VextQuadratureError(RuntimeError):
  """The canary found the V_ext quadrature unconverged for a map. A run never continues from such a
  map; the L-BFGS line search may reject it and try a shorter step
  (flow_adapt.bfgs_reject_unconverged_vext)."""


def _masked_erfc_moment(x: float) -> float:
  """(1/eta^2)-scaled integral of r erfc(eta r) from r_m to infinity, x = eta r_m."""
  erfc = math.erfc(x)
  return 0.25 * erfc - 0.5 * x * x * erfc + x * math.exp(-x * x) / (2.0 * math.sqrt(math.pi))


def vext_continuum_mean(
  charges, cell_vectors, *, bandwidth: float | None, ewald: bool, anc_a: int = -1
) -> float:
  """Spatial (continuum) mean of the V_ext series this code builds (bare Coulomb only).

  The long-range Fourier part has no G = 0 term, so its mean is zero. With the Ewald
  split, the short-range part -sum_a Z_a erfc(eta r)/r is kept only outside the mask
  radius r_m (fdpw.potential.sr_mask_radius); its mean is
      -(4 pi sum Z / V) (1/eta^2) [erfc(x)/4 - x^2 erfc(x)/2 + x e^{-x^2}/(2 sqrt pi)],
  x = eta r_m.
  """
  if int(anc_a) != -1:
    raise ValueError(
      "fdpw.vext_gauge=analytic is defined for the bare Coulomb nucleus only "
      f"(fdpw.anc.a = -1); got a = {anc_a}"
    )
  if not ewald or bandwidth is None or float(bandwidth) <= 0.0:
    return 0.0
  from fdpw.potential import sr_mask_radius

  bw = float(bandwidth)
  eta = 1.0 / bw
  r_m = float(np.asarray(sr_mask_radius(bw)))
  vol = abs(float(np.linalg.det(np.asarray(cell_vectors, dtype=np.float64))))
  z_sum = float(np.sum(np.asarray(charges, dtype=np.float64)))
  return -4.0 * math.pi * z_sum / vol * _masked_erfc_moment(eta * r_m) / (eta * eta)


def vext_gauge_constant(mode: str, v_grid, J=None, *, analytic_mean: float | None = None):
  """The constant to subtract from a sampled V_ext for the given gauge."""
  mode = str(mode).lower()
  if mode == "xi_mean":
    return jnp.mean(v_grid)
  if mode == "volume_mean":
    if J is None:
      raise ValueError("volume_mean gauge needs |J| on the same grid")
    J = jnp.reshape(J, v_grid.shape)
    return jnp.sum(v_grid * J) / jnp.sum(J)
  if mode == "none":
    return jnp.asarray(0.0)
  if mode == "analytic":
    if analytic_mean is None:
      raise ValueError("analytic gauge needs the continuum mean (vext_continuum_mean)")
    return jnp.asarray(float(analytic_mean))
  raise ValueError(f"fdpw.vext_gauge must be one of {VEXT_GAUGES}, got {mode!r}")


def resolve_vext_box(
  cell_vectors,
  grid_shape_coarse,
  grid_shape_fine,
  *,
  ewald: bool,
  gbox_factor: float | None = None,
  gshape: str | None = None,
):
  """Return (G_grid, g_mask, box_shape, label) for the V_ext reciprocal series.

  gbox_factor None gives the default boxes (1.5N with the Ewald split, the
  density box 2N without it) with no mask, unless gshape='sphere' is asked for.
  """
  A = np.asarray(cell_vectors, dtype=np.float64)
  coarse = tuple(int(x) for x in grid_shape_coarse)
  fine = tuple(int(x) for x in grid_shape_fine)
  if gbox_factor is None:
    if ewald:
      box = tuple((c + f) // 2 for c, f in zip(coarse, fine, strict=False))
    else:
      box = fine
  else:
    factor = float(gbox_factor)
    if factor <= 0:
      raise ValueError(f"fdpw.vext_gbox_factor must be positive, got {factor}")
    box = tuple(int(round(factor * c)) for c in coarse)
  shape = "cube" if gshape is None else str(gshape).lower()
  if shape not in VEXT_GSHAPES:
    raise ValueError(f"fdpw.vext_gshape must be one of {VEXT_GSHAPES}, got {gshape!r}")
  G = g_vectors(jnp.asarray(A), box)
  mask = None
  if shape == "sphere":
    mask = jnp.asarray(reciprocal_sphere_mask(A, box), dtype=jnp.float64)
  label = f"{shape} box {box}" + ("" if gbox_factor is None else f" (factor {float(gbox_factor):g} x N)")
  return G, mask, box, label


def _as_shape(x, dim: int, name: str) -> tuple[int, ...]:
  """A grid shape as a tuple of ints; a scalar means the same size on every axis."""
  if np.ndim(x) == 0:
    return (int(x),) * dim
  shape = tuple(int(v) for v in x)
  if len(shape) != dim:
    raise ValueError(f"{name} must have {dim} entries, got {shape}")
  return shape


def _require_band(shape, coarse, name: str) -> None:
  """Raise unless a grid of `shape` holds the density band |n_i| <= N_i - 1 of `coarse`."""
  if any(m < 2 * n - 1 for m, n in zip(shape, coarse, strict=True)):
    need = tuple(2 * n - 1 for n in coarse)
    raise ValueError(
      f"{name} {tuple(shape)} cannot hold the density band |n_i| <= N_i - 1 of the coarse "
      f"grid {tuple(coarse)}: it needs at least 2N - 1 = {need} points per axis"
    )


def basis_radius(A, grid_shape_coarse) -> float:
  """G_b (1/bohr): the radius of the spherical plane-wave basis on the coarse grid N.

  fdpw.grids.inscribed_sphere_radius: the largest sphere inside the N^3 index box, which is the
  basis of freq_mask_method=ecut_sphere with basis_ecut null. Orbitals hold |G| < G_b, so the
  density and every orbital product hold |G| < 2 G_b, inside the index band |n_i| <= N_i - 1.
  A smaller explicit basis_ecut only shrinks that band, so rules written with this radius stay
  conservative. Only for ecut_sphere: the index ball of spherical_crop reaches past G_b on a
  non-cubic cell (1.27 G_b on fcc), which is why projected_mode_blockers refuses it.
  """
  A = np.asarray(A, dtype=np.float64)
  shape = _as_shape(grid_shape_coarse, int(A.shape[0]), "grid_shape_coarse")
  return float(inscribed_sphere_radius(A, shape))


def vext_quad_chunk(chunk=None) -> int:
  """Points per checkpointed chunk of the map in project_vext; the M_V^3 points always chunk.

  A positive `chunk` wins; else the environment variable FDPW_VEXT_QUAD_CHUNK when it is a
  positive integer; else 8192. Zero or a negative value means the default, never "one
  piece" (unlike FDPW_FLOW_GRID_CHUNK=0 for the LB kernels, see _DEFAULT_VEXT_QUAD_CHUNK).
  With n_pos star coefficients a chunk holds (chunk, n_pos) complex intermediates: about
  0.6 GB at 8192 points and N = 48 (n_pos about 4700). A non-integer value raises.
  """
  if chunk is not None and int(chunk) > 0:
    return int(chunk)
  env = os.environ.get("FDPW_VEXT_QUAD_CHUNK", "").strip()
  if env:
    value = int(env)
    if value > 0:
      return value
  return _DEFAULT_VEXT_QUAD_CHUNK


def cell_is_symmetric(A, rtol: float = _SYMMETRIC_CELL_RTOL) -> bool:
  """True when the lattice matrix (rows = lattice vectors) equals its transpose to rtol.

  The flows embed xi by the COLUMNS of A (their affine part is r = (xi / 2 pi) @ A^T), while
  the plane-wave map of the projection, fdpw.grids.r_vectors and the angles r @ B.T of the
  Fourier-only evaluator use its ROWS. The two agree only for a symmetric A, as for
  fcc and simple cubic cells in the standard setting; projected_mode_blockers
  refuses any other cell.
  """
  A = np.asarray(A, dtype=np.float64)
  return float(np.max(np.abs(A - A.T))) <= float(rtol) * float(np.max(np.abs(A)))


def _shortest_lattice_vector(L: np.ndarray, bound: int) -> float:
  """min |k @ L| over integer k != 0 with |k_i| <= bound (the rows of L span the lattice)."""
  dim = int(L.shape[0])
  ax = np.arange(-bound, bound + 1)
  k = np.stack(np.meshgrid(*([ax] * dim), indexing="ij"), axis=-1).reshape(-1, dim)
  k = k[np.any(k != 0, axis=1)]
  return float(np.sqrt(np.min(np.sum((k @ L) ** 2, axis=1))))


def vext_alias_distance(A, sample_shape) -> float:
  """Shortest nonzero vector of the alias lattice of an xi grid, in 1/bohr.

  A grid of M_1 x M_2 x M_3 xi points cannot tell the plane wave G = n @ B from
  G + sum_i M_i k_i b_i (k integer, b_i the rows of B = 2 pi A^{-T}): those shifts form the
  alias lattice with rows M_i b_i, and this returns its shortest nonzero length,
      min over integer k != 0 of |sum_i M_i k_i b_i|.
  Sampling a series band-limited to |G| < f G_b on this grid leaves every mode with |G| < 2 G_b
  (the density band) untouched when the distance is at least (2 + f) G_b.

  Search bound. A lattice vector v = k @ L no longer than R has |k_i| <= R |column i of L^{-1}|
  (k = v @ L^{-1}), and R = min_i |M_i b_i| is itself a lattice vector, so the box
  |k_i| <= floor(R max_i |column i of L^{-1}|) contains the shortest vector. The search runs over
  |k_i| <= max(2, that bound). For the fcc, bcc and simple cubic cells on isotropic
  grids the bound is 1, so |k_i| <= 2 is already enough. As a check the search is repeated one
  step wider and must not find anything shorter.
  """
  A = np.asarray(A, dtype=np.float64)
  dim = int(A.shape[0])
  M = np.asarray(_as_shape(sample_shape, dim, "sample_shape"), dtype=np.float64)
  if np.any(M < 1):
    raise ValueError(f"sample_shape must be positive, got {tuple(int(x) for x in M)}")
  B = 2.0 * np.pi * np.linalg.inv(A).T
  L = M[:, None] * B
  R = float(np.min(np.linalg.norm(L, axis=1)))
  col = float(np.max(np.linalg.norm(np.linalg.inv(L), axis=0)))
  bound = max(2, int(math.floor(R * col * (1.0 + 1e-12))))
  d = _shortest_lattice_vector(L, bound)
  d_wider = _shortest_lattice_vector(L, bound + 1)
  if d_wider < d * (1.0 - 1e-12):
    raise RuntimeError(
      f"vext_alias_distance: the search |k_i| <= {bound} missed a shorter alias vector "
      f"({d_wider:.12g} < {d:.12g} 1/bohr) for sample_shape {tuple(int(x) for x in M)}"
    )
  return d


def _fft_friendly(m: int) -> bool:
  """True when m > 0 has no prime factor other than 2, 3, 5 and 7."""
  m = int(m)
  if m < 1:
    return False
  for p in _FFT_PRIMES:
    while m % p == 0:
      m //= p
  return m == 1


def _tau_integral(m: int, tau_column) -> bool:
  """m * tau is an integer (to _TAU_TOL) for every fractional translation on one axis."""
  if tau_column is None or tau_column.size == 0:
    return True
  s = tau_column * float(m)
  return float(np.max(np.abs(s - np.rint(s)))) <= _TAU_TOL


def vext_quadrature_shape(
  A,
  grid_shape_coarse,
  gbox_factor,
  *,
  n_layers,
  delta,
  k_flow,
  ops_tau=None,
  factor=None,
  override=False,
) -> tuple[tuple[int, int, int], dict]:
  """The xi sample grid M_V of the projected V_ext, per axis, and the numbers behind it.

  With G_b = basis_radius(A, N), f = gbox_factor, d = vext_alias_distance(A, M_V) and R_V the
  radius of the V_ext sphere, inscribed_sphere_radius(A, round(f N_i)) as resolve_vext_box
  builds it (exactly f G_b when every f N_i is a whole number; up to 0.5 / N_i G_b more when
  f N_i rounds up):
    (i)   HARD, always: d >= 2 G_b + R_V, i.e. (2 + f) G_b for a whole f N. The M_V samples of
          the f-sphere series then have no alias inside the density band |G| < 2 G_b, so the
          pair (f, M_V) is exact for plane waves. This is the lattice rule; M_V >= (1 + f/2) N,
          the box rule, implies it on any lattice, and on a simple-cubic cell the two
          coincide. fcc: M_V >= (2 + f) N / sqrt 6.
    (ii)  SOFT, raised unless `override`: d >= 2 G_b + (2 - delta)^n_layers R_V + 3.5 k_flow.
          Each capped layer stretches the map by at most 2 - delta (the certified cap of
          fdpw.invpot_flow), so (2 - delta)^n_layers R_V bounds the instantaneous xi
          frequency of V o r for any admissible map; 3.5 k_flow leaves room for about four
          sidebands of the map's own spectrum, k_flow = sqrt(2 invpot_ecut) (1/bohr) being its
          coordinate cutoff wavevector (star_basis_k_flow for a loaded map). A margin, not a
          certificate: refine the quadrature to check it. For the identity map pass
          n_layers = 0 and k_flow = 0, which makes the soft rule the hard rule.
    (iii) SYMMETRY, always: M_V_i tau_i is an integer for every space-group translation
          (ops_tau: (n_ops, 3) fractional), to the tolerance of
          fdpw.symmetry_grid.grid_permutations. In the frame of this code (bond-centred
          diamond, invpot_ops auto or layout) the diamond, Si and Ge translations are 0 and 1/2
          in primitive coordinates, so M_V must be even; GaAs and c-BN are symmorphic. ops_tau
          None skips this rule. Axes with the same N get the same M_V, so a point-group
          operation that permutes them maps the sample grid onto itself.
    (iv)  FFT-friendly: M_V_i has no prime factor other than 2, 3, 5 and 7.
  The band must fit as well: M_V_i >= 2 N_i - 1, or the sample grid cannot hold the modes
  |n_i| <= N_i - 1 that project_vext keeps.

  factor given: M_V_i starts at round(factor * N_i), is rounded UP to the next size that passes
  (iii) and (iv), and is then checked against the band, (i) and (ii); a failed check raises
  ValueError naming the rule, with its numbers. `override` accepts a failed (ii) only (the hard,
  band and symmetry rules are never waived); margin_soft is then negative.
  factor None: the smallest M_V with the same multiple of N on every axis (up to the rounding of
  (iii) and (iv)) that passes every rule, (ii) included; `override` plays no part.
  Example, diamond with its ops, f = 4, one layer, delta = 0.05 and k_flow = sqrt(2 x 0.375 x
  basis E_cut): factor None gives 98 = 4.9N at N = 20 (98 = 2 x 7^2 is even and FFT-friendly),
  120 = 5N at N = 24 and 240 = 5N at N = 48; factor 5 gives 5N at all three, with a soft margin
  of about 0.3 G_b.

  Returns (M_V, info). M_V is a tuple of ints. info holds floats (margins in units of G_b) and
  the override flag as passed:
    alias_distance    d (1/bohr)
    G_b               the basis radius (1/bohr)
    required_hard     2 G_b + R_V
    required_soft     2 G_b + (2 - delta)^n_layers R_V + 3.5 k_flow
    margin_hard       (d - required_hard) / G_b
    margin_soft       (d - required_soft) / G_b
    factor_effective  min_i M_V_i / N_i
    override          bool(override)
    sphere_radius     R_V (1/bohr)
  """
  A = np.asarray(A, dtype=np.float64)
  dim = int(A.shape[0])
  N = _as_shape(grid_shape_coarse, dim, "grid_shape_coarse")
  f = float(gbox_factor)
  if not f > 0.0:
    raise ValueError(f"fdpw.vext_gbox_factor must be positive, got {gbox_factor!r}")
  n_layers = int(n_layers)
  if n_layers < 0:
    raise ValueError(f"n_layers must be >= 0, got {n_layers}")
  delta = float(delta)
  if not 0.0 <= delta < 1.0:
    raise ValueError(f"delta (invpot_delta) must lie in [0, 1), got {delta!r}")
  k_flow = float(k_flow)
  if not (math.isfinite(k_flow) and k_flow >= 0.0):
    raise ValueError(f"k_flow must be finite and >= 0, got {k_flow!r}")
  taus = None if ops_tau is None else np.asarray(ops_tau, dtype=np.float64).reshape(-1, dim)

  G_b = basis_radius(A, N)
  R_V = float(inscribed_sphere_radius(A, tuple(int(round(f * n)) for n in N)))
  stretch = (2.0 - delta) ** n_layers
  required_hard = 2.0 * G_b + R_V
  required_soft = 2.0 * G_b + stretch * R_V + 3.5 * k_flow

  groups: dict[int, list[int]] = {}
  for axis, n in enumerate(N):
    groups.setdefault(n, []).append(axis)

  def _round_up(m: int, axes: list[int]) -> int:
    """Smallest size >= m passing (iii) on every axis of the group and (iv)."""
    m0 = max(int(m), 1)
    for mm in range(m0, 2 * m0 + 65):
      if _fft_friendly(mm) and all(
        _tau_integral(mm, None if taus is None else taus[:, a]) for a in axes
      ):
        return mm
    raise ValueError(
      f"vext_quadrature_shape: no sample size in [{m0}, {2 * m0 + 64}] on axes {axes} is "
      "FFT-friendly (prime factors 2, 3, 5, 7) with M_V * tau integral for the space-group "
      f"translations {None if taus is None else taus[:, axes].tolist()}"
    )

  def _shape_from(starts) -> tuple[int, ...]:
    M = [0] * dim
    for axes in groups.values():
      m = _round_up(max(int(starts[a]) for a in axes), axes)
      for a in axes:
        M[a] = m
    return tuple(M)

  def _passes(d: float, required: float) -> bool:
    return d >= required * (1.0 - _RULE_RTOL)

  def _info(M, d: float) -> dict:
    return {
      "alias_distance": float(d),
      "G_b": float(G_b),
      "required_hard": float(required_hard),
      "required_soft": float(required_soft),
      "margin_hard": float((d - required_hard) / G_b),
      "margin_soft": float((d - required_soft) / G_b),
      "factor_effective": float(min(m / n for m, n in zip(M, N, strict=True))),
      "override": bool(override),
      "sphere_radius": float(R_V),
    }

  if factor is not None:
    fac = float(factor)
    if not fac > 0.0:
      raise ValueError(f"fdpw.vext_quad_factor must be positive or null, got {factor!r}")
    M = _shape_from([int(round(fac * n)) for n in N])
    where = f"M_V = {M} (vext_quad_factor {fac:g} x N = {N}, f = {f:g})"
    if any(m < 2 * n - 1 for m, n in zip(M, N, strict=True)):
      raise ValueError(
        f"vext_quadrature_shape: band rule failed at {where}: the sample grid needs at least "
        f"2N - 1 = {tuple(2 * n - 1 for n in N)} points per axis to hold the density band "
        "|n_i| <= N_i - 1; raise fdpw.vext_quad_factor"
      )
    d = vext_alias_distance(A, M)
    info = _info(M, d)
    if not _passes(d, required_hard):
      raise ValueError(
        f"vext_quadrature_shape: HARD rule (i) failed at {where}: alias distance {d:.6g} 1/bohr "
        f"< 2 G_b + R_V = {required_hard:.6g} 1/bohr (margin {info['margin_hard']:+.4f} G_b, "
        f"G_b = {G_b:.6g} 1/bohr, sphere radius R_V = {R_V:.6g} 1/bohr). The pair (f, M_V) is "
        "not exact even for plane waves; raise fdpw.vext_quad_factor "
        "(fdpw.vext_quad_override does not waive this rule)"
      )
    if not _passes(d, required_soft) and not override:
      raise ValueError(
        f"vext_quadrature_shape: SOFT rule (ii) failed at {where}, n_layers = {n_layers}, "
        f"delta = {delta:g}, k_flow = {k_flow:.6g} 1/bohr: alias distance {d:.6g} 1/bohr < "
        f"2 G_b + (2 - delta)^n_layers R_V + 3.5 k_flow = {required_soft:.6g} 1/bohr (margin "
        f"{info['margin_soft']:+.4f} G_b, G_b = {G_b:.6g} 1/bohr, R_V = {R_V:.6g} 1/bohr). "
        "Raise fdpw.vext_quad_factor, or set fdpw.vext_quad_override=true to run below the "
        "certified stretch (checked by refinement only)"
      )
    return M, info

  cap = _MAX_SAMPLE_MULTIPLE * max(N)
  candidates = sorted(
    {m / n for n in groups for m in range(2 * n - 1, _MAX_SAMPLE_MULTIPLE * n + 1)}
  )
  seen: set[tuple[int, ...]] = set()
  for c in candidates:
    M = _shape_from([max(int(math.ceil(c * n - 1e-9)), 2 * n - 1) for n in N])
    if M in seen:
      continue
    seen.add(M)
    d = vext_alias_distance(A, M)
    if _passes(d, required_hard) and _passes(d, required_soft):
      return M, _info(M, d)
  raise ValueError(
    f"vext_quadrature_shape: no sample grid up to {cap} points per axis passes the rules for "
    f"N = {N}, f = {f:g}, n_layers = {n_layers}, delta = {delta:g}, k_flow = {k_flow:.6g} 1/bohr "
    f"(required alias distance {max(required_hard, required_soft):.6g} 1/bohr)"
  )


def projected_soft_rule(*, certified: bool, override: bool, factor) -> tuple[bool, str]:
  """Whether the SOFT rule (ii) of vext_quadrature_shape is waived for a map, and why.

  The (2 - delta)^n_layers stretch of rule (ii) is the a-priori bound of the CAPPED
  invariant-potential class (and n_layers = 0 for the identity). A map without that bound
  (the uncapped invariant-potential map, Fourier maps, IdentityFlow) has no
  stretch to put in it, so rule (ii) would only test a made-up number. Such a map runs at an
  explicit fdpw.vext_quad_factor instead; for an explicit factor M_V does not depend on the
  override flag, which only decides whether rule (ii) raises. The hard, band and symmetry
  rules are never waived, and the refinement checks the factor.

  Returns (waived, label), checked in order:
    not certified, factor None   ValueError: there is no rule to choose M_V
    override                     (True, 'waived: fdpw.vext_quad_override')
    not certified                (True, 'waived: no certified stretch bound (explicit fdpw.vext_quad_factor)')
    otherwise                    (False, 'applied')
  Pass `waived` as vext_quadrature_shape(override=...).
  """
  if not certified and factor is None:
    raise ValueError(
      "fdpw.vext_quadrature=projected: this map has no certified stretch bound, so no rule "
      "chooses M_V for it; set an explicit fdpw.vext_quad_factor (the canary and the M_V "
      "ladder audit it)"
    )
  if override:
    return True, "waived: fdpw.vext_quad_override"
  if not certified:
    return True, "waived: no certified stretch bound (explicit fdpw.vext_quad_factor)"
  return False, "applied"


def _band_gather(x, axis: int, n: int, size: int):
  """The entries of integer frequency -(n - 1) .. n - 1 along `axis` of a zero-first spectrum.

  Returned in the order 0 .. n - 1, then -(n - 1) .. -1 (2 n - 1 entries).
  """
  lo = jax.lax.slice_in_dim(x, 0, n, axis=axis)
  hi = jax.lax.slice_in_dim(x, size - (n - 1), size, axis=axis)
  return jnp.concatenate([lo, hi], axis=axis)


def _band_scatter(x, axis: int, n: int, size: int):
  """Inverse of _band_gather: the 2 n - 1 band entries on a zero-first axis of `size`.

  Every other entry (the fine-grid Nyquist plane included) is zero.
  """
  lo = jax.lax.slice_in_dim(x, 0, n, axis=axis)
  hi = jax.lax.slice_in_dim(x, n, 2 * n - 1, axis=axis)
  zeros_shape = list(x.shape)
  zeros_shape[axis] = size - (2 * n - 1)
  return jnp.concatenate([lo, jnp.zeros(tuple(zeros_shape), dtype=x.dtype), hi], axis=axis)


def vext_band_crop(v_samples, sample_shape, fine_shape, grid_shape_coarse) -> jnp.ndarray:
  """Keep the density band of sampled values and put it on another grid (project_vext step 4).

  v_samples: real values on the zero-first xi grid of sample_shape (flat or shaped), index j at
  xi = 2 pi j / M. Its FFT is prod(sample_shape) times the (aliased) Fourier coefficients c_n of
  the sampled function. The modes |n_i| <= N_i - 1 of the coarse grid N are kept and every other
  mode is zeroed, the Nyquist planes of fine_shape included; the kept coefficients are rescaled
  by prod(fine_shape) / prod(sample_shape) (the waves._resize_real convention), and the inverse
  FFT on fine_shape returns sum_{|n_i| <= N_i - 1} c_n exp(i n . xi) on its zero-first grid
  (real part).

  Both grids must hold the band (at least 2 N_i - 1 points per axis). The same call moves a
  band-limited field between density grids by spectral zero padding, e.g. the projected
  vext_xi onto a refined grid; applied to its own output it returns the same field.
  """
  if np.ndim(grid_shape_coarse) == 0:
    coarse = _as_shape(grid_shape_coarse, 3, "grid_shape_coarse")
  else:
    coarse = tuple(int(x) for x in grid_shape_coarse)
  dim = len(coarse)
  sample = _as_shape(sample_shape, dim, "sample_shape")
  fine = _as_shape(fine_shape, dim, "fine_shape")
  _require_band(sample, coarse, "sample_shape")
  _require_band(fine, coarse, "fine_shape")
  spec = jnp.fft.fftn(jnp.reshape(v_samples, sample))
  for axis in range(dim):
    spec = _band_gather(spec, axis, coarse[axis], sample[axis])
  spec = spec * (float(np.prod(fine)) / float(np.prod(sample)))
  for axis in range(dim):
    spec = _band_scatter(spec, axis, coarse[axis], fine[axis])
  return jnp.real(jnp.fft.ifftn(spec))


def project_vext(
  r_fn,
  A,
  positions,
  charges,
  *,
  gbox_factor,
  grid_shape_coarse,
  fine_shape,
  sample_shape,
  bandwidth,
  gauge_const=0.0,
  vext_eval=None,
  chunk=None,
  point=None,
  orbits=None,
  point_orbits=None,
  direct: bool = False,
) -> jnp.ndarray:
  """The projected V_ext on the density grid: geom['vext_xi'] when vext_quadrature=projected.

  1. The uniform xi grid of sample_shape (M_V) points per axis, built exactly as
     fdpw.laplace_beltrami.get_lb_kernels_fn builds its fine grid (zero-first: index 0 is xi = 0).
  2. Its image r = r_fn(xi), point by point in checkpointed chunks (laplace_beltrami._grid_map,
     vext_quad_chunk(chunk) points per chunk, never all at once), each point then folded into
     the cell by a lattice vector (fdpw.grids.post_proc_r_grid, mode "lattice"), whatever the
     process-wide fold mode says. The series is lattice periodic, so this fold changes nothing
     but the NUFFT angles, and its derivative is the identity. The "uniform" fold would
     instead translate every point by a fraction of a1 + a2 + a3 chosen by the lowest of the
     M_V^3 points: a displacement of the nuclei that depends on M_V (so refined grids
     would compare different translations) and on the map through one point.
  3. The f-sphere Gaussian-nucleus series at those points: vext_eval(r_flat, positions), the
     Fourier-only evaluator of fdpw.potential.make_vext_fourier_with_analytic_grad (fields at
     -tau, width `bandwidth`, G = 0 removed).
  4. vext_band_crop onto fine_shape: the modes |n_i| <= N_i - 1 of the coarse grid, nothing else.
  5. Minus gauge_const.

  r_fn maps one xi point (3,) to its physical point (3,); a flow's `forward` qualifies (it is
  vmapped over each chunk, so a function of a (P, 3) batch alone does not). For plane waves
  pass the identity map r = (xi / 2 pi) @ A, the row convention of fdpw.grids.r_vectors and
  laplace_beltrami.identity_lb_kernels. The flows embed xi by the columns of A instead,
  (xi / 2 pi) @ A^T; the two agree only on a symmetric lattice matrix, and
  the tasks refuse any other cell in this mode (projected_mode_blockers). The result is
  differentiable (jax.grad, jax.vjp) in anything r_fn closes over: through the crop and the
  FFT, the analytic VJP of the evaluator (the NUFFT itself is never differentiated) and the
  chunked flow VJP at the M_V^3 points. Differentiating in `positions` raises unless vext_eval
  was built with position_grad=True.

  What it equals. For any field S on the density grid whose xi modes lie in the band (the
  density |J| rho and every orbital product do), the grid sum of S * W equals the M_V-grid
  quadrature of S_M * V(r(xi)), S_M the spectral interpolation of S onto the M_V grid, with the
  same cell volume (Parseval): the M_V quadrature enters every density-band quantity exactly.
  W is meaningful only in such sums. Pointwise it is not the series sampled at the density
  grid: it lacks the discarded out-of-band modes (for M_V = 2N only the Nyquist planes), and
  the corners of the index band (|n_i| <= N_i - 1 but |G| >= 2 G_b, which no density of the
  spherical basis reaches) carry modes of the f-sphere and, at the smallest M_V the rules allow,
  aliases; that index box is not point-group invariant on fcc. For the identity map and
  vext_alias_distance(A, M_V) >= (2 + f) G_b, W carries the exact series coefficients on the
  whole 2 G_b sphere. project_vext does not apply the vext_quadrature_shape rules; callers pick
  M_V with it.

  vext_eval None builds the evaluator here from A, charges, gbox_factor and bandwidth
  (resolve_vext_box(..., ewald=True, gshape="sphere")), which needs a concrete A; pass the run's
  evaluator to reuse it. With vext_eval given, charges, gbox_factor and bandwidth are unused.

  point (fdpw.vext_point.PointNucleus, fdpw.vext_nucleus = point): the POINT nuclei instead of
  the Gaussian series. Step 3 samples V(r(xi)) (1 - sum_a chi_a) at the M_V points, V the
  Ewald point potential (the evaluator, built at bandwidth point.rc, plus the short-range erfc
  sum and the constant pi rc^2 sum Z / Omega), and the near term sum_a V chi_a, integrated on
  the atom-centred polar grid and transformed to the density band (fdpw.vext_point.near_field),
  is added to the cropped field. vext_eval None builds the evaluator at point.rc (bandwidth is
  then unused); a vext_eval passed in must have been built at point.rc. The map must fix the
  field centres (fdpw.vext_point.fixed_point_residual) and the nuclei must not move: the
  centres of the near term are point.centres, whatever `positions` says.

  orbits (fdpw.symmetry_grid.grid_orbits of sample_shape) and point_orbits
  (fdpw.vext_point.polar_orbits): evaluate the map and the potential at one point per orbit and
  copy the value to its images. V(r(xi)) is invariant when the nuclei and the map have the ops,
  for every value of the map's parameters, so the field and its map gradient are the same; the
  caller must pass ops that the map really has.

  direct: the band transform of the near term by the separable sums of fdpw.direct_series; the
  caller passes a vext_eval of the same kind (make_vext_fourier_direct).
  """
  from fdpw.laplace_beltrami import _grid_map

  dim = int(np.shape(A)[0])
  coarse = _as_shape(grid_shape_coarse, dim, "grid_shape_coarse")
  fine = _as_shape(fine_shape, dim, "fine_shape")
  sample = _as_shape(sample_shape, dim, "sample_shape")
  _require_band(sample, coarse, "sample_shape")
  _require_band(fine, coarse, "fine_shape")
  if vext_eval is None:
    if gbox_factor is None:
      raise ValueError(
        "project_vext needs gbox_factor (the f of the f-sphere) to build its evaluator"
      )
    from fdpw.potential import make_vext_fourier_with_analytic_grad

    G_grid, g_mask, _, _ = resolve_vext_box(
      A, coarse, fine, ewald=True, gbox_factor=gbox_factor, gshape="sphere"
    )
    vext_eval = make_vext_fourier_with_analytic_grad(
      A, charges, G_grid, bandwidth if point is None else point.rc, g_mask=g_mask
    )

  xi_cell_vectors = np.eye(dim) * 2 * np.pi
  xi_grid = r_vectors(xi_cell_vectors, sample)
  xi_grid = post_proc_r_grid(jnp.asarray(xi_cell_vectors), xi_grid)
  xi_flat = xi_grid.reshape((-1, xi_grid.shape[-1]))
  if orbits is not None:
    if orbits.n_points != int(np.prod(sample)):
      raise ValueError(f"project_vext: orbits hold {orbits.n_points} points, M_V = {sample}")
    xi_flat = xi_flat[jnp.asarray(orbits.rep)]

  r_flat = _grid_map(r_fn, xi_flat, vext_quad_chunk(chunk))
  r_flat = post_proc_r_grid(jnp.asarray(A), r_flat, mode="lattice")

  if point is None:
    v = vext_eval(r_flat, jnp.asarray(positions))
    if orbits is not None:
      v = orbits.expand(v)

    return vext_band_crop(v, sample, fine, coarse) - gauge_const

  from fdpw.vext_point import far_short_range, near_field

  q_chunk = vext_quad_chunk(chunk)
  w_far, sr = far_short_range(r_flat, xi_flat, point, q_chunk)
  keep = jnp.abs(w_far) > 0.0
  v = jnp.where(keep, (vext_eval(r_flat, jnp.asarray(positions)) + sr + point.const) * w_far, 0.0)
  if orbits is not None:
    v = orbits.expand(v)
  W = vext_band_crop(v, sample, fine, coarse)
  W = W + near_field(r_fn, point, vext_eval, jnp.asarray(positions), coarse, fine, chunk=q_chunk,
                     orbits=point_orbits, direct=direct)
  return W - gauge_const


def _flag(value) -> bool:
  """A config boolean that may arrive as a string ("false") from a Hydra override."""
  if isinstance(value, str):
    word = value.strip().lower()
    if word in ("true", "1", "yes", "on"):
      return True
    if word in ("false", "0", "no", "off", "none", "null", ""):
      return False
    raise ValueError(f"not a boolean: {value!r}")
  return False if value is None else bool(value)


def projected_mode_blockers(
  settings, *, cell_vectors=None, grid_shape_coarse=None, grid_shape_fine=None,
) -> list[str]:
  """Why fdpw.vext_quadrature=projected cannot run with these settings: one reason per setting.

  The projection replaces the V_ext of the bare-nucleus Ewald path at every site that consumes
  it, under the assumptions the vext_quadrature_shape rules are written for; a site or a
  setting it does not cover would silently evaluate another functional. Both tasks call this
  before any work is done and refuse with every reason at once. An empty list: nothing in the
  way.

  settings maps ground-state config keys (relative to ground_state) to their resolved values.
  Only the keys present are checked, so each task passes those that apply to it
  (tasks/fdpw/ground_state_energy.py passes all of them, the band task its Hamiltonian keys).
  Booleans may be strings ("false").
    fdpw.split_vext_energy     false: that path has its own long-range sum over the 2N cube.
    ncpp.enabled               false: the projection is built for the bare nuclear series.
    system.finite_enabled      false: periodic cells only.
    fdpw.truncate_to_coarse    false: the density must live on the fine grid.
    fdpw.anc.a                 -1: the bare Coulomb nucleus.
    fdpw.vext_gauge            analytic or none: xi_mean and volume_mean average the sampled
                               field, which on the projected field is a map-dependent constant.
    flow_adapt.vext_use_nufft  true, and fdpw.use_nufft true: the Fourier-only evaluator is a
                               NUFFT (a direct sum costs O(M_V^3 x sphere)).
    geo_opt.enabled            false: the coordinate force samples V_ext pointwise.
    fdpw.ewald_bw_vext         > 0: the Gaussian-nucleus series of the Ewald path (1e-3).
    fdpw.vext_gbox_factor      set: the sphere factor f.
    fdpw.vext_gshape           sphere: the point-group-invariant sphere.
    fdpw.freq_mask_method      ecut_sphere: the rules take the basis to lie in the physical
                               sphere |G| < G_b (basis_radius). The index ball of
                               spherical_crop reaches 1.27 G_b on fcc at N = 20, so densities
                               reach past 2 G_b and the plane-wave rule no longer holds; the
                               cubic basis puts density on the Nyquist planes the crop zeroes.
    fdpw.r_grid_fold           lattice: project_vext folds each point by a lattice vector, and
                               the certifier models the uniform translation otherwise.
    dft.solver.kind            not scf_direct_pcg (the Gamma-only solver).
    flow_adapt.mode            not simultaneous while flow_adapt.enabled is true: its joint step
                               would rebuild the projection and its gradient at M_V^3 points on
                               every step.
  cell_vectors                 a symmetric lattice matrix (cell_is_symmetric): the flows embed
                               xi by the columns of A, the plane-wave map and the angles of the
                               series use its rows.
  grid_shape_coarse, grid_shape_fine: the density grid holds the band |n_i| <= N_i - 1, i.e.
                               2 N_i - 1 points per axis (not the threehalfs level).
  """
  s = dict(settings or {})
  out: list[str] = []

  def _word(key):
    return str(s[key]).strip().lower()

  if "fdpw.split_vext_energy" in s and _flag(s["fdpw.split_vext_energy"]):
    out.append("fdpw.split_vext_energy=true (its own long-range sum over the 2N cube)")
  if "ncpp.enabled" in s and _flag(s["ncpp.enabled"]):
    out.append("NCPP (ncpp.enabled): the projection is built for the bare nuclear series")
  if "system.finite_enabled" in s and _flag(s["system.finite_enabled"]):
    out.append("finite systems (system.finite_enabled)")
  if "fdpw.truncate_to_coarse" in s and _flag(s["fdpw.truncate_to_coarse"]):
    out.append("fdpw.truncate_to_coarse=true (the density must live on the fine grid)")
  if "fdpw.anc.a" in s and int(s["fdpw.anc.a"]) != -1:
    out.append(f"fdpw.anc.a={int(s['fdpw.anc.a'])} (the bare Coulomb nucleus, a = -1, only)")
  if "fdpw.vext_gauge" in s and _word("fdpw.vext_gauge") not in ("analytic", "none"):
    out.append(
      f"fdpw.vext_gauge={_word('fdpw.vext_gauge')} (analytic or none only: xi_mean and "
      "volume_mean average the sampled field, a map-dependent constant of the projection)"
    )
  if "flow_adapt.vext_use_nufft" in s and not _flag(s["flow_adapt.vext_use_nufft"]):
    out.append(
      "flow_adapt.vext_use_nufft=false (the direct transform costs O(M_V^3 x sphere); the "
      "noise it avoided is gone at fdpw.nufft_eps 1e-10)"
    )
  if "fdpw.use_nufft" in s and not _flag(s["fdpw.use_nufft"]):
    out.append("fdpw.use_nufft=false (the Fourier-only evaluator is a NUFFT)")
  if "geo_opt.enabled" in s and _flag(s["geo_opt.enabled"]):
    out.append("geo_opt.enabled (the coordinate force samples V_ext pointwise)")
  if "fdpw.ewald_bw_vext" in s:
    bw = s["fdpw.ewald_bw_vext"]
    if bw is None or not float(bw) > 0.0:
      out.append(
        f"fdpw.ewald_bw_vext={bw} (the projection evaluates the Gaussian-nucleus series of "
        "the Ewald path; the protocol value is 1e-3)"
      )
  if "fdpw.vext_gbox_factor" in s and s["fdpw.vext_gbox_factor"] is None:
    out.append("fdpw.vext_gbox_factor unset (the sphere factor f is required)")
  if "fdpw.vext_gshape" in s and _word("fdpw.vext_gshape") != "sphere":
    out.append(
      f"fdpw.vext_gshape={s['fdpw.vext_gshape']} (the point-group-invariant sphere is required)"
    )
  if "fdpw.freq_mask_method" in s and _word("fdpw.freq_mask_method") != "ecut_sphere":
    out.append(
      f"fdpw.freq_mask_method={_word('fdpw.freq_mask_method')} (the M_V rules take the basis "
      "to lie in the physical sphere |G| < G_b of ecut_sphere: the index ball of spherical_crop "
      "reaches past it on non-cubic cells and the cubic basis puts density on the 2N-grid "
      "Nyquist planes, which the projection zeroes)"
    )
  if "fdpw.r_grid_fold" in s and _word("fdpw.r_grid_fold") != "lattice":
    out.append(
      f"fdpw.r_grid_fold={_word('fdpw.r_grid_fold')} (lattice only: the projection folds each "
      "mapped point by a lattice vector, and the certifier would model the uniform "
      "translation)"
    )
  if "dft.solver.kind" in s and _word("dft.solver.kind") == "scf_direct_pcg":
    out.append("dft.solver.kind=scf_direct_pcg (Gamma-only solver)")
  if ("flow_adapt.mode" in s and _word("flow_adapt.mode") == "simultaneous"
      and ("flow_adapt.enabled" not in s or _flag(s["flow_adapt.enabled"]))):
    out.append(
      "flow_adapt.mode=simultaneous (its joint step would rebuild the projected V_ext and its "
      "gradient at M_V^3 points on every step, a cost not measured yet; use alternating)"
    )
  if cell_vectors is not None and not cell_is_symmetric(cell_vectors):
    out.append(
      "a lattice matrix that is not symmetric (the flows embed xi by the columns of A, the "
      "plane-wave map and the NUFFT angles of the series by its rows; they agree only when "
      "A = A^T, as for fcc and simple cubic cells)"
    )
  if grid_shape_coarse is not None and grid_shape_fine is not None:
    coarse = tuple(int(x) for x in grid_shape_coarse)
    fine = tuple(int(x) for x in grid_shape_fine)
    if len(coarse) != len(fine) or any(f < 2 * c - 1 for f, c in zip(fine, coarse)):
      out.append(
        f"density grid {fine} cannot hold the band |n_i| <= N_i - 1 of the coarse grid "
        f"{coarse} ({tuple(2 * c - 1 for c in coarse)} points per axis needed; "
        "fdpw.dealias_method double or finer)"
      )
  return out


def star_basis_k_flow(A, G_flow) -> float:
  """k_flow (1/bohr) of an invariant-potential map, from its own star basis.

  The soft rule's k_flow is sqrt(2 invpot_ecut), the radius of the ball the map's wavevectors
  fill (every G with |G|^2 <= 2 invpot_ecut). A map built in the run knows its invpot_ecut; a
  LOADED map only carries the wavevectors G_flow of that ball. The ground-state task snaps
  invpot_ecut (invpot_ecut_ratio) to the midpoint between the outermost shell of the ball and
  the next shell of the reciprocal lattice, so
      k_flow = sqrt((|G_max|^2 + |G_next|^2) / 2)
  gives a loaded map the value of the run that built it (to the 1e-9 Ha rounding of the shell
  energies there), and one map therefore one M_V whether it is built or loaded (with
  vext_quad_factor null the rules would otherwise pick a different M_V, i.e. a different
  functional, for the warm start). A map built from an explicit invpot_ecut lies between the
  same two shells.
  """
  A = np.asarray(A, dtype=np.float64)
  dim = int(A.shape[0])
  G = np.asarray(G_flow, dtype=np.float64).reshape(-1, dim)
  g2 = np.sum(G * G, axis=1)
  g2 = g2[g2 > 1e-10]
  if g2.size == 0:
    raise ValueError("star_basis_k_flow: the map has no nonzero wavevector")
  g2_max = float(np.max(g2))
  B = 2.0 * np.pi * np.linalg.inv(A).T
  reach = math.sqrt(g2_max) + float(np.min(np.linalg.norm(B, axis=1)))
  n_max = np.ceil(reach * np.linalg.norm(A, axis=1) / (2.0 * np.pi)).astype(int) + 1
  axes = [np.arange(-int(n), int(n) + 1) for n in n_max]
  n = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dim)
  g2_all = np.sum((n @ B) ** 2, axis=1)
  g2_next = float(np.min(g2_all[g2_all > g2_max * (1.0 + 1e-9)]))
  return float(math.sqrt(0.5 * (g2_max + g2_next)))


def projected_vext_bytes(sample_shape, box_shape, n_atoms: int, *,
                         upsampfac: float = 2.0) -> float:
  """Rough device memory (bytes) of ONE project_vext evaluation, for guards and budgets.

  Not a measurement: the sum of the arrays that dominate at production sizes, for a sample
  grid of P = prod(sample_shape) points and a sphere box of prod(box_shape) points.
    NUFFT         the upsampled grid (upsampfac^3 x the box, complex128) and an FFT work area
                  of the same size; cuFINUFFT allocates both outside XLA's memory pool.
    coefficients  the evaluator's reciprocal grid and mask (32 bytes per box point) and the
                  structure-factor phases and V_G temporaries ((n_atoms + 4) complex128 per
                  box point).
    points        about six (P, 3) float64 arrays (xi, r, the folded r, the NUFFT angles, ...)
                  and two complex128 arrays of P (the samples and their FFT).
  A map gradient roughly doubles it (its backward pass keeps the forward residuals and runs
  three more type-2 NUFFTs, one at a time). Diamond (two atoms) at N = 48: the production
  f = 4 at M_V = 240 is about 5 GB, the paired f' = 6 at M_V' = 320 about 15 GB and f' = 8 at
  M_V' = 392 about 32 GB. A scalar shape means the same size on every axis.
  """
  P = float(np.prod(_as_shape(sample_shape, 3, "sample_shape")))
  nb = float(np.prod(_as_shape(box_shape, 3, "box_shape")))
  nufft = 2.0 * 16.0 * float(upsampfac) ** 3 * nb
  coefficients = 32.0 * nb + 16.0 * (int(n_atoms) + 4) * nb
  points = 6.0 * 24.0 * P + 2.0 * 16.0 * P
  return nufft + coefficients + points
