"""
DPW (Distorted Plane Wave) Laplacian operator implementation.

Conventions
- All Fourier-domain quantities are in zero-first (unshifted) ordering.
- Reference PW grids are stored in NumPy zero-first ordering.
- When a zero-centered view is needed (e.g., for Toeplitz/circulant embedding
  bookkeeping), we explicitly apply jnp.fft.fftshift/ifftshift as locally noted.

Kinetic operator under DPW basis:
  T = -∇^† P ∇ + ∇^† U - U^† ∇ - B
where ∇ = iG is the momentum operator.

The matrix elements are block Toeplitz and can be evaluated in O(N log N)
using FFT-based circulant embedding.
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from jax.numpy.fft import fftn, ifftn
from jaxtyping import Array, Complex, Float

from fdpw.grids import post_proc_r_grid, r_vectors


@dataclass(frozen=True)
class LBKernels:
  """
  Laplace-Beltrami (LB) kernels computed on a ξ mesh, under the FDPW basis.

  Grid layout:
  - Coarse grid (N^d): Used for kinetic energy with minimal coupling
  - Fine grid (2N^d): Used for density, Hartree, external, and XC integrals.
      We need 2N^d for de-alising.

  Each tensor is computed on the grid where it's needed.
  Note: g_inv_coarse is evaluated DIRECTLY at the coarse grid points (no
  downsampling). That pointwise sampling of a non-band-limited metric is
  exactly the FFT aliasing Gygi PRB 48, 11692 warns about; see
  `grid_shape_kin` / operators.kinetic(dealiased=True) for the cure.
  """

  s: Float[Array, "m m m"]
  """Rescaled Jacobian s(ξ) = e^{-m} |J(ξ)| on fine grid (2N)."""
  m: Float
  """Mean of log|J| over fine grid. Scalar."""
  grid_shape_coarse: tuple[int, ...]
  """Coarse FFT grid shape (N^d)."""
  grid_shape_fine: tuple[int, ...]
  """Fine grid shape (2N^d) for density calculations."""
  R: Float[Array, "m m m d"]
  """Mapped physical-space grid r(ξ) on fine grid (2N)."""
  R_coarse: Float[Array, "n n n d"]
  """Mapped physical-space grid r(ξ) on coarse grid (N)."""
  Aprime: Float[Array, "n n n d"]
  """Half-connection A' = 0.5 ∇ξ log|J|. On coarse grid (N)."""
  g_inv: Complex[Array, "m m m d d"]
  """Inverse metric g^{αβ} on fine grid (2N)."""
  s_coarse: Float[Array, "n n n"]
  """Rescaled Jacobian on coarse grid (N)."""
  g_inv_coarse: Complex[Array, "n n n d d"]
  """Inverse metric g^{αβ} on coarse grid (N)."""

  Jmat_inv: Float[Array, "n n n d d"] | None = None

  Aprime_fine: Float[Array, "m m m d"] | None = None

  grid_shape_kin: tuple[int, ...] | None = None
  g_inv_kin: Complex[Array, "q q q d d"] | None = None

  uniform: bool = False

  @property
  def dim(self):
    """Dimension of the domain"""
    return len(self.grid_shape_coarse)

  @property
  def fine_grid_shape(self) -> tuple[int, ...]:
    """The fine grid."""
    return self.grid_shape_fine

  @property
  def kin_grid_shape(self) -> tuple[int, ...]:
    """Grid the dealiased kinetic quadrature runs on (defaults to the fine grid)."""
    return self.grid_shape_fine if self.grid_shape_kin is None else self.grid_shape_kin

  @property
  def g_inv_on_kin(self):
    """Inverse metric on `kin_grid_shape`."""
    return self.g_inv if self.g_inv_kin is None else self.g_inv_kin

  def tree_flatten(self):
    """JAX pytree flatten: arrays as children, grid shapes as aux."""
    children = (self.s, self.m, self.R, self.R_coarse, self.Aprime,
                self.g_inv, self.s_coarse, self.g_inv_coarse, self.Jmat_inv,
                self.Aprime_fine, self.g_inv_kin)
    aux = (self.grid_shape_coarse, self.grid_shape_fine, self.grid_shape_kin, self.uniform)
    return children, aux

  @classmethod
  def tree_unflatten(cls, aux, children):
    """JAX pytree unflatten."""
    grid_shape_coarse, grid_shape_fine, grid_shape_kin, uniform = aux
    (s, m, R, R_coarse, Aprime, g_inv, s_coarse, g_inv_coarse, Jmat_inv,
     Aprime_fine, g_inv_kin) = children
    return cls(
      s=s, m=m, grid_shape_coarse=grid_shape_coarse,
      grid_shape_fine=grid_shape_fine, R=R, R_coarse=R_coarse,
      Aprime=Aprime, g_inv=g_inv, s_coarse=s_coarse,
      g_inv_coarse=g_inv_coarse, Jmat_inv=Jmat_inv,
      Aprime_fine=Aprime_fine, grid_shape_kin=grid_shape_kin,
      g_inv_kin=g_inv_kin, uniform=uniform,
    )


jax.tree_util.register_pytree_node_class(LBKernels)


def _fine_shape_for_dealias(grid_shape: tuple[int, ...], dealias_method: str) -> tuple[int, ...]:
  method = str(dealias_method).lower()
  if method == "double":
    return tuple(2 * n for n in grid_shape)
  if method == "threehalfs":
    return tuple(int(3 * n // 2) for n in grid_shape)
  if method == "triple":
    return tuple(3 * n for n in grid_shape)
  if method == "quadruple":
    return tuple(4 * n for n in grid_shape)
  if method == "quintuple":
    return tuple(5 * n for n in grid_shape)
  if method == "sextuple":
    return tuple(6 * n for n in grid_shape)
  raise ValueError(
    f"dealias_method must be 'double', 'threehalfs', 'triple', 'quadruple', 'quintuple' or "
    f"'sextuple', got: {dealias_method}"
  )


def kin_shape_for_dealias(
  grid_shape: tuple[int, ...],
  dealias_method: str,
  kin_dealias_method: str | None = None,
) -> tuple[int, ...]:
  """Shape of the KINETIC quadrature grid.

  `kin_dealias_method` None/empty means "same grid as the density fine grid",
  which is what operators.kinetic(dealiased=True) has always used.
  """
  if kin_dealias_method is None or str(kin_dealias_method).strip() == "":
    return _fine_shape_for_dealias(tuple(grid_shape), dealias_method)
  return _fine_shape_for_dealias(tuple(grid_shape), str(kin_dealias_method))


_DEFAULT_FLOW_GRID_CHUNK = 8192


_FLOW_CHUNK_BUDGET_BYTES = 4 * 2**30
_FLOW_CHUNK_BYTES_PER_PHASE = 256
_FLOW_CHUNK_MIN_POINTS = 64


def flow_phase_count(flow) -> int:
  """Complex phases the flow evaluates per point (all layers), or 0 when unknown.

  A SymmetrizedFlow evaluates its base map once per space-group operation (the Hamann
  baseline: 48 ops x 1445 Fourier vectors at N = 20, r = 1): its count is n_ops times the
  base's. Without that the chunk rules fell back to fixed sizes and asked for 19-704 GiB."""
  try:
    if hasattr(flow, "base") and hasattr(flow, "n_ops"):
      return int(flow.n_ops) * flow_phase_count(flow.base)
    if hasattr(flow, "N_pos"):
      return int(np.shape(flow.N_pos.value)[0]) * int(getattr(flow, "n_layers", 1))
    if hasattr(flow, "G_flow"):
      return int(np.shape(flow.G_flow.value)[0])
  except Exception:
    return 0
  return 0


def adaptive_point_chunk(flow, default: int) -> int:
  """Grid points per chunk: `default`, lowered so a chunk's flow intermediates fit the budget.

  A fixed chunk that suits a small map exhausts a 40 GB card for a large one (10-20 thousand
  phases per point).
  Chunking never changes per-point values, only memory and time.
  """
  n = flow_phase_count(flow)
  if n <= 0:
    return int(default)
  cap = int(_FLOW_CHUNK_BUDGET_BYTES // (n * _FLOW_CHUNK_BYTES_PER_PHASE))
  return int(max(_FLOW_CHUNK_MIN_POINTS, min(int(default), cap)))


def _flow_grid_chunk(flow=None) -> int:
  """FDPW_FLOW_GRID_CHUNK when set (0 disables chunking), else the adaptive default."""
  import os

  env = os.environ.get("FDPW_FLOW_GRID_CHUNK")
  if env is not None and env.strip() != "":
    return int(env)
  if flow is None:
    return _DEFAULT_FLOW_GRID_CHUNK
  return adaptive_point_chunk(flow, _DEFAULT_FLOW_GRID_CHUNK)


def _n_chunks(n: int, target: int) -> int:
  """Fewest equal-sized chunks of `n` whose size does not exceed `target`."""
  if target <= 0 or n <= target:
    return 1
  k = -(-n // target)
  while n % k:
    k += 1
  return k


def _grid_map(f, xs, chunk_target: int):
  """`jax.vmap(f)` over grid points, evaluated in rematerialised chunks.

  A single `vmap` over every grid point at once forces reverse-mode AD to keep
  one residual per grid point for every intermediate inside the flow. For the
  invariant-potential flow those intermediates are (n_grid, n_pos) complex --
  1.9 GiB apiece on a 48^3 fine grid with n_pos = 1138 -- and the flow-energy
  gradient holds a dozen of them live, which is what exhausts a 40 GB card at
  grid_shape_coarse >= 24.

  Scanning over chunks with `jax.checkpoint` on the body stores only the chunk
  INPUTS (the xi points themselves) and recomputes the flow intermediates
  during the backward pass, so peak memory is set by `chunk_target` instead of
  by the grid size. The arithmetic per point is untouched and the chunks are
  concatenated in grid order, so every output is bit-identical to the plain
  `vmap` up to XLA fusion choices.
  """
  n = int(xs.shape[0])
  k = _n_chunks(n, chunk_target)
  if k == 1:
    return jax.vmap(f)(xs)
  blocks = xs.reshape((k, n // k) + xs.shape[1:])
  out = jax.lax.map(jax.checkpoint(jax.vmap(f)), blocks)
  return jax.tree_util.tree_map(lambda a: a.reshape((n,) + a.shape[2:]), out)


def get_lb_kernels_fn(
  flow, grid_shape, dealias_method: str = "double", *,
  with_jacobian_inverse: bool = False,
  kin_dealias_method: str | None = None,
  orbits: dict | None = None,
  cell_vectors=None,
) -> Callable:
  """Build LB kernels on the coarse (N) and fine (2N) grids.

  Every field is evaluated DIRECTLY at the points of the grid it lives on; no
  field is ever downsampled or interpolated.

  Args:
    kin_dealias_method: when not None, additionally evaluate the inverse metric
      and A' EXACTLY on the kinetic quadrature grid implied by this method, so
      operators.kinetic(dealiased=True) needs no spectral interpolation of A'
      (which is worthless: the coarse A' samples are already aliased).
      None => no kinetic-grid arrays are built and nothing costs anything extra.
    orbits: {grid shape: fdpw.symmetry_grid.PointOrbits} for every grid built here, of ops the
      map is equivariant under: the map is then evaluated at one point per orbit and the
      metric, A', the positions and log|J| at the others follow from it. None = every point.
    cell_vectors: the lattice (rows), needed with orbits for the mapped positions.

  Returns:
    A jitted closure returning
    (s, m, R, R_coarse, Aprime, g_inv, s_coarse, g_inv_coarse, Jmat_inv,
     Aprime_kin, g_inv_kin); the last two are None when kin_dealias_method is None.
  """
  dim = len(grid_shape)
  fine_grid_shape = _fine_shape_for_dealias(tuple(grid_shape), dealias_method)
  kin_grid_shape = (
    None if kin_dealias_method is None
    else kin_shape_for_dealias(tuple(grid_shape), dealias_method, kin_dealias_method)
  )
  kin_needs_metric = kin_grid_shape is not None and tuple(kin_grid_shape) != tuple(fine_grid_shape)

  xi_cell_vectors = np.eye(dim) * 2 * np.pi
  xi_grid_fine = r_vectors(xi_cell_vectors, fine_grid_shape)
  xi_grid_fine = post_proc_r_grid(jnp.asarray(xi_cell_vectors), xi_grid_fine)
  xi_flat_fine = xi_grid_fine.reshape((-1, xi_grid_fine.shape[-1]))

  xi_grid_coarse = r_vectors(xi_cell_vectors, grid_shape)
  xi_grid_coarse = post_proc_r_grid(jnp.asarray(xi_cell_vectors), xi_grid_coarse)
  xi_flat_coarse = xi_grid_coarse.reshape((-1, xi_grid_coarse.shape[-1]))

  if kin_needs_metric:
    xi_grid_kin = r_vectors(xi_cell_vectors, tuple(kin_grid_shape))
    xi_grid_kin = post_proc_r_grid(jnp.asarray(xi_cell_vectors), xi_grid_kin)
    xi_flat_kin = xi_grid_kin.reshape((-1, xi_grid_kin.shape[-1]))
  else:
    xi_flat_kin = None

  chunk = _flow_grid_chunk(flow)
  if orbits is not None:
    if with_jacobian_inverse:
      raise NotImplementedError("get_lb_kernels: orbits with with_jacobian_inverse")
    if cell_vectors is None:
      raise ValueError("get_lb_kernels: orbits need cell_vectors")
    return _lb_kernels_from_orbits(
      flow, orbits, cell_vectors, chunk, tuple(grid_shape), tuple(fine_grid_shape),
      None if kin_grid_shape is None else tuple(kin_grid_shape), kin_needs_metric,
      xi_flat_coarse, xi_flat_fine, xi_flat_kin,
    )

  @jax.jit
  def get_lb_kernels():
    jac_fine = _grid_map(jax.jacfwd(flow.forward), xi_flat_fine, chunk)
    logdet_fine = _grid_map(flow.forward_logdet, xi_flat_fine, chunk)
    g_fine = jac_fine.swapaxes(-2, -1) @ jac_fine
    L_fine = jnp.linalg.cholesky(g_fine)
    I = jnp.eye(dim, dtype=g_fine.dtype)
    g_inv_fine = jax.vmap(lambda L_: jax.scipy.linalg.cho_solve((L_, True), I))(L_fine)
    m_loc = jnp.mean(logdet_fine)
    s_fine = jnp.exp(logdet_fine - m_loc)
    r_fine = _grid_map(flow.forward, xi_flat_fine, chunk)

    A_coarse = 0.5 * _grid_map(jax.grad(flow.forward_logdet), xi_flat_coarse, chunk)
    jac_coarse = _grid_map(jax.jacfwd(flow.forward), xi_flat_coarse, chunk)
    logdet_coarse = _grid_map(flow.forward_logdet, xi_flat_coarse, chunk)
    g_coarse = jac_coarse.swapaxes(-2, -1) @ jac_coarse
    L_coarse = jnp.linalg.cholesky(g_coarse)
    g_inv_coarse = jax.vmap(lambda L_: jax.scipy.linalg.cho_solve((L_, True), I))(L_coarse)
    s_coarse = jnp.exp(logdet_coarse - m_loc)
    r_coarse = _grid_map(flow.forward, xi_flat_coarse, chunk)
    if with_jacobian_inverse:
      Jinv_coarse = jax.vmap(jnp.linalg.inv)(jac_coarse)
    else:
      Jinv_coarse = None

    s = jnp.reshape(s_fine, fine_grid_shape)
    R = jnp.reshape(r_fine, fine_grid_shape + (dim,))
    g_inv = jnp.reshape(g_inv_fine, fine_grid_shape + (dim, dim))
    Aprime = jnp.reshape(A_coarse, grid_shape + (dim,))
    sC = jnp.reshape(s_coarse, grid_shape)
    RC = jnp.reshape(r_coarse, grid_shape + (dim,))
    gInvC = jnp.reshape(g_inv_coarse, grid_shape + (dim, dim))

    if kin_grid_shape is None:
      Aprime_kin = None
      g_inv_kin = None
    elif kin_needs_metric:
      ap_kin = 0.5 * _grid_map(jax.grad(flow.forward_logdet), xi_flat_kin, chunk)
      jac_kin = _grid_map(jax.jacfwd(flow.forward), xi_flat_kin, chunk)
      g_kin = jac_kin.swapaxes(-2, -1) @ jac_kin
      L_kin = jnp.linalg.cholesky(g_kin)
      gi_kin = jax.vmap(lambda L_: jax.scipy.linalg.cho_solve((L_, True), I))(L_kin)
      Aprime_kin = jnp.reshape(ap_kin, tuple(kin_grid_shape) + (dim,))
      g_inv_kin = jnp.reshape(gi_kin, tuple(kin_grid_shape) + (dim, dim))
    else:
      ap_kin = 0.5 * _grid_map(jax.grad(flow.forward_logdet), xi_flat_fine, chunk)
      Aprime_kin = jnp.reshape(ap_kin, fine_grid_shape + (dim,))
      g_inv_kin = None

    return s, m_loc, R, RC, Aprime, g_inv, sC, gInvC, Jinv_coarse, Aprime_kin, g_inv_kin

  return get_lb_kernels


def _lb_kernels_from_orbits(
  flow, orbits, cell_vectors, chunk, coarse, fine, kin, kin_needs_metric,
  xi_coarse, xi_fine, xi_kin,
):
  """get_lb_kernels_fn with the map evaluated at one point per symmetry orbit of each grid."""
  dim = len(coarse)
  for shape in {coarse, fine} | ({kin} if kin_needs_metric else set()):
    if shape not in orbits:
      raise ValueError(f"get_lb_kernels: no orbits for the grid {shape}")

  def _metric(xi, orb):
    x = xi[jnp.asarray(orb.rep)]
    jac = _grid_map(jax.jacfwd(flow.forward), x, chunk)
    g = jac.swapaxes(-2, -1) @ jac
    eye = jnp.eye(dim, dtype=g.dtype)
    L = jnp.linalg.cholesky(g)
    gi = jax.vmap(lambda L_: jax.scipy.linalg.cho_solve((L_, True), eye))(L)
    return orb.expand_inverse_metric(gi)

  def _aprime(xi, orb):
    x = xi[jnp.asarray(orb.rep)]
    return 0.5 * orb.expand_covector(_grid_map(jax.grad(flow.forward_logdet), x, chunk))

  def _logdet(xi, orb):
    return orb.expand(_grid_map(flow.forward_logdet, xi[jnp.asarray(orb.rep)], chunk))

  def _position(xi, orb):
    r = _grid_map(flow.forward, xi[jnp.asarray(orb.rep)], chunk)
    return orb.expand_position(r, xi / (2.0 * jnp.pi), cell_vectors)

  @jax.jit
  def get_lb_kernels():
    of, oc = orbits[fine], orbits[coarse]
    logdet_fine = _logdet(xi_fine, of)
    m_loc = jnp.mean(logdet_fine)
    s = jnp.reshape(jnp.exp(logdet_fine - m_loc), fine)
    g_inv = jnp.reshape(_metric(xi_fine, of), fine + (dim, dim))
    R = jnp.reshape(_position(xi_fine, of), fine + (dim,))
    sC = jnp.reshape(jnp.exp(_logdet(xi_coarse, oc) - m_loc), coarse)
    gInvC = jnp.reshape(_metric(xi_coarse, oc), coarse + (dim, dim))
    RC = jnp.reshape(_position(xi_coarse, oc), coarse + (dim,))
    Aprime = jnp.reshape(_aprime(xi_coarse, oc), coarse + (dim,))
    Aprime_kin = g_inv_kin = None
    if kin is not None and kin_needs_metric:
      ok = orbits[kin]
      Aprime_kin = jnp.reshape(_aprime(xi_kin, ok), kin + (dim,))
      g_inv_kin = jnp.reshape(_metric(xi_kin, ok), kin + (dim, dim))
    elif kin is not None:
      Aprime_kin = jnp.reshape(_aprime(xi_fine, of), fine + (dim,))
    return s, m_loc, R, RC, Aprime, g_inv, sC, gInvC, None, Aprime_kin, g_inv_kin

  return get_lb_kernels


def get_lb_kernels_chunked(
  flow, grid_shape, dealias_method: str = "double", chunk: int | None = None
):
  """Memory-bounded LBKernels builder for the refinement of the quadrature.

  Same fields as get_lb_kernels, but evaluates the flow Jacobian /
  logdet / A' over the fine grid in CHUNKS (eager, no single giant
  vmap), so refinements with N = 64 at triple and quadruple fine grids fit on
  40 GB. Also fills Aprime_fine with the EXACT fine-grid A'.
  """
  import os as _os
  if chunk is None:
    _env = _os.environ.get("FDPW_REFINE_CHUNK", "").strip()
    chunk = int(_env) if _env else adaptive_point_chunk(flow, 131072)
  dim = len(grid_shape)
  fine_grid_shape = _fine_shape_for_dealias(tuple(grid_shape), dealias_method)
  xi_cell_vectors = np.eye(dim) * 2 * np.pi

  def _flat_grid(shape):
    g = r_vectors(xi_cell_vectors, shape)
    g = post_proc_r_grid(jnp.asarray(xi_cell_vectors), g)
    return g.reshape((-1, g.shape[-1]))

  jac_fn = jax.jit(jax.vmap(jax.jacfwd(flow.forward)))
  logdet_fn = jax.jit(jax.vmap(flow.forward_logdet))
  aprime_fn = jax.jit(jax.vmap(jax.grad(flow.forward_logdet)))
  fwd_fn = jax.jit(jax.vmap(flow.forward))

  def _eval(shape, want_aprime):
    flat = _flat_grid(shape)
    n = flat.shape[0]
    jacs, lds, aps, rs = [], [], [], []
    for i in range(0, n, chunk):
      blk = flat[i:i + chunk]
      jacs.append(np.asarray(jac_fn(blk)))
      lds.append(np.asarray(logdet_fn(blk)))
      rs.append(np.asarray(fwd_fn(blk)))
      if want_aprime:
        aps.append(np.asarray(aprime_fn(blk)))
    jac = jnp.asarray(np.concatenate(jacs, axis=0))
    ld = jnp.asarray(np.concatenate(lds, axis=0))
    r = jnp.asarray(np.concatenate(rs, axis=0))
    ap = jnp.asarray(np.concatenate(aps, axis=0)) if want_aprime else None
    return jac, ld, r, ap

  jac_f, ld_f, r_f, ap_f = _eval(fine_grid_shape, True)
  g_f = jac_f.swapaxes(-2, -1) @ jac_f
  I = jnp.eye(dim, dtype=g_f.dtype)
  L_f = jnp.linalg.cholesky(g_f)
  g_inv_f = jax.vmap(lambda L_: jax.scipy.linalg.cho_solve((L_, True), I))(L_f)
  m_loc = jnp.mean(ld_f)
  s_f = jnp.exp(ld_f - m_loc)

  jac_c, ld_c, r_c, ap_c = _eval(tuple(grid_shape), True)
  g_c = jac_c.swapaxes(-2, -1) @ jac_c
  L_c = jnp.linalg.cholesky(g_c)
  g_inv_c = jax.vmap(lambda L_: jax.scipy.linalg.cho_solve((L_, True), I))(L_c)
  s_c = jnp.exp(ld_c - m_loc)

  return LBKernels(
    s=jnp.reshape(s_f, fine_grid_shape),
    m=m_loc,
    grid_shape_coarse=tuple(grid_shape),
    grid_shape_fine=fine_grid_shape,
    R=jnp.reshape(r_f, fine_grid_shape + (dim,)),
    R_coarse=jnp.reshape(r_c, tuple(grid_shape) + (dim,)),
    Aprime=jnp.reshape(0.5 * ap_c, tuple(grid_shape) + (dim,)),
    g_inv=jnp.reshape(g_inv_f, fine_grid_shape + (dim, dim)),
    s_coarse=jnp.reshape(s_c, tuple(grid_shape)),
    g_inv_coarse=jnp.reshape(g_inv_c, tuple(grid_shape) + (dim, dim)),
    Jmat_inv=None,
    Aprime_fine=jnp.reshape(0.5 * ap_f, fine_grid_shape + (dim,)),
  )


def identity_lb_kernels(
  grid_shape: tuple[int, ...],
  cell_vectors: np.ndarray,
  dealias_method: str = "double",
  kin_dealias_method: str | None = None,
) -> LBKernels:
  """Build LB kernels for identity flow without computing through the flow.

  For identity ToriFlow, the forward mapping is xi -> (A/(2pi)) xi = r.
  The Jacobian is J = A/(2pi), so:
    g = J^T J = A^T A / (2pi)^2
    g_inv = (2pi)^2 (A^T A)^{-1}
    |J| = det(A) / (2pi)^d  (constant)
    A' = 0.5 * grad(log|J|) = 0 (constant Jacobian)

  This avoids computing the flow's Jacobian on the fine grid via autodiff,
  which needs more than 80 GB from N = 96 on.
  """
  import logging
  dim = len(grid_shape)
  fine_grid_shape = _fine_shape_for_dealias(tuple(grid_shape), dealias_method)
  kin_grid_shape = (
    None if kin_dealias_method is None
    else kin_shape_for_dealias(tuple(grid_shape), dealias_method, kin_dealias_method)
  )
  A = np.asarray(cell_vectors)

  R_fine = r_vectors(A, fine_grid_shape)
  R_coarse = r_vectors(A, grid_shape)
  R_fine = post_proc_r_grid(A, R_fine)
  R_coarse = post_proc_r_grid(A, R_coarse)

  M = A / (2.0 * np.pi)
  AtA = M.T @ M
  g_inv_val = jnp.asarray(np.linalg.inv(AtA))
  g_inv_fine = jnp.broadcast_to(g_inv_val, fine_grid_shape + (dim, dim))
  g_inv_coarse = jnp.broadcast_to(g_inv_val, grid_shape + (dim, dim))

  detJ = float(np.linalg.det(M))
  logdetJ = float(np.log(abs(detJ)))
  m = logdetJ
  s_fine = jnp.ones(fine_grid_shape)
  s_coarse = jnp.ones(grid_shape)
  Aprime = jnp.zeros(grid_shape + (dim,))

  logging.info(
    "[LB] identity flow shortcut: skipping Jacobian computation (grid=%s, fine=%s)",
    grid_shape, fine_grid_shape,
  )

  return LBKernels(
    s=s_fine,
    m=m,
    grid_shape_coarse=grid_shape,
    grid_shape_fine=fine_grid_shape,
    R=R_fine,
    R_coarse=R_coarse,
    Aprime=Aprime,
    g_inv=g_inv_fine,
    s_coarse=s_coarse,
    g_inv_coarse=g_inv_coarse,
    Jmat_inv=None,
    Aprime_fine=jnp.zeros(tuple(kin_grid_shape or fine_grid_shape) + (dim,)),
    grid_shape_kin=kin_grid_shape,
    g_inv_kin=(
      None if kin_grid_shape is None or tuple(kin_grid_shape) == tuple(fine_grid_shape)
      else jnp.broadcast_to(g_inv_val, tuple(kin_grid_shape) + (dim, dim))
    ),
    uniform=True,
  )


def get_lb_kernels(
  flow, grid_shape, dealias_method: str = "double", *,
  with_jacobian_inverse: bool = False,
  kin_dealias_method: str | None = None,
  orbits: dict | None = None,
  cell_vectors=None,
) -> LBKernels:
  """Build LB kernels on N (coarse) and 2N (fine) grids.

  Args:
    flow: Flow model with forward() and forward_logdet() methods
    grid_shape: Base grid shape (N^d)
    kin_dealias_method: see get_lb_kernels_fn. None: the density grid
      (no kinetic-grid arrays, no extra flow evaluations).
    orbits, cell_vectors: see get_lb_kernels_fn (one evaluated point per symmetry orbit).

  Returns:
    LBKernels with fields on appropriate grids
  """
  fn = get_lb_kernels_fn(
    flow, grid_shape, dealias_method,
    with_jacobian_inverse=with_jacobian_inverse,
    kin_dealias_method=kin_dealias_method, orbits=orbits, cell_vectors=cell_vectors,
  )
  (s, m_loc, R, R_coarse, Aprime, g_inv, s_coarse, g_inv_coarse, Jinv_coarse,
   Aprime_kin, g_inv_kin) = fn()
  fine_grid_shape = _fine_shape_for_dealias(tuple(grid_shape), dealias_method)
  kin_grid_shape = (
    None if kin_dealias_method is None
    else kin_shape_for_dealias(tuple(grid_shape), dealias_method, kin_dealias_method)
  )
  dim = len(grid_shape)
  return LBKernels(
    s=s,
    m=m_loc,
    grid_shape_coarse=grid_shape,
    grid_shape_fine=fine_grid_shape,
    R=R,
    R_coarse=R_coarse,
    Aprime=Aprime,
    g_inv=g_inv,
    s_coarse=s_coarse,
    g_inv_coarse=g_inv_coarse,
    Jmat_inv=None if Jinv_coarse is None else jnp.reshape(Jinv_coarse, grid_shape + (dim, dim)),
    Aprime_fine=Aprime_kin,
    grid_shape_kin=kin_grid_shape,
    g_inv_kin=g_inv_kin,
  )


def lb_matvec(
  K: LBKernels,
  VG: Complex[Array, "Gx Gy Gz"],
  G_grid_fine: Array | None = None,
  lhs_scale: Float[Array, "Gx Gy Gz"] | None = None,
) -> Complex[Array, "Gx Gy Gz"]:
  """
  Compute matrix-vector product ΔV with the FDPW Laplace-Beltrami operator Δ on the
  density bundle for the Poisson equation.

  Conservative Poisson equation with LB operator on density bundle, with scaling s:
    -∂_α (s g^{αβ} ∂_β V) = e^{-m} R(ξ)

  Note: This returns -∂_α(...) to match the standard Poisson equation form.

  Args:
    VG: the Fourier representation of V in zero-first format
  """

  if G_grid_fine is None:
    raise ValueError("G_grid_fine must be provided to lb_matvec")
  G = G_grid_fine

  axes = list(range(VG.ndim - K.dim, VG.ndim))
  grad_VG: Complex[Array, "Gx Gy Gz d"] = 1j * G * VG[..., None]
  grid_shape = tuple(int(x) for x in VG.shape[-K.dim :])
  grad_V_xi = ifftn(grad_VG, s=grid_shape, axes=axes)

  if tuple(grid_shape) == tuple(K.grid_shape_fine):
    s_arr = K.s
    g_inv_arr = K.g_inv
  elif tuple(grid_shape) == tuple(K.grid_shape_coarse):
    s_arr = K.s_coarse
    g_inv_arr = K.g_inv_coarse
  else:
    raise ValueError(f"lb_matvec: unexpected grid shape {grid_shape}")
  if lhs_scale is not None:
    if tuple(lhs_scale.shape[-K.dim :]) != tuple(grid_shape):
      raise ValueError(
        f"lhs_scale grid {lhs_scale.shape} does not match operator grid {grid_shape}"
      )
    scale_arr = lhs_scale
  else:
    scale_arr = 1.0
  s_g_grad_V_xi = jnp.einsum("...,...,...ab,...b->...a", s_arr, scale_arr, g_inv_arr, grad_V_xi)

  divW_hat = jnp.sum(1j * G * fftn(s_g_grad_V_xi, axes=axes), axis=-1)

  lb_matvec_G = -divW_hat

  zero_idx = tuple(0 for _ in range(lb_matvec_G.ndim))
  lb_matvec_G = lb_matvec_G.at[zero_idx].set(0.0)

  return lb_matvec_G
