"""Minimal Davidson eigensolver."""

from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np


def _primary_eigh(mat: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Primary Hermitian eigensolver (default JAX lowering), returning plain tuple."""
  ew, vc = jnp.linalg.eigh(mat)
  return ew, vc


def _safe_eigh_davidson(hc: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Hermitian eigh for Davidson reduced matrices with GPU Jacobi + CPU LAPACK fallback.

  On GPU (n > 32), cuSOLVER syevd can sporadically return devinfo != 0, which JAX
  turns into all-NaN outputs. On a non-finite result for a finite input matrix:
  1. Retry with GPU Jacobi (EighImplementation.JACOBI / cuSOLVER syevj).
  2. If still non-finite (or on non-GPU), fall back to CPU LAPACK (numpy.linalg.eigh),
     which is exact and sub-millisecond for Davidson reduced bases (n <= ~200).
  """
  import numpy as _np

  hc = 0.5 * (hc + jnp.conj(hc).T)
  ew, vc = _primary_eigh(hc)
  if bool(jnp.all(jnp.isfinite(ew)) & jnp.all(jnp.isfinite(vc))):
    return ew, vc

  if not bool(jnp.all(jnp.isfinite(hc))):
    raise FloatingPointError("davidson: reduced Hamiltonian hc contains non-finite values")

  if jax.default_backend() in ("gpu", "cuda", "rocm"):
    vc_j, ew_j = jax.lax.linalg.eigh(
      hc,
      lower=True,
      symmetrize_input=True,
      sort_eigenvalues=True,
      implementation=jax.lax.linalg.EighImplementation.JACOBI,
    )
    if bool(jnp.all(jnp.isfinite(ew_j)) & jnp.all(jnp.isfinite(vc_j))):
      return ew_j, vc_j

  ew_cpu, vc_cpu = _np.linalg.eigh(_np.asarray(hc))
  ew_out = jnp.asarray(ew_cpu, dtype=ew.dtype)
  vc_out = jnp.asarray(vc_cpu, dtype=vc.dtype)
  if not bool(jnp.all(jnp.isfinite(ew_out)) & jnp.all(jnp.isfinite(vc_out))):
    raise FloatingPointError("davidson: Hermitian eigh returned non-finite values on all backends")
  return ew_out, vc_out


def _ritz(V, HV, count):
  """The `count` lowest Ritz values of H in the space of the orthonormal V, the Ritz vectors X and H X."""
  lam, C = _safe_eigh_davidson(jnp.conj(V).T @ HV)
  return lam[:count], V @ C[:, :count], HV @ C[:, :count]


def _correction(R, lam, h_diag):
  """Residuals R divided by sqrt(1 + max(d - lam, 0)^2), d the diagonal of H: about 1 / (d - lam) for high plane waves,
  and never a small denominator."""
  above = jnp.maximum(h_diag[:, None] - lam[None, :], 0.0)
  return R / jnp.sqrt(1.0 + above * above).astype(R.dtype)


def _new_directions(V, W, drop_tol):
  """Orthonormal basis of the part of span(W) outside span(V), or None. Directions that keep less than drop_tol of the
  norm of their column are left out."""
  outside = lambda Y: Y - V @ (jnp.conj(V).T @ Y)
  size = jnp.linalg.norm(W, axis=0)
  W = outside(W / jnp.where(size > 0.0, size, 1.0).astype(W.dtype))
  s, U = _safe_eigh_davidson(jnp.conj(W).T @ W)
  kept = np.flatnonzero(np.asarray(s) > drop_tol ** 2)
  if kept.size == 0:
    return None
  W = W @ (U[:, kept] / jnp.sqrt(s[kept]).astype(U.dtype))
  return jnp.linalg.qr(outside(outside(W)), mode="reduced")[0]


def block_davidson(h_matvec, X0, h_diag, *, ethr: float = 1e-6, max_iter: int = 50, ndim: int = 2, lock_converged: bool = True,
                   drop_tol: float = 1e-7, resid_tol: float | None = None, empty_ethr: float | None = None, n_occ: int | None = None):
  """The nb lowest eigenpairs of a Hermitian operator from the start vectors X0 (n, nb).

  Davidson's method in block form (E. R. Davidson, J. Comput. Phys. 17, 87 (1975); M. Crouzeix, B. Philippe and
  M. Sadkane, SIAM J. Sci. Comput. 15, 62 (1994)): the search space grows by the preconditioned residuals of the pairs
  that have not converged, and starts again from the current Ritz vectors when it would exceed ndim * nb directions.

  h_matvec: (n, m) -> (n, m) with m <= nb. h_diag (n,): approximate diagonal of the operator.
  A pair has converged when its Ritz value has changed by less than ethr and, if resid_tol is given, the norm of its residual
  is below resid_tol. From pair n_occ on, empty_ethr takes the place of ethr and relaxes resid_tol in the same proportion.
  lock_converged: no new directions for converged pairs.

  Returns the eigenvalues (nb,) in ascending order, orthonormal vectors (n, nb), the number of iterations, the number of
  vectors that h_matvec was applied to, and which pairs have converged (nb,)."""
  X0, h_diag = jnp.asarray(X0), jnp.real(jnp.asarray(h_diag)).reshape(-1)
  if X0.ndim != 2 or h_diag.shape[0] != X0.shape[0]:
    raise ValueError(f"block_davidson: start vectors {X0.shape} and diagonal {h_diag.shape} do not fit")
  n, nb = X0.shape
  change, residual = np.full(nb, float(ethr)), np.full(nb, np.inf if resid_tol is None else float(resid_tol))
  if empty_ethr is not None and n_occ is not None and 0 <= n_occ < nb:
    change[n_occ:] = empty_ethr
    residual[n_occ:] *= max(1.0, empty_ethr / ethr)
  room = min(max(ndim * nb, nb + 1), max(n, nb))

  V = jnp.linalg.qr(X0, mode="reduced")[0]
  HV = h_matvec(V)
  lam, X, HX = _ritz(V, HV, nb)
  steady, converged, applied, iterations = np.zeros(nb, bool), np.zeros(nb, bool), nb, 0
  while True:
    R = HX - X * lam.astype(X.dtype)
    converged = steady & (np.asarray(jnp.linalg.norm(R, axis=0)) < residual)
    if converged.all() or iterations >= max_iter:
      break
    iterations += 1
    left = np.flatnonzero(~converged) if lock_converged else np.arange(nb)
    if V.shape[1] + left.size > room:
      V, HV = X, HX
    W = _new_directions(V, _correction(R[:, left], lam[left], h_diag), drop_tol)
    if W is None:
      break
    V, HV = jnp.concatenate([V, W], axis=1), jnp.concatenate([HV, h_matvec(W)], axis=1)
    applied += W.shape[1]
    old = np.asarray(lam)
    lam, X, HX = _ritz(V, HV, nb)
    steady = np.abs(np.asarray(lam) - old) < change
  return lam, X, iterations, applied, converged


__all__ = [
  "block_davidson",
]
