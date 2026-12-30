"""Block LOBPCG (lightweight, JAX-friendly).

Provides two variants selected by ``method``:
- ``"lobpcg3"`` (default): true 3-block orthogonalized LOBPCG ``S = [X, W, P]``
  (Hetmaniuk-Lehoucq / Duersch-Shao-Yang-Gu ortho-LOBPCG) with cached ``AX``
  and ``AP`` (one operator application ``A(W)`` per step instead of three),
  two-pass CGS + SVQB orthonormalization, and explicit Gram-matrix conditioning,
  cumulative error-amplification, and Rayleigh-Ritz Hermiticity guards that drop
  ``P`` for that step whenever the basis becomes ill-conditioned or cached
  ``AP`` drifts.
- ``"bpsd2"``: 2-block preconditioned steepest descent ``S = [X, W]``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _flatten_last_axis(X: jnp.ndarray) -> tuple[jnp.ndarray, tuple[int, ...]]:
  k = X.shape[-1]
  leading = X.shape[:-1]
  N = 1
  for s in leading:
    N *= int(s)
  return jnp.reshape(X, (N, k)), leading


def _unflatten_last_axis(X2d: jnp.ndarray, leading_shape: tuple[int, ...]) -> jnp.ndarray:
  return jnp.reshape(X2d, leading_shape + (X2d.shape[-1],))


def _orthonormalize(X2d: jnp.ndarray) -> jnp.ndarray:
  Q, _ = jnp.linalg.qr(X2d, mode="reduced")
  return Q


def _proj_orth(P: jnp.ndarray, X: jnp.ndarray) -> jnp.ndarray:
  return P - X @ (jnp.conj(X).T @ P)


def _primary_eigh(H: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Primary Hermitian eigensolver (default JAX lowering), returning plain tuple."""
  evals, evecs = jnp.linalg.eigh(H)
  return evals, evecs


def _eigh_jacobi_gpu(H: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """GPU Jacobi (cuSOLVER syevj) Hermitian eigensolver, returning (evals, evecs)."""
  evecs, evals = jax.lax.linalg.eigh(
    H,
    lower=True,
    symmetrize_input=True,
    sort_eigenvalues=True,
    implementation=jax.lax.linalg.EighImplementation.JACOBI,
  )
  return evals, evecs


def _eigh_fallback_cpu(H: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """CPU fallback Hermitian eigensolver (used when primary eigh returns non-finite)."""
  evals, evecs = jnp.linalg.eigh(H)
  return evals, evecs


def _safe_eigh(H: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Hermitian eigh with GPU Jacobi (syevj) fallback when cuSOLVER syevd returns NaN.

  JAX's cusolver_syevd_ffi dispatches n <= 32 to Jacobi (syevj) and n > 32 to
  divide-and-conquer (syevd), replacing (v, w) with all-NaN whenever devinfo != 0.
  On some GPUs syevd sporadically returns devinfo != 0 for n > 32 (~1 in
  2e4-1e5 calls). For n <= 32 this calls jnp.linalg.eigh directly; for n > 32 it
  retries finite inputs on non-finite output with EighImplementation.JACOBI on GPU
  (or LAPACK fallback on CPU), adding zero overhead and keeping bit-identical
  outputs (0.000e+00 diff, direct and vmapped) on healthy calls. Uses
  jax.lax.platform_dependent so CPU lowering never touches EighImplementation.JACOBI.
  """
  if int(H.shape[-1]) <= 32:
    return _primary_eigh(H)

  def _guarded(mat: jnp.ndarray, fallback_fn) -> tuple[jnp.ndarray, jnp.ndarray]:
    evals, evecs = _primary_eigh(mat)
    ok = jnp.all(jnp.isfinite(evals)) & jnp.all(jnp.isfinite(evecs))
    retry = (~ok) & jnp.all(jnp.isfinite(mat))
    return jax.lax.cond(
      retry,
      fallback_fn,
      lambda _: (evals, evecs),
      mat,
    )

  return jax.lax.platform_dependent(
    H,
    cuda=lambda m: _guarded(m, _eigh_jacobi_gpu),
    rocm=lambda m: _guarded(m, _eigh_jacobi_gpu),
    default=lambda m: _guarded(m, _eigh_fallback_cpu),
  )


def _safe_eigvalsh(H: jnp.ndarray) -> jnp.ndarray:
  """Hermitian eigenvalues using _safe_eigh (same cost on GPU, Jacobi-guarded)."""
  evals, _ = _safe_eigh(H)
  return evals


def _rayleigh_ritz(Ax: jnp.ndarray, S: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  AS = Ax
  H = jnp.conj(S).T @ AS
  H = 0.5 * (H + jnp.conj(H).T)
  evals, evecs = _safe_eigh(H)
  return evals, evecs


def _lobpcg_body_bpsd2(A_apply, M_apply, leading, k):
  """2-block preconditioned steepest-descent body (S = [X, W])."""

  def body(X):
    AX = _flatten_last_axis(A_apply(_unflatten_last_axis(X, leading)))[0]
    lam, _ = _rayleigh_ritz(AX, X)
    R = AX - X * lam[jnp.newaxis, :]
    P = R if M_apply is None else _flatten_last_axis(M_apply(_unflatten_last_axis(R, leading)))[0]
    P = _proj_orth(P, X)
    S = jnp.concatenate([X, _orthonormalize(P)], axis=1)
    AS = _flatten_last_axis(A_apply(_unflatten_last_axis(S, leading)))[0]
    lam2, Y = _rayleigh_ritz(AS, S)
    X_new = _orthonormalize(S @ Y[:, :k])
    return X_new, lam2[:k], R

  return body


def _sym_orthonormalize_pair(X: jnp.ndarray, AX: jnp.ndarray, eps: float):
  """Symmetric Lowdin re-orthonormalization of X, applying the same k x k
  factor to AX so AX == A(X) is preserved with zero extra matvecs."""
  G = jnp.conj(X).T @ X
  G = 0.5 * (G + jnp.conj(G).T)
  ex, Ux = _safe_eigh(G)
  floor = jnp.maximum(jnp.array(100.0 * eps, dtype=ex.dtype), 1e-30)
  inv_sqrt = 1.0 / jnp.sqrt(jnp.maximum(ex, floor))
  Tx = (Ux * inv_sqrt[jnp.newaxis, :]) @ jnp.conj(Ux).T
  return X @ Tx, AX @ Tx


def _orth_w_against_x(W_raw: jnp.ndarray, X: jnp.ndarray, eps: float):
  """Orthonormalize preconditioned residual block W_raw against orthonormal X
  using 2-pass CGS + 2-pass SVQB. Inactive (converged / dependent) columns are
  zeroed out and flagged False in ``w_mask``."""
  rdtype = W_raw.real.dtype
  w_drop_tol = max(1e-12, 1e2 * eps)
  col_abs_min = 1e-30 if eps < 1e-10 else 1e-18
  col_rel_min = max(1e-13, 1e2 * eps)

  W = W_raw - X @ (jnp.conj(X).T @ W_raw)
  W = W - X @ (jnp.conj(X).T @ W)

  w_nrm = jnp.linalg.norm(W, axis=0)
  w_raw_nrm = jnp.linalg.norm(W_raw, axis=0)
  w_col_ok = w_nrm > jnp.maximum(col_abs_min, col_rel_min * w_raw_nrm)
  safe_nrm = jnp.where(w_col_ok, w_nrm, 1.0)
  W_s = jnp.where(w_col_ok[jnp.newaxis, :], W / safe_nrm[jnp.newaxis, :], 0.0)

  G1 = jnp.conj(W_s).T @ W_s
  G1 = 0.5 * (G1 + jnp.conj(G1).T)
  e1, U1 = _safe_eigh(G1)
  e1_max = jnp.maximum(jnp.max(e1), jnp.array(1e-30, dtype=rdtype))
  keep1 = jnp.any(w_col_ok) & (e1 > jnp.maximum(w_drop_tol, w_drop_tol * e1_max))
  inv1 = jnp.where(keep1, 1.0 / jnp.sqrt(jnp.maximum(e1, 1e-30)), 0.0)
  W1 = W_s @ (U1 * inv1[jnp.newaxis, :])

  W1 = W1 - X @ (jnp.conj(X).T @ W1)
  W1 = jnp.where(keep1[jnp.newaxis, :], W1, 0.0)
  G2 = jnp.conj(W1).T @ W1
  G2 = 0.5 * (G2 + jnp.conj(G2).T)
  e2, U2 = _safe_eigh(G2)
  e2_max = jnp.maximum(jnp.max(e2), jnp.array(1e-30, dtype=rdtype))
  w_mask = jnp.any(keep1) & (e2 > jnp.maximum(w_drop_tol, w_drop_tol * e2_max))
  inv2 = jnp.where(w_mask, 1.0 / jnp.sqrt(jnp.maximum(e2, 1e-30)), 0.0)
  W_orth = W1 @ (U2 * inv2[jnp.newaxis, :])
  W_orth = jnp.where(w_mask[jnp.newaxis, :], W_orth, 0.0)
  return W_orth, w_mask


def _orth_p_against_u2(
  P: jnp.ndarray,
  AP: jnp.ndarray,
  has_P: jnp.ndarray,
  X: jnp.ndarray,
  AX: jnp.ndarray,
  W_orth: jnp.ndarray,
  AW: jnp.ndarray,
  w_mask: jnp.ndarray,
  eps: float,
  p_amp: jnp.ndarray | None = None,
):
  """Orthonormalize cached search-direction block (P, AP) against orthonormal
  U2 = [X, W_orth], updating AP identically so AP_orth == A(P_orth) with zero
  extra matvecs.

  Guards against ill-conditioning and cached-AP drift:
  1. Drops any column of P that loses >99% norm on projection against U2.
  2. Filters small eigenvalues of G_P = P_s^H P_s via SVQB with a strict
     condition cap (cond <= 1e4 in f64, <= 840 in f32).
  3. Tracks cumulative error amplification ``p_amp`` across steps; if it
     exceeds ``max_amp``, drops P so AP never accumulates exponential drift.
  4. Checks the full subspace Gram matrix G_S of [X, W_orth, P_orth] on active
     columns; if orthogonality degrades or cond(G_S) is bad, drops P for this step.
  """
  k = X.shape[-1]
  rdtype = X.real.dtype
  if p_amp is None:
    p_amp = jnp.array(1.0, dtype=rdtype)

  p_nrm_min = max(1e-2, 1e2 * (eps ** 0.5))
  p_cond_max = min(1e4, max(100.0, 1e-4 / max(eps, 1e-30)))
  p_eval_min = max(1e-4, 1e4 * eps)
  max_amp = min(1e5, max(20.0, 5e-6 / max(eps, 1e-30)))
  gram_orth_tol = max(1e-7, 1e3 * eps)
  gram_cond_max = min(1e4, max(100.0, 1e-3 / max(eps, 1e-30)))

  U2 = jnp.concatenate([X, W_orth], axis=1)
  AU2 = jnp.concatenate([AX, AW], axis=1)

  C1 = jnp.conj(U2).T @ P
  P1 = P - U2 @ C1
  AP1 = AP - AU2 @ C1
  C2 = jnp.conj(U2).T @ P1
  P2 = P1 - U2 @ C2
  AP2 = AP1 - AU2 @ C2

  p_nrm = jnp.linalg.norm(P2, axis=0)
  p_col_ok = has_P & (p_nrm > p_nrm_min)
  safe_pn = jnp.where(p_col_ok, p_nrm, 1.0)
  inv_pn = jnp.where(p_col_ok, 1.0 / safe_pn, 0.0)
  P_s = P2 * inv_pn[jnp.newaxis, :]
  AP_s = AP2 * inv_pn[jnp.newaxis, :]
  col_amp = jnp.max(jnp.where(p_col_ok, 1.0 / safe_pn, jnp.array(1.0, dtype=rdtype)))

  G_P = jnp.conj(P_s).T @ P_s
  G_P = 0.5 * (G_P + jnp.conj(G_P).T)
  ep, Up = _safe_eigh(G_P)
  ep_max = jnp.maximum(jnp.max(ep), jnp.array(1e-30, dtype=rdtype))
  p_keep = has_P & jnp.any(p_col_ok) & (ep > jnp.maximum(p_eval_min, ep_max / p_cond_max))
  safe_ep = jnp.where(p_keep, ep, 1.0)
  inv_sp = jnp.where(p_keep, 1.0 / jnp.sqrt(safe_ep), 0.0)
  svqb_amp = jnp.max(jnp.where(p_keep, 1.0 / jnp.sqrt(safe_ep), jnp.array(1.0, dtype=rdtype)))
  T_P = Up * inv_sp[jnp.newaxis, :]
  P_orth = P_s @ T_P
  AP_orth = AP_s @ T_P

  C3 = jnp.conj(U2).T @ P_orth
  P_orth = P_orth - U2 @ C3
  AP_orth = AP_orth - AU2 @ C3
  P_orth = jnp.where(p_keep[jnp.newaxis, :], P_orth, 0.0)
  AP_orth = jnp.where(p_keep[jnp.newaxis, :], AP_orth, 0.0)

  S_try = jnp.concatenate([X, W_orth, P_orth], axis=1)
  mask_try = jnp.concatenate([jnp.ones((k,), dtype=bool), w_mask, p_keep])
  G_S = jnp.conj(S_try).T @ S_try
  G_S = 0.5 * (G_S + jnp.conj(G_S).T)
  orth_err = jnp.max(jnp.abs(G_S - jnp.diag(mask_try.astype(rdtype))))
  m2 = mask_try[:, jnp.newaxis] & mask_try[jnp.newaxis, :]
  G_S_chk = jnp.where(m2, G_S, 0.0) + jnp.diag(jnp.where(mask_try, 0.0, 1.0))
  eg_s = _safe_eigvalsh(G_S_chk)
  cond_s = jnp.max(eg_s) / jnp.maximum(jnp.min(eg_s), jnp.array(1e-30, dtype=rdtype))
  p_finite = jnp.all(jnp.isfinite(P_orth)) & jnp.all(jnp.isfinite(AP_orth))

  p_amp_new = p_amp * col_amp * svqb_amp
  drop_P = (
    (~has_P)
    | (~jnp.any(p_keep))
    | (~p_finite)
    | (~jnp.isfinite(orth_err))
    | (orth_err > gram_orth_tol)
    | (~jnp.isfinite(cond_s))
    | (cond_s > gram_cond_max)
    | (p_amp_new > max_amp)
  )
  p_mask = jnp.where(drop_P, jnp.zeros((k,), dtype=bool), p_keep)
  P_orth = jnp.where(drop_P, 0.0, P_orth)
  AP_orth = jnp.where(drop_P, 0.0, AP_orth)
  p_amp_out = jnp.where(drop_P, jnp.array(1.0, dtype=rdtype), p_amp_new)
  return P_orth, AP_orth, p_mask, drop_P, p_amp_out


def _make_lobpcg3_ops(
  A_apply, M_apply, leading, k, dtype, refresh_every: int = 16, eager: bool = False
):
  """Build init and single-step functions for 3-block ortho-LOBPCG."""
  rdtype = jnp.zeros((), dtype=dtype).real.dtype
  eps = float(jnp.finfo(rdtype).eps)
  herm_tol = max(1e-7, 1e3 * eps)

  def A_2d(V2d):
    return _flatten_last_axis(A_apply(_unflatten_last_axis(V2d, leading)))[0]

  def _ritz_align(X, AX):
    H0 = jnp.conj(X).T @ AX
    H0 = 0.5 * (H0 + jnp.conj(H0).T)
    lam0, U0 = _safe_eigh(H0)
    return X @ U0, AX @ U0, lam0

  def init(X2d):
    X = _orthonormalize(X2d)
    AX = A_2d(X)
    X, AX, lam0 = _ritz_align(X, AX)
    P = jnp.zeros_like(X)
    AP = jnp.zeros_like(X)
    has_P = jnp.array(False)
    p_amp = jnp.array(1.0, dtype=rdtype)
    return (X, AX, P, AP, has_P, p_amp, lam0)

  def _refresh_ax(args):
    X, _AX, _lam = args
    X_o = _orthonormalize(X)
    AX_o = A_2d(X_o)
    return _ritz_align(X_o, AX_o)

  def step(carry, step_idx):
    X, AX, P, AP, has_P, p_amp, lam = carry
    if refresh_every > 0:
      if eager:
        if int(step_idx) > 0 and (int(step_idx) % refresh_every) == 0:
          X, AX, lam = _refresh_ax((X, AX, lam))
      else:
        do_refresh = (step_idx > 0) & ((step_idx % refresh_every) == 0)
        X, AX, lam = jax.lax.cond(do_refresh, _refresh_ax, lambda a: a, (X, AX, lam))

    lam = jnp.real(jnp.sum(jnp.conj(X) * AX, axis=0))
    R = AX - X * lam[jnp.newaxis, :]

    W_raw = R if M_apply is None else _flatten_last_axis(M_apply(_unflatten_last_axis(R, leading)))[0]
    W_orth, w_mask = _orth_w_against_x(W_raw, X, eps)
    AW = A_2d(W_orth)
    AW = jnp.where(w_mask[jnp.newaxis, :], AW, 0.0)

    P_orth, AP_orth, p_mask, drop_P_gram, p_amp_try = _orth_p_against_u2(
      P, AP, has_P, X, AX, W_orth, AW, w_mask, eps, p_amp=p_amp
    )

    S_try = jnp.concatenate([X, W_orth, P_orth], axis=1)
    AS_try = jnp.concatenate([AX, AW, AP_orth], axis=1)
    mask_try = jnp.concatenate([jnp.ones((k,), dtype=bool), w_mask, p_mask])
    m2_try = mask_try[:, jnp.newaxis] & mask_try[jnp.newaxis, :]
    H_raw = jnp.where(m2_try, jnp.conj(S_try).T @ AS_try, 0.0)
    h_norm_try = jnp.maximum(jnp.linalg.norm(H_raw), jnp.array(1.0, dtype=rdtype))
    herm_err = jnp.max(jnp.abs(H_raw - jnp.conj(H_raw).T))
    drop_P_herm = jnp.any(p_mask) & ((~jnp.isfinite(herm_err)) | (herm_err > herm_tol * h_norm_try))

    drop_P = drop_P_gram | drop_P_herm
    p_mask = jnp.where(drop_P, jnp.zeros((k,), dtype=bool), p_mask)
    P_orth = jnp.where(drop_P, 0.0, P_orth)
    AP_orth = jnp.where(drop_P, 0.0, AP_orth)
    p_amp_used = jnp.where(drop_P, jnp.array(1.0, dtype=rdtype), p_amp_try)

    mask_full = jnp.concatenate([jnp.ones((k,), dtype=bool), w_mask, p_mask])
    m2 = mask_full[:, jnp.newaxis] & mask_full[jnp.newaxis, :]
    H_sub = jnp.where(m2, H_raw, 0.0)
    H_sub = 0.5 * (H_sub + jnp.conj(H_sub).T)
    h_norm = jnp.linalg.norm(H_sub)
    big_shift = 2.0 * h_norm + jnp.array(10.0, dtype=rdtype)
    H_eff = H_sub + jnp.diag(jnp.where(mask_full, 0.0, big_shift))
    evals, Y_all = _safe_eigh(H_eff)

    lam_new = evals[:k]
    Y = jnp.where(mask_full[:, jnp.newaxis], Y_all[:, :k], 0.0)
    Y_X = Y[:k]
    Y_W = Y[k : 2 * k]
    Y_P = Y[2 * k :]

    P_raw = W_orth @ Y_W + P_orth @ Y_P
    AP_raw = AW @ Y_W + AP_orth @ Y_P
    X_next = X @ Y_X + P_raw
    AX_next = AX @ Y_X + AP_raw

    X_next, AX_next = _sym_orthonormalize_pair(X_next, AX_next, eps)

    pr_nrm = jnp.linalg.norm(P_raw, axis=0)
    p_valid = pr_nrm > (1e-30 if eps < 1e-10 else 1e-18)
    safe_pr = jnp.where(p_valid, pr_nrm, 1.0)
    inv_pr = jnp.where(p_valid, 1.0 / safe_pr, 0.0)
    P_next = P_raw * inv_pr[jnp.newaxis, :]
    AP_next = AP_raw * inv_pr[jnp.newaxis, :]
    has_P_next = jnp.any(p_valid)
    p_amp_next = jnp.where(has_P_next, p_amp_used, jnp.array(1.0, dtype=rdtype))

    gain = jnp.real(jnp.sum(jnp.conj(R) * W_raw, axis=0))
    return (X_next, AX_next, P_next, AP_next, has_P_next, p_amp_next, lam_new), lam_new, R, gain

  return init, step


def lobpcg(
  A_apply,
  X0: jnp.ndarray,
  *,
  M_apply=None,
  max_iter: int = 50,
  tol: float = 1e-6,
  method: str = "lobpcg3",
  refresh_every: int = 16,
):
  """Block LOBPCG for the ``k`` smallest eigenpairs (jit-friendly).

  Uses ``jax.lax.scan`` over ``max_iter`` body steps. The provided
  ``A_apply`` must be jit-traceable; for non-traceable matvecs (e.g.
  finite-difference HVPs that invoke an SCF gradient as a host
  callable), use ``lobpcg_eager`` instead.

  Args:
    A_apply: matvec callable, A·X for X of shape ``leading + (k,)``.
    X0: initial block of shape ``leading + (k,)``.
    M_apply: optional preconditioner matvec.
    max_iter: scan length. Constant across runs because lax.scan is
      static-length.
    tol: kept for API compatibility; lax.scan can't early-exit.
    method: ``"lobpcg3"`` (default, 3-block [X, W, P] with cached AX/AP and
      Gram/Hermiticity guards) or ``"bpsd2"`` (2-block [X, W]).
    refresh_every: for ``"lobpcg3"``, recompute AX = A(X) every N iterations
      (0 disables); default 16 costs zero extra matvecs during normal 8-step
      SCF cycles while preventing floating-point drift on long solves.
  """
  del tol
  if method not in ("lobpcg3", "bpsd2"):
    raise ValueError(f"lobpcg: method must be 'lobpcg3' or 'bpsd2', got {method!r}")
  X2d, leading = _flatten_last_axis(X0)
  k = X2d.shape[-1]
  use_bpsd2 = (method == "bpsd2") or (float(jnp.finfo(X2d.real.dtype).eps) > 1e-10)

  if use_bpsd2:
    X2d = _orthonormalize(X2d)
    body = _lobpcg_body_bpsd2(A_apply, M_apply, leading, k)

    def body_fun(carry, _):
      X_new, lam2, _R = body(carry)
      return X_new, lam2

    Xf, eigs = jax.lax.scan(body_fun, X2d, xs=None, length=max_iter)
    lam = eigs[-1]
    return lam, _unflatten_last_axis(Xf, leading)

  init_fn, step_fn = _make_lobpcg3_ops(
    A_apply, M_apply, leading, k, X2d.dtype, refresh_every=int(refresh_every), eager=False
  )
  carry0 = init_fn(X2d)
  if int(max_iter) <= 0:
    return carry0[6], _unflatten_last_axis(carry0[0], leading)

  def scan_body(carry, step_idx):
    next_carry, lam_new, _R, _gain = step_fn(carry, step_idx)
    return next_carry, lam_new

  carry_f, eigs = jax.lax.scan(scan_body, carry0, xs=jnp.arange(int(max_iter)))
  Xf = carry_f[0]
  lam = eigs[-1]
  return lam, _unflatten_last_axis(Xf, leading)


def lobpcg_adaptive(
  A_apply,
  X0: jnp.ndarray,
  *,
  M_apply,
  max_iter: int,
  rtol: float,
  weights: jnp.ndarray,
  min_iter: int = 2,
  refresh_every: int = 16,
):
  """lobpcg (3-block) that stops when the block has gained enough: (lam, X, iterations).

  The measure is sum_n weights_n Re <R_n, M R_n>, about the energy the block still has to gain;
  the loop ends when it falls below rtol times its value at X0, after at most max_iter steps.
  Columns of weight 0 (empty bands) do not count.
  """
  X2d, leading = _flatten_last_axis(X0)
  if float(jnp.finfo(X2d.real.dtype).eps) > 1e-10:
    raise ValueError("lobpcg_adaptive needs double precision")
  init_fn, step_fn = _make_lobpcg3_ops(
    A_apply, M_apply, leading, X2d.shape[-1], X2d.dtype, refresh_every=int(refresh_every), eager=False)

  def cond(s):
    i, _, _, g0, g = s
    return (i < max_iter) & ((i < min_iter) | (g > rtol * g0))

  def body(s):
    i, carry, _, g0, _ = s
    carry, lam, _, gain = step_fn(carry, i)
    g = jnp.sum(weights * gain)
    return i + 1, carry, lam, jnp.where(i == 0, g, g0), g

  carry0 = init_fn(X2d)
  z = jnp.zeros((), dtype=X2d.real.dtype)
  n, carry, lam, _, _ = jax.lax.while_loop(cond, body, (jnp.array(0), carry0, carry0[6], z, z))
  return lam, _unflatten_last_axis(carry[0], leading), n


def make_diag_precond(diag: jnp.ndarray):
  def apply(R):
    R2d, leading = _flatten_last_axis(R)
    d = jnp.reshape(diag, (-1, 1))
    Z2d = R2d / (d + 1e-12)
    return _unflatten_last_axis(Z2d, leading)

  return apply
