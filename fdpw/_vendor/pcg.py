"""General Preconditioned Conjugate Gradient (PCG) solver.

This module provides a backend-agnostic PCG implementation operating on a
user-supplied mat-vec function `A(x)` and an optional preconditioner `M_inv(r)`.
Projection onto a constraint subspace (e.g., zero-mean) can be injected via the
`project` callable.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from jaxtyping import Array


def _inner_product(x: Array, y: Array) -> Array:
  return jnp.vdot(x, y).real


@dataclass(frozen=True)
class PCGInfo:
  """Convergence information for PCG solve."""

  V_iters: int
  V_res: float
  V_rel_res: float
  V_converged: bool


@partial(
  jax.jit,
  static_argnums=(0,),
  static_argnames=(
    "M_inv", "project", "inner_product", "n_iter", "maxiter", "tol", "project_precond",
  ),
)
def pcg_solve(
  A,
  b: Array,
  *,
  M_inv=None,
  x0: Array | None = None,
  tol: float = 1e-8,
  maxiter: int = 200,
  n_iter: int | None = None,
  project=None,
  inner_product=_inner_product,
  project_precond: bool = False,
  tol_now: Array | None = None,
):
  """Solve A x = b using (preconditioned) CG with optional projection.

  Args:
    A: Callable mat-vec: A(x) -> y
    b: Right-hand side
    M_inv: Optional preconditioner action: z = M^{-1} r
    x0: Optional initial guess
    tol: Relative residual tolerance
    maxiter: Maximum iterations
    n_iter: Fixed iteration count (ignore tol) if provided
    project: Optional projection callable applied to vectors in the Krylov loop
    inner_product: Inner product callable for residual norms
    project_precond: If True, project the preconditioned residual z = M r as well, so
      every search direction stays in the constraint subspace. Without it, a z that
      leaves the subspace (e.g. the non-Hermitian Nyquist planes of a spectral
      preconditioner on a non-orthogonal metric) is cut when x is projected but kept in
      the recursive residual update, and the recursive residual stops tracking the
      true one: the loop can exit at tol while b - A x is orders of magnitude larger.
      The projected operator P A P with preconditioner P M P is symmetric in the real
      inner product, so CG applies unchanged. Default False.
    tol_now: A traced relative tolerance that replaces the static `tol` (a tolerance that
      follows an outer iteration without a new compilation). None = `tol`.
  """
  tol = tol if tol_now is None else tol_now
  proj = (lambda x: x) if project is None else project
  M_raw = (lambda r: r) if M_inv is None else M_inv
  if project_precond and project is not None:

    def M(r):
      return proj(M_raw(r))
  else:
    M = M_raw

  b = proj(b)
  b_norm = jnp.sqrt(inner_product(b, b)) + 1e-40

  x = proj(M(b)) if x0 is None else proj(x0)

  r = proj(b - A(x))
  z = M(r)
  p = z
  rz_old = inner_product(r, z)

  state = (x, r, p, z, rz_old, jnp.array(0), jnp.sqrt(inner_product(r, r)))

  def cond_fun(st):
    _, _, _, _, _, it, res_norm = st
    return jnp.logical_and(res_norm >= tol * b_norm, it < maxiter)

  def body_fun(st):
    x, r, p, z, rz_old, it, _ = st
    Ap = A(p)
    pAp = inner_product(p, Ap) + 1e-40
    alpha = rz_old / pAp
    x_new = proj(x + alpha * p)
    r_new = proj(r - alpha * Ap)
    z_new = M(r_new)
    rz_new = inner_product(r_new, z_new)
    beta = rz_new / (rz_old + 1e-40)
    p_new = z_new + beta * p
    res_norm = jnp.sqrt(inner_product(r_new, r_new))
    return (x_new, r_new, p_new, z_new, rz_new, it + 1, res_norm)

  if n_iter is not None:

    def fori_body(_, st):
      return body_fun(st)

    x_final, r_final, p_final, z_final, rz_final, it_final, res_norm_final = jax.lax.fori_loop(
      0, int(n_iter), fori_body, state
    )
  else:
    x_final, r_final, p_final, z_final, rz_final, it_final, res_norm_final = jax.lax.while_loop(
      cond_fun, body_fun, state
    )

  info = PCGInfo(
    V_iters=it_final,
    V_res=res_norm_final,
    V_rel_res=res_norm_final / b_norm,
    V_converged=res_norm_final < tol * b_norm,
  )
  return x_final, info


def _pcginfo_flatten(info: "PCGInfo"):
  return (info.V_iters, info.V_res, info.V_rel_res, info.V_converged), None


def _pcginfo_unflatten(aux, children):
  it, rn, rr, conv = children
  return PCGInfo(V_iters=it, V_res=rn, V_rel_res=rr, V_converged=conv)


jax.tree_util.register_pytree_node(
  PCGInfo, _pcginfo_flatten, _pcginfo_unflatten
)
