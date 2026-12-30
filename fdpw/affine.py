"""Affine transformation bijector with clear column-vector semantics.

This module provides an nnx-compatible affine transformation layer
that applies a constant linear map M to coordinates. In column-vector
notation this is y = M @ x. Since the code uses row-vectors with the
last dimension as the coordinate axis, we implement this as
 y_row = x_row @ M.T.
"""

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from jax import Array


class AffineTransform(nnx.Module):
  """Affine transformation with matrix M on column vectors.

  Column-vector semantics: y = M @ x.
  Implemented for row-vectors as y_row = x_row @ M.T.

  Attributes:
      M: Transformation matrix (d x d)
      trainable: Whether M is trainable
  """

  def __init__(self, M: Array | None = None, trainable: bool = False):
    """Initialize affine transformation.

    Args:
        M: Optional transformation matrix (d x d). If None, identity.
        trainable: If True, M is trainable (nnx.Param); else cached (nnx.Variable).
    """
    if M is not None:
      M = jnp.asarray(M)
      if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"M must be square matrix, got shape {M.shape}")

      self.trainable = trainable

      if trainable:
        self.M = nnx.Param(M)
      else:
        self.M = nnx.Variable(jax.lax.stop_gradient(M))
        self.M_inv = nnx.Variable(jax.lax.stop_gradient(jnp.linalg.inv(M)))
        sign, logdet = jnp.linalg.slogdet(M)
        if not isinstance(sign, jax.core.Tracer):
          if sign < 0:
            raise ValueError("M must have positive determinant")
        self.log_abs_det_M = nnx.Variable(jax.lax.stop_gradient(logdet))

      self.has_transform = True
    else:
      self.has_transform = False
      self.trainable = False

  def forward(self, x: Array) -> tuple[Array, Array]:
    """Forward transformation: y = M @ x (column), implemented as x @ M.T (row).

    Args:
        x: Input array (..., d)

    Returns:
        y: Transformed array (..., d)
        log_det: Log determinant of Jacobian (scalar or batch)
    """
    if not self.has_transform:
      batch_shape = x.shape[:-1]
      log_det = jnp.zeros(batch_shape)
      return x, log_det

    M_val = self.M if self.trainable else self.M.value
    y = jnp.einsum("...i,ji->...j", x, M_val)

    batch_shape = x.shape[:-1]
    if self.trainable:
      sign, logdet = jnp.linalg.slogdet(M_val)
      log_det = jnp.full(batch_shape, logdet)
    else:
      log_det = jnp.full(batch_shape, self.log_abs_det_M.value)

    return y, log_det

  def inverse(self, y: Array) -> tuple[Array, Array]:
    """Inverse transformation: x = M^{-1} @ y (column), i.e., y_row @ (M^{-1})^T.

    Args:
        y: Input array (..., d)

    Returns:
        x: Inverse transformed array (..., d)
        log_det: Log determinant of inverse Jacobian (scalar or batch)
    """
    if not self.has_transform:
      batch_shape = y.shape[:-1]
      log_det = jnp.zeros(batch_shape)
      return y, log_det

    batch_shape = y.shape[:-1]

    if self.trainable:
      M_val = self.M
      Minv_T = jnp.linalg.inv(M_val).T
      x = jnp.einsum("...i,ij->...j", y, Minv_T)

      sign, logdet = jnp.linalg.slogdet(M_val)
      log_det = jnp.full(batch_shape, -logdet)
    else:
      x = jnp.einsum("...i,ij->...j", y, self.M_inv.value.T)
      log_det = jnp.full(batch_shape, -self.log_abs_det_M.value)

    return x, log_det

  def forward_and_logdet(self, x: Array) -> tuple[Array, Array]:
    """Forward transformation with log determinant.

    This is the same as forward() since affine transformations
    have constant Jacobian determinant.
    """
    return self.forward(x)

  def inverse_and_logdet(self, y: Array) -> tuple[Array, Array]:
    """Inverse transformation with log determinant.

    This is the same as inverse() since affine transformations
    have constant Jacobian determinant.
    """
    return self.inverse(y)
