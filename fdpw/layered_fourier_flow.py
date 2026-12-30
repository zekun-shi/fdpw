"""A composition of symmetric Fourier coordinate layers (the Fourier map of Gygi and Hamann, stacked).

One layer is xi -> xi + d(xi) with a general band-limited displacement,

    d_j(xi) = 2 Re sum_{n in P} c_{j,n} exp(i n.xi),

restricted to the displacements that commute with the space group: d(u W + tau) = d(u) W with
u = xi / 2 pi. They form a real vector space, and a layer has one coefficient per element of an
orthonormal basis of it, so the number of parameters is the symmetry-reduced one. This is the
same set of maps as SymmetrizedFlow(FourierFlow) at that cutoff, without the group average at
every point. The layered counterpart for gradient maps is fdpw.invpot_flow.LayeredPotentialFlow.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from fdpw.affine import AffineTransform
from fdpw.invpot_flow import LayeredPotentialFlow


def _group_average(N_pos: np.ndarray, ops_W: np.ndarray, ops_tau: np.ndarray) -> np.ndarray:
  """Matrix (6 n, 6 n) of the group average on x = (Re c, Im c), c of shape (3, n) row by row.

  A term c_n exp(2 pi i n.u) of d becomes, in d(u W + tau) W^{-1}, the row c_n exp(2 pi i n.tau)
  W^{-1} at the index m = n W^T. A real displacement has c_{-m} = conj(c_m)."""
  n_pos = len(N_pos)
  index = {tuple(int(v) for v in n): i for i, n in enumerate(N_pos)}
  P = np.zeros((6 * n_pos, 6 * n_pos))
  re = lambda j, i: j * n_pos + i
  im = lambda j, i: 3 * n_pos + j * n_pos + i
  for W, tau in zip(np.asarray(ops_W, float), np.asarray(ops_tau, float)):
    Winv = np.linalg.inv(W) / len(ops_W)
    for i, n in enumerate(N_pos):
      m = tuple(int(v) for v in np.rint(n @ W.T))
      sign = 1.0 if m in index else -1.0
      k = index.get(m, index.get(tuple(-v for v in m)))
      if k is None:
        raise ValueError(f"the Fourier index set is not closed under the space group: {tuple(n)} -> {m}")
      ph = np.exp(2j * np.pi * float(n @ tau))
      for j in range(3):
        for q in range(3):
          w = Winv[j, q]
          P[re(q, k), re(j, i)] += w * ph.real
          P[re(q, k), im(j, i)] -= w * ph.imag
          P[im(q, k), re(j, i)] += sign * w * ph.imag
          P[im(q, k), im(j, i)] += sign * w * ph.real
  return P


def _cartesian(N_n: int, cell_vectors: np.ndarray) -> np.ndarray:
  """Matrix that takes x = (Re c, Im c) to the Cartesian components, d_cart = d A / 2 pi."""
  M = np.asarray(cell_vectors, float).T / (2.0 * np.pi)
  return np.kron(np.eye(2), np.kron(M, np.eye(N_n)))


def equivariant_vector_basis(cell_vectors, ops_W, ops_tau, N_pos) -> np.ndarray:
  """Rows x_s = (Re c, Im c): a basis of the equivariant displacements, orthonormal in Cartesian components."""
  P = _group_average(np.asarray(N_pos), ops_W, ops_tau)
  T = _cartesian(len(N_pos), cell_vectors)
  Q = T @ P @ np.linalg.inv(T)
  if np.abs(Q - Q.T).max() > 1e-10 or np.abs(Q @ Q - Q).max() > 1e-10:
    raise ValueError("the group average is not an orthogonal projector: the operations are not a space group of the cell")
  lam, V = np.linalg.eigh(Q)
  V = V[:, lam > 0.5]
  if V.shape[1] == 0:
    raise ValueError("no equivariant displacement below the cutoff")
  return np.linalg.solve(T, V).T


def displacement_basis(cell_vectors, ops_W, ops_tau, N_pos, *, gradient: bool = False, fixed_sites=None) -> np.ndarray:
  """equivariant_vector_basis, optionally restricted by linear conditions on the displacement.

  gradient: only gradients of a scalar potential, c_n = i a_n G_n in Cartesian components.
  fixed_sites (na, 3), fractional: d = 0 at these points. A symmetric displacement vanishes at
  sites whose site symmetry leaves no invariant vector; a general one does not, and the
  point-nucleus quadrature needs the nuclei to stay in place."""
  X = equivariant_vector_basis(cell_vectors, ops_W, ops_tau, N_pos)
  if not gradient and fixed_sites is None:
    return X
  N = np.asarray(N_pos, float)
  n_pos, T = len(N), _cartesian(len(N), cell_vectors)
  Y = X @ T.T
  c = (Y[:, :3 * n_pos] + 1j * Y[:, 3 * n_pos:]).reshape(-1, 3, n_pos)
  conditions = []
  if gradient:
    G = N @ (2.0 * np.pi * np.linalg.inv(np.asarray(cell_vectors, float)).T)
    e = G / np.linalg.norm(G, axis=1, keepdims=True)
    tangential = c - np.einsum("sjn,nj,ni->sin", c, e, e)
    t = tangential.reshape(len(c), -1)
    conditions += [t.real, t.imag]
  if fixed_sites is not None:
    ph = np.exp(2j * np.pi * (N @ np.asarray(fixed_sites, float).reshape(-1, 3).T))
    conditions.append(2.0 * np.real(np.einsum("sjn,na->sja", c, ph)).reshape(len(c), -1))
  K = np.concatenate(conditions, axis=1)
  U, s, _ = np.linalg.svd(K, full_matrices=True)
  V = U[:, int(np.sum(s > 1e-9)):]
  if V.shape[1] == 0:
    raise ValueError("no displacement satisfies the conditions below the cutoff")
  return V.T @ X


class LayeredFourierFlow(LayeredPotentialFlow):
  """n_layers equivariant Fourier layers followed by the affine cell map.

  The evaluation, chunking and inversion are those of LayeredPotentialFlow; only the layer
  differs. All coefficients zero is the identity, and there the layers have equal gradients:
  start from a trained one-layer map with zero layers appended (from_one_layer)."""

  def __init__(self, cell_vectors, ops_W, ops_tau, N_pos, n_layers: int = 2, trainable: bool = True,
               *, gradient: bool = False, fixed_sites=None):
    A = np.asarray(cell_vectors, dtype=np.float64)
    N = np.asarray(N_pos, dtype=np.int64)
    X = displacement_basis(A, ops_W, ops_tau, N, gradient=gradient, fixed_sites=fixed_sites)
    n_pos = len(N)
    C = (X[:, :3 * n_pos] + 1j * X[:, 3 * n_pos:]).reshape(-1, 3, n_pos)
    self.event_shape, self.event_dim = (3,), 3
    self.base_range = (-jnp.pi, jnp.pi)
    self.enable_periodic_wrapping = False
    self.n_layers, self.n_star, self._n_ops = int(n_layers), int(C.shape[0]), int(len(ops_W))
    self.n_params = self.n_layers * self.n_star
    self.cell_vectors = jnp.asarray(A)
    self.N_pos = nnx.Variable(jnp.asarray(N, dtype=jnp.float64))
    self.C_pos = nnx.Variable(jnp.asarray(C))
    self.G_flow = nnx.Variable(jnp.asarray(N @ (2.0 * np.pi * np.linalg.inv(A).T)))
    self.affine_transform = AffineTransform(self.cell_vectors / (2.0 * jnp.pi), trainable=False)
    c0 = jnp.zeros((self.n_layers, self.n_star), dtype=jnp.float64)
    self.trainable = trainable
    self.coeffs_real = nnx.Param(c0) if trainable else nnx.Variable(c0)

  @classmethod
  def from_one_layer(cls, flow, n_layers: int = 2, position: int = 0, ecut: float | None = None):
    """The map of a trained SymmetrizedFlow(FourierFlow) with n_layers - 1 zero layers.

    ecut (Ha) keeps only the components below a lower coordinate cutoff."""
    base = getattr(flow, "base", None)
    if type(flow).__name__ != "SymmetrizedFlow" or type(base).__name__ != "FourierFlow":
      raise ValueError("from_one_layer needs a SymmetrizedFlow around a FourierFlow")
    if not 0 <= position < n_layers:
      raise ValueError(f"position must be in [0, {n_layers}), got {position}")
    A = np.asarray(flow._A)
    N = np.asarray(base.G_flow.value)
    if np.abs(N - np.rint(N)).max() > 1e-9:
      raise ValueError("the Fourier map does not store integer reciprocal indices")
    N, c = np.rint(N).astype(np.int64), np.asarray(base.coeffs)
    if ecut is not None:
      keep = 0.5 * np.sum((N @ (2.0 * np.pi * np.linalg.inv(A).T)) ** 2, axis=1) <= ecut + 1e-9
      N, c = N[keep], c[:, keep]
    W, tau = np.asarray(flow._W), np.asarray(flow._tau)
    new = cls(A, W, tau, N, n_layers=n_layers)
    x = _group_average(N, W, tau) @ np.concatenate([c.real.ravel(), c.imag.ravel()])
    new.coeffs_real.value = new.coeffs_real.value.at[position].set(jnp.asarray(new._project(x)))
    return new

  @classmethod
  def from_layered_potential(cls, flow, ops_W, ops_tau, ecut: float | None = None):
    """The same map as a trained LayeredPotentialFlow: a gradient is one of the symmetric displacements.

    With d = grad(phi) B and phi = 2 Re sum_n a_n exp(i n.xi) the coefficients are c_n = i a_n n B.
    ecut (Ha) keeps only the components below a lower coordinate cutoff."""
    if type(flow).__name__ != "LayeredPotentialFlow":
      raise ValueError("from_layered_potential needs a LayeredPotentialFlow")
    A = np.asarray(flow.cell_vectors)
    N = np.rint(np.asarray(flow.N_pos.value)).astype(np.int64)
    V, B = np.asarray(flow.V_pos.value), np.asarray(flow.B_raise.value)
    keep = np.ones(len(N), bool)
    if ecut is not None:
      keep = 0.5 * np.sum((N @ (2.0 * np.pi * np.linalg.inv(A).T)) ** 2, axis=1) <= ecut + 1e-9
    new = cls(A, ops_W, ops_tau, N[keep], n_layers=int(flow.n_layers))
    rows = []
    for l in range(new.n_layers):
      c = (1j * (np.asarray(flow.layer_theta(l)) @ V)[:, None] * (N @ B))[keep].T
      rows.append(new._project(np.concatenate([c.real.ravel(), c.imag.ravel()])))
    new.coeffs_real.value = jnp.asarray(np.stack(rows))
    return new

  def _project(self, x: np.ndarray) -> np.ndarray:
    """Coefficients of an equivariant displacement x = (Re c, Im c) in the basis of the layer."""
    T = _cartesian(self.N_pos.value.shape[0], np.asarray(self.cell_vectors))
    C = np.asarray(self.C_pos.value).reshape(self.n_star, -1)
    a = (np.concatenate([C.real, C.imag], axis=1) @ T.T) @ (T @ x)
    if np.abs(a @ np.concatenate([C.real, C.imag], axis=1) - x).max() > 1e-10 * max(1.0, np.abs(x).max()):
      raise ValueError("the displacement does not commute with the space group")
    return a

  def _layer_dist_grad(self, l, xi: Array) -> tuple[Array, Array]:
    """d(xi) and grad_dist[i, k] = d d_i / d xi_k of layer l at one point."""
    N = self.N_pos.value
    c = jnp.einsum("s,sjn->jn", self.layer_theta(l), self.C_pos.value)
    cp = c * jnp.exp(1j * (N @ xi))
    return 2.0 * jnp.real(jnp.sum(cp, axis=1)), -2.0 * jnp.imag(cp @ N)
