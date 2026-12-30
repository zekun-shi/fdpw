"""The closed form of PBE and its derivatives against automatic differentiation."""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from fdpw.xc import pbe_x_energy_density, pbe_xc_energy_density, pbe_xc_with_derivatives


def test_closed_form():
  n, s = np.meshgrid(np.logspace(-12, 4, 161), np.logspace(-3, 3, 61), indexing="ij")
  sigma = (s * n ** (4.0 / 3.0)) ** 2
  e, vjp = jax.vjp(pbe_xc_energy_density, jnp.asarray(n), jnp.asarray(sigma))
  want = (e,) + vjp(jnp.ones_like(e))
  got = pbe_xc_with_derivatives(jnp.asarray(n), jnp.asarray(sigma))
  for a, b in zip(got[:2], want[:2]):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)
  part = np.abs(np.asarray(jax.vjp(pbe_x_energy_density, jnp.asarray(n), jnp.asarray(sigma))[1](jnp.ones_like(e))[1]))
  assert np.all(np.abs(np.asarray(got[2]) - np.asarray(want[2])) <= 1e-11 * part)
  h = 1e-5
  f = lambda n, s: np.asarray(pbe_xc_energy_density(jnp.asarray(n), jnp.asarray(s)))
  i = (n > 1e-4) & (n < 1e3) & (s < 10)
  np.testing.assert_allclose(np.asarray(want[1])[i], ((f(n * (1 + h), sigma) - f(n * (1 - h), sigma)) / (2 * h * n))[i], rtol=1e-6)


def test_no_density():
  for n in (0.0, -1e-9):
    for f in pbe_xc_with_derivatives(jnp.array([n]), jnp.array([1e-8])):
      assert float(f[0]) == 0.0
  assert all(np.isfinite(np.asarray(f)).all() for f in pbe_xc_with_derivatives(jnp.array([1e-30, 1e-20]), jnp.array([1e-20, 0.0])))
