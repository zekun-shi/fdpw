# Copyright 2025 Garena Online Private Limited
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified for FDPW.
"""Occupation module for FDPW ground state calculations.

Provides differentiable occupation number optimization for metallic systems.
Based on jrystal implementation.

Methods:
- `simplex-projector`: Differentiable projection onto capped simplex (recommended for metals)
- `gamma`: Fixed Gamma-point occupations (for insulators)
- `uniform`: Fixed uniform occupations across k-points
"""

from typing import Optional

import jax
import jax.numpy as jnp
from jax.lax import stop_gradient
from jaxtyping import Array, Float


def gamma(
    num_k: int,
    num_electrons: int,
    spin: int = 0,
    num_bands: Optional[int] = None,
    spin_restricted: bool = True,
) -> Float[Array, "spin kpt band"]:
    """Calculate occupation numbers for Gamma point sampling.

    For the Gamma point, occupation is 1 for occupied bands and 0 for unoccupied.
    All other k-points have zero occupation.

    Args:
        num_k: Number of k-points.
        num_electrons: Number of electrons.
        spin: Number of unpaired electrons. Defaults to 0.
        num_bands: Number of bands. If None, equals num_electrons.
        spin_restricted: If True, returns shape (1, k, n). If False, (2, k, n).

    Returns:
        Occupation array with sum equal to num_electrons.
    """
    num_bands = num_electrons if num_bands is None else num_bands
    occ = jnp.zeros([2, num_k, num_bands])
    occ = occ.at[0, 0, : (num_electrons + spin) // 2].set(1)
    occ = occ.at[1, 0, : (num_electrons - spin) // 2].set(1)

    if spin_restricted:
        return jnp.sum(occ, axis=0, keepdims=True)
    return occ


def uniform(
    num_k: int,
    num_electrons: int,
    spin: int = 0,
    num_bands: Optional[int] = None,
    spin_restricted: bool = True,
) -> Float[Array, "spin kpt band"]:
    """Calculate uniform occupation numbers across k-points.

    Electrons are distributed uniformly: occupation is 1/k for occupied bands.

    Args:
        num_k: Number of k-points.
        num_electrons: Number of electrons.
        spin: Number of unpaired electrons. Defaults to 0.
        num_bands: Number of bands. If None, equals num_electrons.
        spin_restricted: If True, returns shape (1, k, n). If False, (2, k, n).

    Returns:
        Occupation array with sum equal to num_electrons.
    """
    num_bands = num_electrons if num_bands is None else num_bands
    occ = jnp.zeros([2, num_k, num_bands])
    occ = occ.at[0, :, : (num_electrons + spin) // 2].set(1 / num_k)
    occ = occ.at[1, :, : (num_electrons - spin) // 2].set(1 / num_k)

    if spin_restricted:
        return jnp.sum(occ, axis=0, keepdims=True)
    return occ


def simplex_projector_init(
    num_bands: int,
    num_kpts: int,
) -> dict:
    """Initialize parameters for simplex projector occupation.

    Args:
        num_bands: Number of bands.
        num_kpts: Number of k-points.

    Returns:
        Dictionary with 'param_up' and 'param_down' arrays.
    """
    n = num_bands * num_kpts
    params_up = (jnp.arange(n) - n // 2) * 0.1
    params_up = params_up.reshape([num_kpts, num_bands])

    params_down = (jnp.arange(n) - n // 2) * 0.1
    params_down = params_down.reshape([num_kpts, num_bands])

    return {"param_up": params_up, "param_down": params_down}


def _proj(x: jnp.ndarray, target_sum: float) -> jnp.ndarray:
    """Project onto capped simplex: sum(x)=target_sum, 0<=x<=1.

    Uses sorting-based algorithm for exact projection onto the constraint set.
    This is differentiable via implicit differentiation.

    Args:
        x: 1-D array of values (should be in [0,1] after sigmoid).
        target_sum: Target sum of the output array.

    Returns:
        Projected array satisfying constraints.
    """
    n = x.shape[0]

    def pushdown(x):
        """Push down when sum(x) > target_sum."""
        x_sorted = jnp.sort(x)
        x_sum = jnp.sum(x)
        x_cumsum = jnp.cumsum(x_sorted)
        _rho = (x_sum - target_sum - x_cumsum) / (n - jnp.arange(n) - 1)
        k = jnp.argmax(x_sorted > _rho)
        _lambda = jax.lax.select(
            k == 0,
            (x_sum - target_sum) / n,
            (x_sum - target_sum - x_cumsum.at[k - 1].get()) / (n - k),
        )
        return jnp.maximum(x - _lambda, 0.0)

    def pushup(x):
        """Push up when sum(x) < target_sum."""
        x_sorted = jnp.sort(x)
        x_sum = jnp.sum(x)
        x_sorted = x_sorted.at[::-1].get()
        x_cumsum = jnp.cumsum(x_sorted)
        _rho = (x_sum - target_sum + (jnp.arange(n) + 1 - x_cumsum)) / (
            n - jnp.arange(n) - 1
        )
        k = jnp.argmax(x_sorted - _rho < 1.0)
        _lambda = jax.lax.select(
            k == 0,
            (target_sum - x_sum) / n,
            (target_sum - x_sum - (k - x_cumsum.at[k - 1].get())) / (n - k),
        )
        return jnp.minimum(x + _lambda, 1.0)

    return jax.lax.select(jnp.sum(x) <= target_sum, pushup(x), pushdown(x))


def simplex_projector(
    params: dict,
    num_electrons: int,
    spin: int = 0,
    spin_restricted: bool = True,
) -> Float[Array, "spin kpt band"]:
    """Calculate occupation using simplex projector method.

    Projects sigmoid-transformed parameters onto capped simplex satisfying:
    - sum(occ) = num_electrons
    - 0 <= occ <= 1 (per band per k-point)

    This is differentiable and suitable for metallic systems where
    occupations can be fractional.

    Args:
        params: Dictionary with 'param_up' and 'param_down' arrays.
        num_electrons: Number of electrons.
        spin: Number of unpaired electrons. Defaults to 0.
        spin_restricted: If True, returns shape (1, k, n). If False, (2, k, n).

    Returns:
        Occupation array with sum equal to num_electrons.
    """
    num_kpts = params["param_up"].shape[0]
    num_bands = params["param_up"].shape[1]

    params_up = jax.nn.sigmoid(params["param_up"])
    params_up = jnp.ravel(params_up)

    m_up = (num_electrons + spin) // 2 * num_kpts
    m_down = (num_electrons - spin) // 2 * num_kpts

    occ_up = _proj(params_up, m_up) / num_kpts
    occ_up = occ_up.reshape([num_kpts, num_bands])

    params_down = jax.nn.sigmoid(params["param_down"])
    params_down = jnp.ravel(params_down)
    occ_down = _proj(params_down, m_down) / num_kpts
    occ_down = occ_down.reshape([num_kpts, num_bands])

    occ = jnp.stack([occ_up, occ_down], axis=0)

    if spin_restricted:
        return jnp.sum(occ, axis=0, keepdims=True)
    return occ


def param_init(
    key: Array,
    num_bands: int,
    num_electrons: int,
    num_kpts: int,
    spin: int = 0,
    method: str = "gamma",
    spin_restricted: bool = True,
) -> dict | Float[Array, "spin kpt band"]:
    """Initialize occupation parameters based on method.

    Args:
        key: Random key (not used for deterministic methods).
        num_bands: Number of bands.
        num_electrons: Number of electrons.
        num_kpts: Number of k-points.
        spin: Number of unpaired electrons.
        method: One of 'gamma', 'uniform', 'simplex-projector'.
        spin_restricted: Whether to use spin-restricted calculation.

    Returns:
        Parameters for the occupation method.
    """
    if method == "simplex-projector":
        return simplex_projector_init(num_bands, num_kpts)
    elif method == "uniform":
        return uniform(num_kpts, num_electrons, spin, num_bands, spin_restricted)
    elif method == "gamma":
        return gamma(num_kpts, num_electrons, spin, num_bands, spin_restricted)
    else:
        raise ValueError(f"Invalid occupation method: {method}")


def occupation(
    params: dict | Float[Array, "spin kpt band"],
    num_kpts: int,
    num_electrons: int,
    spin: int = 0,
    method: str = "gamma",
    spin_restricted: bool = True,
) -> Float[Array, "spin kpt band"]:
    """Calculate occupation numbers from parameters.

    Args:
        params: Occupation parameters (from param_init).
        num_kpts: Number of k-points.
        num_electrons: Number of electrons.
        spin: Number of unpaired electrons.
        method: One of 'gamma', 'uniform', 'simplex-projector'.
        spin_restricted: Whether to use spin-restricted calculation.

    Returns:
        Occupation array with shape (spin, kpt, band).
    """
    if method == "simplex-projector":
        return simplex_projector(params, num_electrons, spin, spin_restricted)
    elif method in ("uniform", "gamma"):
        return stop_gradient(params)
    else:
        raise ValueError(f"Invalid occupation method: {method}")


def fermi_dirac_entropy(
    occ: Float[Array, "spin kpt band"],
    eps: float = 1e-10,
) -> Float[Array, ""]:
    """Calculate Fermi-Dirac entropy for smearing.

    S = -k_B * sum(f*log(f) + (1-f)*log(1-f))

    For DFT, this is used in free energy minimization:
    F = E - T*S

    Args:
        occ: Occupation numbers in [0, 1].
        eps: Small value to prevent log(0).

    Returns:
        Entropy value (positive).
    """
    f = jnp.clip(occ, eps, 1.0 - eps)
    entropy = -jnp.sum(f * jnp.log(f) + (1.0 - f) * jnp.log(1.0 - f))
    return entropy
