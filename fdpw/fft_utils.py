#!/usr/bin/env python3
"""
FFT utility helpers for picking backend-friendly grid sizes.

Notes
-----
- cuFFT does not expose an official list of "good sizes". In practice,
  lengths composed of small primes (2, 3, 5, 7) perform best on GPUs.
  CPU FFT backends (NumPy/SciPy via pocketfft) typically prefer (2, 3, 5).
  These are heuristics, not hard constraints.

- This module avoids hard-coded tables. Instead, it provides:
  * Backend-aware default radices (overridable via env)
  * A primality-reduction check to decide if an integer is factorable by
    a given radix set
  * A generic next_fast_len implementation parameterized by radices

- Environment override: set `FDPW_FFT_RADICES` to a comma-separated list
  of integers (e.g., "2,3,5,7") to force a specific radix set regardless
  of backend.
"""

from __future__ import annotations

import os

from collections.abc import Iterable


def _parse_radices_from_env(var: str = "FDPW_FFT_RADICES") -> tuple[int, ...] | None:
  """Parse a comma-separated radix list from environment, if set.

  Example: FDPW_FFT_RADICES="2,3,5,7" -> (2, 3, 5, 7)
  Returns None when the env var is absent or empty.
  """
  raw = os.environ.get(var, "").strip()
  if not raw:
    return None
  try:
    vals = tuple(int(x) for x in raw.split(",") if str(x).strip())
    if not vals:
      return None
    return vals
  except Exception:
    return None


def _detect_backend() -> str:
  """Best-effort detection of the current compute backend.

  Returns one of {"gpu", "tpu", "cpu"}.
  Falls back to "cpu" if JAX is unavailable or no devices are present.
  """
  try:
    import jax

    devs = jax.devices()
    if devs:
      plat = str(devs[0].platform).lower()
      if plat in ("gpu", "tpu", "cpu"):
        return plat
    try:
      plat = str(jax.default_backend()).lower()
      if plat in ("gpu", "tpu", "cpu"):
        return plat
    except Exception:
      pass
  except Exception:
    pass
  return "cpu"


def fft_radices_for_backend(backend: str | None = None) -> tuple[int, ...]:
  """Return a preferred radix set for the given backend.

  Priority: env override -> explicit argument -> auto-detect.

  Defaults (heuristic):
  - GPU (cuFFT): (2, 3, 5, 7)
  - CPU (pocketfft): (2, 3, 5)
  - TPU (XLA): (2, 3, 5, 7) — conservative choice
  """
  env_rad = _parse_radices_from_env()
  if env_rad is not None:
    return env_rad

  be = (backend or _detect_backend()).lower()
  if be == "gpu":
    return (2, 3, 5, 7)
  if be == "cpu":
    return (2, 3, 5)
  if be == "tpu":
    return (2, 3, 5, 7)
  return (2, 3, 5)


def is_good_size(n: int, radices: Iterable[int] | None = None) -> bool:
  """Check if `n` factors entirely into the provided radix set.

  Args:
    n: positive integer length
    radices: iterable of prime factors to allow (default from backend)
  """
  if n <= 0:
    return False
  rads = tuple(radices or fft_radices_for_backend())
  m = int(n)
  for p in rads:
    if p <= 1:
      continue
    while m % p == 0:
      m //= p
      if m == 1:
        return True
  return m == 1


def next_fast_len(
  n: int, radices: Iterable[int] | None = None, *, max_increment: int | None = None
) -> int:
  """Return the smallest m >= n whose prime factors are all in `radices`.

  Args:
    n: lower bound integer (n>=1)
    radices: allowed prime factors (default from backend)
    max_increment: optional safety cap on search range
  """
  if n <= 1:
    return 1
  rads = tuple(radices or fft_radices_for_backend())
  m = int(n)
  steps = 0
  while True:
    if is_good_size(m, rads):
      return m
    m += 1
    steps += 1
    if max_increment is not None and steps > max_increment:
      return m


__all__ = [
  "fft_radices_for_backend",
  "is_good_size",
  "next_fast_len",
]
