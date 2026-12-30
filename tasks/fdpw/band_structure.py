"""Compute band structure using FDPW frozen potential.

Workflow
- Load the converged ground state from band_structure.load_gs_from.
- Load the matching map from band_structure.load_flow_from.
- Build local KS potential V_eff on xi-grid (vext + V_H + v_xc).
- For each k on high-symmetry points, an ASE k-path or an explicit list (band.k_list, e.g.
  Elk's plot1d points; fdpw/band_kpath.py): assemble H(k)=H_kin(k)+H_pot and diagonalize.
- Report conduction band energies at high-symmetry points in eV.
- Write bands.json (absolute eigenvalues in Ha per k, fractional k, path distance, vertices),
  suitable for comparison with a reference on the same path.
"""

from __future__ import annotations

import math
import os
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import hydra
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from absl import logging
from ase import cell as ase_cell
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from fdpw import operators as op, waves
from fdpw import occupation as occ_module
from fdpw.crystal import ANGSTROM2BOHR, make_crystal_from_config, proper_grid_size
from fdpw.grids import (
  build_fft_grids,
  g_vectors,
  make_frequency_mask,
  post_proc_r_grid,
)
from fdpw.band_kpath import (
  KList,
  check_k_xi_conventions,
  elk_plot1d_klist,
  load_klist_file,
  parse_labels,
  path_distance,
)
from fdpw.laplace_beltrami import get_lb_kernels, identity_lb_kernels
from fdpw.operators import hartree
from fdpw.potential import translation_vectors, vext
from fdpw.waves import (
  density, density_col_chunk, expand_coefficient, expand_coefficient_idx,
)
from fdpw.xc import lda_x_potential, lda_xc_potential
from fdpw.ncpp.nloc import energy_nonlocal
from fdpw.flow import assert_geometry_match, is_identity_flow_path, load_pretrained_flow
from fdpw._vendor.logging_utils import ensure_plain_absl_logging
from fdpw._vendor.io import SetupContext, finalize_stage, load_state, setup_stage

BOHR2ANGSTROM = 1.0 / ANGSTROM2BOHR
HARTREE2EV = 27.211386245988


def plot_band_structure(
  ks_eigs: np.ndarray,
  num_occupied: int,
  save_path: Path | str | None = None,
  ylim: tuple[float, float] | None = None,
  title: str = "Band structure",
  k_labels: list[str] | None = None,
  k_label_positions: list[int] | None = None,
  figsize: tuple[float, float] = (6.0, 4.5),
) -> None:
  """Plot band structure.

  Args:
    ks_eigs: Eigenvalues in eV, Fermi-shifted (E_F=0). Shape (num_k, num_bands).
    num_occupied: Number of occupied bands (valence band index + 1) for
      insulators. Pass -1 for metals to disable the VB/CB split and plot
      every band in a single colour.
    save_path: Path to save figure.
    ylim: Y-axis limits.
    title: Plot title.
    k_labels: Labels for high-symmetry points.
    k_label_positions: X positions for k_labels.
    figsize: Figure size.
  """
  fig, ax = plt.subplots(figsize=figsize)

  is_metal = num_occupied is None or num_occupied < 0
  if is_metal:
    ax.plot(ks_eigs, color="black", lw=0.8, alpha=0.75)
  else:
    ax.plot(ks_eigs[:, :num_occupied], color="red", lw=1.0)
    ax.plot(ks_eigs[:, num_occupied:], color="blue", lw=1.0)

  ax.axhline(0, color="r", ls="-", lw=1.0, alpha=0.8, label="E_F")

  if not is_metal and ks_eigs.shape[1] > num_occupied:
    cbm = np.min(ks_eigs[:, num_occupied])
    ax.axhline(cbm, color="k", ls=":", lw=0.6, alpha=0.5)

  if k_labels is not None and k_label_positions is not None:
    ax.set_xticks(k_label_positions)
    ax.set_xticklabels(k_labels)
    for pos in k_label_positions:
      ax.axvline(pos, color="gray", ls="-", lw=0.5, alpha=0.5)

  if ylim is not None:
    ax.set_ylim(*ylim)
  else:
    cap = 25.0
    near_fermi = ks_eigs[(ks_eigs >= -cap) & (ks_eigs <= cap)]
    if near_fermi.size > 0:
      lo = float(np.min(near_fermi)) - 1.5
      hi = float(np.max(near_fermi)) + 1.5
    else:
      lo = float(np.min(ks_eigs)) - 1.0
      hi = float(np.max(ks_eigs)) + 1.0
    if not is_metal and ks_eigs.shape[1] > num_occupied:
      cbm_val = float(np.min(ks_eigs[:, num_occupied]))
      hi = max(hi, cbm_val + 3.0)
    ax.set_ylim(lo, hi)
  ax.set_xlim(0, ks_eigs.shape[0] - 1)
  ax.set_ylabel("Energy (eV), E_F = 0")
  ax.set_xlabel("k-path")
  ax.set_title(title)
  ax.grid(True, alpha=0.3)

  fig.tight_layout()
  if save_path is not None:
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    logging.info("Saved band structure plot to %s", save_path)
  plt.close(fig)


@dataclass
class BandCfg:
  k_path: str | None = None
  num_kpoints: int = 60
  k_list: str | None = None
  k_vertices: list[list[float]] | None = None
  k_vertex_labels: str | list[str] | None = None
  k_npp: int = 301
  k_stride: int = 1
  k_extra_indices: tuple[int, ...] = ()
  warm_start: bool = True
  reinit_each_k: bool = False
  num_bands: int | None = None
  plot: bool = True
  plot_ylim: tuple[float, float] | None = None
  use_analytical_vhar: bool = False
  distort_bloch: bool = False
  solver: str = "davidson"
  davidson_h: str = "auto"
  davidson_ethr: float = 1e-8
  davidson_resid_tol: float | None = None
  davidson_max_iter: int = 60
  davidson_ndim: int = 2
  davidson_col_chunk: int = 0
  density_col_chunk: int = 0
  little_group_basis: bool = False
  davidson_extra_bands: int = 2
  davidson_dtype: str = "auto"
  dense_dtype: str = "complex64"


def _opt_float(value: Any) -> float | None:
  """Hydra passes `null` as None and everything else as a string/number."""
  if value is None:
    return None
  if isinstance(value, str) and value.strip().lower() in ("", "none", "null"):
    return None
  v = float(value)
  return None if v <= 0.0 else v


def _get_band_cfg(cfg: DictConfig) -> BandCfg:
  bc = cfg.get("band", {}) if isinstance(cfg, DictConfig) else {}
  k_path = bc.get("k_path")
  if k_path is not None and (not isinstance(k_path, str) or k_path.strip() == ""):
    k_path = None
  plot_ylim = bc.get("plot_ylim")
  if plot_ylim is not None:
    plot_ylim = (float(plot_ylim[0]), float(plot_ylim[1]))
  k_list = bc.get("k_list")
  if k_list is not None and (not isinstance(k_list, str) or k_list.strip() == ""):
    k_list = None
  k_vertices = bc.get("k_vertices")
  if k_vertices is not None:
    k_vertices = [[float(x) for x in v] for v in k_vertices]
  k_vertex_labels = bc.get("k_vertex_labels")
  if k_vertex_labels is not None and not isinstance(k_vertex_labels, str):
    k_vertex_labels = [str(x) for x in k_vertex_labels]
  return BandCfg(
    k_path=k_path,
    num_kpoints=int(bc.get("num_kpoints", 60)),
    k_list=k_list.strip() if k_list is not None else None,
    k_vertices=k_vertices,
    k_vertex_labels=k_vertex_labels,
    k_npp=int(bc.get("k_npp", 301)),
    k_stride=int(bc.get("k_stride", 1)),
    k_extra_indices=tuple(int(i) for i in (bc.get("k_extra_indices") or ())),
    warm_start=bool(bc.get("warm_start", True)),
    reinit_each_k=bool(bc.get("reinit_each_k", False)),
    num_bands=bc.get("num_bands"),
    plot=bool(bc.get("plot", True)),
    plot_ylim=plot_ylim,
    use_analytical_vhar=bool(bc.get("use_analytical_vhar", False)),
    distort_bloch=bool(bc.get("distort_bloch", False)),
    solver=str(bc.get("solver", "davidson")).lower(),
    davidson_h=str(bc.get("davidson_h", "auto")).lower(),
    davidson_ethr=float(bc.get("davidson_ethr", 1e-8)),
    davidson_resid_tol=_opt_float(bc.get("davidson_resid_tol", None)),
    davidson_max_iter=int(bc.get("davidson_max_iter", 60)),
    davidson_ndim=int(bc.get("davidson_ndim", 2)),
    davidson_col_chunk=int(bc.get("davidson_col_chunk", 0) or 0),
    density_col_chunk=int(bc.get("density_col_chunk", 0) or 0),
    little_group_basis=bool(bc.get("little_group_basis", False)),
    davidson_extra_bands=int(bc.get("davidson_extra_bands", 2)),
    davidson_dtype=str(bc.get("davidson_dtype", "auto")).lower(),
    dense_dtype=str(bc.get("dense_dtype", "complex64")).lower(),
  )


def _validated_kpoint_weights(
  raw_weights: Any,
  num_kpts: int,
  *,
  source: str,
) -> jnp.ndarray:
  """Validate normalized nonnegative ground-state k-point weights."""
  weights = np.asarray(raw_weights, dtype=np.float64)
  if weights.shape != (num_kpts,):
    raise ValueError(
      f"band_structure: {source} has k-point weights shape {weights.shape}, "
      f"expected ({num_kpts},)"
    )
  if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
    raise ValueError(
      f"band_structure: {source} contains nonfinite or negative k-point weights"
    )
  weight_sum = float(np.sum(weights))
  if not np.isclose(weight_sum, 1.0, rtol=0.0, atol=1e-6):
    raise ValueError(
      f"band_structure: {source} k-point weights sum to {weight_sum:.12g}, expected 1"
    )
  return jnp.asarray(weights / weight_sum)


def _load_ground_state_kpoint_weights(
  gs_path: Path,
  gs_cfg: DictConfig | None,
  crystal: Any,
  num_kpts: int,
) -> tuple[jnp.ndarray, str]:
  """Load persisted SCF weights, or reconstruct them for a state without weights."""
  metadata_path = gs_path.parent / "kpoints_fdpw.pkl"
  if metadata_path.exists():
    metadata = load_state(metadata_path)
    if not isinstance(metadata, dict) or "weights" not in metadata:
      raise ValueError(
        f"band_structure: malformed k-point metadata artifact {metadata_path}"
      )
    return (
      _validated_kpoint_weights(
        metadata["weights"], num_kpts, source=str(metadata_path)
      ),
      f"stored artifact {metadata_path.name}",
    )

  if num_kpts == 1:
    return jnp.ones(1), "implicit Gamma weight"
  if gs_cfg is None:
    raise ValueError(
      "band_structure: multi-k ground state has no kpoints_fdpw.pkl and no "
      "sibling config.yaml from which to reconstruct its k-point weights"
    )

  mesh_raw = OmegaConf.select(
    gs_cfg, "ground_state.dft.k_grid_sizes", default=None
  )
  if mesh_raw is None:
    raise ValueError(
      "band_structure: the multi-k ground state is missing "
      "ground_state.dft.k_grid_sizes"
    )
  if isinstance(mesh_raw, int):
    mesh = [int(mesh_raw)] * int(np.asarray(crystal.cell_vectors).shape[0])
  else:
    mesh = [int(n) for n in mesh_raw]
  if any(n <= 0 for n in mesh):
    raise ValueError(
      "band_structure: k_grid_sizes must be positive. fdpw._vendor.kpts does not "
      "use a negative-size convention for shifted or Gamma-centered meshes"
    )

  mesh_mode = str(
    OmegaConf.select(gs_cfg, "ground_state.dft.k_mesh_mode", default="ibz")
  ).lower()
  if mesh_mode in ("full", "bz"):
    expected_nk = int(np.prod(mesh))
    if expected_nk != num_kpts:
      raise ValueError(
        f"band_structure: full mesh {mesh} implies nk={expected_nk}, but the "
        f"saved coefficient state has nk={num_kpts}"
      )
    weights = np.full(num_kpts, 1.0 / num_kpts)
    source = f"full-mesh config {mesh}"
  elif mesh_mode == "ibz":
    from fdpw._vendor.kpts import make_kpts

    lattice = np.asarray(crystal.cell_vectors)
    positions_frac = np.linalg.solve(
      lattice.T, np.asarray(crystal.positions).T
    ).T
    _, weights = make_kpts(
      mesh,
      lattice,
      positions=positions_frac,
      numbers=np.asarray(crystal.charges),
      time_reversal=True,
    )
    if int(weights.shape[0]) != num_kpts:
      raise ValueError(
        f"band_structure: reconstructed IBZ mesh {mesh} has nk={weights.shape[0]}, "
        f"but the saved coefficient state has nk={num_kpts}"
      )
    source = f"IBZ config {mesh}"
  else:
    raise ValueError(
      f"band_structure: unsupported ground-state k_mesh_mode={mesh_mode!r}"
    )

  logging.warning(
    "[band_structure] %s has no kpoints_fdpw.pkl; reconstructed weights from %s",
    gs_path,
    source,
  )
  return _validated_kpoint_weights(weights, num_kpts, source=source), source


def _density_symmetrization_like_ground_state(gs_setting, num_kpts: int) -> str:
  """Whether the ground state symmetrized its density, by the ground state's own rule.

  gs_setting(path, default) reads ground_state.<path> from the ground state's saved config
  (default when absent). The rule is the one in tasks/fdpw/ground_state_energy.py: an IBZ
  mesh with more than one k-point and dft.ibz_symmetrize_density, or
  dft.symmetrize_density_always in any k mode. Returns "symmetrize", "legacy_unsymmetrized"
  (an IBZ mesh the ground state left unsymmetrized) or "none".
  """
  mode = str(gs_setting("dft.k_mesh_mode", "ibz")).lower()
  ibz = mode == "ibz" and int(num_kpts) > 1
  if (ibz and bool(gs_setting("dft.ibz_symmetrize_density", False))) or bool(
    gs_setting("dft.symmetrize_density_always", False)
  ):
    return "symmetrize"
  return "legacy_unsymmetrized" if ibz else "none"


def _tile_occupation_with_kpoint_weights(
  single_k_occ: jnp.ndarray,
  weights: jnp.ndarray,
) -> jnp.ndarray:
  """Expand a one-k occupation tensor using the SCF integration weights."""
  if single_k_occ.ndim != 3 or int(single_k_occ.shape[1]) != 1:
    raise ValueError(
      "band_structure: weighted occupation expansion expects shape (spin, 1, band)"
    )
  num_kpts = int(weights.shape[0])
  return (
    jnp.tile(single_k_occ, (1, num_kpts, 1))
    * weights.reshape(1, num_kpts, 1)
  )


def _get_high_symmetry_points(A: np.ndarray) -> dict[str, np.ndarray]:
  """Get high-symmetry k-points in xi-space coordinates for FCC lattice.

  In FDPW formalism, k-points in xi-space are simply the fractional BZ coordinates.
  The metric tensor in the kinetic operator handles the proper scaling.
  """
  acell = ase_cell.Cell(A * BOHR2ANGSTROM)
  bandpath = acell.bandpath()
  special_points = bandpath.special_points

  k_points = {}
  for name, frac in special_points.items():
    k_points[name] = np.array(frac)

  return k_points


def _get_k_path(
  A: np.ndarray, path: str, npts: int, distort_bloch: bool = True
) -> tuple[np.ndarray, Any, list[str], list[int]]:
  """Get k-path matching flow_dpw's coordinate system.

  The transformation chain from flow_dpw (dpw/band.py:44-75, 97-98):
    1. Get Cartesian k-points from ASE (1/Å)
    2. Convert to 1/Bohr: kpts * BOHR2ANGSTROM
    3. Transform: kpts @ A^T (gives dimensionless fractional coords)
    4. Scale to reciprocal: kpts @ B where B = 2π inv(A)^T
    5. If distort_bloch: kpts @ inv(B) (gives dimensionless xi-space coords)

  Returns:
    k_xi: k-points for the kinetic operator (num_k, 3)
    bandpath: ASE bandpath object
    labels: List of high-symmetry point labels
    label_positions: List of k-point indices for each label
  """
  acell = ase_cell.Cell(A * BOHR2ANGSTROM)
  bandpath = acell.bandpath(path, npoints=npts)
  labels = list(path.replace(",", ""))

  kpts = bandpath.cartesian_kpts() * BOHR2ANGSTROM
  k_xi = np.matmul(kpts, A.T)

  k_frac = bandpath.kpts
  special_points = bandpath.special_points
  label_positions = []
  for label in labels:
    if label in special_points:
      sp = special_points[label]
      dists = np.linalg.norm(k_frac - sp, axis=1)
      label_positions.append(int(np.argmin(dists)))
    else:
      label_positions.append(0)

  return k_xi, bandpath, labels, label_positions


def _explicit_k_list(band_cfg: BandCfg, A: np.ndarray, repo_root: Path) -> KList:
  """The explicit k-list of band.k_list (see BandCfg), fractional in the basis of A's rows.

  Vertices for "elk_plot1d" come from band.k_vertices, else from ASE's special points of
  this cell named by band.k_vertex_labels (default "LGXWKG", the Elk reference path). The
  k_xi conversion is checked by the caller (check_k_xi_conventions).
  """
  A = np.asarray(A, dtype=np.float64)
  spec = str(band_cfg.k_list)
  if spec.lower() == "elk_plot1d":
    labels = band_cfg.k_vertex_labels
    if band_cfg.k_vertices is not None:
      vertices = np.asarray(band_cfg.k_vertices, dtype=np.float64).reshape(-1, 3)
    else:
      labels = "LGXWKG" if labels is None else labels
      names = parse_labels(labels)
      labels = names
      special = _get_high_symmetry_points(A)
      missing = [n for n in names if n not in special]
      if missing:
        raise ValueError(
          f"band.k_vertex_labels {names}: {missing} are not ASE special points of this cell "
          f"({sorted(special)}); give band.k_vertices explicitly"
        )
      vertices = np.asarray([special[n] for n in names], dtype=np.float64)
    return elk_plot1d_klist(
      vertices, A, npp=int(band_cfg.k_npp), labels=labels,
      stride=int(band_cfg.k_stride), extra_indices=band_cfg.k_extra_indices,
    )
  path = Path(spec).expanduser()
  if not path.is_absolute():
    path = (repo_root / path).resolve()
  if not path.is_file():
    raise FileNotFoundError(f"band.k_list: {spec!r} is neither 'elk_plot1d' nor a file ({path})")
  return load_klist_file(
    path, A, stride=int(band_cfg.k_stride), extra_indices=band_cfg.k_extra_indices,
  )


def _u_xi_from_c(K, c) -> jnp.ndarray:
  """Compute real-space wavefunctions u(xi) per band on the fine grid."""
  axes = list(range(3, 6))
  c_zc = jnp.fft.fftshift(c, axes=axes)
  pads = []
  for i in range(3):
    total = int(K.grid_shape_fine[i] - K.grid_shape_coarse[i])
    before = int(total // 2)
    after = int(total - before)
    pads.append((before, after))
  pad_spec = [(0, 0), (0, 0), (0, 0)] + pads
  c_pad = jnp.fft.ifftshift(jnp.pad(c_zc, pad_spec), axes=axes)
  u_xi = jnp.fft.ifftn(c_pad, s=K.grid_shape_fine, axes=axes)
  scale = (np.prod(K.grid_shape_fine) / jnp.sqrt((2 * np.pi) ** 3)).astype(u_xi.real.dtype)
  return u_xi * scale


def _as_fine_grid(K, arr, what: str) -> jnp.ndarray:
  """Drop a leading singleton (spin) axis so ``arr`` is exactly the fine grid."""
  fine_shape = tuple(int(s) for s in K.grid_shape_fine)
  arr = jnp.asarray(arr)
  if tuple(int(s) for s in arr.shape) == fine_shape:
    return arr
  if int(arr.size) != int(np.prod(fine_shape)):
    raise ValueError(
      f"{what}: shape {tuple(arr.shape)} is not the fine grid {fine_shape} "
      "(spin-polarized band structure is not supported by this path)"
    )
  return arr.reshape(fine_shape)


def _make_band_nl_apply(K, freq_flat_idx, grid_shape_coarse, vol: float, nl_grid: str = "coarse"):
  """H_nl X from the gradient of energy_nonlocal at unit occupations."""

  def _e_nl(x_re, x_im, nl_projs, nl_beta_xi):
    X = x_re + 1.0j * x_im
    cN = expand_coefficient_idx(X[None, None], freq_flat_idx, grid_shape_coarse)
    occ1 = jnp.ones((1, 1, int(X.shape[-1])), dtype=x_re.dtype)
    return jnp.real(
      energy_nonlocal(cN, occ1, nl_projs, float(vol), K=K, beta_xi=nl_beta_xi, grid=nl_grid)
    )

  def _apply(X, nl_projs, nl_beta_xi):
    g_re, g_im = jax.grad(_e_nl, argnums=(0, 1))(
      jnp.real(X), jnp.imag(X), nl_projs, nl_beta_xi
    )
    return 0.5 * (g_re + 1.0j * g_im)

  return _apply


def _make_band_h_apply(
  K,
  G_grid_coarse,
  freq_flat_idx: jnp.ndarray,
  grid_shape_coarse: tuple[int, ...],
  V_eff_xi: jnp.ndarray,
  *,
  backend: str,
  dealiased: bool,
  with_ncpp: bool,
  vol: float = 1.0,
  col_chunk: int = 0,
  nl_grid: str = "coarse",
):
  """Return a jitted ``h_apply(X, kvec, nl_projs, nl_beta_xi) -> H(k) X``.

  ``X`` is ``(n_basis, n_cols)`` on the compact active-G basis.  ``kvec`` is a
  dynamic argument so the whole k-path shares a single XLA compilation.
  ``col_chunk`` > 0 applies the kinetic of the "ad" backend in column chunks
  (memory only: every column's H x depends on that column alone).
  """
  nl_apply = _make_band_nl_apply(K, freq_flat_idx, grid_shape_coarse, vol, nl_grid) if with_ncpp else None
  V_eff_xi = _as_fine_grid(K, V_eff_xi, "band.solver=davidson V_eff")

  if backend == "matvec":
    from fdpw._vendor.pw_scf_diis import _make_fdpw_kinetic_matvec, _make_h_pot_matvec

    v_apply = _make_h_pot_matvec(K, V_eff_xi, freq_flat_idx, grid_shape_coarse)

    @jax.jit
    def _h_apply(X, kvec, nl_projs=None, nl_beta_xi=None):
      t_apply = _make_fdpw_kinetic_matvec(
        K, G_grid_coarse, freq_flat_idx, grid_shape_coarse, kvec
      )
      out = t_apply(X) + v_apply(X)
      if nl_apply is not None:
        out = out + nl_apply(X, nl_projs, nl_beta_xi)
      return out.astype(X.dtype)

    return _h_apply

  if backend != "ad":
    raise ValueError(f"band.davidson_h: unknown backend {backend!r} (matvec|ad|auto)")

  dV = (2.0 * jnp.pi) ** 3 / float(np.prod(K.grid_shape_fine))
  w_flat = jnp.asarray(V_eff_xi).reshape(-1)

  def _e_lin(x_re, x_im, kvec, nl_projs, nl_beta_xi):
    X = x_re + 1.0j * x_im
    cN = expand_coefficient_idx(X[None, None], freq_flat_idx, grid_shape_coarse)
    occ1 = jnp.ones((1, 1, int(X.shape[-1])), dtype=x_re.dtype)
    e = op.kinetic(K, cN, occ1, G_grid_coarse, k=kvec, fock=False, dealiased=dealiased,
                   col_chunk=int(col_chunk))
    u_xi = _u_xi_from_c(K, cN)[0, 0]
    phi = u_xi.reshape(u_xi.shape[0], -1)
    e = e + jnp.real(jnp.sum(jnp.conj(phi) * w_flat[None, :] * phi)) * dV
    if with_ncpp:
      e = e + jnp.real(
        energy_nonlocal(cN, occ1, nl_projs, float(vol), K=K, beta_xi=nl_beta_xi, grid=nl_grid)
      )
    return e

  @jax.jit
  def _h_apply_ad(X, kvec, nl_projs=None, nl_beta_xi=None):
    g_re, g_im = jax.grad(_e_lin, argnums=(0, 1))(
      jnp.real(X), jnp.imag(X), kvec, nl_projs, nl_beta_xi
    )
    return (0.5 * (g_re + 1.0j * g_im)).astype(X.dtype)

  return _h_apply_ad


def _make_band_h_diag(K, G_grid_coarse, freq_flat_idx: jnp.ndarray, V_eff_xi: jnp.ndarray):
  """Approximate diagonal of H(k) for the preconditioner: kinetic diagonal plus cell average of V_eff.

  ``_build_t_diag`` is the exact diagonal of the LB kinetic in the compact PW
  basis (for identity flow it is ½|G+k|²).  On a distorted grid the average is
  taken with the Jacobian weight so it is the true V(G=0).
  """
  from fdpw._vendor.pw_scf_diis import _build_t_diag

  V_eff_xi = _as_fine_grid(K, V_eff_xi, "band.solver=davidson h_diag V_eff")
  jac = jnp.exp(K.m) * K.s
  average = jnp.real(jnp.sum(jnp.asarray(V_eff_xi) * jac) / jnp.sum(jac))

  @jax.jit
  def _h_diag(kvec):
    return jnp.real(_build_t_diag(K, G_grid_coarse, freq_flat_idx, kvec)) + average

  return _h_diag


def little_group_basis_mask(n_basis, W_ops, kfrac, *, tol: float = 1e-6):
  """(mask, n_little) at one k: basis vectors whose images under every operation of the little
  group of k stay in the basis.

  n_basis: (n_b, 3) integer reciprocal-lattice coordinates of the basis G; W_ops: the space
  group's integer matrices in the fractional row convention (u -> u W + t), which act on
  reciprocal coordinates as n -> n W^T; kfrac: k in the same reciprocal coordinates. The little
  group is {W : k W^T - k in Z^3}; for such W with G0 = k W^T - k, the image of the plane wave
  k + n is k + (G0 + n W^T) (translations only add phases). Keeping n only if all its images are
  kept is closed under the little group (the images of an image are images: a group)."""
  n_basis = np.asarray(n_basis, dtype=np.int64)
  k = np.asarray(kfrac, dtype=np.float64).reshape(3)
  off = int(np.max(np.abs(n_basis), initial=0)) * 2 + 8
  M = 2 * off + 1

  def _key(v):
    return ((v[..., 0] + off) * M + (v[..., 1] + off)) * M + (v[..., 2] + off)

  keys = np.sort(_key(n_basis))
  mask = np.ones(n_basis.shape[0], dtype=bool)
  n_little = 0
  for W in np.asarray(W_ops, dtype=np.float64):
    Wi = np.rint(W).astype(np.int64)
    d = k @ Wi.T - k
    G0 = np.rint(d)
    if float(np.max(np.abs(d - G0))) > tol:
      continue
    n_little += 1
    img = G0.astype(np.int64)[None, :] + n_basis @ Wi.T
    kk = _key(img)
    pos = np.clip(np.searchsorted(keys, kk), 0, keys.size - 1)
    mask &= keys[pos] == kk
  return mask, n_little


def _davidson_at_k(
  h_apply,
  h_diag,
  X0: jnp.ndarray,
  kvec: jnp.ndarray,
  nl_projs,
  nl_beta_xi,
  *,
  n_solve: int,
  ethr: float,
  resid_tol: float | None,
  max_iter: int,
  ndim: int,
  n_occ: int | None = None,
  empty_ethr: float | None = None,
  mask=None,
):
  """One k-point: block Davidson on the full active PW basis.

  ``h_apply`` is called with a FIXED column count ``n_solve`` (short blocks are
  zero-padded) so the k-path costs exactly one XLA compilation. ``mask`` (n_basis,) restricts
  the solve to a subset of the basis (band.little_group_basis): every vector is masked, so the
  Krylov space and the Ritz vectors stay in it and the eigenvalues are those of the restricted
  (variational) problem.
  """
  from fdpw._vendor.davidson import block_davidson

  mk = None if mask is None else jnp.asarray(mask, dtype=X0.dtype)[:, None]

  def _matvec(Xb):
    m = int(Xb.shape[1])
    if m < n_solve:
      Xb = jnp.pad(Xb, ((0, 0), (0, n_solve - m)))
    if mk is not None:
      Xb = Xb * mk
    Y = h_apply(Xb, kvec, nl_projs, nl_beta_xi)
    if mk is not None:
      Y = Y * mk
    return Y[:, :m]

  if mk is not None:
    X0 = X0 * mk
    h_diag = jnp.where(jnp.asarray(mask), h_diag, jnp.max(h_diag) + 1e6)

  return block_davidson(
    _matvec, X0, h_diag,
    ethr=float(ethr), resid_tol=resid_tol, max_iter=int(max_iter), ndim=int(ndim),
    n_occ=n_occ, empty_ethr=empty_ethr,
  )


def _compute_fermi_level_fd(
  eigs: np.ndarray,
  num_e: int,
  smearing: float,
  spin_restricted: bool = True,
  n_iter: int = 80,
) -> float:
  """Bisect E_F so that Fermi-Dirac populations integrate to num_e per cell.

  For spin-restricted: total electron count summed over k = num_e * num_k,
  with each occupation contributing 2x (spin pairing). Uses bisection
  between min/max eigenvalues. Stable for tiny smearings via clip(-100, 100).
  """
  num_k = int(eigs.shape[0])
  spin_factor = 2.0 if spin_restricted else 1.0
  target = float(num_e * num_k)
  lo = float(np.min(eigs)) - 1.0
  hi = float(np.max(eigs)) + 1.0
  for _ in range(n_iter):
    ef = 0.5 * (lo + hi)
    x = (eigs - ef) / smearing
    f = 0.5 * (1.0 - np.tanh(0.5 * x))
    if spin_factor * float(np.sum(f)) > target:
      hi = ef
    else:
      lo = ef
  return 0.5 * (lo + hi)


def _read_json_dict(path: Path) -> dict | None:
  """The JSON object in path, or None when the file is missing or not a readable object."""
  import json

  try:
    data = json.loads(Path(path).read_text())
  except (OSError, ValueError):
    return None
  return data if isinstance(data, dict) else None


def _as_shape3(value) -> tuple[int, int, int] | None:
  """(n1, n2, n3) from a list, a tuple or its JSON text (flat prov_* keys hold lists as JSON)."""
  import json

  if isinstance(value, str):
    try:
      value = json.loads(value)
    except ValueError:
      return None
  if isinstance(value, list | tuple) and len(value) == 3:
    try:
      return tuple(int(x) for x in value)
    except (TypeError, ValueError):
      return None
  return None


def _invpot_coordinate_cutoff(select, cell_vectors, n_coarse: int, dim: int) -> float:
  """Coordinate cutoff (Ha) the ground-state task gives an invariant-potential map.

  Mirrors tasks/fdpw/ground_state_energy.py: invpot_ecut, or, when invpot_ecut_ratio r is
  set, r x the basis cutoff snapped to the midpoint between the two star shells around it
  (so that rounding can neither add nor drop a shell). select(path, default) reads the
  ground state's settings; n_coarse is the requested coarse grid N.
  """
  ecut = float(select("invpot_ecut", 8.0))
  ratio = select("invpot_ecut_ratio", None)
  if ratio is None:
    return ecut
  from fdpw.grids import basis_ecut_auto

  A = np.asarray(cell_vectors, dtype=np.float64)
  eb_cfg = select("fdpw.basis_ecut", None)
  eb = float(eb_cfg) if eb_cfg is not None else basis_ecut_auto(A, (int(n_coarse),) * dim)
  target = float(ratio) * eb
  B = 2.0 * np.pi * np.linalg.inv(A).T
  nmax = int(np.ceil(np.sqrt(2.0 * target) * np.max(np.linalg.norm(A, axis=1)) / (2 * np.pi))) + 2
  ax = np.arange(-nmax, nmax + 1)
  nn = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
  E = 0.5 * np.sum((nn @ B) ** 2, axis=1)
  shells = np.unique(np.round(E[E > 1e-12], 9))
  below, above = shells[shells <= target], shells[shells > target]
  if below.size == 0:
    raise ValueError(
      f"invpot_ecut_ratio={ratio}: r x E_cut = {target:.4f} Ha is below the first star shell "
      f"{shells[0]:.4f} Ha"
    )
  return 0.5 * (float(below[-1]) + float(above[0]))


def band_structure(ctx: SetupContext) -> dict[str, Any]:
  """Compute band structure at high-symmetry points."""
  ensure_plain_absl_logging()

  cfg = ctx.cfg
  bs_cfg = cfg.band_structure if hasattr(cfg, "band_structure") else cfg

  band_cfg = _get_band_cfg(bs_cfg)

  if band_cfg.reinit_each_k:
    logging.info("[band_structure] reinit_each_k=True: resetting C to identity at each k-point")
  elif band_cfg.warm_start:
    logging.info("[band_structure] warm_start=True: using previous k-point params as initial guess")

  crystal = make_crystal_from_config(bs_cfg)

  dim = OmegaConf.select(bs_cfg, "system.dim", default=3)
  requested_n = int(bs_cfg.fdpw.grid_shape_coarse)
  grid_shape_coarse = proper_grid_size((requested_n,) * dim)
  logging.info("[band_structure] grid_shape_coarse=%s", tuple(grid_shape_coarse))

  flow_dir = OmegaConf.select(bs_cfg, "load_flow_from", default=None)
  if not flow_dir:
    raise ValueError("load_flow_from must be set. Select identity or provide the map file from the ground-state calculation.")

  repo_root = Path(get_original_cwd())

  explicit_klist: KList | None = None
  if band_cfg.k_list is not None:
    _A_k = np.asarray(crystal.cell_vectors, dtype=np.float64)
    explicit_klist = _explicit_k_list(band_cfg, _A_k, repo_root)
    check_k_xi_conventions(explicit_klist.kfrac, _A_k)
    logging.info(
      "[band_structure] explicit k-list %s: %d of %d points (stride %d, extra %s), "
      "vertices %s at %s",
      explicit_klist.source, len(explicit_klist.kfrac), explicit_klist.num_full,
      int(band_cfg.k_stride), list(band_cfg.k_extra_indices),
      explicit_klist.vertex_labels, explicit_klist.vertex_indices,
    )

  if str(flow_dir) == "identity":
    from fdpw.flow import IdentityFlow
    flow_model = IdentityFlow(crystal.cell_vectors)
    graphdef, params, others = nnx.split(flow_model, nnx.Param, ...)
  elif str(flow_dir) == "analytic":
    from fdpw.analytic_flow import AnalyticFlow

    amplitude = OmegaConf.select(bs_cfg, "analytic_flow_A", default=0.5)

    flow_model = AnalyticFlow(
      event_shape=(dim,),
      rngs=ctx.rngs,
      atom_positions=jnp.asarray(crystal.positions),
      cell_vectors=jnp.asarray(crystal.cell_vectors),
      amplitude=amplitude,
      kernel="gygi",
    )
    graphdef, params, others = nnx.split(flow_model, nnx.Param, ...)
    logging.info("[band_structure] created AnalyticFlow (Gygi-style) with A=%.2f", amplitude)
  else:
    flow_path = Path(flow_dir).expanduser()
    if not flow_path.is_absolute():
      flow_path = (repo_root / flow_path).resolve()

    graphdef, params, others, saved_cfg_dict = load_pretrained_flow(
      flow_path, ctx.rngs, crystal=crystal
    )
    if not is_identity_flow_path(flow_path):
      assert_geometry_match(saved_cfg_dict, crystal)
    logging.info("[band_structure] loaded flow from %s", flow_path)
  flow_model = nnx.merge(graphdef, params, others)

  gs_path = bs_cfg.load_gs_from
  if not gs_path:
    raise ValueError("band_structure.load_gs_from must be set")

  gs_path = Path(gs_path).expanduser()
  if not gs_path.is_absolute():
    gs_path = (repo_root / gs_path).resolve()

  gs_state = load_state(gs_path)
  gs_params = gs_state.params
  logging.info("[band_structure] loaded ground state from %s", gs_path)

  gs_cfg = None
  gs_cfg_path = gs_path.parent / "config.yaml"
  if gs_cfg_path.exists():
    gs_cfg = OmegaConf.load(gs_cfg_path)

  def _gs_cfg_default(path: str, default: Any) -> Any:
    if gs_cfg is None:
      return default
    return OmegaConf.select(gs_cfg, f"ground_state.{path}", default=default)

  _inherit_gs = bool(OmegaConf.select(bs_cfg, "inherit_gs_hamiltonian", default=False))
  _inherited_ham: dict = {}
  _GS_TASK_DEFAULTS = {
    "fdpw.dealias_method": "double", "fdpw.kinetic_dealias": False,
    "fdpw.kinetic_dealias_method": None, "fdpw.truncate_to_coarse": False,
    "fdpw.freq_mask_method": "cubic", "fdpw.basis_ecut": None,
    "fdpw.ewald_bw_vext": 0.0, "fdpw.use_nufft": True, "fdpw.anc.a": -1,
    "fdpw.hartree_background": "xi_uniform", "fdpw.vext_gauge": "xi_mean",
    "fdpw.vext_gbox_factor": None, "fdpw.vext_gshape": None, "fdpw.r_grid_fold": "uniform",
    "fdpw.nufft_eps": None, "fdpw.poisson_project_precond": False,
    "fdpw.vext_quadrature": "pointwise", "fdpw.vext_quad_factor": None,
    "fdpw.vext_quad_override": False,
    "dft.xc": "lda_x", "ncpp.enabled": False, "ncpp.pp_dir": None,
  }

  def _ham(path: str, band_default: Any) -> Any:
    if not _inherit_gs:
      return OmegaConf.select(bs_cfg, path, default=band_default)
    val = OmegaConf.select(
      gs_cfg, f"ground_state.{path}", default=_GS_TASK_DEFAULTS.get(path, band_default)
    )
    _inherited_ham[path] = val
    return val

  if _inherit_gs:
    if gs_cfg is None:
      raise ValueError(
        "band_structure.inherit_gs_hamiltonian needs the ground state's config.yaml next "
        f"to {gs_path}"
      )
    _gs_n = OmegaConf.select(gs_cfg, "ground_state.fdpw.grid_shape_coarse", default=None)
    if _gs_n is not None and int(_gs_n) != int(requested_n):
      raise ValueError(
        f"band_structure.fdpw.grid_shape_coarse={requested_n} but the ground state used {_gs_n}"
      )
    for _key in ("system.crystal", "system.crystal_file"):
      _gs_v = OmegaConf.select(gs_cfg, f"ground_state.{_key}", default=None)
      _bs_v = OmegaConf.select(bs_cfg, _key, default=None)
      if _gs_v is not None and _bs_v is not None and str(_gs_v) != str(_bs_v):
        raise ValueError(f"band_structure.{_key}={_bs_v!r} but the ground state used {_gs_v!r}")
    from fdpw.grids import set_r_grid_fold_mode as _set_fold_bs
    from fdpw.poisson import set_hartree_background as _set_hb_bs

    _set_fold_bs(str(_ham("fdpw.r_grid_fold", "uniform")).lower())
    _set_hb_bs(str(_ham("fdpw.hartree_background", "xi_uniform")).lower())
    from fdpw.poisson import set_poisson_project_precond as _set_ppp_bs

    _set_ppp_bs(bool(_ham("fdpw.poisson_project_precond", False)))
    from fdpw.potential import set_nufft_eps as _set_ne_bs

    _ne_bs = _ham("fdpw.nufft_eps", None)
    _set_ne_bs(None if _ne_bs is None else float(_ne_bs))
    logging.info("[band_structure] inherit_gs_hamiltonian: settings taken from %s", gs_cfg_path)

  _nk_gs = int(gs_params["c"]["w_re"].shape[1])
  _kpoint_weights, _kpoint_weight_source = _load_ground_state_kpoint_weights(
    gs_path, gs_cfg, crystal, _nk_gs
  )

  dealias_method_bs = _ham("fdpw.dealias_method", "double")
  _kd_bs = bool(_ham("fdpw.kinetic_dealias", False))
  _kdm_bs_cfg = _ham("fdpw.kinetic_dealias_method", None)
  kin_dealias_method_bs = (
    (str(_kdm_bs_cfg) if str(_kdm_bs_cfg).strip() not in ("", "None", "null")
     else dealias_method_bs)
    if _kd_bs else None
  )
  if _kd_bs:
    logging.info(
      "[band_structure] kinetic_dealias=ON: exact A' on the kinetic quadrature grid (%s)",
      kin_dealias_method_bs,
    )
  if str(flow_dir) == "identity":
    K = identity_lb_kernels(
      grid_shape_coarse, crystal.cell_vectors, dealias_method_bs,
      kin_dealias_method=kin_dealias_method_bs,
    )
  else:
    K = get_lb_kernels(
      flow=flow_model,
      grid_shape=grid_shape_coarse,
      dealias_method=dealias_method_bs,
      kin_dealias_method=kin_dealias_method_bs,
    )
  G_grid_coarse, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim)

  jacobian_fine = jnp.exp(K.m) * K.s
  logging.info(
    "[band_structure] Jacobian: mean=%.4f, min=%.4f, max=%.4f",
    float(jnp.mean(jacobian_fine)),
    float(jnp.min(jacobian_fine)),
    float(jnp.max(jacobian_fine)),
  )

  num_e = int(crystal.num_electron)
  use_ncpp = bool(
    _ham("ncpp.enabled", _gs_cfg_default("ncpp.enabled", False))
  )
  ncpp = None
  if use_ncpp:
    from fdpw.ncpp import NormConservingPseudopotential
    _pp_dir = _ham("ncpp.pp_dir", _gs_cfg_default("ncpp.pp_dir", None))
    if not _pp_dir:
      raise ValueError("band_structure: ncpp.enabled but no ncpp.pp_dir in band or GS config")
    _pp_path = Path(str(_pp_dir)).expanduser()
    if not _pp_path.is_absolute():
      _pp_path = (Path(get_original_cwd()) / _pp_path).resolve()
    ncpp = NormConservingPseudopotential.create(
      positions=jnp.asarray(crystal.positions),
      charges=jnp.asarray(crystal.charges),
      symbols=crystal.symbols,
      pp_dir=str(_pp_path),
    )
    num_e = int(sum(ncpp.valence_charges))
    logging.info(
      "[band_structure] NCPP enabled: %s, valence num_e=%d (nuclear %d), nbeta=%s",
      _pp_path, num_e, int(crystal.num_electron), list(ncpp.num_beta),
    )
  empty_bands = OmegaConf.select(bs_cfg, "dft.empty_bands", default=4)
  num_bands = int(math.ceil(num_e / 2) + empty_bands)
  spin_restricted = bool(bs_cfg.dft.spin_restricted)
  crystal_spin = int(crystal.spin or 0)
  gs_occ_method = str(
    OmegaConf.select(
      bs_cfg, "dft.occupation_method",
      default=_gs_cfg_default("dft.occupation_method", "gamma"),
    )
  ).lower()
  if gs_occ_method == "simplex-projector" and isinstance(gs_params, dict) and "occ" in gs_params:
    occ_full = occ_module.occupation(
      gs_params["occ"],
      num_kpts=_nk_gs,
      num_electrons=num_e,
      spin=crystal_spin,
      method="simplex-projector",
      spin_restricted=spin_restricted,
    )
    nb_gs = int(occ_full.shape[-1])
    if nb_gs >= num_bands:
      occ = occ_full[..., :num_bands]
    else:
      pad = ((0, 0),) * (occ_full.ndim - 1) + ((0, num_bands - nb_gs),)
      occ = jnp.pad(occ_full, pad)
    logging.info(
      "[band_structure] reconstructed simplex-projector occ: nb_gs=%d nb_band=%d sum=%.4f (target=%d)",
      nb_gs, num_bands, float(jnp.sum(occ)), num_e,
    )
  else:
    occ = waves.occ_gamma(
      1, num_e, num_bands=num_bands, spin=crystal_spin,
      spin_restricted=spin_restricted,
    )
    logging.info(
      "[band_structure] integer occ_gamma: method=%s sum=%.4f (target=%d)",
      gs_occ_method, float(jnp.sum(occ)), num_e,
    )

  if _nk_gs > 1:
    if occ.shape[1] == 1:
      occ = _tile_occupation_with_kpoint_weights(occ, _kpoint_weights)
    elif int(occ.shape[1]) != _nk_gs:
      raise ValueError(
        f"band_structure: occupation nk={occ.shape[1]} does not match "
        f"ground-state coefficient nk={_nk_gs}"
      )
    if abs(float(jnp.sum(occ)) - num_e) > 1e-6:
      raise ValueError(
        f"band_structure: multi-k occupations sum {float(jnp.sum(occ)):.4f} != {num_e}"
      )
    logging.info(
      "[band_structure] multi-k GS state: nk=%d, k-point weights=%s "
      "from %s (occupation sum=%.4f)",
      _nk_gs,
      np.asarray(_kpoint_weights).tolist(),
      _kpoint_weight_source,
      float(jnp.sum(occ)),
    )

  truncate_to_coarse = bool(_ham("fdpw.truncate_to_coarse", False))
  _bs_ecut = _ham("fdpw.basis_ecut", None)
  mask = make_frequency_mask(
    grid_shape_coarse,
    mode=_ham("fdpw.freq_mask_method", "cubic"),
    cell_vectors=np.asarray(crystal.cell_vectors),
    ecut=None if _bs_ecut is None else float(_bs_ecut),
  )
  freq_mask = mask > 0
  freq_flat_idx = jnp.asarray(np.flatnonzero(np.asarray(freq_mask).ravel()))

  A = jnp.asarray(crystal.cell_vectors)
  positions = jnp.asarray(crystal.positions)
  charges = jnp.asarray(crystal.charges)

  r_flat = K.R.reshape(-1, K.R.shape[-1])
  r_flat = post_proc_r_grid(A, r_flat)
  ewald_bw_vext = float(_ham("fdpw.ewald_bw_vext", _gs_cfg_default("fdpw.ewald_bw_vext", 0.0)))
  use_nufft = bool(_ham("fdpw.use_nufft", _gs_cfg_default("fdpw.use_nufft", True)))
  anc_a = _ham("fdpw.anc.a", _gs_cfg_default("fdpw.anc.a", -1))
  vext_chunk = int(
    OmegaConf.select(
      bs_cfg,
      "fdpw.vext_chunk_size",
      default=_gs_cfg_default("fdpw.vext_chunk_size", 0),
    )
  )

  from fdpw.vext_recipe import resolve_vext_box, vext_continuum_mean, vext_gauge_constant

  G_embed, _vext_g_mask_bs, _vext_box_bs, _vext_box_label_bs = resolve_vext_box(
    A, K.grid_shape_coarse, K.grid_shape_fine, ewald=ewald_bw_vext > 0.0,
    gbox_factor=_ham("fdpw.vext_gbox_factor", None), gshape=_ham("fdpw.vext_gshape", None),
  )
  if ewald_bw_vext > 0.0:
    lattice_norms = np.linalg.norm(np.asarray(A), axis=1)
    r_cutoff = float(np.sqrt(np.sum(lattice_norms**2)))
    R_ewald = translation_vectors(A, r_cutoff)
    bandwidth = ewald_bw_vext
    logging.info(
      "[band_structure] Ewald vext: bw=%.4f, R_grid=%d, G series %s",
      bandwidth,
      R_ewald.shape[0],
      _vext_box_label_bs,
    )
  else:
    R_ewald = None
    bandwidth = None

  _vext_quad_bs = str(_ham("fdpw.vext_quadrature", "pointwise")).lower()
  _vext_quad_gs = str(_gs_cfg_default("fdpw.vext_quadrature", "pointwise")).strip().lower()
  if _vext_quad_bs != "pointwise":
    from fdpw.laplace_beltrami import adaptive_point_chunk
    from fdpw.vext_recipe import VEXT_QUADRATURES

    if _vext_quad_bs not in VEXT_QUADRATURES:
      raise ValueError(
        f"fdpw.vext_quadrature must be one of {VEXT_QUADRATURES}, got {_vext_quad_bs!r}"
      )
    if use_ncpp:
      raise ValueError("fdpw.vext_quadrature=projected is not defined with NCPP")
  if _vext_quad_bs == "projected" and not _inherit_gs:
    raise ValueError(
      "band_structure: fdpw.vext_quadrature=projected needs "
      "band_structure.inherit_gs_hamiltonian=true: the projected V_ext is defined by the ground "
      "state's sphere, M_V, gauge, NUFFT tolerance, basis and grids, which the band config does "
      "not carry"
    )
  if not _inherit_gs and _vext_quad_bs == "pointwise" and _vext_quad_gs == "projected":
    if OmegaConf.select(bs_cfg, "fdpw.vext_quadrature", default=None) is None:
      raise ValueError(
        f"band_structure: the ground state in {gs_path.parent} used the projected V_ext "
        "quadrature. Set band_structure.inherit_gs_hamiltonian=true so the bands diagonalize "
        "its Hamiltonian, or fdpw.vext_quadrature=pointwise in the band config to sample V_ext "
        "pointwise on purpose (another Hamiltonian)"
      )
    logging.warning(
      "[band_structure] the ground state used the projected V_ext quadrature, but "
      "inherit_gs_hamiltonian=false and fdpw.vext_quadrature=pointwise: these bands sample "
      "V_ext pointwise (another Hamiltonian)"
    )
  _vq_record = None

  if use_ncpp:
    from fdpw.ncpp.local import potential_local_reciprocal, evaluate_on_distorted_grid
    _G_ncpp_fine = g_vectors(A, K.grid_shape_fine)
    _gbf_n = _ham("fdpw.vext_gbox_factor", None) if _inherit_gs else None
    _gsh_n = _ham("fdpw.vext_gshape", None) if _inherit_gs else None
    _ncpp_mask_bs = None
    if _gbf_n is not None or str(_gsh_n).lower() == "sphere":
      _G_ncpp_fine, _ncpp_mask_bs, _, _ = resolve_vext_box(
        A, K.grid_shape_coarse, K.grid_shape_fine, ewald=False, gbox_factor=_gbf_n, gshape=_gsh_n,
      )
    _v_loc_g = potential_local_reciprocal(ncpp, positions, _G_ncpp_fine, float(crystal.vol))
    if _ncpp_mask_bs is not None:
      _v_loc_g = _v_loc_g * _ncpp_mask_bs
    vext_xi = evaluate_on_distorted_grid(
      K, _v_loc_g, A, _G_ncpp_fine, use_nufft=use_nufft, grid="fine",
    )
    if _inherit_gs:
      vext_xi = jnp.real(vext_xi)
    else:
      vext_xi = jnp.real(vext_xi) - jnp.mean(jnp.real(vext_xi))
    logging.info("[band_structure] NCPP local potential on fine xi-grid (bare vext skipped)")
  elif _vext_quad_bs == "projected":
    from fdpw.invpot_flow import resolve_space_group_ops
    from fdpw.vext_recipe import (
      project_vext,
      projected_mode_blockers,
      projected_soft_rule,
      star_basis_k_flow,
      vext_quad_chunk,
      vext_quadrature_shape,
    )

    def _gs_setting(path: str, default: Any) -> Any:
      return _gs_cfg_default(path, OmegaConf.select(bs_cfg, path, default=default))

    _f_p = _ham("fdpw.vext_gbox_factor", _gs_cfg_default("fdpw.vext_gbox_factor", None))
    _gsh_p = _ham("fdpw.vext_gshape", _gs_cfg_default("fdpw.vext_gshape", None))
    _gauge_p = str(_ham("fdpw.vext_gauge", _gs_cfg_default("fdpw.vext_gauge", "xi_mean"))).lower()
    _fac_p = _ham("fdpw.vext_quad_factor", _gs_cfg_default("fdpw.vext_quad_factor", None))
    _ovr_p = str(
      _ham("fdpw.vext_quad_override", _gs_cfg_default("fdpw.vext_quad_override", False))
    ).strip().lower() in ("true", "1", "yes", "on")
    _vq_blockers_bs = projected_mode_blockers(
      {
        "ncpp.enabled": use_ncpp,
        "fdpw.truncate_to_coarse": truncate_to_coarse,
        "fdpw.anc.a": anc_a,
        "fdpw.vext_gauge": _gauge_p,
        "fdpw.use_nufft": use_nufft,
        "fdpw.ewald_bw_vext": ewald_bw_vext,
        "fdpw.vext_gbox_factor": _f_p,
        "fdpw.vext_gshape": _gsh_p,
        "fdpw.freq_mask_method": _ham("fdpw.freq_mask_method", "cubic"),
      },
      cell_vectors=np.asarray(crystal.cell_vectors, dtype=np.float64),
      grid_shape_coarse=K.grid_shape_coarse, grid_shape_fine=K.grid_shape_fine,
    )
    if _vq_blockers_bs:
      raise ValueError(
        "band_structure: fdpw.vext_quadrature=projected does not support: "
        + "; ".join(_vq_blockers_bs)
      )

    _gs_dir = gs_path.parent
    _gs_prov_rec = _read_json_dict(_gs_dir / "ground_state_provenance.json") or {}
    _gs_json_rec = _read_json_dict(_gs_dir / "ground_state.json") or {}

    def _recorded(key: str):
      return _gs_prov_rec.get(key, _gs_json_rec.get(f"prov_{key}"))

    _rec_shape = _as_shape3(_recorded("vext_quad_shape"))

    _gs_flow_dir = str(_gs_setting("load_flow_from", flow_dir))
    _pw_map = _gs_flow_dir == "identity" and not bool(_gs_setting("flow_adapt.enabled", False))
    _A_np = np.asarray(crystal.cell_vectors, dtype=np.float64)
    _rec_in = [_recorded(k) for k in ("vext_quad_n_layers", "vext_quad_delta", "vext_quad_k_flow")]
    if all(isinstance(v, int | float) and not isinstance(v, bool) for v in _rec_in):
      _layers_p, _delta_p, _kflow_p = int(_rec_in[0]), float(_rec_in[1]), float(_rec_in[2])
      _inputs_src = "recorded by the ground state"
    else:
      _inputs_src = "derived from the ground state's config and this map"
      _delta_cfg = float(_gs_setting("invpot_delta", 0.05))
      if _pw_map:
        _layers_p, _delta_p, _kflow_p = 0, _delta_cfg, 0.0
      elif type(flow_model).__name__ == "DeepInvariantPotentialFlow":
        _layers_p = int(flow_model.n_layers)
        _delta_p = float(getattr(flow_model, "_delta", _delta_cfg))
        if _gs_flow_dir == "invpot":
          _n_ip = int(_gs_setting("fdpw.grid_shape_coarse", requested_n))
          _kflow_p = math.sqrt(2.0 * _invpot_coordinate_cutoff(_gs_setting, _A_np, _n_ip, dim))
        else:
          _kflow_p = star_basis_k_flow(_A_np, np.asarray(flow_model.G_flow.value))
      else:
        _layers_p = int(getattr(flow_model, "n_layers", 1) or 1)
        _delta_p = _delta_cfg
        _gf_p = getattr(flow_model, "G_flow", None)
        _kflow_p = (
          float(np.max(np.linalg.norm(np.asarray(_gf_p.value), axis=-1)))
          if _gf_p is not None else 0.0
        )
    _cert_rec_p = _recorded("vext_quad_certified_map")
    _certified_p = (
      _cert_rec_p if isinstance(_cert_rec_p, bool)
      else (_pw_map or type(flow_model).__name__ == "DeepInvariantPotentialFlow")
    )
    _soft_waived_p, _ = projected_soft_rule(
      certified=_certified_p, override=_ovr_p,
      factor=None if _fac_p is None else float(_fac_p),
    )
    _, _ops_tau = resolve_space_group_ops(
      _A_np, np.asarray(crystal.positions, dtype=np.float64),
      np.asarray(crystal.charges, dtype=np.float64), ops=str(_gs_setting("invpot_ops", "auto")),
    )
    _M_V, _vq_info = vext_quadrature_shape(
      _A_np, tuple(int(x) for x in K.grid_shape_coarse), float(_f_p),
      n_layers=_layers_p, delta=_delta_p, k_flow=_kflow_p, ops_tau=np.asarray(_ops_tau),
      factor=None if _fac_p is None else float(_fac_p), override=_soft_waived_p,
    )
    _M_V = tuple(int(x) for x in _M_V)
    if _rec_shape is None:
      logging.warning(
        "[band_structure] projected V_ext: the ground state in %s recorded no M_V "
        "(vext_quad_shape); using the recomputed %s", _gs_dir, _M_V,
      )
    elif _rec_shape != _M_V:
      raise ValueError(
        f"band_structure: projected V_ext: the ground state's rules give M_V={_M_V} here "
        f"(f={_f_p}, vext_quad_factor={_fac_p}, layers={_layers_p}, delta={_delta_p}, "
        f"k_flow={_kflow_p:.6f}/bohr {_inputs_src}, override={_ovr_p}, soft rule "
        f"waived={_soft_waived_p}) but the ground state "
        f"recorded {_rec_shape}: the bands would diagonalize another Hamiltonian"
      )

    _gauge_c_p = (
      vext_continuum_mean(charges, A, bandwidth=bandwidth, ewald=R_ewald is not None,
                          anc_a=int(anc_a))
      if _gauge_p == "analytic" else 0.0
    )

    _nucleus_p = str(_ham("fdpw.vext_nucleus", _gs_cfg_default("fdpw.vext_nucleus", "series"))).strip().lower()
    _point_p = None
    _lr_bw_p = float(ewald_bw_vext)
    if _nucleus_p == "point":
      from fdpw.vext_point import build_point_nucleus, fixed_point_residual, point_settings_from_config
      from fdpw.vext_recipe import basis_radius

      _pcfg = point_settings_from_config(
        lambda _k, _d: _ham(_k, _gs_cfg_default(_k, _d))
      )
      _point_p = build_point_nucleus(
        _A_np, np.asarray(positions), np.asarray(charges), tuple(int(x) for x in K.grid_shape_coarse),
        gbox_factor=float(_f_p), G_b=float(basis_radius(_A_np, tuple(int(x) for x in K.grid_shape_coarse))),
        rc_h=_pcfg["rc_h"], b1_dmin=_pcfg["b1_dmin"], b1_h=_pcfg["b1_h"], b2_dmin=_pcfg["b2_dmin"],
        order_scale=_pcfg["order_scale"],
      )
      _lr_bw_p = float(_point_p.rc)
      _gauge_c_p = 0.0
    elif _nucleus_p != "series":
      raise ValueError(f"band_structure: unknown fdpw.vext_nucleus {_nucleus_p!r}")

    def _identity_r_fn(xi):
      return xi @ (A / (2.0 * jnp.pi))

    if _point_p is not None:
      _fp_res = fixed_point_residual(_identity_r_fn if _pw_map else flow_model.forward, _point_p)
      if not _fp_res <= 1e-8:
        raise ValueError(
          f"band_structure: fdpw.vext_nucleus=point: the map moves a field centre by "
          f"{_fp_res:.3e} bohr; the near term needs the centres to be fixed points"
        )
    vext_xi = project_vext(
      _identity_r_fn if _pw_map else flow_model.forward, A, positions, charges,
      gbox_factor=float(_f_p),
      grid_shape_coarse=tuple(int(x) for x in K.grid_shape_coarse),
      fine_shape=tuple(int(x) for x in K.grid_shape_fine),
      sample_shape=_M_V,
      bandwidth=_lr_bw_p,
      gauge_const=float(_gauge_c_p),
      chunk=(vext_quad_chunk() if os.environ.get("FDPW_VEXT_QUAD_CHUNK", "").strip()
             else adaptive_point_chunk(flow_model, vext_quad_chunk())),
      point=_point_p,
    )

    def _num(key):
      v = _vq_info.get(key) if isinstance(_vq_info, dict) else None
      return "n/a" if v is None else f"{float(v):.4g}"

    logging.info(
      "[band_structure] projected V_ext: f=%g sphere, M_V=%s (factor %s, recorded %s), alias "
      "distance %s/bohr, margins %s (hard) and %s (soft) x G_b, %s map (layers=%d, delta=%g, "
      "k_flow=%.4f/bohr, %s), gauge %s, bw %g",
      float(_f_p), _M_V, _num("factor_effective"), _rec_shape, _num("alias_distance"),
      _num("margin_hard"), _num("margin_soft"), "identity" if _pw_map else "learned",
      _layers_p, _delta_p, _kflow_p, _inputs_src, _gauge_p, float(ewald_bw_vext),
    )
    _vq_record = {"shape": _M_V, "gs_E_ext": _gs_json_rec.get("E_ext"), "nucleus": _nucleus_p,
                  "point_points": None if _point_p is None else _point_p.info["n_points"]}
  else:
    vext_flat = vext(
      r_flat,
      A,
      positions,
      charges,
      G_grid_fine=G_embed,
      R_grid=R_ewald,
      bandwidth=bandwidth,
      use_nufft=use_nufft,
      a=anc_a,
      finite=False,
      chunk_size=None if vext_chunk <= 0 else vext_chunk,
      g_mask=_vext_g_mask_bs,
    )
    vext_xi = vext_flat.reshape(K.grid_shape_fine)
    _gauge_bs = str(_ham("fdpw.vext_gauge", "xi_mean")).lower() if _inherit_gs else "xi_mean"
    _analytic_bs = (
      vext_continuum_mean(charges, A, bandwidth=bandwidth, ewald=R_ewald is not None,
                          anc_a=int(anc_a))
      if _gauge_bs == "analytic" else None
    )
    vext_xi = vext_xi - vext_gauge_constant(
      _gauge_bs, vext_xi, jacobian_fine, analytic_mean=_analytic_bs
    )

  c0 = waves.unitary(gs_params["c"], complex=True)
  c = expand_coefficient(c0, freq_mask)
  _nb_gs_c = int(c.shape[2])
  if int(occ.shape[-1]) > _nb_gs_c:
    occ_rho = occ[..., :_nb_gs_c]
  elif int(occ.shape[-1]) < _nb_gs_c:
    occ_rho = jnp.pad(occ, ((0, 0),) * (occ.ndim - 1) + ((0, _nb_gs_c - int(occ.shape[-1])),))
  else:
    occ_rho = occ
  if abs(float(jnp.sum(occ_rho)) - float(jnp.sum(occ))) > 1e-9:
    raise ValueError(
      f"band_structure: the ground state has {_nb_gs_c} bands but occupations of "
      f"{int(occ.shape[-1])} bands carry {float(jnp.sum(occ)):.6f} electrons, of which "
      f"{float(jnp.sum(occ_rho)):.6f} fall on the ground state's bands"
    )
  rho = density(
    K, c, occ_rho, metric_weighted=False, truncate_to_coarse=truncate_to_coarse,
    col_chunk=density_col_chunk(
      tuple(int(x) for x in K.grid_shape_fine),
      int(c.shape[1]) * int(c.shape[2]), int(band_cfg.density_col_chunk),
    ),
  )
  _sym_bs = _density_symmetrization_like_ground_state(_gs_cfg_default, _nk_gs)
  _rho_sym_record = {"symmetrized": False, "n_ops": None, "asymmetry_rel": None}
  if _sym_bs == "symmetrize":
    from fdpw.invpot_flow import resolve_space_group_ops as _rsgo_rho
    from fdpw.symmetry_grid import symmetrize_scalar_ops

    _rho_W, _rho_tau = _rsgo_rho(
      np.asarray(crystal.cell_vectors, dtype=np.float64),
      np.asarray(crystal.positions, dtype=np.float64),
      np.asarray(crystal.charges, dtype=np.float64),
      ops=str(_gs_cfg_default("invpot_ops", "auto")),
    )
    _rho_shape = tuple(int(x) for x in (
      K.grid_shape_coarse if truncate_to_coarse else K.grid_shape_fine))
    _rho_sym = symmetrize_scalar_ops(rho, _rho_W, _rho_tau, _rho_shape)
    _rho_sym_record = {
      "symmetrized": True,
      "n_ops": int(np.asarray(_rho_W).shape[0]),
      "asymmetry_rel": float(jnp.linalg.norm(rho - _rho_sym) / jnp.linalg.norm(rho)),
    }
    rho = _rho_sym
    logging.info(
      "[band_structure] density symmetrized over %d ops on the %s density grid, as the "
      "ground state's (relative change %.3e)",
      _rho_sym_record["n_ops"], _rho_shape, _rho_sym_record["asymmetry_rel"],
    )
  elif _sym_bs == "legacy_unsymmetrized":
    logging.warning(
      "[band_structure] the ground state used an IBZ k-mesh WITHOUT density symmetrization "
      ": the bands use the density of its representatives, as it did"
    )

  if _vq_record is not None:
    _e_ext_bs = float(np.asarray(op.external(K, rho, vext_xi)))
    _e_ext_gs = _vq_record["gs_E_ext"]
    _vq_record["E_ext_bands"] = _e_ext_bs
    _vq_record["E_ext_diff"] = None
    if isinstance(_e_ext_gs, int | float) and not isinstance(_e_ext_gs, bool):
      _vq_record["E_ext_diff"] = _e_ext_bs - float(_e_ext_gs)
      (logging.info if abs(_vq_record["E_ext_diff"]) <= 1e-8 else logging.warning)(
        "[band_structure] projected V_ext: E_ext of the loaded density %.10f Ha, ground state "
        "%.10f Ha (difference %+.3e Ha; expected <= 1e-8)",
        _e_ext_bs, float(_e_ext_gs), _vq_record["E_ext_diff"],
      )
    else:
      logging.info(
        "[band_structure] projected V_ext: E_ext of the loaded density %.10f Ha (no ground-state "
        "E_ext to compare)", _e_ext_bs,
      )

  if band_cfg.use_analytical_vhar:
    logging.info("[band_structure] computing analytical V_H from density via Poisson solver")
    _, V_H_xi, poisson_info = hartree(K, rho, kohn_sham=False, G_grid_fine=G_grid_fine)
    logging.info(
      "[band_structure] Poisson solver: %d iters, rel_res=%.2e",
      int(poisson_info.V_iters),
      float(poisson_info.V_rel_res),
    )
  else:
    logging.info("[band_structure] using V_H from ground state")
    V_H_xi = jnp.asarray(gs_params["V"])

  xc_functional = str(_ham("dft.xc", _gs_cfg_default("dft.xc", "lda_x"))).lower()
  rho_pos = jnp.maximum(rho, 0.0)
  if xc_functional == "lda":
    v_xc_xi = lda_xc_potential(rho_pos)
  elif xc_functional == "lda_x":
    v_xc_xi = lda_x_potential(rho_pos)
  elif xc_functional in ("pbe", "pbe_x", "pbe_c"):
    v_xc_xi = op.vxc_on_grid(K, rho_pos, functional=xc_functional)
  else:
    raise NotImplementedError(
      f"band_structure: xc={xc_functional!r} not implemented "
      "(lda_x, lda, pbe, pbe_x, pbe_c)"
    )
  logging.info("[band_structure] xc=%s", xc_functional)

  V_eff_xi = vext_xi + V_H_xi + v_xc_xi

  A_np = np.asarray(A)

  k_label_positions = None
  path_labels = None

  is_identity = (
    str(flow_dir) == "identity"
    or (
      is_identity_flow_path(flow_dir)
      if isinstance(flow_dir, str | Path) and str(flow_dir) not in ("analytic", "identity")
      else False
    )
  )
  apply_distort_bloch = band_cfg.distort_bloch and not is_identity

  path_mode = band_cfg.k_path is not None or explicit_klist is not None
  k_ref_index = None
  if explicit_klist is not None:
    k_points = np.asarray(explicit_klist.kfrac, dtype=np.float64)
    k_labels = list(range(len(k_points)))
    path_labels = [lbl if lbl else f"V{i}" for i, lbl in enumerate(explicit_klist.vertex_labels)]
    k_label_positions = list(explicit_klist.vertex_indices)
    k_distance = np.asarray(explicit_klist.distance, dtype=np.float64)
    k_ref_index = np.asarray(explicit_klist.ref_index, dtype=np.int64)
    k_mode_desc = explicit_klist.source
    if band_cfg.distort_bloch:
      logging.info("[band_structure] band.distort_bloch ignored for an explicit k-list (no-op)")
    logging.info(
      "[band_structure] computing %d k-points from %s", len(k_points), explicit_klist.source
    )
    for lbl, pos in zip(path_labels, k_label_positions, strict=False):
      logging.info(
        "[band_structure] k-vector at %s (idx=%d, ref=%d): %s",
        lbl, pos, int(k_ref_index[pos]), k_points[pos],
      )
    if np.all(k_ref_index < 0):
      logging.info(
        "[band_structure] k-list file without ref_index: a scorer matches these points to "
        "Elk's by their coordinates"
      )
  elif band_cfg.k_path is None:
    k_points_dict = _get_high_symmetry_points(A_np)
    target_points = ["G", "X", "L"]
    k_labels = [p for p in target_points if p in k_points_dict]
    k_points = np.array([k_points_dict[p] for p in k_labels])
    k_distance = path_distance(k_points, A_np)
    k_mode_desc = "high_symmetry"
    logging.info("[band_structure] computing at high-symmetry points: %s", k_labels)
  else:
    k_points, _, path_labels, k_label_positions = _get_k_path(
      A_np, band_cfg.k_path, band_cfg.num_kpoints, distort_bloch=apply_distort_bloch
    )
    k_labels = list(range(len(k_points)))
    k_distance = path_distance(k_points, A_np)
    k_mode_desc = f"ase:{band_cfg.k_path}"
    if apply_distort_bloch:
      logging.info("[band_structure] k-vectors transformed to xi-space (distort_bloch=True)")
    logging.info(
      "[band_structure] computing %d k-points along path %s", len(k_points), band_cfg.k_path
    )
    logging.info(
      "[band_structure] high-symmetry points: %s at positions %s", path_labels, k_label_positions
    )
    for lbl, pos in zip(path_labels, k_label_positions, strict=False):
      logging.info("[band_structure] k-vector at %s (idx=%d): %s", lbl, pos, k_points[pos])

  results = {}
  all_eigs = []
  prev_dav_vecs = None

  def _single_k_params(params: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
    """Collapse a multi-k SCF warm start to the single path k-point being solved."""
    return {
      name: value[:, :1, ...] if value.ndim >= 2 and value.shape[1] != 1 else value
      for name, value in params.items()
    }

  use_dealiased = (not is_identity) and (bool(_kd_bs) if _inherit_gs else True)
  if use_dealiased:
    logging.info(
      "[band_structure] using zero-padded dealiased kinetic for non-identity flow"
    )
    object.__setattr__(K, '_flow_model', flow_model)

  if band_cfg.solver != "davidson":
    raise ValueError("Only the Davidson band solver is supported")
  _nl_grid_bs, _nl_rs_bs = "coarse", False
  if use_ncpp and _inherit_gs:
    _nl_grid_bs = "fine" if bool(_ham("fdpw.ncpp_nonlocal_dealias", False)) else "coarse"
    _nl_rs_bs = bool(_ham("fdpw.ncpp_beta_realspace", False))
  _dav_backend = band_cfg.davidson_h
  if _dav_backend == "auto":
    _dav_backend = "ad" if use_dealiased else "matvec"
  _dav_with_nl = use_ncpp
  _n_solve = int(num_bands) + max(0, int(band_cfg.davidson_extra_bands))
  _n_basis_dav = int(freq_flat_idx.shape[0])
  _n_solve = min(_n_solve, _n_basis_dav)
  dav_h_apply = _make_band_h_apply(
    K, G_grid_coarse, freq_flat_idx, tuple(grid_shape_coarse), V_eff_xi,
    backend=_dav_backend, dealiased=use_dealiased, with_ncpp=_dav_with_nl,
    vol=float(crystal.vol), col_chunk=int(band_cfg.davidson_col_chunk), nl_grid=_nl_grid_bs,
  )
  dav_h_diag_fn = _make_band_h_diag(K, G_grid_coarse, freq_flat_idx, V_eff_xi)
  logging.info(
    "[band_structure] block Davidson: n_basis=%d n_solve=%d (num_bands=%d) "
    "backend=%s dealiased=%s ncpp=%s ethr=%.1e resid_tol=%s ndim=%d max_iter=%d col_chunk=%d",
    _n_basis_dav, _n_solve, int(num_bands), _dav_backend, use_dealiased, _dav_with_nl,
    float(band_cfg.davidson_ethr),
    ("%.1e" % band_cfg.davidson_resid_tol) if band_cfg.davidson_resid_tol else "off",
    int(band_cfg.davidson_ndim), int(band_cfg.davidson_max_iter),
    int(band_cfg.davidson_col_chunk),
  )
  _dav_empty_ethr = max(5.0 * float(band_cfg.davidson_ethr), 1e-5)
  if band_cfg.davidson_dtype in ("auto", ""):
    _dav_cdtype = jnp.complex128 if jnp.zeros(1).dtype == jnp.float64 else jnp.complex64
  elif band_cfg.davidson_dtype in ("complex128", "c128", "float64", "f64"):
    _dav_cdtype = jnp.complex128
  elif band_cfg.davidson_dtype in ("complex64", "c64", "float32", "f32"):
    _dav_cdtype = jnp.complex64
  else:
    raise ValueError(f"band.davidson_dtype={band_cfg.davidson_dtype!r} unknown")
  logging.info("[band_structure] davidson working dtype: %s", jnp.dtype(_dav_cdtype).name)
  _dav_stats = {"iters": [], "nhpsi": [], "time": [], "unconverged": 0}
  if use_ncpp:
    from fdpw.ncpp.nloc import potential_nonlocal_psi_reciprocal, evaluate_beta_on_xi_grid
    from fdpw.ncpp.beta import build_beta_tables
    _G_phys_coarse = g_vectors(A, K.grid_shape_coarse)
    _b_recip = 2.0 * np.pi * np.linalg.inv(np.asarray(A)).T
    _kpts_phys = np.asarray(k_points) @ _b_recip
    _gk_max = float(np.max(np.linalg.norm(
      np.asarray(_G_phys_coarse).reshape(-1, 3)[:, None, :] + _kpts_phys[None, :, :], axis=-1,
    )))
    _beta_tables = build_beta_tables(ncpp, 1.05 * _gk_max + 1.0)
    logging.info("[band_structure] NCPP radial projector table built once (qmax=%.3f)", 1.05 * _gk_max + 1.0)

    _rs_tables_bs = None
    if _nl_rs_bs:
      from fdpw.ncpp.beta_realspace import build_beta_realspace_tables
      _rs_tables_bs = build_beta_realspace_tables(ncpp, positions, A)
    logging.info("[band_structure] NCPP nonlocal overlap: grid=%s, projectors from %s",
                 _nl_grid_bs, "the radial table" if _rs_tables_bs is not None else "the coarse-G series")

    def _ncpp_projectors_at(idx: int):
      _kp = jnp.asarray(_kpts_phys[idx]).reshape(1, 3)
      _projs = potential_nonlocal_psi_reciprocal(
        ncpp, positions, _G_phys_coarse, _kp, beta_tables=_beta_tables,
      )
      _bxi = evaluate_beta_on_xi_grid(
        _projs, K, A, _G_phys_coarse, grid=_nl_grid_bs, use_nufft=use_nufft, kpts=_kp,
        rs_tables=_rs_tables_bs,
      )
      return _projs, _bxi
  else:
    def _ncpp_projectors_at(idx: int):
      return None, None

  _lg_stats: list = []
  if band_cfg.little_group_basis:
    from fdpw.invpot_flow import resolve_space_group_ops as _rsgo_lg

    _lg_W, _ = _rsgo_lg(
      np.asarray(crystal.cell_vectors, dtype=np.float64),
      np.asarray(crystal.positions, dtype=np.float64),
      np.asarray(crystal.charges, dtype=np.float64),
      ops=str(_gs_cfg_default("invpot_ops", "auto")),
    )
    _lg_n_basis = np.rint(np.asarray(G_grid_coarse).reshape(-1, 3)[np.asarray(freq_flat_idx)]).astype(np.int64)
    logging.info("[band_structure] little-group-closed basis per k: %d space-group ops, %d basis G",
                 int(np.asarray(_lg_W).shape[0]), int(_lg_n_basis.shape[0]))

  pbar = tqdm(enumerate(k_points), total=len(k_points), desc="k-points", unit="k")
  for idx, k_red in pbar:
    kvec = jnp.asarray(k_red).reshape(1, 3)
    nl_projs_k, nl_beta_xi_k = _ncpp_projectors_at(idx)

    label = k_labels[idx] if not path_mode else f"k{idx}"

    start_time = time.perf_counter()
    if prev_dav_vecs is not None and band_cfg.warm_start and not band_cfg.reinit_each_k:
      X0 = prev_dav_vecs
      init_str = "(warm)"
    else:
      _c0 = waves.unitary(_single_k_params(gs_params["c"]), complex=True)[0, 0]
      X0 = _c0[:, : _n_solve]
      init_str = ""
    X0 = jnp.asarray(X0).astype(_dav_cdtype)
    h_diag_k = dav_h_diag_fn(kvec)
    _lg_mask_k = None
    if band_cfg.little_group_basis:
      _lg_mask_np, _lg_n = little_group_basis_mask(_lg_n_basis, _lg_W, np.asarray(k_red))
      _lg_mask_k = jnp.asarray(_lg_mask_np)
      _lg_stats.append((int(_lg_mask_np.sum()), int(_lg_n)))
      h_diag_k = jnp.where(_lg_mask_k, h_diag_k, jnp.max(h_diag_k) + 1e6)
    if int(X0.shape[1]) < _n_solve:
      _need = _n_solve - int(X0.shape[1])
      _order = jnp.argsort(h_diag_k)[: int(X0.shape[1]) + _need]
      _pad = jnp.zeros((int(X0.shape[0]), _need), dtype=X0.dtype)
      _pad = _pad.at[_order[-_need:], jnp.arange(_need)].set(1.0)
      X0 = jnp.concatenate([X0, _pad], axis=1)
    eigs_dav, vecs_dav, n_it, n_hpsi, conv_mask = _davidson_at_k(
      dav_h_apply, h_diag_k, X0, kvec, nl_projs_k, nl_beta_xi_k,
      n_solve=_n_solve,
      ethr=float(band_cfg.davidson_ethr),
      resid_tol=band_cfg.davidson_resid_tol,
      max_iter=int(band_cfg.davidson_max_iter),
      ndim=int(band_cfg.davidson_ndim),
      n_occ=int(num_bands) if _n_solve > int(num_bands) else None,
      empty_ethr=_dav_empty_ethr if _n_solve > int(num_bands) else None,
      mask=_lg_mask_k,
    )
    vecs_dav.block_until_ready()
    opt_time = time.perf_counter() - start_time
    prev_dav_vecs = vecs_dav
    eigs = eigs_dav[: int(num_bands)]
    _n_unconv = int(np.count_nonzero(~np.asarray(conv_mask)[: int(num_bands)]))
    _dav_stats["iters"].append(int(n_it))
    _dav_stats["nhpsi"].append(int(n_hpsi))
    _dav_stats["time"].append(float(opt_time))
    _dav_stats["unconverged"] += _n_unconv
    time_str = f"{opt_time:.2f}s" if opt_time >= 1.0 else f"{opt_time * 1000:.0f}ms"
    pbar.set_postfix_str(
      f"{label}{init_str} dav {n_it}it/{n_hpsi}hx {time_str}"
      + (f" !{_n_unconv}" if _n_unconv else "")
    )
    if idx == 0 or _n_unconv:
      logging.info(
        "[band_structure] k-point %s: davidson %d iters, %d H-applications, %s, "
        "%d/%d reported bands converged (%d/%d roots incl. buffers)",
        label, int(n_it), int(n_hpsi), time_str,
        int(num_bands) - _n_unconv, int(num_bands),
        int(np.count_nonzero(np.asarray(conv_mask))), _n_solve,
      )
    all_eigs.append(np.asarray(eigs))

    if not path_mode:
      results[k_labels[idx]] = eigs

  if _dav_stats["time"]:
    _t = np.asarray(_dav_stats["time"])
    logging.info(
      "[band_structure] davidson summary: %d k-points, %.1f s total (%.2f s first, "
      "%.3f s/k after), iters mean %.1f max %d, H-applications mean %.1f total %d, "
      "unconverged roots %d",
      len(_t), float(_t.sum()), float(_t[0]),
      float(_t[1:].mean()) if _t.size > 1 else float(_t[0]),
      float(np.mean(_dav_stats["iters"])), int(np.max(_dav_stats["iters"])),
      float(np.mean(_dav_stats["nhpsi"])), int(np.sum(_dav_stats["nhpsi"])),
      int(_dav_stats["unconverged"]),
    )

  all_eigs = np.array(all_eigs)
  num_k = all_eigs.shape[0]

  smearing_bs = float(
    OmegaConf.select(
      bs_cfg, "dft.smearing",
      default=_gs_cfg_default("dft.smearing", 0.0),
    )
  )
  if smearing_bs > 0.0:
    e_fermi = _compute_fermi_level_fd(
      all_eigs, num_e, smearing_bs, spin_restricted=spin_restricted
    )
    logging.info(
      "[band_structure] FD Fermi level: E_F=%.6f Ha (smearing=%.4f)",
      e_fermi, smearing_bs,
    )
  else:
    flat_eigs_sorted = np.sort(all_eigs.flatten())
    fermi_idx = num_k * num_e // 2 - 1
    e_fermi = float(flat_eigs_sorted[fermi_idx])
    logging.info("[band_structure] Aufbau Fermi level: E_F=%.6f Ha", e_fermi)

  all_eigs_ev = (all_eigs - e_fermi) * HARTREE2EV

  band_min_per_band = np.min(all_eigs_ev, axis=0)
  band_max_per_band = np.max(all_eigs_ev, axis=0)
  any_band_crosses = bool(np.any((band_min_per_band < 0) & (band_max_per_band > 0)))
  is_metal = bool(smearing_bs > 0.0) or any_band_crosses

  if is_metal:
    valence_band_count = -1
    valence_idx = -1
    conduction_idx = -1
    valence_max = e_fermi
    conduction_min = e_fermi
    band_gap = 0.0
  else:
    valence_band_count = int(np.sum(band_max_per_band <= 0))
    valence_idx = max(0, valence_band_count - 1)
    conduction_idx = min(all_eigs.shape[1] - 1, valence_band_count)
    if valence_band_count >= 1 and valence_band_count < all_eigs.shape[1]:
      valence_max = np.max(all_eigs[:, valence_idx])
      conduction_min = np.min(all_eigs[:, conduction_idx])
      band_gap = (conduction_min - valence_max) * HARTREE2EV
    else:
      valence_max = e_fermi
      conduction_min = e_fermi
      band_gap = 0.0

  logging.info("=" * 60)
  logging.info("BAND STRUCTURE RESULTS (energies in eV, E_F = 0)")
  logging.info("=" * 60)
  logging.info(
    "is_metal=%s  band_gap=%.5f eV  num_bands=%d",
    is_metal, band_gap, all_eigs.shape[1],
  )

  if not is_metal:
    if not path_mode:
      logging.info("-" * 60)
      logging.info("Conduction band minimum at high-symmetry points:")
      for label, eigs in results.items():
        cond_ev = (eigs[conduction_idx] - valence_max) * HARTREE2EV
        logging.info("  %s: %.5f eV", label, cond_ev)
    elif k_label_positions is not None and path_labels is not None:
      logging.info("-" * 60)
      logging.info("Conduction band minimum at high-symmetry points:")
      for label, k_idx in zip(path_labels, k_label_positions, strict=False):
        cond_ev = all_eigs_ev[k_idx, conduction_idx]
        val_ev = all_eigs_ev[k_idx, valence_idx]
        logging.info("  %s (k=%d): VB=%.5f eV, CB=%.5f eV", label, k_idx, val_ev, cond_ev)
  elif path_mode and k_label_positions is not None and path_labels is not None:
    logging.info("-" * 60)
    logging.info("Eigenvalue range at high-symmetry points (eV vs E_F):")
    for label, k_idx in zip(path_labels, k_label_positions, strict=False):
      lo = float(np.min(all_eigs_ev[k_idx]))
      hi = float(np.max(all_eigs_ev[k_idx]))
      logging.info("  %s (k=%d): [%+.4f, %+.4f] eV", label, k_idx, lo, hi)

  logging.info("=" * 60)

  metrics = {
    "band_gap_eV": float(band_gap),
    "grid_shape_coarse": int(requested_n),
    "is_metal": bool(is_metal),
    "e_fermi_Ha": float(e_fermi),
  }

  if not path_mode and not is_metal:
    for label, eigs in results.items():
      cond_ev = (eigs[conduction_idx] - valence_max) * HARTREE2EV
      metrics[f"cond_{label}_eV"] = float(cond_ev)
  if _vq_record is not None:
    metrics["vext_quadrature"] = "projected"
    metrics["vext_nucleus"] = _vq_record.get("nucleus", "series")
    metrics["vext_point_points"] = _vq_record.get("point_points")
    metrics["vext_quad_shape"] = "x".join(str(n) for n in _vq_record["shape"])
    metrics["vext_E_ext_bands_Ha"] = _vq_record.get("E_ext_bands")
    metrics["vext_E_ext_minus_ground_state_Ha"] = _vq_record.get("E_ext_diff")
  metrics["density_symmetrized"] = bool(_rho_sym_record["symmetrized"])
  metrics["little_group_basis"] = bool(band_cfg.little_group_basis)
  if _lg_stats:
    metrics["little_group_basis_n_min"] = int(min(a for a, _ in _lg_stats))
    metrics["little_group_basis_n_max"] = int(max(a for a, _ in _lg_stats))
  metrics["density_sym_n_ops"] = _rho_sym_record["n_ops"]
  metrics["density_asymmetry_rel"] = _rho_sym_record["asymmetry_rel"]

  if explicit_klist is not None:
    _out_vertex_labels = [str(x) for x in explicit_klist.vertex_labels]
  else:
    _out_vertex_labels = [str(x) for x in ((path_labels if path_mode else k_labels) or [])]
  try:
    _npz_extra = {
      "k_source": str(k_mode_desc),
      "k_frac": np.asarray(k_points, dtype=np.float64),
      "k_distance": np.asarray(k_distance, dtype=np.float64),
      "k_ref_index": (np.asarray(k_ref_index, dtype=np.int64) if k_ref_index is not None
                      else np.full(len(k_points), -1, dtype=np.int64)),
      "vertex_indices": np.asarray(
        list(k_label_positions) if path_mode else list(range(len(k_points))), dtype=np.int64,
      ),
      "vertex_labels": np.asarray(_out_vertex_labels, dtype=str),
      "num_occupied_bands": int(valence_band_count),
      "num_electrons": int(num_e),
      "cell_rows_bohr": np.asarray(A_np, dtype=np.float64),
    }
  except Exception as _e_extra:
    logging.warning("[band_structure] npz scorer keys skipped: %s", _e_extra)
    _npz_extra = {}
  try:
    np.savez(
      ctx.output_dir / "band_structure.npz",
      eigs_Ha=np.asarray(all_eigs),
      eigs_eV=np.asarray(all_eigs_ev),
      k_points=np.asarray(k_points),
      k_path=str(band_cfg.k_path) if explicit_klist is None else str(k_mode_desc),
      k_labels=np.asarray(k_labels if k_labels is not None else [], dtype=object),
      e_fermi_Ha=float(e_fermi),
      band_gap_eV=float(band_gap),
      grid_shape_coarse=int(requested_n),
      num_bands=int(num_bands),
      **_npz_extra,
    )
    logging.info("[band_structure] saved raw band data to %s", ctx.output_dir / "band_structure.npz")
  except Exception as _e_npz:
    logging.warning("[band_structure] npz save failed: %s", _e_npz)

  try:
    import json as _json
    _vpos = list(k_label_positions) if path_mode else list(range(len(k_points)))
    _vlab = list(_out_vertex_labels)
    _vlab_at = {}
    for _lbl, _pos in zip(_vlab, _vpos, strict=False):
      _vlab_at.setdefault(int(_pos), _lbl)
    _kpts_out = []
    for _i in range(num_k):
      _kpts_out.append({
        "index": _i,
        "kfrac": [float(x) for x in np.asarray(k_points[_i], dtype=np.float64)],
        "distance": float(k_distance[_i]),
        "ref_index": (int(k_ref_index[_i]) if k_ref_index is not None and k_ref_index[_i] >= 0
                      else None),
        "full_index": (int(explicit_klist.full_index[_i]) if explicit_klist is not None else None),
        "label": _vlab_at.get(_i) or None,
        "n_occ": int(np.sum(all_eigs[_i] <= e_fermi + 1e-12)),
        "E_Ha": [float(x) for x in all_eigs[_i]],
      })
    _bands_doc = {
      "schema": "fdpw.bands.v1",
      "units": {"E_Ha": "Hartree, absolute (task gauge)", "distance": "1/bohr",
                "kfrac": "fractional, reciprocal basis of the rows of cell_rows_bohr"},
      "crystal": str(OmegaConf.select(bs_cfg, "system.crystal", default="")),
      "cell_rows_bohr": np.asarray(A_np, dtype=np.float64).tolist(),
      "k_source": k_mode_desc,
      "k_list_meta": (explicit_klist.meta if explicit_klist is not None else None),
      "num_k": int(num_k),
      "num_full_path": int(explicit_klist.num_full) if explicit_klist is not None else int(num_k),
      "num_bands": int(all_eigs.shape[1]),
      "num_electrons": int(num_e),
      "spin_restricted": bool(spin_restricted),
      "num_occupied_bands": int(valence_band_count) if not is_metal else None,
      "is_metal": bool(is_metal),
      "e_fermi_Ha": float(e_fermi),
      "band_gap_eV": float(band_gap),
      "grid_shape_coarse": int(requested_n),
      "load_gs_from": str(gs_path),
      "load_flow_from": str(flow_dir),
      "density_symmetrization": dict(_rho_sym_record),
      "little_group_basis": {
        "enabled": bool(band_cfg.little_group_basis),
        "n_basis_per_k": [int(a) for a, _ in _lg_stats],
        "n_little_group_per_k": [int(b) for _, b in _lg_stats],
      },
      "vertex_indices": [int(x) for x in _vpos],
      "vertex_labels": _vlab,
      "kpoints": _kpts_out,
    }
    (ctx.output_dir / "bands.json").write_text(_json.dumps(_bands_doc, indent=1))
    logging.info("[band_structure] saved %s (%d k-points)", ctx.output_dir / "bands.json", num_k)
  except Exception as _e_json:
    logging.warning("[band_structure] bands.json save failed: %s", _e_json)

  plot_path = None
  if band_cfg.plot and path_mode:
    plot_path = ctx.output_dir / "band_structure.png"
    import os as _os
    _run_tag = _os.environ.get("RUN_TAG", "")
    plot_title = (
      f"Band Structure: {band_cfg.k_path if explicit_klist is None else k_mode_desc}"
      f" ({'metal' if is_metal else 'insulator'})"
      f" — gap {float(band_gap):.3f} eV"
    )
    if _run_tag:
      plot_title = f"{_run_tag}\n{plot_title}"
    plot_band_structure(
      ks_eigs=all_eigs_ev,
      num_occupied=valence_band_count,
      save_path=plot_path,
      ylim=band_cfg.plot_ylim,
      title=plot_title,
      k_labels=path_labels,
      k_label_positions=k_label_positions,
    )

  artifacts = {
    "band_structure": metrics,
    "eigenvalues": all_eigs,
  }
  finalize_stage(
    ctx=ctx,
    stage_name="band_structure",
    artifacts=artifacts,
    log_filename="band_structure.log",
  )

  return metrics


@hydra.main(config_path="../../conf", config_name="band_structure/config", version_base=None)
def main(cfg: DictConfig):
  hydra_cfg = HydraConfig.get()

  ctx: SetupContext = setup_stage(
    cfg,
    task_name="band_structure",
    log_filename=f"{hydra_cfg.job.name}.log",
  )

  metrics = band_structure(ctx)

  print("\n" + "=" * 60)
  print("BAND STRUCTURE SUMMARY")
  print("=" * 60)
  print(f"Grid size N: {metrics['grid_shape_coarse']}")
  print(f"Band gap: {metrics['band_gap_eV']:.5f} eV")
  if "cond_G_eV" in metrics:
    print(f"Gamma: {metrics['cond_G_eV']:.5f} eV")
  if "cond_X_eV" in metrics:
    print(f"X: {metrics['cond_X_eV']:.5f} eV")
  if "cond_L_eV" in metrics:
    print(f"L: {metrics['cond_L_eV']:.5f} eV")
  print("=" * 60)


if __name__ == "__main__":
  main()
