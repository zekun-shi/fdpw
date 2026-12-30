"""Ground state of a crystal in a plane-wave basis on a coordinate map: the map is trained, transferred or the identity (Hydra program).
"""

import math
import os
import time

from dataclasses import replace
from functools import partial
from pathlib import Path

from jaxtyping import Array, Float

import flax.nnx as nnx
import hydra
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from absl import logging
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf

from fdpw import occupation as occ_module
from fdpw import operators as op, waves
from fdpw.crystal import make_crystal_from_config, proper_grid_size
from fdpw.grids import g_vectors as _g_vectors_for_ncpp
from fdpw.geometry import GeometryContext
from fdpw.grids import (
  Grids,
  build_fft_grids,
  g_vectors,
  make_frequency_mask,
  post_proc_r_grid,
)
from fdpw.initialization import (
  build_atomic_density,
  initial_potential_from_density,
  initialize_coefficients_from_density,
)
from fdpw.laplace_beltrami import get_lb_kernels, get_lb_kernels_fn, identity_lb_kernels, LBKernels, _fine_shape_for_dealias
from fdpw.potential import (
  compute_ewald_grid_alt,
  compute_ewald_grids,
  get_ewald_bw_analytic,
  nuclear_repulsion_energy_periodic,
  vext,
)
from fdpw.flow import assert_geometry_match, is_identity_flow_path, load_pretrained_flow
from fdpw._vendor.logging_utils import ensure_plain_absl_logging
from fdpw._vendor.solve import SolveState
from fdpw._vendor.io import SetupContext, finalize_stage, setup_stage


SOLVER_KINDS = ("scf_diis",)


def _cfg_flag(value) -> bool:
  """A config boolean that may arrive as a string from an override."""
  return str(value).strip().lower() in ("true", "1", "yes", "on")


def _snapped_coordinate_cutoff(ctx, crystal, dim, ratio, label):
  """r x basis E_cut, snapped to the midpoint between the two shells of |G|^2/2 around it.

  The coordinate cutoff of a map is a fraction r of the basis cutoff; snapping to the
  middle of a shell gap means rounding can neither add nor drop a shell. Shared by the
  invariant-potential map (invpot_ecut_ratio) and the Fourier map (fourier_ecut_ratio), so a
  Hamann baseline can sit at exactly the trained map's cutoff.
  """
  from fdpw.grids import snap_coordinate_cutoff

  if int(dim) != 3:
    raise ValueError(f"{label}_ecut_ratio: the coordinate cutoff is defined for 3D cells only")
  N = int(ctx.cfg.ground_state.fdpw.grid_shape_coarse)
  Eb_cfg = OmegaConf.select(ctx.cfg.ground_state, "fdpw.basis_ecut", default=None)
  ecut, d = snap_coordinate_cutoff(crystal.cell_vectors, N, ratio, basis_ecut=Eb_cfg, label=label)
  logging.info(
    "[ground_state] %s coordinate cutoff: r=%s x basis E_cut %.4f Ha = %.4f Ha, snapped to "
    "%.4f Ha (between shells %.4f and %.4f)", label, ratio, d["basis_ecut"], d["target"], ecut,
    d["shell_below"], d["shell_above"],
  )
  return ecut

def scf_diis_unsupported_reasons(
  *,
  num_kpts: int,
  optimize_occ: bool,
  finite_enabled: bool,
  truncate_to_coarse: bool,
  split_vext: bool,
  use_pw: bool,
  n_spin: int,
  geo_opt_enabled: bool,
  k_batch_size: int = 0,
) -> list[str]:
  """Why the density-mixing DIIS inner SCF cannot run this system.

  Empty list means `fdpw._vendor.fdpw_scf_inner` supports it.  This is the SINGLE
  predicate behind both spellings of the choice:

    dft.solver.kind=scf_diis  raises NotImplementedError when the list is
                              non-empty (an explicit request is never silently
                              downgraded),
    dft.solver.kind=auto      falls back to gradient_descent and logs the list.

  Keep the two callers on this function so the two paths cannot drift apart.
  """
  reasons: list[str] = []
  if optimize_occ:
    reasons.append("optimizable occupations")
  if k_batch_size and num_kpts > int(k_batch_size):
    reasons.append(f"fdpw.k_batch_size={int(k_batch_size)} < num_kpts={num_kpts}")
  if finite_enabled:
    reasons.append("finite systems")
  if truncate_to_coarse:
    reasons.append("truncate_to_coarse")
  if split_vext:
    reasons.append("split_vext_energy")
  if use_pw:
    reasons.append("debug.use_pw")
  if int(n_spin) != 1:
    reasons.append("spin-unrestricted")
  if geo_opt_enabled:
    reasons.append("geo_opt.enabled")
  return reasons


def scf_status(metrics: dict, *, solver_kind: str | None = None) -> dict:
  """Uniform, JSON-safe convergence record for ONE SCF solve.

  Both inner-solver families report the same keys -- `fdpw._vendor.solve` for the
  direct-minimization kinds, `fdpw._vendor.fdpw_scf_inner.run_scf_diis_inner` for the
  density-mixing DIIS -- so a harvest script reads ONE shape whatever ran:

    scf_converged        did this solve meet its convergence test?
    num_kpts             k-points solved (DIIS runner only)
    n_electrons          int rho |J| dxi of the accumulated density (DIIS runner only)
    scf_iters            iterations used
    scf_max_iters        the cap it was allowed (scf_iters == scf_max_iters and
                         not converged means it ran out of iterations)
    scf_stop_reason      "delta_tol" / "energy_window" / "diff_tol" / "max_steps"
    scf_density_residual the density residual reached (rho_delta)
    scf_ks_residual      the Kohn-Sham residual reached (ks_res)

  A missing key becomes NaN / -1 / "unknown" rather than null, so every record is
  filterable and no downstream `float()` blows up.
  """
  def _f(key: str) -> float:
    v = metrics.get(key)
    if v is None:
      return float("nan")
    try:
      return float(np.real(np.asarray(v)))
    except (TypeError, ValueError):
      return float("nan")

  def _i(key: str) -> int:
    v = metrics.get(key)
    if v is None:
      return -1
    try:
      return int(np.asarray(v))
    except (TypeError, ValueError):
      return -1

  def _pref(explicit: str, fallback: str) -> float:
    v = _f(explicit)
    return v if np.isfinite(v) else _f(fallback)

  conv = metrics.get("scf_converged")
  out = {
    "scf_converged": bool(int(np.asarray(conv))) if conv is not None else False,
    "scf_iters": _i("scf_iters"),
    "scf_max_iters": _i("scf_max_iters"),
    "scf_stop_reason": str(metrics.get("scf_stop_reason", "unknown")),
    "scf_density_residual": _pref("scf_density_residual", "rho_delta"),
    "scf_ks_residual": _pref("scf_ks_residual", "ks_res"),
  }
  if "num_kpts" in metrics:
    out["num_kpts"] = _i("num_kpts")
  if "n_electrons" in metrics:
    out["n_electrons"] = _f("n_electrons")
  if solver_kind is not None:
    out["solver_kind_resolved"] = str(solver_kind)
  return out


def ground_state_energy(ctx: SetupContext):
  ensure_plain_absl_logging()

  if ctx.cfg.ground_state.dft.solver.kind.lower() not in SOLVER_KINDS:
    raise NotImplementedError(
      f"Unsupported DFT solver kind: {ctx.cfg.ground_state.dft.solver.kind}"
    )

  for option in ("system.finite_enabled", "geo_opt.enabled", "flow_adapt.pretrain_to_af",
                 "fdpw.irreducible_points", "fdpw.vext_direct_sum", "flow_adapt.k_probe.enabled",
                 "flow_adapt.jac_floor_mu", "flow_adapt.logdet_bar_mu", "flow_adapt.spec_tail_mu",
                 "flow_adapt.elastic_mu", "flow_adapt.sym_mu", "flow_adapt.w_anchor",
                 "flow_adapt.metric_ecut_frac", "flow_adapt.descent_rate", "flow_adapt.shear_mu",
                 "flow_adapt.vol_mu", "flow_adapt.w_identity", "flow_adapt.w_tr_g",
                 "flow_adapt.bfgs_warmup_outer", "flow_adapt.resume_from", "fdpw.pre_fit_poisson"):
    if OmegaConf.select(ctx.cfg.ground_state, option, default=False):
      raise ValueError(f"Unsupported option for periodic SCF: {option}")
  if str(OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.mode", default="alternating")) != "alternating":
    raise ValueError("Use alternating map updates")
  crystal = make_crystal_from_config(ctx.cfg.ground_state)

  dim = OmegaConf.select(ctx.cfg.ground_state, "system.dim", default=3)
  requested_n = int(ctx.cfg.ground_state.fdpw.grid_shape_coarse)
  grid_shape_coarse = proper_grid_size((requested_n,) * dim)
  logging.info(
    "[ground_state] coarse grid requested N=%d -> using shape=%s",
    requested_n,
    tuple(int(x) for x in grid_shape_coarse),
  )

  flow_dir = OmegaConf.select(ctx.cfg.ground_state, "load_flow_from", default=None)
  if not flow_dir:
    raise ValueError("load_flow_from must be set. Select identity or provide the map file from the ground-state calculation.")

  if str(flow_dir) == "identity":
    from fdpw.flow import IdentityFlow
    flow_model = IdentityFlow(crystal.cell_vectors)
    graphdef, params, others = nnx.split(flow_model, nnx.Param, ...)
  elif str(flow_dir) == "invpot":
    from fdpw.invpot_flow import InvariantPotentialFlow

    ip_ecut = float(OmegaConf.select(ctx.cfg.ground_state, "invpot_ecut", default=8.0))
    _ip_ratio = OmegaConf.select(ctx.cfg.ground_state, "invpot_ecut_ratio", default=None)
    if _ip_ratio is not None:
      ip_ecut = _snapped_coordinate_cutoff(ctx, crystal, dim, _ip_ratio, "invpot")
    _ip_theta_max = OmegaConf.select(ctx.cfg.ground_state, "invpot_theta_max", default=None)
    ip_hidden = int(OmegaConf.select(ctx.cfg.ground_state, "invpot_hidden", default=0))
    ip_layers = int(OmegaConf.select(ctx.cfg.ground_state, "invpot_layers", default=1))
    _ip_force_deep = bool(OmegaConf.select(ctx.cfg.ground_state, "invpot_force_deep", default=False))
    _ip_ops = str(OmegaConf.select(ctx.cfg.ground_state, "invpot_ops", default="auto"))
    _ip_class = str(OmegaConf.select(ctx.cfg.ground_state, "invpot_class", default="capped")).lower()
    if _ip_class not in ("capped", "layered"):
      raise ValueError(f"ground_state.invpot_class: must be capped or layered, got {_ip_class!r}")
    if _ip_class == "layered" and (_ip_force_deep or ip_hidden or _ip_theta_max is not None):
      raise ValueError("ground_state.invpot_class=layered excludes invpot_force_deep, invpot_hidden and invpot_theta_max")
    if (ip_layers > 1 or _ip_force_deep) and _ip_class == "capped":
      from fdpw.invpot_flow import DeepInvariantPotentialFlow

      ip_delta = float(OmegaConf.select(ctx.cfg.ground_state, "invpot_delta", default=0.05))
      _ip_cap_mode = str(OmegaConf.select(
        ctx.cfg.ground_state, "invpot_cap_mode", default="normalize"
      )).lower()
      flow_model = DeepInvariantPotentialFlow(
        event_shape=(dim,),
        cell_vectors=jnp.asarray(crystal.cell_vectors),
        atom_positions=jnp.asarray(crystal.positions),
        atom_charges=jnp.asarray(crystal.charges),
        ecut_flow=ip_ecut,
        n_layers=ip_layers,
        delta=ip_delta,
        trainable=True,
        ops=_ip_ops,
        cap_mode=_ip_cap_mode,
      )
      _ip_rand = OmegaConf.select(ctx.cfg.ground_state, "invpot_init_random", default=None)
      if _ip_rand is not None:
        _u = float(_ip_rand.cap_usage)
        if not 0.0 <= _u < 1.0:
          raise ValueError(f"invpot_init_random.cap_usage must be in [0, 1), got {_u}")
        _rng_ip = np.random.default_rng(int(OmegaConf.select(_ip_rand, "seed", default=0)))
        _kap = np.asarray(flow_model.kappa.value)
        _v = np.zeros((ip_layers, flow_model.n_star))
        for _l in range(ip_layers):
          _d = _rng_ip.normal(size=flow_model.n_star)
          _d /= np.linalg.norm(_d)
          _Sd = float(np.sum(np.abs(_d) * _kap))
          if _ip_cap_mode == "project":
            _v[_l] = _u * (1.0 - ip_delta) / _Sd * _d * _kap
          else:
            _v[_l] = _u * (1.0 - ip_delta) / ((1.0 - _u) * _Sd) * _d
        flow_model.theta_raw.value = jnp.asarray(_v)
        logging.info(
          "[ground_state] invpot random start: cap usage %.3f per layer (seed %s)",
          _u, OmegaConf.select(_ip_rand, "seed", default=0),
        )
      graphdef, params, others = nnx.split(flow_model, nnx.Param, ...)
      logging.info(
        "[ground_state] created DeepInvariantPotentialFlow ecut=%.2f n_star=%d "
        "layers=%d delta=%.3f n_params=%d n_ops=%d cap_mode=%s (certified caps + "
        "equivariance passed)",
        ip_ecut, flow_model.n_star, ip_layers, ip_delta, flow_model.n_params,
        flow_model._n_ops, flow_model.cap_mode,
      )
    else:
      flow_model = InvariantPotentialFlow(
        event_shape=(dim,),
        cell_vectors=jnp.asarray(crystal.cell_vectors),
        atom_positions=jnp.asarray(crystal.positions),
        atom_charges=jnp.asarray(crystal.charges),
        ecut_flow=ip_ecut,
        trainable=True,
        theta_max=float(_ip_theta_max) if _ip_theta_max is not None else None,
        hidden=ip_hidden,
        ops=_ip_ops,
      )
      _ip_n_star, _ip_n_ops = flow_model.n_star, flow_model._n_ops
      if ip_layers > 1:
        from fdpw.invpot_flow import LayeredPotentialFlow

        flow_model = LayeredPotentialFlow.from_one_layer(flow_model, ip_layers)
      graphdef, params, others = nnx.split(flow_model, nnx.Param, ...)
      logging.info(
        "[ground_state] created %s ecut=%.2f n_star=%d layers=%d hidden=%d "
        "n_params=%d n_ops=%d (equivariance self-check passed)",
        type(flow_model).__name__, ip_ecut, _ip_n_star, ip_layers, ip_hidden,
        sum(int(np.size(_x)) for _x in jax.tree.leaves(params)), _ip_n_ops,
      )

  elif str(flow_dir) == "analytic":
    from fdpw.analytic_flow import AnalyticFlow

    amplitude = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_A", default=0.5)
    a_range = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_a_range", default=None)
    b_decay = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_b_decay", default=None)
    c_decay = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_c_decay", default=None)
    kernel = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_kernel", default="gygi")

    per_species_A = OmegaConf.select(
      ctx.cfg.ground_state, "analytic_flow_per_species_A", default=None
    )
    per_atom_amplitudes = None
    if per_species_A is not None:
      per_species_dict = OmegaConf.to_container(per_species_A, resolve=True)
      per_atom_amplitudes = jnp.array([
        float(per_species_dict.get(s, amplitude)) for s in crystal.symbols
      ])
      logging.info("[ground_state] per-species amplitudes: %s -> %s",
                   per_species_dict, list(np.asarray(per_atom_amplitudes)))

    af_trainable = bool(OmegaConf.select(
      ctx.cfg.ground_state, "analytic_flow_trainable", default=False
    ))
    _filter_ecoord = OmegaConf.select(
      ctx.cfg.ground_state, "analytic_flow_fourier_filter_ecoord", default=None
    )
    _per_species_amp_max = OmegaConf.select(
      ctx.cfg.ground_state, "analytic_flow_per_species_amp_max", default=None
    )
    _amp_max_param = None
    if _per_species_amp_max is not None:
      _per_species_amp_max_dict = OmegaConf.to_container(_per_species_amp_max, resolve=True)
      _scalar_amp_max = float(OmegaConf.select(
        ctx.cfg.ground_state, "analytic_flow_amp_max", default=0.1
      ))
      _amp_max_param = jnp.array([
        float(_per_species_amp_max_dict.get(s, _scalar_amp_max)) for s in crystal.symbols
      ])
    else:
      _scalar_amp_max = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_amp_max", default=None)
      if _scalar_amp_max is not None:
        _amp_max_param = float(_scalar_amp_max)
    flow_model = AnalyticFlow(
      event_shape=(dim,),
      rngs=ctx.rngs,
      atom_positions=jnp.asarray(crystal.positions),
      cell_vectors=jnp.asarray(crystal.cell_vectors),
      amplitude=amplitude,
      a_range=a_range,
      b_decay=b_decay,
      c_decay=c_decay,
      kernel=kernel,
      per_atom_amplitudes=per_atom_amplitudes,
      flow_trainable=af_trainable,
      fourier_filter_ecoord=float(_filter_ecoord) if _filter_ecoord is not None else None,
      per_atom_amp_max=_amp_max_param,
    )
    graphdef, params, others = nnx.split(flow_model, nnx.Param, ...)
    logging.info(
      "[ground_state] created AnalyticFlow kernel=%s A=%.3f a_range=%s b_decay=%s c_decay=%s trainable=%s filter_ecoord=%s",
      kernel, amplitude, a_range, b_decay, c_decay, af_trainable, _filter_ecoord,
    )

  elif str(flow_dir) == "fourier":
    from fdpw.fourier_flow import FourierFlow, init_fourier_from_gygi

    fourier_ecut = float(OmegaConf.select(ctx.cfg.ground_state, "fourier_ecut", default=10.0))
    _ff_ratio = OmegaConf.select(ctx.cfg.ground_state, "fourier_ecut_ratio", default=None)
    if _ff_ratio is not None:
      fourier_ecut = _snapped_coordinate_cutoff(ctx, crystal, dim, _ff_ratio, "fourier")
    fourier_init = str(OmegaConf.select(ctx.cfg.ground_state, "fourier_init", default="gygi"))
    fourier_trainable = bool(OmegaConf.select(ctx.cfg.ground_state, "fourier_trainable", default=False))

    if fourier_init == "gygi":
      from fdpw.analytic_flow import AnalyticFlow

      amplitude = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_A", default=0.5)
      a_range = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_a_range", default=None)
      b_decay = OmegaConf.select(ctx.cfg.ground_state, "analytic_flow_b_decay", default=None)
      per_species_A = OmegaConf.select(
        ctx.cfg.ground_state, "analytic_flow_per_species_A", default=None
      )
      per_atom_amplitudes = None
      if per_species_A is not None:
        per_species_dict = OmegaConf.to_container(per_species_A, resolve=True)
        per_atom_amplitudes = jnp.array([
          float(per_species_dict.get(s, amplitude)) for s in crystal.symbols
        ])

      analytic = AnalyticFlow(
        event_shape=(dim,),
        rngs=ctx.rngs,
        atom_positions=jnp.asarray(crystal.positions),
        cell_vectors=jnp.asarray(crystal.cell_vectors),
        amplitude=amplitude,
        a_range=a_range,
        b_decay=b_decay,
        kernel="gygi",
        per_atom_amplitudes=per_atom_amplitudes,
      )
      proj_grid = proper_grid_size((requested_n * 2,) * dim)
      flow_model = init_fourier_from_gygi(
        analytic,
        cell_vectors=jnp.asarray(crystal.cell_vectors),
        ecut_flow=fourier_ecut,
        grid_shape=tuple(int(x) for x in proj_grid),
        trainable=fourier_trainable,
      )
      logging.info("[ground_state] created FourierFlow (Gygi-init) ecut=%.1f, n_G=%d, trainable=%s",
                   fourier_ecut, flow_model.G_flow.value.shape[0], fourier_trainable)
    else:
      _ff_coeffs_max = OmegaConf.select(
        ctx.cfg.ground_state, "fourier_coeffs_max", default=0.05
      )
      flow_model = FourierFlow(
        event_shape=(dim,),
        cell_vectors=jnp.asarray(crystal.cell_vectors),
        ecut_flow=fourier_ecut,
        trainable=fourier_trainable,
        coeffs_max=float(_ff_coeffs_max) if _ff_coeffs_max is not None else None,
      )
      logging.info("[ground_state] created FourierFlow (zero-init) ecut=%.1f, n_G=%d, coeffs_max=%s",
                   fourier_ecut, flow_model.G_flow.value.shape[0], _ff_coeffs_max)

    _ff_sym = bool(OmegaConf.select(
      ctx.cfg.ground_state, "fourier_symmetrize", default=False))
    if _ff_sym:
      from fdpw.symmetrized_flow import SymmetrizedFlow
      from fdpw.invpot_flow import resolve_space_group_ops
      _sW, _stau = resolve_space_group_ops(
        np.asarray(crystal.cell_vectors),
        np.asarray(crystal.positions),
        np.asarray(crystal.charges),
        ops=str(OmegaConf.select(ctx.cfg.ground_state, "invpot_ops", default="auto")),
      )
      flow_model = SymmetrizedFlow(
        flow_model, np.asarray(crystal.cell_vectors), _sW, _stau)
      logging.info(
        "[ground_state] FourierFlow wrapped in SymmetrizedFlow: %d space-group ops",
        _sW.shape[0])

    graphdef, params, others = nnx.split(flow_model, nnx.Param, ...)
  else:
    repo_root = Path(get_original_cwd())
    flow_path = Path(flow_dir).expanduser()
    if not flow_path.is_absolute():
      flow_path = (repo_root / flow_path).resolve()

    graphdef, params, others, saved_cfg_dict = load_pretrained_flow(
      flow_path, ctx.rngs, crystal=crystal
    )
    _geom_assert = bool(OmegaConf.select(
      ctx.cfg.ground_state, "load_flow_geometry_assert", default=True
    ))
    if not is_identity_flow_path(flow_path):
      if _geom_assert:
        assert_geometry_match(saved_cfg_dict, crystal)
      else:
        logging.warning(
          "[ground_state] load_flow_geometry_assert=false: using the map from %s at a "
          "DIFFERENT geometry. Intended only for frozen-map tests.", flow_path,
        )
    logging.info("[ground_state] loaded flow from %s", flow_path)

  flow_model = nnx.merge(graphdef, params, others)

  _frame_check = str(OmegaConf.select(
    ctx.cfg.ground_state, "invpot_frame_check", default="warn"
  )).lower()
  if _frame_check not in ("warn", "error", "off"):
    raise ValueError(f"ground_state.invpot_frame_check must be warn, error or off; got {_frame_check!r}")
  _symmetric_flow = str(flow_dir) == "invpot" or bool(OmegaConf.select(
    ctx.cfg.ground_state, "fourier_symmetrize", default=False))
  _frame_info = {}
  if _symmetric_flow and not bool(OmegaConf.select(
      ctx.cfg.ground_state, "system.finite_enabled", default=False)) and _frame_check != "off":
    from fdpw.invpot_flow import ops_digest, resolve_space_group_ops, vext_frame_residual
    _ops_spec = str(OmegaConf.select(ctx.cfg.ground_state, "invpot_ops", default="auto"))
    _fW, _ftau = resolve_space_group_ops(
      np.asarray(crystal.cell_vectors), np.asarray(crystal.positions),
      np.asarray(crystal.charges), ops=_ops_spec,
    )
    _res = vext_frame_residual(
      np.asarray(crystal.cell_vectors), np.asarray(crystal.positions),
      np.asarray(crystal.charges), _fW, _ftau,
    )
    _frame_info = {"invpot_ops": _ops_spec, "n_ops": int(_fW.shape[0]),
                   "ops_digest": ops_digest(_fW, _ftau), "vext_frame_residual": float(_res)}
    _msg = (
      "[ground_state] symmetry frame: invpot_ops=%s n_ops=%d digest=%s "
      "V_ext invariance residual=%.2e" % (
        _ops_spec, _frame_info["n_ops"], _frame_info["ops_digest"], _res)
    )
    if _res > 1e-8:
      _msg += " (V_ext is NOT invariant under the flow's ops; use ground_state.invpot_ops=layout)"
      if _frame_check == "error":
        raise ValueError(_msg)
      logging.warning(_msg)
    else:
      logging.info(_msg)

  if bool(OmegaConf.select(ctx.cfg.ground_state, "ncpp.enabled", default=False)) and (
    _frame_check == "error"
  ):
    _fr = (np.asarray(crystal.positions, dtype=np.float64)
           @ np.linalg.inv(np.asarray(crystal.cell_vectors, dtype=np.float64)))
    _z = np.asarray(crystal.charges)
    _inv_ok = all(
      any(_z[b] == _z[a] and np.allclose(((-_fr[a] - _fr[b]) + 0.5) % 1.0 - 0.5, 0.0, atol=1e-6)
          for b in range(len(_fr)))
      for a in range(len(_fr))
    )
    if not _inv_ok:
      raise ValueError(
        "NCPP on a cell that is not symmetric about the origin: the pseudopotential and "
        "nuclear frames are not guaranteed to coincide. Use an origin-centred cell "
        "(for diamond, xyz/diamond.xyz)."
      )

  lb_start_time = time.perf_counter()
  dealias_method = OmegaConf.select(ctx.cfg.ground_state, "fdpw.dealias_method", default="double")

  kinetic_dealias = bool(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.kinetic_dealias", default=False)
  )
  kinetic_col_chunk = int(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.kinetic_col_chunk", default=0) or 0
  )
  density_col_chunk_cfg = int(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.density_col_chunk", default=0) or 0
  )
  _kin_dealias_cfg = OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.kinetic_dealias_method", default=None
  )
  kin_dealias_method = (
    (str(_kin_dealias_cfg) if str(_kin_dealias_cfg).strip() not in ("", "None", "null") else dealias_method)
    if kinetic_dealias else None
  )
  ncpp_nonlocal_dealias = bool(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.ncpp_nonlocal_dealias", default=False)
  )
  _nl_grid = "fine" if ncpp_nonlocal_dealias else "coarse"
  ncpp_beta_realspace = bool(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.ncpp_beta_realspace", default=False)
  )

  from fdpw.laplace_beltrami import kin_shape_for_dealias as _kin_shape_for
  _kin_grid_shape = (
    None if kin_dealias_method is None
    else _kin_shape_for(tuple(grid_shape_coarse), dealias_method, kin_dealias_method)
  )
  if kinetic_dealias:
    logging.info(
      "[ground_state] kinetic_dealias=ON: kinetic quadrature on %s (density fine grid %s), "
      "exact A' on the quadrature grid",
      str(_kin_shape_for(tuple(grid_shape_coarse), dealias_method, kin_dealias_method)),
      str(_fine_shape_for_dealias(tuple(grid_shape_coarse), dealias_method)),
    )

  _fg_cfg = _fg_diag = None
  _fg_node = OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.fold_guard", default=None)
  if _fg_node is not None:
    from fdpw.fold_guard import (
      fold_guard_config as _fold_guard_config,
      fold_guard_points as _fold_guard_points,
      fold_verdict as _fold_verdict,
      is_one_layer_gradient_map as _is_one_layer_gradient_map,
      make_fold_metrics_fn as _make_fold_metrics_fn,
    )

    _fg_cfg = _fold_guard_config(
      OmegaConf.to_container(_fg_node, resolve=True) if OmegaConf.is_config(_fg_node) else _fg_node
    )
  _fg_enabled = _fg_cfg is not None
  if _fg_enabled:
    _fg_one_layer = bool(_is_one_layer_gradient_map(flow_model))
    _fg_test = "lambda_min" if _fg_one_layer else "sigma_min"
    _fg_fine = tuple(int(n) for n in _fine_shape_for_dealias(
      tuple(int(n) for n in grid_shape_coarse), dealias_method
    ))
    _fg_xi = _fold_guard_points(grid_shape_coarse, dealias_method)
    _fg_J0 = jnp.asarray(crystal.cell_vectors, dtype=jnp.float64) / (2.0 * jnp.pi)
    _fg_gd, _fg_p0, _fg_ot = nnx.split(flow_model, nnx.Param, ...)
    _fg_metrics_fn = _make_fold_metrics_fn(
      _fg_gd, _fg_ot, _fg_xi, _fg_J0, one_layer=_fg_one_layer
    )
    _fg_cache = {"params": None, "rec": None}
    _fg_state = {"consecutive": 0}
    _fg_diag = {
      "enabled": True,
      "settings": {
        **_fg_cfg.to_dict(),
        "test": _fg_test,
        "one_layer": _fg_one_layer,
        "grid": list(_fg_fine),
        "dealias_method": str(dealias_method),
        "n_points": int(_fg_xi.shape[0]),
      },
      "frozen": not bool(OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.enabled", default=False)),
      "startup": None,
      "startup_projection": None,
      "resume": None,
      "n_checks": 0,
      "n_backtracked": 0,
      "n_rejected": 0,
      "n_best_vetoed": 0,
      "consecutive_rejections": 0,
      "stopped": False,
      "events": [],
      "per_cycle": [],
      "min_installed": {"detL_min": None, "lam_min": None, "sigma_min": None},
      "best": None,
      "final_map": None,
    }

    def _fold_check(fp, *, where):
      """Fold-guard verdict of the map with parameters fp (always evaluated)."""
      _t0_fg = time.perf_counter()
      _m_fg = jax.device_get(_fg_metrics_fn(fp))
      rec = _fold_verdict(_m_fg, _fg_cfg, one_layer=_fg_one_layer)
      rec["where"] = str(where)
      rec["wall_s"] = time.perf_counter() - _t0_fg
      _fg_diag["n_checks"] += 1
      logging.info(
        "[fold_guard] %s: det L in [%.4e, %.4e], lambda_min=%s, sigma in [%.4f, %.4f] -> %s (%.1fs)",
        rec["where"], rec["detL_min"], rec["detL_max"],
        ("%.4f" % rec["lam_min"]) if rec["lam_min"] is not None else "n/a",
        rec["sigma_min"], rec["sigma_max"],
        ("ok" if not rec["reason"] else "RECORDED, NOT REFUSED: " + rec["reason"]) if rec["ok"]
        else "FAIL: " + rec["reason"], rec["wall_s"],
      )
      return rec

    def _fg_verdict_of(fp, *, where):
      """The cached verdict when fp is the map last checked (object identity), else a check."""
      if _fg_cache["params"] is fp and _fg_cache["rec"] is not None:
        return _fg_cache["rec"]
      rec = _fold_check(fp, where=where)
      _fg_cache["params"], _fg_cache["rec"] = fp, rec
      return rec

    def _fg_public():
      """The JSON-safe fold-guard record (flow_adapt.json, checkpoint)."""
      import json as _json_fg

      return _json_fg.loads(_json_fg.dumps(_fg_diag, default=float))

    logging.info(
      "[fold_guard] enabled: %s test (one-layer gradient map: %s), det L > %g and %s >= %g on "
      "the %s density grid %s (%d points); %d backtracks, lr decay %g, stop after %d "
      "consecutive rejected cycles",
      _fg_test, _fg_one_layer, _fg_cfg.det_floor, _fg_test, _fg_cfg.sigma_floor,
      str(dealias_method), str(_fg_fine), int(_fg_xi.shape[0]), _fg_cfg.max_backtracks,
      _fg_cfg.lr_decay, _fg_cfg.max_rejections,
    )
    if str(flow_dir) != "identity":
      _fg_rec0 = _fold_check(_fg_p0, where="startup")
      _fg_diag["startup"] = _fg_rec0
      from fdpw.fold_guard import (
        is_linear_one_layer_map as _fg_is_linear,
        warm_start_scale as _fg_warm_start_scale,
      )
      _lam0 = _fg_rec0["lam_min"]
      if (
        not _fg_rec0["ok"]
        and not _fg_diag["frozen"]
        and _fg_cfg.warm_start_min_scale < 1.0
        and _fg_one_layer
        and _fg_is_linear(flow_model)
        and _lam0 is not None and math.isfinite(float(_lam0)) and 0.0 < float(_lam0)
        and float(_fg_rec0["detL_min"]) > _fg_cfg.det_floor
      ):
        _s_ws = _fg_warm_start_scale(float(_lam0), _fg_cfg.sigma_floor)
        if _s_ws >= _fg_cfg.warm_start_min_scale:
          _fg_p_ws = jtu.tree_map(lambda v: v * _s_ws, _fg_p0)
          _fg_rec_ws = _fold_check(_fg_p_ws, where=f"startup projected (s={_s_ws:.8f})")
          _fg_diag["startup_projection"] = {
            "scale": float(_s_ws),
            "min_scale": float(_fg_cfg.warm_start_min_scale),
            "lam_min_before": float(_lam0),
            "lam_min_after": _fg_rec_ws["lam_min"],
            "detL_min_before": float(_fg_rec0["detL_min"]),
            "detL_min_after": _fg_rec_ws["detL_min"],
            "ok": bool(_fg_rec_ws["ok"]),
            "source": str(flow_dir),
          }
          if _fg_rec_ws["ok"]:
            nnx.update(flow_model, _fg_p_ws)
            _fg_p0, _fg_rec0 = _fg_p_ws, _fg_rec_ws
            logging.warning(
              "[fold_guard] warm start %s: lambda_min %.6f < sigma_floor %g on this grid; "
              "scaled toward the identity by s = %.8f (lambda_min now %.6f)",
              flow_dir, float(_lam0), _fg_cfg.sigma_floor, _s_ws, float(_fg_rec_ws["lam_min"]),
            )
        else:
          _fg_diag["startup_projection"] = {
            "scale": float(_s_ws), "min_scale": float(_fg_cfg.warm_start_min_scale),
            "lam_min_before": float(_lam0), "ok": False, "source": str(flow_dir),
            "reason": "needs s below warm_start_min_scale",
          }
      elif (
        not _fg_rec0["ok"]
        and not _fg_diag["frozen"]
        and _fg_cfg.warm_start_min_scale < 1.0
        and not _fg_one_layer
        and float(_fg_rec0["detL_min"]) > _fg_cfg.det_floor
      ):
        from fdpw.fold_guard import is_layered_potential_map as _fg_is_layered
        from fdpw.fold_guard import is_linear_fourier_map as _fg_is_fourier
        from fdpw.fold_guard import warm_start_bisect as _fg_bisect

        if _fg_is_fourier(flow_model) or _fg_is_layered(flow_model):
          _ws_recs = {}

          def _ws_passes(sc):
            _ws_recs[sc] = _fold_check(jtu.tree_map(lambda v: v * sc, _fg_p0),
                                       where=f"startup bisection (s={sc:.8f})")
            return bool(_ws_recs[sc]["ok"])

          _s_ws, _n_ws = _fg_bisect(_ws_passes, float(_fg_cfg.warm_start_min_scale))
          _fg_diag["startup_projection"] = {
            "method": "bisection", "scale": None if _s_ws is None else float(_s_ws),
            "min_scale": float(_fg_cfg.warm_start_min_scale), "n_checks": int(_n_ws),
            "sigma_min_before": float(_fg_rec0["sigma_min"]),
            "detL_min_before": float(_fg_rec0["detL_min"]),
            "ok": _s_ws is not None, "source": str(flow_dir),
          }
          if _s_ws is None:
            _fg_diag["startup_projection"]["reason"] = "fails at warm_start_min_scale"
          else:
            _fg_rec_ws = _ws_recs[_s_ws]
            _fg_diag["startup_projection"].update(
              sigma_min_after=_fg_rec_ws["sigma_min"], detL_min_after=_fg_rec_ws["detL_min"])
            _fg_p_ws = jtu.tree_map(lambda v: v * _s_ws, _fg_p0)
            nnx.update(flow_model, _fg_p_ws)
            _fg_p0, _fg_rec0 = _fg_p_ws, _fg_rec_ws
            logging.warning(
              "[fold_guard] warm start %s: sigma_min %.6f < sigma_floor %g on this grid; "
              "scaled toward the identity by s = %.8f (bisection, %d checks; sigma_min now %.6f)",
              flow_dir, float(_fg_diag["startup_projection"]["sigma_min_before"]),
              _fg_cfg.sigma_floor, _s_ws, _n_ws, float(_fg_rec_ws["sigma_min"]),
            )
      _fg_cache["params"], _fg_cache["rec"] = _fg_p0, _fg_rec0
      if not _fg_rec0["ok"]:
        raise ValueError(
          f"[fold_guard] the start-up map ({flow_dir}, {type(flow_model).__name__}) fails the "
          f"fold guard: {_fg_rec0['reason']} (det L in [{_fg_rec0['detL_min']:.4e}, "
          f"{_fg_rec0['detL_max']:.4e}], lambda_min "
          f"{('%.4f' % _fg_rec0['lam_min']) if _fg_rec0['lam_min'] is not None else 'n/a'}, "
          f"sigma_min {_fg_rec0['sigma_min']:.4f}). A constructed prior must be invertible "
          f"with margin (examples/make_analytical_map.py --check-invertible); lower its amplitude."
        )

  if str(flow_dir) == "identity":
    K = identity_lb_kernels(
      grid_shape_coarse, crystal.cell_vectors, dealias_method,
      kin_dealias_method=kin_dealias_method,
    )
  else:
    K = get_lb_kernels(
      flow=flow_model,
      grid_shape=grid_shape_coarse,
      dealias_method=dealias_method,
      kin_dealias_method=kin_dealias_method,
    )
  lb_dur_ms = (time.perf_counter() - lb_start_time) * 1000
  logging.info(f"[ground_state] computed LB kernels in {lb_dur_ms:.2f}ms")

  if logging.vlog_is_on(1):
    logging.info(
      "LB grids: coarse=%s fine=%s",
      str(tuple(K.grid_shape_coarse)),
      str(tuple(K.grid_shape_fine)),
    )

  G_grid_coarse, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim)

  grid = Grids(
    xi_grid=None,
    r_grid=K.R,
    G_grid_coarse=G_grid_coarse,
    G_grid_fine=G_grid_fine,
    R_ewald_grid=None,
    G_ewald_grid=None,
  )

  A = jnp.asarray(crystal.cell_vectors)
  positions = jnp.asarray(crystal.positions)
  charges = jnp.asarray(crystal.charges)

  G_grid_phys = g_vectors(np.asarray(A), tuple(K.grid_shape_coarse))

  G_flat = np.asarray(G_grid_phys).reshape(-1, dim)
  G2_max = float(np.max(np.sum(G_flat**2, axis=-1)))
  ecut_ha = G2_max / 2.0
  ecut_ry = ecut_ha * 2.0
  logging.info(
    "[ground_state] PW cutoff: E_cut = %.1f Ry (%.1f Ha)  [grid N=%s]",
    ecut_ry, ecut_ha, tuple(int(x) for x in K.grid_shape_coarse),
  )

  finite_enabled = OmegaConf.select(ctx.cfg.ground_state, "system.finite_enabled", default=False)
  truncate_to_coarse = bool(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.truncate_to_coarse", default=False)
  )

  _fold_mode = str(OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.r_grid_fold", default="uniform"
  )).lower()
  from fdpw.grids import set_r_grid_fold_mode as _set_fold
  _set_fold(_fold_mode)
  logging.info("[ground_state] real-space grid fold mode: %s", _fold_mode)

  _hb_mode = str(OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.hartree_background", default="xi_uniform"
  )).lower()
  from fdpw.poisson import set_hartree_background as _set_hb
  _set_hb(_hb_mode)
  logging.info("[ground_state] Hartree neutralizing background: %s", _hb_mode)
  _ppp = bool(OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.poisson_project_precond", default=False
  ))
  from fdpw.poisson import set_poisson_project_precond as _set_ppp
  _set_ppp(_ppp)
  logging.info("[ground_state] Poisson projected preconditioner: %s", _ppp)
  _pip = _cfg_flag(OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.poisson_index_projection", default=False
  ))
  from fdpw.poisson import set_poisson_index_projection as _set_pip
  _set_pip(_pip)
  logging.info("[ground_state] Poisson reality projection by index reversal: %s", _pip)

  _nufft_eps_cfg = OmegaConf.select(ctx.cfg.ground_state, "fdpw.nufft_eps", default=None)
  from fdpw.potential import set_nufft_eps as _set_ne
  _set_ne(None if _nufft_eps_cfg is None else float(_nufft_eps_cfg))
  logging.info("[ground_state] NUFFT tolerance: %s", _nufft_eps_cfg if _nufft_eps_cfg is not None else "1e-6")

  r_flat = (
    K.R_coarse.reshape(-1, K.R_coarse.shape[-1])
    if truncate_to_coarse
    else K.R.reshape(-1, K.R.shape[-1])
  )
  if not finite_enabled:
    _minc_pre = float(jnp.min(jnp.linalg.solve(A.T, r_flat.T).T))
    _r_flat_pre = r_flat
    r_flat = post_proc_r_grid(A, r_flat)
    _moved = np.asarray(jnp.linalg.norm(r_flat - _r_flat_pre, axis=-1))
    logging.info(
      "[ground_state] r-grid fold=%s: min reduced coord=%.6f, points moved=%d/%d, "
      "max move=%.4e Bohr",
      _fold_mode, _minc_pre, int((_moved > 1e-12).sum()), int(_moved.size),
      float(_moved.max()),
    )

  ewald_bw_vext = float(OmegaConf.select(ctx.cfg.ground_state, "fdpw.ewald_bw_vext", default=0.0))
  ewald_bw_nuc = float(OmegaConf.select(ctx.cfg.ground_state, "fdpw.ewald_bw_nuc", default=0.0))
  use_nufft = bool(OmegaConf.select(ctx.cfg.ground_state, "fdpw.use_nufft", default=True))

  _vext_gbox_factor = OmegaConf.select(ctx.cfg.ground_state, "fdpw.vext_gbox_factor", default=None)
  _vext_gshape = OmegaConf.select(ctx.cfg.ground_state, "fdpw.vext_gshape", default=None)

  _vext_quadrature = str(OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.vext_quadrature", default="pointwise"
  )).strip().lower()
  _vext_projected = False
  if _vext_quadrature != "pointwise":
    from fdpw.vext_recipe import VEXT_QUADRATURES

    if _vext_quadrature not in VEXT_QUADRATURES:
      raise ValueError(
        f"fdpw.vext_quadrature must be one of {VEXT_QUADRATURES}, got {_vext_quadrature!r}"
      )
    _vext_projected = _vext_quadrature == "projected"
  if _vext_projected:
    from fdpw.vext_recipe import projected_mode_blockers

    _vq_gauge_cfg = str(OmegaConf.select(
      ctx.cfg.ground_state, "fdpw.vext_gauge", default="xi_mean"
    )).lower()
    _vq_ncpp_on = bool(
      OmegaConf.select(ctx.cfg.ground_state, "ncpp.enabled", default=False)
      or OmegaConf.select(ctx.cfg.ground_state, "ground_state.ncpp.enabled", default=False)
      or OmegaConf.select(ctx.cfg, "ground_state.ncpp.enabled", default=False)
    )
    _vq_blockers = projected_mode_blockers(
      {
        "fdpw.split_vext_energy": bool(OmegaConf.select(
          ctx.cfg.ground_state, "fdpw.split_vext_energy", default=False)),
        "ncpp.enabled": _vq_ncpp_on,
        "system.finite_enabled": bool(finite_enabled),
        "fdpw.truncate_to_coarse": bool(truncate_to_coarse),
        "fdpw.anc.a": int(ctx.cfg.ground_state.fdpw.anc.a),
        "fdpw.vext_gauge": _vq_gauge_cfg,
        "flow_adapt.vext_use_nufft": OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.vext_use_nufft", default=True),
        "fdpw.use_nufft": bool(use_nufft),
        "geo_opt.enabled": bool(OmegaConf.select(
          ctx.cfg.ground_state, "geo_opt.enabled", default=False)),
        "fdpw.ewald_bw_vext": ewald_bw_vext,
        "fdpw.vext_gbox_factor": _vext_gbox_factor,
        "fdpw.vext_gshape": _vext_gshape,
        "fdpw.freq_mask_method": OmegaConf.select(
          ctx.cfg.ground_state, "fdpw.freq_mask_method", default="cubic"),
        "fdpw.r_grid_fold": _fold_mode,
        "dft.solver.kind": str(ctx.cfg.ground_state.dft.solver.kind),
        "flow_adapt.enabled": OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.enabled", default=False),
        "flow_adapt.mode": OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.mode", default="alternating"),
      },
      cell_vectors=np.asarray(A, dtype=np.float64),
      grid_shape_coarse=K.grid_shape_coarse, grid_shape_fine=K.grid_shape_fine,
    )
    if _vq_blockers:
      raise NotImplementedError(
        "fdpw.vext_quadrature=projected does not support: " + "; ".join(_vq_blockers)
      )

  _vext_nucleus = str(OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.vext_nucleus", default="series"
  )).strip().lower()
  if _vext_nucleus != "series":
    from fdpw.vext_point import VEXT_NUCLEI

    if _vext_nucleus not in VEXT_NUCLEI:
      raise ValueError(f"fdpw.vext_nucleus must be one of {VEXT_NUCLEI}, got {_vext_nucleus!r}")
    if not _vext_projected:
      raise ValueError(
        "fdpw.vext_nucleus=point is defined for fdpw.vext_quadrature=projected only (the near "
        "term is added to the projected field)"
      )
  _vext_point_mode = _vext_nucleus == "point"

  _vext_g_mask = None
  from fdpw.vext_recipe import resolve_vext_box

  _use_ewald_vext = bool(ewald_bw_vext and ewald_bw_vext > 0.0)
  G_grid_for_vext, _vext_g_mask, _vext_box, _vext_box_label = resolve_vext_box(
    A, K.grid_shape_coarse, K.grid_shape_fine, ewald=_use_ewald_vext,
    gbox_factor=_vext_gbox_factor, gshape=_vext_gshape,
  )
  if _use_ewald_vext:
    bandwidth = float(ewald_bw_vext)
    from fdpw.potential import translation_vectors

    lattice_norms = np.linalg.norm(A, axis=1)
    R_cutoff = float(np.sqrt(np.sum(lattice_norms**2)))
    R_ewald = translation_vectors(A, R_cutoff)
    logging.info(
      f"[ground_state] Ewald vext: bw={bandwidth:.4f}, "
      f"R_grid={R_ewald.shape[0]} points (R_cut={R_cutoff:.3f}), "
      f"G series: {_vext_box_label} (coarse {tuple(K.grid_shape_coarse)}, "
      f"fine {tuple(K.grid_shape_fine)})"
    )
  else:
    R_ewald = None
    bandwidth = None
    logging.info(f"[ground_state] Fourier vext: G series {_vext_box_label}")
  _vext_fourier_eval = None
  _vq_shape = None
  _vq_info: dict = {}
  if _vext_projected:
    from fdpw.invpot_flow import ops_digest as _ops_digest_vq
    from fdpw.invpot_flow import resolve_space_group_ops as _rsgo_vq
    from fdpw.potential import make_vext_fourier_with_analytic_grad
    from fdpw.vext_recipe import (
      project_vext as _project_vext,
      projected_soft_rule as _vq_projected_soft_rule,
      projected_vext_bytes as _vq_bytes,
      star_basis_k_flow as _vq_star_k_flow,
      vext_band_crop as _vq_band_crop,
      vext_continuum_mean as _vcm_vq,
      vext_quad_chunk as _vq_chunk_of,
      vext_quadrature_shape,
    )

    def _vq_py(v):
      """A plain Python value for the JSON records (numpy and jax scalars, arrays, tuples)."""
      if isinstance(v, (bool, np.bool_)):
        return bool(v)
      if isinstance(v, (int, np.integer)):
        return int(v)
      if isinstance(v, (float, np.floating)):
        return float(v)
      if isinstance(v, dict):
        return {str(k_): _vq_py(x_) for k_, x_ in v.items()}
      if isinstance(v, (list, tuple)):
        return [_vq_py(x_) for x_ in v]
      if hasattr(v, "__array__"):
        return _vq_py(np.asarray(v).tolist())
      return v

    _vq_A_np = np.asarray(A, dtype=np.float64)
    _vq_coarse_shape = tuple(int(x) for x in K.grid_shape_coarse)
    _vq_fine_shape = tuple(int(x) for x in K.grid_shape_fine)
    _vq_f = float(_vext_gbox_factor)

    _vq_cls = type(flow_model).__name__
    _vq_fa_on = bool(OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.enabled", default=False))
    _vq_delta_cfg = float(OmegaConf.select(ctx.cfg.ground_state, "invpot_delta", default=0.05))
    if str(flow_dir) == "identity" and not _vq_fa_on:
      _vq_n_layers, _vq_delta, _vq_k_flow = 0, _vq_delta_cfg, 0.0
      _vq_certified, _vq_kflow_src = True, "identity map (plane waves)"
    elif _vq_cls == "DeepInvariantPotentialFlow":
      _vq_n_layers = int(flow_model.n_layers)
      _vq_delta = float(getattr(flow_model, "_delta", _vq_delta_cfg))
      _vq_certified = True
      if str(flow_dir) == "invpot":
        _vq_k_flow = math.sqrt(2.0 * float(ip_ecut))
        _vq_kflow_src = "sqrt(2 invpot_ecut), invpot_ecut = %.6f Ha" % float(ip_ecut)
      else:
        _vq_k_flow = _vq_star_k_flow(np.asarray(A), np.asarray(flow_model.G_flow.value))
        _vq_kflow_src = (
          "the loaded map's star basis: sqrt of the midpoint between its outermost shell "
          "and the next (the invpot_ecut_ratio snap)"
        )
    else:
      _vq_n_layers = int(getattr(flow_model, "n_layers", 1) or 1)
      _vq_delta = _vq_delta_cfg
      _vq_gf = getattr(flow_model, "G_flow", None)
      _vq_k_flow = (
        float(np.max(np.linalg.norm(np.asarray(_vq_gf.value), axis=-1)))
        if _vq_gf is not None else 0.0
      )
      _vq_certified = False
      _vq_kflow_src = "largest |G| of the map's Fourier set" if _vq_gf is not None else "none"

    _vq_factor_raw = OmegaConf.select(ctx.cfg.ground_state, "fdpw.vext_quad_factor", default=None)
    _vq_factor = None if _vq_factor_raw is None else float(_vq_factor_raw)
    _vq_override = str(OmegaConf.select(
      ctx.cfg.ground_state, "fdpw.vext_quad_override", default=False
    )).strip().lower() in ("true", "1", "yes", "on")
    if not _vq_certified and _vq_factor is None:
      raise NotImplementedError(
        f"fdpw.vext_quadrature=projected: the {_vq_cls} map (load_flow_from={flow_dir}, "
        f"flow_adapt.enabled={_vq_fa_on}) has no certified stretch bound, so the soft rule of "
        "fdpw.vext_recipe.vext_quadrature_shape cannot choose M_V for it. Use the identity or "
        "the capped invariant-potential class (invpot with invpot_force_deep=true or "
        "invpot_layers > 1), or set an explicit fdpw.vext_quad_factor (fdpw.vext_quad_override "
        "is not needed for such maps: the soft rule is waived, the hard, band and symmetry "
        "rules still hold, and the canary and the M_V ladder audit the factor)."
      )
    _vq_soft_waived, _vq_soft_rule = _vq_projected_soft_rule(
      certified=_vq_certified, override=_vq_override, factor=_vq_factor,
    )

    _vq_ops_spec = str(OmegaConf.select(ctx.cfg.ground_state, "invpot_ops", default="auto"))
    _vq_ops_W, _vq_ops_tau = _rsgo_vq(
      _vq_A_np, np.asarray(positions), np.asarray(charges), ops=_vq_ops_spec,
    )
    _vq_ops_digest = _ops_digest_vq(np.asarray(_vq_ops_W), np.asarray(_vq_ops_tau))
    _vq_rule_kw = dict(
      n_layers=int(_vq_n_layers), delta=float(_vq_delta), k_flow=float(_vq_k_flow),
      ops_tau=np.asarray(_vq_ops_tau, dtype=np.float64),
    )
    _vq_shape, _vq_info = vext_quadrature_shape(
      _vq_A_np, _vq_coarse_shape, _vq_f, **_vq_rule_kw, factor=_vq_factor, override=_vq_soft_waived,
    )
    _vq_shape = tuple(int(x) for x in _vq_shape)
    _vq_info = _vq_py(dict(_vq_info))

    _vq_canary_tol = float(OmegaConf.select(
      ctx.cfg.ground_state, "fdpw.vext_quad_canary_tol", default=1e-5))
    _vq_canary_max_n = int(OmegaConf.select(
      ctx.cfg.ground_state, "fdpw.vext_quad_canary_every_rebuild_max_n", default=32))
    _vq_canary_every_rebuild = max(_vq_coarse_shape) <= _vq_canary_max_n
    _vq_canary_factor = max((m_ + n_) / n_ for m_, n_ in zip(_vq_shape, _vq_coarse_shape))
    _vq_canary_shape, _vq_canary_info = vext_quadrature_shape(
      _vq_A_np, _vq_coarse_shape, _vq_f, **_vq_rule_kw, factor=_vq_canary_factor, override=True,
    )
    _vq_canary_shape = tuple(int(x) for x in _vq_canary_shape)

    _vq_max_gb = OmegaConf.select(ctx.cfg.ground_state, "fdpw.vext_quad_max_gb", default=24.0)
    _vq_box_shape = tuple(int(x) for x in _vext_box)
    _vq_n_atoms = int(np.asarray(charges).shape[0])
    _vq_mem_gib = {
      "M_V=%s" % (_vq_shape,): _vq_bytes(_vq_shape, _vq_box_shape, _vq_n_atoms) / 2.0**30,
      "canary M_V'=%s" % (_vq_canary_shape,): (
        _vq_bytes(_vq_canary_shape, _vq_box_shape, _vq_n_atoms) / 2.0**30),
    }
    if _vq_max_gb is not None:
      _vq_over = {k_: v_ for k_, v_ in _vq_mem_gib.items() if v_ > float(_vq_max_gb)}
      if _vq_over:
        raise ValueError(
          "fdpw.vext_quadrature=projected: "
          + ", ".join("%s needs about %.1f GiB for one projection" % kv for kv in _vq_over.items())
          + f" with the f={_vq_f:g} sphere box {_vq_box_shape} (the map gradient about twice "
          f"that), above fdpw.vext_quad_max_gb={float(_vq_max_gb):g}. Lower "
          "fdpw.vext_quad_factor (the rules permitting), or raise fdpw.vext_quad_max_gb on a "
          "larger device."
        )

    if os.environ.get("FDPW_VEXT_QUAD_CHUNK", "").strip():
      _vq_chunk = int(_vq_chunk_of())
    else:
      from fdpw.laplace_beltrami import adaptive_point_chunk as _apc

      _vq_chunk = int(_apc(flow_model, int(_vq_chunk_of())))

    _vq_gauge_const = (
      float(_vcm_vq(charges, A, bandwidth=bandwidth, ewald=True, anc_a=-1))
      if _vq_gauge_cfg == "analytic" else 0.0
    )
    if _vext_point_mode:
      _vq_gauge_const = 0.0

    _vq_point = None
    _vq_point_canary = None
    _vq_lr_bw = float(bandwidth)
    if _vext_point_mode:
      from fdpw.vext_point import build_point_nucleus as _vq_build_point
      from fdpw.vext_point import point_settings_from_config as _vq_point_settings
      from fdpw.vext_recipe import basis_radius as _vq_basis_radius

      _vq_point_cfg = _vq_point_settings(
        lambda _p, _d: OmegaConf.select(ctx.cfg.ground_state, _p, default=_d)
      )
      _vq_point_kw = {k_: _vq_point_cfg[k_] for k_ in ("rc_h", "b1_dmin", "b1_h", "b2_dmin")}
      _vq_G_b = float(_vq_basis_radius(_vq_A_np, _vq_coarse_shape))
      _vq_point = _vq_build_point(
        _vq_A_np, np.asarray(positions), np.asarray(charges), _vq_coarse_shape,
        gbox_factor=_vq_f, G_b=_vq_G_b, order_scale=_vq_point_cfg["order_scale"], **_vq_point_kw,
      )
      _vq_point_canary = _vq_build_point(
        _vq_A_np, np.asarray(positions), np.asarray(charges), _vq_coarse_shape,
        gbox_factor=_vq_f, G_b=_vq_G_b,
        order_scale=_vq_point_cfg["order_scale"] * _vq_point_cfg["canary_order_scale"],
        **_vq_point_kw,
      )
      _vq_lr_bw = float(_vq_point.rc)
      _pi = _vq_point.info
      logging.info(
        "[ground_state] V_ext nucleus: POINT (fdpw.vext_point). Ewald rc=%.5f bohr (%.3g h, "
        "h=%.5f; f G_b rc=%.2f), chi = 1 inside b1=%.5f, 0 outside b2=%.5f bohr (d_min=%.5f); "
        "polar grid %d radial x %d angular = %d points per centre, %d in all (%d padded; "
        "canary %d); short-range images %d",
        _pi["rc"], _pi["rc_h"], _pi["h"], _pi["lr_truncation_x"], _pi["b1"], _pi["b2"],
        _pi["d_min"], _pi["n_radial"], _pi["n_angular"], _pi["points_per_centre"],
        _pi["n_points"], _pi["n_points_padded"], _vq_point_canary.info["n_points"],
        _pi["n_images"],
      )
    _vext_fourier_eval = make_vext_fourier_with_analytic_grad(
      A, charges, G_grid_for_vext, _vq_lr_bw, g_mask=_vext_g_mask,
    )

    def _vq_identity_r_fn(xi):
      """The identity map in the r_vectors convention (r = sum_i u_i a_i with xi = 2 pi u):
      the points identity_lb_kernels and the plane-wave V_ext use, with no flow pass."""
      return xi @ (A / (2.0 * jnp.pi))

    _VQ_POINT_DEFAULT = object()

    def _vq_project(r_fn, pos_in, sample_shape, fine_shape, *, vext_eval=None, gbox_factor=None,
                    point=_VQ_POINT_DEFAULT, orbits=None, point_orbits=None, direct=False):
      """Projected V_ext of the map r_fn on the density grid fine_shape (gauge removed).

      point: the point-nucleus spec (default: the production one, None in series mode); the
      canary passes its refined spec."""
      return _project_vext(
        r_fn, A, pos_in, charges,
        gbox_factor=_vq_f if gbox_factor is None else float(gbox_factor),
        grid_shape_coarse=_vq_coarse_shape,
        fine_shape=tuple(int(x) for x in fine_shape),
        sample_shape=tuple(int(x) for x in sample_shape),
        bandwidth=_vq_lr_bw, gauge_const=float(_vq_gauge_const),
        vext_eval=_vext_fourier_eval if vext_eval is None else vext_eval,
        chunk=_vq_chunk,
        point=_vq_point if point is _VQ_POINT_DEFAULT else point,
        orbits=orbits, point_orbits=point_orbits, direct=direct,
      )

    def _vq_project_once(r_fn, sample_shape, fine_shape, **kw):
      """One jitted _vq_project at the configured nuclei (start-up, final state, audit)."""
      return jax.jit(lambda _pos: _vq_project(r_fn, _pos, sample_shape, fine_shape, **kw))(positions)

    logging.info(
      "[ground_state] V_ext quadrature: projected. Sphere f=%g (|G| < f G_b), M_V=%s "
      "(%.4g x N; vext_quad_factor=%s); alias distance %.6f 1/bohr = %.4f G_b (G_b=%.6f "
      "1/bohr); plane-wave rule >= %.6g 1/bohr (margin %+.4f G_b), certified-stretch rule "
      ">= %.6g 1/bohr (margin %+.4f G_b%s). Map: %s, L=%d, delta=%.3f, k_flow=%.6f 1/bohr (%s); %d "
      "space-group ops (%s). Gauge constant %.6e Ha removed inside the projection.",
      _vq_f, _vq_shape, float(_vq_shape[0]) / float(_vq_coarse_shape[0]), _vq_factor,
      float(_vq_info.get("alias_distance", float("nan"))),
      float(_vq_info.get("alias_distance", float("nan"))) / float(_vq_info.get("G_b", float("nan"))),
      float(_vq_info.get("G_b", float("nan"))), float(_vq_info.get("required_hard", float("nan"))),
      float(_vq_info.get("margin_hard", float("nan"))), float(_vq_info.get("required_soft", float("nan"))),
      float(_vq_info.get("margin_soft", float("nan"))), (", " + _vq_soft_rule) if _vq_soft_waived else "",
      _vq_cls if str(flow_dir) != "identity" else "identity", _vq_n_layers, _vq_delta, _vq_k_flow,
      _vq_kflow_src, int(np.asarray(_vq_ops_W).shape[0]), _vq_ops_spec, _vq_gauge_const,
    )
    logging.info(
      "[ground_state] V_ext canary: E_ext recomputed at M_V'=%s, stop above |dE| = %.1e Ha, %s",
      _vq_canary_shape, _vq_canary_tol,
      ("at every rebuild (N <= %d)" % _vq_canary_max_n) if _vq_canary_every_rebuild
      else ("at map snapshots and the final state (N > %d)" % _vq_canary_max_n),
    )
    logging.info(
      "[ground_state] V_ext projection: sphere radius R_V=%.6f 1/bohr (box %s), map chunk %d "
      "points, NUFFT angles r @ B.T, lattice fold of the mapped points; estimated %s GiB "
      "(budget fdpw.vext_quad_max_gb=%s)",
      float(_vq_info.get("sphere_radius", float("nan"))), _vq_box_shape, _vq_chunk,
      ", ".join("%s %.2f" % kv for kv in _vq_mem_gib.items()), _vq_max_gb,
    )
    if not _vq_certified:
      logging.warning(
        "[ground_state] M_V=%s: the %s map has no certified stretch bound (%s); the soft "
        "margin %+.4f G_b comes from the capped formula with L=%d, delta=%.3f, k_flow=%.6f "
        "1/bohr and is a reference only. The canary and the M_V ladder audit this M_V.",
        _vq_shape, _vq_cls, _vq_soft_rule, float(_vq_info.get("margin_soft", float("nan"))),
        _vq_n_layers, _vq_delta, _vq_k_flow,
      )
    elif float(_vq_info.get("margin_soft", 0.0)) < 0.0:
      logging.warning(
        "[ground_state] M_V=%s violates the certified-stretch rule by %.4f G_b "
        "(fdpw.vext_quad_override=true): aliasing of V(r(xi)) into the density band is NOT "
        "bounded by the cap; rely on the canary and the M_V audit ladder.",
        _vq_shape, -float(_vq_info.get("margin_soft", 0.0)),
      )

  vext_start_time = time.perf_counter()
  vext_fn = jax.jit(
    vext,
    static_argnames=("use_nufft", "a", "finite", "chunk_size"),
  )
  vext_chunk = int(OmegaConf.select(ctx.cfg.ground_state, "fdpw.vext_chunk_size", default=0))
  if _vext_projected:
    _vq_r_fn0 = _vq_identity_r_fn if str(flow_dir) == "identity" else flow_model.forward
    _vq_fixed_point_start = None
    if _vext_point_mode:
      from fdpw.vext_point import fixed_point_residual as _vq_fixed_point_residual

      _vq_fixed_point_start = float(_vq_fixed_point_residual(_vq_r_fn0, _vq_point))
      if not _vq_fixed_point_start <= 1e-8:
        raise ValueError(
          "fdpw.vext_nucleus=point: the start-up map moves a field centre by "
          f"{_vq_fixed_point_start:.3e} bohr (fdpw.vext_point.fixed_point_residual); the near "
          "term needs the centres to be fixed points of the map"
        )
    vext_xi = _vq_project_once(_vq_r_fn0, _vq_shape, _vq_fine_shape)
    jax.block_until_ready(vext_xi)
    vext_dur_ms = (time.perf_counter() - vext_start_time) * 1000
    logging.info(
      "[ground_state] computed projected vext (M_V=%s -> density grid %s) in %.2fms",
      _vq_shape, _vq_fine_shape, vext_dur_ms,
    )
  else:
    if vext_chunk > 0 and r_flat.shape[0] > vext_chunk:
      logging.info(f"[ground_state] chunked vext: {r_flat.shape[0]} points in chunks of {vext_chunk}")
      chunks = []
      for start in range(0, r_flat.shape[0], vext_chunk):
        end = min(start + vext_chunk, r_flat.shape[0])
        chunk_result = vext_fn(
          r_flat[start:end],
          A,
          positions,
          charges,
          G_grid_fine=G_grid_for_vext, g_mask=_vext_g_mask,
          R_grid=R_ewald,
          bandwidth=None if R_ewald is None else bandwidth,
          use_nufft=use_nufft,
          a=ctx.cfg.ground_state.fdpw.anc.a,
          finite=finite_enabled,
          chunk_size=None,
        )
        chunks.append(chunk_result)
      vext_flat = jnp.concatenate(chunks, axis=0)
    else:
      vext_flat = vext_fn(
        r_flat,
        A,
        positions,
        charges,
        G_grid_fine=G_grid_for_vext, g_mask=_vext_g_mask,
        R_grid=R_ewald,
        bandwidth=None if R_ewald is None else bandwidth,
        use_nufft=use_nufft,
        a=ctx.cfg.ground_state.fdpw.anc.a,
        finite=finite_enabled,
        chunk_size=None,
      )
    vext_dur_ms = (time.perf_counter() - vext_start_time) * 1000
    logging.info(f"[ground_state] computed vext in {vext_dur_ms:.2f}ms")

    vext_xi = vext_flat.reshape(
      K.grid_shape_coarse
      if OmegaConf.select(ctx.cfg.ground_state, "fdpw.truncate_to_coarse", default=False)
      else K.grid_shape_fine
    )
  _vext_gauge_mode = str(OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.vext_gauge", default="xi_mean"
  )).lower()
  from fdpw.vext_recipe import VEXT_GAUGES, vext_continuum_mean, vext_gauge_constant

  if _vext_gauge_mode not in VEXT_GAUGES:
    raise ValueError(
      "fdpw.vext_gauge must be xi_mean (default), volume_mean (the |J|-weighted "
      "average), none, or analytic (the closed-form continuum mean of the series, "
      f"independent of the map); got {_vext_gauge_mode!r}"
    )
  _vext_analytic_mean = None
  if _vext_gauge_mode == "analytic" and not finite_enabled:
    _vext_analytic_mean = vext_continuum_mean(
      charges, A, bandwidth=bandwidth, ewald=R_ewald is not None,
      anc_a=int(ctx.cfg.ground_state.fdpw.anc.a),
    )
  if _vext_projected:
    logging.info(
      "[ground_state] V_ext gauge=%s: %.6e Ha removed inside the projection (analytic "
      "mean %s; density-grid mean of the projected field %.6e Ha)",
      _vext_gauge_mode, _vq_gauge_const, _vext_analytic_mean, float(jnp.mean(vext_xi)),
    )
  elif not finite_enabled:
    if _vext_gauge_mode == "xi_mean":
      _vext_shift = jnp.mean(vext_xi)
    elif _vext_gauge_mode == "volume_mean":
      _J_gauge = (
        jnp.exp(K.m) * (K.s_coarse if truncate_to_coarse else K.s)
      ).reshape(vext_xi.shape)
      _vext_shift = jnp.sum(vext_xi * _J_gauge) / jnp.sum(_J_gauge)
    elif _vext_gauge_mode == "analytic":
      _vext_shift = vext_gauge_constant("analytic", vext_xi, analytic_mean=_vext_analytic_mean)
    else:
      _vext_shift = jnp.asarray(0.0)
    logging.info(
      "[ground_state] V_ext gauge=%s, subtracting %.6e Ha (xi-grid mean %.6e Ha)",
      _vext_gauge_mode, float(_vext_shift), float(jnp.mean(vext_xi)),
    )
    vext_xi = vext_xi - _vext_shift

  split_vext_energy = bool(OmegaConf.select(
    ctx.cfg.ground_state, "fdpw.split_vext_energy", default=False
  ))
  if split_vext_energy and _vext_g_mask is not None:
    raise NotImplementedError(
      "fdpw.split_vext_energy builds its own long-range sum over the full box; it does not "
      "take the fdpw.vext_gshape=sphere mask. Use one or the other."
    )
  v_sr_xi = None
  if split_vext_energy and R_ewald is not None and not finite_enabled:
    from fdpw.potential import _ewald_short_range_at_points
    v_sr_flat = _ewald_short_range_at_points(
      r_flat, A, positions, charges, R_ewald, bandwidth,
      a=int(ctx.cfg.ground_state.fdpw.anc.a), b=None, add_zero_freq=False,
    )
    v_sr_xi = v_sr_flat.reshape(
      K.grid_shape_coarse
      if OmegaConf.select(ctx.cfg.ground_state, "fdpw.truncate_to_coarse", default=False)
      else K.grid_shape_fine
    )
    if _vext_gauge_mode == "volume_mean":
      _J_sr = (
        jnp.exp(K.m) * (K.s_coarse if truncate_to_coarse else K.s)
      ).reshape(v_sr_xi.shape)
      v_sr_xi = v_sr_xi - jnp.sum(v_sr_xi * _J_sr) / jnp.sum(_J_sr)
    elif _vext_gauge_mode == "xi_mean":
      v_sr_xi = v_sr_xi - jnp.mean(v_sr_xi)
    elif _vext_gauge_mode == "analytic":
      v_sr_xi = v_sr_xi - _vext_analytic_mean
    logging.info("[ground_state] split_vext_energy=True: SR via ξ-quadrature, LR via closed-form Fourier (NUFFT-1)")

  vol = jnp.abs(jnp.linalg.det(A))

  geom_ctx = GeometryContext(lb_kernels=K, grid=grid, vext_xi=vext_xi)

  k_grid_sizes = OmegaConf.select(ctx.cfg.ground_state, "dft.k_grid_sizes", default=[1, 1, 1])
  k_grid_sizes = [int(x) for x in k_grid_sizes]
  k_mesh_mode = str(
    OmegaConf.select(ctx.cfg.ground_state, "dft.k_mesh_mode", default="ibz")
  ).lower()
  if k_mesh_mode not in ("ibz", "full", "bz"):
    raise ValueError("ground_state.dft.k_mesh_mode must be 'ibz' or 'full'")
  A_np = np.asarray(crystal.cell_vectors)
  if all(n == 1 for n in k_grid_sizes):
    num_kpts = 1
    kpts_cart = jnp.zeros((1, dim))
    kpts_xi = jnp.zeros((1, dim))
    kpts_weights = jnp.ones(1)
    logging.info("[ground_state] k-points: Gamma-only")
  elif k_mesh_mode in ("full", "bz"):
    from fdpw._vendor.kpts import make_kpts_full_mesh
    kpts_cart = make_kpts_full_mesh(
      k_grid_sizes,
      A_np,
      with_gamma=True,
      wrap_around=True,
      dimension=dim,
    )
    num_kpts = int(kpts_cart.shape[0])
    kpts_weights = jnp.ones(num_kpts) / num_kpts
    kpts_xi = jnp.matmul(kpts_cart, jnp.asarray(A_np).T) / (2 * jnp.pi)
    logging.info(
      "[ground_state] k-points: %s full BZ mesh -> %d points",
      k_grid_sizes, num_kpts,
    )
  else:
    from fdpw._vendor.kpts import make_kpts
    pos_frac = np.linalg.solve(A_np.T, np.asarray(crystal.positions).T).T
    kpts_cart, kpts_weights = make_kpts(
      k_grid_sizes, A_np,
      positions=pos_frac,
      numbers=np.asarray(crystal.charges),
      time_reversal=True,
    )
    num_kpts = int(kpts_cart.shape[0])
    kpts_xi = jnp.matmul(kpts_cart, jnp.asarray(A_np).T) / (2 * jnp.pi)
    logging.info(
      "[ground_state] k-points: %s mesh -> %d IBZ points",
      k_grid_sizes, num_kpts,
    )
    if str(flow_dir) != "identity":
      logging.warning(
        "[ground_state] using spglib IBZ k-mesh with a non-identity FDPW flow. "
        "Set ground_state.dft.k_mesh_mode=full for flow-adapted k-point SCF."
      )
  _k_canonical = bool(OmegaConf.select(ctx.cfg.ground_state, "dft.k_canonical_images", default=False))
  if _k_canonical and num_kpts > 1:
    from fdpw.symmetry_grid import canonical_kpoint_images

    _B_rows = 2.0 * np.pi * np.linalg.inv(A_np).T
    _kx = canonical_kpoint_images(np.asarray(kpts_xi), _B_rows)
    kpts_xi = jnp.asarray(_kx)
    kpts_cart = jnp.asarray(_kx @ _B_rows)
    logging.info("[ground_state] k-points mapped to their shortest images (canonical)")
  _ibz_sym = bool(OmegaConf.select(ctx.cfg.ground_state, "dft.ibz_symmetrize_density", default=False))
  _sym_always = bool(OmegaConf.select(ctx.cfg.ground_state, "dft.symmetrize_density_always", default=False))
  _rho_perms = None
  _sym_by_orbits = False
  _sym_ops = None
  _perms_cache: dict = {}
  _SYM_TABLE_MAX_POINTS = 4_000_000
  if (k_mesh_mode == "ibz" and num_kpts > 1) or _sym_always:
    if _ibz_sym or _sym_always:
      _flow_cls = type(flow_model).__name__
      _equivariant = (
        str(flow_dir) == "identity"
        or _flow_cls in ("InvariantPotentialFlow", "DeepInvariantPotentialFlow", "LayeredPotentialFlow",
                         "LayeredFourierFlow") and int(getattr(flow_model, "_n_ops", 2)) > 1
        or bool(OmegaConf.select(ctx.cfg.ground_state, "fourier_symmetrize", default=False))
      )
      if not _equivariant:
        raise ValueError(
          f"k_mesh_mode=ibz with a {_flow_cls} map: the map is not equivariant under the "
          "space group, so an irreducible mesh is not exact. Use k_mesh_mode=full."
        )
      from fdpw.invpot_flow import resolve_space_group_ops as _rsgo
      from fdpw.symmetry_grid import grid_permutations

      _sym_W, _sym_tau = _rsgo(
        A_np, np.asarray(crystal.positions), np.asarray(crystal.charges),
        ops=str(OmegaConf.select(ctx.cfg.ground_state, "invpot_ops", default="auto")),
      )
      _rho_grid = K.grid_shape_coarse if truncate_to_coarse else K.grid_shape_fine
      _sym_by_orbits = _cfg_flag(OmegaConf.select(
        ctx.cfg.ground_state, "fdpw.irreducible_points", default=False))
      if _sym_by_orbits:
        from fdpw.symmetry_grid import grid_orbits as grid_permutations
      _rho_perms = grid_permutations(_sym_W, _sym_tau, _rho_grid)
      _sym_ops = (_sym_W, _sym_tau)
      _perms_cache[tuple(int(x) for x in _rho_grid)] = _rho_perms
      logging.info(
        "[ground_state] IBZ density symmetrized over %d ops on the %s density grid",
        int(_sym_W.shape[0]), tuple(_rho_grid),
      )
    else:
      logging.warning(
        "[ground_state] IBZ k-mesh WITHOUT density symmetrization: the density "
        "is that of the representatives only; set dft.ibz_symmetrize_density=true"
      )
  if num_kpts <= 16:
    logging.info("[ground_state] k-points xi=%s", np.asarray(kpts_xi).tolist())
  k_batch_size = int(OmegaConf.select(ctx.cfg.ground_state, "fdpw.k_batch_size", default=0) or 0)
  if k_batch_size > 0 and num_kpts > k_batch_size:
    logging.info(
      "[ground_state] k-point batching enabled: batch_size=%d for %d k-points",
      k_batch_size,
      num_kpts,
    )

  use_ncpp = (
    OmegaConf.select(ctx.cfg.ground_state, "ncpp.enabled", default=False)
    or OmegaConf.select(ctx.cfg.ground_state, "ground_state.ncpp.enabled", default=False)
    or OmegaConf.select(ctx.cfg, "ground_state.ncpp.enabled", default=False)
  )
  logging.info(f"[ground_state] NCPP enabled: {use_ncpp}")
  ncpp = None
  v_loc_xi = None
  psi_nl_g = None
  ncpp_beta_xi = None
  _rs_beta_tables = None

  if use_ncpp:
    from fdpw.ncpp import NormConservingPseudopotential
    from fdpw.ncpp.local import potential_local_reciprocal, evaluate_on_distorted_grid
    from fdpw.ncpp.nloc import potential_nonlocal_psi_reciprocal, evaluate_beta_on_xi_grid

    pp_dir = (
      OmegaConf.select(ctx.cfg.ground_state, "ncpp.pp_dir", default=None)
      or OmegaConf.select(ctx.cfg.ground_state, "ground_state.ncpp.pp_dir", default=None)
      or OmegaConf.select(ctx.cfg, "ground_state.ncpp.pp_dir", default=None)
    )
    if not pp_dir:
      raise ValueError("ncpp.pp_dir must be set when ncpp.enabled=true")

    repo_root = Path(get_original_cwd())
    pp_path = Path(pp_dir).expanduser()
    if not pp_path.is_absolute():
      pp_path = (repo_root / pp_path).resolve()

    ncpp_start_time = time.perf_counter()

    ncpp = NormConservingPseudopotential.create(
      positions=positions,
      charges=charges,
      symbols=crystal.symbols,
      pp_dir=str(pp_path),
    )
    logging.info("[ground_state] loaded NCPP from %s", pp_path)

    from fdpw.ncpp.local import alpha_z_terms as _alpha_z_terms
    G_grid_for_ncpp = _g_vectors_for_ncpp(A, K.grid_shape_fine)
    _ncpp_mask = None
    if _vext_gbox_factor is not None or str(_vext_gshape).lower() == "sphere":
      from fdpw.vext_recipe import resolve_vext_box as _rvb_ncpp

      G_grid_for_ncpp, _ncpp_mask, _ncpp_box, _ncpp_label = _rvb_ncpp(
        A, K.grid_shape_coarse, K.grid_shape_fine, ewald=False,
        gbox_factor=_vext_gbox_factor, gshape=_vext_gshape,
      )
      logging.info("[ground_state] NCPP V_loc series: %s", _ncpp_label)
    v_loc_g = potential_local_reciprocal(ncpp, positions, G_grid_for_ncpp, float(vol))
    if _ncpp_mask is not None:
      v_loc_g = v_loc_g * _ncpp_mask
    _e_alpha_ncpp = float(sum(ncpp.valence_charges)) * float(sum(_alpha_z_terms(ncpp, float(vol))))
    logging.info(
      "[ground_state] NCPP alpha-Z G=0 term included: E_alpha = N_e * sum_a alpha_a = %.6f Ha "
      "(per-atom alpha_a = %s Ha)", _e_alpha_ncpp,
      ["%.6f" % a for a in _alpha_z_terms(ncpp, float(vol))],
    )

    from fdpw.ncpp.beta import build_beta_tables as _build_beta_tables
    G_grid_phys_coarse = _g_vectors_for_ncpp(A, K.grid_shape_coarse)
    _gk_max = float(np.max(np.linalg.norm(
      np.asarray(G_grid_phys_coarse).reshape(-1, dim)[:, None, :]
      + np.asarray(kpts_cart)[None, :, :], axis=-1,
    )))
    _beta_tables = _build_beta_tables(ncpp, 1.05 * _gk_max + 1.0)
    psi_nl_g = potential_nonlocal_psi_reciprocal(
      ncpp, positions, G_grid_phys_coarse, kpts_cart, beta_tables=_beta_tables,
    )
    logging.info(
      "[ground_state] NCPP projectors built at %d k-point(s) (max |G+k| = %.3f)",
      int(kpts_cart.shape[0]), _gk_max,
    )

    _rs_beta_tables = None
    if ncpp_beta_realspace:
      from fdpw.ncpp.beta_realspace import build_beta_realspace_tables
      _rs_beta_tables = build_beta_realspace_tables(ncpp, positions, A)
      logging.info(
        "[ground_state] ncpp_beta_realspace=ON: beta evaluated at |r(xi)-R-L| from "
        "the UPF radial table (%d projectors), NOT from the coarse-G Fourier series",
        _rs_beta_tables.n_beta_total,
      )

    def _ncpp_grid_terms(K_, stop_gradient: bool = False):
      """NCPP grid terms for kernels K_: (V_loc on the fine xi-grid, beta on the coarse xi-grid).

      beta_xi carries the pulled-back Bloch phase exp(i k.u(xi)) for k != 0
      (Hamann PRB 51, 9508 Eq. 9); use_nufft is forwarded to both evaluations.
      Used at setup, in the flow-energy function and at every flow rebuild.
      """
      v_loc_xi_ = evaluate_on_distorted_grid(
        K_, v_loc_g, A, G_grid_for_ncpp,
        use_nufft=use_nufft, grid="fine",
      )
      beta_xi_ = evaluate_beta_on_xi_grid(
        psi_nl_g, K_, A, _g_vectors_for_ncpp(A, K_.grid_shape_coarse),
        grid=_nl_grid, use_nufft=use_nufft, kpts=kpts_cart,
        rs_tables=_rs_beta_tables,
      )
      if stop_gradient:
        v_loc_xi_ = jax.lax.stop_gradient(v_loc_xi_)
        beta_xi_ = jax.lax.stop_gradient(beta_xi_)
      return v_loc_xi_, beta_xi_

    v_loc_xi, ncpp_beta_xi = _ncpp_grid_terms(K)
    logging.info(
      "[ground_state] precomputed V_loc(xi) (fine) and beta_xi (%s, %d k)",
      _nl_grid, int(kpts_cart.shape[0]),
    )

    ncpp_dur_ms = (time.perf_counter() - ncpp_start_time) * 1000
    logging.info(
      f"[ground_state] computed NCPP potentials in {ncpp_dur_ms:.2f}ms "
      f"(nbeta_total={sum(ncpp.num_beta)})"
    )

  if use_ncpp:
    symbol_to_valence = dict(zip(ncpp.atomic_symbols, ncpp.valence_charges))
    valence_charges_per_atom = jnp.array([
      symbol_to_valence.get(s, int(c)) for s, c in zip(crystal.symbols, crystal.charges)
    ])
    charges_for_nn = valence_charges_per_atom
    logging.info(
      f"[ground_state] using valence charges for E_nn: {list(ncpp.valence_charges)}"
    )
  else:
    charges_for_nn = charges

  from fdpw.potential import ewald_pair_pad_covers

  _pad_ok, _pair_max, _pad = ewald_pair_pad_covers(A, positions)
  if not _pad_ok:
    raise ValueError(
      f"E_nn: the largest pair separation {_pair_max:.4f} bohr exceeds the Ewald translation "
      f"pad {_pad:.4f} bohr (atoms span more than one cell); wrap the positions into the cell"
    )
  if ewald_bw_nuc and ewald_bw_nuc > 0.0:
    R_nn, G_nn = compute_ewald_grids(A, charges_for_nn, bandwidth=float(ewald_bw_nuc), atol=1e-10)
    bw_nn = float(ewald_bw_nuc)
  else:
    bw_nn = get_ewald_bw_analytic(A, eps=1e-8)
    R_nn, G_nn = compute_ewald_grid_alt(A, bw_nn, eps=1e-12)

  e_nn_precomputed = nuclear_repulsion_energy_periodic(
    positions, charges_for_nn, float(vol), float(bw_nn), R_nn, G_nn
  )
  _bw_chk = 0.7 * float(bw_nn)
  _R_chk, _G_chk = compute_ewald_grid_alt(A, _bw_chk, eps=1e-12)
  _e_nn_chk = float(nuclear_repulsion_energy_periodic(
    positions, charges_for_nn, float(vol), _bw_chk, _R_chk, _G_chk
  ))
  if abs(_e_nn_chk - float(e_nn_precomputed)) > 1e-8:
    raise ValueError(
      f"E_nn depends on the Ewald split: {float(e_nn_precomputed):.10f} Ha at bw={bw_nn:.4g} vs "
      f"{_e_nn_chk:.10f} Ha at bw={_bw_chk:.4g}; the lattice sums are not converged"
    )
  logging.info(f"[ground_state] E_nn = {float(e_nn_precomputed):.9f} Ha")

  _mask_mode = str(OmegaConf.select(ctx.cfg.ground_state, "fdpw.freq_mask_method", default="cubic"))
  _basis_ecut_cfg = OmegaConf.select(ctx.cfg.ground_state, "fdpw.basis_ecut", default=None)
  mask = make_frequency_mask(
    grid_shape_coarse,
    mode=_mask_mode,
    cell_vectors=np.asarray(crystal.cell_vectors),
    ecut=None if _basis_ecut_cfg is None else float(_basis_ecut_cfg),
  )
  freq_mask = mask > 0
  _n_basis = int(np.asarray(freq_mask).sum())
  if _mask_mode == "ecut_sphere":
    from fdpw.grids import basis_ecut_auto

    _basis_ecut_used = (
      basis_ecut_auto(np.asarray(crystal.cell_vectors), grid_shape_coarse)
      if _basis_ecut_cfg is None else float(_basis_ecut_cfg)
    )
    logging.info(
      "[ground_state] basis: ecut_sphere E_cut=%.6f Ha (%.4f Ry), n_basis=%d of %d box",
      _basis_ecut_used, 2 * _basis_ecut_used, _n_basis, int(np.prod(grid_shape_coarse)),
    )
  else:
    _basis_ecut_used = None
    logging.info("[ground_state] basis: %s mask, n_basis=%d", _mask_mode, _n_basis)

  if use_ncpp and ncpp is not None:
    num_e = int(sum(ncpp.valence_charges))
    logging.info(f"[ground_state] NCPP: using {num_e} valence electrons (not {int(crystal.num_electron)} nuclear)")
  else:
    num_e = int(crystal.num_electron)
  empty_bands = OmegaConf.select(ctx.cfg.ground_state, "dft.empty_bands", default=4)
  num_bands = int(math.ceil(num_e / 2) + empty_bands)
  occ_method = str(
    OmegaConf.select(ctx.cfg.ground_state, "dft.occupation_method", default="gamma")
  ).lower()
  if occ_method == "gamma" and num_kpts > 1:
    occ_method = "uniform"
    logging.info("[ground_state] auto-switched occupation to 'uniform' for multi-k calculation")
  smearing_temp = float(
    OmegaConf.select(ctx.cfg.ground_state, "dft.smearing", default=0.0)
  )
  spin_restricted = ctx.cfg.ground_state.dft.spin_restricted
  crystal_spin = int(crystal.spin or 0)

  key_occ = jax.random.PRNGKey(42)
  occ_params = occ_module.param_init(
    key_occ,
    num_bands=num_bands,
    num_electrons=num_e,
    num_kpts=num_kpts,
    spin=crystal_spin,
    method=occ_method,
    spin_restricted=spin_restricted,
  )

  if occ_method in ("gamma", "uniform"):
    occ = occ_params
    optimize_occ = False
  else:
    occ = occ_module.occupation(
      occ_params, num_kpts, num_e, crystal_spin, occ_method, spin_restricted
    )
    optimize_occ = True

  if num_kpts > 1 and not optimize_occ:
    w = jnp.asarray(kpts_weights).reshape(1, num_kpts, 1)
    occ = occ * (w * num_kpts)

  logging.info(
    f"[ground_state] occupation method: {occ_method}, optimize_occ: {optimize_occ}, "
    f"smearing: {smearing_temp}"
  )

  num_spin = int(occ.shape[0])
  num_g = int(jnp.sum(freq_mask))
  pw_shape = (num_spin, num_kpts, num_g, num_bands)
  key_init, key_opt = jax.random.split(ctx.rng_train)

  init_kind = str(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.kind", default="atomic_erf")
  ).lower()
  noise_scale = float(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.random_noise_scale", default=0.05)
  )
  compute_hartree_guess = bool(
    OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.compute_hartree", default=True)
  )

  V0 = jnp.zeros(
    K.grid_shape_coarse if truncate_to_coarse else K.grid_shape_fine, dtype=jnp.float32
  )

  c0 = None
  if init_kind == "atomic_erf":
    try:
      select_kwargs = {
        "s_core": float(OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.s_core", default=0.9)),
        "s_far": float(OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.s_far", default=0.999)),
        "eta_core": float(
          OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.eta_core", default=0.3)
        ),
        "eta_far": float(OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.eta_far", default=0.9)),
        "baseline_frac": float(
          OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.baseline_frac", default=0.01)
        ),
      }
      init_charges = charges_for_nn if use_ncpp else charges
      rho_coarse, rho_meta = build_atomic_density(
        K=K,
        cell_vectors=A,
        positions=positions,
        charges=init_charges,
        target_charge=float(num_e),
        grid="coarse",
        a=OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.a", default=None),
        b=OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.b", default=None),
        c=OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.c", default=None),
        add_c_per_atom=bool(
          OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.add_c_per_atom", default=True)
        ),
        periodic=not finite_enabled,
        select_kwargs=select_kwargs,
      )
      c0 = initialize_coefficients_from_density(
        K=K,
        freq_mask=freq_mask,
        occ=occ,
        rho_coarse=rho_coarse,
        key=key_init,
        noise_scale=noise_scale,
      )

      if compute_hartree_guess:
        if truncate_to_coarse:
          rho_for_v = rho_coarse
        else:
          rho_for_v, _ = build_atomic_density(
            K=K,
            cell_vectors=A,
            positions=positions,
            charges=init_charges,
            target_charge=float(num_e),
            grid="fine",
            a=rho_meta["a"],
            b=rho_meta["b"],
            c=rho_meta["c"],
            add_c_per_atom=bool(
              OmegaConf.select(ctx.cfg.ground_state, "fdpw.init.add_c_per_atom", default=True)
            ),
            periodic=not finite_enabled,
            select_kwargs=select_kwargs,
          )

        V0, info_init = initial_potential_from_density(
          K=K,
          rho=rho_for_v,
          poisson_tol=float(ctx.cfg.ground_state.fdpw.poisson_tol),
          poisson_maxiter=int(ctx.cfg.ground_state.fdpw.poisson_maxiter),
          n_iter=ctx.cfg.ground_state.fdpw.poisson_n_iter,
          G_grid_fine=(
            geom_ctx.grid.G_grid_coarse if truncate_to_coarse else geom_ctx.grid.G_grid_fine
          ),
        )
        logging.info(
          "[init] Hartree guess: iters=%d rel_res=%.3e",
          int(np.asarray(info_init.V_iters)),
          float(np.asarray(info_init.V_rel_res)),
        )

      logging.info(
        "[init] atomic ERF density built (target=%d, raw_total=%.3f, a=%.3f, b=%.3f, c=%.3f)",
        int(num_e),
        rho_meta["raw_total"],
        float(np.asarray(jnp.mean(rho_meta["a"]))),
        float(np.asarray(jnp.mean(rho_meta["b"]))),
        float(np.asarray(rho_meta["c"])),
      )
    except Exception as e:
      logging.warning("Atomic initialization failed (%s); falling back to random init", str(e))
      c0 = None

  if init_kind == "identity":
    c0 = waves.unitary_param(pw_shape, complex=True, key=None)
    logging.info("[init] using identity matrix initialization")
  elif c0 is None:
    c0 = waves.unitary_param(pw_shape, complex=True, key=key_init)

  params0 = {"c": c0, "V": V0}
  if optimize_occ:
    params0["occ"] = occ_params

  xc_functional = str(
    OmegaConf.select(ctx.cfg.ground_state, "dft.xc", default="lda_x")
  )
  logging.info(f"[ground_state] XC functional: {xc_functional}")

  _use_pw = ctx.cfg.ground_state.debug.use_pw
  _poisson_n_iter_raw = ctx.cfg.ground_state.fdpw.poisson_n_iter
  _poisson_n_iter = None if _poisson_n_iter_raw <= 0 else _poisson_n_iter_raw
  _hartree_tol_key = OmegaConf.select(ctx.cfg.ground_state, "dft.solver.hartree_tol", default=None)
  _hartree_maxiter_key = OmegaConf.select(
    ctx.cfg.ground_state, "dft.solver.hartree_maxiter", default=None
  )
  _hartree_unified = _hartree_tol_key is not None or _hartree_maxiter_key is not None
  _poisson_tol_cfg = 1e-8 if _hartree_tol_key is None else float(_hartree_tol_key)
  _poisson_maxiter_cfg = 200 if _hartree_maxiter_key is None else int(_hartree_maxiter_key)
  logging.info(
    "[ground_state] Hartree PCG: %s tol=%.1e maxiter=%d n_iter=%s",
    "unified (dft.solver.hartree_*)" if _hartree_unified else "per site",
    _poisson_tol_cfg, _poisson_maxiter_cfg, _poisson_n_iter,
  )

  _vext_ad = None
  if _vext_projected:
    _vext_ad = _vext_fourier_eval
    logging.info(
      "[ground_state] V_ext differentiation: Fourier-only analytic VJP registered for the "
      "projected quadrature (no short-range branch; NUFFT forward, closed-form gradient)"
    )
  elif (not finite_enabled) and R_ewald is not None and int(
    ctx.cfg.ground_state.fdpw.anc.a
  ) == -1:
    from fdpw.potential import make_vext_coulomb_with_analytic_grad

    _vext_ad = make_vext_coulomb_with_analytic_grad(
      A, charges, G_grid_for_vext, R_ewald, bandwidth,
      use_nufft=use_nufft, chunk_size=None, g_mask=_vext_g_mask,
    )
    logging.info(
      "[ground_state] V_ext differentiation: analytic VJP registered "
      "(NUFFT forward, closed-form gradient)"
    )

  def _apply_vext_gauge(v_grid, K_local, truncate):
    """Remove the same constant from V_ext that the SCF build removed.

    The gauge is set once by `fdpw.vext_gauge`. Applying a DIFFERENT constant inside the
    flow surrogate than in the self-consistent energy makes the two different functionals:
    the xi-grid mean is a strong function of the map (it is dominated by the points piled
    near the nuclei), so its theta-derivative is large and the surrogate's gradient then
    points somewhere the true energy does not descend. Symptom: the per-step map
    relaxation reports "1 iterations, gradient unchanged" at every ionic step after the
    first, because no step along -g decreases the energy at any scale.
    """
    _mode = str(OmegaConf.select(
      ctx.cfg.ground_state, "fdpw.vext_gauge", default="xi_mean"
    )).lower()
    if _mode == "none":
      return v_grid
    if _mode == "analytic":
      return v_grid - _vext_analytic_mean
    if _mode == "volume_mean":
      _J = (jnp.exp(K_local.m) * (K_local.s_coarse if truncate else K_local.s)).reshape(
        v_grid.shape
      )
      return v_grid - jnp.sum(v_grid * _J) / jnp.sum(_J)
    return v_grid - jnp.mean(v_grid)

  def _density_for_kmesh(lb_kernels, c, occ_current):
    rho = _density_for_kmesh_raw(lb_kernels, c, occ_current)
    if _sym_ops is not None:
      from fdpw.symmetry_grid import grid_permutations as _gp, symmetrize_scalar

      _shape = tuple(int(x) for x in (
        lb_kernels.grid_shape_coarse if truncate_to_coarse else lb_kernels.grid_shape_fine))
      if _sym_by_orbits:
        from fdpw.symmetry_grid import grid_orbits as _gp
      elif int(np.prod(_shape)) > _SYM_TABLE_MAX_POINTS:
        from fdpw.symmetry_grid import symmetrize_scalar_ops

        return symmetrize_scalar_ops(rho, _sym_ops[0], _sym_ops[1], _shape)
      if _shape not in _perms_cache:
        _perms_cache[_shape] = _gp(_sym_ops[0], _sym_ops[1], _shape)
      rho = symmetrize_scalar(rho, _perms_cache[_shape])
    return rho

  def _density_for_kmesh_raw(lb_kernels, c, occ_current):
    _dcc = waves.density_col_chunk(
      tuple(int(x) for x in lb_kernels.grid_shape_fine),
      int(np.prod(c.shape[1:3])) if k_batch_size <= 0 or num_kpts <= k_batch_size
      else int(k_batch_size * c.shape[2]),
      density_col_chunk_cfg)
    if k_batch_size <= 0 or num_kpts <= k_batch_size:
      return waves.density(
        lb_kernels,
        c,
        occ_current,
        metric_weighted=False,
        truncate_to_coarse=truncate_to_coarse,
        col_chunk=_dcc,
      )
    rho = None
    for k0 in range(0, num_kpts, k_batch_size):
      k1 = min(k0 + k_batch_size, num_kpts)
      rho_part = waves.density(
        lb_kernels,
        c[:, k0:k1, ...],
        occ_current[:, k0:k1, ...],
        metric_weighted=False,
        truncate_to_coarse=truncate_to_coarse,
        col_chunk=_dcc,
      )
      rho = rho_part if rho is None else rho + rho_part
    return rho

  def _kinetic_for_kmesh(lb_kernels, c, occ_current, G_grid_arg):
    if k_batch_size <= 0 or num_kpts <= k_batch_size:
      return op.kinetic(
        lb_kernels, c, occ_current, G_grid_arg, k=kpts_xi, dealiased=kinetic_dealias,
        col_chunk=kinetic_col_chunk,
      )
    e_kin = jnp.float64(0.0)
    for k0 in range(0, num_kpts, k_batch_size):
      k1 = min(k0 + k_batch_size, num_kpts)
      e_kin = e_kin + op.kinetic(
        lb_kernels,
        c[:, k0:k1, ...],
        occ_current[:, k0:k1, ...],
        G_grid_arg,
        k=kpts_xi[k0:k1],
        dealiased=kinetic_dealias,
        col_chunk=kinetic_col_chunk,
      )
    return e_kin

  def _kinetic_fourier_for_kmesh(lb_kernels, c, occ_current, G_grid_arg):
    if k_batch_size <= 0 or num_kpts <= k_batch_size:
      return op.kinetic_fourier(lb_kernels, c, occ_current, G_grid_arg, k=kpts_cart)
    e_kin = jnp.float64(0.0)
    for k0 in range(0, num_kpts, k_batch_size):
      k1 = min(k0 + k_batch_size, num_kpts)
      e_kin = e_kin + op.kinetic_fourier(
        lb_kernels,
        c[:, k0:k1, ...],
        occ_current[:, k0:k1, ...],
        G_grid_arg,
        k=kpts_cart[k0:k1],
      )
    return e_kin

  _vq_diag = None
  if _vext_projected:
    _vq_diag = {
      "history": [], "canary_max": None, "canary_final": None, "sigma_max_max": None,
      "sigma_max_final": None, "sigma_min_final": None, "n_rebuilds": 0, "final_trip": None,
    }

    def _vq_public():
      """The projected-V_ext record for flow_adapt.json and a canary post-mortem (JSON-safe)."""
      return _vq_py({
        "quadrature": "projected",
        "gbox_factor": _vq_f,
        "sample_shape": list(_vq_shape),
        "factor": _vq_factor,
        "override": _vq_override,
        "soft_rule": _vq_soft_rule,
        "soft_rule_waived": bool(_vq_soft_waived),
        "rule_info": _vq_info,
        "map_class": _vq_cls,
        "certified_map": _vq_certified,
        "n_layers": _vq_n_layers,
        "delta": _vq_delta,
        "k_flow": _vq_k_flow,
        "k_flow_source": _vq_kflow_src,
        "invpot_ops": _vq_ops_spec,
        "n_space_group_ops": int(np.asarray(_vq_ops_W).shape[0]),
        "ops_digest": _vq_ops_digest,
        "gauge_const": _vq_gauge_const,
        "canary_tol": _vq_canary_tol,
        "canary_shape": list(_vq_canary_shape),
        "canary_rule_info": _vq_canary_info,
        "canary_every_rebuild": _vq_canary_every_rebuild,
        "canary_every_rebuild_max_n": _vq_canary_max_n,
        "canary_max": _vq_diag["canary_max"],
        "canary_final": _vq_diag["canary_final"],
        "sigma_max_max": _vq_diag["sigma_max_max"],
        "sigma_max_final": _vq_diag["sigma_max_final"],
        "sigma_min_final": _vq_diag["sigma_min_final"],
        "n_rebuilds": _vq_diag["n_rebuilds"],
        "history": list(_vq_diag["history"]),
      })

    @jax.jit
    def _vq_sigma_range(g_inv):
      """(sigma_max, sigma_min) of J J_0^-1 over the grid, from g^-1 = (J^T J)^-1.

      In blocks of 2^18 points: cuSolver's batched eigensolver refuses a batch of millions
      of 3 x 3 matrices (plane waves at N = 64 failed with 'invalid value' on the 2N grid).
      Padding repeats the first matrix, which leaves the extremes unchanged."""
      J0 = A / (2.0 * jnp.pi)
      G = jnp.reshape(jnp.real(g_inv), (-1, 3, 3))
      n_pts, blk = G.shape[0], 1 << 18
      if n_pts % blk:
        G = jnp.concatenate([G, jnp.broadcast_to(G[:1], (blk - n_pts % blk, 3, 3))], axis=0)

      def _block(Gb):
        Q = jnp.einsum("ij,njk,lk->nil", J0, Gb, J0)
        lam = jnp.linalg.eigvalsh(Q)
        return jnp.min(lam[:, 0]), jnp.max(lam[:, -1])

      lo, hi = jax.lax.map(_block, jnp.reshape(G, (-1, blk, 3, 3)))
      return 1.0 / jnp.sqrt(jnp.min(lo)), 1.0 / jnp.sqrt(jnp.max(hi))

    @jax.jit
    def _vq_ext_pair(K_, c_exp_, occ_, W0, W1):
      """E_ext of the orbitals' density on K_ with the production W0 and the canary W1."""
      rho_ = _density_for_kmesh(K_, c_exp_, occ_)
      return op.external(K_, rho_, W0), op.external(K_, rho_, W1)

    def _vq_orbitals(params):
      """(c_exp, occ) of an SCF parameter dict, frozen, as the outer loop takes them."""
      c_flat_ = waves.unitary(jax.lax.stop_gradient(params["c"]), complex=True)
      c_exp_ = waves.expand_coefficient(c_flat_, freq_mask)
      if optimize_occ:
        occ_ = occ_module.occupation(
          params["occ"], num_kpts, num_e, crystal_spin, occ_method, spin_restricted
        )
      else:
        occ_ = occ
      return c_exp_, jax.lax.stop_gradient(occ_)

    def _vq_dump_trip(rec, fm):
      """Keep the map and the record of a tripped canary for the post-mortem."""
      try:
        import json as _json_vq

        from fdpw._vendor.io import save_state as _save_vq

        (Path(ctx.output_dir) / "vext_canary_trip.json").write_text(
          _json_vq.dumps(_vq_public(), indent=2, default=str)
        )
        _save_vq(
          {"record": rec, "flow_params": jax.device_get(nnx.split(fm, nnx.Param, ...)[1])},
          Path(ctx.output_dir) / "vext_canary_trip_flow.pkl",
        )
      except Exception as _e_dump:
        logging.warning("[vext] could not save the tripped canary state: %r", _e_dump)

    def _vq_record(K_, W_, fm, *, kind, label, scf_params=None, canary_W=None,
                   raise_on_trip=True):
      """Record sigma_max (and cap usage) of the map on K_, and the canary when canary_W
      (a callable returning W at the canary quadrature) and scf_params are given."""
      _t0_vq = time.perf_counter()
      _s_max, _s_min = _vq_sigma_range(K_.g_inv)
      rec = {"kind": str(kind), "label": str(label),
             "sigma_max": float(_s_max), "sigma_min": float(_s_min)}
      try:
        rec["cap_usage"] = (
          [float(x) for x in fm.cap_usage()] if callable(getattr(fm, "cap_usage", None)) else None
        )
      except Exception:
        rec["cap_usage"] = None
      _tripped = False
      if canary_W is not None and scf_params is not None:
        _W1 = canary_W()
        _c_vq, _o_vq = _vq_orbitals(scf_params)
        _e0, _e1 = _vq_ext_pair(K_, _c_vq, _o_vq, W_, _W1)
        _dE = float(np.asarray(_e1)) - float(np.asarray(_e0))
        rec.update({
          "E_ext": float(np.asarray(_e0)), "E_ext_canary": float(np.asarray(_e1)),
          "canary_dE": _dE, "canary_shape": list(_vq_canary_shape),
        })
        _prev = _vq_diag["canary_max"]
        _vq_diag["canary_max"] = abs(_dE) if _prev is None else max(float(_prev), abs(_dE))
        _tripped = abs(_dE) > _vq_canary_tol
      rec["wall_s"] = time.perf_counter() - _t0_vq
      _vq_diag["history"].append(rec)
      _prev_s = _vq_diag["sigma_max_max"]
      _vq_diag["sigma_max_max"] = (
        rec["sigma_max"] if _prev_s is None else max(float(_prev_s), rec["sigma_max"])
      )
      logging.info(
        "[vext] %s (%s): sigma_max=%.4f sigma_min=%.4f cap_usage=%s%s (%.1fs)",
        kind, label, rec["sigma_max"], rec["sigma_min"], rec["cap_usage"],
        (" canary: E_ext(M_V'=%s) - E_ext(M_V=%s) = %+.3e Ha (tol %.1e)" % (
          _vq_canary_shape, _vq_shape, rec["canary_dE"], _vq_canary_tol))
        if "canary_dE" in rec else "",
        rec["wall_s"],
      )
      if _tripped:
        rec["tripped"] = True
        _msg = (
          f"projected V_ext canary tripped at {kind} ({label}): E_ext at M_V'="
          f"{_vq_canary_shape} differs from E_ext at M_V={_vq_shape} by {rec['canary_dE']:+.3e} Ha "
          f"(fdpw.vext_quad_canary_tol={_vq_canary_tol:.1e}; sigma_max={rec['sigma_max']:.4f}, "
          f"cap usage {rec['cap_usage']}). The M_V quadrature of V(r(xi)) is not converged for "
          "this map; M_V is never escalated mid-run: raise fdpw.vext_quad_factor and run again."
        )
        if raise_on_trip:
          from fdpw.vext_recipe import VextQuadratureError

          _vq_dump_trip(rec, fm)
          raise VextQuadratureError(_msg)
        logging.error("[vext] %s", _msg)
        _vq_diag["final_trip"] = _msg
      return rec

    _vq_record(K, vext_xi, flow_model, kind="startup", label="start-up map")

  @partial(
    jax.jit,
    static_argnames=("kohn_sham", "use_ncpp_flag", "optimize_occ_flag", "use_pw", "retract"),
  )
  def _loss_fn_impl(
    params: dict,
    lb_kernels,
    vext_xi_arg,
    G_grid_coarse_arg,
    G_grid_fine_arg,
    G_grid_phys_arg,
    ncpp_psi_nl,
    ncpp_v_loc: Float[Array, "Nx Ny Nz"] | None,
    ncpp_beta_xi_arg=None,
    kohn_sham: bool = False,
    use_ncpp_flag: bool = False,
    optimize_occ_flag: bool = False,
    use_pw: bool = False,
    e_nn_in=None,
    v_sr_xi_arg=None,
    charges_arg=None,
    A_arg=None,
    bandwidth_arg: float = 0.0,
    positions_arg=None,
    retract: bool = True,
  ):
    if retract:
      c_flat = waves.unitary(params["c"], complex=True)
    else:
      c_flat = params["c"]["w_re"] + 1.0j * params["c"]["w_im"]
    c = waves.expand_coefficient(c_flat, freq_mask)

    if optimize_occ_flag:
      occ_current = occ_module.occupation(
        params["occ"], num_kpts, num_e, crystal_spin, occ_method, spin_restricted
      )
    else:
      occ_current = occ

    rho = _density_for_kmesh(lb_kernels, c, occ_current)

    if use_pw:
      e_kin = _kinetic_fourier_for_kmesh(lb_kernels, c, occ_current, G_grid_phys_arg)
    else:
      e_kin = _kinetic_for_kmesh(lb_kernels, c, occ_current, G_grid_coarse_arg)

    if kohn_sham:
      e_h_kshm, V, info = op.hartree(
        lb_kernels,
        rho,
        V0=params["V"],
        kohn_sham=True,
        n_iter=_poisson_n_iter,
        tol=_poisson_tol_cfg,
        maxiter=_poisson_maxiter_cfg,
        G_grid_fine=(
          G_grid_coarse_arg if truncate_to_coarse else G_grid_fine_arg
        ),
      )
      e_h = e_h_kshm - jax.lax.stop_gradient(0.5 * e_h_kshm)
    else:
      e_h, V, info = op.hartree(
        lb_kernels,
        rho,
        V0=params["V"],
        kohn_sham=False,
        n_iter=_poisson_n_iter,
        tol=_poisson_tol_cfg,
        maxiter=_poisson_maxiter_cfg,
        G_grid_fine=(
          G_grid_coarse_arg if truncate_to_coarse else G_grid_fine_arg
        ),
      )

    if use_ncpp_flag:
      e_ext = op.ncpp_local(lb_kernels, rho, ncpp_v_loc)
    elif v_sr_xi_arg is not None:
      e_ext = op.external_split(
        lb_kernels, rho, v_sr_xi_arg,
        positions_arg, charges_arg, G_grid_phys_arg, bandwidth_arg, A_arg,
      )
    else:
      e_ext = op.external(lb_kernels, rho, vext_xi_arg)

    e_xc = op.exc_lda(lb_kernels, rho, functional=xc_functional, kohn_sham=False)

    e_nn = e_nn_in if e_nn_in is not None else e_nn_precomputed

    if use_ncpp_flag:
      e_nl = op.ncpp_nonlocal(
        lb_kernels, c, occ_current, ncpp_psi_nl, float(vol),
        beta_xi=ncpp_beta_xi_arg, grid=_nl_grid,
      )
    else:
      e_nl = 0.0

    e_total = e_kin + e_h + e_ext + e_xc + e_nn + e_nl

    entropy = 0.0
    if optimize_occ_flag and smearing_temp > 0:
      entropy = occ_module.fermi_dirac_entropy(occ_current)
    free_energy = e_total - smearing_temp * entropy

    rho_rms = jnp.sqrt(jnp.mean(jnp.square(jnp.real(rho))))

    return (
      jnp.real(free_energy),
      {
        "E_total": e_total,
        "E_kin": e_kin,
        "E_H": e_h,
        "E_ext": e_ext,
        "E_xc": e_xc,
        "E_nn": e_nn,
        "E_nl": e_nl,
        "entropy": entropy,
        "free_energy": free_energy,
        "rho_norm": rho_rms,
        "V_iters": info.V_iters,
        "V_res": info.V_res,
        "V_rel_res": info.V_rel_res,
        "V_converged": info.V_converged,
      },
      V,
    )

  _geom_arrays = {
    "K": K,
    "vext_xi": vext_xi,
    "v_sr_xi": v_sr_xi,
    "G_grid_coarse": G_grid_coarse,
    "G_grid_fine": G_grid_fine,
    "G_grid_phys": G_grid_phys,
    "e_nn": e_nn_precomputed,
    "positions": positions,
    "charges": jnp.asarray(charges),
    "A": jnp.asarray(A),
    "bandwidth": float(bandwidth) if bandwidth is not None else 0.0,
    "ncpp_v_loc": v_loc_xi,
    "ncpp_beta_xi": ncpp_beta_xi,
  }

  def loss_fn(params: dict, kohn_sham: bool = False, geom_arrays=None, retract: bool = True):
    geom = _geom_arrays if geom_arrays is None else geom_arrays
    return _loss_fn_impl(
      params,
      geom["K"], geom["vext_xi"],
      geom["G_grid_coarse"], geom["G_grid_fine"],
      geom["G_grid_phys"],
      psi_nl_g, geom["ncpp_v_loc"], geom["ncpp_beta_xi"],
      kohn_sham=kohn_sham,
      use_ncpp_flag=use_ncpp, optimize_occ_flag=optimize_occ, use_pw=_use_pw,
      e_nn_in=geom["e_nn"],
      v_sr_xi_arg=geom["v_sr_xi"],
      charges_arg=geom["charges"],
      A_arg=geom["A"],
      bandwidth_arg=geom["bandwidth"],
      positions_arg=geom["positions"],
      retract=retract,
    )

  @partial(
    jax.jit,
    static_argnames=("retract", "use_ncpp_flag", "optimize_occ_flag", "use_pw"),
  )
  def _ks_residual_impl(
    params: dict,
    rho_prev,
    lb_kernels,
    vext_xi_arg,
    G_grid_coarse_arg,
    G_grid_fine_arg,
    G_grid_phys_arg,
    ncpp_psi_nl,
    ncpp_v_loc,
    ncpp_beta_xi_arg=None,
    retract: bool = True,
    use_ncpp_flag: bool = False,
    optimize_occ_flag: bool = False,
    use_pw: bool = False,
    e_nn_in=None,
    v_sr_xi_arg=None,
    charges_arg=None,
    A_arg=None,
    bandwidth_arg: float = 0.0,
    positions_arg=None,
  ):
    if retract:
      c_flat = waves.unitary(params["c"], complex=True)
    else:
      c_flat = params["c"]["w_re"] + 1.0j * params["c"]["w_im"]
    c_flat = jax.lax.stop_gradient(c_flat)
    if optimize_occ_flag:
      occ_current = occ_module.occupation(
        params["occ"], num_kpts, num_e, crystal_spin, occ_method, spin_restricted
      )
    else:
      occ_current = occ
    occ_current = jax.lax.stop_gradient(occ_current)
    p_orth = dict(params)
    p_orth["c"] = {"w_re": jnp.real(c_flat), "w_im": jnp.imag(c_flat)}

    def _e_ks(c_raw):
      p = dict(p_orth)
      p["c"] = c_raw
      return _loss_fn_impl(
        p, lb_kernels, vext_xi_arg, G_grid_coarse_arg, G_grid_fine_arg, G_grid_phys_arg,
        ncpp_psi_nl, ncpp_v_loc, ncpp_beta_xi_arg,
        kohn_sham=True, use_ncpp_flag=use_ncpp_flag, optimize_occ_flag=optimize_occ_flag,
        use_pw=use_pw, e_nn_in=e_nn_in, v_sr_xi_arg=v_sr_xi_arg, charges_arg=charges_arg,
        A_arg=A_arg, bandwidth_arg=bandwidth_arg, positions_arg=positions_arg,
        retract=False,
      )[0]

    g = jax.grad(_e_ks)(p_orth["c"])
    HC = g["w_re"] + 1.0j * g["w_im"]
    occ_mask = occ_current > 1e-8
    occ_safe = jnp.where(occ_mask, occ_current, 1.0)
    HC = HC / (2.0 * occ_safe[:, :, None, :])
    C_o = c_flat * occ_mask[:, :, None, :].astype(c_flat.dtype)
    overlap = jnp.einsum("skgm,skgn->skmn", jnp.conj(C_o), HC)
    R = HC - jnp.einsum("skgm,skmn->skgn", C_o, overlap)
    res_norm = jnp.sqrt(jnp.sum(jnp.abs(R) ** 2, axis=2))
    res_norm = jnp.where(occ_mask, res_norm, 0.0)
    ks_res = jnp.max(res_norm)

    c_exp = waves.expand_coefficient(c_flat, freq_mask)
    rho = _density_for_kmesh(lb_kernels, c_exp, occ_current)
    rho_tot = jnp.sum(jnp.real(rho), axis=0)
    J_rho = jnp.exp(lb_kernels.m) * (
      lb_kernels.s_coarse if truncate_to_coarse else lb_kernels.s
    )
    dV_rho = (2.0 * jnp.pi) ** dim / float(np.prod(rho_tot.shape))
    rho_delta = jnp.sqrt(
      jnp.sum((rho_tot - rho_prev) ** 2 * J_rho) * dV_rho
    ) / float(num_e)
    return ks_res, rho_delta, rho_tot

  def ks_residual_fn(params: dict, rho_prev=None, geom_arrays=None, retract: bool = True):
    """(ks_res, rho_delta, rho) for the current orbitals; rho_prev=None compares to zero."""
    geom = _geom_arrays if geom_arrays is None else geom_arrays
    K_cur = geom["K"]
    rho_shape = tuple(K_cur.grid_shape_coarse if truncate_to_coarse else K_cur.grid_shape_fine)
    if rho_prev is None:
      rho_prev = jnp.zeros(rho_shape, dtype=jnp.float64)
    return _ks_residual_impl(
      params, rho_prev,
      geom["K"], geom["vext_xi"],
      geom["G_grid_coarse"], geom["G_grid_fine"],
      geom["G_grid_phys"],
      psi_nl_g, geom["ncpp_v_loc"], geom["ncpp_beta_xi"],
      retract=retract,
      use_ncpp_flag=use_ncpp, optimize_occ_flag=optimize_occ, use_pw=_use_pw,
      e_nn_in=geom["e_nn"],
      v_sr_xi_arg=geom["v_sr_xi"],
      charges_arg=geom["charges"],
      A_arg=geom["A"],
      bandwidth_arg=geom["bandwidth"],
      positions_arg=geom["positions"],
    )

  _ks_density_tol = OmegaConf.select(ctx.cfg.ground_state, "dft.solver.density_tol", default=None)
  _requested_kind = ctx.cfg.ground_state.dft.solver.kind.lower()
  _scf_diis_blockers = scf_diis_unsupported_reasons(
    num_kpts=num_kpts,
    k_batch_size=int(k_batch_size),
    optimize_occ=optimize_occ,
    finite_enabled=bool(finite_enabled),
    truncate_to_coarse=bool(truncate_to_coarse),
    split_vext=v_sr_xi is not None,
    use_pw=bool(_use_pw),
    n_spin=int(occ.shape[0]),
    geo_opt_enabled=bool(
      OmegaConf.select(ctx.cfg.ground_state, "geo_opt.enabled", default=False)
    ),
  )

  if _scf_diis_blockers:
    raise NotImplementedError("Unsupported SCF settings: " + ", ".join(_scf_diis_blockers))
  solver_kind = _requested_kind
  state0 = SolveState(params=params0, opt_state=None, rng=key_opt)
  from fdpw._vendor.fdpw_scf_inner import (
    ScfDiisSetup as _ScfDiisSetup,
    make_scf_diis_kernels as _make_scf_diis_kernels,
    run_scf_diis_coarse_first as _run_scf_diis_coarse_first,
    run_scf_diis_inner as _run_scf_diis_inner,
  )

  _gs_cfg = ctx.cfg.ground_state
  _scf_setup = _ScfDiisSetup(
    freq_flat_idx=jnp.where(freq_mask.reshape(-1))[0],
    grid_shape_coarse=tuple(int(x) for x in grid_shape_coarse),
    occ=occ, num_e=int(num_e), n_bands=int(num_bands), kpts_xi=kpts_xi,
    xc_functional=str(xc_functional),
    vol=float(vol), cell_vectors=np.asarray(A), use_ncpp=bool(use_ncpp), projectors=psi_nl_g,
    max_iter=int(OmegaConf.select(_gs_cfg, "dft.solver.scf_max_iter", default=60)),
    inner_max_iter=int(OmegaConf.select(_gs_cfg, "flow_adapt.inner_scf_iters", default=30)),
    density_tol=float(_ks_density_tol if _ks_density_tol is not None else 1e-4),
    energy_tol=float(OmegaConf.select(
      _gs_cfg, "dft.solver.energy_tol", default=float(_gs_cfg.dft.solver.ctol)
    )),
    final_density_tol=float(OmegaConf.select(_gs_cfg, "dft.solver.final_density_tol", default=1e-5)),
    final_energy_tol=float(OmegaConf.select(_gs_cfg, "dft.solver.final_energy_tol", default=1e-7)),
    diis_history=int(OmegaConf.select(_gs_cfg, "dft.solver.diis_history_size", default=8)),
    mixing_beta=float(OmegaConf.select(_gs_cfg, "dft.solver.mixing_beta", default=0.5)),
    kerker=bool(OmegaConf.select(_gs_cfg, "dft.solver.kerker", default=False)),
    lobpcg_iters_first=int(OmegaConf.select(_gs_cfg, "dft.solver.lobpcg_iters_first", default=20)),
    lobpcg_iters=int(OmegaConf.select(_gs_cfg, "dft.solver.lobpcg_iters", default=8)),
    lobpcg_method=str(OmegaConf.select(_gs_cfg, "dft.solver.lobpcg_method", default="lobpcg3")),
    lobpcg_rtol=float(OmegaConf.select(_gs_cfg, "dft.solver.lobpcg_rtol", default=0.0)),
    single_poisson=bool(OmegaConf.select(_gs_cfg, "dft.solver.single_poisson", default=True)),
    e_nn=float(e_nn_precomputed),
    poisson_tol=float(OmegaConf.select(_gs_cfg, "dft.solver.hartree_tol", default=1e-8)),
    poisson_maxiter=int(OmegaConf.select(_gs_cfg, "dft.solver.hartree_maxiter", default=200)),
    hartree_scf=str(OmegaConf.select(_gs_cfg, "dft.solver.hartree_scf", default="full")),
    hartree_scf_eta=float(OmegaConf.select(_gs_cfg, "dft.solver.hartree_scf_eta", default=0.1)),
    hartree_scf_iters=int(OmegaConf.select(_gs_cfg, "dft.solver.hartree_scf_iters", default=10)),
    tpa_shift=float(OmegaConf.select(_gs_cfg, "dft.solver.tpa_shift", default=1.0)),
    precond=str(OmegaConf.select(_gs_cfg, "dft.solver.precond", default="tpa")),
    precond_shift=float(OmegaConf.select(_gs_cfg, "dft.solver.precond_shift", default=1.0)),
    precond_cg=int(OmegaConf.select(_gs_cfg, "dft.solver.precond_cg", default=4)),
    kinetic_dealias=bool(kinetic_dealias),
    compact_h=_cfg_flag(OmegaConf.select(_gs_cfg, "dft.solver.compact_h", default=False)),
    kinetic_col_chunk=int(kinetic_col_chunk),
    density_col_chunk=int(density_col_chunk_cfg),
    nl_grid=str(_nl_grid),
    density_perms=_rho_perms,
    time_parts=_cfg_flag(OmegaConf.select(_gs_cfg, "flow_adapt.time_scf_parts", default=False)),
  )
  _scf_kernels = _make_scf_diis_kernels(_scf_setup)
  _scf_diis_calls = {"n": 0}

  _coarse_levels = OmegaConf.select(_gs_cfg, "dft.solver.scf_coarse_dealias", default=None)
  _coarse_levels = (
    [] if _coarse_levels in (None, "", "none", "None", "null")
    else [_coarse_levels] if isinstance(_coarse_levels, str) else [str(x) for x in _coarse_levels]
  )
  _start_kmesh = OmegaConf.select(_gs_cfg, "dft.solver.scf_start_kmesh", default=None)
  _start_kmesh = None if _start_kmesh is None else [int(x) for x in _start_kmesh]
  _start_dealias = str(OmegaConf.select(_gs_cfg, "dft.solver.scf_start_dealias", default="triple"))
  if _coarse_levels or _start_kmesh:
    if not _vext_projected or use_ncpp or finite_enabled or truncate_to_coarse:
      raise ValueError("dft.solver.scf_coarse_dealias and scf_start_kmesh need "
                       "fdpw.vext_quadrature=projected and bare nuclei")
    for _k in ("flow_adapt.enabled", "geo_opt.enabled"):
      if _cfg_flag(OmegaConf.select(_gs_cfg, _k, default=False)):
        raise ValueError(f"dft.solver.scf_coarse_dealias and scf_start_kmesh are for a frozen map: set {_k}=false")
  if _coarse_levels:
    _sizes = [int(np.prod(_fine_shape_for_dealias(tuple(int(x) for x in grid_shape_coarse), _l)))
              for _l in [*_coarse_levels, str(dealias_method)]]
    if _sizes != sorted(set(_sizes)):
      raise ValueError(
        f"dft.solver.scf_coarse_dealias={_coarse_levels}: the levels must go from coarse to fine "
        f"and stay below the production level {dealias_method}")

  def _kmesh_setup(mesh):
    """(kpts_xi, occ) of a smaller k-mesh, reduced and weighted like the production mesh."""
    if all(n == 1 for n in mesh):
      return np.zeros((1, dim)), occ_module.param_init(
        key_occ, num_bands=num_bands, num_electrons=num_e, num_kpts=1, spin=crystal_spin,
        method="gamma", spin_restricted=spin_restricted)
    from fdpw._vendor.kpts import make_kpts as _mk, make_kpts_full_mesh as _mk_full

    if k_mesh_mode == "ibz":
      _kc, _w = _mk(mesh, A_np, positions=np.linalg.solve(A_np.T, np.asarray(crystal.positions).T).T,
                    numbers=np.asarray(crystal.charges), time_reversal=True)
      _w = np.asarray(_w)
    else:
      _kc = _mk_full(mesh, A_np, with_gamma=True, wrap_around=True, dimension=dim)
      _w = np.full(int(_kc.shape[0]), 1.0 / int(_kc.shape[0]))
    _kx0 = np.asarray(_kc) @ A_np.T / (2.0 * np.pi)
    if _k_canonical:
      from fdpw.symmetry_grid import canonical_kpoint_images as _canon

      _kx0 = np.asarray(_canon(_kx0, 2.0 * np.pi * np.linalg.inv(A_np).T))
    _nk0 = int(_kx0.shape[0])
    _occ0 = occ_module.param_init(
      key_occ, num_bands=num_bands, num_electrons=num_e, num_kpts=_nk0, spin=crystal_spin,
      method="uniform", spin_restricted=spin_restricted)
    return _kx0, _occ0 * (jnp.asarray(_w).reshape(1, _nk0, 1) * _nk0)

  def _coarse_stage(level, mesh=None):
    """(kernels, geometry) of the same map and the same projected V_ext on a coarser grid."""
    _kin = level if kinetic_dealias else None
    if str(flow_dir) == "identity":
      K_c = identity_lb_kernels(grid_shape_coarse, crystal.cell_vectors, level, kin_dealias_method=_kin)
    else:
      K_c = get_lb_kernels(flow=flow_model, grid_shape=grid_shape_coarse, dealias_method=level,
                           kin_dealias_method=_kin)
    _shape_c = tuple(int(x) for x in K_c.grid_shape_fine)
    _Gc_c, _Gf_c = build_fft_grids(K_c.grid_shape_coarse, K_c.grid_shape_fine, dim)
    _perms_c = None
    if _sym_ops is not None:
      from fdpw.symmetry_grid import grid_orbits as _go_c, grid_permutations as _gp_c

      _perms_c = (_go_c if _sym_by_orbits else _gp_c)(_sym_ops[0], _sym_ops[1], _shape_c)
    _geom_c = {
      "K": K_c, "G_grid_coarse": _Gc_c, "G_grid_fine": _Gf_c,
      "vext_xi": _vq_band_crop(_geom_arrays["vext_xi"], _vq_fine_shape, _shape_c, _vq_coarse_shape),
    }
    _other = {}
    if mesh is not None:
      _other = dict(zip(("kpts_xi", "occ"), _kmesh_setup(mesh)))
    return _make_scf_diis_kernels(replace(_scf_setup, density_perms=_perms_c, **_other)), _geom_c

  def _scf_diis_runner(init_state, epochs_override=None, final=False, tols=None):
    _scf_diis_calls["n"] += 1
    _kw = dict(
      final=bool(final), residual_fn=ks_residual_fn,
      label=" #%d%s" % (_scf_diis_calls["n"], " final" if final else ""),
      **({} if tols is None else {"energy_tol": tols[0], "density_tol": tols[1]}),
    )
    if (_coarse_levels or _start_kmesh) and final:
      params_new, metrics_new, info_new = _run_scf_diis_coarse_first(
        ([("%s %dx%dx%d" % (_start_dealias, *_start_kmesh), partial(_coarse_stage, _start_dealias, _start_kmesh))]
         if _start_kmesh else []) + [(_l, partial(_coarse_stage, _l)) for _l in _coarse_levels],
        _scf_kernels, _geom_arrays, init_state.params, loss_fn,
        coarse_energy_tol=float(OmegaConf.select(
          _gs_cfg, "dft.solver.scf_coarse_energy_tol", default=_scf_setup.final_energy_tol)),
        coarse_density_tol=float(OmegaConf.select(
          _gs_cfg, "dft.solver.scf_coarse_density_tol", default=_scf_setup.final_density_tol)),
        **_kw,
      )
      logging.info(
        "[ground_state] SCF stages: %s; %s (production) %d iterations %.1fs",
        "; ".join("%s %d iterations %.1fs E=%.8f%s" % (
          _r["level"], _r["n_iter"], _r["wall_s"], _r["E"], "" if _r["converged"] else " NOT CONVERGED")
          for _r in info_new["coarse"]),
        dealias_method, info_new["n_iter"], info_new["wall_s"],
      )
    else:
      params_new, metrics_new, info_new = _run_scf_diis_inner(
        _scf_kernels, _geom_arrays, init_state.params, loss_fn, **_kw)
    new_state = replace(
      init_state, params=params_new, step=jnp.array(info_new["n_iter"], dtype=jnp.int32),
    )
    perf = {"scf_iters": float(info_new["n_iter"]), "scf_wall_s": float(info_new["wall_s"])}
    if "coarse" in info_new:
      perf["scf_coarse_iters"] = float(sum(_r["n_iter"] for _r in info_new["coarse"]))
      perf["scf_coarse_wall_s"] = float(sum(_r["wall_s"] for _r in info_new["coarse"]))
    return new_state, metrics_new, perf

  logging.info(
    "[ground_state] inner SCF = density-mixing DIIS + LOBPCG (fdpw_scf_inner): "
    "nk=%d (%s, sum(occ)=%.8f), inner<=%d iters (dE<%.0e, rho<%.0e), final<=%d iters "
    "(dE<%.0e, rho<%.0e), hist=%d beta=%.2f kerker=%s lobpcg=%d/%d(%s) single_poisson=%s xc=%s ncpp=%s",
    _scf_setup.num_kpts, k_mesh_mode, _scf_setup.occ_sum,
    _scf_setup.inner_max_iter, _scf_setup.energy_tol, _scf_setup.density_tol,
    _scf_setup.max_iter, _scf_setup.final_energy_tol, _scf_setup.final_density_tol,
    _scf_setup.diis_history, _scf_setup.mixing_beta, _scf_setup.kerker,
    _scf_setup.lobpcg_iters_first, _scf_setup.lobpcg_iters, _scf_setup.lobpcg_method,
    _scf_setup.single_poisson, _scf_setup.xc_functional, _scf_setup.use_ncpp,
  )

  flow_adapt_enabled = bool(
    OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.enabled", default=False)
  )

  if flow_adapt_enabled:
    n_outer = int(OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.n_outer", default=5))
    inner_iters_override = OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.inner_iters", default=None)
    _gygi_mu = float(OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.gygi_mu_shear", default=0.0
    ))
    _gygi_mu_comp = float(OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.gygi_mu_comp", default=0.0
    ))
    _gygi_cartesian = str(OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.gygi_cartesian", default=False
    )).strip().lower() in ("true", "1", "yes", "on")
    hartree_gradient = str(OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.hartree_gradient", default="gygi"))
    _flow_vext_nufft_raw = OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.vext_use_nufft", default=True
    )
    _flow_vext_nufft = str(_flow_vext_nufft_raw).strip().lower() not in (
      "false", "0", "no", "none", "off"
    )
    _flow_vext_chunk = int(OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.vext_chunk", default=2048
    ))
    if not _flow_vext_nufft:
      logging.info(
        "[flow_adapt] V_ext inside the flow surrogate uses the DIRECT transform "
        "(chunk=%d), not the NUFFT: the NUFFT's 1e-6 noise floor defeats the line search",
        _flow_vext_chunk,
      )
    hartree_gradient = hartree_gradient.lower()
    if hartree_gradient not in op.HARTREE_GRADIENT_MODES:
      raise ValueError(
        f"flow_adapt.hartree_gradient must be one of {op.HARTREE_GRADIENT_MODES}, "
        f"got {hartree_gradient!r}"
      )
    if hartree_gradient == "envelope" and int(ctx.cfg.ground_state.fdpw.poisson_n_iter) > 0:
      raise ValueError(
        "flow_adapt.hartree_gradient=envelope needs a converged Poisson solve: set "
        "fdpw.poisson_n_iter=0 (got %d)" % int(ctx.cfg.ground_state.fdpw.poisson_n_iter)
      )
    vext_stop_gradient_in_flow = bool(OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.vext_stop_gradient", default=False
    ))

    flow_graphdef, flow_params, flow_others = nnx.split(flow_model, nnx.Param, ...)
    if _fg_enabled and _fg_diag["startup"] is not None:
      _fg_cache["params"], _fg_cache["rec"] = flow_params, _fg_rec0
    _inner_scf_hist: list[dict] = []
    _ckpt_enabled = bool(OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.checkpoint", default=False))
    _outer_solver = str(OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.outer_solver", default="adam"
    )).lower()
    if _outer_solver != "bfgs":
      raise ValueError("The map optimizer must be bfgs")
    _cap_project = getattr(flow_model, "cap_mode", "normalize") == "project"
    if _cap_project and _outer_solver == "bfgs":
      raise ValueError("The map optimizer requires unprojected coefficients")
    if _fg_enabled:
      if bool(_fg_cfg.floor_projection) and _outer_solver == "bfgs":
        from fdpw.fold_guard import (
          is_layered_potential_map as _fg_layered0,
          is_linear_fourier_map as _fg_lin_fourier0,
          is_linear_one_layer_map as _fg_lin_ip0,
        )

        _lin0 = (_fg_lin_ip0(flow_model) if _fg_one_layer
                 else _fg_lin_fourier0(flow_model) or _fg_layered0(flow_model))
        if not _lin0:
          _base0 = getattr(flow_model, "base", flow_model)
          if type(_base0).__name__ == "FourierFlow" and getattr(_base0, "_coeffs_max", None) is not None:
            _why0 = ("its coefficients are tanh-capped; ground_state.fourier_coeffs_max is read only "
                     "with fourier_init=zero (the gygi init always caps at 0.05): use "
                     "++ground_state.fourier_init=zero ++ground_state.fourier_coeffs_max=null")
          else:
            _why0 = ("the map is not linear in its parameters (invpot_theta_max, an MLP head "
                     "(invpot_hidden) or several layers)")
          raise ValueError(
            f"fold_guard.floor_projection is on, but the {type(flow_model).__name__} map cannot "
            f"take the floor constraints: {_why0}; or set "
            "ground_state.flow_adapt.fold_guard.floor_projection=false for the hard rejection"
          )
    current_scf_state = state0

    _dealias = OmegaConf.select(ctx.cfg.ground_state, "fdpw.dealias_method", default="double")
    _poisson_n_raw = ctx.cfg.ground_state.fdpw.poisson_n_iter
    _poisson_n = None if _poisson_n_raw == 0 else _poisson_n_raw
    _poisson_tol = (
      _poisson_tol_cfg if _hartree_unified else float(ctx.cfg.ground_state.fdpw.poisson_tol)
    )
    _poisson_maxiter = (
      _poisson_maxiter_cfg if _hartree_unified
      else int(ctx.cfg.ground_state.fdpw.poisson_maxiter)
    )
    _anc_a = ctx.cfg.ground_state.fdpw.anc.a
    _kpts_xi_flow = jnp.asarray(kpts_xi)

    def _flow_energy_fn(fp, c_exp, V0, occ_current, pos_in, e_nn_in):
      """Scalar flow objective: the sum of _flow_energy_terms_fn (same traced ops)."""
      _t = _flow_energy_terms_fn(fp, c_exp, V0, occ_current, pos_in, e_nn_in)
      return jnp.real(_t["kin"] + _t["h"] + _t["ext"] + _t["xc"] + _t["nn"] + _t["nl"])

    def _flow_energy_terms_fn(fp, c_exp, V0, occ_current, pos_in, e_nn_in):
      """Evaluate total energy for flow gradient.

      Differentiate with respect to the map at fixed orbitals. The
      Hartree term uses the envelope or the configured Poisson solve.
      """
      fm = nnx.merge(flow_graphdef, fp, flow_others)
      K_new = get_lb_kernels(flow=fm, grid_shape=grid_shape_coarse, dealias_method=_dealias,
                             kin_dealias_method=kin_dealias_method, cell_vectors=A)
      rho = _density_for_kmesh(K_new, c_exp, occ_current)

      G_grid_c_new, G_grid_f_new = build_fft_grids(
        K_new.grid_shape_coarse, K_new.grid_shape_fine, dim
      )
      e_kin = _kinetic_for_kmesh(K_new, c_exp, occ_current, G_grid_c_new)
      if hartree_gradient == "gygi" and not _hartree_unified:
        e_h_kshm = op.hartree(K_new, rho, V0=V0, kohn_sham=True,
                               n_iter=_poisson_n, G_grid_fine=G_grid_f_new)[0]
        e_h = e_h_kshm - jax.lax.stop_gradient(0.5 * e_h_kshm)
      elif hartree_gradient == "ad_through_pcg" and not _hartree_unified:
        e_h, _, _ = op.hartree(K_new, rho, V0=V0, kohn_sham=False,
                                n_iter=_poisson_n, G_grid_fine=G_grid_f_new)
      else:
        e_h = op.hartree_for_gradient(
          K_new, rho, V0, mode=hartree_gradient, n_iter=_poisson_n,
          tol=_poisson_tol_cfg, maxiter=_poisson_maxiter_cfg, G_grid_fine=G_grid_f_new,
        )[0]
      e_xc_val = op.exc_lda(K_new, rho, functional=xc_functional, kohn_sham=False)

      if _vext_projected:
        W_new = _vq_project(fm.forward, pos_in, _vq_shape, K_new.grid_shape_fine,
                            )
        if vext_stop_gradient_in_flow:
          W_new = jax.lax.stop_gradient(W_new)
        e_ext = op.external(K_new, rho, W_new)
        e_nl = 0.0
      else:
        r_new = (K_new.R_coarse if truncate_to_coarse else K_new.R).reshape(-1, dim)
        if not finite_enabled:
          r_new = post_proc_r_grid(A, r_new)
        if vext_stop_gradient_in_flow:
          r_new = jax.lax.stop_gradient(r_new)
        if _vext_ad is not None:
          vext_new = _vext_ad(r_new, pos_in)
        else:
          vext_new = vext(
            r_new, A, pos_in, charges,
            G_grid_fine=G_grid_for_vext, g_mask=_vext_g_mask, R_grid=R_ewald, bandwidth=bandwidth,
            use_nufft=(use_nufft and _flow_vext_nufft), a=_anc_a, finite=finite_enabled,
            chunk_size=(None if _flow_vext_nufft else _flow_vext_chunk),
          )
        vext_new_grid = vext_new.reshape(
          K_new.grid_shape_coarse if truncate_to_coarse else K_new.grid_shape_fine
        )
        if vext_stop_gradient_in_flow:
          vext_new_grid = jax.lax.stop_gradient(vext_new_grid)
        if not finite_enabled:
          vext_new_grid = _apply_vext_gauge(vext_new_grid, K_new, truncate_to_coarse)

        if use_ncpp:
          v_loc_xi_new, beta_xi_new = _ncpp_grid_terms(
            K_new, stop_gradient=vext_stop_gradient_in_flow,
          )
          e_ext = op.ncpp_local(K_new, rho, v_loc_xi_new)
          e_nl = op.ncpp_nonlocal(
            K_new, c_exp, occ_current, psi_nl_g, float(vol), beta_xi=beta_xi_new,
            grid=_nl_grid,
          )
        else:
          if split_vext_energy and R_ewald is not None and not finite_enabled:
            from fdpw.potential import _ewald_short_range_at_points
            v_sr_new_alt = _ewald_short_range_at_points(
              r_new, A, pos_in, charges, R_ewald, bandwidth,
              a=_anc_a, b=None, add_zero_freq=False,
            )
            v_sr_new_alt_grid = v_sr_new_alt.reshape(
              K_new.grid_shape_coarse if truncate_to_coarse else K_new.grid_shape_fine
            )
            if vext_stop_gradient_in_flow:
              v_sr_new_alt_grid = jax.lax.stop_gradient(v_sr_new_alt_grid)
            v_sr_new_alt_grid = _apply_vext_gauge(v_sr_new_alt_grid, K_new, truncate_to_coarse)
            e_ext = op.external_split(
              K_new, rho, v_sr_new_alt_grid,
              pos_in, charges, G_grid_for_vext, bandwidth, A,
            )
          else:
            e_ext = op.external(K_new, rho, vext_new_grid)
          e_nl = 0.0

      return {
        "kin": e_kin, "h": e_h, "ext": e_ext, "xc": e_xc_val, "nn": e_nn_in, "nl": e_nl,
      }

    _flow_energy_grad_fn = jax.jit(jax.value_and_grad(_flow_energy_fn))

    _any_reg = _gygi_mu > 0 or _gygi_mu_comp > 0
    if _any_reg:
      def _regularizer_fn(fp):
        fm = nnx.merge(flow_graphdef, fp, flow_others)
        total_reg = jnp.float64(0.0)

        if _gygi_mu > 0 or _gygi_mu_comp > 0:
          K_gy = get_lb_kernels(
            flow=fm, grid_shape=grid_shape_coarse, dealias_method=_dealias
          )
          g_inv_gy = K_gy.g_inv_coarse
          _meas = (2.0 * jnp.pi) ** dim
          if _gygi_cartesian:
            from fdpw.elastic import gygi_elastic_energy

            total_reg = total_reg + gygi_elastic_energy(
              g_inv_gy, crystal.cell_vectors, _gygi_mu, _gygi_mu_comp
            )
          elif _gygi_mu > 0:
            total_reg = total_reg + _gygi_mu * _meas * jnp.mean(
              jnp.trace(g_inv_gy, axis1=-2, axis2=-1)
            )
          if _gygi_mu_comp > 0 and not _gygi_cartesian:
            total_reg = total_reg + _gygi_mu_comp * _meas * jnp.mean(
              jnp.linalg.det(g_inv_gy)
            )

        return total_reg

      _regularizer_grad_fn = jax.jit(jax.value_and_grad(_regularizer_fn))

    @jax.jit
    def _rebuild_lb_kernels(fp):
      """Rebuild LB kernels from flow params (JIT-cached)."""
      fm = nnx.merge(flow_graphdef, fp, flow_others)
      fn = get_lb_kernels_fn(
        fm, grid_shape_coarse, _dealias, kin_dealias_method=kin_dealias_method,
        cell_vectors=A,
      )
      return fn()

    @jax.jit
    def _compute_vext_on_grid(r_flat, pos_in):
      """Compute vext on a new real-space grid (JIT-cached).

      `pos_in` is an explicit JAX input (not closed-over) so the same compiled
      function is reused across ionic geometries during online flow_adapt.
      """
      r_proc = r_flat if finite_enabled else post_proc_r_grid(A, r_flat)
      v = vext_fn(
        r_proc, A, pos_in, charges,
        G_grid_fine=G_grid_for_vext, g_mask=_vext_g_mask,
        R_grid=R_ewald if not finite_enabled else None,
        bandwidth=(
          None
          if (not finite_enabled and R_ewald is None)
          else (bandwidth if not finite_enabled else None)
        ),
        use_nufft=use_nufft,
        a=_anc_a,
        finite=finite_enabled,
        chunk_size=None,
      )
      return v

    if _vext_projected:
      @jax.jit
      def _compute_vext_projected(fp, pos_in):
        """Projected V_ext on the density grid for flow params fp (gauge removed)."""
        fm = nnx.merge(flow_graphdef, fp, flow_others)
        return _vq_project(fm.forward, pos_in, _vq_shape, _vq_fine_shape,
                           )

      @jax.jit
      def _compute_vext_projected_canary(fp, pos_in):
        """The same field at the canary quadrature M_V' ~ M_V + N."""
        fm = nnx.merge(flow_graphdef, fp, flow_others)
        return _vq_project(fm.forward, pos_in, _vq_canary_shape, _vq_fine_shape,
                           point=_vq_point_canary)

      def _vq_after_rebuild(K_, W_, fm, fp, *, kind="rebuild", label=None, canary=None):
        """sigma_max, cap usage and (policy permitting) the canary of a freshly rebuilt map.

        canary=None follows the policy: at every rebuild when N <=
        fdpw.vext_quad_canary_every_rebuild_max_n, otherwise only where the caller asks
        (map snapshots, the final state). The density is that of the current SCF orbitals:
        S = rho J does not depend on the map, so any converged S of a nearby map serves.
        """
        _vq_diag["n_rebuilds"] += int(kind == "rebuild")
        _run = _vq_canary_every_rebuild if canary is None else bool(canary)
        return _vq_record(
          K_, W_, fm, kind=kind,
          label=("rebuild %d" % _vq_diag["n_rebuilds"]) if label is None else label,
          scf_params=current_scf_state.params,
          canary_W=(lambda: _compute_vext_projected_canary(fp, positions)) if _run else None,
        )

    import time as _time

    _warm_start = bool(OmegaConf.select(
      ctx.cfg.ground_state, "flow_adapt.warm_start", default=True
    ))
    if _warm_start and n_outer > 0:
      logging.info(
        "[flow_adapt] warm-start: full SCF at initial flow before outer loop"
      )
      _t0_ws = _time.perf_counter()
      current_scf_state, ws_metrics, _ws_perf = _scf_diis_runner(current_scf_state, final=True)
      _t1_ws = _time.perf_counter()
      _inner_scf_hist.append({
        "phase": "warm_start",
        "outer_step": 0,
        "E_total": float(np.real(np.asarray(ws_metrics.get("E_total", float("nan"))))),
        **scf_status(ws_metrics, solver_kind=solver_kind),
      })
      logging.info(
        "[flow_adapt] warm-start done: E_total=%.6f (%.1fs)",
        ws_metrics.get("E_total", float("nan")), _t1_ws - _t0_ws,
      )

    def _lb_kernels_of(fp):
      """LBKernels of the map fp."""
      (s, m_loc, R, R_coarse, Aprime, g_inv, s_coarse, g_inv_coarse, Jinv_coarse,
       Aprime_kin, g_inv_kin) = _rebuild_lb_kernels(fp)
      return LBKernels(
        s=s, m=m_loc, R=R, R_coarse=R_coarse, Aprime=Aprime,
        g_inv=g_inv, s_coarse=s_coarse, g_inv_coarse=g_inv_coarse,
        grid_shape_coarse=grid_shape_coarse,
        grid_shape_fine=_fine_shape_for_dealias(tuple(grid_shape_coarse), _dealias),
        Jmat_inv=Jinv_coarse,
        Aprime_fine=Aprime_kin, grid_shape_kin=_kin_grid_shape, g_inv_kin=g_inv_kin,
      )

    def _rebuild_after_flow_update(flow_params, canary=None):
      """Rebuild kernels, grids, V_ext (and NCPP terms) for a new map; updates _geom_arrays (canary:
      see _vq_after_rebuild) and returns (flow_model, K, G_grid_coarse, G_grid_fine, G_grid_phys, vext_xi)."""
      _t0_rebuild = _time.perf_counter()
      K = _lb_kernels_of(flow_params)
      jax.block_until_ready(K.s)
      _t1_rebuild = _time.perf_counter()

      flow_model = nnx.merge(flow_graphdef, flow_params, flow_others)
      logging.info("[flow_adapt] LB kernels rebuilt (%.1fs)", _t1_rebuild - _t0_rebuild)

      G_grid_coarse, G_grid_fine = build_fft_grids(K.grid_shape_coarse, K.grid_shape_fine, dim)
      G_grid_phys = g_vectors(np.asarray(A), tuple(K.grid_shape_coarse))

      _t0_vext = _time.perf_counter()
      if _vext_projected:
        vext_xi = _compute_vext_projected(flow_params, positions)
        jax.block_until_ready(vext_xi)
      else:
        r_flat = (
          K.R_coarse.reshape(-1, K.R_coarse.shape[-1])
          if truncate_to_coarse
          else K.R.reshape(-1, K.R.shape[-1])
        )
        vext_flat = _compute_vext_on_grid(r_flat, positions)
        jax.block_until_ready(vext_flat)
        vext_xi = vext_flat.reshape(
          K.grid_shape_coarse if truncate_to_coarse else K.grid_shape_fine
        )
        if not finite_enabled:
          vext_xi = _apply_vext_gauge(vext_xi, K, truncate_to_coarse)
      _t1_vext = _time.perf_counter()
      logging.info("[flow_adapt] vext recomputed (%.1fs)", _t1_vext - _t0_vext)

      if use_ncpp:
        v_loc_xi, ncpp_beta_xi = _ncpp_grid_terms(K)

      _geom_arrays["K"] = K
      _geom_arrays["vext_xi"] = vext_xi
      _geom_arrays["G_grid_coarse"] = G_grid_coarse
      _geom_arrays["G_grid_fine"] = G_grid_fine
      _geom_arrays["G_grid_phys"] = G_grid_phys
      if use_ncpp:
        _geom_arrays["ncpp_v_loc"] = v_loc_xi
        _geom_arrays["ncpp_beta_xi"] = ncpp_beta_xi
      if _vext_projected:
        _vq_after_rebuild(K, vext_xi, flow_model, flow_params, canary=canary)

      return flow_model, K, G_grid_coarse, G_grid_fine, G_grid_phys, vext_xi

    if _fg_enabled:
      _fg_fin = dict(_fg_verdict_of(flow_params, where="final map"))
      _fg_diag["final_map"] = _fg_fin
      if not _fg_fin["ok"]:
        logging.error(
          "[fold_guard] the map handed to the final SCF fails the guard (%s); do not use "
          "this run", _fg_fin["reason"],
        )

    _flow_adapt_summary = {
      "outer_solver": _outer_solver,
      "n_outer_cap": int(n_outer),
      "cap_mode": str(getattr(flow_model, "cap_mode", "n/a")),
      "solver_kind_requested": str(_requested_kind),
      "solver_kind_resolved": str(solver_kind),
      "inner_scf": _inner_scf_hist,
    }
    if _fg_enabled:
      _flow_adapt_summary["fold_guard"] = _fg_public()

    if _outer_solver == "bfgs":
      from fdpw.flow_state_io import save_flow_state as _save_flow_state
      from fdpw.outer_bfgs import OuterBfgsConfig, run_outer_bfgs, trial_scf_tolerances

      _bfgs_grad_tol_cfg = OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.flow_grad_tol", default=None
      )
      _bfgs_trial_final = bool(OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_trial_final", default=True
      ))
      _bfgs_noise_tol_cfg = OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_noise_tol", default=None
      )
      _etol_inner_bfgs = float(OmegaConf.select(
        ctx.cfg.ground_state, "dft.solver.energy_tol",
        default=float(ctx.cfg.ground_state.dft.solver.ctol),
      ))
      if _bfgs_noise_tol_cfg is not None:
        _bfgs_noise_tol = float(_bfgs_noise_tol_cfg)
      elif _bfgs_trial_final:
        _bfgs_noise_tol = _etol_inner_bfgs
      else:
        _bfgs_noise_tol = max(20.0 * _etol_inner_bfgs, 1e-7)
      _bfgs_cfg = OuterBfgsConfig(
        memory=int(OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.bfgs_memory", default=10)),
        max_step=float(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_max_step", default=0.05
        )),
        c1=float(OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.bfgs_c1", default=1e-4)),
        max_backtracks=int(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_max_backtracks", default=8
        )),
        min_step=float(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_min_step", default=1e-5
        )),
        trust_grow=float(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_trust_grow", default=1.3
        )),
        trust_shrink=float(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_trust_shrink", default=0.25
        )),
        max_stalls=int(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_max_stalls", default=3
        )),
        interpolate=bool(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_interpolate", default=True
        )),
        noise_tol=float(_bfgs_noise_tol),
        grad_tol=float(1e-3 if _bfgs_grad_tol_cfg is None else _bfgs_grad_tol_cfg),
        energy_tol=float(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.flow_energy_tol", default=1e-4
        )),
        n_outer=int(n_outer),
        window_tol=float(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_window_tol_mev", default=0.0
        )) * len(np.asarray(charges)) / 27211.386245988,
        window_frac=float(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_window_frac", default=0.5
        )),
        window_min=int(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_window_min", default=40
        )),
        lagrangian_pairs=bool(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_lagrangian_pairs", default=False
        )),
        h0_every=int(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_start_metric_every", default=0
        )),
      )
      _bfgs_scf_eta = float(OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_scf_eta", default=0.0
      ))
      _bfgs_loose_e = float(OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_scf_loose_energy_tol", default=1e-6
      ))
      _bfgs_loose_rho = float(OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_scf_loose_density_tol", default=1e-5
      ))
      if _bfgs_scf_eta > 0.0 and solver_kind != "scf_diis":
        raise ValueError("flow_adapt.bfgs_scf_eta needs dft.solver.kind=scf_diis")

      def _bfgs_trial_tols():
        """(energy_tol, density_tol) of the next trial SCF; None = the configured set."""
        if not _bfgs_scf_eta > 0.0:
          return None
        return trial_scf_tolerances(
          _bfgs_scf_eta, _bfgs_holder["last_dF"], _bfgs_holder["trials_since_accept"],
          (_scf_setup.final_energy_tol, _scf_setup.final_density_tol),
          (_bfgs_loose_e, _bfgs_loose_rho),
        )

      _bfgs_canary_every = int(OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_canary_every", default=0
      )) if _vext_projected else 0
      _inner_epochs_bfgs = int(inner_iters_override) if inner_iters_override is not None else None

      def _bfgs_converged_orbitals(st):
        c_flat_b = waves.unitary(jax.lax.stop_gradient(st.params["c"]), complex=True)
        c_exp_b = waves.expand_coefficient(c_flat_b, freq_mask)
        V_b = jax.lax.stop_gradient(st.params["V"])
        if optimize_occ:
          occ_b = occ_module.occupation(
            st.params["occ"], num_kpts, num_e, crystal_spin, occ_method, spin_restricted,
          )
        else:
          occ_b = occ
        return c_exp_b, V_b, jax.lax.stop_gradient(occ_b)

      def _bfgs_value_grad(fp_eval, st, m):
        """(F, grad, info) at map fp_eval from its converged SCF state st and metrics m.

        The objective is the converged SCF energy plus the shear energy, if requested.
        We differentiate the energy at fixed orbitals and add the shear gradient.
        The energy computed along this path should equal the SCF energy before regularization."""
        c_exp_b, V_b, occ_b = _bfgs_converged_orbitals(st)
        flow_loss_b, flow_grad_b = _flow_energy_grad_fn(
          fp_eval, c_exp_b, V_b, occ_b, positions, e_nn_precomputed
        )
        jax.block_until_ready(flow_grad_b)
        if _any_reg:
          reg_b, reg_grad_b = _regularizer_grad_fn(fp_eval)
          flow_grad_b = jax.tree.map(lambda g, rg: g + rg, flow_grad_b, reg_grad_b)
          reg_b = float(reg_b)
        else:
          reg_b = 0.0
        e_scf_b = float(np.real(np.asarray(m.get("E_total", float("nan")))))
        e_sur_b = float(flow_loss_b)
        info_b = {
          "E_scf": e_scf_b,
          "E_surrogate": e_sur_b,
          "surrogate_gap": e_sur_b - e_scf_b,
          "E_reg": reg_b,
          "scf_steps": int(np.asarray(st.step)),
          "ks_res": float(m.get("ks_res", float("nan"))),
          "rho_delta": float(m.get("rho_delta", float("nan"))),
          "scf_state": st,
        }
        return e_scf_b + reg_b, flow_grad_b, info_b

      _bfgs_reject_vext = str(OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_reject_unconverged_vext", default=False
      )).strip().lower() in ("true", "1", "yes", "on")
      if _bfgs_reject_vext and _bfgs_canary_every > 0:
        raise ValueError("flow_adapt.bfgs_reject_unconverged_vext scores every trial by its canary: "
                         "set flow_adapt.bfgs_canary_every=0")
      _bfgs_holder = {"scf_state": current_scf_state, "n_scf": 0, "n_trials": 0, "last_fg_rec": None,
                      "last_dF": None, "last_F": None, "trials_since_accept": 0, "n_accepted": 0}

      def _bfgs_objective(fp_trial):
        nonlocal flow_model, K, G_grid_coarse, G_grid_fine, G_grid_phys, vext_xi
        if _fg_enabled:
          _bfgs_holder["n_trials"] += 1
          _fg_rec_b = _fold_check(fp_trial, where=f"bfgs trial {_bfgs_holder['n_trials']}")
          _bfgs_holder["last_fg_rec"] = _fg_rec_b
          if not _fg_rec_b["ok"]:
            _fg_diag["n_rejected"] += 1
            _fg_diag["events"].append({
              "bfgs_trial": int(_bfgs_holder["n_trials"]), "rejected": True, "full": _fg_rec_b,
            })
            logging.info(
              "[fold_guard] L-BFGS trial %d rejected (%s): scored +inf, the line search "
              "backtracks", _bfgs_holder["n_trials"], _fg_rec_b["reason"],
            )
            return float("inf"), None, {"fold_guard_rejected": 1.0}
          _fg_cache["params"], _fg_cache["rec"] = fp_trial, _fg_rec_b
        from fdpw.vext_recipe import VextQuadratureError

        _canary_max0 = _vq_diag["canary_max"] if _vext_projected else None
        try:
          flow_model, K, G_grid_coarse, G_grid_fine, G_grid_phys, vext_xi = _rebuild_after_flow_update(
            fp_trial, canary=False if _bfgs_canary_every > 0 else None)
        except VextQuadratureError as _e_quad:
          if not _bfgs_reject_vext:
            raise
          _vq_diag["canary_max"] = _canary_max0
          _vq_diag["n_bfgs_rejected"] = int(_vq_diag.get("n_bfgs_rejected", 0)) + 1
          logging.info("[flow_adapt/bfgs] trial rejected, the V_ext quadrature is not converged: "
                       "scored +inf, the line search backtracks (%s)", str(_e_quad)[:160])
          return float("inf"), None, {"vext_quadrature_rejected": 1.0}
        st = replace(_bfgs_holder["scf_state"], step=jnp.array(0, dtype=jnp.int32))
        _t0_b = _time.perf_counter()
        _bfgs_holder["trials_since_accept"] += 1
        _tols_b = _bfgs_trial_tols()
        st, m, _ = _scf_diis_runner(
          st, epochs_override=_inner_epochs_bfgs, final=_bfgs_trial_final, tols=_tols_b,
        )
        _bfgs_holder["n_scf"] += 1
        _inner_scf_hist.append({
          "phase": "bfgs_trial",
          "outer_step": int(_bfgs_holder["n_scf"]),
          "E_total": float(np.real(np.asarray(m.get("E_total", float("nan"))))),
          **scf_status(m, solver_kind=solver_kind),
        })
        F_b, g_b, info_b = _bfgs_value_grad(fp_trial, st, m)
        info_b["scf_wall_s"] = _time.perf_counter() - _t0_b
        if _tols_b is not None:
          info_b["energy_noise"] = 10.0 * _tols_b[0]
        if _fg_enabled:
          info_b["fg_rec"] = _fg_rec_b
        logging.info(
          "[flow_adapt/bfgs] SCF #%d: E_scf=%.8f E_surrogate=%.8f (gap %+.2e) "
          "reg=%.3e F=%.8f ks_res=%.2e (%.1fs)",
          _bfgs_holder["n_scf"], info_b["E_scf"], info_b["E_surrogate"], info_b["surrogate_gap"],
          info_b["E_reg"], F_b, info_b["ks_res"], info_b["scf_wall_s"],
        )
        return F_b, g_b, info_b

      def _bfgs_on_accept(theta_acc, F_acc, g_acc, info_acc):
        nonlocal current_scf_state
        _bfgs_holder["scf_state"] = info_acc["scf_state"]
        current_scf_state = info_acc["scf_state"]
        if _bfgs_holder["last_F"] is not None:
          _bfgs_holder["last_dF"] = float(F_acc) - _bfgs_holder["last_F"]
        _bfgs_holder["last_F"] = float(F_acc)
        _bfgs_holder["trials_since_accept"] = 0
        _bfgs_holder["n_accepted"] += 1
        if _bfgs_canary_every > 0 and _bfgs_holder["n_accepted"] % _bfgs_canary_every == 0:
          _vq_after_rebuild(
            _lb_kernels_of(theta_acc), _compute_vext_projected(theta_acc, positions),
            nnx.merge(flow_graphdef, theta_acc, flow_others), theta_acc,
            kind="accepted", label="accepted map %d" % _bfgs_holder["n_accepted"], canary=True,
          )
        if _ckpt_enabled:
          _save_flow_state(ctx.output_dir / "state_flow_latest.pkl", flow_graphdef, theta_acc, flow_others)
        _rec_acc = info_acc.get("fg_rec") if _fg_enabled else None
        if _rec_acc is not None and _rec_acc.get("ok"):
          for _fgk in ("detL_min", "lam_min", "sigma_min"):
            _fgv = _rec_acc.get(_fgk)
            if _fgv is not None:
              _fgp = _fg_diag["min_installed"].get(_fgk)
              _fg_diag["min_installed"][_fgk] = float(_fgv) if _fgp is None else min(float(_fgp), float(_fgv))

      if _warm_start and n_outer > 0:
        _bfgs_initial = _bfgs_value_grad(flow_params, current_scf_state, ws_metrics)
        logging.info(
          "[flow_adapt/bfgs] step 0 from the warm-start SCF: E_scf=%.8f E_surrogate=%.8f "
          "(gap %+.2e)", _bfgs_initial[2]["E_scf"], _bfgs_initial[2]["E_surrogate"],
          _bfgs_initial[2]["surrogate_gap"],
        )
        if _cfg_flag(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.time_gradient_terms", default=False
        )):
          _c_t, _V_t, _occ_t = _bfgs_converged_orbitals(current_scf_state)
          _args_t = (flow_params, _c_t, _V_t, _occ_t, positions, e_nn_precomputed)
          _split = {}
          for _nm_t in ("kin", "h", "ext", "xc", "total"):
            def _term_t(*a, _n=_nm_t):
              return _flow_energy_fn(*a) if _n == "total" else jnp.real(_flow_energy_terms_fn(*a)[_n])
            _split[_nm_t] = []
            for _fn_t in (jax.jit(_term_t), jax.jit(jax.value_and_grad(_term_t))):
              jax.block_until_ready(_fn_t(*_args_t))
              _t0_t = _time.perf_counter()
              for _ in range(3):
                jax.block_until_ready(_fn_t(*_args_t))
              _split[_nm_t].append((_time.perf_counter() - _t0_t) / 3.0)
          if _scf_diis_runner is not None:
            _X_t = _scf_kernels.orthonormalize((
              jnp.asarray(current_scf_state.params["c"]["w_re"])
              + 1j * jnp.asarray(current_scf_state.params["c"]["w_im"]))[0].astype(jnp.complex128))
            _kv_t = jnp.asarray(_scf_setup.kpts_xi).reshape(_scf_setup.num_kpts, -1)[:1]
            _K_t, _Gc_t, _Gf_t = _geom_arrays["K"], _geom_arrays["G_grid_coarse"], _geom_arrays["G_grid_fine"]
            _Td_t = _scf_kernels.t_diag_kernel(_K_t, _Gc_t, _kv_t)
            _rho_t = _scf_kernels.density_kernel(_K_t, _X_t, jnp.zeros(_K_t.grid_shape_fine))[0]
            _veff_t = _scf_kernels.extras["veff_vxc_kernel"]
            _Vh_t = jnp.asarray(current_scf_state.params["V"])
            _Ve_t = _veff_t(_K_t, _rho_t, _Vh_t, _geom_arrays["vext_xi"], _Gf_t)[0]
            _H18 = jnp.eye(3 * int(_X_t.shape[-1]), dtype=jnp.complex128) + 1e-3
            _np_eigh = jax.jit(lambda h: jax.pure_callback(
              lambda x: tuple(np.linalg.eigh(np.asarray(x))),
              (jax.ShapeDtypeStruct(h.shape[:1], jnp.float64), jax.ShapeDtypeStruct(h.shape, h.dtype)), h))
            _h_t = jax.jit(lambda X, V: _scf_kernels.h_apply_factory(_K_t, _Gc_t, V, None, kvec=_kv_t)(X))
            for _nm_t, _fn_t in {
              "poisson_xc_from_zero": lambda: _veff_t(
                _K_t, _rho_t, 0.0 * _Vh_t, _geom_arrays["vext_xi"], _Gf_t),
              "poisson_xc_converged": lambda: _veff_t(_K_t, _rho_t, _Vh_t, _geom_arrays["vext_xi"], _Gf_t),
              "lobpcg_8": lambda: _scf_kernels.diag_kernel(
                _K_t, _Gc_t, _Td_t, _Ve_t, None, _X_t[0], n_iter=8, kvec=_kv_t),
              "lobpcg_4": lambda: _scf_kernels.diag_kernel(
                _K_t, _Gc_t, _Td_t, _Ve_t, None, _X_t[0], n_iter=4, kvec=_kv_t),
              "h_apply": lambda: _h_t(_X_t[0], _Ve_t),
              "density": lambda: _scf_kernels.density_kernel(_K_t, _X_t, _rho_t),
              "eigh_3n": lambda: jax.jit(jnp.linalg.eigh)(_H18),
              "eigh_3n_host": lambda: _np_eigh(_H18),
              "qr": lambda: _scf_kernels.orthonormalize(_X_t),
              "loss_fn": lambda: loss_fn(current_scf_state.params, kohn_sham=False),
              "ks_residual": lambda: ks_residual_fn(current_scf_state.params, None),
            }.items():
              try:
                jax.block_until_ready(_fn_t())
                _t0_t = _time.perf_counter()
                for _ in range(10):
                  jax.block_until_ready(_fn_t())
                _split["scf_" + _nm_t] = [(_time.perf_counter() - _t0_t) / 10.0] * 2
              except Exception as _e_t:
                logging.warning("[flow_adapt/bfgs] timing of %s failed: %r", _nm_t, _e_t)
          _flow_adapt_summary["gradient_term_seconds"] = _split
          logging.info("[flow_adapt/bfgs] seconds of (value, value and map gradient) per term: %s",
                       ", ".join("%s (%.4f, %.4f)" % (k_, *v_) for k_, v_ in _split.items()))
      else:
        _bfgs_initial = None
      _bfgs_project_fn = None
      if bool(OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_project_radial", default=False
      )):
        from jax.flatten_util import ravel_pytree as _rp_bfgs

        def _bfgs_project_fn(x_flat, v_flat):
          _xt = _rp_bfgs(flow_params)[1](jnp.asarray(np.asarray(x_flat), dtype=jnp.float64))
          _vt = _rp_bfgs(flow_params)[1](jnp.asarray(np.asarray(v_flat), dtype=jnp.float64))

          def _fix(_path, _xa, _va):
            if "theta_raw" not in jax.tree_util.keystr(_path):
              return _va
            _x2 = jnp.atleast_2d(_xa)
            _v2 = jnp.atleast_2d(_va)
            _nrm = jnp.sum(_x2 * _x2, axis=-1, keepdims=True)
            _coef = jnp.sum(_x2 * _v2, axis=-1, keepdims=True) / jnp.where(_nrm > 0, _nrm, 1.0)
            return (_v2 - _coef * _x2).reshape(jnp.shape(_va))

          _out = jax.tree_util.tree_map_with_path(_fix, _xt, _vt)
          return np.asarray(_rp_bfgs(_out)[0], dtype=np.float64)

        logging.info(
          "[flow_adapt/bfgs] radial gauge projection ON (theta_raw kept on its per-layer "
          "sphere; the certified-cap normalisation makes the radial direction nearly null)"
        )
      _bfgs_floor = None
      if _fg_enabled and bool(_fg_cfg.floor_projection):
        from fdpw.fold_guard import (
          FoldFloor as _FoldFloor,
          is_layered_potential_map as _fg_layered,
          is_linear_fourier_map as _fg_lin_fourier,
          is_linear_one_layer_map as _fg_lin_ip,
        )

        _floor_ip = bool(_fg_one_layer and _fg_lin_ip(flow_model))
        _floor_stack = _fg_layered(flow_model)
        _floor_ff = bool((not _fg_one_layer) and (_fg_lin_fourier(flow_model) or _floor_stack))
        if _floor_ip or _floor_ff:
          from jax.flatten_util import ravel_pytree as _rp_floor

          _bfgs_floor = _FoldFloor(
            _fg_gd, _fg_ot, _rp_floor(flow_params)[1], _fg_xi, _fg_J0, _fg_cfg,
            one_layer=_fg_one_layer, linear_in_scale=_floor_ip, grid_shape=_fg_fine,
            invariant_params=bool(_floor_ip or (_floor_stack and int(flow_model._n_ops) > 1)
                                  or type(flow_model).__name__ == "SymmetrizedFlow"),
          )
          logging.info(
            "[flow_adapt/bfgs] floor projection ON (%s map): directions projected onto the "
            "linearized floor %s >= %g at the points within %g of it (at most %d), trials "
            "retracted %s", "gradient" if _floor_ip else "layered" if _floor_stack else "Fourier", _fg_test, _fg_cfg.sigma_floor,
            _fg_cfg.floor_window, _fg_cfg.floor_max_points,
            "along the limit's normal" if _fg_cfg.floor_retraction == "normal"
            else "in closed form" if _floor_ip else "by bisection",
          )
        else:
          raise ValueError(
            f"fold_guard.floor_projection is on, but the {type(flow_model).__name__} map is not "
            "linear in its parameters (a tanh-capped Fourier map needs "
            "++ground_state.fourier_coeffs_max=null); set "
            "ground_state.flow_adapt.fold_guard.floor_projection=false to run the hard rejection"
          )
        _fg_diag["floor_projection"] = {"enabled": _bfgs_floor is not None}
      _t0_bfgs = _time.perf_counter()
      _bfgs_metric = str(OmegaConf.select(
        ctx.cfg.ground_state, "flow_adapt.bfgs_start_metric", default="identity"
      ))
      _bfgs_h0 = None
      if _bfgs_metric == "strain":
        if _bfgs_floor is None:
          raise ValueError("flow_adapt.bfgs_start_metric=strain needs fold_guard.floor_projection")
        _eps_h0 = float(OmegaConf.select(
          ctx.cfg.ground_state, "flow_adapt.bfgs_start_metric_eps", default=1e-3
        ))

        def _bfgs_h0(x_flat, floor=_bfgs_floor):
          _t_h0 = _time.perf_counter()
          _H_h0 = floor.strain_metric(x_flat, eps=_eps_h0)
          _w_h0 = np.linalg.eigvalsh(_H_h0)
          logging.info("[flow_adapt/bfgs] starting matrix from the strain metric: condition %.2e (%.1fs)",
                       _w_h0[-1] / _w_h0[0], _time.perf_counter() - _t_h0)
          return _H_h0
      elif _bfgs_metric != "identity":
        raise ValueError(f"flow_adapt.bfgs_start_metric: must be identity or strain, got {_bfgs_metric!r}")
      _bfgs_first = int(OmegaConf.select(ctx.cfg.ground_state, "flow_adapt.bfgs_first_layer_steps", default=0))
      if _bfgs_first > 0:
        from dataclasses import replace as _dc_replace
        from jax.flatten_util import ravel_pytree as _rp_first
        from fdpw.outer_bfgs import run_leading_block

        _x_first, _unr_first = _rp_first(flow_params)
        _n_first = int(_x_first.size) // int(getattr(flow_model, "n_layers", 1) or 1)
        if _bfgs_floor is None or not _fg_layered(flow_model) or _bfgs_project_fn is not None:
          raise ValueError("flow_adapt.bfgs_first_layer_steps needs a layered map and fold_guard.floor_projection")
        if np.any(np.asarray(_x_first)[_n_first:] != 0.0):
          raise ValueError("flow_adapt.bfgs_first_layer_steps: the layers after the first must be zero at the start")
        _floor_first = _FoldFloor(
          _fg_gd, _fg_ot,
          lambda z: _unr_first(jnp.concatenate([z, jnp.zeros(_x_first.size - _n_first, _x_first.dtype)])),
          _fg_xi, _fg_J0, _fg_cfg, one_layer=False, linear_in_scale=False, grid_shape=_fg_fine,
          invariant_params=int(flow_model._n_ops) > 1,
        )
        flow_params, _bfgs_initial, _res_first = run_leading_block(
          flow_params, _n_first, _bfgs_objective, _dc_replace(_bfgs_cfg, n_outer=_bfgs_first),
          on_accept=_bfgs_on_accept, initial=_bfgs_initial, floor=_floor_first,
          h0=None if _bfgs_h0 is None else (lambda z: _bfgs_h0(z, floor=_floor_first)),
        )
        _flow_adapt_summary["first_layer_stage"] = _res_first.summary_dict()
        logging.info("[flow_adapt/bfgs] first layer done in %.1fs: steps=%d reason=%s F=%.8f",
                     _time.perf_counter() - _t0_bfgs, _res_first.stop_step, _res_first.stop_reason, _res_first.energy)
      _bfgs_res = run_outer_bfgs(
        flow_params, _bfgs_objective, _bfgs_cfg, project_fn=_bfgs_project_fn,
        on_accept=_bfgs_on_accept, initial=_bfgs_initial, floor=_bfgs_floor, h0=_bfgs_h0,
        report_initial=_bfgs_first <= 0,
      )
      if _bfgs_floor is not None:
        _fg_diag["floor_projection"].update(_bfgs_floor.stats)
      _t1_bfgs = _time.perf_counter()
      logging.info(
        "[flow_adapt/bfgs] done in %.1fs: stop_step=%d reason=%s F=%.8f |g|=%.3e SCFs=%d "
        "accepted_steps=%d (seconds and SCFs of all stages, steps of the last one)",
        _t1_bfgs - _t0_bfgs, _bfgs_res.stop_step, _bfgs_res.stop_reason, _bfgs_res.energy,
        _bfgs_res.grad_norm, _bfgs_holder["n_scf"],
        sum(1 for _a in _bfgs_res.history["alpha"][1:] if _a),
      )
      flow_params = _bfgs_res.theta
      if _fg_enabled:
        _fg_fin = dict(_fold_check(flow_params, where="final map (L-BFGS)"))
        _fg_diag["final_map"] = _fg_fin
        _fg_diag["outer_solver"] = "bfgs"
        _fg_diag["bfgs_trials"] = int(_bfgs_holder["n_trials"])
        if not _fg_fin["ok"]:
          logging.error(
            "[fold_guard] the map handed to the final SCF fails the guard (%s); do not use "
            "this run", _fg_fin["reason"],
          )
        _flow_adapt_summary["fold_guard"] = _fg_public()
      flow_model, K, G_grid_coarse, G_grid_fine, G_grid_phys, vext_xi = _rebuild_after_flow_update(
        flow_params, canary=True if _bfgs_canary_every > 0 else None)
      current_scf_state = replace(_bfgs_holder["scf_state"], step=jnp.array(0, dtype=jnp.int32))
      _flow_adapt_summary.update(_bfgs_res.summary_dict())
      _flow_adapt_summary["n_scf_total"] = int(_bfgs_holder["n_scf"])
      from dataclasses import asdict as _asdict
      _flow_adapt_summary["bfgs_config"] = _asdict(_bfgs_cfg)

    _flow_adapt_summary["inner_scf_not_converged"] = int(
      sum(1 for r in _inner_scf_hist if not r["scf_converged"])
    )
    _flow_adapt_summary["inner_scf_total"] = int(len(_inner_scf_hist))
    if _vext_projected:
      _flow_adapt_summary["vext_quadrature"] = _vq_public()
      _flow_adapt_summary["vext_canary_max"] = _vq_diag["canary_max"]
      _flow_adapt_summary["sigma_max_max"] = _vq_diag["sigma_max_max"]
    if _flow_adapt_summary["inner_scf_not_converged"]:
      logging.warning(
        "[flow_adapt] %d of %d inner SCF solves stopped on their iteration cap without "
        "converging; per-cycle detail is in flow_adapt.json -> inner_scf",
        _flow_adapt_summary["inner_scf_not_converged"], len(_inner_scf_hist),
      )
    try:
      import json as _json
      (ctx.output_dir / "flow_adapt.json").write_text(
        _json.dumps(_flow_adapt_summary, indent=2, default=float)
      )
    except Exception as _e_json:
      logging.warning("[flow_adapt] could not write flow_adapt.json: %s", _e_json)

    logging.info("[flow_adapt] final SCF run with adapted flow")
    current_scf_state = replace(current_scf_state, step=jnp.array(0, dtype=jnp.int32))
    final, final_metrics, perf_metrics = _scf_diis_runner(current_scf_state, final=True)

    import cloudpickle
    flow_save_path = ctx.output_dir / "state_flow_adapted.pkl"
    adapted_flow = nnx.merge(flow_graphdef, flow_params, flow_others)
    graphdef_a, params_a, others_a = nnx.split(adapted_flow, nnx.Param, ...)
    adapted_flow_state = {"graphdef": graphdef_a, "params": params_a, "others": others_a}
    with flow_save_path.open("wb") as f:
      cloudpickle.dump(adapted_flow_state, f)
    with (ctx.output_dir / "state_flow.pkl").open("wb") as f:
      cloudpickle.dump(adapted_flow_state, f)
    logging.info("[flow_adapt] saved adapted flow to %s", flow_save_path)

  else:
    final, final_metrics, perf_metrics = _scf_diis_runner(state0, final=True)

  metrics = final_metrics.copy()

  if _vext_projected:
    _vq_final_r_fn = (
      _vq_identity_r_fn if (str(flow_dir) == "identity" and not flow_adapt_enabled)
      else flow_model.forward
    )
    if _vext_point_mode:
      _vq_diag["fixed_point_final"] = float(_vq_fixed_point_residual(_vq_final_r_fn, _vq_point))
      if not _vq_diag["fixed_point_final"] <= 1e-8:
        _vq_diag["final_trip"] = (
          "fdpw.vext_nucleus=point: the final map moves a field centre by "
          f"{_vq_diag['fixed_point_final']:.3e} bohr; the near term of every rebuild assumed a "
          "fixed point."
        )
        logging.error("[vext] %s", _vq_diag["final_trip"])
    try:
      _vq_final_rec = _vq_record(
        _geom_arrays["K"], _geom_arrays["vext_xi"], flow_model, kind="final",
        label="final state", scf_params=final.params,
        canary_W=lambda: _vq_project_once(_vq_final_r_fn, _vq_canary_shape, _vq_fine_shape,
                                          point=_vq_point_canary),
        raise_on_trip=False,
      )
    except Exception as _e_vq_final:
      _vq_diag["final_trip"] = (
        f"the final-state projected V_ext canary could not be evaluated at M_V'="
        f"{_vq_canary_shape}: {_e_vq_final!r}."
      )
      logging.error("[vext] %s", _vq_diag["final_trip"])
      _vq_final_rec = {"canary_dE": None, "sigma_max": None, "sigma_min": None}
    _vq_diag["canary_final"] = _vq_final_rec.get("canary_dE")
    _vq_diag["sigma_max_final"] = _vq_final_rec.get("sigma_max")
    _vq_diag["sigma_min_final"] = _vq_final_rec.get("sigma_min")
    if flow_adapt_enabled:
      try:
        import json as _json_vq_fa

        _flow_adapt_summary["vext_quadrature"] = _vq_public()
        _flow_adapt_summary["vext_canary_max"] = _vq_diag["canary_max"]
        _flow_adapt_summary["sigma_max_max"] = _vq_diag["sigma_max_max"]
        _flow_adapt_summary["sigma_max_final"] = _vq_diag["sigma_max_final"]
        (ctx.output_dir / "flow_adapt.json").write_text(
          _json_vq_fa.dumps(_flow_adapt_summary, indent=2, default=float)
        )
      except Exception as _e_vq_fa:
        logging.warning("[vext] could not update flow_adapt.json: %r", _e_vq_fa)

  _audit_enabled = bool(OmegaConf.select(ctx.cfg.ground_state, "audit.refined_grid", default=False))
  _vq_audit_deferred = None
  if _audit_enabled and _geom_arrays["v_sr_xi"] is not None:
    logging.warning("[audit] split-Vext cells not supported; skipping refined-grid audit")
    _audit_enabled = False
  if _audit_enabled:
    import json as _json_a
    from dataclasses import replace as _dc_replace
    if use_ncpp:
      from fdpw.ncpp.local import evaluate_on_distorted_grid as _eodg_a
      from fdpw.ncpp.nloc import evaluate_beta_on_xi_grid as _beta_eval_a

    _audit_levels = [str(x) for x in OmegaConf.select(
      ctx.cfg.ground_state, "audit.dealias_levels",
      default=["threehalfs", "triple", "quadruple"],
    )]
    _audit_tol = float(OmegaConf.select(ctx.cfg.ground_state, "audit.poisson_tol", default=1e-8))
    _audit_maxiter = int(OmegaConf.select(ctx.cfg.ground_state, "audit.poisson_maxiter", default=2000))
    _levels = [str(dealias_method)] + _audit_levels
    if _vext_projected:
      _levels_band = []
      for _lv_b in _levels:
        _fs_b = _fine_shape_for_dealias(tuple(int(x) for x in grid_shape_coarse), _lv_b)
        if all(int(f_) >= 2 * int(c_) - 1 for f_, c_ in zip(_fs_b, grid_shape_coarse)):
          _levels_band.append(_lv_b)
        else:
          logging.warning(
            "[audit] level %s (density grid %s) cannot hold the density band of the "
            "projected V_ext; skipped", _lv_b, _fs_b,
          )
      _levels = _levels_band

    _c_flat_a = waves.unitary(final.params["c"], complex=True)
    _c_a = waves.expand_coefficient(_c_flat_a, freq_mask)
    if optimize_occ:
      _occ_a = occ_module.occupation(
        final.params["occ"], num_kpts, num_e, crystal_spin, occ_method, spin_restricted
      )
    else:
      _occ_a = occ

    _anc_a_audit = ctx.cfg.ground_state.fdpw.anc.a
    _e_nn_a = float(np.asarray(jnp.real(_geom_arrays["e_nn"])))
    _rows_a = []
    _vext_c0 = None

    if _vext_projected:
      from fdpw.vext_recipe import resolve_vext_box as _rvb_vq

      _vq_audit_r_fn = (
        _vq_identity_r_fn if (str(flow_dir) == "identity" and not flow_adapt_enabled)
        else flow_model.forward
      )
      _vq_audit_max_gb = OmegaConf.select(
        ctx.cfg.ground_state, "audit.vext_quad_max_gb", default=16.0)

      def _vq_audit_over(shape_, box_):
        """(estimated GiB, the skip reason or None) of one ladder entry."""
        gib = _vq_bytes(shape_, box_, _vq_n_atoms) / 2.0**30
        if _vq_audit_max_gb is None or gib <= float(_vq_audit_max_gb):
          return gib, None
        return gib, (
          f"M_V={tuple(shape_)} with sphere box {tuple(box_)}: about {gib:.1f} GiB, above "
          f"audit.vext_quad_max_gb={float(_vq_audit_max_gb):g}"
        )

      def _vq_audit_ladders(row, K_a, rho_a):
        """The M_V ladder at the production f and the PAIRED truncation ladder (each sphere
        f' at its own M_V' from the certified rule), for the frozen final map and orbitals.

        Both are pure quadrature/truncation questions about V(r(xi)); the density-grid sum
        is exact for any grid that holds the band (Parseval), so they are taken once, on the
        grid of K_a (the production density grid: they run after finalize_stage, at the end
        of this function), and recorded on `row`."""
        fine_a = tuple(int(x) for x in K_a.grid_shape_fine)
        e_prod = float(row["E_ext"])
        row["vext_quad_ladder_grid"] = list(fine_a)
        row["vext_quad_ladder_mem_gib"] = {}

        def _e_ext_at(shape_, **kw):
          W_ = _vq_project_once(_vq_audit_r_fn, shape_, fine_a, **kw)
          return float(np.asarray(jnp.real(op.external(K_a, rho_a, W_))))

        quad, quad_shapes, quad_skip = {}, {}, {}
        for _q in (OmegaConf.select(ctx.cfg.ground_state, "audit.vext_quad_factors", default=None) or []):
          _key = f"{float(_q):g}"
          try:
            _shp, _ = vext_quadrature_shape(
              _vq_A_np, _vq_coarse_shape, _vq_f, **_vq_rule_kw, factor=float(_q), override=True,
            )
          except ValueError as _exc:
            quad_skip[_key] = f"rule: {_exc}"
            logging.warning("[audit] M_V ladder factor %s skipped: %s", _key, _exc)
            continue
          _shp = tuple(int(x) for x in _shp)
          _gib, _why = _vq_audit_over(_shp, _vq_box_shape)
          row["vext_quad_ladder_mem_gib"][f"M_V {_key}"] = round(float(_gib), 3)
          if _why is not None:
            quad_skip[_key] = _why
            logging.warning("[audit] M_V ladder factor %s skipped: %s", _key, quad_skip[_key])
            continue
          try:
            quad[_key] = _e_ext_at(_shp)
          except Exception as _exc:
            quad_skip[_key] = f"M_V={_shp}: evaluation failed: {_exc!r}"
            logging.warning("[audit] M_V ladder factor %s failed: %r", _key, _exc)
            continue
          quad_shapes[_key] = list(_shp)
          logging.info(
            "[audit] M_V ladder f=%g: M_V=%s E_ext=%.10f (%+.3e Ha against production M_V=%s)",
            _vq_f, _shp, quad[_key], quad[_key] - e_prod, _vq_shape,
          )
        row["E_ext_by_vext_quad"] = quad
        row["vext_quad_ladder_shapes"] = quad_shapes
        row["vext_quad_ladder_skipped"] = quad_skip
        row["vext_quad_ladder_max_abs_dE"] = (
          max(abs(v_ - e_prod) for v_ in quad.values()) if quad else None
        )

        paired, paired_shapes, paired_skip = {}, {}, {}
        for _fp in (OmegaConf.select(ctx.cfg.ground_state, "audit.vext_gbox_factors", default=None) or []):
          _fpv = float(_fp)
          _key = f"{_fpv:g}"
          try:
            _shp, _ = vext_quadrature_shape(
              _vq_A_np, _vq_coarse_shape, _fpv, **_vq_rule_kw, factor=None, override=_vq_override,
            )
          except ValueError as _exc:
            paired_skip[_key] = f"rule: {_exc}"
            logging.warning("[audit] paired V_ext box f'=%s skipped: %s", _key, _exc)
            continue
          _shp = tuple(int(x) for x in _shp)
          _box_p = tuple(int(round(_fpv * c_)) for c_ in _vq_coarse_shape)
          _gib, _why = _vq_audit_over(_shp, _box_p)
          row["vext_quad_ladder_mem_gib"][f"paired f' {_key}"] = round(float(_gib), 3)
          if _why is not None:
            paired_skip[_key] = _why
            logging.warning("[audit] paired V_ext box f'=%s skipped: %s", _key, paired_skip[_key])
            continue
          try:
            if _fpv == _vq_f:
              _ev = _vext_fourier_eval
            else:
              _Gv, _mv, _bv, _lv = _rvb_vq(
                A, _vq_coarse_shape, _vq_fine_shape, ewald=True, gbox_factor=_fpv, gshape="sphere",
              )
              _ev = make_vext_fourier_with_analytic_grad(A, charges, _Gv, _vq_lr_bw, g_mask=_mv)
            paired[_key] = _e_ext_at(_shp, vext_eval=_ev, gbox_factor=_fpv)
          except Exception as _exc:
            paired_skip[_key] = f"M_V'={_shp}: evaluation failed: {_exc!r}"
            logging.warning("[audit] paired V_ext box f'=%s failed: %r", _key, _exc)
            continue
          paired_shapes[_key] = list(_shp)
          logging.info(
            "[audit] paired V_ext box f'=%g at M_V'=%s: E_ext=%.10f (%+.3e Ha against production)",
            _fpv, _shp, paired[_key], paired[_key] - e_prod,
          )
        row["E_ext_by_vext_box_paired"] = paired
        row["vext_box_paired_shapes"] = paired_shapes
        row["vext_box_paired_skipped"] = paired_skip
        _beyond = [float(k_) for k_ in paired if float(k_) > _vq_f]
        if _beyond:
          _f_hi = max(_beyond)
          _ref_key = f"{_vq_f:g}"
          _ref = paired[_ref_key] if _ref_key in paired else e_prod
          row["vext_box_paired_residual_beyond_f"] = paired[f"{_f_hi:g}"] - _ref
          row["vext_box_paired_residual_f_max"] = _f_hi
          row["vext_box_paired_residual_reference"] = (
            "paired f" if _ref_key in paired else "production"
          )
          logging.info(
            "[audit] paired truncation residual beyond f=%g (sphere %g): %+.6e Ha",
            _vq_f, _f_hi, row["vext_box_paired_residual_beyond_f"],
          )
        else:
          row["vext_box_paired_residual_beyond_f"] = None

        if _vext_point_mode:
          _pt_checks, _pt_err = {}, {}
          for _name, _rc_mul, _os_mul in (("rc_x1.25", 1.25, 1.0), ("orders_x1.5", 1.0, 1.5)):
            try:
              _kw_pt = dict(_vq_point_kw)
              _kw_pt["rc_h"] = _vq_point_kw["rc_h"] * _rc_mul
              _spec_pt = _vq_build_point(
                _vq_A_np, np.asarray(positions), np.asarray(charges), _vq_coarse_shape,
                gbox_factor=_vq_f, G_b=_vq_G_b,
                order_scale=_vq_point_cfg["order_scale"] * _os_mul, **_kw_pt,
              )
              _ev_pt = (
                _vext_fourier_eval if _rc_mul == 1.0
                else make_vext_fourier_with_analytic_grad(
                  A, charges, G_grid_for_vext, float(_spec_pt.rc), g_mask=_vext_g_mask)
              )
              _pt_checks[_name] = (
                _e_ext_at(_vq_shape, vext_eval=_ev_pt, point=_spec_pt) - e_prod
              )
            except Exception as _exc:
              _pt_checks[_name] = None
              _pt_err[_name] = repr(_exc)
              logging.warning("[audit] point-nucleus check %s failed: %r", _name, _exc)
          row["vext_point_checks"] = _pt_checks
          if _pt_err:
            row["vext_point_check_errors"] = _pt_err
          logging.info(
            "[audit] point nucleus: E_ext(rc x 1.25) - production = %s Ha, E_ext(polar orders "
            "x 1.5) - production = %s Ha",
            *(("%+.3e" % v_) if v_ is not None else "n/a" for v_ in (
              _pt_checks.get("rc_x1.25"), _pt_checks.get("orders_x1.5"))),
          )

    for _lvl in _levels:
      jax.clear_caches()
      if str(flow_dir) == "identity" and not flow_adapt_enabled:
        _K_a = identity_lb_kernels(grid_shape_coarse, crystal.cell_vectors, _lvl)
      else:
        from fdpw.laplace_beltrami import get_lb_kernels_chunked as _glkc
        _K_a = _glkc(flow_model, grid_shape_coarse, dealias_method=_lvl)
      _Gc_a, _Gf_a = build_fft_grids(_K_a.grid_shape_coarse, _K_a.grid_shape_fine, dim)

      _rho_a = _density_for_kmesh(_K_a, _c_a, _occ_a)

      if use_ncpp:
        _vloc_a = _eodg_a(
          _K_a, v_loc_g, A, G_grid_for_ncpp, use_nufft=use_nufft, grid="fine",
        )
        _e_ext_a = op.ncpp_local(_K_a, _rho_a, _vloc_a)
      elif _vext_projected:
        _v_a = _vq_band_crop(
          _geom_arrays["vext_xi"], _vq_fine_shape,
          tuple(int(x) for x in _K_a.grid_shape_fine), _vq_coarse_shape,
        )
        _e_ext_a = op.external(_K_a, _rho_a, _v_a)
      else:
        _r_a = (
          _K_a.R_coarse.reshape(-1, _K_a.R_coarse.shape[-1])
          if truncate_to_coarse
          else _K_a.R.reshape(-1, _K_a.R.shape[-1])
        )
        if not finite_enabled:
          _r_a = post_proc_r_grid(A, _r_a)
        _v_flat_a = vext_fn(
          _r_a, A, positions, charges,
          G_grid_fine=G_grid_for_vext, g_mask=_vext_g_mask,
          R_grid=R_ewald,
          bandwidth=None if R_ewald is None else bandwidth,
          use_nufft=use_nufft,
          a=_anc_a_audit,
          finite=finite_enabled, chunk_size=None,
        )
        _v_a = _v_flat_a.reshape(
          _K_a.grid_shape_coarse if truncate_to_coarse else _K_a.grid_shape_fine
        )
        if not finite_enabled:
          if _vext_c0 is None:
            _vext_c0 = (
              jnp.asarray(_vext_analytic_mean) if _vext_gauge_mode == "analytic"
              else jnp.mean(_v_a)
            )
          _v_a = _v_a - _vext_c0
        _e_ext_a = op.external(_K_a, _rho_a, _v_a)

      _e_h_a, _V_a, _info_a = op.hartree(
        _K_a, _rho_a, V0=None, kohn_sham=False,
        tol=_audit_tol, maxiter=_audit_maxiter, n_iter=None,
        G_grid_fine=(_Gc_a if truncate_to_coarse else _Gf_a),
      )

      _e_xc_a = op.exc_lda(_K_a, _rho_a, functional=xc_functional, kohn_sham=False)

      def _audit_kinetic(dealiased_flag, use_prod_path):
        _chunks = []
        for _cc in (int(kinetic_col_chunk), 4, 1):
          if _cc not in _chunks:
            _chunks.append(_cc)
        for _i, _cc in enumerate(_chunks):
          try:
            if use_prod_path and not (k_batch_size <= 0 or num_kpts <= k_batch_size):
              return _kinetic_for_kmesh(_K_a, _c_a, _occ_a, _Gc_a)
            return jax.block_until_ready(op.kinetic(
              _K_a, _c_a, _occ_a, _Gc_a, k=kpts_xi, dealiased=dealiased_flag, col_chunk=_cc,
            ))
          except Exception as _exc_k:
            if "RESOURCE_EXHAUSTED" not in str(_exc_k) or _i == len(_chunks) - 1:
              raise
            logging.warning(
              "[audit] level=%s: kinetic (dealiased=%s) ran out of memory at col_chunk=%d; "
              "retrying with %d", _lvl, dealiased_flag, _cc, _chunks[_i + 1],
            )
        raise RuntimeError("unreachable")

      _e_kin_prod = _audit_kinetic(kinetic_dealias, True)
      _e_kin_deal = _audit_kinetic(True, False)

      if use_ncpp:
        _beta_fine_a = _beta_eval_a(
          psi_nl_g, _K_a, A, G_grid_phys_coarse, grid="fine", use_nufft=use_nufft,
          kpts=kpts_cart, rs_tables=_rs_beta_tables,
        )
        _e_nl_prod = op.ncpp_nonlocal(
          _geom_arrays["K"], _c_a, _occ_a, psi_nl_g, float(vol),
          beta_xi=ncpp_beta_xi, grid=_nl_grid,
        )
        _e_nl_fine = op.ncpp_nonlocal(
          _K_a, _c_a, _occ_a, psi_nl_g, float(vol), beta_xi=_beta_fine_a, grid="fine"
        )
      else:
        _e_nl_prod = jnp.float64(0.0)
        _e_nl_fine = jnp.float64(0.0)

      _rho_int = _rho_a
      if _rho_int.ndim > dim:
        _rho_int = jnp.sum(_rho_int, axis=tuple(range(_rho_int.ndim - dim)))
      if truncate_to_coarse:
        _J_int = jnp.exp(_K_a.m) * _K_a.s_coarse
        _M_int = int(np.prod(tuple(int(x) for x in _K_a.grid_shape_coarse)))
      else:
        _J_int = jnp.exp(_K_a.m) * _K_a.s
        _M_int = int(np.prod(tuple(int(x) for x in _K_a.grid_shape_fine)))
      _n_e_a = float(np.asarray(jnp.real(
        jnp.sum(jnp.real(_rho_int) * _J_int) * ((2 * np.pi) ** dim / _M_int)
      )))
      _J_full = jnp.exp(_K_a.m) * _K_a.s

      _row = {
        "level": _lvl,
        "fine_grid": [int(x) for x in _K_a.grid_shape_fine],
        "E_kin_prod": float(np.asarray(jnp.real(_e_kin_prod))),
        "E_kin_dealias": float(np.asarray(jnp.real(_e_kin_deal))),
        "E_H": float(np.asarray(jnp.real(_e_h_a))),
        "E_ext": float(np.asarray(jnp.real(_e_ext_a))),
        "E_xc": float(np.asarray(jnp.real(_e_xc_a))),
        "E_nl_prod": float(np.asarray(jnp.real(_e_nl_prod))),
        "E_nl_fine": float(np.asarray(jnp.real(_e_nl_fine))),
        "E_nn": _e_nn_a,
        "V_iters": int(np.asarray(_info_a.V_iters)),
        "V_rel_res": float(np.asarray(_info_a.V_rel_res)),
        "n_electrons": _n_e_a,
        "minJ": float(np.asarray(jnp.min(_J_full))),
        "maxJ": float(np.asarray(jnp.max(_J_full))),
      }
      _row["E_total_prod_form"] = (
        _row["E_kin_prod"] + _row["E_H"] + _row["E_ext"] + _row["E_xc"]
        + _row["E_nn"] + _row["E_nl_prod"]
      )
      _row["E_total_refined"] = (
        _row["E_kin_dealias"] + _row["E_H"] + _row["E_ext"] + _row["E_xc"]
        + _row["E_nn"] + _row["E_nl_fine"]
      )
      if _vext_projected:
        _row["vext_quadrature"] = "projected"
        if _lvl == _levels[-1]:
          _row["vext_quad_shape"] = list(_vq_shape)
          _row["vext_quad_ladders"] = "pending: evaluated after the results are written"
          _vq_audit_deferred = {"row": _row, "rows": _rows_a, "c": _c_a, "occ": _occ_a}
      _vbox_factors = OmegaConf.select(ctx.cfg.ground_state, "audit.vext_gbox_factors", default=None)
      if (_vbox_factors and _lvl == _levels[-1] and not use_ncpp and not finite_enabled
          and not _vext_projected):
        from fdpw.vext_recipe import resolve_vext_box as _rvb

        _row["E_ext_by_vext_box"] = {}
        for _fac in _vbox_factors:
          _Gv, _mv, _bv, _lv = _rvb(
            A, _K_a.grid_shape_coarse, _K_a.grid_shape_fine, ewald=R_ewald is not None,
            gbox_factor=float(_fac), gshape="sphere",
          )
          _vv = vext_fn(
            _r_a, A, positions, charges, G_grid_fine=_Gv, g_mask=_mv, R_grid=R_ewald,
            bandwidth=None if R_ewald is None else bandwidth, use_nufft=use_nufft,
            a=_anc_a_audit, finite=False, chunk_size=None,
          ).reshape(_K_a.grid_shape_coarse if truncate_to_coarse else _K_a.grid_shape_fine)
          _vv = _vv - _vext_c0
          _ee = float(np.asarray(jnp.real(op.external(_K_a, _rho_a, _vv))))
          _row["E_ext_by_vext_box"][str(_fac)] = _ee
          logging.info("[audit] level=%s V_ext box %s: E_ext=%.8f", _lvl, _lv, _ee)
      _rows_a.append(_row)
      logging.info(
        "[audit] level=%s fine=%s E_total_refined=%.8f (prod-form %.8f) "
        "E_kin_deal=%.6f E_H=%.6f E_ext=%.6f E_xc=%.6f E_nl_fine=%.6f "
        "n_e=%.6f minJ=%.4g V_iters=%d",
        _lvl, _row["fine_grid"], _row["E_total_refined"], _row["E_total_prod_form"],
        _row["E_kin_dealias"], _row["E_H"], _row["E_ext"], _row["E_xc"],
        _row["E_nl_fine"], _n_e_a, _row["minJ"], _row["V_iters"],
      )

    _base_a = _rows_a[0]
    for _row in _rows_a[1:]:
      logging.info(
        "[audit] Δ(level=%s vs %s): dE_refined=%+.6f Ha "
        "(dE_kin=%+.6f dE_H=%+.6f dE_ext=%+.6f dE_xc=%+.6f dE_nl=%+.6f)",
        _row["level"], _base_a["level"],
        _row["E_total_refined"] - _base_a["E_total_refined"],
        _row["E_kin_dealias"] - _base_a["E_kin_dealias"],
        _row["E_H"] - _base_a["E_H"],
        _row["E_ext"] - _base_a["E_ext"],
        _row["E_xc"] - _base_a["E_xc"],
        _row["E_nl_fine"] - _base_a["E_nl_fine"],
      )
    if _vext_projected and _rows_a:
      _e_ext_levels = [float(r_["E_ext"]) for r_ in _rows_a]
      _rows_a[-1]["E_ext_level_spread"] = max(_e_ext_levels) - min(_e_ext_levels)
      logging.info(
        "[audit] projected V_ext: production E_ext across levels %s spreads %.3e Ha",
        [r_["level"] for r_ in _rows_a], _rows_a[-1]["E_ext_level_spread"],
      )
    with (ctx.output_dir / "refined_grid_audit.json").open("w") as _f_a:
      _json_a.dump(_rows_a, _f_a, indent=2)
    logging.info("[audit] wrote %s", ctx.output_dir / "refined_grid_audit.json")
    if _vext_projected:
      _K_a = _rho_a = None

  try:
    _K_final = _geom_arrays["K"]
    _G_coarse_final = _geom_arrays["G_grid_coarse"]
    _G_phys_final = _geom_arrays["G_grid_phys"]
    _c_final = waves.unitary(final.params["c"], complex=True)
    _c_exp_final = waves.expand_coefficient(_c_final, freq_mask)
    if optimize_occ:
      _occ_final = occ_module.occupation(
        final.params["occ"], num_kpts, num_e, crystal_spin, occ_method, spin_restricted
      )
    else:
      _occ_final = occ
    e_kin_pw = float(
      _kinetic_fourier_for_kmesh(_K_final, _c_exp_final, _occ_final, _G_phys_final)
    )
    if not _use_pw:
      e_kin_fdpw = float(
        _kinetic_for_kmesh(_K_final, _c_exp_final, _occ_final, _G_coarse_final)
      )
      if k_batch_size > 0 and num_kpts > k_batch_size:
        logging.info("[kin_decomp] skipped component split for batched k-mesh diagnostics")
      else:
        e_kin_pauli_only = float(op.kinetic(
          _K_final, _c_exp_final, _occ_final, _G_coarse_final, k=kpts_xi, pauli=True
        ))
        e_pauli, e_bosonic, e_unitary = op.kinetic_components(
          _K_final, _c_exp_final, _occ_final, _G_coarse_final, k=kpts_xi
        )
        e_kin_check = float(e_pauli + e_bosonic + e_unitary)
        logging.info("[kin_decomp] E_pauli=%.6f  E_bosonic=%.6f  E_unitary=%.6f  sum=%.6f",
                     float(e_pauli), float(e_bosonic), float(e_unitary), e_kin_check)
        logging.info("[kin_decomp] E_kin(pauli_only)=%.6f", e_kin_pauli_only)
        metrics["E_pauli"] = float(e_pauli)
        metrics["E_bosonic"] = float(e_bosonic)
        metrics["E_unitary"] = float(e_unitary)
      logging.info("[kin_decomp] E_kin(FDPW)=%.6f  E_kin(PW)=%.6f  diff(FDPW-PW)=%.6f",
                   e_kin_fdpw, e_kin_pw, e_kin_fdpw - e_kin_pw)
      metrics["E_kin_pw"] = e_kin_pw
      metrics["E_kin_fdpw"] = e_kin_fdpw
    else:
      logging.info("[kin_decomp] E_kin(PW)=%.6f", e_kin_pw)
  except Exception as e:
    logging.warning("[kin_decomp] failed: %s", str(e))

  energies = {
    k: float(np.asarray(v))
    for k, v in metrics.items()
    if k in ("E_total", "E_kin", "E_H", "E_ext", "E_xc", "E_nn", "E_nl")
  }

  _final_status = scf_status(metrics, solver_kind=solver_kind)
  _final_status["solver_kind_requested"] = str(_requested_kind)
  energies.update(_final_status)

  try:
    import hashlib as _hashlib

    from fdpw.poisson import get_hartree_background as _get_hb

    def _cfg(path, default=None):
      v = OmegaConf.select(ctx.cfg.ground_state, path, default=default)
      return OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v

    def _num(x):
      try:
        return float(np.asarray(x))
      except Exception:
        return None

    try:
      _leaves = jax.tree.leaves(nnx.split(flow_model, nnx.Param, ...)[1])
      _h = _hashlib.sha256()
      for _leaf in _leaves:
        _h.update(np.ascontiguousarray(np.asarray(_leaf)).tobytes())
      _flow_hash = _h.hexdigest()[:16]
    except Exception:
      _flow_hash = None
    _cap_usage = None
    try:
      if hasattr(flow_model, "cap_usage") and callable(getattr(flow_model, "cap_usage")):
        _cap_usage = [float(x) for x in flow_model.cap_usage()]
      elif hasattr(flow_model, "theta_raw") and hasattr(flow_model, "kappa"):
        _v_all = np.asarray(flow_model.theta_raw.value)
        _k_all = np.asarray(flow_model.kappa.value)
        _d_cap = float(getattr(flow_model, "_delta", 0.05))
        _cap_usage = []
        for _vl in np.atleast_2d(_v_all):
          _S = float(np.sum(np.abs(_vl) * _k_all))
          _cap_usage.append(_S / ((1.0 - _d_cap) + _S))
    except Exception:
      _cap_usage = None
    _prov = {
      "git_sha": os.environ.get("FDPW_PROVENANCE_SHA", "unknown"),
      "git_tree": os.environ.get("FDPW_PROVENANCE_TREE", "unknown"),
      "launch_label": os.environ.get("FDPW_PROVENANCE_LABEL", "unknown"),
      "dev": os.environ.get("FDPW_PROVENANCE_DEV", "unknown"),
      "hartree_background": _get_hb(),
      "hartree_tol": float(_poisson_tol_cfg), "hartree_maxiter": int(_poisson_maxiter_cfg),
      "hartree_unified_tol": bool(_hartree_unified),
      "poisson_n_iter": _cfg("fdpw.poisson_n_iter"),
      "poisson_project_precond": _cfg("fdpw.poisson_project_precond", False),
      "final_hartree_iters": _num(metrics.get("V_iters")),
      "final_hartree_rel_res": _num(metrics.get("V_rel_res")),
      "final_hartree_converged": bool(np.asarray(metrics.get("V_converged", False))),
      "vext_gauge": _vext_gauge_mode, "vext_analytic_mean": _vext_analytic_mean,
      "vext_box": _vext_box_label, "vext_gbox_factor": _cfg("fdpw.vext_gbox_factor"),
      "vext_gshape": _cfg("fdpw.vext_gshape"), "ewald_bw_vext": float(ewald_bw_vext),
      "r_grid_fold": _cfg("fdpw.r_grid_fold", "uniform"),
      "nufft_eps": _cfg("fdpw.nufft_eps"),
      "freq_mask_method": _mask_mode, "basis_ecut": _basis_ecut_used, "n_basis": _n_basis,
      "grid_shape_coarse": [int(x) for x in grid_shape_coarse],
      "kinetic_dealias": bool(kinetic_dealias), "kinetic_dealias_method": kin_dealias_method,
      "kinetic_col_chunk": int(kinetic_col_chunk),
      "ncpp_nonlocal_grid": str(_nl_grid),
      "flow": str(flow_dir), "flow_param_sha256_16": _flow_hash,
      "invpot_layers": _cfg("invpot_layers"), "invpot_ecut": _cfg("invpot_ecut"),
      "invpot_delta": _cfg("invpot_delta"), "invpot_force_deep": _cfg("invpot_force_deep"),
      "invpot_cap_mode": str(getattr(flow_model, "cap_mode", "n/a")),
      "symmetry_frame": _frame_info,
      "cap_usage_per_layer": _cap_usage,
      "cap_usage_max": (max(_cap_usage) if _cap_usage else None),
      "hartree_gradient": _cfg("flow_adapt.hartree_gradient", "gygi"),
      "k_grid_sizes": _cfg("dft.k_grid_sizes"), "k_mesh_mode": _cfg("dft.k_mesh_mode"),
      "xc": xc_functional,
    }
    if _vext_projected:
      _prov.update(_vq_py({
        "vext_quadrature": _vext_quadrature,
        "vext_nufft_angles": "row (r @ B.T)",
        "vext_quad_fold": "lattice (per point, inside the projection)",
        "vext_quad_chunk": _vq_chunk,
        "vext_quad_sphere_radius": _vq_info.get("sphere_radius"),
        "vext_quad_mem_gib": _vq_bytes(_vq_shape, _vq_box_shape, _vq_n_atoms) / 2.0**30,
        "vext_quad_mem_gib_canary": (
          _vq_bytes(_vq_canary_shape, _vq_box_shape, _vq_n_atoms) / 2.0**30),
        "vext_quad_max_gb": _vq_max_gb,
        "vext_quad_shape": list(_vq_shape),
        "vext_quad_factor": _vq_factor,
        "vext_quad_factor_effective": _vq_info.get("factor_effective"),
        "vext_alias_distance": _vq_info.get("alias_distance"),
        "vext_quad_G_b": _vq_info.get("G_b"),
        "vext_quad_required_hard": _vq_info.get("required_hard"),
        "vext_quad_required_soft": _vq_info.get("required_soft"),
        "vext_quad_margin_hard": _vq_info.get("margin_hard"),
        "vext_quad_margin_soft": _vq_info.get("margin_soft"),
        "vext_quad_override": _vq_override,
        "vext_quad_soft_rule": _vq_soft_rule,
        "vext_quad_certified_map": _vq_certified,
        "vext_quad_n_layers": _vq_n_layers,
        "vext_quad_delta": _vq_delta,
        "vext_quad_k_flow": _vq_k_flow,
        "vext_quad_k_flow_source": _vq_kflow_src,
        "vext_quad_ops_digest": _vq_ops_digest,
        "vext_quad_gauge_const": _vq_gauge_const,
        "vext_canary_tol": _vq_canary_tol,
        "vext_canary_shape": list(_vq_canary_shape),
        "vext_canary_every_rebuild": _vq_canary_every_rebuild,
        "vext_canary_max": _vq_diag["canary_max"],
        "vext_canary_final": _vq_diag["canary_final"],
        "sigma_max_final": _vq_diag["sigma_max_final"],
        "sigma_min_final": _vq_diag["sigma_min_final"],
        "sigma_max_max": _vq_diag["sigma_max_max"],
        "vext_quad_rebuilds": _vq_diag["n_rebuilds"],
        "vext_nucleus": _vext_nucleus,
        "vext_lr_bandwidth": _vq_lr_bw,
      }))
      if _vext_point_mode:
        _prov.update(_vq_py({
          "vext_point": dict(_vq_point.info),
          "vext_point_canary_points": _vq_point_canary.info["n_points"],
          "vext_point_canary_order_scale": _vq_point_canary.info["order_scale"],
          "vext_point_fixed_point_start": _vq_fixed_point_start,
          "vext_point_fixed_point_final": _vq_diag.get("fixed_point_final"),
        }))
    if _fg_diag is not None:
      _fg_s = _fg_diag["settings"]
      _fg_st = _fg_diag["startup"] or {}
      _fg_fin = _fg_diag["final_map"] or {}
      _fg_mi = _fg_diag["min_installed"]
      _prov["fold_guard"] = {
        "enabled": True,
        "test": _fg_s["test"],
        "det_floor": _fg_s["det_floor"],
        "sigma_floor": _fg_s["sigma_floor"],
        "max_backtracks": _fg_s["max_backtracks"],
        "lr_decay": _fg_s["lr_decay"],
        "max_rejections": _fg_s["max_rejections"],
        "frozen": bool(_fg_diag["frozen"]),
        "startup_ok": _fg_st.get("ok"),
        "startup_detL_min": _fg_st.get("detL_min"),
        "startup_lam_min": _fg_st.get("lam_min"),
        "startup_sigma_min": _fg_st.get("sigma_min"),
        "n_checks": int(_fg_diag["n_checks"]),
        "n_backtracked": int(_fg_diag["n_backtracked"]),
        "n_rejected": int(_fg_diag["n_rejected"]),
        "n_best_vetoed": int(_fg_diag["n_best_vetoed"]),
        "stopped": bool(_fg_diag["stopped"]),
        "final_ok": _fg_fin.get("ok"),
        "final_detL_min": _fg_fin.get("detL_min"),
        "final_lam_min": _fg_fin.get("lam_min"),
        "final_sigma_min": _fg_fin.get("sigma_min"),
        "min_installed_detL_min": _fg_mi.get("detL_min"),
        "min_installed_lam_min": _fg_mi.get("lam_min"),
        "min_installed_sigma_min": _fg_mi.get("sigma_min"),
      }
    import json as _json_prov

    Path(ctx.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(ctx.output_dir) / "ground_state_provenance.json").write_text(
      _json_prov.dumps(_prov, indent=2, default=str)
    )
    for _k, _v in _prov.items():
      if _v is None or isinstance(_v, (bool, int, float, str)):
        energies[f"prov_{_k}"] = _v
      elif isinstance(_v, (list, tuple)):
        energies[f"prov_{_k}"] = _json_prov.dumps(list(_v), default=str)
      elif isinstance(_v, dict):
        for _k2, _v2 in _v.items():
          if _v2 is None or isinstance(_v2, (bool, int, float, str)):
            energies[f"prov_{_k}_{_k2}"] = _v2
  except Exception as _e_prov:
    logging.warning("[ground_state] provenance block failed: %r", _e_prov)
    energies["prov_error"] = repr(_e_prov)
  if _final_status["scf_converged"]:
    logging.info(
      "[ground_state] final SCF converged in %d/%d iterations (%s): rho_res=%.3e ks_res=%.3e "
      "E_total=%.8f [solver=%s]",
      _final_status["scf_iters"], _final_status["scf_max_iters"],
      _final_status["scf_stop_reason"], _final_status["scf_density_residual"],
      _final_status["scf_ks_residual"], energies.get("E_total", float("nan")), solver_kind,
    )
  else:
    logging.warning(
      "[ground_state] FINAL SCF DID NOT CONVERGE: stopped after %d/%d iterations (%s) with "
      "rho_res=%.3e ks_res=%.3e; E_total=%.8f is NOT a converged ground-state energy and must "
      "NOT be reported [solver=%s].  ground_state.json carries scf_converged=false.",
      _final_status["scf_iters"], _final_status["scf_max_iters"],
      _final_status["scf_stop_reason"], _final_status["scf_density_residual"],
      _final_status["scf_ks_residual"], energies.get("E_total", float("nan")), solver_kind,
    )

  try:
    from omegaconf import open_dict as _open_dict

    with _open_dict(ctx.cfg.ground_state.dft.solver):
      ctx.cfg.ground_state.dft.solver.kind_resolved = str(solver_kind)
  except Exception as _e_kr:
    logging.warning(
      "[ground_state] could not record dft.solver.kind_resolved in the config (%s); "
      "ground_state.json still carries solver_kind_resolved", _e_kr,
    )

  if _vext_projected and not flow_adapt_enabled:
    try:
      import cloudpickle as _cp_vq

      _gd_vq, _pa_vq, _ot_vq = nnx.split(flow_model, nnx.Param, ...)
      with (ctx.output_dir / "state_flow.pkl").open("wb") as _fh_vq:
        _cp_vq.dump({"graphdef": _gd_vq, "params": _pa_vq, "others": _ot_vq}, _fh_vq)
      logging.info(
        "[ground_state] saved the map of this run (%s) to %s for the certifier",
        str(flow_dir), ctx.output_dir / "state_flow.pkl",
      )
    except Exception as _e_vq_map:
      logging.error(
        "[ground_state] could not save the map to state_flow.pkl (%r): this state cannot be "
        "certified, and the refinement is INCOMPLETE", _e_vq_map,
      )

  finalize_stage(
    ctx=ctx,
    stage_name="ground_state",
    artifacts={
      "state_fdpw": final,
      "kpoints_fdpw": {
        "mesh": np.asarray(k_grid_sizes, dtype=np.int64),
        "mesh_mode": k_mesh_mode,
        "kpts_cart": np.asarray(kpts_cart),
        "kpts_xi": np.asarray(kpts_xi),
        "weights": np.asarray(kpts_weights),
      },
      "ground_state": energies,
      "perf": perf_metrics,
    },
    log_filename="ground_state_energy.log",
  )

  if _vext_projected and _vq_audit_deferred is not None:
    import json as _json_lad

    _row_lad = _vq_audit_deferred["row"]
    try:
      _K_lad = _geom_arrays["K"]
      _rho_lad = _density_for_kmesh(_K_lad, _vq_audit_deferred["c"], _vq_audit_deferred["occ"])
      _vq_audit_ladders(_row_lad, _K_lad, _rho_lad)
      _row_lad["vext_quad_ladders"] = "done"
    except Exception as _e_lad:
      _row_lad["vext_quad_ladders"] = f"failed: {_e_lad!r}"
      logging.error("[audit] projected V_ext ladders failed: %r", _e_lad)
    try:
      with (ctx.output_dir / "refined_grid_audit.json").open("w") as _f_lad:
        _json_lad.dump(_vq_audit_deferred["rows"], _f_lad, indent=2)
      logging.info(
        "[audit] wrote the V_ext ladders into %s", ctx.output_dir / "refined_grid_audit.json"
      )
    except Exception as _e_w_lad:
      logging.error("[audit] could not rewrite refined_grid_audit.json: %r", _e_w_lad)

  if _vext_projected and _vq_diag.get("final_trip"):
    raise RuntimeError(
      f"{_vq_diag['final_trip']} Artifacts were written to {ctx.output_dir} with "
      f"prov_vext_canary_final={_vq_diag.get('canary_final')}."
    )

  if not _final_status["scf_converged"] and bool(OmegaConf.select(
    ctx.cfg.ground_state, "dft.solver.require_final_scf_converged", default=False
  )):
    raise RuntimeError(
      "final SCF did not converge: %d/%d iterations (%s), rho_res=%.3e ks_res=%.3e, "
      "E_total=%.8f; artifacts were written to %s with scf_converged=false "
      "(dft.solver.require_final_scf_converged=true)" % (
        _final_status["scf_iters"], _final_status["scf_max_iters"],
        _final_status["scf_stop_reason"], _final_status["scf_density_residual"],
        _final_status["scf_ks_residual"], energies.get("E_total", float("nan")),
        ctx.output_dir,
      )
    )

  return flow_model, final.params, energies


@hydra.main(config_path="../../conf", config_name="ground_state/config", version_base=None)
def main(cfg: DictConfig):
  hydra_cfg = HydraConfig.get()

  _cache_dir = OmegaConf.select(cfg, "ground_state.compilation_cache_dir", default=None)
  if _cache_dir:
    jax.config.update("jax_compilation_cache_dir", str(_cache_dir))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    logging.info("[ground_state] persistent compilation cache: %s", _cache_dir)

  ctx: SetupContext = setup_stage(
    cfg,
    task_name="ground_state",
    log_filename=f"{hydra_cfg.job.name}.log",
  )

  ground_state_energy(ctx)


if __name__ == "__main__":
  main()
