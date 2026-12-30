"""Analytical coordinate map from the atomic positions, without a self-consistent calculation: build a resolution weight w(r) as a
superposition of atom-centred Gaussians, solve the linearized
equidistribution condition  div(B grad phi) = -(w - mean w)  in Fourier
space, and project phi onto the star basis of the target crystal. Saves a
trainer-format state_flow_adapted.pkl loadable via ground_state.load_flow_from.

Usage:
  python examples/make_analytical_map.py <crystal> <ecut> <out.pkl> [amp_frac]

The coordinate cutoff can also be a fraction of the orbital cutoff: <ecut> = auto with
--ecut-ratio r --grid N gives r x basis E_cut(N) snapped between shells, the same value
ground_state.invpot_ecut_ratio=r resolves at grid_shape_coarse=N. --weighting z weights each
atom's Gaussian by its charge (the default, mean, uses the mean charge for every atom; the two
agree for one species, since the potential is rescaled to the cap fraction anyway).

Without --capped and with one layer the map is the UNCAPPED
InvariantPotentialFlow at an absolute coordinate cutoff, and --check-invertible proves it
invertible (fdpw.certify covering, min det L >= a_L > 0) before anything is written. A
calculation with this map (pass the path of the file: in a directory the program looks for
state_flow.pkl):
  python examples/make_analytical_map.py diamond 9.0 MAP/state_flow_adapted.pkl --amp-frac A \\
      --sigma 0.6 --weighting z --check-invertible
  python tasks/fdpw/ground_state_energy.py --config-name=ground_state/all_electron \\
      ground_state.fdpw.grid_shape_coarse=20 \\
      ground_state.load_flow_from=MAP/state_flow_adapted.pkl \\
      ground_state.fdpw.vext_quad_factor=8

Direct-potential mode adds one or more geometry-dependent terms:
  --direct-term atom_gaussian:<sigma>:<amplitude>
  --direct-term bond_gaussian:<sigma>:<amplitude>
  --direct-term atom_gshell:<g_center>:<g_width>:<amplitude>
  --direct-term bond_gshell:<g_center>:<g_width>:<amplitude>
  --direct-term atom_z_pade:<denominator_power>:<A0>:<A2>[:<A4>]
  --direct-term atom_two_scale:<alpha>:<beta>:<low_amp>:<core_amp>

For a certified deep IP stack, ``--layers L`` distributes the same total
potential across genuine deep-flow layers.  The default ``equal`` convention
sets every realized layer potential to ``phi_0 / L``; ``first`` places the
full potential in layer zero and leaves the remaining layers at identity.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
import numpy as np
import jax.numpy as jnp
import cloudpickle
from flax import nnx
from fdpw.crystal import make_crystal
from fdpw.invpot_flow import (
    DeepInvariantPotentialFlow,
    InvariantPotentialFlow,
)
from omegaconf import OmegaConf


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("crystal")
    parser.add_argument("ecut", help="coordinate cutoff in Ha, or 'auto' with --ecut-ratio and --grid")
    parser.add_argument("out_pkl")
    parser.add_argument("legacy_amp_frac", nargs="?", type=float)
    parser.add_argument("--sigma", type=float, default=0.6)
    parser.add_argument("--amp-frac", type=float)
    parser.add_argument("--direct-term", action="append", default=[])
    parser.add_argument("--direct-scale", type=float, default=1.0)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument(
        "--layer-distribution", choices=("equal", "first"), default="equal"
    )
    parser.add_argument(
        "--deep-cap-mode", choices=("exact", "normalize"), default="exact"
    )
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument(
        "--capped", action="store_true",
        help="the capped (a-priori certified) DeepInvariantPotentialFlow also for one layer: the "
             "default is the uncapped class, proven invertible afterwards (--check-invertible)",
    )
    parser.add_argument(
        "--check-invertible", action="store_true",
        help="prove the constructed map invertible before writing it (fdpw.certify covering "
             "bound min det L >= a_L > 0 for one-layer maps, the cap for capped stacks); "
             "the verdict goes into prior_metadata.json -> invertibility, and nothing is "
             "written unless it is 'invertible'",
    )
    parser.add_argument("--cover-max-M", type=int, default=256,
                        help="with --check-invertible: finest covering grid per axis")
    parser.add_argument("--jmin-floor", type=float, default=None,
                        help="also require the startup fold-guard metric (lambda_min for a "
                             "one-layer gradient map, sigma_min otherwise) >= this value on the "
                             "--fold-guard-grid startup grid, exactly as the "
                             "ground-state program will test it; nothing is written otherwise")
    parser.add_argument("--fold-guard-grid", type=int, default=None,
                        help="production coarse grid N for --jmin-floor "
                             "(fold_guard_points((N, N, N), 'double'))")
    parser.add_argument(
        "--ops", default="layout",
        help="space-group frame of the map (fdpw.invpot_flow.resolve_space_group_ops); "
             "'layout': the operations of the fields",
    )
    parser.add_argument("--ecut-ratio", type=float, default=None,
                        help="with ecut=auto: the map cutoff is this fraction of the basis E_cut")
    parser.add_argument("--grid", type=int, default=None,
                        help="with ecut=auto: grid_shape_coarse N of the basis (auto E_cut sphere)")
    parser.add_argument("--weighting", choices=("mean", "z"), default="mean",
                        help="density mode: Gaussian weight per atom (mean charge, or its own Z)")
    parser.add_argument("--config-from")
    return parser.parse_args()


args = parse_args()
crystal_name, out_pkl = args.crystal, args.out_pkl
cutoff_rule = None
if str(args.ecut).strip().lower() == "auto":
    if args.ecut_ratio is None or args.grid is None:
        raise ValueError("ecut=auto needs --ecut-ratio and --grid")
    from fdpw.grids import snap_coordinate_cutoff

    ecut, cutoff_rule = snap_coordinate_cutoff(
        make_crystal(crystal_name, None, 0).cell_vectors, args.grid, args.ecut_ratio,
        label="invpot")
    cutoff_rule.update(ecut_ratio=float(args.ecut_ratio), grid=int(args.grid))
    print(f"[map] coordinate cutoff r={args.ecut_ratio:g} x basis E_cut "
          f"{cutoff_rule['basis_ecut']:.4f} Ha snapped to {ecut:.4f} Ha (N={args.grid})")
else:
    if args.ecut_ratio is not None or args.grid is not None:
        raise ValueError("--ecut-ratio and --grid go with ecut=auto only")
    ecut = float(args.ecut)
amp_frac = (
    args.amp_frac
    if args.amp_frac is not None
    else (args.legacy_amp_frac if args.legacy_amp_frac is not None else 0.5)
)
if args.layers < 1:
    raise ValueError("--layers must be at least 1")
if not 0.0 < args.delta < 1.0:
    raise ValueError("--delta must lie strictly between 0 and 1")

cry = make_crystal(crystal_name, None, 0)
flow_kwargs = {
    "event_shape": (3,),
    "cell_vectors": jnp.asarray(cry.cell_vectors),
    "atom_positions": jnp.asarray(cry.positions),
    "atom_charges": jnp.asarray(cry.charges),
    "ecut_flow": ecut,
    "ops": args.ops,
}
DEEP = args.layers > 1 or args.capped
if not DEEP:
    flow = InvariantPotentialFlow(**flow_kwargs, rngs=nnx.Rngs(0))
else:
    flow = DeepInvariantPotentialFlow(
        **flow_kwargs,
        n_layers=args.layers,
        delta=args.delta,
        rngs=nnx.Rngs(0),
    )

A = np.asarray(cry.cell_vectors)
positions = -np.atleast_2d(np.asarray(cry.positions, dtype=float))
B = np.asarray(flow.B_raise.value)
N = np.asarray(flow.N_pos.value)
V = np.asarray(flow.V_pos.value)
vol = abs(np.linalg.det(A))

Gphys = 2.0 * np.pi * N @ np.linalg.inv(A).T
g2 = np.einsum("ni,ni->n", Gphys, Gphys)
nBn = np.einsum("ni,ij,nj->n", N.astype(float), B, N.astype(float))
kappa = 2.0 * np.abs(V) @ nBn
nBn = nBn.copy(); nBn[nBn == 0.0] = np.inf


def nearest_bond_centers():
    frac = positions @ np.linalg.inv(A)
    candidates = []
    for i, j in itertools.product(range(len(frac)), repeat=2):
        for shift in itertools.product((-1, 0, 1), repeat=3):
            shift = np.asarray(shift, dtype=float)
            if i == j and np.all(shift == 0):
                continue
            delta = (frac[j] + shift - frac[i]) @ A
            candidates.append((float(np.linalg.norm(delta)),
                               (0.5 * (frac[i] + frac[j] + shift)) % 1.0))
    nearest = min(item[0] for item in candidates)
    unique = {
        tuple(np.round(center, 10))
        for distance, center in candidates
        if abs(distance - nearest) < 1.0e-7
    }
    return np.asarray(sorted(unique), dtype=float)


def nearest_atom_distances():
    frac = positions @ np.linalg.inv(A)
    nearest = np.full(len(positions), np.inf)
    for atom_i, atom_j in itertools.product(range(len(frac)), repeat=2):
        for shift in itertools.product((-1, 0, 1), repeat=3):
            shift = np.asarray(shift, dtype=float)
            if atom_i == atom_j and np.all(shift == 0.0):
                continue
            delta = (frac[atom_j] + shift - frac[atom_i]) @ A
            nearest[atom_i] = min(nearest[atom_i], float(np.linalg.norm(delta)))
    if not np.all(np.isfinite(nearest)):
        raise RuntimeError("could not determine per-atom nearest-neighbor scales")
    return nearest


def structure_factor(frac_centers):
    cart = np.asarray(frac_centers) @ A
    return np.exp(-1j * (Gphys @ cart.T)).sum(axis=1) / len(cart)


if args.direct_term:
    atom_frac = (positions @ np.linalg.inv(A)) % 1.0
    bond_frac = nearest_bond_centers()
    centers = {"atom": atom_frac, "bond": bond_frac}
    theta = np.zeros(flow.n_star, dtype=float)
    for term in args.direct_term:
        fields = term.split(":")
        kind = fields[0]
        if kind == "atom_z_pade" and len(fields) in (4, 5):
            denominator_power = int(fields[1])
            amplitudes = np.asarray([float(value) for value in fields[2:]])
            powers = 2 * np.arange(len(amplitudes))
            gnorm = np.sqrt(g2)
            phases = np.exp(-1j * (Gphys @ positions.T))
            x = gnorm[:, None] / np.asarray(cry.charges)[None, :]
            numerator = sum(
                amplitude * x**power
                for amplitude, power in zip(amplitudes, powers)
            )
            phi_hat = np.mean(
                phases * numerator / (1.0 + x**denominator_power),
                axis=1,
            )
            theta_term = np.real(np.conj(V) @ phi_hat)
            theta += theta_term
            print(f"[map] direct term {term} l2={np.linalg.norm(theta_term):.3e}")
            continue
        if kind == "atom_two_scale" and len(fields) == 5:
            alpha, beta, low_amp, core_amp = map(float, fields[1:])
            gnorm = np.sqrt(g2)
            phases = np.exp(-1j * (Gphys @ positions.T))
            distance = nearest_atom_distances()
            gd = gnorm[:, None] * distance[None, :]
            low = np.sinc(alpha * gd / np.pi) * np.exp(-0.5 * (beta * gd) ** 2)
            x = gnorm[:, None] / np.asarray(cry.charges)[None, :]
            core = x * x / (1.0 + x**4)
            phi_hat = np.mean(phases * (low_amp * low + core_amp * core), axis=1)
            theta_term = np.real(np.conj(V) @ phi_hat)
            theta += theta_term
            print(f"[map] direct term {term} l2={np.linalg.norm(theta_term):.3e}")
            continue
        if kind.endswith("_gaussian") and len(fields) == 3:
            center_name = kind.removesuffix("_gaussian")
            sigma, amplitude = map(float, fields[1:])
            radial = np.exp(-0.5 * g2 * sigma * sigma)
        elif kind.endswith("_gshell") and len(fields) == 4:
            center_name = kind.removesuffix("_gshell")
            g_center, g_width, amplitude = map(float, fields[1:])
            radial = np.exp(-0.5 * ((np.sqrt(g2) - g_center) / g_width) ** 2)
        else:
            raise ValueError(f"invalid --direct-term: {term}")
        if center_name not in centers:
            raise ValueError(f"unknown direct-potential center: {center_name}")
        phi_hat = radial * structure_factor(centers[center_name])
        theta_term = np.real(np.conj(V) @ phi_hat)
        theta += amplitude * theta_term
        print(f"[map] direct term {term} l2={np.linalg.norm(amplitude * theta_term):.3e}")
    theta *= args.direct_scale
    l1 = float(np.sum(np.abs(theta) * kappa))
    metadata = {
        "mode": "direct",
        "crystal": crystal_name,
        "ecut": ecut,
        "direct_terms": args.direct_term,
        "direct_scale": args.direct_scale,
        "curvature_l1": l1,
        "max_abs_theta": float(np.max(np.abs(theta))),
    }
    print(f"[map] crystal={crystal_name} n_star={flow.n_star} mode=direct "
          f"curvature_l1={l1:.6f}; max|theta|={np.abs(theta).max():.3e}")
else:
    sigma = args.sigma
    Z = np.asarray(cry.charges, dtype=float).reshape(-1)
    if args.weighting == "z":
        S = np.exp(-1j * (Gphys @ positions.T)) @ Z
        Zbar = 1.0
    else:
        S = np.exp(-1j * (Gphys @ positions.T)).sum(axis=1)
        Zbar = float(np.mean(Z))
    what = Zbar * np.exp(-0.5 * g2 * sigma * sigma) * S / vol
    phi_hat = what / nBn
    theta = np.real(np.conj(V) @ phi_hat)
    l1 = float(np.sum(np.abs(theta) * kappa))
    scale = amp_frac / l1 if l1 > 0 else 0.0
    theta = theta * scale
    metadata = {
        "mode": "density",
        "crystal": crystal_name,
        "ecut": ecut,
        "sigma": sigma,
        "amp_frac": amp_frac,
        "weighting": args.weighting,
        "raw_curvature_l1": l1,
        "max_abs_theta": float(np.max(np.abs(theta))),
    }
    print(f"[map] crystal={crystal_name} n_star={flow.n_star} mode=density "
          f"sigma={sigma:g} raw_l1={l1:.3e} scaled to cap fraction {amp_frac}; "
          f"max|theta|={np.abs(theta).max():.3e}")

if not DEEP:
    flow.coeffs_real.value = jnp.asarray(theta)
    realized_layers = np.asarray(theta)[None, :]
else:
    desired_layers = np.zeros((args.layers, flow.n_star), dtype=float)
    if args.layer_distribution == "equal":
        desired_layers[:] = np.asarray(theta)[None, :] / args.layers
    else:
        desired_layers[0] = np.asarray(theta)

    one = 1.0 - args.delta
    raw_layers = np.zeros_like(desired_layers)
    for layer_index, desired in enumerate(desired_layers):
        desired_curvature = float(np.sum(np.abs(desired) * kappa))
        if args.deep_cap_mode == "normalize":
            raw_layers[layer_index] = desired
            continue
        if desired_curvature >= one:
            raise ValueError(
                "requested layer curvature exceeds the certified cap: "
                f"layer={layer_index} curvature={desired_curvature:.9f} "
                f"cap={one:.9f}; use --deep-cap-mode normalize for the "
                "architecture-defined rescaling"
            )
        raw_layers[layer_index] = desired * one / (one - desired_curvature)
    flow.theta_raw.value = jnp.asarray(raw_layers)
    realized_layers = np.stack(
        [np.asarray(flow.layer_theta(index)) for index in range(args.layers)]
    )
    if (
        args.deep_cap_mode == "exact"
        and not np.allclose(
            realized_layers, desired_layers, rtol=2.0e-13, atol=2.0e-15
        )
    ):
        raise RuntimeError("deep-layer cap inversion did not reproduce the requested potential")

metadata.update(
    {
        "cutoff_rule": cutoff_rule,
        "layers": args.layers,
        "layer_distribution": args.layer_distribution,
        "deep_cap_mode": args.deep_cap_mode if DEEP else None,
        "delta": args.delta if DEEP else None,
        "capped_class": bool(DEEP),
        "ops": args.ops,
        "realized_layer_curvature_l1": [
            float(np.sum(np.abs(layer) * kappa)) for layer in realized_layers
        ],
        "realized_sum_relative_error": float(
            np.linalg.norm(np.sum(realized_layers, axis=0) - theta)
            / max(float(np.linalg.norm(theta)), 1.0e-300)
        ),
        "realized_total_scale": float(
            np.dot(np.sum(realized_layers, axis=0), theta)
            / max(float(np.dot(theta, theta)), 1.0e-300)
        ),
    }
)
if args.check_invertible:
    from fdpw import certify as C

    m_spec, inv_info = C.one_layer_spec(flow)
    if m_spec is None:
        inv = C.invertibility_record(inv_info, None)
    else:
        jspec = C.jacobian_spectrum(m_spec)
        cover = C.cover_interval(jspec, rel_tol=0.01, max_M=args.cover_max_M,
                                 raise_on_failure=False)
        inv = C.invertibility_record(inv_info, cover)
        inv["J_min_on_M0"] = jspec["min_on_M0"]
    hb = inv_info.get("hessian_bound")
    metadata["invertibility"] = json.loads(json.dumps(C._jsonable(
        {**inv, "cover_max_M": args.cover_max_M, "hessian_bound": hb})))
    a_L = inv.get("min_detL_lower_bound")
    a_txt = f"{a_L:.4e}" if a_L is not None else "n/a"
    hb_txt = f"{hb:.4f}" if hb is not None else "n/a"
    print(f"[map] invertibility: {inv['verdict']} ({inv['method']}; min det L >= {a_txt}, "
          f"hessian bound {hb_txt})")
    if inv["verdict"] != "invertible":
        raise SystemExit(
            f"[map] the constructed map is not proven invertible: {inv['verdict']} "
            f"({inv.get('reason') or inv.get('note')}); nothing written. Lower --amp-frac, "
            "or raise --cover-max-M for an undecided covering")
if args.jmin_floor is not None:
    if args.fold_guard_grid is None:
        raise SystemExit(
            "[map] --jmin-floor requires --fold-guard-grid N, the orbital grid of the "
            "calculation")
    from fdpw import fold_guard as _fold_guard

    _one_layer = _fold_guard.is_one_layer_gradient_map(flow)
    _xi_fg = _fold_guard.fold_guard_points(
        (int(args.fold_guard_grid),) * 3, "double")
    _J0_fg = jnp.asarray(cry.cell_vectors, dtype=jnp.float64) / (2.0 * jnp.pi)
    _gd_fg, _p0_fg, _ot_fg = nnx.split(flow, nnx.Param, ...)
    _fg_fn = _fold_guard.make_fold_metrics_fn(
        _gd_fg, _ot_fg, _xi_fg, _J0_fg, one_layer=_one_layer)
    _fg_metrics = _fg_fn(_p0_fg)
    _fg_key = "lam_min" if _one_layer else "sigma_min"
    _fg_val = float(np.asarray(_fg_metrics[_fg_key]))
    metadata["jmin_floor"] = {
        "metric": _fg_key,
        "grid": int(args.fold_guard_grid),
        "dealias": "double",
        "floor": float(args.jmin_floor),
        "value": _fg_val,
    }
    print(f"[map] startup fold guard on the {args.fold_guard_grid}^3 grid "
          f"(dealias double): {_fg_key}={_fg_val:.6f} (floor {args.jmin_floor:g})")
    if not _fg_val >= args.jmin_floor:
        raise SystemExit(
            f"[map] the constructed map fails the startup floor: {_fg_key} "
            f"{_fg_val:.6f} < {args.jmin_floor:g}; nothing written. Lower --amp-frac")
graphdef, params, others = nnx.split(flow, nnx.Param, ...)
Path(out_pkl).parent.mkdir(parents=True, exist_ok=True)
with open(out_pkl, "wb") as f:
    cloudpickle.dump({"graphdef": graphdef, "params": params, "others": others}, f)
print(f"[map] saved {out_pkl}")
metadata_out = Path(out_pkl).parent / "prior_metadata.json"
with metadata_out.open("w") as f:
    json.dump(metadata, f, indent=2, sort_keys=True)
print(f"[map] saved metadata to {metadata_out}")
if args.config_from:
    config_out = Path(out_pkl).parent / "config.yaml"
    if not DEEP:
        shutil.copy2(args.config_from, config_out)
    else:
        config = OmegaConf.load(args.config_from)
        OmegaConf.update(
            config, "ground_state.invpot_layers", args.layers, force_add=True
        )
        OmegaConf.update(
            config, "ground_state.invpot_delta", args.delta, force_add=True
        )
        OmegaConf.save(config, config_out)
    print(f"[map] copied config to {config_out}")
else:
    config_out = Path(out_pkl).parent / "config.yaml"
    OmegaConf.save(OmegaConf.create({
        "ground_state": {"system": {"crystal": crystal_name, "crystal_file": None, "spin": 0,
                                    "dim": 3}},
        "map": json.loads(json.dumps(metadata, default=str)),
    }), config_out)
    print(f"[map] wrote {config_out}")
