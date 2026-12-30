# Flow distorted plane waves

Kohn-Sham density functional theory for crystals in plane waves of an optimized coordinate system. A composition of
symmetric, invertible maps moves the points of a uniform grid towards the nuclei. Orbitals, density and operators stay
on the uniform grid, so all integrals are still sums on it and fast Fourier transforms, while a small basis is enough for
all electrons and point nuclei. The map minimizes the total energy. With the identity as map the method is the ordinary
plane-wave method.

This is the code of the paper

> *Flow Distorted Plane Waves*, Zekun Shi, Jiaxi Zhao, Tianbo Li, Stephen Gregory Dale, Min Lin, Giovanni Vignale, Kenji Kawaguchi.

It calculates total energies and band structures of insulating crystals with the PBE functional and an even number of electrons,
without spin polarization, with point nuclei or with SG15 norm-conserving pseudopotentials, on one GPU.

| Program | What it does |
| --- | --- |
| `tasks/fdpw/lean_run.py` | Fast ground state with point nuclei: optimizes the flow map at Γ, then converges the density on the k-mesh. Also plane waves, plane waves with the ANC potential, and the analytical map. |
| `tasks/fdpw/ground_state_energy.py` | General ground state: also pseudopotentials, vector fields and other maps, and the energy on finer quadrature grids. |
| `tasks/fdpw/band_structure.py` | Bands at the density of a ground state. |
| `examples/` | Making, converting, stacking and certifying maps; the timing table. |

## Installation

Linux, Python 3.12 and an NVIDIA GPU with fast double precision. We used A100 and GB200 GPUs with CUDA 12 and 13. The tests and
small calculations also run on a CPU (set `JAX_PLATFORMS=cpu`).

```bash
git clone https://github.com/zekun-shi/fdpw.git
pushd fdpw
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-lock.txt                      # the versions behind the results of the paper
uv pip install "jax[cuda13]==0.8.1"                          # or "jax[cuda12]==0.8.1"
export PYTHONPATH=.                                          # run everything from this directory
```

This is enough for `lean_run.py`. The other two programs also need [jax-finufft](https://github.com/flatironinstitute/jax-finufft).
Its wheels on PyPI (`uv pip install jax-finufft`) are for CPUs only. That is enough for the tests. For a GPU, build it from source as its
documentation describes, with a C++ compiler, FFTW and the CUDA toolkit. We used commit a272a03f9:

```bash
git clone --recurse-submodules https://github.com/flatironinstitute/jax-finufft
pushd jax-finufft
git checkout a272a03f9 && git submodule update --init --recursive
uv pip install -Ccmake.define.JAX_FINUFFT_USE_CUDA=ON .
popd
```

## First calculation

Run these commands in Bash from the FDPW directory. Each example writes its output under `runs/`.

```bash
mkdir -p runs
python tasks/fdpw/lean_run.py --crystal diamond --n 20 --mesh 10 --train --map runs/diamond_N20.npz --out runs/diamond_N20.json
```

This optimizes a four-layer map for diamond on 20 points per axis, starting from free atoms, and converges the density on the 10×10×10 k-mesh.
On the GB200 GPU used for the timing table the command prints

```
scf_converged E -76.16529 Ha
```

This is about 9.5 meV/atom above the Elk reference (−76.16599 Ha per cell). The optimizer can take a different path on another device.
On a CPU we obtained −76.16498 Ha. To reproduce the GB200 energy with the same frozen map, run

```bash
python tasks/fdpw/lean_run.py --crystal diamond --n 20 --mesh 10 --map data/maps/timing/diamond_N20.npz
```

The following commands run the three baselines.

```bash
python tasks/fdpw/lean_run.py --crystal diamond --n 48 --mesh 10 --method pw           # -75.0246 Ha
python tasks/fdpw/lean_run.py --crystal diamond --n 48 --mesh 10 --method anc          # -75.6939 Ha, regularized nuclear potential
python tasks/fdpw/lean_run.py --crystal diamond --n 32 --mesh 10 --method analytical   # -76.1484 Ha, map given by the atomic positions
```

The most important options of `lean_run.py` (`--help` lists all):

| Option | Meaning |
| --- | --- |
| `--crystal NAME` | the crystal `xyz/NAME.xyz` |
| `--n N` | orbital grid: points per axis. The basis holds the plane waves in the largest sphere on this grid |
| `--mesh K` | Γ-centered K×K×K k-mesh |
| `--train`, `--map FILE` | optimize the map, and write it to FILE; without `--train` the map is read from FILE |
| `--layers 4`, `--map-ecut 9` | number of layers, and cutoff of the potential of each layer in Ha |
| `--limit 0.01` | lower bound on the smallest signed singular value of the map Jacobian at the product grid points. Zero removes the positive margin and still checks orientation. |
| `--atom-mev 50` | the fit to the free atoms ends when the kinetic energy loss falls by less than 50 meV/atom in 10 steps |
| `--stop 10.0,3` | the optimization ends when the energy falls by less than 10 meV/atom in 3 steps |
| `--e-tol`, `--rho-tol` | thresholds of the SCF: energy in Ha, density residual per electron |
| `--out FILE` | energy, times, memory and settings as JSON |

The defaults are those of the timed calculations. For the energies in the paper we use tighter thresholds:

```bash
python tasks/fdpw/lean_run.py --crystal diamond --n 20 --mesh 10 --train --map runs/diamond_N20_tight.npz --out runs/diamond_N20_tight.json \
    --atom-mev 5 --stop 0.1,10 --outer-steps 400 --e-tol 1e-8 --rho-tol 1e-6
```

### Other crystals

Use a lowercase filename under `xyz/` and give the stem to `--crystal`. Follow `xyz/diamond.xyz` for the extended XYZ format.
Write the primitive cell in Å in the `Lattice` field, then give the element and three Cartesian coordinates first on each atom line.
`lean_run.py` uses free-atom Slater orbitals through Ar. It infers symmetry from the cell. The grid must accommodate the
fractional translations and have equal extents along axes related by symmetry. The distorted map must fix the nuclei.

Check convergence by increasing `--n`. To isolate quadrature error, keep the map and orbitals fixed and reevaluate their energy
on a finer product grid as below. If the change is too large, try `--dealias 4` or a larger `--limit`.

Inside the programs the nuclei are at minus the positions of the file. Energies and bands do not depend on this, but maps
and densities are those of the inverted crystal.

## Reproducing the paper

Crystals: `diamond`, `cbn`, `sic`, `mgo`, `si`, `tio2_rutile`, `sio2_stishovite`. All-electron reference energies from Elk on the 10×10×10 mesh, per cell:

| | diamond | cbn | sic | mgo | si |
| --- | --- | --- | --- | --- | --- |
| E (Ha) | -76.165989 | -79.658850 | -327.505483 | -275.337460 | -578.804996 |

### All-electron energies on finer quadrature

Use the tighter settings above and save a different map, JSON and output directory for each limit.
For the convergence figure, convert the trained map and converge the state on a 5N product grid. Evaluate the final energy at 6N.
Always specify `--config-name` for the general ground-state program. Load pickle files only from a trusted source.

```bash
python examples/lean_map_to_pickle.py diamond runs/diamond_N20_tight.npz runs/diamond_N20_map
python tasks/fdpw/ground_state_energy.py --config-name=ground_state/all_electron \
    ground_state.system.crystal=diamond ground_state.fdpw.grid_shape_coarse=20 'ground_state.dft.k_grid_sizes=[10,10,10]' \
    ground_state.load_flow_from=runs/diamond_N20_map/state_flow.pkl \
    ground_state.flow_adapt.enabled=false ground_state.flow_adapt.fold_guard.sigma_floor=0.005 \
    ground_state.fdpw.dealias_method=quintuple 'ground_state.audit.dealias_levels=[sextuple]' \
    ground_state.fdpw.kinetic_col_chunk=4 ground_state.dft.solver.scf_max_iter=300 \
    ++ground_state.dft.solver.lobpcg_iters=16 ++ground_state.dft.solver.scf_coarse_dealias=triple \
    hydra.run.dir=runs/diamond_N20_scf
```

The output contains `ground_state.json` and `refined_grid_audit.json` with the energy of the same state on finer grids.
Below N=20 omit the `scf_coarse_dealias` option. The point-nucleus potential
uses a separate uniform quadrature. At N=8 also pass
`ground_state.fdpw.vext_quad_factor=12 'ground_state.audit.vext_quad_factors=[13,14]'`.
At N=12 pass `ground_state.fdpw.vext_quad_factor=10`. From N=16 use the default factor of 5.
Keep the quadrature check enabled. The frozen calculation checks the map on its own product grid with a
separate startup threshold of 0.005. If the check fails, inspect the reported minimum and retrain the map with a larger
margin before using that grid.

For the compression-limit comparison, train at each of `--limit 0.05`, `0.03`, `0.01` and `0`.
Converge the density on the 3N product grid and evaluate the same state at 6N. To do that with the general program,
replace `quintuple` with `triple` and omit `scf_coarse_dealias`. The two procedures can give slightly different energies
even with identical map coefficients. The [data files](data/README.md) include the values for both comparisons.

### Bands

```bash
python tasks/fdpw/band_structure.py \
    band_structure.load_gs_from=runs/diamond_N20_scf/state_fdpw.pkl band_structure.load_flow_from=runs/diamond_N20_scf/state_flow.pkl \
    ++band_structure.inherit_gs_hamiltonian=true band_structure.system.crystal=diamond band_structure.fdpw.grid_shape_coarse=20 \
    band_structure.dft.empty_bands=8 band_structure.band.k_list=elk_plot1d band_structure.band.k_stride=4 'band_structure.band.k_extra_indices=[126,135]' \
    ++band_structure.band.davidson_max_iter=400 ++band_structure.band.davidson_ndim=4 ++band_structure.band.little_group_basis=true \
    hydra.run.dir=runs/diamond_N20_bands
```

`bands.json` and `band_structure.npz` hold the bands at every fourth of the 301 points that Elk places on the path L-Γ-X-W-K-Γ, at every vertex and at two more points near the
conduction-band minimum. For other paths give the corners in `band_structure.band.k_vertices`
as fractions of the reciprocal lattice vectors.

Check the Davidson summary in `band_structure.log` even if the command exits successfully. A nonzero
count of unconverged roots means at least one eigenvalue missed the tolerance. Repeat those points
with a larger subspace and more iterations before using their values. For example, set
`++band_structure.band.davidson_ndim=8` and `++band_structure.band.davidson_max_iter=2000` in the command
above. Keep the same density and map. Match points by `full_index` and check their fractional coordinates
when comparing two samplings of the same path.

### Invertibility

```bash
python examples/certify_layers.py runs/diamond_N20_map
```

Check `invertible` and every layer's `proven` field in the JSON, even when the program exits successfully.
Each proven lower bound holds between grid points for its layer. It does not certify that the composed map attains
the sampled numerical limit everywhere.

### Vector fields, symmetry and depth

`examples/make_fourier_map.py` writes a start for the vector fields of Gygi (`--kind vector --symmetry off`) and Hamann (`--kind vector --symmetry on`) or for
a single symmetric potential map (`--kind potential --symmetry on`). `--rms 0.02 --seed 1` starts from random coefficients.

```bash
python examples/make_fourier_map.py runs/vector_start/state_flow_adapted.pkl --crystal diamond --ecut 9 --kind vector --symmetry on
python tasks/fdpw/ground_state_energy.py --config-name=ground_state/all_electron \
    ground_state.system.crystal=diamond ground_state.fdpw.grid_shape_coarse=20 \
    ground_state.load_flow_from=runs/vector_start/state_flow_adapted.pkl ground_state.flow_adapt.enabled=true \
    ground_state.flow_adapt.n_outer=600 ground_state.flow_adapt.fold_guard.sigma_floor=0.03 hydra.run.dir=runs/diamond_vector
```

`sigma_floor` is the compression limit. With Gygi's shear energy instead of the limit, here of strength 10⁻⁴ Ha/bohr³ = 2.72 meV/bohr³:

```bash
    ground_state.flow_adapt.fold_guard.sigma_floor=0 ground_state.flow_adapt.fold_guard.floor_projection=false \
    ++ground_state.flow_adapt.fold_guard.refuse=false ground_state.fdpw.vext_quad_canary_tol=1.0e3 \
    ++ground_state.flow_adapt.gygi_cartesian=true ++ground_state.flow_adapt.gygi_mu_shear=1e-4
```

For the comparison of deep and wide maps, train a single layer first, with `ground_state.load_flow_from=invpot ground_state.invpot_ecut=9`. Then
`examples/stack_layers.py IN OUT --layers 4` adds layers that start as the identity, and `examples/stack_layers.py IN OUT --widen 30 --crystal diamond` raises the
cutoff of the single layer to 30 Ha. Both write the start of the next optimization.

### Pseudopotentials

Two layers, one after the other, with the compression limit 0.03. The pseudopotentials are in `fdpw/_vendor/data/pp/oncv_pbe`.

```bash
P="python tasks/fdpw/ground_state_energy.py --config-name=ground_state/pseudopotential_flow ground_state.system.crystal=diamond \
   ground_state.fdpw.grid_shape_coarse=12 ground_state.flow_adapt.fold_guard.sigma_floor=0.03"
$P ground_state.load_flow_from=invpot ground_state.invpot_ecut=9 ground_state.flow_adapt.enabled=true ground_state.flow_adapt.n_outer=200 \
   hydra.run.dir=runs/diamond_pp_layer1
python examples/stack_layers.py runs/diamond_pp_layer1/state_flow_adapted.pkl runs/diamond_pp_start/state_flow_adapted.pkl --layers 2
$P ground_state.load_flow_from=runs/diamond_pp_start/state_flow_adapted.pkl ground_state.flow_adapt.enabled=true ground_state.flow_adapt.n_outer=300 \
   hydra.run.dir=runs/diamond_pp_layer2
$P ground_state.load_flow_from=runs/diamond_pp_layer2/state_flow_adapted.pkl ground_state.flow_adapt.enabled=false 'ground_state.dft.k_grid_sizes=[10,10,10]' \
   ground_state.dft.solver.scf_max_iter=300 ++ground_state.dft.solver.lobpcg_iters=16 ground_state.fdpw.kinetic_col_chunk=4 hydra.run.dir=runs/diamond_pp_scf
```

For plane waves use `--config-name=ground_state/pseudopotential` with the identity map. For diamond, MgO and silicon,
use the cubic band path above and set the crystal, grid size and state files to match the pseudopotential run.

Use a Γ-centered `[4,4,6]` density mesh for rutile TiO2 and stishovite. Their path is Γ-X-M-Γ-Z-R-A-Z | X-R | M-A.
For example, start from the distributed TiO2 map at N=12 and run the frozen calculation and its bands together.
For stishovite, set `solid=sio2_stishovite` and `path=stishovite` instead.

```bash
solid=tio2_rutile
path=tio2
python examples/lean_map_to_pickle.py "$solid" "data/maps/pseudopotentials/${solid}_N12.npz" "runs/${solid}_map"
python tasks/fdpw/ground_state_energy.py --config-name=ground_state/pseudopotential_flow \
    ground_state.system.crystal="$solid" ground_state.fdpw.grid_shape_coarse=12 \
    ground_state.load_flow_from="runs/${solid}_map/state_flow.pkl" ground_state.flow_adapt.enabled=false \
    ground_state.flow_adapt.fold_guard.sigma_floor=0.03 'ground_state.dft.k_grid_sizes=[4,4,6]' \
    ground_state.dft.solver.scf_max_iter=300 ++ground_state.dft.solver.lobpcg_iters=16 \
    ground_state.fdpw.kinetic_col_chunk=4 hydra.run.dir="runs/${solid}_scf"
python tasks/fdpw/band_structure.py \
    band_structure.load_gs_from="runs/${solid}_scf/state_fdpw.pkl" band_structure.load_flow_from="runs/${solid}_map/state_flow.pkl" \
    ++band_structure.inherit_gs_hamiltonian=true band_structure.system.crystal="$solid" band_structure.fdpw.grid_shape_coarse=12 \
    band_structure.dft.empty_bands=12 band_structure.band.k_list="examples/paths/kpath_tet_${path}.json" \
    band_structure.band.k_stride=1 'band_structure.band.k_extra_indices=[]' \
    ++band_structure.band.davidson_max_iter=400 ++band_structure.band.davidson_ndim=4 ++band_structure.band.little_group_basis=true \
    hydra.run.dir="runs/${solid}_bands"
```

Subtract the valence-band maximum of each spectrum before comparing levels. Use the top four valence bands and
the bottom four conduction bands for the all-electron errors. Compare SG15 gaps with Quantum ESPRESSO on the same cell,
mesh and path. Use the Γ gap for the MgO plane-wave reference comparison. Both rutile plane-wave spectra at N=8 are gapless.

### Wall times

```bash
python examples/lean_timing.py run runs/timing      # every case in new processes, about 10 minutes
python examples/lean_timing.py table runs/timing
```

Use a fresh directory for each environment and set of options. The script reports the median of paired time differences.
In the paper the time for the density calculation is the rounded median total minus the rounded median map time,
so the displayed parts add up. The Elk reference times come from separate runs on eight CPU cores.

## Tests

Run the tests on the CPU. For a CPU-only installation, skip the CUDA packages and run
`uv pip install jax-finufft` in the environment. The nonlocal operator test uses the supplied SG15 carbon file.

```bash
JAX_PLATFORMS=cpu python -m pytest tests -q
```

## License

The code is under the Apache License 2.0 (`LICENSE`). Parts of `fdpw/ncpp`, `fdpw/crystal.py`, `fdpw/grids.py`, `fdpw/occupation.py`, `fdpw/waves.py` and `fdpw/_vendor/pw_scf_diis.py` come from
[jrystal](https://github.com/sail-sg/jrystal), Apache License 2.0. The pseudopotential files are under CC BY-SA 4.0, see
`fdpw/_vendor/data/pp/oncv_pbe/README.md`.

## Citation

```bibtex
@article{shi2026fdpw,
  title  = {Flow Distorted Plane Waves},
  author = {Shi, Zekun and Zhao, Jiaxi and Li, Tianbo and Dale, Stephen Gregory and Lin, Min and Vignale, Giovanni and Kawaguchi, Kenji},
  year   = {2026}
}
```
