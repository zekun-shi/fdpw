# Data of the paper

Energies are per primitive cell in Ha, errors in meV or meV per atom. The all-electron references are the Elk calculations of the paper, those with
pseudopotentials are from Quantum ESPRESSO. `N` is the number of points per axis of the orbital grid.

| File | Content |
| --- | --- |
| `all_electron.csv` | energy, gap, valence and conduction errors of plane waves, plane waves with the ANC potential, the analytical map and the flow on the 10×10×10 mesh |
| `bands/` | bands at N=24 with the flow, and the reference bands |
| `compression_limit.csv` | energy at self-consistency on a 3N grid and at fixed orbitals on a 6N grid. A zero limit retains the orientation check. |
| `certificates.csv` | certified lower bound on λ_min of every layer of the all-electron flow maps |
| `vector_fields.csv` | vector fields, symmetric potential maps and flow maps with the shear energy or the compression limit; `*`: the final SCF did not converge |
| `symmetry.csv` | number of coefficients and errors with and without a scalar potential, N=48 |
| `pseudopotentials.csv`, `rutiles_hamann.csv` | calculations with SG15 pseudopotentials |
| `wall_times.csv` | median wall times in seconds on one GB200 GPU. Repeated calculations reuse the same process. |
| `wall_time_sweep.csv` | Independent grid sweep for the timing figure, three runs per point. |
| `maps/timing/` | Five maps from the timing table. The stopping thresholds differ from the convergence study. |
| `elk_cpu_times.csv` | Elk times on eight Intel Xeon Silver 4314 cores at the first tested cutoff meeting 50 meV/atom and at the reference cutoff. These CPU times are for context. |
| `maps/all_electron/` | flow maps with the limit 0.01 |
| `maps/compression_limit/` | flow maps with other limits |
| `maps/pseudopotentials/` | two-layer flow maps with the limit 0.03 |

For the all-electron flow in `all_electron.csv` the frozen calculation converges on a 5N product grid and evaluates
the final energy on a 6N grid. The compression scan uses a 3N state for that same refinement. Its errors can therefore
differ slightly even when the map is identical. Missing calculations have no numeric value. At zero limit the initial fit
became nearly singular in MgO at N=16 and silicon at N=20. The 3C-SiC flow series begins at N=12.

The gap error is signed (calculation minus reference). Band errors use the four highest valence bands and
the four lowest conduction bands. Align each spectrum at its valence-band maximum on the path before
computing each root-mean-square error over bands and path points.
We repeated the points with unconverged bands using a larger Davidson subspace and a higher iteration cap.
The band files use the converged solutions at those points.

For the wall times the free-atom fit stops when ten steps reduce its objective by less than 50 meV/atom.
The crystal optimization stops when three steps lower the energy by less than 10 meV/atom. The maps for the energy and
band convergence curves use 5 meV/atom for free atoms and 0.1 meV/atom for the crystal, each over ten steps.

A map file holds the coefficients `theta` (layers × stars), the reciprocal vectors `N_pos` and the star functions `V_pos`, the cell `A` in bohr (vectors in rows),
the positions and the charges. Use one with

```bash
python tasks/fdpw/lean_run.py --crystal diamond --n 20 --mesh 10 --map data/maps/all_electron/diamond_N20.npz
```

or convert it with `examples/lean_map_to_pickle.py` for the general program, for example

```bash
python examples/lean_map_to_pickle.py diamond data/maps/pseudopotentials/diamond_N12.npz runs/diamond_pp_map
```
