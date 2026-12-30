# IHP SG13G2 "Inductor 400pH @ 40 GHz": GEODE vs Palace (#2096)

Phase 2 of #1251. Both solvers run a driven sweep of the same inductor from
the same mesh file and the same physical inputs.

**Phase 2 tapeout gate: not evaluated.** The tapeout decision needs GEODE at
the discretisation Palace was refined to (L2, order 2), and GEODE has no
result there. The same-order passes below show that the two solvers agree, not
that L or Q is converged.

**Result.** On the same mesh at the same element order, GEODE and Palace
differ by at most 9.6e-7 in L and Q through 40 GHz, far inside the 2 % / 5 %
limits. **This is not a mesh-converged GEODE result.** A converged Q needs
order 2 on a mesh GEODE could not factor on this host. GEODE's finest run
(order 1) against Palace's finest (order 2) differs by up to 4.9 % in L and
12.4 % in Q, which would miss both limits; the gap is discretisation, not a
difference between the solvers.

## Contents

| Path | What it is |
|---|---|
| [`model.py`](model.py) | The one place the physical model is declared: mesh recipe, stack, conductors, ports, frequency grid. Emits the mesh and both solvers' inputs |
| [`bench.py`](bench.py) | The supported mesh levels and the result-directory lock, shared by the three scripts |
| [`layermap.json`](layermap.json) | GDS layers to conductor layers |
| [`run.py`](run.py) | Fetches the pinned inputs, meshes, runs Palace or `geode driven` |
| [`compare.py`](compare.py) | Regenerates the tables from the raw outputs (standard library only) |
| [`test_failures.py`](test_failures.py) | Checks that failed and undefined samples never reach a verdict |
| [`results/tables.md`](results/tables.md), [`results/table.csv`](results/table.csv) | Generated: gate, L and Q, mesh changes, SRF, full grid |
| `results/L<n>/mesh_info.json` | Mesh sizes, tet count, physical tags, sha256 of both mesh files |
| `results/L<n>/{geode,palace}_p<k>.json` | The solver inputs |
| `results/L<n>/geode_p<k>/f<GHz>.{json,log}` | Raw GEODE reports (2x2 S, Z, Y, residuals) and run logs (wall time, peak RSS), one per frequency |
| `results/L<n>/palace_p<k>/` | Raw Palace `port-{S,V,I}.csv`, the log, and the config as run |

The GDS and the meshes are not committed; they are reproduced by the recipe
and checked by hash.

## Provenance and licences

| Input | Source | Licence |
|---|---|---|
| Layout `inductor_500pH_with_ports.gds`, top cell `OctaDiffTap_0n50_N2_w5_s4_d88`, sha256 `7a9da52bdbfdc0d84eff07d840738678dc648bb0061a9780d5ef6bf5281b4e6f` | `VolkerMuehlhaus/gds2palace_ihp_sg13g2` @ `c8abeadc6ef8e4126d82f02a6adfd58c5b893c50` (the `libs.tech/palace` submodule of `IHP-GmbH/IHP-Open-PDK` @ `e73adb4045731ddec21634146d536380057f6a26`), `workflow/` | GPL-3.0 (submodule); IHP-Open-PDK is Apache-2.0. Downloaded, not redistributed |
| Layer z, permittivities, conductivities | Numeric values as in `XML_stackup/legacy/SG13G2_200um.xml` of the same revision (sha256 `2615d4d75d6d81e0314b42ecdedf754b9e856d826bf829cb7e14081d8fb1b044`) | GPL-3.0; values restated in `model.py`, file not copied |
| Port layers, extent and 50 Ω impedance | `workflow/inductor_500pH_2port.py` of the same revision (sha256 `70c4392dca0af9f3c37af0289823992b7a2dfb437bab5b8c1c7497e88125f8c5`) | GPL-3.0; facts restated, no code used |
| Gmsh 4.15.2 no-X11 SDK | gmsh.info, pinned by `scripts/ihp-inductor/run_flow.py` | GPL-2.0-or-later with linking exception. Used as a tool |
| Palace `fba6a5b9d17ef09db2907e9c4c6f92d123d131c0` | `palace:cpu`, built from `reference/palace/docker/Dockerfile` | Apache-2.0 |

## The model (identical for both solvers)

- **Mesh.** One Gmsh mesh per level, written as MSH 4.1 (GEODE) and MSH 2.2
  (Palace). Conductor interiors are removed; their faces are surface
  impedance walls with a separate group per layer.
- **Domain.** Conductor bounding box plus 50 µm laterally; substrate 180 µm,
  EPI 3.75 µm, oxide 15.7303 µm, passivation 0.4 µm, air 200 µm. PEC on the
  whole outer boundary, including the wafer back side.
- **Dielectrics** (ε_r, σ S/m): substrate 11.9, 2; EPI 11.9, 5; oxide 4.1, 0;
  passivation 6.6, 0; air 1, 0.
- **Conductors** (z above the substrate surface in µm; σ S/m): Metal1
  1.04–1.46, 2.164e7; TopMetal1 6.4303–8.4303, 2.78e7; TopVia2
  8.4303–11.2303, 3.143e6; TopMetal2 11.2303–14.2303, 3.03e7. Loss is the
  bulk skin-depth surface impedance `(1+j)·sqrt(ωμ0/2σ)`: GEODE
  `leontovich`, Palace `Conductivity`, with no finite-thickness correction.
- **Ports.** Two vertical 50 Ω lumped ports at y = −42 µm, x = 31.035–36.435
  and 51.565–56.965 µm, from Metal1's top to TopMetal2's bottom, +z.
- **Centre tap** floating. **Reference plane** at the port faces, no
  de-embedding.

### Extraction (identical for both solvers)

Each solver's 2x2 S-matrix (50 Ω) gives `Z = 50 (I+S)(I−S)⁻¹`. The port
combination is differential:
`Zd = Z11 − Z12 − Z21 + Z22`, `L = Im Zd / (2πf)`, `Q = Im Zd / Re Zd`.
SRF is the first sign change of `Im Zd` from positive to non-positive.
GEODE's own per-port `l_h` / `q` come from diagonal Z entries and are not
used.

### Declared grid

1, 2, 3, 4, 5, 7, 10, 13, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60 GHz. The
gate uses the 14 points through 40 GHz; the rest, and SRF, are diagnostic.

### Differences from the upstream IHP example and from Phase 1b

These apply to both solvers equally, so they do not enter the GEODE–Palace
differences. They do limit comparison with the published curves.

- Upstream uses absorbing boundaries with 20 µm of extra air; here the outer
  boundary is PEC.
- The mesh is not Phase 1b's 186,002-DOF `geode mesh --stackup` mesh. That
  capacitance flow puts TopMetal1, TopVia2 and TopMetal2 into one PEC group;
  here each layer keeps its own finite conductivity.
- Upstream's Palace settings (order 2, `refined_cellsize` 3 µm) are not
  reproduced; the mesh levels below are this benchmark's own.

## Published reference

The IHP EM simulation docs
([Inductor 400pH @ 40 GHz](https://ihp-open-pdk-docs.readthedocs.io/en/latest/em_simulation/em_simulation_overview.html))
give differential L and Q as plots only, so the values here are **read from
the graphs, approximate**: L ≈ 0.50 nH at 40 GHz for openEMS, Palace and MoM;
Q peaks near 40–45 GHz at about 16.5 (openEMS), 18 (MoM), 18.5–19.3 (Palace,
5 and 3 µm). Their Im Zd crosses zero near 85–90 GHz, above this sweep. The
results here agree on L at 40 GHz (0.50–0.51 nH); the finest Q here is
higher. The cause was not investigated (boundary condition, conductor model
and mesh all differ).

## Results

The full tables are in [`results/tables.md`](results/tables.md).

### Same-order comparison (all 14 points through 40 GHz)

These verdicts apply the 2 % / 5 % limits to one discretisation at a time. They
are not the tapeout gate, which is **not evaluated**: GEODE's order-1 Q still
moves 6.4 % from L1 to L2, differs from Palace's finest by 12.4 % at 40 GHz,
and GEODE has no order-2 result on L1 or L2.

| Mesh | p | DOFs | Worst ΔL (GHz) | Worst ΔQ (GHz) | Verdict |
|---|---|---|---|---|---|
| L0 | 1 | 12,626 | 6.6e-10 (2) | 3.6e-10 (2) | pass |
| L0 | 2 | 65,810 | 2.5e-7 (1) | 9.6e-7 (1) | pass |
| L1 | 1 | 42,977 | 6.8e-10 (3) | 6.8e-10 (2) | pass |
| L2 | 1 | 92,170 | 7.8e-10 (2) | 1.3e-9 (2) | pass |
| L1, L2 | 2 | 226,540; 488,802 | — | — | **not evaluated**: no GEODE result |

ΔX = |X_GEODE − X_Palace| / |X_Palace|. No solver-to-solver miss was measured.

### Mesh refinement

Levels are (element size on conductors and ports, far field) in µm.

| Level | Size | Tets | p=1 DOFs | p=2 DOFs |
|---|---|---|---|---|
| L0 | 12, 80 | 9,657 | 12,626 | 65,810 |
| L1 | 6, 50 | 33,949 | 42,977 | 226,540 |
| L2 | 4, 40 | 74,022 | 92,170 | 488,802 |
| L3 | 2.7, 30 | 169,847 | 208,416 | not run |

`bench.py` lists the supported levels for the runner, the model and the
comparison. It also has L4 (1.8, 25), which has no run here.

Worst relative change through 40 GHz, finer run as denominator:

| Step | Solvers | ΔL | ΔQ | Points |
|---|---|---|---|---|
| L0 → L1, p=1 | both | 10.4 % | 23.2 % | 14 |
| L1 → L2, p=1 | both | 3.6 % | 6.4 % | 14 |
| L0, p=1 → 2 | both | 15.6 % | 27.4 % | 14 |
| L0 → L1, p=2 | Palace | 2.3 % | 10.9 % | 4 (1, 10, 20, 40 GHz) |
| L1 → L2, p=2 | Palace | **0.51 %** | **2.7 %** | 4 |
| L2, p=1 → 2 | Palace | 4.9 % | 12.4 % | 4 |

Where both solvers ran the two ends of a step, they report the same change.

**Mesh size for a repeat run.** To repeat the solver comparison, L1 p=1 is
enough (L2 p=1 gives the same agreement). For L and Q values, use **order 2 on
L1** (226,540 DOFs): refining to L2 moves L by at most 0.51 % and Q by at most
2.7 % at the four frequencies checked. No order-1 mesh tried is within the Q
limit of that.

### Why the finest runs of each solver differ

At L2 p=1 against L2 p=2 the differences are those in the "not the gate" table
of [`results/tables.md`](results/tables.md): Q is low by up to 12.4 % at order
1. The same mesh and order give agreement to 1e-9 (p=1) and 1e-6 (p=2) with
identical inputs and extraction, so the model and the extraction are not the
cause. The order and mesh sensitivity are.

### SRF

No `Im Zd` crossing was resolved in either solver: up to 60 GHz at L0 (p=1 and
2) and L1 p=1 in both, L1 p=2 and L2 p=1 in Palace; up to 40 GHz for the runs
that stop there. The points above 40 GHz move strongly with mesh (L at 60 GHz
is 0.73–1.45 nH) and are diagnostic only.

### Runs that did not complete

| Run | Setup | What happened |
|---|---|---|
| GEODE L1 p=2, 40 GHz | 226,540 DOFs, sparse direct LU, 14,000,000 KiB `ulimit -v` | `sparse LU factorization of A(ω) failed: Generic(OutOfMemory)` after 144 s, peak RSS 12.0 GB ([record](results/L1/geode_p2_oom/)). `geode check` estimates 88 GB (order of magnitude only) |
| GEODE order 2, iterative | `solver.mode = "iterative"` | Rejected: `element_order = 2 is not supported with solver.mode = "iterative"` |
| GEODE L2 p=2 | 488,802 DOFs | Not attempted: larger than the case above |
| GEODE L0 p=2 (completed, for scale) | 65,810 DOFs | Peak RSS 10.1 GB per frequency |
| Palace L3 p=1 | 208,416 DOFs, 14 GiB container limit, 4 then 2 ranks | Stopped by hand after more than 10 min in the first solve, at 5.5–6.5 GiB and near-idle CPU on a heavily loaded host ([log](results/L3/palace_p1/stalled.log)). Not diagnosed |

Palace's peak container memory at L2 p=2 (40 GHz only) was 5.9 GB on 4 ranks.
GEODE L2 p=1 (peak RSS 7.7 GB) was not run above 40 GHz. Palace's higher-order
refinement runs cover subsets of the grid (L1 p=2: 1, 10, 20, 40, 60 GHz;
L2 p=2: 1, 10, 20, 40 GHz) for run time.

## Reproduce

Tables from the committed raw outputs:

```sh
python3 -I benchmarks/ihp_inductor_palace/compare.py --check
```

Everything from scratch (needs `klayout` 0.30.12, Docker with the
`palace:cpu` image, a release `geode`; `$W` is an empty work directory):

```sh
cargo build --release -p geode-cli
R="python3 benchmarks/ihp_inductor_palace/run.py --work $W"
$R mesh L0 L1 L2 L3
for o in 1 2; do $R palace L0 --order $o --ranks 2; done
$R palace L1 --order 1 --ranks 4
$R palace L1 --order 2 --ranks 2 --freqs 1 10 20 40 60
$R palace L2 --order 1 --ranks 4
$R palace L2 --order 2 --ranks 4 --memory 10g --freqs 1 10 20 40
for l in L0 L1; do $R geode $l --order 1 --geode target/release/geode; done
$R geode L2 --order 1 --geode target/release/geode --freqs 1 2 3 4 5 7 10 13 16 20 25 30 35 40
$R geode L0 --order 2 --geode target/release/geode
(ulimit -v 14000000; $R geode L1 --order 2 --geode target/release/geode --freqs 40)  # runs out of memory
python3 -I benchmarks/ihp_inductor_palace/compare.py
```

The L1 p=2 retry writes to `results/L1/geode_p2/` where the comparison reads it.
The original OOM diagnostic stays in `results/L1/geode_p2_oom/`.

`compare.py` lists frequencies from failed attempts under "Unavailable samples"
and leaves the affected verdicts unevaluated. A Palace run with a config or port
output but no `palace.log` counts as a failed attempt; commit each new run's log
with its outputs. The "Finest usable sample" table takes, at each frequency, the
finest run of each solver with a defined sample there, and names that run.
GEODE retries at the same mesh, order and frequency wait for the active
attempt to publish its log and report. Each retry replaces both files.
`compare.py` lists every measured same-order threshold miss through 40 GHz,
including when missing samples leave the verdict unevaluated.

`compare.py` also leaves a sample out if it does not match its directory: GEODE
reports are checked against the mesh sha256 and element order, Palace logs
against the tet count and order. The committed Palace logs do not record a
mesh hash; `run.py` writes one into new logs, and it is then checked too. A
frequency with two reports is unevaluated. Palace runs for the same level
and order wait for each other, and the finished log is published last.
`compare.py` reads a run's log, CSV and config under a lock on the result
directory, so a retry cannot replace them part way through. The tapeout gate requires Palace
order-2 refinement evidence at 1, 10, 20 and 40 GHz. It stays unevaluated if
Palace moves by more than 2 % in L or 5 % in Q from L1 to L2 at any common
refinement frequency through 40 GHz. A finer order-2 run (L3 or L4) by
either solver must meet the same refinement and solver-to-solver limits before the
gate can pass.

The Palace image pin is checked before each run. See
[`benchmarks/gpu_driven_scaling`](../gpu_driven_scaling/README.md#the-cpu-image-on-a-fleet-worker-1929)
to rebuild it.

## Run record

2026-12-29, host `loom-crew-6` (Intel Xeon Platinum 8488C, 16 vCPU, 30 GB,
shared, 1-minute load 25–98), so wall times are indicative only.

- GEODE 0.10.0, `c26492af21b3`, `ndarray` backend, sparse direct LU,
  `--threads 1`; the run had a one-core CPU quota and a 16 GB memory limit.
- Palace `fba6a5b`, image `sha256:1517678702803032cb569e35b7ab1e146af6d8074176c245d61478f24e49868a`,
  2–4 MPI ranks, GMRES to 1e-8 with `ComplexCoarseSolve`. The post-solve
  error estimator (unused) is capped at 50 iterations and reports
  non-convergence in some runs; the gate checks the GMRES solves.
- Gmsh 4.15.2-nox, KLayout 0.30.12.
