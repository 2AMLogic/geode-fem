# L3 many-mode harmonic coupling: dense against sparse reduced constraints

Issue #1187, the benchmark half of #1292.
`NonlinearMagnetostaticSystem::solve_constrained`
(`crates/geode-core/src/assembly/magnetostatic_nonlinear.rs`) runs the
consistent-tangent Newton on the saddle-point system with the reduced
constraints `C = Pᵀ G`. Until #1292 (merged 2026-11-05) `C` was a dense
`n_free × m` matrix; since then it is stored as sparse columns. #1292 left
one criterion open on purpose: peak memory and wall time at many modes on L3,
measured against the dense path. This directory holds that measurement.

## What is measured

Two builds of the `icem_initial_torque` example, each run once per case on
one instance, in this order:

| build | tree | `C` |
|---|---|---|
| `main` | `main` at the staged commit | sparse columns (#1292 and later) |
| `pre` | `135b57e7`, `main` before #1292 merged | dense `n_free × m` |

Cases, each one nonlinear solve at full current (`I_peak = 9.6777 A`), 0
deg, zero initial guess, tied ends and the default tolerance:

| case | mesh | orders | constraints | role |
|---|---|---|---|---|
| `smoke` | L0 | every one (60) | 120 | the binary works |
| `h45` | L3 | `3:6:45` | 16 | control |
| `h381` | L3 | `3:6:381` | 128 | |
| `hall` | L3 | every one below Nyquist (480) | 960 | the case the issue asks for |

`hall` is every order up to the grid limit (`all_harmonic_orders`). `h45` is
the control: at 16 constraints the dense `C` is 17 MiB, so a difference
between the builds there comes from the month of commits between the two
trees, not from how `C` is stored.

Per run the driver records the process's wall time, user and system time, and
peak resident set size (`os.wait4` rusage of that process alone, so the
earlier `cargo build` cannot raise it), with what the example records itself:
Newton iterations, status and the Arkkio torque.

## Where it runs

Not on a dispatch worker. It is a Spot `repo-script` job on the batch fleet
(2am#6381; approved for #1187 on 2026-12-06), image profile `heavy`, 7200 s
cap. The heavy image has neither a C toolchain nor Rust, so `driver.py`
installs `build-essential` and the pinned Rust toolchain in the job (a rustup
under the job's scratch directory, never the host's) before building each
tree with `cargo build --release --locked`.

## Reproduce

1. Regenerate the L3 mesh with the command in
   [`../../geometry/README.md`](../../geometry/README.md). The generator also
   rewrites tracked files beside the (gitignored) mesh, the per-level
   `meshes/*_report.json` among them. Leave them for step 2, then restore
   them before committing (`git status` lists them).
2. Cut the tarball (from the repository root, after committing the harness):

   ```sh
   python3 benchmarks/motor_reference/forward_harmonic/many_modes/stage.py \
       --mesh benchmarks/motor_reference/geometry/meshes/icem_initial_sector_L3.msh \
       --out /tmp/geode-many-modes
   ```

3. Submit the command `stage.py` prints. On a loom-worker it needs
   `--wait-for-capacity 600` (the worker host rules) and `--profile
   batch-runner-submit`.
4. Collect into `results/<group id>/`: `out/` (as `s00/files/...`), `run.json`,
   `status.json` and `harness.log`.

With a regenerated mesh the generator report is a third input to the tarball:
`stage.py` copies its node and triangle counts into `payload/source.json`, so
the source sha256 in `run.json` identifies the two commits, `driver.py`, the
mesh bytes and that report. The same mesh beside the committed report gives
`d50619de…` instead, for a tarball that differs in those two numbers only (the
driver reads `file` and `sha256` from the record). Restaged on 2026-12-07 from
`5b484c21`, `135b57e7`, this mesh and a report carrying the recorded counts
(139,300 nodes, 275,800 triangles), `source.tar.gz` hashes to `f6bb4a4c…`
again, the `source_tarball` in `run.json`.

For a local check of the driver without the fleet, run it from a checkout
with the payload from step 2:

```sh
python3 benchmarks/motor_reference/forward_harmonic/many_modes/driver.py \
    --payload /tmp/geode-many-modes/payload --level 1 --jobs 2 \
    --scratch /tmp/geode-many-modes/scratch --out /tmp/geode-many-modes/out
```

`--level 1` runs the three L3 cases on L1 (regenerate that mesh too), which
takes seconds. `driver.py selftest` checks the peak-RSS measurement on a
throwaway process.

## Results

Job `rs-20261206T101513Z-5b484c21-s00` on 2026-12-06: a Spot `m6i.4xlarge`
(Xeon Platinum 8375C, 16 vCPU / 8 cores) on the heavy image
`ami-08688417b66e0c74d`, Rust 1.100.0, `main` at `5b484c21` and `pre` at
`135b57e7`. L3 is the regenerated mesh (139,300 nodes, 960 coupling
segments). One cold solve per row. Every L3 solve took 12 Newton iterations
in both builds and gave the same Arkkio torque to all printed digits.

| case | constraints | `main` wall | `pre` wall | wall ratio | `main` peak RSS | `pre` peak RSS | RSS saved |
|---|---|---|---|---|---|---|---|
| `h45` | 16 | 21.6 s | 39.7 s | 1.84 | 557 MiB | 594 MiB | 36 MiB (6 %) |
| `h381` | 128 | 51.0 s | 112.1 s | 2.20 | 779 MiB | 918 MiB | 140 MiB (15 %) |
| `hall` | 960 | 160.4 s | 3474.9 s | 21.7 | 2607 MiB | 3599 MiB | 992 MiB (28 %) |

- **Memory.** The dense `C` is `8 · n_free · m` bytes, about 1.0 GiB at 960
  constraints, and the peak drops by 992 MiB, the size of that block. The
  other 2.6 GiB stay. The 960-constraint solve adds 2050 MiB over the
  16-constraint one in `main`, twice the 1.0 GiB its `n_free × (m + 1)`
  right-hand side occupies; where the second gibibyte lives (a workspace of
  the solve, or memory the allocator keeps between Newton steps) was not
  profiled.
- **Time.** With 960 constraints the dense path takes 21.7 times as long,
  and it is single-threaded work: 3948 s of CPU in 3475 s of wall, against
  669 s of CPU in 160 s for `main`. The dense Gram matrix `Cᵀ C` and the
  Schur products `Cᵀ Y` stream all of `C` once per constraint, `O(m² n)`;
  with sparse columns each product touches only the coupling-circle entries.
- **The control.** `pre` is 1.84 times slower than `main` at 16 constraints
  too, where `C` is 17 MiB and its storage cannot matter: that much of the
  `hall` ratio is the month of commits between the two trees, not the sparse
  columns. Scaled from each build's own `h45`, going from 16 to 960
  constraints multiplies the wall time by 87 in `pre` and by 7.4 in `main`.

[`results/rs-20261206T101513Z-5b484c21/`](results/rs-20261206T101513Z-5b484c21/)
holds `out/summary.md` (these tables), `out/results.json` (every number and
the provenance), the build and run logs, the example's own record per case,
and the job's `run.json`, status and harness log.

## Caveats

- **The L3 mesh is regenerated, not the committed one.** L1-L3 are gitignored;
  the committed L3 report pins sha256 `614bf98c…` (139,268 nodes), written on
  macOS. gmsh 4.15.2 on Linux x86 gives sha256 `b8643d42…` (139,300 nodes,
  the same 960 coupling segments, minimum angle and minimum quality), and it
  does so reproducibly. `stage.py` accepts a mesh that differs from the pin
  only with the generator's report agreeing on those counts, and records both
  hashes; `results.json` says which mesh a job ran.
- **One run per cell.** Both builds share one instance, compiler and flags,
  and run back to back, but there is no repetition and no dispersion.
- **`pre` against `main` is a month apart.** The sparse columns landed on
  2026-11-05; everything else on `main` since is in the comparison too. The
  `h45` control shows how much that matters.
- **The dense `K⁻¹C` block stays in both builds.** The Newton step still
  solves `K` for an `n_free × (m + 1)` dense right-hand side, so the saving
  the sparse columns can make is bounded by the storage of `C` itself
  (`8 · n_free · m` bytes).
