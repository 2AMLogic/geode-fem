# The `geode` cookbook at p=1 and p=2 (issue #2067)

Every spec and layout in
[`crates/geode-cli/examples/`](../../crates/geode-cli/examples/) (27 specs and
3 layouts), run at `element_order = 1` and `2` with the released `v0.10.0`
binary. This is input to the default element order decision (#1891). It does
not change the default.

## Summary

- **p=1:** all 30 pass.
- **p=2:** 9 pass, 20 are rejected with `invalid_spec` (R1–R8 below), 1 did
  not complete (`driven/microstrip_line.json`, out of memory). There is no
  other failure.
- **Cost of p=2 where it ran:** 10× to 20× the run time of p=1 on the same
  mesh. Peak memory rose 8× to 32× for runs above 0.1 GB at p=2; the smallest
  run (`box_cavity_p2`, 0.04 GB) rose 2.5×.
- **`geode check` memory prediction at p=2:** high on every completed run, by
  3.5× to 19×. It is closest (3.5× to 6×) on runs above 0.5 GB.
- **`fits_direct_lu` is not a memory check.** It was `true` for
  `microstrip_line`, whose solve passed 51 GB without finishing (#2069).

## How it was measured

- **Binary:** `geode 0.10.0 (2200e457e4fe)`, the published
  `x86_64-unknown-linux-gnu` release, `ndarray` backend, `--threads 8`.
- **Host:** `loom-crew-3`, Intel Xeon Platinum 8488C, 16 vCPU, 61 GiB RAM, no
  swap, shared with other jobs (1-minute load 8 to 36). 2026-12-25.
- **Mesh:** each p=1 / p=2 pair uses the same mesh. The three layouts were
  meshed once with Gmsh from the `gmsh` PyPI package.
- **Specs:** temporary copies with `element_order` set. `box_cavity_p1` and
  `box_cavity_p2` use different meshes on purpose, so each is its own pair.
- **Commands:** the analysis subcommand with `-o report.json`;
  `microstrip_strip_width` adds `--check-gradient`. No `--outdir`, which p=2
  rejects (see below).
- **Time and memory:** wall time and peak RSS from GNU `time -v`, one run each,
  under a 32 GiB cgroup cap (40 and 48 GiB for `microstrip_line` at p=2). GB is
  10⁹ bytes, as in `geode check`.

**Read the times as rough.** The host was loaded. An earlier pass of the same
p=2 solves at lower load was 17 % to 25 % faster on the spirals and 18 % to
36 % faster on the sphere and mesh-layout runs. Peak memory is much less
sensitive to load.

## Results

"Result" is what each analysis reports, compared between orders on the same
mesh. A difference is **not** an error measure: it says how far the two orders
disagree, not which is right. On the box cavity, which has an exact answer, p=2
is closer; on the faceted sphere p=1 is closer (see the
[eigen cookbook](../../crates/geode-cli/examples/eigen/README.md)).
`geode` itself warned that the order-1 and order-2 answers differ by more than
its tolerance on the three spiral specs, both box cavities and the lossless
sphere.

| Example | p=1 | p=2 | Result, p=1 → p=2 | time s, p1 / p2 | peak GB, p1 / p2 |
|---|---|---|---|---|---|
| `capacitance/coax.json` | pass | rejected (R1) | — | 0.20 / — | 0.01 / — |
| `capacitance/coax_sapphire.json` | pass | rejected (R1) | — | 0.04 / — | 0.01 / — |
| `capacitance/triax.toml` | pass | rejected (R1) | — | 0.04 / — | 0.01 / — |
| `driven/adaptive_mesh_box.json` | pass | rejected (R2) | — | 1.67 / — | 0.05 / — |
| `driven/adaptive_mesh_s_param.json` | pass | rejected (R2) | — | 5.29 / — | 0.34 / — |
| `driven/microstrip_line.json` | pass | not completed | — | 103 / — | 2.84 / — |
| `driven/spiral_inductor.json` | pass | pass | S, 4 freq.: max \|ΔS\| 0.0743; L at 1 GHz 0.848 → 0.916 nH (max 8.7 %); Q max 22.0 % | 6.82 / 139 | 0.29 / 7.99 |
| `driven/spiral_inductor_adaptive.json` | pass | rejected (R3) | — | 30.0 / — | 0.30 / — |
| `driven/spiral_inductor_debye.json` | pass | rejected (R4) | — | 11.9 / — | 0.29 / — |
| `driven/spiral_inductor_dispersive.json` | pass | rejected (R4) | — | 9.23 / — | 0.30 / — |
| `driven/spiral_inductor_drude.json` | pass | rejected (R4) | — | 10.3 / — | 0.29 / — |
| `driven/spiral_inductor_rough.json` | pass | pass | S, 4 freq.: max \|ΔS\| 0.0663; L at 1 GHz 0.869 → 0.937 nH (max 8.1 %); Q max 20.0 % | 8.29 / 142 | 0.29 / 7.88 |
| `driven/spiral_inductor_sigma.json` | pass | pass | S, 4 freq.: max \|ΔS\| 0.0727; L at 1 GHz 0.848 → 0.916 nH (max 8.6 %); Q max 25.2 % | 6.78 / 135 | 0.30 / 8.02 |
| `driven/waveguide_lumped_sheet.json` | pass | pass | S, 3 freq.: max \|ΔS\| 0.0383; ε_eff max 0.69 % | 0.16 / 2.32 | 0.02 / 0.15 |
| `eigen/box_cavity_p1.json` | pass | pass | f, 4 modes: mode 0 16.6786 → 16.7595 GHz; max \|Δf\| 0.93 % | 0.47 / 5.43 | 0.02 / 0.25 |
| `eigen/box_cavity_p2.json` | pass | pass | f, 4 modes: mode 0 16.5388 → 16.7634 GHz; max \|Δf\| 2.67 % | 0.08 / 0.79 | 0.01 / 0.04 |
| `eigen/lossy_sphere_cavity.json` | pass | pass | f, 5 modes: mode 0 4.3675 → 4.3834 GHz; max \|Δf\| 0.39 %; max \|ΔQ\| 4e-12 % | 1.05 / 20.8 | 0.06 / 1.44 |
| `eigen/sphere_cavity.json` | pass | pass | f, 5 modes: mode 0 5.6848 → 5.7131 GHz; max \|Δf\| 0.99 % | 1.04 / 15.5 | 0.04 / 0.81 |
| `eqs/eqs_two_layer.json` | pass | rejected (R5) | — | 0.04 / — | 0.01 / — |
| `extract/slcfet_spiral.json` | pass | rejected (R6) | — | 7.37 / — | 0.31 / — |
| `inductance/coax.json` | pass | rejected (R7) | — | 0.40 / — | 0.03 / — |
| `inductance/triax.toml` | pass | rejected (R7) | — | 0.68 / — | 0.03 / — |
| `mesh/guard_ring.spec.json` | pass | rejected (R1) | — | 0.85 / — | 0.04 / — |
| `mesh/shielded_microstrip.spec.json` | pass | rejected (R7) | — | 1.98 / — | 0.13 / — |
| `mesh/spiral_inductor.spec.json` | pass | pass | S, 1 freq.: max \|ΔS\| 0.017; L at 1 GHz 0.724 → 0.792 nH (max 9.4 %) | 2.68 / 34.6 | 0.22 / 6.95 |
| `sensitivity/capacitance_coax.json` | pass | rejected (R1) | — | 3.57 / — | 0.05 / — |
| `sensitivity/driven_spiral.json` | pass | rejected (R8) | — | 25.3 / — | 0.31 / — |
| `sensitivity/eigen_box_cavity.json` | pass | rejected (R8) | — | 0.06 / — | 0.01 / — |
| `sensitivity/inductance_triax.toml` | pass | rejected (R7) | — | 5.29 / — | 0.03 / — |
| `sensitivity/microstrip_strip_width.json` | pass | rejected (R8) | — | 201 / — | 4.23 / — |

- **R1**: element_order = 2 is not supported: `capacitance` specs have no CLI order-2 path: the electrostatic solve is scalar P1 (the scalar P2 kernels exist in the library but are not wired to the CLI)
- **R2**: element_order = 2 is not supported with `adaptive_mesh`: the adaptive loop's estimator and bisection run at order 1 (Epic #835 x #836); use element_order = 1
- **R3**: element_order = 2 is not supported with `sweep.adaptive`: the order-2 reduced-order sweep is not wired to the CLI; use element_order = 1
- **R4**: element_order = 2 is not supported with `materials[].dispersion`: per-frequency order-2 assembly is not wired to the CLI; use element_order = 1
- **R5**: element_order = 2 is not supported: `eqs` specs have no CLI order-2 path: the EQS solve is scalar P1
- **R6**: element_order = 2 is not supported: `extract` specs are not wired to the order-2 driven sweep yet (Epic #836 Phase 5 follow-up)
- **R7**: element_order = 2 is not supported: `inductance` specs have no CLI order-2 path: the magnetostatic P2 kernels are not wired to the CLI
- **R8**: element_order = 2 is not supported with `sensitivity`: p=2 sensitivities need Epic #836 Phase 4; use element_order = 1

## `geode check` prediction against measurement, p=2

"Ratio" is predicted over measured. All predictions are flagged
`order_of_magnitude` by `geode check`.

| Example (p=2) | interior DOF | `fits_direct_lu` | peak GB, predicted / measured | ratio | wall s, predicted / measured | ratio |
|---|---|---|---|---|---|---|
| `driven/microstrip_line.json` | 318616 | true | 131 / not completed | — | 4715 / not completed | — |
| `driven/spiral_inductor.json` | 73052 | true | 28.2 / 7.99 | 3.53× | 1353 / 139 | 9.74× |
| `driven/spiral_inductor_rough.json` | 73052 | true | 28.2 / 7.88 | 3.59× | 1353 / 142 | 9.54× |
| `driven/spiral_inductor_sigma.json` | 73052 | true | 28.2 / 8.02 | 3.52× | 1353 / 135 | 10.1× |
| `driven/waveguide_lumped_sheet.json` | 4688 | true | 2.05 / 0.15 | 13.9× | 73.5 / 2.32 | 31.7× |
| `eigen/box_cavity_p1.json` | 10270 | true | 2.59 / 0.25 | 10.2× | 15.5 / 5.43 | 2.85× |
| `eigen/box_cavity_p2.json` | 2560 | true | 0.71 / 0.04 | 18.8× | 4.30 / 0.79 | 5.44× |
| `eigen/lossy_sphere_cavity.json` | 19132 | true | 8.73 / 1.44 | 6.04× | 105 / 20.8 | 5.03× |
| `eigen/sphere_cavity.json` | 19132 | true | 4.36 / 0.81 | 5.42× | 26.1 / 15.5 | 1.68× |
| `mesh/spiral_inductor.spec.json` | 67388 | true | 31.7 / 6.95 | 4.56× | 380 / 34.6 | 11.0× |

`microstrip_line` at p=2 was OOM-killed twice:

| memory cap | anon RSS at kill | time to kill |
|---|---|---|
| 40 GiB | 41.9 GB | about 223 s |
| 48 GiB | 51.4 GB | about 312 s |

Its p=2 peak is therefore above 51.4 GB, and the prediction is at most 2.6×
high. It needs a host with more memory to complete.

## Limits of p=2 that are not in the table

- `--outdir` (VTU field export) is rejected with `element_order = 2`. The
  cookbook uses it for `driven` and `eigen` field files, so a p=2 default
  would turn those commands into errors.
- The 20 rejections are stated limits of v0.10.0, not failures.

## Reproduce

Linux with `systemd-run` and GNU `/usr/bin/time`. `--work` is an empty
scratch directory; the committed examples are copied there and not edited.

```sh
python3 -I benchmarks/p2_corpus/run.py --geode /path/to/geode --repo . --work /path/to/work
python3 -I benchmarks/p2_corpus/collect.py /path/to/work/out benchmarks/p2_corpus/results.json
```

The first command runs `microstrip_line` at p=2 too, under the same
`--mem-gb` cap (default 32). [`results.json`](results.json) holds the raw
numbers, including the host load at the start of each run. In it,
`earlier_attempts` is the 40 GiB microstrip run. The two kill sizes above are
from the kernel log, since a killed process leaves no `time` output.
