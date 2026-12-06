# Harness-v3 records: the first live checks on the Spot batch fleet (#1428)

`matched_antenna_v3.py` (`reference/meep/docker/HARNESS_V3.md`) loads a free-form patch
outline from an E4 dump. Its Meep side had never run before this record: the #1427
verification is static. These are the live checks `HARNESS_V3.md` asks of #1428 before any
production solve. They are **not** the optimized-geometry R2.5/R5 solves: the audit stops the
harness before its first step, so no S11 curve of the optimized board exists yet.

Verify with the standard library; the checks stay active under `python -O`:

```sh
python3 benchmarks/fdtd_density_baseline/meep_v3_verify.py
python3 -O benchmarks/fdtd_density_baseline/meep_v3_verify.py
python3 benchmarks/fdtd_density_baseline/meep_v3_mutation_test.py   # every corruption must fail
```

## What ran

One `repo-script` group on the Spot batch fleet (2am#6381), image profile `heavy`, tree
`e0aa72e6`, launched 2026-12-06T09:26Z: `rs-20261206T092606Z-e0aa72e6`, two shards.

| Shard | Stage | Instance | Outcome |
|---|---|---|---|
| `s00` | `audit`: optimized outline, bent, R2.5, `--audit-only`, 16 ranks | Spot `m7i.4xlarge` (8 cores, 64 GiB), `us-east-1d` | exit 1 after 28 s: the grid audit failed, no step taken |
| `s01` | `parity`: v2 and v3 on the initial geometry, 8 ranks each, side by side | Spot `m7i.4xlarge`, `us-east-1b` | not part of this record (see below) |

Both ran from `ami-08688417b66e0c74d`. `run_v3_fleet.sh` is the job script and
`sources/run_v3_fleet.e0aa72e6.sh` the copy these jobs ran. The committed script differs
from it in two later fixes: it exports the package list in `@EXPLICIT` form, and it reports
vCPUs without the `OMP_NUM_THREADS` override (the job log of the audit says "1 vCPU" for
that reason; the shard's `harness.log` shows the instance's 16). `fleet/` holds the audit
shard's envelope: `run.json`, `status.json`, `harness.log` and the raw package export. The
command that reproduces either stage is in the script's header.

Environment. The audit job installed Meep 1.34.0 from conda-forge for linux-64 by solving
`env-spec.txt`, the direct pins of the aarch64 production lock of v2, and exported the
package list. `conda-explicit.txt` is that export with the `@EXPLICIT` header in place of
micromamba's own title line, which `create --file` would try to solve as a spec: 127
packages, `pymeep-1.34.0-mpi_mpich_py311h19cc00f_1`, MPICH 4.3.2, HDF5 1.14.6, numpy 2.4.6,
Python 3.11.17. Against the v2 production image it differs by architecture and by the
pymeep build string (`h19cc00f` for linux-64, `h66c3e7a` for linux-aarch64); the version,
the build number, Python and MPI are the same. Installing from the committed file is the
script's replay path; no job has exercised it yet.

## Result

**The audit stops the harness on the headline dump, and the check that fails is itself
wrong.**

`audit_opt_bent_R2.5.json`: `rbD_L1_copper_38_sm45.json`, `moved` outline, port from the
dump, bent, R2.5, 16 ranks. The layout Meep audited is the golden R2.5 one (123 patch
columns). The audit reports 14 errors, all of one kind, `patch Ey rows of column i: …`,
and `patch_columns_with_wrong_metal_rows: 22`. Every other section passes: the six
lattice-convention probes, the gap under all 123 patch columns, the 122 interior Ez lines
with 16 staircase steps, and the port (11 rows, 50.0 Ω).

- **The 22 flagged columns are two groups.** 14 change their Ey count and are the strings
  reported. The other 8 do not change their count, so the harness lists no string for them:
  they are the columns just right of a downward staircase step, where the taller left
  column's FR-4 block reaches `e` past the boundary and Ey on the open face beyond the
  patch reads FR-4, not the face. That second group is inferred from the box extents; the
  record holds only its count.
- **Cause of the 14.** A run's sheet spans x from `i0·dx − e` to `i1·dx + e`, and Ey is sampled on
  the column boundaries. The Ey samples at `x = i·dx` therefore lie on column i's sheet
  and, when column i−1 is on the same plane, on that column's sheet too, so Meep reports
  the union of the two row spans, the usual per-cell rule for a PEC sheet. v2's rectangle
  has it as well, where all columns share rows. `audit_grid3` expects each
  column's Ey samples to show only its own rows.
- **Complete.** The rule reproduces all 14 reported strings exactly, flags no other column,
  and with the 8 step columns accounts for the harness's count of 22. `meep_v3_verify.py`
  repeats this from the record. The layout is not at fault.
- **Consequence.** The harness raises whenever the audit has errors, so on the optimized
  outline nothing steps: not a timing probe, not a production solve. The fix is harness v3
  code, which #1428 rules out of scope; it is filed as #1895.

The `audit` stage stops at this failure, before its second audit (the `base` outline) and
its step-timing probes, so neither ran.

## The parity pair is not in this record

Shard `s01` runs the initial geometry through v2 and through v3 (the dump's `base` outline,
v2's port rule), 8 ranks each, and compares the two records. Two 8-rank solves share one
8-core instance there, which is slower than estimated: the submitting process stopped
waiting at 45 min (its `--wait 2700`), and the shard was still executing at 10:22Z, 55 min
after launch, when this record was cut. Its outputs are on the job bucket until the batch
lifecycle removes them (30 days) and are collected with:

```sh
2am/infra/aws/repo-script-submit.py --collect rs-20261206T092606Z-e0aa72e6 --out <dir>
```

Until those records are committed and verified, the v3 sheet builder is checked live only by
the audit above. No claim about v2/v3 field parity on the fleet host is made here.

## What this does not establish

- No S11 curve and no timing of the optimized board.
- No timing anywhere, and no live check of the `base` outline through v3.
- That the fleet can host the production solves. It cannot: from a fleet worker only the
  `heavy` profile launches (64 GiB, 2 h cap), R5 needs 134 GiB and 52,858 s on 32 Graviton4
  cores, and the fleet has no Graviton. `HARNESS_V3.md` has the numbers.

## Spend

Two Spot `m7i.4xlarge` jobs: 28 s for the audit shard, and up to 6,600 s (the job cap) for
the parity shard, which was still running when this record was cut. At the on-demand table rate of `scripts/aws/geode-worker.sh`, $0.768/h,
that is at most $1.50, which bounds the Spot bill; the fleet ledger's per-job figures are
not readable from this repository. The #1088 cap is $250.
