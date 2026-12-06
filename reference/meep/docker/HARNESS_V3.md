# Matched-antenna harness v3: free-form patch outline (#1427)

`matched_antenna_v3.py` extends harness v2 (`HARNESS_V2.md`) with one input: the
patch outline is read from an E4 dump instead of being a rectangle. v1 and v2
files are unchanged (their SHA-256 hashes are pinned in `meep_v3_verify.py`). This
document covers the loader and its verification. It reports **no Meep run and no
S11 result**; the optimized R2.5/R5 solves, the S11 index and cost-table rows and
the verdict are #1428.

## What the loader does

* **Chart.** For each node of `patch_outline_loop` (indices into the dump's local
  arrays), `s = R atan2(x, z - z_axis)`, `y`, from `base` or `moved`. This is
  v2's mid-surface arc `arc(u)`.
* **Columns.** A v2 substrate column is a patch column iff the outline contains
  its whole chart extent (for a rectangle this is exactly v2's
  `|arc(u)| <= half_width - dx/2`).
* **Rows.** Per column, the lower and upper outline crossings (tightest of the
  scanlines at the column's left edge, centre and right edge) are rounded to
  cell rows, with v2's board-centre offset `yc`. The patch sheet is one
  contiguous span per column; `runs_of` only groups substrate plane indices and is
  unaffected. A scanline that does not cross the outline exactly twice raises.
  On `rbD_L1_copper_38_sm45.json` every vertical scanline crosses twice
  (R2.5: 123 patch columns, rows -39..36; R5: 246 columns, rows -78..73).
* **Metal.** Per-column sheets on plane `k_mid + n/2`; risers at plane steps span
  the rows both neighbouring columns share. Substrate, gap, FR-4, port block,
  source, monitors, stopping test: v2's code, called through `matched_antenna_v2`.
* **Port.** `--port config` is v2's rule (config `probe_w`, `probe_inset`);
  `--port dump` uses the dump's feed (`feed_moved_s_y_mm`, `probe_w_moved_mm`)
  snapped to whole cells (R2.5: 11 rows; R5: 21 rows; the snap error is recorded
  in `layout.outline`). It raises unless the port rows are strictly inside the
  metal rows of the port column.
* **Audit.** `audit_grid3` is v2's audit with every row-dependent check taken on
  each column's own metal rows, plus a per-column metal-extent check of the
  Ex and Ey samples. For every patch column, `audit.patch_ey_rows` records the
  column index, starting row and observed Ey material string.

## Usage (records are written with the v3 hash and the v2 hash)

```
python3 matched_antenna_v3.py --config matched_initial_2g4.json \
    --outline ../../../benchmarks/patch_antenna_conformal/geometry/rbD_L1_copper_38_sm45.json \
    --outline-geometry moved --port dump --resolution 2.5 --audit-only --output audit.json
```

All other options are v2's. Both `matched_antenna_v3.py` and
`matched_antenna_v2.py` must be archived with the records.

## Verification

`python3 benchmarks/fdtd_density_baseline/meep_v3_verify.py` (also with `-O`), no
Meep needed:

1. v1/v2 hashes and the dump hash are pinned.
2. **Initial-geometry parity.** The loader on the dump's `base` outline with v2's
   port rule reproduces the `layout` of the committed `c_bent_R2.5`, `c_bent_R5`
   and `c_flat_R2.5` records key by key (columns, plane indices, rows, port,
   substrate). Meep therefore receives the same conductors and the same audit
   targets as in those runs. This is an equality of the discretized geometry; it
   is not a new Meep solve, so no S11 curve is compared here.
3. Optimized outline: golden layout digests at R2.5 and R5; an independent
   point-in-polygon rasterization of every column; port inside its column;
   voxelized area within 3 % of the outline area.
4. Edge cases raise: slotted (non-contiguous) outline, outline beyond the substrate,
   feed outside the outline, odd gap-cell count, config/dump board mismatch;
   off-lattice vertices snap; a perturbed vertex or moved feed changes the layout.

`python3 benchmarks/fdtd_density_baseline/meep_v3_mutation_test.py`: 18 corruptions
(v1/v2 edits, dump edits, parity-reference edits, and 12 mutations of the loader:
rounding, feed sign and swap, chart frame, scanline rule, contiguity,
substrate, port, odd-gap and board guards) each make the verifier fail.

## Live checks on the Spot batch fleet (#1428)

`antenna_setup3`, `audit_grid3` and the `main` wrapper need Meep 1.34.0, which the #1427
host did not have. They first ran on 2026-12-06 as `repo-script` jobs on the Spot batch
fleet (2am#6381): x86_64, Meep 1.34.0 from conda-forge, records and the job envelope under
`benchmarks/fdtd_density_baseline/meep_runs/v3/` (its README has the commands, the
environment and the spend).

- **The audit stops the harness on the headline dump.** `--audit-only` at R2.5 on
  `rbD_L1_copper_38_sm45.json` (`moved`, `--port dump`) exits 1 with 14 errors, all from the
  per-column Ey metal-extent check; `patch_columns_with_wrong_metal_rows` is 22: the 14
  columns whose Ey count changes, and 8 beside a downward staircase step whose Ey count is
  unchanged (inferred: there the taller left column's FR-4 block reaches `e` past the
  boundary, so Ey on the open face beyond the patch reads FR-4, not the face). The layout
  is the golden R2.5 one, and every other section passes: the lattice conventions, the gap
  under all 123 columns, the 122 interior Ez lines with 16 steps, the port.
- **The check is wrong, not the layout.** A run's sheet spans x from `i0·dx − e` to
  `i1·dx + e`, and Ey is sampled on column boundaries. The Ey samples at `x = i·dx` lie on
  column i's sheet and, when column i−1 is on the same plane, on that column's sheet too, so
  Meep reports the union of the row spans, the usual per-cell rule for a PEC sheet.
  `audit_grid3` expects each column's own rows. The union rule reproduces all 14 strings and
  flags no other column (`meep_v3_verify.py` re-derives this from the record). On the
  rectangle every column shares rows, which is why the static parity above could not see it.
- **Consequence.** The harness raises whenever the audit has errors, so nothing steps on the
  optimized outline until `audit_grid3` is corrected: harness v3 code, out of the scope of
  #1428, filed as #1895.
- **v2 and v3 give the same initial-geometry fields.** The `parity` stage runs the bent
  rectangle through v2 and through v3 (the dump's `base` outline, v2's port rule), 8 ranks
  each: identical layouts, identical DFTs and S11 snapshots, and the v2 run's audit equal to
  the committed Graviton one. The v3 audit flags 4 columns there, the 4 beside a downward
  staircase step, which is the second group of the finding by count. The stage exits 1 only
  because its own comparison requires the audit to flag nothing.
- **Not yet run live.** Any step timing, and the audit at R5, which needs a host with at
  least 256 GiB.

### What the fleet can host

Read on 2026-12-06 from 2am's `batch-fleet.env` and its IAM document, with zero-spend
`run-instances --dry-run` probes and one `repo-script` submit per profile:

| | `heavy` | `heavylong` |
|---|---|---|
| Rows | `m7i.4xlarge`, `m6i.4xlarge` (8 cores), `c7i.8xlarge` (16 cores) | `r7i.4xlarge`, `r6i.4xlarge`, `r5.4xlarge` (8 cores) |
| Memory, job cap | 64 GiB, 7,200 s | 128 GiB, 28,800 s |
| Launch from a fleet worker | yes | no: `UnauthorizedOperation`; the 2am#9157 grant is not applied to the worker role |
| Graviton | no (2am#7055) | no (2am#7055) |

The production solves of v2 took 6,903 s (R2.5, 19.1 GiB) and 52,858 s (R5, 134.2 GiB) on
32 Graviton4 cores, and the harness preflight puts R5 at 215 GiB. No profile can run R5, and
R2.5 does not fit `heavy` reliably: about 6,900 s against a 7,200 s cap, and twice that on
the 8-core rows. The optimized-geometry R2.5/R5 solves, their S11 index rows, the cost rows
and the verdict remain open in #1428; which host they run on is an operator ruling.
