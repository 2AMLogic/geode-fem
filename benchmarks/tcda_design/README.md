# Design A adjoint min-max run (issue #1579)

Epic #1252 Phase 4c, child 2 of #1537: the MMA epigraph min-max design run of
the Design A element on the recorded Phase-4 grid, and **the Phase-4
kill-criterion verdict**.

Start point: the hand-designed baseline of #1536
([`../tcda_baseline/`](../tcda_baseline/)). Driver and adjoint: #1578
(`crates/geode-core/tests/common/tcda_design.rs`). Manufacturability rows:
#1535.

## Verdict: **pass**

| quantity | value |
|---|---|
| baseline worst case (#1536) | **-3.50 dB** |
| this run's worst case | **-6.27 dB** |
| improvement | **2.77 dB** |
| kill floor (1 dB better than baseline) | -4.50 dB |
| epic #1252 target | -10.00 dB |
| distance still to go | 3.73 dB |

The kill criterion of #1537 is "improvement over -3.50 dB of less than 1 dB
-> drop the design-result headline". The run improves the worst case by
**2.77 dB**, so the criterion is **not** triggered: the adjoint min-max
method moves this element, and the Phase-4 design-result headline stands.
It does **not** reach the epic's -10 dB, which is a further 3.73 dB away and
is not claimed here.

The worst case moves from 60 deg / H plane / band **top** (baseline) to
60 deg / H plane / band **bottom** (`omega/pi = 0.90`): the optimizer
flattened the band-top edge and the band-bottom edge became binding. Both
E- and H-plane worst cases land within 0.04 dB of each other (-6.31 / -6.27),
i.e. the design is close to equi-ripple across the two planes, which is what
a converged min-max looks like.

## What was run

| | |
|---|---|
| design variables | 52 = `4 * n_edge`, `n_edge = 13` (the 50-200 of #1579) |
| parameterization | **outline only**: spline displacements of the copper outline, millimetres, box `+/- 1 mm` |
| superstrate | **fixed** at the baseline `eps_r = 2.0` (`layers = []`) |
| grid | `ScanGrid::phase4(PI, 0.2, 5)` - 50 points, the recorded #1536 grid |
| feed / reference | the #1536 lumped delta-gap feed, `z_ref = 0.15` |
| footprint | unchanged - same pitch, same stack heights |
| mesh | 10080 tets, 2160 nodes (the #1536 baseline mesh, scaled by `MM_PER_UNIT`) |

Because the superstrate is fixed, `theta0` **is** the recorded baseline: the
run starts at exactly -3.50 dB (the record's `[run].initial_worst_db`, which
reproduced the #1536 number to the printed digit) and every decibel below
that is outline shaping at equal footprint. Tuning `eps_r` or banding the
slab was ruled out of scope by #1579 - see
[`../tcda_baseline/README.md`](../tcda_baseline/README.md) on why the
baseline stack is not a `STANDARD_STACK` laminate.

## Cost, and the budget that was fixed before the run

The example always times one forward pass and one adjoint pass **first** and
prints the projection, so the iteration budget is a stated number rather than
a guess:

| | measured on this host |
|---|---|
| one 50-point forward pass | 227.0 s |
| one adjoint pass (one point) | 5.05 s |
| projected per MMA iteration (50 adjoints) | 479.6 s |
| budget fixed from that | 30 iterations, **5400 s** wall clock |
| actual | **16 iterations, 5639.1 s** (1.57 h) |
| evaluations | 42, of which **25 failed** |
| adjoint passes (`ConstrainedEpigraph::n_gradients()`) | 372 |
| active margin | 0.15 |

`Epigraph::with_active_margin(0.15)` is why 16 iterations cost 372 adjoint
passes rather than 800: only the points within 0.15 (in `|Gamma|^2`) of the
current worst get a gradient. It is a **trade**, not a free saving - a
skipped point is linearized as constant for that iteration - and it is
recorded in `[cost].active_margin` because the result is conditional on it.
The pass-through that exposes it on `ConstrainedEpigraph` is the one driver
change #1579 allowed.

**Stop reason: the wall-clock budget, not convergence.** The optimizer status
was still `Running` at 16 iterations. This is the budget-limited outcome
#1579's AC 2 explicitly accepts, not a failure - but it means -6.27 dB is a
lower bound on what this parameterization can do, not its optimum.

### The recorded design is iteration 13, not iteration 16

MMA is not monotone: it re-expands its asymptotes after a run of small steps.
Iteration 13 reached -6.27 dB, iteration 14 stepped back to -5.30 dB, and the
budget expired at iteration 16 (-5.59 dB). The record therefore keeps the
**best feasible iterate** - lowest true worst case among the iterates whose
#1535 rows are feasible - and names it in `[run].best_iteration`. The full
`t` history is in `[history]` and the true per-iteration worst case is in
`run.log`, so the choice is auditable rather than implicit.

## Acceptance checks at the final design

| check (#1579 AC 2) | result |
|---|---|
| passivity, `\|Gamma\| <= 1 + 1e-6` at all 50 points | **true** |
| no tet inverted (`min_tet_volume_ratio > 0`) | **true**, ratio = 2.8e-5 |
| #1535 manufacturability (`ElementConstraints::is_violated()`) | **false** - feasible, 0.134 mm of margin |

### Caveat: the mesh is valid but one tet is nearly degenerate

`min_tet_volume_ratio = 2.8e-5` is positive, so no element inverted and the
solve is well defined - but the guard's own documentation reads `-> 0+` as
"a tet is nearly degenerate (discretization quality degrading)". One tet of
the morphed mesh has about 1/36000 of its original signed volume.

This does not invalidate the run (the mesh is a valid discretization, every
point is passive, and the pin re-solves the recorded numbers to 0.01 dB), but
**-6.27 dB carries a discretization-quality caveat that this run cannot
settle on its own.** It is exactly the thing #1581 (p=2 and a Palace
cross-check) exists to check, and a future run of this example should
consider a mesh-quality row in the constraint set rather than relying on the
inversion honesty clause alone.

The 25 failed evaluations are the same story seen from the line search: MMA
proposed 42 trial designs and 25 returned an `EvalError` and were rejected.
The driver's realistic failure mode at a trial step is the inverted-morph
honesty clause in `TcdaDesign::morph`, but the run did not log the error
strings, so that attribution is **inferred, not measured**.

## Files

| file | what it is |
|---|---|
| `results.toml` | the machine-written record: design vector, per-point tables, cost, verdict, iteration history |
| `run.log` | the run's own stdout - the cost probe, and the true worst case at every iteration |

`[run].final_theta_mm` is the design vector in the parameterization's own
order (right, left, top, bottom edges, 13 coefficients each), millimetres.
`table_e_plane_db` / `table_h_plane_db` are rows `omega/pi = 0.9 .. 1.1` by
columns `theta = 0,15,30,45,60`, the same layout as
[`../tcda_baseline/results.toml`](../tcda_baseline/results.toml).

### One hand edit, disclosed

`results.toml` is written by the example, with one exception. The example
emitted the `[history]` column that holds `10*log10(t)` under the name
`worst_db`, which is wrong: `t` is the epigraph **bound**, not the achieved
worst case, and the two differ by 2.2 dB at iteration 14 (bound -3.10 dB,
true worst -5.30 dB). The column was renamed to **`t_db`** in the committed
file and in the example, so a regeneration matches. **No value changed** -
every row still satisfies `t_db = 10*log10(t)` from the `t` in that same row,
and the true per-iteration worst case is in `run.log`.

## Reproduce

The regression pin - three of the fifty points, including the recorded worst
one, re-solved against the committed tables within `TOL_DB = 0.05` - runs in
release CI and takes about 20 s:

```sh
cargo test --release -j2 -p geode-core --test tcda_design -- --nocapture \
    the_recorded_design_run_reproduces_its_worst_case
```

The full run is **hours long**. It is an `example`, not a test, precisely so
that no `cargo test` invocation - not even `--include-ignored` - can reach
it:

```sh
# cost probe only (about 4 minutes)
TCDA_DESIGN_TIMING_ONLY=1 cargo run --release -j2 -p geode-core --example tcda_design_run

# the recorded run
TCDA_DESIGN_MAX_ITER=30 TCDA_DESIGN_BUDGET_S=5400 TCDA_DESIGN_ACTIVE_MARGIN=0.15 \
    cargo run --release -j2 -p geode-core --example tcda_design_run
```

Knobs (`TCDA_DESIGN_N_EDGE`, `_MAX_ITER`, `_BUDGET_S`, `_ACTIVE_MARGIN`,
`_BOUND_MM`, `_TIMING_ONLY`, `_DIR`) are documented in the example's module
docs. Timings and the wall-clock stop are host-dependent; the design vector
and the dB tables are not.

## What this does and does not establish

**Does**: on this feed model, this grid and this mesh, the #1578 adjoint plus
MMA improves the Design A worst-case active reflection by 2.77 dB from the
#1536 baseline in 16 budget-limited iterations, at equal footprint, with a
manufacturable outline - so the Phase-4 kill criterion passes.

**Does not**: reach -10 dB (3.73 dB short); converge (the budget stopped it);
establish the result independently of the lumped-feed model the baseline and
this run share (the FEM-vs-oracle mismatch noted in
[`../tcda_baseline/README.md`](../tcda_baseline/README.md) applies to both
ends equally, which is why the comparison is meaningful but the absolute
number is model-bound); or settle the near-degenerate-tet caveat above.
Comparison against CMA-ES is #1580; p=2 and the Palace cross-check are #1581.

---

# The MMA-vs-CMA-ES comparison (issue #1580)

Epic #1252 Phase 4c child 3 of #1537: the epic's Phase-4 ask — "solves to
target" of the adjoint run compared with CMA-ES at three parameter counts,
reusing the paper-1 harness. The paper-1 harness
([`../patch_antenna_conformal/scripts/cma_loop.py`](../patch_antenna_conformal/scripts/cma_loop.py))
is **reused, not forked**: it gained `--rank-ref` (the guard's ranking
reference), `--bound` (a design box passed to pycma) and `--problem tcda`
(the record/protocol flavor). With none of the three flags its invocation —
including the two committed paper-1 `[meta].command` strings pinned in
`benchmark_provenance.rs` — is reproduced byte-for-byte (verified against a
protocol stub; the two pins match exactly).

## Setup, fixed before any comparison run

| | |
|---|---|
| eval server | `examples/tcda_design_cma.rs` (new): the #1130 JSON-lines protocol answered from the #1578 driver; feasibility server-side (no inverted tet + sampled #1535 manufacturability rows), objective `max_k |Gamma_active|^2`, solves = one factorization per grid point |
| grid | **the reduced 18-point grid** `ScanGrid::reduced_comparison(PI)`: `omega/pi` in {0.9, 1.0, 1.1} x `theta` in {0, 30, 60} deg x `phi` in {0, 90} deg, both methods. The full 50-point grid costs ~200 s per evaluation (measured; 4.5-5.7 s per point), so ~43 100 s ≈ 12 h per cell at paper 1's 190-evaluation budget — not affordable x6 cells; and #1579's own 5400 s wall clock buys only ~23-27 evaluations, which is not a meaningful CMA-ES run |
| grid validity | #1579's committed `final_theta_mm` re-evaluated on the reduced grid (one evaluation): **-6.274 dB** vs the recorded full-grid **-6.27 dB** (delta -0.004 dB, tolerance stated in advance 0.1 dB — pass). Both recorded binding points (theta = 60 deg, phi = 90 deg at `omega/pi` = 1.1 baseline and 0.9 optimized) are retained by construction |
| start | `theta0 = 0` for both methods — the recorded baseline (-3.50 dB), which is also the #1579 adjoint's start |
| box | **+/-1 mm** (`bound_mm = 1`), enforced **by pycma** (`cma_loop.py --bound 1.0`, recorded in each record's `[gradient_free]` as `bounds_enforced_by = "pycma"`); the adjoint enforces the same box through MMA's bounds, as #1579 did. (Stated choice: bounds in the optimizer, so both methods see the same box rather than the server rejecting out-of-box designs.) |
| sigma0 | **0.3 mm** — re-chosen for the +/-1 mm box (30 % of its half-width, so the initial sample cloud spans roughly the box), not inherited from paper 1's 1.5 mm, which is wider than the whole box |
| infeasible ranking | `--rank-ref 0`: an inverted mesh (ratio <= 0) ranks last; a manufacturability violation ranks between feasible designs and inverted meshes. An infeasible design costs an evaluation index, no solve |
| target | the **-4.50 dB** kill floor (#1579's verdict: baseline -3.50 -> best feasible -6.27; `kill_criterion = "pass"`; the epic's -10 dB was not reached, so the gate is the target) |
| parameter counts | `n_params` = **52 / 100 / 200** (`TCDA_DESIGN_N_EDGE` = 13 / 25 / 50; `n_params = 4*n_edge`, `layers = []`). pycma's default populations: 15 / 17 / 19 |
| seed | 11, all CMA-ES cells (paper 1's seed) |
| **budget** | **1080 solves per method at each parameter count, stated here before the runs** — solves are the epic's currency (one per grid point and factorization, the `cma_loop.py` rule). For CMA-ES that is exactly 60 reduced-grid evaluations (the `--budget` unit), i.e. about 4 / 3.5 / 3.2 generations; for the adjoint it is a cap the method is expected to finish well inside. A CMA-ES row that ends at the budget without the target is a complete result (its best value is reported), not a failure |

Measured before the runs (one `TCDA_DESIGN_TIMING_ONLY=1` probe, then each
run's own probe): one 18-point forward pass 102-200 s, one adjoint pass
5.7-11.2 s, depending on host load (this box was heavily shared during the
campaign; the runs are sequentially consistent regardless, since solves and
evaluations are counted, not wall clock).

## The comparison

Adjoint rows run the same reduced grid through `examples/tcda_design_run.rs`
with `TCDA_DESIGN_GRID=reduced` (same start, box, constraints and active
margin 0.15 as #1579); records in
[`adjoint_n52/`](adjoint_n52/results.toml),
[`adjoint_n100/`](adjoint_n100/results.toml),
[`adjoint_n200/`](adjoint_n200/results.toml). CMA-ES rows run
`cma_loop.py --problem tcda` against the eval server; records
[`cmaes_n52.toml`](cmaes_n52.toml), [`cmaes_n100.toml`](cmaes_n100.toml),
[`cmaes_n200.toml`](cmaes_n200.toml).

| method | n_params | solves to target (-4.50 dB) | best feasible (dB) | evals (fwd) | total solves spent |
|---|---|---|---|---|---|
| adjoint (MMA) | 52 | **36 + adjoints <= 80** (iteration 1, `n_evals = 2`) | -6.23 (within the 4-iteration window) | 5 | 5x18 + 44 = 134 |
| adjoint (MMA) | 100 | **36 + adjoints <= 80** (iteration 1) | -6.24 | 5 | 134 |
| adjoint (MMA) | 200 | **36 + adjoints <= 80** (iteration 1) | -6.23 | 5 | 134 |
| CMA-ES | 52 | 972 (eval 54, generation 3) | -4.93 | 60 (59 feasible) | 1098 |
| CMA-ES | 100 | 810 (eval 51, generation 2) | -4.71 | 60 (51 feasible) | 954 |
| CMA-ES | 200 | **not reached within budget** | -4.29 | 60 (55 feasible) | 1026 |

("36 + adjoints <= 80": the target is crossed at the first MMA update, two
forward passes = 36 grid solves; the exact adjoint-pass count per iteration
is not in the record, and the whole-run bound — 44 adjoint passes for 4
iterations — caps the crossing at <= 80 of the 1080 budget. The same
trajectory reproduces the recorded n = 52 full-grid history to 8 decimals at
the crossing iterations (`t = 0.31399185` at iteration 1 in both), so the
reduced-grid adjoint row is the recorded method, not a re-tuned one. Each
CMA-ES cell spent its 60 evaluation indices, of which only the feasible ones
cost solves (one factorization per grid point, the `cma_loop.py` rule), plus
the `theta0` evaluation and the verification sweep the paper-1 harness adds
outside the optimizer — so the in-optimizer spend (1080 / 936 / 1008) sits
at or under the 1080 the all-feasible budget would cost, while the totals
including that 18-solve verification sweep are 1098 / 954 / 1026, and the
"solves to target" counts are the record's `solves_so_far` at the crossing
evaluation, `theta0` included.)

## What this does and does not establish

**Does**: the paper-1 harness answers the epic's Phase-4 comparison ask on
this grid, mesh and feed model: the adjoint reaches the -4.50 dB gate
within its first update (<= 80 of 1080 solves) at all three parameter counts,
while CMA-ES reaches it at n = 52 (972 solves, ~12x the adjoint's <= 80
worst-case count) and n = 100 (810 solves), but **not at n = 200**, ending at -4.29 dB
after its full 1080-solve budget — the expected drift of a full-covariance
CMA-ES whose population grows only logarithmically (19 at n = 200) while the
search space doubles. The reduced grid is validated against the
recorded full-grid design to -0.004 dB, and the n = 52 adjoint trajectory
matches the recorded run's crossing iterations exactly. The n = 200 row is
reported as not reaching the target with its best value (criterion 4's
complete-result rule), and the verification sweep of every CMA-ES record
reproduces the optimizer's best to the last digit (`verify_worst_gamma_db` =
`worst_gamma_db_final` in all three).

**Does not**: claim CMA-ES cannot reach the gate with more budget (a
budget-limited row is a complete result, not a proof of impossibility);
reach the epic's -10 dB by either method; or establish anything about
p = 2 re-centring or a Palace cross-check (#1581).

---

# Design A at p=2: the forward re-solve (issue #1581)

Epic #1252 Phase 4c child 4 of #1537: the #1579 design re-solved at element
order 2 on its own grid. One forward sweep, nothing re-optimized - the
question is what the recorded design *reads* at p=2, and how far that is from
the p=1 number above. The Palace half of #1581 did not run; see
[below](#palace-cross-check-not-run).

## Verdict: **the design misses the -4.50 dB floor at p=2**

| quantity | p=1 (#1579, `results.toml`) | p=2 (`results_p2.toml`) |
|---|---|---|
| worst case | **-6.27 dB** | **-3.86 dB** |
| where | `omega/pi = 0.90`, 60 deg, H plane (band bottom) | `omega/pi = 1.10`, 60 deg, E plane (band top) |
| E-plane / H-plane worst | -6.31 / -6.27 dB | -3.86 / -8.29 dB |
| -4.50 dB floor | passes by 1.77 dB | **misses by 0.64 dB** |
| epic #1252 target (-10.00 dB) | 3.73 dB away | 6.14 dB away |

- Worst-case shift, p=1 to p=2: **+2.41 dB**, and the worst point **moved**.
- Largest per-point change: **19.92 dB**, at `omega/pi = 1.10`, 45 deg, E plane.
- Passivity holds at every point: max `|Gamma| = 0.6414`.
- 10 of the 50 points are worse at p=2 - exactly the E-plane columns
  `theta = 45` and `theta = 60` deg. All 25 H-plane points improve.

So **-6.27 dB is a p=1 number.** At p=2 the same outline reads -3.86 dB: 2.41
dB worse, and 0.64 dB on the wrong side of the floor. As #1581's acceptance
criterion 2 asks, the miss is recorded here and the re-centre is filed
separately under #1537: **#1928**.

One limit on reading the verdict: the floor is a p=1 floor. It was set 1 dB
below the -3.50 dB the *baseline* reads at p=1, and the baseline was not
re-solved at p=2 (another 50-point sweep). The miss against the recorded
-4.50 dB is exact; a like-for-like p=2 margin would need the baseline at p=2
too, which is left to #1928.

## The two planes

Cells are `p=1 / p=2 / change` in dB. Rows are `omega/pi = 0.9 .. 1.1`,
columns `theta = 0, 15, 30, 45, 60` deg, as in the records' own tables.

E plane (`phi = 0` deg):

| `omega/pi` | 0 | 15 | 30 | 45 | 60 |
|---|---|---|---|---|---|
| 0.90 | -7.79 / -9.16 / -1.37 | -8.17 / -9.66 / -1.49 | -9.90 / -11.87 / -1.97 | -16.94 / -16.17 / +0.77 | -6.32 / -4.82 / +1.50 |
| 0.95 | -8.74 / -10.95 / -2.21 | -9.12 / -11.53 / -2.41 | -10.93 / -14.22 / -3.29 | -19.90 / -18.31 / +1.59 | -7.04 / -5.07 / +1.97 |
| 1.00 | -9.97 / -13.23 / -3.26 | -10.34 / -13.89 / -3.55 | -12.27 / -17.05 / -4.78 | -24.18 / -17.27 / +6.91 | -7.26 / -4.88 / +2.38 |
| 1.05 | -11.59 / -15.62 / -4.03 | -11.96 / -16.23 / -4.27 | -14.10 / -18.74 / -4.64 | -33.67 / -14.60 / +19.07 | -6.99 / -4.43 / +2.56 |
| 1.10 | -13.79 / -16.34 / -2.55 | -14.16 / -16.54 / -2.38 | -16.68 / -16.76 / -0.08 | -31.96 / -12.04 / +19.92 | -6.31 / -3.86 / +2.45 |

H plane (`phi = 90` deg):

| `omega/pi` | 0 | 15 | 30 | 45 | 60 |
|---|---|---|---|---|---|
| 0.90 | -7.79 / -9.16 / -1.37 | -7.99 / -9.50 / -1.51 | -8.37 / -10.35 / -1.98 | -8.10 / -10.68 / -2.58 | -6.27 / -8.53 / -2.26 |
| 0.95 | -8.74 / -10.95 / -2.21 | -9.02 / -11.48 / -2.46 | -9.54 / -12.86 / -3.32 | -9.20 / -13.38 / -4.18 | -6.96 / -10.09 / -3.13 |
| 1.00 | -9.97 / -13.23 / -3.26 | -10.39 / -14.13 / -3.74 | -11.23 / -16.95 / -5.72 | -10.81 / -18.60 / -7.79 | -8.00 / -12.64 / -4.64 |
| 1.05 | -11.59 / -15.62 / -4.03 | -12.27 / -17.09 / -4.82 | -13.76 / -23.63 / -9.87 | -12.98 / -26.14 / -13.16 | -9.13 / -14.24 / -5.11 |
| 1.10 | -13.79 / -16.34 / -2.55 | -15.01 / -17.52 / -2.51 | -17.79 / -19.43 / -1.64 | -13.95 / -14.79 / -0.84 | -7.63 / -8.29 / -0.66 |

## Reading

The p=1 run ended close to balanced across the two planes (-6.31 / -6.27 dB),
which the section above reads as a converged min-max. That balance belongs to
the p=1 space. At p=2 the E-plane `theta = 60` deg edge is 1.5 to 2.6 dB
worse at every frequency and holds the five worst points of the grid (-3.86,
-4.43, -4.82, -4.88 and -5.07 dB). The H plane moves the other way, by 0.7 to
13.2 dB per point, and its worst case goes from -6.27 to -8.29 dB.

The largest changes are the two E-plane nulls at `theta = 45` deg near the
band top: -33.67 and -31.96 dB at p=1, -14.60 and -12.04 dB at p=2. A null
that deep on the p=1 mesh, moving 19 dB when the order goes up by one, is more
likely a feature of the discretization than of the outline - but two orders
are not a convergence study, and this record cannot say which reading is
right. It can say the two disagree by 2.41 dB in the headline, which is the
question #1581 asked.

## Cost

| | p=2 | p=1 |
|---|---|---|
| H(curl) DOFs before the periodic constraint | 68334 | 13123 |
| one 50-point forward pass | **7279.1 s** (2.02 h) | 216.6 s |
| per point | 124.5 - 203.3 s (mean 145.5) | 4 - 5 s |
| peak memory, one p=2 solve | 24.7 GB | |

The sweep is **resumable**: each `Gamma_active` is appended to
`results_p2.points.toml` as soon as it is solved, and a restart reuses them
and solves only the rest. At minutes per factorization the 50-point sweep
outlasts a session, and without the journal the next attempt would start over.

### The p=1 record still reproduces

`TCDA_DESIGN_ORDER=1` is the same forward path the p=2 sweep took. Run on
`results.toml` it reproduces that record: worst -6.27 dB at the same point,
largest per-point change 0.02 dB (`omega/pi = 1.05`, 45 deg, E plane). That
was a scratch run and nothing of it is committed. When repeating it, point
`TCDA_DESIGN_DIR` away from this directory: the p=1 files it writes would be
unclassified benchmark TOMLs and fail `benchmark_provenance`.

## Palace cross-check: not run

#1581's third criterion, a live Palace run on this cell at broadside and at
the p=2 worst point, did not run: no host available to the Builder holds
Palace at the vendored pin. Checked on the dispatch worker on 2026-12-06:
`palace` is not on `PATH`, neither `palace:cpu` nor `palace:cuda` (the images
`reference/palace/docker/` builds at the pin) is present, the prebuilt-image
probe (`docker manifest inspect ghcr.io/awslabs/palace/palace` at `:latest`
and `:v0.17.0`) returned `denied` and would not be the pin anyway, and the
worker's disk had under 1.2 GB free for a from-source build. Named and filed
as **#1929**; #1581 is
parked on it, and **no Palace number is reported here**. The run recipe is
`docs/research/2026-11-14-palace-floquet-crosscheck.md` (#1629): one Palace
invocation per `(theta, phi)`, each sweeping the five frequencies, feed
reflection read from `port-S.csv` with `R = 0.15` against the `Gamma_active`
of `results_p2.points.toml`.

## Files

| file | what it is |
|---|---|
| `results_p2.toml` | the machine-written record: the same design vector, both plane tables, `[shift]` against `results.toml`, `[gate]`, cost |
| `results_p2.points.toml` | the per-point journal: all 50 `Gamma_active` values with their grid coordinates and solve times |
| `run_p2.log` | the run's own stdout, one line per solved point |

`results_p2.toml` and the journal are the run's own output and neither was
edited. `[meta].generated_at_commit` is `fe0da888`, the HEAD of the worktree
the run was made in; the forward mode itself was still uncommitted there and
is this change. The journal's numbers are the record's: every table cell is
`20*log10|Gamma|` of its journal point, to the cell's two decimals.

## Reproduce

Both re-solves below write into a **fresh, empty run directory**, never into
this one. `TCDA_DESIGN_DIR` defaults to `benchmarks/tcda_design`, which holds
the committed journal: run there, the p=2 command reads all 50 points from
it, solves nothing, and overwrites the committed `results_p2.toml` with the
current commit and the elapsed time of that replay. An empty directory makes
the sweep solve every point and leaves the committed files untouched.
`mktemp -d` creates one outside the repository, where the TOMLs the sweeps
write are not seen by `benchmark_provenance`, and the `echo` prints its path:

```sh
# once, in the shell that runs the sweeps: an empty run directory
RUN_DIR=$(mktemp -d)
echo "$RUN_DIR"

# the p=2 forward re-solve: hours (50 factorizations); starts "journal: 0 of 50 points already solved"
TCDA_DESIGN_FORWARD_FROM=benchmarks/tcda_design/results.toml TCDA_DESIGN_ORDER=2 \
    TCDA_DESIGN_DIR="$RUN_DIR" \
    cargo run --release -j2 -p geode-core --example tcda_design_run
```

Keep the printed path. Each solved point is appended to
`$RUN_DIR/results_p2.points.toml` as soon as it is solved, and a rerun with
that directory counts them (`journal: N of 50 points already solved`) and
solves only the rest. The directory must exist before the run, which
`mktemp -d` sees to: the driver opens the journal there before the first
solve and creates the directory itself only when it writes the record. Pass
the same `TCDA_DESIGN_FORWARD_FROM` string as the first run; a journal written
for another source record is refused.

```sh
# after an interruption, in a new shell: the path printed above, then the same command
RUN_DIR=/tmp/tmp.XXXXXXXXXX
TCDA_DESIGN_FORWARD_FROM=benchmarks/tcda_design/results.toml TCDA_DESIGN_ORDER=2 \
    TCDA_DESIGN_DIR="$RUN_DIR" \
    cargo run --release -j2 -p geode-core --example tcda_design_run

# the p=1 check above, about 4 minutes: the same directory holds it, its files carry the order
TCDA_DESIGN_FORWARD_FROM=benchmarks/tcda_design/results.toml TCDA_DESIGN_ORDER=1 \
    TCDA_DESIGN_DIR="$RUN_DIR" \
    cargo run --release -j2 -p geode-core --example tcda_design_run
```

## What CI checks

Section 6 of `crates/geode-core/tests/tcda_design.rs` reads the two p=2 files
without a solve:

- the benchmark cell follows the element order through the mask, the feed
  edge's Whitney DOF and the assembly (`build_parts` stays p=1);
- the journal is a sweep of the p=1 record's design on the p=1 record's grid,
  each point once, passive at every point;
- the record's tables, headline, `[shift]` and `[gate]` follow from the
  journal and the p=1 record;
- the headline is restated as literals (-3.86 dB, +2.41 dB, floor missed), so
  a re-solve that moves it fails a test instead of only rewriting the record.

The solve pin is `#[ignore]`d, one p=2 factorization being about 130 s and
25 GB of RAM at peak (24.7 GB maximum resident set size with 4 threads,
measured on the dispatch worker). Run once by hand on the merged tree it
printed `p=2: ω/π=1.1 θ=60° φ=0°: -3.86 dB (recorded -3.86)`:

```sh
cargo test --release -j2 -p geode-core --test tcda_design -- --ignored --nocapture \
    the_recorded_p2_forward_run_reproduces_its_worst_case
```

## What this does and does not establish

**Does**: give the p=2 reading of the recorded design at all 50 points, every
`Gamma_active` in the journal; reproduce the p=1 record through the same code
path to 0.02 dB; and answer #1581's gate question as asked - the recorded
design misses the recorded floor at p=2, by 0.64 dB.

**Does not**: re-centre the design at p=2 (#1928); compare with Palace (not
run, #1929); settle the near-degenerate-tet caveat of the #1579 section, the
mesh being the same at both orders (`min_tet_volume_ratio = 2.8e-5` in both
records); or show that p=2 is itself converged.

---

# Design A re-centre at p=2: the restartable MMA driver (issue #2006)

The driver for **#1928**: the #1579 MMA loop run at element order 2, from
the recorded #1579 design, in pieces shorter than a session. It changes no
method - same #1579 parameterization, same `MinMaxPoints` evaluator, same
MMA and active-margin mathematics, default exact margin - and delivers no
re-centred design: that outcome is #1928's run. What it adds is that the
run can be stopped anywhere and resumed without losing or repeating a solve.

The forward half above is the reason: the p=1 record reads -3.86 dB at p=2,
0.64 dB on the wrong side of the floor. The adjoint behind the loop already
runs at p=2 (`floquet_sensitivity.rs`, both orders since #1683;
`p2_edge_gamma_vjp_matches_central_fd_with_one_factorization`), and
`TcdaDesign::vjp_at` hands it the cell at whatever order the driver was
built. Only the driver stopped at p=1. The cost is the other reason: on the
recorded grid one p=2 iteration projects to about 10,600 s (7,279 s forward
plus some 23 adjoints at 145 s), which is the length of a session.

## Fresh start and resume

```sh
# once: a dedicated run directory outside the repository; keep the printed path
RUN_DIR=$(mktemp -d)
echo "$RUN_DIR"

# the p=2 cost probe, for #1928's budget: one 50-point pass and one adjoint (hours)
TCDA_DESIGN_TIMING_ONLY=1 TCDA_DESIGN_ORDER=2 TCDA_DESIGN_START_FROM=benchmarks/tcda_design/results.toml \
    TCDA_DESIGN_MAX_ITER=40 TCDA_DESIGN_DIR="$RUN_DIR" \
    cargo run --release -j2 -p geode-core --example tcda_design_run

# the re-centre, from the #1579 design vector in [run].final_theta_mm
TCDA_DESIGN_ORDER=2 TCDA_DESIGN_START_FROM=benchmarks/tcda_design/results.toml \
    TCDA_DESIGN_MAX_ITER=40 TCDA_DESIGN_BUDGET_S=9000 TCDA_DESIGN_DIR="$RUN_DIR" \
    cargo run --release -j2 -p geode-core --example tcda_design_run
```

**Resume is the same command with the same `TCDA_DESIGN_DIR`.** A paused
invocation exits with code 3 and prints `paused (...) after N new solves`;
a wrapper that reruns the command until it exits 0 is the whole procedure:

```sh
while true; do
  TCDA_DESIGN_ORDER=2 TCDA_DESIGN_START_FROM=benchmarks/tcda_design/results.toml \
      TCDA_DESIGN_MAX_ITER=40 TCDA_DESIGN_BUDGET_S=9000 TCDA_DESIGN_DIR="$RUN_DIR" \
      cargo run --release -j2 -p geode-core --example tcda_design_run && break
  status=$?
  [ "$status" -eq 3 ] || exit "$status"
done
```

Three files in the run directory carry the state:

| file | what it is |
|---|---|
| `run.json` | the run identity, written before the first solve: order, grid, mesh and parameterization, start vector and its source record, box, active margin, `TCDA_DESIGN_MAX_ITER`, the MMA options and the backend |
| `solves.journal` | one line per solve, appended and flushed as it completes: the complex `Gamma_active` of every forward point and the gradient of every adjoint, keyed by the exact design vector and point index, with the solve's own seconds |
| `checkpoint.json` | `Optimizer::checkpoint_json` - the full MMA state and options, bit-exact - after initialization and after every completed iteration, with the best feasible iterate and the logical adjoint count beside it |

On resume the identity is compared first and a mismatch is refused before
anything is solved: another order, start vector, grid, mesh, box, margin or
`TCDA_DESIGN_MAX_ITER` is another run. An optimizer checkpoint whose MMA
options differ from the invocation's is refused the same way. The budget,
the timing-only flag and `TCDA_DESIGN_STOP_AFTER_SOLVES` are per invocation
and not part of the identity.

An interrupted iteration is **replayed**, not continued. MMA's per-step
state (the dual multipliers of the trial in flight, its backoff fraction) is
not serializable, so the next invocation reloads the checkpoint after the
last completed iteration and runs that step again from its start. The same
checkpoint gives the same trial vectors bit for bit, so every solve the
interrupted step had completed is answered from the journal and only the
missing ones run. That is why the logical counters - evaluations, failed
evaluations, adjoint passes, the `t` history - come out as the uninterrupted
run's, while the record separately states what was new and what was
replayed. The check is a test: a p=1 run stopped after **every** solve ends
with the uninterrupted run's record to the digit
(`a_run_stopped_after_every_solve_resumes_to_the_uninterrupted_result`, in
`examples/tcda_design_run.rs`).

Resume requires the executable's build revision to match the revision in
the run identity. The journal header contains a SHA-256 digest of the full
run identity, checked before any replay, even before the first checkpoint.
Each checkpoint includes that identity and the length and SHA-256 digest
of the journal prefix at the end of its iteration. Copy the
identity, checkpoint and journal together for a worker handoff. A journal
with additional rows can replay those solves. A missing or changed prefix
stops the run before the probe. Runs created by the earlier prototype lack
these bindings and require a fresh directory.

Writes are durable in order. A journal line is one `write` followed by
`sync_all`, so a kill can only lose the file's tail; that torn line is cut
off on load and nothing before it is lost. The checkpoint is written to
`checkpoint.json.tmp` and renamed over `checkpoint.json`, so a kill
mid-write leaves the previous complete checkpoint and a stray temporary
that the next invocation sweeps away. No factorization is persisted, only
its result: a design that is asked for again at the same vector - the
start design in the initial evaluation, the recorded best iterate in the
final sweep - is not assembled at all.

## Budget

`TCDA_DESIGN_BUDGET_S` covers the **whole invocation**: the probe, the
initialization, every MMA iteration and the final reporting sweep. It is
checked before every solve, and the budget has to fit one more solve of the
longest length on record plus a 5 s margin for the checkpoint write. The
limit is soft in one place, by design: a fresh run has no solve length on
record, so its first solve can overrun. The five-second margin still
applies before the first solve. If an invocation pauses with zero new
solves, increase the budget before retrying. A pause flushes
what it has (the journal is already complete after every line; the
checkpoint after every iteration) and exits without writing the record, so
a partial run cannot publish a completed result. A budget pause is not a
failed MMA trial: the in-memory state it interrupted is dropped, not
checkpointed, and `failed_evaluations` in the record is the uninterrupted
run's.

`TCDA_DESIGN_TIMING_ONLY=1` resumes within the same budget: the probe's
solves are journaled like any other, so an interrupted probe is finished by
the next invocation. A probe that is entirely on record solves nothing and
reports the first invocation's per-solve seconds, labelled `replayed`.

## Output accounting

The result is `optimizer_p<order>.toml` in the run directory - `results.toml`'s
layout (so `TCDA_DESIGN_FORWARD_FROM` can re-solve it) plus an `[optimize]`
table. `results.toml` and `results_p2.toml` remain the committed reference records,
and the uncheckpointed p=1 run is still the default. The optimizer and
forward re-solve write design vectors and the minimum signed tet-volume
ratio at round-trip precision so the saved geometry can be assembled again.

| field | what it states |
|---|---|
| `[optimize].order` | the element order the run solved at (2 for the re-centre) |
| `[optimize].start_kind`, `source_record`, `start_theta_mm` | `baseline` (`theta0 = 0`) or `record`, the record's path and the vector taken from it |
| `[optimize].solves_forward`, `solves_adjoint`, `solves_total` | physical solves, from every invocation: one journal line each |
| `[optimize].solver_seconds_total` | their measured seconds, from when each ran |
| `[optimize].sessions_new_solves`, `sessions_replayed_solves` | the final invocation's: new solves versus journal replays |
| `[cost].forward_pass_s`, `adjoint_pass_s`, `projected_s_per_iteration` | the start design's own solves, measured or as first recorded - never a replay's wall time |
| `[cost].evaluations`, `failed_evaluations`, `adjoint_passes` | logical counters, as an uninterrupted run would show them (`adjoint_passes` counts every adjoint the epigraph asked for, replays included) |
| `[cost].wall_clock_s` | the final invocation's MMA loop only, replays included |
| `[history].iterations` | the MMA iteration history, one row per iteration |

`[design].order` carries the order too, and the record is written once, when
MMA has finished and the final sweep has every point.

When forwarding an optimizer record, the comparison reads its `[design].order`
(defaulting to 1 for legacy records). The new record reports
`[meta].source_order` and the reference worst case in
`[shift].p1_worst_db` or `[shift].p2_worst_db` accordingly.

## Restart verification

CI compiles the example. The driver's own tests (`cargo test --release -p geode-core --example tcda_design_run`)
run at p=1 on a two-point grid and are release-only, like the solves in
`tcda_design.rs`:

- a run stopped after every single solve - in the probe, in the start
  evaluation's adjoints, inside both iterations' trials, in the final sweep -
  resumes each time and ends with the uninterrupted run's history, best
  feasible design, final grid values, logical counters and physical solve
  count, to the digit;
- a budget spent before the first solve pauses with nothing solved, no
  checkpoint and no record; a torn journal tail, a leftover checkpoint
  temporary and a corrupt journal line are each handled without losing a
  solve; a budget pause leaves `failed_evaluations` at 0;
- resumes with another order, start vector, grid, `TCDA_DESIGN_MAX_ITER`,
  active margin or box are refused and solve nothing, after which the
  original options still complete;
- a start record's count, parameterization, units and box are checked
  without a solve; the run directory must be dedicated; the journal
  round-trips exactly, and an unterminated row is discarded even if its
  truncated numeric field is parseable;
- invalid numeric restart options are rejected before the run directory
  is created, and forwarded records are compared against their declared
  source order.

The p=2 checks are out of band, each one p=2 factorization being about 130 s
and 25 GB. The FD check exercises `TcdaDesign::gradient` at p=2 at the p=1 reference's
oblique point and at a design with a nonzero feed-moving column. It takes ten factorizations
(one adjoint and nine forward solves). It is the `#[ignore]`d
`p2_gradient_through_the_driver_matches_central_differences`:

```sh
cargo test --release -j2 -p geode-core --test tcda_design -- --ignored --nocapture \
    p2_gradient_through_the_driver_matches_central_differences
```

The p=2 timing probe that fixes #1928's budget is the first command above.
Neither was run on the Builder host that wrote this (23 GB free against
25 GB peak); both are to be attached to the PR from a memory-capable host.

## What this does and does not establish

**Does**: make the #1579 MMA loop runnable at p=2 from a recorded design,
with every solve and every completed iteration durable, a per-invocation
budget that covers the whole invocation, and a record that separates
measured solver time from replay.

**Does not**: re-centre the design (#1928), measure the p=2 adjoint or
iteration cost (the probe command above, not run here), touch the Palace
cross-check (#1929), or change the default p=1 run, the forward re-solve
or the optimizer library.
