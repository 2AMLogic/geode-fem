# GEODE-FEM roadmap

GEODE-FEM is a tensor-native, differentiable-by-construction 3D FEM electromagnetics solver in Rust with a `geode` CLI for EDA flows (spec in, Touchstone/SPICE/JSON out). It complements [AWS Palace](https://github.com/awslabs/palace) rather than racing it on scale: its advantage is the design sensitivity, an adjoint gradient validated against finite differences. A gradient of every reported observable is the goal, not yet the state: today the CLI computes one for driven S-parameters (and a hybrid port's `z0` / `eps_eff`), eigenmode `f` and `Q`, one-terminal capacitance and the inductance matrix, and it rejects a `sensitivity` request on `geode extract` (Z, L₀, SRF, Q) and on the conduction, EQS, thermal and self-heating analyses. The work is driving toward two design results built on that stack, a wide-scan phased-array element by Floquet shape adjoint (#1252) and differentiable mm-wave passives on the IHP SG13G2 open PDK (#1251), with v0.10.0 as the next release, carrying the CLI phases merged since v0.9.0.

**Status as of 2026-12-21, `main` @ `230090d9`.** This is the single source for where the project is going. It orders the work; the evidence of record is in `CHANGELOG.md`, the committed goldens and `benchmarks/` records, and the linked issues and epics, which hold the phase plans and acceptance criteria. When an epic changes scope, update this file in the same PR.

_Changed in this update (previous: 2026-11-13):_ every "Now" row of the previous version has closed except the changelog refresh, which is carried over into "Now" below as #1626 with PR #1648 still open; most of "Next" has closed as well; epic #835 is closed; #836 Phase 3b (hybrid ports at p=2) is delivered in the library; Design A missed its gate at p=2 (#1928); the open-PDK Phase 1 is delivered through the IHP inductor run; the inline questions under "Later" are gathered into "Open direction questions".

## Direction

The argument for complementing Palace is in `docs/research/2026-07-16-strategic-direction.md` and the closed Epic #569. Two tracks carry it: **the `geode` CLI for EDA flows** and **design sensitivities**.

Rules that every release follows:

- **Never silently wrong.** An unsupported combination fails loudly (`invalid_spec` / `solve_failed`), and the error says what to change.
- **Maximally useful for design work** (operator decision, #804). Don't block reasonable meshes: warn, estimate accuracy per result, and say how far to refine. Fail loudly only when no robust path exists.
- **Validated claims only.** Every feature ships with an analytic, literature or cross-tool golden, met honestly at a stated mesh; nothing is loosened to pass.
- **Additive schema v1.** Spec and report changes are additive, the schemas are regenerated, and the drift test passes.

## Where it stands

| Version | Theme | Status |
|---|---|---|
| v0.4–v0.7 | CLI Phases 1–3 (Epics #673/#680/#702): `check` / `driven` / `eigen` / `extract`, Touchstone, `geode mesh`, C/L + SPICE, lossy eigen, sensitivities, adaptive sweep | Released |
| v0.8.0 | Physics breadth for EDA (Epic #756) and hybrid wave ports (Epic #778) | Released 2026-10-04 |
| v0.9.0 | Library side of #836 (p=2), #841 (differentiable EDA), #835 (AMR), #837 (Floquet), plus `geode-optimize` and CLI N-port sensitivities | Released 2026-10-26 |
| v0.10.0 | The same epics' CLI phases | Not cut. `Cargo.toml` is at 0.9.0 and the newest tag is `v0.9.0` |

Merged on `main` since v0.9.0 (per the tracker and `CHANGELOG.md` `[Unreleased]`):

- **#835 adaptive meshing: epic closed** (2026-12-09, acceptance verified on #1892). CLI `adaptive_mesh` (#1267), interior lumped-port sheets (#1340), the goal-oriented DWR code (#1266) and its CLI `goal = {"s_param": [i, j]}` (#1897), and port-face-driven refinement (#1884, #1898).
- **#836 p=2:** sensitivities at p=2 (#1264), CLI `element_order` (#1265), and Phase 3b, hybrid ports at p=2 in the library: the face pencil, its lossy form, line impedances and the driven path (#1890, #1904–#1908). The order-2 CLI path does not wire wave ports (`crates/geode-cli/README.md` §Element order). Phase 5b is held on #1891; Phase 6 (curved geometry) is unfiled.
- **#841 differentiable EDA:** wall physics and lossy-eigen `f`/`Q` gradients (#1260, #1329, #1330), `geode optimize` (#1261), dispersion-model sensitivities (#1259, partial), and gradients with `sweep.adaptive` by full-order bypass (#1627). The opt-in ROM gradient, P5b and P7 are unfiled.
- **#837 periodic / Floquet: epic closed.** Since then the Floquet cell, its delta-gap feed, port sensitivities and an active-reflection golden run at p=2 (#1628, #1682–#1684).
- **#1252 wide-scan element:** Phases 1–3 and Design A's parameterization, baseline, adjoint min-max run and CMA-ES comparison (#1535, #1536, #1578–#1580). Recorded in `benchmarks/tcda_design/`: the baseline worst case is −3.50 dB and the design reads −6.27 dB at p=1, passing the −4.50 dB kill floor; re-solved at p=2 the same outline reads −3.86 dB and misses the floor by 0.64 dB (`results_p2.toml`, #1581). The epic's −10 dB target was not reached at either order.
- **#1251 open-PDK IC flow:** Phase 1a, volumetric σ and `∂/∂σ` (#1254), and the Phase 1b children: the gds2palace-format stackup reader, `scripts/gds2geode-layout.py` and the IHP 400 pH inductor run through `geode mesh --stackup` and `geode check` at 186,002 DOFs (#1288, `scripts/ihp-inductor/README.md`).
- **Static, quasi-static and thermal solvers:** `geode conduction`, `geode eqs` (#1478, #1494), `geode thermal` and `geode self-heating` (#1804); axisymmetric (r, z) capacitance, conduction and EQS with periodic pulse-train convergence (#1974–#1978); the ball/box-averaged peak-field observable with its estimator and goal-oriented loop (#1480, #1481, #1767). Thermo-elastic stress and electromigration lifetime (#1557, #1558) are library only.
- **Papers:** the GEODE-vs-Palace comparison section (#1488) and the `docs/research/2026-11-14-palace-floquet-crosscheck.md` note (#1629), whose verdict is that Palace at the vendored pin can model the Design A cell.

## Now

Can start today, or is already in review.

| Item | Done when | Issue / PR | State |
|---|---|---|---|
| Bring `CHANGELOG.md` `[Unreleased]` up to date | Every user-visible feature merged since v0.9.0 has an entry | #1626, PR #1648 | PR is far behind `main` with stale red CI; needs a branch update and fresh CI before review resumes |
| Close out layout schema v2 (#1251 Phase 1b) | The parent's acceptance criteria are verified against the merged children and #1255 closes | #1255 | Dependency hold cleared 2026-12-21; awaiting curation |
| Cap the `mshio` parse-error hex dump | PR merged | #1299, PR #1313 | In review, parked |
| Test-fixture consolidation | PRs merged, test suite unchanged | #1998, #2001 | Building |

## Next

Unblocked once a named item above lands.

| Item | Done when | Issue | Waits on |
|---|---|---|---|
| Cut v0.10.0 | Tag `v0.10.0`, workspace version bumped, `[Unreleased]` renamed | none | #1626 |
| Default element order (#836 Phase 5b): p=2, `auto`, or stay at p=1 | Operator decision recorded on the issue | #1891 | The first release containing `element_order` (#1265) shipping green, i.e. v0.10.0 |
| Design A: Palace Floquet cross-check | geode p=2 and Palace feed reflection compared at broadside and the p=2 worst point, inputs and logs committed or linked | #1581 | #1929 |
| Design A: re-centre at p=2 | A design vector found with the solve at p=2, evaluated against the −4.50 dB floor at all 50 grid points, cost stated before and recorded after | #1928 | #1581; the method is undecided (see the questions below) |
| #1251 Phase 2: forward baseline against Palace on the IHP 400 pH inductor | \|ΔL/L\| ≤ 2 %, \|ΔQ/Q\| ≤ 5 % through 40 GHz on the same stack | none (unfiled) | #1255. Kill gate for the tapeout only: if Q misses 5 %, phases 3–5 and 7 still ship as features |
| Rounded-edge field-enhancement benchmark | A rounded-edge parallel-plate refinement study compares the enhancement factor to a published or analytic reference within the reported error, and #1477 closes | #1477 | Curation (the tracker's one remaining acceptance check) |

## Later

Direction recorded in an epic, not yet filed or sequenced.

- **#836 Phase 6, curved / isoparametric geometry.** Needed for the O(h⁴) eigenvalue rate on curved boundaries (epic success criterion 6).
- **Wave ports on the order-2 CLI path.** The library runs geometric and hybrid wave ports at p=2; the CLI does not wire them. No issue yet.
- **#841 opt-in ROM gradient, P5b and P7.** P5b (CLI coverage) follows its library phases one sub-item at a time; P7 is a showcase design through `geode optimize`, verified by an independent re-mesh and by Palace.
- **#1251 Phases 3–7:** probe-pad de-embedding, the freeform transformer parameterization, the `geode optimize` run with DRC constraints, calibration gradients, `geode calibrate` and `geode driven --corners`.
- **#1252 Phase 7, the paper.** Its Phase 4 kill criterion decides the framing: a design result, or a method and measurement note.
- **CLI exposure of thermo-elastic stress and electromigration.** Library only today (`docs/research/self-heating-thermoelastic-electromigration.md`).
- **Unplanned, no issue yet** (file one when a design needs it): wave-port field export; runtime GPU backend dispatch; hybrid ports in the adaptive sweep (the port mode is non-affine in ω, so research first).

## Blocked and waiting

- **#1929, Palace at the vendored pin on a fleet host.** The image is built and verified on one worker and its launch command is documented in `benchmarks/gpu_driven_scaling/README.md`; what remains is publishing it to a registry the workers can pull from, which needs an operator-side grant recorded on the issue. It blocks #1581, and through it #1928, #1537, #1534 and the Design A half of #1252.
- **#1259 (#841 P2a remainder):** `ε_xx/yy/zz` in the CLI, `μ_xx/yy/zz` columns and the dispersive filled wave port. Stopped on a report-format question recorded on the issue: how one `eps_r` parameter on an `eps_r_diag` group appears as three axis derivatives, when the issue forbids a new spec key.
- **Operator decisions and operator-run work:** paper decisions #1063 and the Zenodo uploads on #1231; the remaining CUDA f32 audit #926; the approved Meep Spot launch #1428; the conformal-antenna experiments #1083 / #1086 / #1090, which need Meep or Spot runs no dispatch worker can make.
- **Spend-gated phases:** #1251 Phase 8 (tapeout and measurement) and #1252 Phases 5–6 (waveguide-simulator fabrication, the 8×8 finite array) are operator-gated in their epics.
- **Hardware-gated:** #546 with #640 and #641, on hold by operator decision (2026-10-08, on #640): no multi-GPU spend until a single-GPU win exists. #639 (17-qubit chip eigenmodes) is a deferred stretch behind solver scale.
- **Dependencies upstream:** #1237, advisories reached through parent crates (`nom` via `mshio`, `tch`, `candle-core`); PR #1076 (`toml` 0.9) is parked.

## Interfaces between the epics (still in force)

- Gradients are written against the order-generic solver of #838; #1264 keeps them working at p=2.
- #842 exposes its adjoint fields, which the goal-oriented estimator reuses at no extra solve.
- Design parameters bind to named mesh groups, so they survive refinement. Optimization runs on a frozen mesh, with adaptation only between stages.
- Periodic pairs expose `paired_face()`, which refinement mirrors. The Bloch adjoint is the solve at −k.
- Phases that edit `crates/geode-cli/src/{main,spec,problem,report}.rs` merge one at a time.

## Research tracks (not scheduled into a release)

- **Scale:** distributed / multi-GPU (#546). The matrix-free epic #547 is closed. July's measurements argue against leading with scale.
- **Papers:** transmon benchmark (#476 closed; #1063 open), conformal radiator (#647 closed; v5 experiments #1083). The v1 Zenodo release is tracked on #1231.
- **Palace whiteroom mapping:** the living tracker #5 maps an external layered specification of Palace onto GEODE-FEM operators.
- **Parked from the 2026-10-24 brainstorm** (revisit when a partner appears or a kill test is run): motor rotor built and dyno-tested; die-to-die link co-design; gradient-designed substrate isolation; power-delivery impedance shaping; surface-participation-optimized superconducting resonators; GPU matrix-free adjoint at 10–50M DOF.

## Not planned

- Racing Palace on eigenmode wall-clock, memory or DOF scale. The matrix-free interior eigensolve is a measured dead end (#531, #607). The Palace parity tracker #475 is closed as not planned.
- Hanging-node, anisotropic and coarsening AMR. Mortar coupling for non-matching periodic meshes. hp refinement with a per-element order (#1896, closed as not planned).
- Differentiating through re-meshing. Optimization morphs the mesh within a stage and re-meshes between stages.
- Plasma-like port fills (#781, closed; waits for a real use case).
- Plasticity, creep and transient response in the thermo-elastic solver (out of scope in its build plan).
- Mesh ingestion for the 17-qubit processor chip (#638) and extending the TM-guard acceptance tables to longer guides (#1032), both closed as not planned.
- Linking, vendoring or copying `gds2palace` code (GPL-3.0); GDS ingestion stays outside the Rust crates (#1255).

## Open direction questions

1. **What gates v0.10.0?** The previous roadmap made it wait on #1267 (closed) and the changelog (#1626). Is the changelog the only remaining gate, and should the cut have its own issue?
2. **How is Design A re-centred at p=2 (#1928)?** By a derivative-free loop over p=2 sweeps, or by first carrying the scan-impedance adjoint to p=2? The issue records the choice as not made.
3. **At which order is the #1252 Phase 4 kill criterion read?** The design passes the 1 dB floor at p=1 and misses it at p=2, and the floor itself is a p=1 number: the baseline was never re-solved at p=2.
4. **Should #1251 Phase 2 (the Palace forward baseline on the IHP inductor) be filed now?** Its dependencies, Phases 1a and 1b, are delivered, and no open issue carries it.
5. **Which #841 Phase 7 showcase: the coupled-line filter or the microstrip-fed patch?** And is #836 Phase 6 (curved geometry) still wanted, and for which design first?
