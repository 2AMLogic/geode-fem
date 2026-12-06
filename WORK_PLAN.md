# Work Plan

Roadmap generated from the current GitHub label state by the Loom Guide role.
Everything between the markers below is regenerated; do not edit it by hand.

<!-- guide:plan-body:start -->
_Generated: 2026-12-06T11:46:09Z (snapshot; compare against live labels)_
## Operator Attention: Merge-Risk-Hold Pileup

Judge-approved PRs under a hold (`loom:blocked` or `loom:operator`) — a human merge decision, or the prerequisite shown, is missing.

_None._

## Very Important

`loom:very-important` (one counts per workspace); every stage takes these first.

_None._

## Important

`loom:important`; taken before unlabelled work.

- **#955**: p=2 TM guard: compute the guide section's TM cutoff from the 3-D model to recover the coarse-mesh band
- **#1288**: layout v2: gds2palace XML stackup importer and scripts/gds2geode-layout.py (IHP 400 pH inductor)
- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0
- **#1890**: p=2 epic Phase 3b: hybrid ports at p=2 (Nédélec-2 transverse + P2-Lagrange E_z face pencil)
- **#1892**: Verify adaptive meshing acceptance before closing epic #835 *(held)*
- **#1897**: [#835 P4] CLI half: adaptive_mesh goal {s_param: [i, j]} on the merged DWR goal marking

## Ready

Human-approved issues (`loom:issue`) ready for implementation — excluding held (`loom:blocked`/`loom:operator`/`loom:frozen`), `loom:building`, and issues with an open linked PR (native admission `OPEN_PR`; listed under Issues with Open PRs).

- **#1187**: Harmonic coupling: sparse constraint matrix for many modes / large meshes

## Issues with Open PRs (Not Dispatchable)

`loom:issue` issues an open linked PR already holds — native admission would refuse them (`OPEN_PR`); listed with the PR and its stage, not counted above.

_None._

## In Progress

Issues currently being built (`loom:building`).

- **#955**: p=2 TM guard: compute the guide section's TM cutoff from the 3-D model to recover the coarse-mesh band
- **#1231**: Papers: follow-ups from the Crutcher reader-clarity round (2026-10-22)
- **#1288**: layout v2: gds2palace XML stackup importer and scripts/gds2geode-layout.py (IHP 400 pH inductor)
- **#1299**: mshio: error Display dumps unbounded hex of remaining input
- **#1428**: Meep R2.5/R5 Spot runs on the optimized E4 geometry with harness v3 (split from #1427)
- **#1488**: Honest GEODE-vs-Palace comparison (manuscript section)
- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0
- **#1890**: p=2 epic Phase 3b: hybrid ports at p=2 (Nédélec-2 transverse + P2-Lagrange E_z face pencil)
- **#1895**: Harness v3 grid audit false alarm on the optimized outline: the per-column Ey check ignores the neighbouring column's sheet (blocks all stepping)
- **#1898**: [#835 P5b] Port-face consistency: port-accuracy estimates drive refinement near ports (marking, loop hook, z0 goal, warnings)

## PRs Awaiting Review

PRs waiting on Judge (`loom:review-requested`).

- **#1313**: fix: cap hex dump in mshio parse error Display *(held)*
- **#1489**: docs(papers): add GEODE-vs-Palace measured-performance section (transmon-benchmark.26) *(held)*
- **#1648**: docs: cover every feature merged since v0.9.0 in CHANGELOG [Unreleased] *(held)*
- **#1893**: feat: read the public gds2palace stackup format and add the IHP inductor flow
- **#1894**: docs(papers): build the v2 paper PDFs on the Spot batch fleet
- **#1899**: feat(meep): first live checks of harness v3 on the Spot batch fleet
- **#1901**: fix: audit shared Ey sheet boundaries in the Meep harness

## Approved (Awaiting Merge)

PRs that passed review (`loom:pr`); unmarked PRs are queued for Champion auto-merge, PRs marked `*(held …)*` are not (the hold decides).

_None._

## Proposed

Issues carrying `loom:curated`.

- **#926**: CUDA f32 matmul runs as TF32 on Ampere+: matrix-free driven COCG stagnates on A100 (audit remaining f32 matmul sites) *(curated)* *(held)*
- **#955**: p=2 TM guard: compute the guide section's TM cutoff from the 3-D model to recover the coarse-mesh band *(curated)*
- **#1032**: TM guard: extend the acceptance tables to guides longer than the guard's reach (#955 option B) *(curated)* *(held)*
- **#1083**: [conformal v5] New experiments for conformal-antenna-diffopt v5 (umbrella) *(curated)*
- **#1086**: [conformal v5] E3: Dense S11 sweep plus radiated/dissipated power balance for initial and optimized designs *(curated)* *(held)*
- **#1090**: [conformal v5] E5b: Meep dielectric-density optimization of the substrate (structured-grid optimizer vs GEODE) *(curated)* *(held)*
- **#1237**: Resolve remaining archive and parser dependency security advisories *(curated)* *(held)*
- **#1255**: [#1251 P1b] Layout schema v2 for IC stacks — holes, 45°, via nets, finite-σ shells, SG13G2 stackup import *(curated)* *(held)*
- **#1259**: [#841 P2a] Material physics gradients — tan δ, dispersive-model (DS/Debye/Drude) and anisotropic ε/μ parameters *(curated)* *(held)*
- **#1288**: layout v2: gds2palace XML stackup importer and scripts/gds2geode-layout.py (IHP 400 pH inductor) *(curated)*
- **#1299**: mshio: error Display dumps unbounded hex of remaining input *(curated)*
- **#1416**: Prune superseded papers version snapshots (~440 MB tracked) *(curated)* *(held)*
- **#1428**: Meep R2.5/R5 Spot runs on the optimized E4 geometry with harness v3 (split from #1427) *(curated)*
- **#1488**: Honest GEODE-vs-Palace comparison (manuscript section) *(curated)*
- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0 *(curated)*
- **#1890**: p=2 epic Phase 3b: hybrid ports at p=2 (Nédélec-2 transverse + P2-Lagrange E_z face pencil) *(curated)*
- **#1892**: Verify adaptive meshing acceptance before closing epic #835 *(curated)* *(held)*
- **#1895**: Harness v3 grid audit false alarm on the optimized outline: the per-column Ey check ignores the neighbouring column's sheet (blocks all stepping) *(curated)*
- **#1897**: [#835 P4] CLI half: adaptive_mesh goal {s_param: [i, j]} on the merged DWR goal marking *(curated)*
- **#1898**: [#835 P5b] Port-face consistency: port-accuracy estimates drive refinement near ports (marking, loop hook, z0 goal, warnings) *(curated)*

## Proposed (Architect / Hermit)

_None._

## Epics

- **#546**: Epic: distributed EM solve over NVLink GPU clusters — domain decomposition + distributed sparse Krylov (tensor-compilation scale thesis, Leg 3)
- **#835**: Epic: adaptive meshing — a-posteriori error estimation + AMR loop (v0.9.0)
- **#836**: Epic: higher-order accuracy — p=2 Nédélec through driven/eigen/ports/CLI (v0.9.0)
- **#841**: Epic: differentiable EDA — sensitivities through ports/materials/hybrid modes + geode optimize (v0.9.0)
- **#1251**: Epic: open-PDK IC flow — differentiable mm-wave passives on IHP SG13G2, calibrate + corners, taped out and measured
- **#1252**: Epic: wide-scan phased-array element by Floquet shape adjoint, measured in a waveguide simulator

## Backlog Balance

| Bucket | Count |
|------|-------|
| Operator merge-risk holds | 0 |
| Very important | 0 |
| Important | 6 |
| Ready (`loom:issue`, net of holds/building/open-linked-PRs) | 1 |
| In Progress (`loom:building`) | 10 |
| Held, no other bucket | 14 |
| PRs awaiting review | 7 |
| Approved PRs awaiting merge | 0 |
| Curated | 20 |
| Architect / Hermit proposals | 0 |
| Active epics | 6 |
<!-- guide:plan-body:end -->
