# Work Plan

Roadmap generated from the current GitHub label state by the Loom Guide role.
Everything between the markers below is regenerated; do not edit it by hand.

<!-- guide:plan-body:start -->
_Generated: 2026-12-06T16:46:53Z (snapshot; compare against live labels)_
## Operator Attention: Merge-Risk-Hold Pileup

Judge-approved PRs under a hold (`loom:blocked` or `loom:operator`) — a human merge decision, or the prerequisite shown, is missing.

_None._

## Very Important

`loom:very-important` (one counts per workspace); every stage takes these first.

- **#1904**: p=2 epic Phase 3b (child): hybrid pencil capability tests at p=2 — deflation, coverage certificate, zᵀBz = β², carried complex pairs (#804), degenerate clusters

## Important

`loom:important`; taken before unlabelled work.

- **#955**: p=2 TM guard: compute the guide section's TM cutoff from the 3-D model to recover the coarse-mesh band
- **#1288**: layout v2: gds2palace XML stackup importer and scripts/gds2geode-layout.py (IHP 400 pH inductor) *(held)*
- **#1581**: [#1537 P4c-4] Design A: p=2 re-centre and Palace Floquet cross-check
- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0
- **#1890**: p=2 epic Phase 3b: hybrid ports at p=2 (Nédélec-2 transverse + P2-Lagrange E_z face pencil) *(held)*
- **#1892**: Verify adaptive meshing acceptance before closing epic #835 *(held)*
- **#1897**: [#835 P4] CLI half: adaptive_mesh goal {s_param: [i, j]} on the merged DWR goal marking
- **#1904**: p=2 epic Phase 3b (child): hybrid pencil capability tests at p=2 — deflation, coverage certificate, zᵀBz = β², carried complex pairs (#804), degenerate clusters
- **#1905**: p=2 epic Phase 3b (child): lossy hybrid face pencil (#819) at p=2 and the lossy-slab golden
- **#1906**: p=2 epic Phase 3b (child): line impedances Z_PI/Z_PV/Z_VI at p=2 and microstrip Z_PI vs Hammerstad–Jensen
- **#1907**: p=2 epic Phase 3b (child): h/2 estimator at p=2 — Richardson exponent from the observed rate clamped to [0.5, 4]
- **#1908**: p=2 epic Phase 3b (child): hybrid wave ports in the driven path at p=2 — strip-line S-matrix golden and degenerate-cluster tracking (#817) *(held)*
- **#1916**: TM-guard tables are pinned to Gmsh 4.15.2-git: on the Gmsh 4.15.2 release the interim guards sit above the box's TM-like mode on three measurement rows and both tables' pins move

## Ready

Human-approved issues (`loom:issue`) ready for implementation — excluding held (`loom:blocked`/`loom:operator`/`loom:frozen`), `loom:building`, and issues with an open linked PR (native admission `OPEN_PR`; listed under Issues with Open PRs).

- **#1581**: [#1537 P4c-4] Design A: p=2 re-centre and Palace Floquet cross-check

## Issues with Open PRs (Not Dispatchable)

`loom:issue` issues an open linked PR already holds — native admission would refuse them (`OPEN_PR`); listed with the PR and its stage, not counted above.

_None._

## In Progress

Issues currently being built (`loom:building`).

- **#955**: p=2 TM guard: compute the guide section's TM cutoff from the 3-D model to recover the coarse-mesh band
- **#1187**: Harmonic coupling: sparse constraint matrix for many modes / large meshes
- **#1299**: mshio: error Display dumps unbounded hex of remaining input
- **#1488**: Honest GEODE-vs-Palace comparison (manuscript section)
- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0
- **#1897**: [#835 P4] CLI half: adaptive_mesh goal {s_param: [i, j]} on the merged DWR goal marking
- **#1898**: [#835 P5b] Port-face consistency: port-accuracy estimates drive refinement near ports (marking, loop hook, z0 goal, warnings)
- **#1904**: p=2 epic Phase 3b (child): hybrid pencil capability tests at p=2 — deflation, coverage certificate, zᵀBz = β², carried complex pairs (#804), degenerate clusters
- **#1905**: p=2 epic Phase 3b (child): lossy hybrid face pencil (#819) at p=2 and the lossy-slab golden
- **#1906**: p=2 epic Phase 3b (child): line impedances Z_PI/Z_PV/Z_VI at p=2 and microstrip Z_PI vs Hammerstad–Jensen
- **#1907**: p=2 epic Phase 3b (child): h/2 estimator at p=2 — Richardson exponent from the observed rate clamped to [0.5, 4]
- **#1910**: Dedupe postproc/sample.rs vector helpers onto vec3.rs

## PRs Awaiting Review

PRs waiting on Judge (`loom:review-requested`).

- **#1313**: fix: cap hex dump in mshio parse error Display *(held)*
- **#1489**: docs(papers): add GEODE-vs-Palace measured-performance section (transmon-benchmark.26)
- **#1648**: docs: cover every feature merged since v0.9.0 in CHANGELOG [Unreleased] *(held)*
- **#1909**: feat: mark the tets behind port faces from mode accuracy estimates
- **#1914**: refactor: drop postproc/sample.rs vector copies for vec3 helpers
- **#1917**: feat: estimate quadratic port mode errors from nested solves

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
- **#1255**: [#1251 P1b] Layout schema v2 for IC stacks — holes, 45°, via nets, finite-σ shells, SG13G2 stackup import *(curated)*
- **#1259**: [#841 P2a] Material physics gradients — tan δ, dispersive-model (DS/Debye/Drude) and anisotropic ε/μ parameters *(curated)* *(held)*
- **#1288**: layout v2: gds2palace XML stackup importer and scripts/gds2geode-layout.py (IHP 400 pH inductor) *(curated)* *(held)*
- **#1299**: mshio: error Display dumps unbounded hex of remaining input *(curated)*
- **#1416**: Prune superseded papers version snapshots (~440 MB tracked) *(curated)* *(held)*
- **#1428**: Meep R2.5/R5 Spot runs on the optimized E4 geometry with harness v3 (split from #1427) *(curated)* *(held)*
- **#1488**: Honest GEODE-vs-Palace comparison (manuscript section) *(curated)*
- **#1581**: [#1537 P4c-4] Design A: p=2 re-centre and Palace Floquet cross-check *(curated)*
- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0 *(curated)*
- **#1890**: p=2 epic Phase 3b: hybrid ports at p=2 (Nédélec-2 transverse + P2-Lagrange E_z face pencil) *(curated)* *(held)*
- **#1892**: Verify adaptive meshing acceptance before closing epic #835 *(curated)* *(held)*
- **#1895**: Harness v3 grid audit false alarm on the optimized outline: the per-column Ey check ignores the neighbouring column's sheet (blocks all stepping) *(curated)* *(held)*
- **#1897**: [#835 P4] CLI half: adaptive_mesh goal {s_param: [i, j]} on the merged DWR goal marking *(curated)*
- **#1898**: [#835 P5b] Port-face consistency: port-accuracy estimates drive refinement near ports (marking, loop hook, z0 goal, warnings) *(curated)*
- **#1904**: p=2 epic Phase 3b (child): hybrid pencil capability tests at p=2 — deflation, coverage certificate, zᵀBz = β², carried complex pairs (#804), degenerate clusters *(curated)*
- **#1905**: p=2 epic Phase 3b (child): lossy hybrid face pencil (#819) at p=2 and the lossy-slab golden *(curated)*
- **#1906**: p=2 epic Phase 3b (child): line impedances Z_PI/Z_PV/Z_VI at p=2 and microstrip Z_PI vs Hammerstad–Jensen *(curated)*
- **#1907**: p=2 epic Phase 3b (child): h/2 estimator at p=2 — Richardson exponent from the observed rate clamped to [0.5, 4] *(curated)*
- **#1911**: test flake: geode-core --ignored tiers job hits 45m timeout (cancelled, no failing test) *(curated)* *(held)*
- **#1916**: TM-guard tables are pinned to Gmsh 4.15.2-git: on the Gmsh 4.15.2 release the interim guards sit above the box's TM-like mode on three measurement rows and both tables' pins move *(curated)*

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
| Very important | 1 |
| Important | 13 |
| Ready (`loom:issue`, net of holds/building/open-linked-PRs) | 1 |
| In Progress (`loom:building`) | 12 |
| Held, no other bucket | 15 |
| PRs awaiting review | 6 |
| Approved PRs awaiting merge | 0 |
| Curated | 27 |
| Architect / Hermit proposals | 0 |
| Active epics | 6 |
<!-- guide:plan-body:end -->
