# Work Plan

Backlog snapshot generated from the current GitHub label state by the Loom Guide role. See [docs/ROADMAP.md](docs/ROADMAP.md) for project direction.
Everything between the markers below is regenerated; do not edit it by hand.

<!-- guide:plan-body:start -->
_Generated: 2026-12-22T19:50:38Z (snapshot; compare against live labels)_
## Operator Attention: Merge-Risk-Hold Pileup

Judge-approved PRs under a hold (`loom:blocked` or `loom:operator`) — a human merge decision, or the prerequisite shown, is missing.

_None._

## Very Important

`loom:very-important` (one counts per workspace); every stage takes these first.

- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0

## Important

`loom:important`; taken before unlabelled work.

- **#1255**: [#1251 P1b] Layout schema v2 for IC stacks — holes, 45°, via nets, finite-σ shells, SG13G2 stackup import
- **#1581**: [#1537 P4c-4] Design A: p=2 re-centre and Palace Floquet cross-check *(held)*
- **#1928**: [#1537 P4c-5] Design A: re-centre at p=2, the #1581 forward run misses the -4.50 dB gate *(held)*
- **#1929**: capability: Palace at the vendored pin on a fleet host, blocks the #1581 cross-check *(held)*

## Ready

Human-approved issues (`loom:issue`) ready for implementation — excluding held (`loom:blocked`/`loom:operator`/`loom:frozen`), `loom:building`, and issues with an open linked PR (native admission `OPEN_PR`; listed under Issues with Open PRs).

_None._

## Issues with Open PRs (Not Dispatchable)

`loom:issue` issues an open linked PR already holds — native admission would refuse them (`OPEN_PR`); listed with the PR and its stage, not counted above.

- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0 — open PR #1648 (held)

## In Progress

Issues currently being built (`loom:building`).

- **#1299**: mshio: error Display dumps unbounded hex of remaining input
- **#2006**: Design A driver: MMA loop at p=2 from a recorded design, with a per-iteration checkpoint
- **#2041**: Share the ngspice batch runner in the capacitance and inductance CLI tests

## PRs Awaiting Review

PRs waiting on Judge (`loom:review-requested`).

- **#1313**: fix: cap hex dump in mshio parse error Display *(held)*
- **#1648**: docs: cover every feature merged since v0.9.0 in CHANGELOG [Unreleased] *(held)*
- **#2042**: test: share ngspice batch runner across SPICE golden CLI tests

## Approved (Awaiting Merge)

PRs that passed review (`loom:pr`); unmarked PRs are queued for Champion auto-merge, PRs marked `*(held …)*` are not (the hold decides).

- **#2000**: build(deps): bump jsonschema from 0.63.2 to 0.64.1

## Proposed

Issues carrying `loom:curated`.

- **#926**: CUDA f32 matmul runs as TF32 on Ampere+: matrix-free driven COCG stagnates on A100 (audit remaining f32 matmul sites) *(curated)* *(held)*
- **#1083**: [conformal v5] New experiments for conformal-antenna-diffopt v5 (umbrella) *(curated)*
- **#1086**: [conformal v5] E3: Dense S11 sweep plus radiated/dissipated power balance for initial and optimized designs *(curated)* *(held)*
- **#1090**: [conformal v5] E5b: Meep dielectric-density optimization of the substrate (structured-grid optimizer vs GEODE) *(curated)* *(held)*
- **#1237**: Resolve remaining archive and parser dependency security advisories *(curated)* *(held)*
- **#1255**: [#1251 P1b] Layout schema v2 for IC stacks — holes, 45°, via nets, finite-σ shells, SG13G2 stackup import *(curated)*
- **#1299**: mshio: error Display dumps unbounded hex of remaining input *(curated)*
- **#1428**: Meep R2.5/R5 Spot runs on the optimized E4 geometry with harness v3 (split from #1427) *(curated)* *(held)*
- **#1581**: [#1537 P4c-4] Design A: p=2 re-centre and Palace Floquet cross-check *(curated)* *(held)*
- **#1626**: Bring CHANGELOG [Unreleased] up to date with features merged since v0.9.0 *(curated)*
- **#1929**: capability: Palace at the vendored pin on a fleet host, blocks the #1581 cross-check *(curated)* *(held)*
- **#2006**: Design A driver: MMA loop at p=2 from a recorded design, with a per-iteration checkpoint *(curated)*

## Proposed (Architect / Hermit)

_None._

## Epics

- **#546**: Epic: distributed EM solve over NVLink GPU clusters — domain decomposition + distributed sparse Krylov (tensor-compilation scale thesis, Leg 3)
- **#836**: Epic: higher-order accuracy — p=2 Nédélec through driven/eigen/ports/CLI (v0.9.0)
- **#841**: Epic: differentiable EDA — sensitivities through ports/materials/hybrid modes + geode optimize (v0.9.0)
- **#1251**: Epic: open-PDK IC flow — differentiable mm-wave passives on IHP SG13G2, calibrate + corners, taped out and measured
- **#1252**: Epic: wide-scan phased-array element by Floquet shape adjoint, measured in a waveguide simulator

## Backlog Balance

| Bucket | Count |
|------|-------|
| Operator merge-risk holds | 0 |
| Very important | 1 |
| Important | 4 |
| Ready (`loom:issue`, net of holds/building/open-linked-PRs) | 0 |
| In Progress (`loom:building`) | 3 |
| Held, no other bucket | 9 |
| PRs awaiting review | 3 |
| Approved PRs awaiting merge | 1 |
| Curated | 12 |
| Architect / Hermit proposals | 0 |
| Active epics | 5 |
<!-- guide:plan-body:end -->
