# Work Plan

Backlog snapshot generated from the current GitHub label state by the Loom Guide role. See [docs/ROADMAP.md](docs/ROADMAP.md) for project direction.
Everything between the markers below is regenerated; do not edit it by hand.

<!-- guide:plan-body:start -->
_Generated: 2026-12-25T09:16:21Z (snapshot; compare against live labels)_
## Operator Attention: Merge-Risk-Hold Pileup

Judge-approved PRs under a hold (`loom:blocked` or `loom:operator`) — a human merge decision, or the prerequisite shown, is missing.

_None._

## Very Important

`loom:very-important` (one counts per workspace); every stage takes these first.

_None._

## Important

`loom:important`; taken before unlabelled work.

- **#1581**: [#1537 P4c-4] Design A: p=2 re-centre and Palace Floquet cross-check
- **#1928**: [#1537 P4c-5] Design A: re-centre at p=2, the #1581 forward run misses the -4.50 dB gate *(held)*

## Ready

Human-approved issues (`loom:issue`) ready for implementation — excluding held (`loom:blocked`/`loom:operator`/`loom:frozen`), `loom:building`, and issues with an open linked PR (native admission `OPEN_PR`; listed under Issues with Open PRs).

- **#2054**: geode thermal / self-heating: report thermo-elastic stress from an optional stress section
- **#2057**: [#841 P4] Opt-in reduced-order S-parameter gradient with adjoint snapshots and an error indicator (library)
- **#2059**: Remove four uncalled geode-core methods (HcurlSpace DOF counts, error_bracket, TransientScheme::newmark)
- **#2060**: Share one _deterministic_arpack_kwargs across the four reference eigensolve modules

## Issues with Open PRs (Not Dispatchable)

`loom:issue` issues an open linked PR already holds — native admission would refuse them (`OPEN_PR`); listed with the PR and its stage, not counted above.

_None._

## In Progress

Issues currently being built (`loom:building`).

- **#1299**: mshio: error Display dumps unbounded hex of remaining input
- **#2006**: Design A driver: MMA loop at p=2 from a recorded design, with a per-iteration checkpoint
- **#2055**: geode self-heating: report electromigration lifetime and Blech margin per line
- **#2056**: geode conduction: gradient of the conductance matrix with respect to region conductivity

## PRs Awaiting Review

PRs waiting on Judge (`loom:review-requested`).

- **#1313**: fix: cap hex dump in mshio parse error Display *(held)*
- **#2061**: feat(cli): report electromigration lifetime and Blech margin per line in self-heating

## Approved (Awaiting Merge)

PRs that passed review (`loom:pr`); unmarked PRs are queued for Champion auto-merge, PRs marked `*(held …)*` are not (the hold decides).

_None._

## Proposed

Issues carrying `loom:curated`.

- **#1083**: [conformal v5] New experiments for conformal-antenna-diffopt v5 (umbrella) *(curated)*
- **#1086**: [conformal v5] E3: Dense S11 sweep plus radiated/dissipated power balance for initial and optimized designs *(curated)* *(held)*
- **#1090**: [conformal v5] E5b: Meep dielectric-density optimization of the substrate (structured-grid optimizer vs GEODE) *(curated)* *(held)*
- **#1237**: Resolve remaining archive and parser dependency security advisories *(curated)* *(held)*
- **#1299**: mshio: error Display dumps unbounded hex of remaining input *(curated)*
- **#1428**: Meep R2.5/R5 Spot runs on the optimized E4 geometry with harness v3 (split from #1427) *(curated)* *(held)*
- **#1581**: [#1537 P4c-4] Design A: p=2 re-centre and Palace Floquet cross-check *(curated)*
- **#2006**: Design A driver: MMA loop at p=2 from a recorded design, with a per-iteration checkpoint *(curated)*
- **#2054**: geode thermal / self-heating: report thermo-elastic stress from an optional stress section *(curated)*
- **#2055**: geode self-heating: report electromigration lifetime and Blech margin per line *(curated)*
- **#2056**: geode conduction: gradient of the conductance matrix with respect to region conductivity *(curated)*
- **#2057**: [#841 P4] Opt-in reduced-order S-parameter gradient with adjoint snapshots and an error indicator (library) *(curated)*

## Proposed (Architect / Hermit)

- **#2060**: Share one _deterministic_arpack_kwargs across the four reference eigensolve modules *(hermit)*

## Epics

- **#546**: Epic: distributed EM solve over NVLink GPU clusters — domain decomposition + distributed sparse Krylov (tensor-compilation scale thesis, Leg 3)
- **#836**: Epic: higher-order accuracy — p=2 Nédélec through driven/eigen/ports/CLI (v0.9.0)
- **#841**: Epic: differentiable EDA — sensitivities through ports/materials/hybrid modes + geode optimize (v0.9.0)
- **#1251**: Epic: open-PDK IC flow — differentiable mm-wave passives on IHP SG13G2, calibrate + corners, taped out and measured *(held)*
- **#1252**: Epic: wide-scan phased-array element by Floquet shape adjoint, measured in a waveguide simulator

## Backlog Balance

| Bucket | Count |
|------|-------|
| Operator merge-risk holds | 0 |
| Very important | 0 |
| Important | 2 |
| Ready (`loom:issue`, net of holds/building/open-linked-PRs) | 4 |
| In Progress (`loom:building`) | 4 |
| Held, no other bucket | 8 |
| PRs awaiting review | 2 |
| Approved PRs awaiting merge | 0 |
| Curated | 12 |
| Architect / Hermit proposals | 1 |
| Active epics | 5 |
<!-- guide:plan-body:end -->
