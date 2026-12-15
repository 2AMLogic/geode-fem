# Work Log Archive — 2026-10

Sections moved byte-for-byte from [WORK_LOG.md](../WORK_LOG.md) by `loom-daemon work-docs archive`.

### 2026-10-15

- **PR #1144**: Diagnose the Meep/GEODE bent-patch disagreement (#1088)
- **PR #1143**: Paper: conformal-antenna v6, the gradient advantage and the re-centred design
- **PR #1142**: Draft transmon paper v16 against the v15 Opus and Fable reviews
- **PR #1141**: Antenna: re-centre the 1.6 mm-probe copper design on the refined model; Palace p = 3 verified (#1134)
- **PR #1140**: Transmon paper v15: C_isl/C_Σ convention, h/2 mechanism, #1135 results
- **PR #1139**: Transmon: second refinement family on the final design; PRIMA trust-radius sensitivity (#1135)
- **PR #1138**: Palace-in-the-loop gradient-free baseline for the conformal antenna (#1130)
- **PR #1137**: Record matched-geometry Meep R4 run and R8 requirement (#1088)
- **PR #1136**: Draft transmon-benchmark v14: one run-count rule, h/2-only same-problem claim, remesh reconciliation
- **PR #1133**: Antenna v6 experiments: forward-model accuracy, curvature, efficiency, baselines, realizable feed (#1126)
- **PR #1132**: Draft transmon-benchmark v13: cross-check framing, controls in one environment, 17 pages
- **PR #1131**: Transmon v13 experiments: PRIMA on our Palace build, Palace-only Newton, second family on cv2 (#1129)
- **Issue #1134** (closed): Antenna: re-centre the copper design on the refined forward model (Palace p=3 verified)
- **Issue #1135** (closed): Transmon: second refinement family on the final geometry; PRIMA trust-radius sensitivity
- **Issue #1130** (closed): Antenna: Palace-in-the-loop gradient-free baseline (CMA-ES, BOBYQA) vs geode adjoint at matched budget
- **Issue #1126** (closed): Antenna v6 experiments: forward-model accuracy, curvature, efficiency, baselines, realizable feed
- **Issue #1129** (closed): Transmon v13 experiments: PRIMA on our Palace build, Palace-only Newton, second convergence check on final design

### 2026-10-14

- **PR #1128**: Draft transmon-benchmark v12: gradient-free controls, AMR and family checks, model-dependent cap
- **PR #1127**: Transmon v12 controls: gradient-free Newton ties the geode-gradient 3 runs; Palace AMR extrapolates to 4.455 GHz below the cap; h/2 spread is refinement scheme (#1123)
- **PR #1125**: Draft conformal-antenna-diffopt v5: copper-only 2.4 GHz patch on a fixed 1.6 mm board
- **PR #1124**: [conformal v5] E4c gate G2: copper-only patch on a fixed 1.6 mm board, -10 dB across the ISM band with p = 2 on L1 (94.9 MHz)
- **PR #1122**: [conformal v5] E4b gate G2: L2 re-optimization of the nested-DOF bent patch, verified on L3 and P2/L1 (non-uniform-thickness ablation)
- **PR #1121**: Draft transmon-benchmark v11: operator rulings of 2026-10-13
- **PR #1119**: Draft transmon-benchmark v10 around the converged DeviceLayout cross-check
- **PR #1111**: DeviceLayout.jl SingleTransmon re-optimization with geode's tensor-eps shape gradient: DL's criterion in 3 Palace runs (PRIMA 9), converged 3.0/4.0 GHz design (#1092 part 2)
- **Issue #1123** (closed): [transmon v12] Gradient-free Newton control, Palace adaptive-refinement check, mesh-family spread, cap tier data
- **Issue #1108** (closed): Flaky test: empty_ports_equals_portless_matched_upml_gradient compares floats bit-exactly
- **Issue #1120** (closed): [conformal v5] E4c: Fixed 1.6 mm board — optimize only the etched copper (outline, feed inset, in-plane slots), verify on L3/P2
- **Issue #1103** (closed): [conformal v5] E4b: Re-optimize the nested-DOF design on L2, verify at L3 and P2 (gate G2)
- **Issue #1092** (closed): [transmon v10] Cross-check DeviceLayout's initial geometry (4.14 GHz) and reproduce its published two-parameter optimization (3.005/3.982 GHz)
