# Work Log Archive — 2026-10

Sections moved byte-for-byte from [WORK_LOG.md](../WORK_LOG.md) by `loom-daemon work-docs archive`.

### 2026-10-25

- **PR #1268**: Papers: corresponding author (antenna v13, transmon v24, motor v23)
- **Issue #659** (closed): ops(paper): publish conformal-antenna-diffopt on Zenodo — v5 revision, human read-through, then Publish (draft deposit 21480892)
- **Issue #593** (closed): ops(paper): publish transmon-benchmark on Zenodo — fix #763 claim, resolve TODO(operator) markers, coauthor sign-off, then Publish

### 2026-10-24

- **PR #1250**: fix(security): replace legacy ZIP backends and update Tokio
- **Issue #1249** (closed): fix(security): integrate ZIP compatibility fixes and Tokio update

### 2026-10-23

- **PR #1248**: fix: update Ratatui core to remove vulnerable LRU
- **PR #1246**: papers/README: rows for the flow-revised versions
- **PR #1244**: Antenna paper v12: reorder and gloss for reading flow
- **PR #1245**: Transmon paper v23: reading-flow revision
- **PR #1243**: Motor paper v22: reading-flow revision of v21
- **PR #1242**: Motor paper v21: coarse/validation simulation terminology and future work
- **PR #1240**: fix(security): remove lexical backend from Gmsh parser
- **PR #1238**: fix(security): patch compatible Rust dependencies
- **PR #1235**: Papers: short titles (antenna v11, transmon v22, motor v20)
- **Issue #1247** (closed): fix(security): update Ratatui core to remove vulnerable LRU
- **Issue #1239** (closed): Replace the Gmsh lexical backend while preserving numeric input compatibility
- **Issue #1236** (closed): Patch current TLS and RustSec lockfile findings

### 2026-10-22

- **PR #1234**: Papers: v1 Zenodo release versions (antenna v10, transmon v21, motor v19)
- **PR #1233**: Transmon paper v20: coauthor clarity revision
- **PR #1232**: Cargo.lock: bump rustls-webpki and webpki-roots (patch)
- **PR #1230**: Transmon paper v19: reader-clarity revision and coauthor
- **PR #1229**: Motor paper v18: reader-clarity revision and coauthor
- **PR #1228**: Antenna paper v9: address reader feedback (terminology, geometry diagram, ISM claim)
- **PR #1227**: Motor paper v17: v16 audit fixes, complete raw-trace archive (audit 0 critical)
- **PR #1226**: Motor paper v11–v16: FD-SLSQP ablations (cold + warm), reviews 42/40

### 2026-10-21

- **PR #1225**: Motor exp 2c: method F_w (slsqp_fd_warm), base-started FD stencils + L1 accuracy gate (#1224)
- **PR #1223**: Motor exp 2b: FD step sweep diagnostic, the L1 SW3 miss is truncation (#1218)
- **PR #1222**: Motor exp 2b: fd_gradient_check --level 1 and the L1 F-gradient record (#1218)
- **PR #1220**: Motor exp 2b: FD-ablation selection adapter over the verified copy (#1218)
- **PR #1219**: Motor exp 2b: method F slsqp_fd and the {A', F} ablation session (#1218, code)

### 2026-10-20

- **PR #1216**: Motor paper v10: figure-vision and citation-source fixes
- **PR #1171**: Motor paper: interface truncation, candidate validation and verified gradients (v6)
- **PR #1215**: Motor paper v7–v9: matched optimization study and final refinement
- **PR #1211**: Four-boot closed capture after the refused B2 (systemd 255 journalctl boot ID fix)
- **Issue #1185** (closed): Motor exp 2: matched optimizer comparison (scalar vs scalar+groups) with frozen validation margins

### 2026-10-19

- **PR #1209**: Capture: attest a closed motor study across documented reboots
- **PR #1207**: Motor optimization: execute and audit frozen final refinements
- **Issue #1203** (closed): Motor optimization: select and refine final representatives and target crossings

### 2026-10-18

- **PR #1206**: Add L0 motor baselines and durable main-study execution
- **PR #1204**: Motor exp 2 amendment 7: geometry domain, method safeguards, mesh repair, 120-FE budget (#1201, #1197)
- **PR #1200**: Motor exp 2 pilot: 36 runs, feasibility/budget only (#1198)
- **PR #1196**: Motor exp 2: optimizer harness (SLSQP / COBYQA / calibrated RBF surrogate) with charged validation (#1195)
- **PR #1194**: Motor exp 2 prerequisites: h93 validation mode, frozen spaces, acceptance evaluator, cost ledger, θ0 anchor (#1193)
- **Issue #1202** (closed): Exp 2 amendment 8: paired L0 physical comparators and common-validation diagnostics
- **Issue #1197** (closed): Exp 2 harness: bind the initial-set gate edge and aborted_request recording in tests (K2/K4 from #1196 review)
- **Issue #1201** (closed): Exp 2 amendment 7: geometry-domain constraints, method safeguards, mesh repair, 120-FE budget (motor paper)
- **Issue #1198** (closed): Experiment 2 pilot: 36 runs, feasibility/budget only (motor paper, #1185)
- **Issue #1195** (closed): Experiment 2 optimizer harness: SLSQP / COBYQA / calibrated surrogate with charged validation (motor paper)
- **Issue #1193** (closed): Motor exp 2 prerequisites: h93 validation mode, frozen 8 / 8+10 design spaces, acceptance evaluator and cost ledger

### 2026-10-17

- **PR #1190**: Shape adjoint: guard the Arkkio torque against bands that left their annulus (#1183)
- **PR #1192**: Motor design loop: quality-triggered remesh-and-transfer (#1184)
- **PR #1191**: Motor exp 3: ICEM reference IGA refinement under Octave resolves the cogging-amplitude gap
- **PR #1182**: Motor exp 1: validate the optimization target (refinement, coupling, angle grid, withheld currents) at θ0 and Opt120
- **PR #1180**: M4 prep: ICEM control-point design space (18 rotor + 37 stator) with gradients; Opt120 on a moved mesh
- **PR #1178**: ICEM design gradients dJ/dθ for all 12 parameters: FD/Taylor validation at both designs (#1177)
- **PR #1176**: ICEM design parametrization as fixed-topology node motion + optimized-design forward check (#1173)
- **PR #1175**: M3b: discrete shape adjoint of nonlinear sector torque (mean and ripple) w.r.t. node coordinates
- **PR #1172**: M2: harmonic-truncated rotor-stator coupling explains the ICEM load-ripple gap (#1170)
- **PR #1169**: ICEM initial design forward torque reproduction: L0-L3 vs saved reference (#1168)
- **PR #1167**: Orientation-independent P1 magnetization load; accept clockwise triangles (#1166)
- **PR #1164**: [motor paper M2] ICEM initial geometry: NURBS export to tagged gmsh 60-degree sector mesh family
- **Issue #1183** (closed): Shape adjoint: guard both-band Arkkio torque when rotor offsets change the inner gap band
- **Issue #1184** (closed): Motor: quality-triggered remesh-and-transfer when moved meshes degrade (M4/M5 prerequisite)
- **Issue #1189** (closed): Motor exp 3: reference IGA refinement to resolve the 12.9% cogging-amplitude gap (Octave + GeoPDEs)
- **Issue #1181** (closed): Motor exp 1: validate the optimization target — angular/spatial/harmonic refinement at θ0 and Opt120, withheld currents
- **Issue #1179** (closed): M4 prep: ICEM free-form control-point design space (18 rotor + 37 stator) with gradients; reproduce Opt120 on a moved mesh
- **Issue #1177** (closed): M3c: ICEM design gradients dJ/dθ for all parameters — FD/Taylor validation at initial and perturbed designs
- **Issue #1173** (closed): M3a: ICEM design parametrization as fixed-topology node motion + optimized-design forward check
- **Issue #1174** (closed): M3b: discrete shape adjoint of nonlinear sector torque (mean and ripple) w.r.t. node coordinates
- **Issue #1170** (closed): M2: harmonic-truncated rotor-stator coupling to explain the ICEM ripple gap
- **Issue #1168** (closed): [motor paper M2] ICEM initial design forward reproduction: torque waveforms at 0/0.5/1 current vs saved reference, L0-L3 convergence
- **Issue #1166** (closed): P1 assemble_magnetization_rhs uses signed area: clockwise triangles silently flip the PM load in the nonlinear path
- **Issue #1162** (closed): [motor paper M2] ICEM reference motor initial geometry: NURBS export → tagged gmsh 60° sector mesh family

### 2026-10-16

- **PR #1165**: [motor paper M2] Antiperiodic sector constraints + conforming sliding band (#1161)
- **PR #1163**: M27 table in TabulatedBhLaw: integration test + measured diff vs MATLAB pchip (#1160)
- **PR #1159**: [motor paper M1] Nonlinear B-H scalar magnetostatics: consistent-tangent Newton, Brauer + monotone-table laws
- **PR #1158**: Establish third-paper motor study and reproducible ICEM reference data
- **PR #1156**: Paper: conformal-antenna v8, text revision against the v7 reviews
- **PR #1155**: Draft transmon paper v18 against the v17 Opus and Fable reviews
- **PR #1154**: Paper: conformal-antenna v7, tuned baselines, scaling and the design-C checks
- **PR #1153**: Meep harness v2 and the corrected R2.5/R5 matched ladder (#1146)
- **PR #1152**: Draft transmon paper v17 against the v16 Opus, Fable and Codex reviews
- **PR #1150**: Antenna: tuned gradient-free baselines and solve-count scaling vs parameter count (#1147)
- **PR #1151**: Transmon: grounded-box C_Σ bound (T6) and AMR on the final design (T7)
- **PR #1149**: Antenna design C: port-free eigenmode, efficiency, p = 2 rim refinement and an FD-gradient control (#1148)
- **Issue #1161** (closed): [motor paper M2] Antiperiodic sector constraints + conforming sliding-band rotation for 2-D nonlinear magnetostatics
- **Issue #1160** (closed): [motor paper] M27 B-H table in TabulatedBhLaw: integration test + measured difference vs reference MATLAB pchip
- **Issue #1157** (closed): [motor paper M1] Nonlinear B-H scalar magnetostatics: consistent-tangent Newton, Brauer + monotone-table laws, Ampère saturated-iron oracle
- **Issue #1146** (closed): Meep: fix the harness metal/gap/port discretization and run a corrected R2.5/R5 matched ladder
- **Issue #1147** (closed): Antenna: tuned gradient-free baselines (NEWUOA npt, CMA-ES sigma/full) and solve-count scaling vs parameter count
- **Issue #1145** (closed): Transmon: grounded-box upper bound (T6) and adaptive refinement on the final geometry (T7)
- **Issue #1148** (closed): Antenna: design C eigenmode/efficiency/p=2 refinement and a finite-difference-gradient control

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
