//! Issue #1578 (Epic #1252 Phase 4c, child 1 of #1537): the lumped-feed
//! `Γ_active` adjoint and the Design A min-max driver.
//!
//! Four checks, in the order they establish the chain:
//!
//! 1. **Finite differences on the adjoint.** `floquet_edge_gamma_vjp` vs a
//!    central difference of `|Γ|²` on the scaled baseline cell at one
//!    oblique grid point, over a 5-parameter design: the four outline
//!    columns of a one-coefficient-per-edge `FloquetElementParam` plus the
//!    superstrate `ε′`. The right and left columns both move the feed-edge
//!    nodes, which is the case the earlier spec wrongly wanted fenced off.
//! 2. **The baseline reproduces.** At zero outline displacement with the
//!    superstrate fixed at the baseline `ε′ = 2.0`, the driver's `|Γ|` at
//!    the three `RECORDED_SUB` points of `tcda_baseline.rs` matches the
//!    recorded dB within 0.05 dB — i.e. the millimetre scale did not change
//!    the physics.
//! 3. **An inverted mesh is an error.** A large enough outline displacement
//!    folds tets; `values()` must return an `EvalError`, not a number.
//! 4. **MMA moves the worst case down.** A few iterations on a reduced grid
//!    lower the worst-case `|Γ|` and keep the trace and gap constraints
//!    feasible.
//! 5. **The recorded Design A run reproduces** (#1579). The committed
//!    `benchmarks/tcda_design/results.toml` — written by
//!    `examples/tcda_design_run.rs`, the hours-long full run — is re-solved
//!    at three of its fifty points, including the recorded worst one,
//!    within the same 0.05 dB. The record is read, never restated here, so
//!    the pin cannot drift from the number the README quotes.
//! 6. **The p=2 re-solve of that design (#1581).** Without a solve: the
//!    cell follows the element order through the mask, the feed edge's
//!    Whitney DOF and the assembly; the committed p=2 journal is a sweep of
//!    the recorded design on the recorded grid; the p=2 record's tables,
//!    shift and gate follow from that journal and the p=1 record; and the
//!    headline numbers are restated in one place, so a re-solve that moves
//!    them fails a test instead of only rewriting the record. The solve
//!    itself is a separate `#[ignore]`d pin: one p=2 factorization of this
//!    mesh takes about 130 s and 25 GB of RAM at peak.
//! 7. **The p=2 adjoint through the driver (#2006).** `TcdaDesign::gradient`,
//!    the call the restartable MMA loop makes, against central differences
//!    of `TcdaDesign::values` at p=2 — at an oblique point, at a design with
//!    a nonzero feed-moving column, to the p=1 tolerances. `#[ignore]`d:
//!    ten p=2 factorizations.
//!
//! The direct solves are release-only, like `tcda_baseline.rs`.

#[path = "common/periodic_fixtures.rs"]
mod fixtures;
#[path = "common/tcda_baseline.rs"]
mod tcda_baseline;
#[path = "common/tcda_design.rs"]
mod tcda_design;

use std::f64::consts::PI;

use faer::c64;

use geode_core::assembly::hcurl_space::HcurlSpace;
use geode_core::driven::floquet_sensitivity::{
    FloquetDesign, FloquetGeometry, FloquetSensitivityError, FloquetSensitivityOptions,
    floquet_edge_gamma_vjp,
};
use geode_core::driven::s_sensitivity::{MaterialDesign, SParam, ShapeDesign};
use geode_core::elements::ElementOrder;
use geode_core::shape::floquet_element::{ElementGeometry, FloquetElementParam, StackLayer};
use geode_optimize::{Bounds, MinMaxPoints, Mma, MmaOptions, Objective, Optimizer, StopCriteria};

use tcda_baseline::{
    RECORDED as P, ScanGrid, Z_REF, build_cell_scaled, build_parts, build_parts_ordered,
};
use tcda_design::{
    ConstrainedEpigraph, MM_PER_UNIT, ParamSpec, ScanPoint, TcdaDesign, grid_points,
};

/// Recorded `|Γ|` (dB) at the sub-grid points, `(ω/π, θ°, φ°, dB)`: the
/// same three points `tcda_baseline.rs` asserts.
const RECORDED_SUB: [(f64, f64, f64, f64); 3] = [
    (1.0, 0.0, 0.0, -10.48),
    (1.1, 60.0, 0.0, -5.68),
    (1.1, 60.0, 90.0, -3.50),
];
/// Tolerance on the recorded dB values.
const TOL_DB: f64 = 0.05;

/// A one-coefficient-per-edge parameterization of the scaled element: four
/// outline columns (right, left, top, bottom), no material block.
fn outline_param(geo: ElementGeometry) -> FloquetElementParam {
    FloquetElementParam::new(geo, vec![], 1, 4, 20.0).expect("the scaled element is well formed")
}

/// `ElementGeometry` of the scaled baseline element.
fn element_geometry(parts: &tcda_baseline::BaselineParts) -> ElementGeometry {
    let g = parts.geom;
    ElementGeometry {
        period: [g.pitch, g.pitch],
        z_range: [0.0, g.h_top],
        z_copper: g.h_dip,
        patch_x: g.patch_x,
        patch_y: g.patch_y,
    }
}

// ------------------------------------------------------------------ 1. FD

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "direct solves are slow in debug; runs in release CI"
)]
fn edge_gamma_vjp_matches_central_differences_at_an_oblique_point() {
    // The scaled element, in millimetres.
    let c = build_cell_scaled(&P, MM_PER_UNIT);
    let parts = &c.parts;
    let param = outline_param(element_geometry(parts));
    assert_eq!(param.n_params(), 4, "four outline columns");
    let columns = param.outline_columns(&parts.mesh);

    // Five parameters: the superstrate ε′ first (the adjoint's own column
    // order), then right, left, top, bottom. Built directly, because the
    // baseline's ε′ = 2.0 superstrate slab is 3.75 mm thick and so is not a
    // STANDARD_STACK layer at any stock thickness: the gradient is still
    // well defined, only the stack *constraint* needs a real laminate.
    let layer_of_tet: Vec<Option<usize>> = parts
        .superstrate
        .iter()
        .map(|&inside| inside.then_some(0))
        .collect();
    let design = FloquetDesign {
        material: Some(
            MaterialDesign::from_regions(layer_of_tet, vec!["superstrate".into()])
                .unwrap()
                .with_components(true, false),
        ),
        shape: Some(
            ShapeDesign::from_columns(
                columns.clone(),
                vec![
                    "right0".into(),
                    "left0".into(),
                    "top0".into(),
                    "bottom0".into(),
                ],
            )
            .unwrap(),
        ),
    };
    let n_params = 5;

    // One oblique grid point of the Phase-4 grid (the recorded H-plane
    // worst case), at the mesh's own ω.
    let (omega_n, theta, phi) = (1.1 * PI, 60f64.to_radians(), PI / 2.0);
    let omega = parts.omega_of(omega_n);

    // The feed-edge nodes DO move under the right and left columns: that is
    // the verified correction this issue carries, so assert it rather than
    // assume it (the weight is small, ~0.017 on this mesh).
    let feed_nodes = {
        let edges = parts.mesh.edges();
        edges[parts.feed_edge]
    };
    for (col, name) in [(0usize, "right0"), (1, "left0")] {
        let moved = feed_nodes
            .iter()
            .map(|&nd| columns[col][nd as usize][0].abs())
            .fold(0.0_f64, f64::max);
        assert!(
            moved > 1e-6,
            "{name} must move a feed-edge node (got {moved:.3e}); this issue's \
             parameterization depends on that being differentiated, not fenced"
        );
    }

    // θ₀: the baseline element (zero displacement, ε′ = 2.0).
    let theta0: Vec<f64> = {
        let mut t = vec![0.0; n_params];
        t[0] = P.eps_sub;
        t
    };

    // `θ ↦ (nodes, eps)`: outline columns 0..4 live at θ[1..5].
    let morph = |th: &[f64]| -> (Vec<[f64; 3]>, Vec<c64>) {
        let mut nodes = parts.mesh.nodes.clone();
        for (ci, col) in columns.iter().enumerate() {
            let t = th[1 + ci];
            if t == 0.0 {
                continue;
            }
            for (nd, v) in col.iter().enumerate() {
                for k in 0..3 {
                    nodes[nd][k] += t * v[k];
                }
            }
        }
        let eps: Vec<c64> = parts
            .superstrate
            .iter()
            .map(|&inside| c64::new(if inside { th[0] } else { 1.0 }, 0.0))
            .collect();
        (nodes, eps)
    };

    let gamma_sq = |th: &[f64]| -> f64 {
        let (nodes, eps) = morph(th);
        let cell = parts.assemble(&nodes, &eps).unwrap();
        let z = cell
            .edge_scan_impedance(omega, theta, phi, parts.feed_edge)
            .unwrap();
        let zr = c64::new(Z_REF, 0.0);
        ((z - zr) / (z + zr)).norm_sqr()
    };

    // The adjoint at θ₀.
    let (nodes0, eps0) = morph(&theta0);
    let cell0 = parts.assemble(&nodes0, &eps0).unwrap();
    let mut mesh0 = parts.mesh.clone();
    mesh0.nodes.copy_from_slice(&nodes0);
    let n0 = cell0.factorization_count();
    let geo0 = FloquetGeometry {
        mesh: &mesh0,
        map: &parts.map,
        eps_r: &eps0,
        sigma: None,
    };
    let vjp = floquet_edge_gamma_vjp(
        &cell0,
        &geo0,
        omega,
        theta,
        phi,
        parts.feed_edge,
        Z_REF,
        &design,
        &FloquetSensitivityOptions::default(),
    )
    .unwrap();
    assert_eq!(vjp.grad.len(), n_params);
    assert_eq!(
        vjp.params,
        vec![
            SParam::EpsPrime { region: 0 },
            SParam::Shape { column: 0 },
            SParam::Shape { column: 1 },
            SParam::Shape { column: 2 },
            SParam::Shape { column: 3 },
        ],
        "ε′ first, then the outline columns: the θ order of #1535"
    );
    // One factorization per (ω, θ, φ): the adjoint rides the forward LU.
    assert_eq!(vjp.n_factorizations, 1, "the adjoint shares the forward LU");
    assert_eq!(cell0.factorization_count() - n0, 1);
    assert_eq!(vjp.n_adjoint_solves, 1);

    // Γ of the adjoint is the forward Γ.
    let z_fwd = cell0
        .edge_scan_impedance(omega, theta, phi, parts.feed_edge)
        .unwrap();
    assert!(
        (vjp.z - z_fwd).norm() <= 1e-10 * z_fwd.norm().max(1e-30),
        "Z {} vs forward {z_fwd}",
        vjp.z
    );
    assert!(
        (vjp.objective - gamma_sq(&theta0)).abs() < 1e-12,
        "|Γ|² {} vs forward {}",
        vjp.objective,
        gamma_sq(&theta0)
    );
    eprintln!(
        "θ₀: Z = {:.6} |Γ|² = {:.6} ({:.2} dB)",
        vjp.z,
        vjp.objective,
        10.0 * vjp.objective.log10()
    );

    // Central differences. The ε′ step is dimensionless, the outline steps
    // are millimetres on a 13.5 mm cell.
    let steps = [1e-4, 2e-3, 2e-3, 2e-3, 2e-3];
    for i in 0..n_params {
        let h = steps[i];
        let mut up = theta0.clone();
        up[i] += h;
        let mut dn = theta0.clone();
        dn[i] -= h;
        let fd = (gamma_sq(&up) - gamma_sq(&dn)) / (2.0 * h);
        let ad = vjp.grad[i];
        let rel = (ad - fd).abs() / fd.abs().max(1e-30);
        eprintln!(
            "{:?}: AD {ad:.6e}  FD {fd:.6e}  rel {rel:.2e}",
            vjp.params[i]
        );
        assert!(
            fd.abs() > 1e-6,
            "{:?}: a vanishing derivative proves nothing (FD {fd:.3e})",
            vjp.params[i]
        );
        assert!(rel <= 5e-3, "{:?}: rel_err {rel:.3e} > 5e-3", vjp.params[i]);
    }
}

/// The remaining fence: a column that moves a **port-face** node is still
/// the typed error, not a silently wrong gradient. (A column that moves the
/// *feed* edge is legitimate and is exercised by the FD check above.)
#[test]
fn a_column_that_moves_a_port_node_is_still_a_typed_error() {
    let c = build_cell_scaled(&P, MM_PER_UNIT);
    let parts = &c.parts;
    // One column that lifts every node of the aperture port face.
    let mut col = vec![[0.0_f64; 3]; parts.mesh.n_nodes()];
    let tol = 1e-9 * MM_PER_UNIT;
    for (i, p) in parts.mesh.nodes.iter().enumerate() {
        if (p[2] - parts.geom.h_top).abs() < tol {
            col[i] = [0.0, 0.0, 1.0];
        }
    }
    assert!(
        col.iter().any(|v| v[2] != 0.0),
        "the aperture plane has nodes"
    );
    let design = FloquetDesign {
        material: None,
        shape: Some(ShapeDesign::from_columns(vec![col], vec!["lift".into()]).unwrap()),
    };
    let eps = parts.eps.clone();
    let err = floquet_edge_gamma_vjp(
        &c.cell,
        &FloquetGeometry {
            mesh: &parts.mesh,
            map: &parts.map,
            eps_r: &eps,
            sigma: None,
        },
        parts.omega_of(PI),
        0.0,
        0.0,
        parts.feed_edge,
        Z_REF,
        &design,
        &FloquetSensitivityOptions::default(),
    )
    .expect_err("moving a Floquet port face must be refused");
    match err {
        FloquetSensitivityError::ShapeMovesPinnedNode { what, .. } => {
            assert_eq!(what, "Floquet port face");
        }
        other => panic!("expected ShapeMovesPinnedNode, got {other}"),
    }
}

/// A non-positive `z_ref` is rejected rather than producing a pole.
#[test]
fn a_non_positive_reference_impedance_is_refused() {
    let c = build_cell_scaled(&P, MM_PER_UNIT);
    let parts = &c.parts;
    let param = outline_param(element_geometry(parts));
    let design = FloquetDesign {
        material: None,
        shape: Some(
            ShapeDesign::from_columns(
                param.outline_columns(&parts.mesh),
                (0..4).map(|i| format!("c{i}")).collect(),
            )
            .unwrap(),
        ),
    };
    let eps = parts.eps.clone();
    for bad in [0.0, -0.15, f64::NAN] {
        assert!(
            floquet_edge_gamma_vjp(
                &c.cell,
                &FloquetGeometry {
                    mesh: &parts.mesh,
                    map: &parts.map,
                    eps_r: &eps,
                    sigma: None,
                },
                parts.omega_of(PI),
                0.0,
                0.0,
                parts.feed_edge,
                bad,
                &design,
                &FloquetSensitivityOptions::default(),
            )
            .is_err(),
            "z_ref = {bad} must be refused"
        );
    }
}

// ------------------------------------------------- 2. baseline reproduction

/// The driver at **zero outline displacement with the superstrate at the
/// baseline `ε′ = 2.0`** reproduces the recorded numbers. Not at
/// `initial_theta()` with a layer declared: `initial_theta` puts a layer's
/// `ε′` at its laminate midpoint and the lowest `STANDARD_STACK` range
/// starts at 2.97 (RO3003), so no standard layer can sit at 2.0. The run
/// therefore declares **no** material layers and keeps the baseline stack.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "direct solves are slow in debug; runs in release CI"
)]
fn baseline_reproduces_at_zero_displacement_and_eps_2() {
    // One single-point grid per recorded point: the driver's grid is the
    // full Cartesian product, so three separate drivers cost three solves
    // where one three-by-three-by-three grid would cost twenty-seven.
    for (w, th, ph, want) in RECORDED_SUB {
        let grid = ScanGrid {
            omegas: vec![w * PI],
            thetas: vec![th.to_radians()],
            phis: vec![ph.to_radians()],
        };
        let mut d = TcdaDesign::new(&P, MM_PER_UNIT, ParamSpec::default(), Z_REF, &grid).unwrap();

        // The scale is what makes the 0.15 mm limits meaningful: assert the
        // element really is a millimetre-scale PCB cell.
        let g = d.parts().geom;
        assert!(
            (g.pitch - 0.9 * MM_PER_UNIT).abs() < 1e-9,
            "pitch {} mm",
            g.pitch
        );
        assert!(
            (13.0..14.0).contains(&g.pitch),
            "a 10 GHz TCDA cell should be ~13.5 mm, got {}",
            g.pitch
        );
        assert!(
            (d.parts().half_len - 0.39 * MM_PER_UNIT).abs() < 1e-9,
            "realized half-length {} mm",
            d.parts().half_len
        );

        // No material layers: θ₀ is all zeros and `dim` is the outline only.
        assert_eq!(d.dim(), 4);
        let theta0 = d.initial_theta();
        assert!(theta0.iter().all(|&v| v == 0.0), "{theta0:?}");

        // The baseline stack is untouched at θ₀.
        let (nodes, eps) = d.morph(&theta0).unwrap();
        assert_eq!(nodes, d.parts().mesh.nodes, "zero displacement");
        assert_eq!(eps, d.parts().eps, "the baseline superstrate");

        // The scaled baseline must also be manufacturable, or the whole
        // point of fixing a scale is lost.
        let cons = d.param().constraints(&theta0).unwrap();
        assert!(
            !cons.is_violated(),
            "the scaled baseline must be manufacturable: {:?} (max {:.4} mm)",
            cons.g,
            cons.max_violation()
        );

        let vals = MinMaxPoints::values(&mut d, &theta0).unwrap();
        assert_eq!(vals.len(), 1);
        let db = 10.0 * vals[0].log10();
        eprintln!("ω/π={w} θ={th}° φ={ph}°: {db:.2} dB (recorded {want})");
        assert!(
            vals[0].sqrt() <= 1.0 + 1e-6,
            "|Γ| > 1 at ω/π={w} θ={th}° φ={ph}°"
        );
        assert!(
            (db - want).abs() < TOL_DB,
            "ω/π={w} θ={th}° φ={ph}°: {db:.3} dB vs recorded {want} dB — the \
             millimetre scale changed the physics"
        );
    }
}

// ------------------------------------------------------- 3. inverted mesh

#[test]
fn an_inverted_morph_is_an_evaluation_error_not_a_number() {
    let grid = ScanGrid {
        omegas: vec![PI],
        thetas: vec![0.0],
        phis: vec![0.0],
    };
    let mut d = TcdaDesign::new(&P, MM_PER_UNIT, ParamSpec::default(), Z_REF, &grid).unwrap();
    let mut theta = d.initial_theta();
    // Push the right edge far past the cell wall: the taper's outboard
    // nodes cross each other and tets fold.
    theta[0] = 50.0 * d.parts().geom.pitch;
    let err = MinMaxPoints::values(&mut d, &theta)
        .expect_err("an inverted mesh must not produce a number");
    assert!(
        err.message.contains("inverted") || err.message.contains("degenerate"),
        "unhelpful message: {}",
        err.message
    );
    // `morph` is the gate, so the gradient path refuses the same design.
    assert!(d.morph(&theta).is_err());
    assert!(MinMaxPoints::gradient(&mut d, 0, &theta).is_err());
    // And a finite, modest displacement is still accepted.
    let mut ok = d.initial_theta();
    ok[0] = 0.05;
    assert!(d.morph(&ok).is_ok(), "a 0.05 mm step must stay valid");
}

#[test]
fn the_driver_rejects_a_multi_layer_stack_and_a_bad_z_ref() {
    let grid = ScanGrid {
        omegas: vec![PI],
        thetas: vec![0.0],
        phis: vec![0.0],
    };
    let two = vec![
        StackLayer {
            material: 3,
            thickness_mm: 0.5,
        },
        StackLayer {
            material: 3,
            thickness_mm: 0.5,
        },
    ];
    assert!(
        TcdaDesign::new(
            &P,
            MM_PER_UNIT,
            ParamSpec {
                layers: two,
                ..ParamSpec::default()
            },
            Z_REF,
            &grid
        )
        .is_err()
    );
    assert!(TcdaDesign::new(&P, MM_PER_UNIT, ParamSpec::default(), 0.0, &grid).is_err());
    let empty = ScanGrid {
        omegas: vec![],
        thetas: vec![],
        phis: vec![],
    };
    assert!(TcdaDesign::new(&P, MM_PER_UNIT, ParamSpec::default(), Z_REF, &empty).is_err());
}

// ------------------------------------------------------------ 4. MMA smoke

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "direct solves are slow in debug; runs in release CI"
)]
fn a_few_mma_iterations_lower_the_worst_case_and_stay_feasible() {
    // A reduced grid: the band-top worst scan angle in both planes (the
    // recorded worst case is the H-plane one). Two points, so two
    // factorizations per forward pass and one per gradient.
    let grid = ScanGrid {
        omegas: vec![1.1 * PI],
        thetas: vec![60f64.to_radians()],
        phis: vec![0.0, PI / 2.0],
    };
    let d = TcdaDesign::new(&P, MM_PER_UNIT, ParamSpec::default(), Z_REF, &grid).unwrap();
    let n = d.dim();
    assert_eq!(n, 4);
    let mut obj = ConstrainedEpigraph::new(d).unwrap();
    // 4 KS-folded geometric rows (trace x/y, gap x/y), no layer rows.
    assert_eq!(obj.n_element_constraints(), 4);
    assert_eq!(obj.n_constraints(), 2 + 4);

    let theta0 = vec![0.0; n];
    let d0 = obj.initial_design(&theta0).unwrap();
    let worst0 = d0[n];
    eprintln!(
        "θ₀: worst |Γ|² = {worst0:.6} ({:.2} dB)",
        10.0 * worst0.log10()
    );

    // Outline displacements in millimetres; +-1 mm is well inside the
    // 13.5 mm cell and inside the tapers' validity.
    let mut lo = vec![-1.0; n];
    let mut hi = vec![1.0; n];
    lo.push(0.0);
    hi.push(4.0 * worst0.max(1e-3));
    let bounds = Bounds::new(lo, hi).unwrap();

    let mma = Mma::from_options(MmaOptions {
        stop: StopCriteria {
            max_iter: 6,
            ..Default::default()
        },
        ..Default::default()
    });
    let st = mma.minimize(&mut obj, &d0, &bounds).unwrap();
    let theta = st.x()[..n].to_vec();
    let t = st.x()[n];
    eprintln!(
        "after {} iters: t = {t:.6}, θ = {theta:?} ({:?})",
        st.progress.history.len(),
        st.progress.status
    );

    // The worst case went down (re-evaluated, not read off t).
    let ev = obj.evaluate(st.x()).unwrap();
    let worst = ev.constraints[..2]
        .iter()
        .map(|g| g + t)
        .fold(f64::NEG_INFINITY, f64::max);
    eprintln!(
        "worst |Γ|²: {worst0:.6} -> {worst:.6}  ({:.2} dB -> {:.2} dB)",
        10.0 * worst0.log10(),
        10.0 * worst.log10()
    );
    assert!(
        worst < worst0 - 1e-6,
        "MMA did not lower the worst case: {worst0:.6} -> {worst:.6}"
    );

    // ...and the manufacturability constraints are still feasible. The KS
    // fold never under-reports, so `≤ 0` on the folded rows is sound.
    let geom = &ev.constraints[2..];
    eprintln!("trace/gap rows at the optimum: {geom:?}");
    assert!(
        geom.iter().all(|&g| g <= 0.0),
        "trace/gap violated: {geom:?}"
    );
    let cons = obj.points().param().constraints_sampled(&theta).unwrap();
    assert!(
        !cons.is_violated(),
        "a sampled trace/gap constraint is violated: max {:.4} mm",
        cons.max_violation()
    );
}

// ------------------------------------------------- 5. #1579 run pin

/// The committed Design A run record (`benchmarks/tcda_design/results.toml`,
/// written by `examples/tcda_design_run.rs`).
fn design_record() -> toml::Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/tcda_design/results.toml");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("reading the #1579 run record at {}: {e}", path.display()));
    toml::from_str(&raw).expect("the #1579 run record is valid TOML")
}

fn num(v: &toml::Value, key: &str) -> f64 {
    v.get(key)
        .and_then(|x| x.as_float().or_else(|| x.as_integer().map(|i| i as f64)))
        .unwrap_or_else(|| panic!("{key} is not a number in the record"))
}

fn rec_f64(doc: &toml::Value, table: &str, key: &str) -> f64 {
    num(&doc[table], key)
}

/// The recorded per-point dB at `(ω/π, θ°, φ°)`, read out of the record's
/// own tables (rows `ω/π = 0.9..1.1`, columns `θ = 0,15,30,45,60`).
fn recorded_db(doc: &toml::Value, w: f64, theta_deg: f64, phi_deg: f64) -> f64 {
    let plane = if phi_deg == 0.0 {
        "table_e_plane_db"
    } else {
        "table_h_plane_db"
    };
    let row = ((w - 0.9) / 0.05).round() as usize;
    let col = (theta_deg / 15.0).round() as usize;
    doc["run"][plane][row][col]
        .as_float()
        .unwrap_or_else(|| panic!("[run].{plane}[{row}][{col}] is not a float"))
}

/// **The #1579 pin.** Rebuilds the driver with the recorded `n_edge`,
/// loads the committed final design vector, and re-solves three grid
/// points — including the recorded worst one — against the recorded
/// table, within the same `TOL_DB = 0.05` the baseline pin uses.
///
/// It also re-checks, without any solve, the two properties AC 2 of #1579
/// records: no tet inverts at the final design, and every #1535
/// manufacturability constraint is feasible there.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "direct solves are slow in debug; runs in release CI"
)]
fn the_recorded_design_run_reproduces_its_worst_case() {
    let doc = design_record();

    let n_edge = doc["design"]["n_edge"]
        .as_integer()
        .expect("[design].n_edge") as usize;
    let theta: Vec<f64> = doc["run"]["final_theta_mm"]
        .as_array()
        .expect("[run].final_theta_mm")
        .iter()
        .map(|v| v.as_float().expect("a float"))
        .collect();
    assert_eq!(
        theta.len(),
        4 * n_edge,
        "the record's design vector must be outline-only: 4*n_edge entries"
    );

    // A one-point grid is enough to build the driver; `gamma_at` takes an
    // arbitrary `ScanPoint`, so the pin re-solves exactly the points it
    // names rather than a whole Cartesian product.
    let grid = ScanGrid {
        omegas: vec![PI],
        thetas: vec![0.0],
        phis: vec![0.0],
    };
    let mut d = TcdaDesign::new(
        &P,
        MM_PER_UNIT,
        ParamSpec {
            layers: Vec::new(),
            n_edge,
            n_samples: 4,
            beta: 20.0,
        },
        Z_REF,
        &grid,
    )
    .expect("the recorded parameterization rebuilds");
    assert_eq!(d.dim(), theta.len(), "the record matches the driver's θ");

    // No solve: the mesh is valid and the design is manufacturable.
    let (nodes, _) = d
        .morph(&theta)
        .expect("the recorded design must morph without inverting a tet");
    let mut moved = d.parts().mesh.clone();
    moved.nodes.copy_from_slice(&nodes);
    let ratio = geode_core::shape::min_tet_volume_ratio(&d.parts().mesh, &moved);
    let recorded_ratio = rec_f64(&doc, "run", "min_tet_volume_ratio");
    assert!(
        (ratio - recorded_ratio).abs() < 1e-3,
        "min_tet_volume_ratio {ratio:.6} vs recorded {recorded_ratio:.6}"
    );
    let cons = d
        .param()
        .constraints_sampled(&theta)
        .expect("the sampled constraints");
    assert!(
        !cons.is_violated(),
        "the recorded design violates a #1535 trace/gap limit by {:.4} mm",
        cons.max_violation()
    );

    // Three points: the recorded worst case, broadside at band centre, and
    // the E-plane band-top scan — one from each regime the record tabulates.
    let wp = &doc["run"]["final_worst_point"];
    let worst = (
        num(wp, "omega_over_pi"),
        num(wp, "theta_deg"),
        num(wp, "phi_deg"),
    );
    let points = [worst, (1.0, 0.0, 0.0), (1.1, 60.0, 0.0)];

    let (cell, _, _) = d.assemble(&theta).expect("the recorded design assembles");
    let mut re_solved = Vec::new();
    for (w, th, ph) in points {
        let g = d
            .gamma_at(
                &cell,
                ScanPoint {
                    omega: w * PI,
                    theta: th.to_radians(),
                    phi: ph.to_radians(),
                },
            )
            .expect("the Floquet solve");
        let db = 20.0 * g.norm().log10();
        let want = recorded_db(&doc, w, th, ph);
        eprintln!("ω/π={w} θ={th}° φ={ph}°: {db:.2} dB (recorded {want:.2})");
        assert!(
            g.norm() <= 1.0 + 1e-6,
            "passivity: |Γ| = {} > 1 at ω/π={w} θ={th}° φ={ph}°",
            g.norm()
        );
        assert!(
            (db - want).abs() < TOL_DB,
            "ω/π={w} θ={th}° φ={ph}°: {db:.3} dB vs recorded {want:.3} dB"
        );
        re_solved.push(db);
    }

    // The recorded worst case is the worst of the three (it is the worst of
    // all fifty), so the headline number is pinned too.
    let worst_db = rec_f64(&doc, "run", "final_worst_db");
    let got = re_solved.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    assert!(
        (got - worst_db).abs() < TOL_DB,
        "recorded worst case {worst_db:.3} dB, re-solved {got:.3} dB"
    );

    // And the verdict the record states follows from that number.
    let baseline = rec_f64(&doc, "verdict", "baseline_worst_db");
    let improvement = rec_f64(&doc, "verdict", "improvement_db");
    assert!(
        (baseline - worst_db - improvement).abs() < 1e-9,
        "[verdict].improvement_db must be baseline_worst_db - final_worst_db"
    );
    let stated = doc["verdict"]["kill_criterion"]
        .as_str()
        .expect("[verdict].kill_criterion");
    let expect = if improvement < 1.0 { "kill" } else { "pass" };
    assert_eq!(
        stated, expect,
        "the recorded verdict must follow from the recorded improvement of {improvement:.2} dB"
    );
}
// ------------------------------------------------- 6. #1581 p=2 re-solve

/// A Design A benchmark file, parsed.
fn benchmark_toml(file: &str) -> toml::Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/tcda_design")
        .join(file);
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("reading the #1581 file {}: {e}", path.display()));
    toml::from_str(&raw)
        .unwrap_or_else(|e| panic!("the #1581 file {} is not valid TOML: {e}", path.display()))
}

/// The committed per-point journal of the p=2 forward re-solve
/// (`benchmarks/tcda_design/results_p2.points.toml`): what
/// `TCDA_DESIGN_FORWARD_FROM=… TCDA_DESIGN_ORDER=2` on the example appends
/// as each point is solved.
fn p2_journal() -> toml::Value {
    benchmark_toml("results_p2.points.toml")
}

/// The committed p=2 record (`benchmarks/tcda_design/results_p2.toml`),
/// written by that run once every point of the journal is there.
fn p2_record() -> toml::Value {
    benchmark_toml("results_p2.toml")
}

/// A float array field of a record, at `path`.
fn float_list(doc: &toml::Value, path: &[&str]) -> Vec<f64> {
    let mut v = doc;
    for key in path {
        v = &v[*key];
    }
    v.as_array()
        .unwrap_or_else(|| panic!("{} is not an array", path.join(".")))
        .iter()
        .map(|x| {
            x.as_float()
                .or_else(|| x.as_integer().map(|i| i as f64))
                .unwrap_or_else(|| panic!("{} holds a non-number", path.join(".")))
        })
        .collect()
}

/// The Phase-4 grid the Design A records tabulate, in the order
/// `tcda_baseline::max_gamma_active` walks it (`ω` outer, `φ` fastest).
fn phase4_points() -> Vec<ScanPoint> {
    grid_points(&ScanGrid::phase4(PI, 0.2, 5))
}

/// The journal's `Γ_active` per grid index (`None`: not journaled). Each
/// entry must sit on the Phase-4 grid at its own index, once.
fn journal_gamma(doc: &toml::Value) -> Vec<Option<c64>> {
    let grid = phase4_points();
    let mut out = vec![None; grid.len()];
    for entry in doc["points"]
        .as_array()
        .expect("the journal's [[points]] entries")
    {
        let k = entry["index"].as_integer().expect("a point index") as usize;
        let at = grid
            .get(k)
            .unwrap_or_else(|| panic!("journal point index {k} is off the grid"));
        assert!(out[k].is_none(), "grid point {k} is journaled twice");
        for (key, want) in [
            ("omega_over_pi", at.omega / PI),
            ("theta_deg", at.theta.to_degrees()),
            ("phi_deg", at.phi.to_degrees()),
        ] {
            assert!(
                (num(entry, key) - want).abs() < 1e-9,
                "journal point {k}: {key} = {}, grid point {k} has {want}",
                num(entry, key)
            );
        }
        out[k] = Some(c64::new(num(entry, "gamma_re"), num(entry, "gamma_im")));
    }
    out
}

/// The cell's H(curl) space follows the element order it is built for, at
/// every layer the p=2 re-solve goes through: the parts, the mask, the feed
/// edge's Whitney DOF and the assembled cell. No factorization — one p=2
/// factorization of this mesh is minutes, which is the `#[ignore]`d pin
/// below.
#[test]
fn the_benchmark_cell_follows_the_element_order_without_a_solve() {
    let p1 = build_parts(&P, MM_PER_UNIT);
    let p2 = build_parts_ordered(&P, MM_PER_UNIT, ElementOrder::P2);
    let space1 = HcurlSpace::build(&p1.mesh, ElementOrder::P1);
    let space2 = HcurlSpace::build(&p2.mesh, ElementOrder::P2);

    // The mask is the space's: `n_edges` at p=1, `2·n_edges + 2·n_faces`
    // at p=2.
    assert_eq!(p1.order, ElementOrder::P1);
    assert_eq!(p2.order, ElementOrder::P2);
    assert_eq!(p1.mask.len(), space1.n_dofs());
    assert_eq!(p2.mask.len(), space2.n_dofs());
    assert_eq!(p2.mask.len(), 2 * space2.n_edges() + 2 * space2.n_faces());
    assert!(
        p2.mask.len() > 4 * p1.mask.len(),
        "p=2 is the larger space: {} DOFs vs {}",
        p2.mask.len(),
        p1.mask.len()
    );

    // The order changes the space and nothing else: same mesh, same feed
    // edge (a mesh edge index), same materials, same aperture.
    assert_eq!(p1.feed_edge, p2.feed_edge);
    assert_eq!(p1.mesh.nodes, p2.mesh.nodes);
    assert_eq!(p1.eps, p2.eps);
    assert_eq!(p1.aperture, p2.aperture);

    // The feed's Whitney DOF is the edge's first DOF at both orders and is
    // free at both. At p=2 an edge index is no longer a DOF index, so the
    // p=1 check `mask[edge]` would read a different DOF.
    let [w1] = space1.edge_dofs(p1.feed_edge) else {
        panic!("one DOF per edge at p=1")
    };
    let w1 = *w1 as usize;
    assert_eq!(w1, p1.feed_edge);
    assert!(p1.mask[w1]);
    let [w2, q2] = space2.edge_dofs(p2.feed_edge) else {
        panic!("a (W, Q) pair per edge at p=2")
    };
    let (w2, q2) = (*w2 as usize, *q2 as usize);
    assert_ne!(w2, p2.feed_edge);
    assert!(p2.mask[w2], "the gap edge's Whitney DOF must be free");
    assert!(p2.mask[q2], "the gap edge's second DOF must be free");

    // Every p=2 edge and face is kept or eliminated as a whole, and an
    // edge's state is its state at p=1.
    for (e, kept_at_p1) in p1.mask.iter().enumerate() {
        let d = space2.edge_dofs(e);
        assert_eq!(
            p2.mask[d[0] as usize], p2.mask[d[1] as usize],
            "edge {e} is half eliminated"
        );
        assert_eq!(
            *kept_at_p1, p2.mask[d[0] as usize],
            "edge {e} changed its PEC state between p=1 and p=2"
        );
    }
    for f in 0..space2.n_faces() {
        let d = space2.face_dofs(f);
        assert_eq!(
            p2.mask[d[0] as usize], p2.mask[d[1] as usize],
            "face {f} is half eliminated"
        );
    }
    let eliminated = |m: &[bool]| m.iter().filter(|&&kept| !kept).count();
    assert!(eliminated(&p1.mask) > 0, "the ground plane is PEC");
    assert!(eliminated(&p2.mask) > eliminated(&p1.mask));

    // The driver passes the order through, and stays at p=1 by default.
    let grid = ScanGrid {
        omegas: vec![PI],
        thetas: vec![0.0],
        phis: vec![0.0],
    };
    let d1 = TcdaDesign::new(&P, MM_PER_UNIT, ParamSpec::default(), Z_REF, &grid).unwrap();
    let d2 = TcdaDesign::new_at_order(
        &P,
        MM_PER_UNIT,
        ParamSpec::default(),
        Z_REF,
        &grid,
        ElementOrder::P2,
    )
    .unwrap();
    assert_eq!(d1.order(), ElementOrder::P1);
    assert_eq!(d2.order(), ElementOrder::P2);
    assert_eq!(d1.parts().mask.len(), p1.mask.len());
    assert_eq!(d2.parts().mask.len(), p2.mask.len());

    // The recorded #1579 design assembles at p=2: the mask has the space's
    // length, its (W, Q) and (φ0, φ1) pairs agree, and the periodic
    // constraint accepts it. Assembly, no factorization.
    let doc = design_record();
    let theta = float_list(&doc, &["run", "final_theta_mm"]);
    let mut d = TcdaDesign::new_at_order(
        &P,
        MM_PER_UNIT,
        ParamSpec {
            layers: Vec::new(),
            n_edge: doc["design"]["n_edge"]
                .as_integer()
                .expect("[design].n_edge") as usize,
            n_samples: 4,
            beta: 20.0,
        },
        Z_REF,
        &grid,
        ElementOrder::P2,
    )
    .unwrap();
    let (cell, _, _) = d
        .assemble(&theta)
        .expect("the recorded design assembles at p=2");
    assert_eq!(cell.factorization_count(), 0);
    assert_eq!(cell.n_ports(), 1, "the aperture is the only Floquet port");
}

/// The committed p=2 points are a sweep of the recorded design on the
/// recorded grid: the journal names the p=1 record, carries its design
/// vector and grid, and every point sits on that grid at its own index, is
/// passive, and appears once. No solve.
#[test]
fn the_recorded_p2_points_belong_to_the_recorded_design_and_grid() {
    let doc = p2_journal();
    let p1 = design_record();

    assert_eq!(
        doc["meta"]["source_record"].as_str(),
        Some("benchmarks/tcda_design/results.toml")
    );
    assert_eq!(doc["meta"]["order"].as_integer(), Some(2));
    let grid = phase4_points();
    assert_eq!(num(&doc["meta"], "n_points") as usize, grid.len());
    assert_eq!(
        float_list(&doc, &["design", "final_theta_mm"]),
        float_list(&p1, &["run", "final_theta_mm"]),
        "the journal must re-solve the p=1 record's design vector"
    );

    // The journal's grid is the p=1 record's, and that is the Phase-4 grid
    // `phase4_points` walks.
    let phase4 = ScanGrid::phase4(PI, 0.2, 5);
    let axes: [(&str, Vec<f64>); 3] = [
        (
            "omega_over_pi",
            phase4.omegas.iter().map(|w| w / PI).collect(),
        ),
        (
            "theta_deg",
            phase4.thetas.iter().map(|t| t.to_degrees()).collect(),
        ),
        (
            "phi_deg",
            phase4.phis.iter().map(|p| p.to_degrees()).collect(),
        ),
    ];
    for (key, want) in axes {
        let journal = float_list(&doc, &["grid", key]);
        let record = float_list(&p1, &["grid", key]);
        assert_eq!(journal.len(), record.len(), "[grid].{key}");
        for (g, w) in journal.iter().zip(&record) {
            assert!((g - w).abs() < 1e-9, "[grid].{key}: {g} vs {w}");
        }
        for (p, w) in record.iter().zip(&want) {
            assert!(
                (p - w).abs() < 1e-9,
                "the p=1 record's [grid].{key} is not the Phase-4 grid: {p} vs {w}"
            );
        }
    }

    let gamma = journal_gamma(&doc);
    assert!(
        gamma.iter().any(Option::is_some),
        "the journal has no solved point"
    );
    for (k, g) in gamma.iter().enumerate() {
        if let Some(g) = g {
            assert!(
                g.norm() <= 1.0 + tcda_baseline::PASSIVITY_TOL,
                "journal point {k} is not passive: |Γ| = {}",
                g.norm()
            );
        }
    }
}

/// A record's two 5×5 tables, `(ω/π ascending, θ ascending)` per plane.
fn plane_tables(doc: &toml::Value) -> [Vec<Vec<f64>>; 2] {
    ["table_e_plane_db", "table_h_plane_db"].map(|plane| {
        doc["run"][plane]
            .as_array()
            .unwrap_or_else(|| panic!("[run].{plane}"))
            .iter()
            .map(|row| {
                row.as_array()
                    .expect("a table row")
                    .iter()
                    .map(|v| v.as_float().expect("a table cell"))
                    .collect()
            })
            .collect()
    })
}

/// The grid index of the table cell `(ω/π row, θ column, plane)`.
fn table_index(row: usize, col: usize, plane: usize) -> usize {
    (row * 5 + col) * 2 + plane
}

/// The committed p=2 record claims only what its sources imply: its tables
/// are the journal's points, its headline is the maximum of those tables,
/// and `[shift]` / `[gate]` follow from it and the p=1 record. No solve —
/// the solves are the journal's, pinned by the test above.
#[test]
fn the_recorded_p2_shift_follows_from_the_records_and_the_journal() {
    let p2 = p2_record();
    let p1 = design_record();
    let gamma = journal_gamma(&p2_journal());
    assert!(
        gamma.iter().all(Option::is_some),
        "the p=2 record exists, so every grid point must be journaled"
    );
    assert_eq!(p2["design"]["order"].as_integer(), Some(2));
    assert_eq!(num(&p2["grid"], "n_points"), 50.0);
    assert_eq!(
        p2["meta"]["points_journal"].as_str(),
        Some("results_p2.points.toml")
    );
    assert_eq!(
        float_list(&p2, &["run", "final_theta_mm"]),
        float_list(&p1, &["run", "final_theta_mm"]),
        "the p=2 record re-solves the p=1 design vector"
    );

    let [e2, h2] = plane_tables(&p2);
    let [e1, h1] = plane_tables(&p1);
    let round_db = 0.005;
    let round_2 = 0.015;

    // Every table cell is its journal point's `20·log10|Γ|`, to the cell's
    // two decimals.
    for (plane, table) in [&e2, &h2].iter().enumerate() {
        assert_eq!(table.len(), 5);
        for (row, cells) in table.iter().enumerate() {
            assert_eq!(cells.len(), 5);
            for (col, &cell) in cells.iter().enumerate() {
                let g = gamma[table_index(row, col, plane)].expect("journaled");
                let db = 20.0 * g.norm().log10();
                assert!(
                    (db - cell).abs() <= round_db + 1e-9,
                    "{plane}/{row}/{col}: {db:.4} dB vs recorded {cell}"
                );
            }
        }
    }

    // The headline is the worst cell, where the record says it is, and so
    // are the two plane worst cases.
    let worst_db = rec_f64(&p2, "run", "final_worst_db");
    let max_of = |t: &[Vec<f64>]| t.iter().flatten().fold(f64::MIN, |m, &v| m.max(v));
    assert!((max_of(&e2).max(max_of(&h2)) - worst_db).abs() < 1e-9);
    assert!((rec_f64(&p2, "run", "worst_e_plane_db") - max_of(&e2)).abs() < 1e-9);
    assert!((rec_f64(&p2, "run", "worst_h_plane_db") - max_of(&h2)).abs() < 1e-9);
    let worst_point = |doc: &toml::Value| {
        let wp = &doc["run"]["final_worst_point"];
        (
            num(wp, "omega_over_pi"),
            num(wp, "theta_deg"),
            num(wp, "phi_deg"),
        )
    };
    let (w, th, ph) = worst_point(&p2);
    assert!((recorded_db(&p2, w, th, ph) - worst_db).abs() < 1e-9);

    // Passive at every point.
    let max_abs = gamma.iter().flatten().fold(0.0_f64, |m, g| m.max(g.norm()));
    assert!(
        max_abs <= 1.0 + tcda_baseline::PASSIVITY_TOL,
        "|Γ| = {max_abs}"
    );
    assert_eq!(p2["run"]["passive"].as_bool(), Some(true));
    assert!((rec_f64(&p2, "run", "max_abs_gamma") - max_abs).abs() < 1e-6);

    // The shift: worst against worst, and the largest per-point change.
    let p1_worst = rec_f64(&p1, "run", "final_worst_db");
    assert!((rec_f64(&p2, "shift", "p1_worst_db") - p1_worst).abs() < 1e-9);
    assert!(
        (rec_f64(&p2, "shift", "worst_db") - (worst_db - p1_worst)).abs() <= round_2,
        "[shift].worst_db is not p=2 worst minus p=1 worst"
    );
    let same_point = {
        let (w1, th1, ph1) = worst_point(&p1);
        (w - w1).abs() < 1e-9 && (th - th1).abs() < 1e-9 && (ph - ph1).abs() < 1e-9
    };
    assert_eq!(
        p2["shift"]["worst_point_moved"].as_bool(),
        Some(!same_point),
        "[shift].worst_point_moved must follow from the two records' worst points"
    );
    let mut max_change = (0.0_f64, 0usize);
    for plane in 0..2 {
        for row in 0..5 {
            for col in 0..5 {
                let k = table_index(row, col, plane);
                let t1 = if plane == 0 { &e1 } else { &h1 };
                let db2 = 20.0 * gamma[k].unwrap().norm().log10();
                let change = (db2 - t1[row][col]).abs();
                if change > max_change.0 {
                    max_change = (change, k);
                }
            }
        }
    }
    assert!(
        (rec_f64(&p2, "shift", "max_abs_db") - max_change.0).abs() <= round_db,
        "[shift].max_abs_db is not the largest per-point change"
    );
    let mp = &p2["shift"]["max_abs_point"];
    for (key, want) in [
        ("omega_over_pi", phase4_points()[max_change.1].omega / PI),
        (
            "theta_deg",
            phase4_points()[max_change.1].theta.to_degrees(),
        ),
        ("phi_deg", phase4_points()[max_change.1].phi.to_degrees()),
    ] {
        assert!(
            (num(mp, key) - want).abs() < 1e-9,
            "[shift].max_abs_point.{key}: {} vs {want}",
            num(mp, key)
        );
    }

    // The gate is the recorded one, and the verdict follows from the number.
    let floor = rec_f64(&p2, "gate", "kill_floor_db");
    assert_eq!(floor, -4.50);
    assert_eq!(p2["gate"]["passes"].as_bool(), Some(worst_db <= floor));
    assert!((rec_f64(&p2, "gate", "worst_db") - worst_db).abs() < 1e-9);
}

/// The #1581 headline, restated: the recorded design reads -3.86 dB at p=2
/// where it read -6.27 dB at p=1, the worst point moves from the H-plane
/// band bottom to the E-plane band top, and the design misses the -4.50 dB
/// floor. The tests above only check that the record agrees with itself,
/// so these are written out here on purpose.
#[test]
fn the_recorded_p2_worst_case_and_shift_are_the_recorded_numbers() {
    let p2 = p2_record();
    let p1 = design_record();
    let worst_point = |doc: &toml::Value| {
        let wp = &doc["run"]["final_worst_point"];
        (
            num(wp, "omega_over_pi"),
            num(wp, "theta_deg"),
            num(wp, "phi_deg"),
        )
    };

    assert_eq!(rec_f64(&p2, "run", "final_worst_db"), -3.86);
    assert_eq!(worst_point(&p2), (1.1, 60.0, 0.0));
    assert_eq!(rec_f64(&p2, "run", "worst_e_plane_db"), -3.86);
    assert_eq!(rec_f64(&p2, "run", "worst_h_plane_db"), -8.29);
    assert_eq!(p2["run"]["passive"].as_bool(), Some(true));

    assert_eq!(rec_f64(&p1, "run", "final_worst_db"), -6.27);
    assert_eq!(worst_point(&p1), (0.9, 60.0, 90.0));
    assert_eq!(rec_f64(&p2, "shift", "worst_db"), 2.41);
    assert_eq!(p2["shift"]["worst_point_moved"].as_bool(), Some(true));
    assert_eq!(rec_f64(&p2, "shift", "max_abs_db"), 19.92);

    let floor = rec_f64(&p2, "gate", "kill_floor_db");
    assert_eq!(floor, -4.5);
    assert_eq!(p2["gate"]["passes"].as_bool(), Some(false));
    assert!((rec_f64(&p2, "gate", "worst_db") - floor - 0.64).abs() < 1e-9);
}

/// **The #1581 pin.** Rebuilds the driver at p=2 with the recorded
/// `n_edge` and the recorded design, and re-solves the recorded p=2 worst
/// point against the p=2 record, within `TOL_DB`. One p=2 factorization of
/// this mesh takes about 130 s and 25 GB of RAM at peak (measured: 24.7 GB
/// maximum resident set size, 4 threads, on a shared host), so it is not in
/// any CI tier:
///
/// ```sh
/// cargo test --release -j2 -p geode-core --test tcda_design -- --ignored \
///     the_recorded_p2_forward_run_reproduces_its_worst_case
/// ```
#[test]
#[ignore = "one p=2 factorization is about 130 s and 25 GB of RAM: run it where both are available"]
fn the_recorded_p2_forward_run_reproduces_its_worst_case() {
    let doc = p2_record();
    let theta = float_list(&doc, &["run", "final_theta_mm"]);
    let n_edge = doc["design"]["n_edge"]
        .as_integer()
        .expect("[design].n_edge") as usize;
    assert_eq!(theta.len(), 4 * n_edge, "the record's design vector");
    let grid = ScanGrid {
        omegas: vec![PI],
        thetas: vec![0.0],
        phis: vec![0.0],
    };
    let mut d = TcdaDesign::new_at_order(
        &P,
        MM_PER_UNIT,
        ParamSpec {
            layers: Vec::new(),
            n_edge,
            n_samples: 4,
            beta: 20.0,
        },
        Z_REF,
        &grid,
        ElementOrder::P2,
    )
    .expect("the recorded parameterization rebuilds at p=2");
    assert_eq!(d.order(), ElementOrder::P2);

    let wp = &doc["run"]["final_worst_point"];
    let (w, th, ph) = (
        num(wp, "omega_over_pi"),
        num(wp, "theta_deg"),
        num(wp, "phi_deg"),
    );
    let (cell, _, _) = d.assemble(&theta).expect("the recorded design assembles");
    let g = d
        .gamma_at(
            &cell,
            ScanPoint {
                omega: w * PI,
                theta: th.to_radians(),
                phi: ph.to_radians(),
            },
        )
        .expect("the p=2 Floquet solve");
    let db = 20.0 * g.norm().log10();
    let want = recorded_db(&doc, w, th, ph);
    eprintln!("p=2: ω/π={w} θ={th}° φ={ph}°: {db:.2} dB (recorded {want:.2})");
    assert!(g.norm() <= 1.0 + 1e-6, "passivity: |Γ| = {}", g.norm());
    assert!(
        (db - want).abs() < TOL_DB,
        "ω/π={w} θ={th}° φ={ph}°: {db:.3} dB vs recorded {want:.3} dB"
    );
    assert!(
        (db - rec_f64(&doc, "run", "final_worst_db")).abs() < TOL_DB,
        "the recorded p=2 worst case is this point"
    );
}

// ------------------------------------------ 7. p=2 adjoint through the driver

/// **The #2006 p=2 adjoint pin.** The restartable MMA loop of
/// `examples/tcda_design_run.rs` calls `TcdaDesign::gradient`; this checks
/// that call against central differences of `TcdaDesign::values` at p=2,
/// where the p=1 reference
/// (`edge_gamma_vjp_matches_central_differences_at_an_oblique_point`) checks
/// `floquet_edge_gamma_vjp` directly. Same tolerances: relative error
/// ≤ 5e-3, FD magnitude > 1e-6, outline step 2e-3 mm.
///
/// The design is not `θ₀`: the right outline column sits at 0.1 mm, so the
/// derivative with respect to a column that moves the feed-edge nodes is
/// taken at a point where that column is already nonzero. One adjoint plus
/// nine forward solves — ten p=2 factorizations, about 130 s and 25 GB
/// each — so it is in no CI tier:
///
/// ```sh
/// cargo test --release -j2 -p geode-core --test tcda_design -- --ignored --nocapture \
///     p2_gradient_through_the_driver_matches_central_differences
/// ```
#[test]
#[ignore = "ten p=2 factorizations, about 22 min and 25 GB of RAM each: run it where both are available"]
fn p2_gradient_through_the_driver_matches_central_differences() {
    // The recorded H-plane worst case: the p=1 reference's oblique point.
    let grid = ScanGrid {
        omegas: vec![1.1 * PI],
        thetas: vec![60f64.to_radians()],
        phis: vec![PI / 2.0],
    };
    let mut d = TcdaDesign::new_at_order(
        &P,
        MM_PER_UNIT,
        ParamSpec::default(),
        Z_REF,
        &grid,
        ElementOrder::P2,
    )
    .unwrap();
    assert_eq!(d.order(), ElementOrder::P2);
    assert_eq!(d.dim(), 4, "four outline columns");

    // Column 0 (right0) moves the feed-edge nodes: assert it, as the p=1
    // reference does, rather than assume it.
    let columns = d.param().outline_columns(&d.parts().mesh);
    let feed_nodes = d.parts().mesh.edges()[d.parts().feed_edge];
    let moved = feed_nodes
        .iter()
        .map(|&nd| columns[0][nd as usize][0].abs())
        .fold(0.0_f64, f64::max);
    assert!(
        moved > 1e-6,
        "right0 must move a feed-edge node at p=2 (got {moved:.3e})"
    );

    // A design off the baseline: right0 at 0.1 mm, inside the +/-1 mm box.
    let theta = vec![0.1, 0.0, 0.0, 0.0];
    let a0 = MinMaxPoints::values(&mut d, &theta).unwrap()[0];
    let mut forward_solves = 1;
    let factorizations_before = d.n_factorizations;
    let grad = MinMaxPoints::gradient(&mut d, 0, &theta).unwrap();
    assert_eq!(grad.len(), 4);
    assert_eq!(d.n_gradient_calls, 1);
    assert_eq!(
        d.n_factorizations - factorizations_before,
        1,
        "the adjoint rides one factorization"
    );

    let h = 2e-3;
    for i in 0..4 {
        let mut up = theta.clone();
        up[i] += h;
        let mut dn = theta.clone();
        dn[i] -= h;
        let a_up = MinMaxPoints::values(&mut d, &up).unwrap()[0];
        let a_dn = MinMaxPoints::values(&mut d, &dn).unwrap()[0];
        forward_solves += 2;
        let fd = (a_up - a_dn) / (2.0 * h);
        let ad = grad[i];
        let rel = (ad - fd).abs() / fd.abs().max(1e-30);
        eprintln!(
            "p=2 column {i} (right/left/top/bottom)[{i}]: AD {ad:.6e}  FD {fd:.6e}  rel {rel:.2e} \
             (a0 = {a0:.6}, {:.2} dB)",
            10.0 * a0.log10()
        );
        assert!(
            fd.abs() > 1e-6,
            "column {i}: a vanishing derivative proves nothing (FD {fd:.3e})"
        );
        assert!(rel <= 5e-3, "column {i}: rel_err {rel:.3e} > 5e-3");
    }
    eprintln!(
        "p=2: {} factorizations in all, |grad|_inf = {:.3e} per mm",
        forward_solves + d.n_factorizations,
        grad.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    );
}
