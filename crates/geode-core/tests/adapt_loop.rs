//! Goldens of issue #868 (Epic #835 Phase 3): the adaptive loop
//! ([`geode_core::adapt::driver`]).
//!
//! 1. **Thick-L eigen vs Dauge.** Adaptive refinement recovers the optimal
//!    eigenvalue rate (≈ N^{-2/3}) where uniform refinement is limited by
//!    the re-entrant-edge singularity (N^{-4/9}), and reaches the finest
//!    uniform error with ≥ 2× fewer DOFs. 1b repeats it in µm units, 1c
//!    tracks two modes with the combined indicator.
//! 2. **Driven singular.** An exact singular solution
//!    `E = ∇(r^{2/3} sin(2θ/3))` on the thick-L: the same rate and DOF bars
//!    on the true energy error, and the refinement concentrates at the edge.
//! 3. **Smooth.** The driven manufactured cube: adaptive is not worse than
//!    uniform (no pathological marking).
//! 4. **Budget.** On the gmsh spiral, with sparse marking (large closure
//!    cascades), `max_dofs` is never exceeded and a capped step is
//!    reported.
//! 5. **Stopping and warnings.** Every stop reason, the pre-asymptotic
//!    guard on the target, and INCOMPLETE coverage are reached and
//!    reported. 5b: an impedance surface and a lumped port are COMPLETE
//!    (#879); 5c: the port face terms are a material part of `η` and the
//!    marking concentrates at the port; 5d: a target reached on an
//!    INCOMPLETE estimate is not declared met; 5e: a lost eigenmode stops
//!    the loop on the level it is lost; 5f: a port-accuracy estimate over
//!    its threshold keeps the loop refining after the volume target is met,
//!    and an estimated port face is no longer uncovered (#1898); 5g: the
//!    graded port marks join the volume marks before the budget cap and
//!    lead them; 5h: the built-in driven loop rebuilds a hybrid port on
//!    every level, marks it from its own `β` / `Z₀` estimates and refines
//!    the tets behind the port face; 5i / 5j: from a coarse shielded
//!    microstrip the loop brings the `Z₀` estimate under its threshold, the
//!    face triangles it adds go to the strip corners, and the final `Z_PI`
//!    lands in the Hammerstad–Jensen band; 5k: 5i with the section in µm
//!    gives the same levels and the same estimates (#1898).
//! 6. **Determinism.** Two runs give bit-identical mesh sequences.
//! 7. **Periodic.** A periodic driven problem adapts through the mirrored
//!    refinement; the seam stays matched and the true error falls.
//! 8. **Tags / ports.** A tagged planar boundary face stays tagged, planar
//!    and area-conserving on every level.
//! 9. **Warm start, p=2, multi-frequency** on the smooth cube.
//! 10. **Interior-sheet lumped port** (#1340): a port tagged on faces shared
//!     by two tets is accepted, stays conforming and area-conserving, and the
//!     estimator carries its sheet term.

mod common;
use common::box_fixtures::{box_mesh_with, fit_slope};

use std::sync::Mutex;
use std::time::Instant;

use faer::c64;

use geode_core::adapt::driver::AdaptError;
use geode_core::adapt::driver::{
    AdaptIteration, AdaptOptions, AdaptReport, AdaptWarning, DrivenAdaptResult, DrivenAdaptSpec,
    DrivenObserver, EigenAdaptSpec, FaceBc, FaceCtx, LevelContext, LevelOutcome, LevelQuantities,
    LevelSolver, LumpedPortSpec, Marking, PeriodicSpec, PortLevel, StopReason, TetCtx,
    adapt_driven, adapt_eigen, adapt_with, bisection_mesh, dorfler_mark, space_dofs,
};
use geode_core::adapt::estimator::{
    BoundaryFaceKind, BoundaryKinds, ErrorEstimate, EstimateComponents, EstimatorCoverage,
    EstimatorInput, RobinBoundary, VolumeSource, estimate_hcurl,
};
use geode_core::adapt::port_marking::{
    ImpedanceMarking, ModeMarkInput, ModeMarking, PortFaceOwners, PortMarks, TetAdjacency,
};
use geode_core::adapt::refine::Refined;
use geode_core::analytic::microstrip::{ShieldedStripFace, StripMeshOpts, hammerstad_jensen_z0};
use geode_core::analytic::port_mode_accuracy::{
    DEFAULT_ACCURACY_THRESHOLD, ModeAccuracy, NOMINAL_RATE,
};
use geode_core::analytic::port_modes::{HybridPortOpts, mode_line_quantities};
use geode_core::assembly::hcurl_space::HcurlSpace;
use geode_core::driven::ports::{
    DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD, HybridPortFace, HybridWavePortOpts, PortAccuracyOpts,
    strip_line_section,
};
use geode_core::driven::solve::{
    DrivenSolution, IterativeSettings, SolverMode, SurfaceImpedanceModel,
};
use geode_core::elements::ElementOrder;
use geode_core::elements::nedelec_p2::{tet_barycentric_gradients, tet_quad_deg4};
use geode_core::mesh::periodic::{PeriodicMatchOptions, box_periodic_pairs};
use geode_core::mesh::{TaggedTetMesh, TetMesh, read_spiral_smoke_fixture};
use geode_core::testing::{TestBackend, test_device as device};

type B = TestBackend;

const ZERO: c64 = c64 { re: 0.0, im: 0.0 };
const PI: f64 = std::f64::consts::PI;

fn c(re: f64) -> c64 {
    c64::new(re, 0.0)
}

/// Dauge's benchmark: the first two Maxwell eigenvalues of the L-shaped
/// domain `(−1,1)² \ [0,1]×[−1,0]` (M. Dauge, *Benchmark computations for
/// Maxwell equations for the approximation of highly singular solutions*,
/// L-shaped domain table).
const DAUGE_L1: f64 = 1.475_621_824_08;
const DAUGE_L2: f64 = 3.534_031_366_78;

// ---------------------------------------------------------------------------
// Meshes
// ---------------------------------------------------------------------------

fn untagged(mesh: TetMesh) -> TaggedTetMesh {
    let n = mesh.n_tets();
    TaggedTetMesh {
        mesh,
        tet_physical_tags: vec![1; n],
        boundary_triangles: Vec::new(),
        triangle_physical_tags: Vec::new(),
    }
}

const THICK: f64 = 0.25;

/// The thick-L prism `((−1,1)² \ [0,1]×[−1,0]) × (0, THICK)`, `m` cells per
/// unit length in-plane, `nz` layers.
fn thick_l(m: usize, nz: usize) -> TaggedTetMesh {
    untagged(box_mesh_with(
        [2 * m, 2 * m, nz],
        [2.0, 2.0, THICK],
        [-1.0, -1.0, 0.0],
        |i, j, _| !(i >= m && j < m),
    ))
}

fn unit_cube(n: usize) -> TaggedTetMesh {
    untagged(box_mesh_with([n; 3], [1.0; 3], [0.0; 3], |_, _, _| true))
}

fn pec(_: &FaceCtx) -> FaceBc {
    FaceBc::Pec
}

fn tet_volume(v: &[[f64; 3]; 4]) -> f64 {
    tet_barycentric_gradients(v).1.abs()
}

// ---------------------------------------------------------------------------
// Convergence helpers
// ---------------------------------------------------------------------------

/// DOFs at which the curve `(n, err)` first reaches `target`, by log-log
/// interpolation between the bracketing levels.
fn dofs_to_reach(n: &[f64], err: &[f64], target: f64) -> Option<f64> {
    if err.first().is_some_and(|&e| e <= target) {
        return Some(n[0]);
    }
    for i in 1..n.len() {
        if err[i] <= target {
            let t = (err[i - 1].ln() - target.ln()) / (err[i - 1].ln() - err[i].ln());
            return Some((n[i - 1].ln() + t * (n[i].ln() - n[i - 1].ln())).exp());
        }
    }
    None
}

/// Error of the curve `(n, err)` at `n0` DOFs, by log-log interpolation
/// (extrapolating the last segment past the end).
fn error_at(n: &[f64], err: &[f64], n0: f64) -> f64 {
    let k = n.len();
    let i = (1..k).find(|&i| n[i] >= n0).unwrap_or(k - 1);
    let t = (n0.ln() - n[i - 1].ln()) / (n[i].ln() - n[i - 1].ln());
    (err[i - 1].ln() + t * (err[i].ln() - err[i - 1].ln())).exp()
}

fn eigen_lambdas(h: &AdaptIteration) -> Vec<f64> {
    match &h.quantities {
        LevelQuantities::Eigen(d) => d.iter().map(|m| m.lambda).collect(),
        _ => panic!("not an eigen level"),
    }
}

fn markdown_table(tag: &str, rows: &[(usize, usize, f64, f64, String)], what: &str) {
    eprintln!("{tag}");
    eprintln!("| level | tets | DOFs | {what} | η_rel | marked (closure) |");
    eprintln!("|---|---|---|---|---|---|");
    for (l, (tets, dofs, err, eta, marked)) in rows.iter().enumerate() {
        eprintln!("| {l} | {tets} | {dofs} | {err:.3e} | {eta:.3e} | {marked} |");
    }
}

fn marked_str(h: &AdaptIteration) -> String {
    h.refinement
        .map(|s| format!("{} ({:.2})", s.n_marked, s.closure_ratio))
        .unwrap_or_else(|| "-".into())
}

// ---------------------------------------------------------------------------
// Golden 1: thick-L eigenvalue vs Dauge
// ---------------------------------------------------------------------------

/// The thick-L Maxwell eigenproblem with the mesh scaled by `s` (`λ` scales
/// as `1/s²`), tracking `n_modes` modes from the shift `1.2/s²`.
fn thick_l_eigen(
    marking: Marking,
    max_dofs: usize,
    max_iterations: usize,
    s: f64,
    n_modes: usize,
) -> (AdaptReport, TaggedTetMesh) {
    let eps = |_: &TetCtx| 1.0;
    let mut mesh = thick_l(4, 1);
    for p in &mut mesh.mesh.nodes {
        for v in p.iter_mut() {
            *v *= s;
        }
    }
    let bc = move |f: &FaceCtx| {
        let bottom = f.points.iter().all(|p| p[2].abs() < 1e-12 * s);
        let top = f
            .points
            .iter()
            .all(|p| (p[2] - THICK * s).abs() < 1e-12 * s);
        if bottom || top {
            FaceBc::Natural
        } else {
            FaceBc::Pec
        }
    };
    let spec = EigenAdaptSpec::new(mesh, 1.2 / (s * s), n_modes, &eps, &bc);
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations,
        max_dofs,
        marking,
        ..AdaptOptions::default()
    };
    let r = adapt_eigen::<B>(&spec, &opts, &device()).expect("thick-L adapt");
    (r.report, r.mesh)
}

/// DOF budget of the singular goldens (kept small for CI wall time; the
/// bars hold with margin at 50k too, see the PR tables).
const BUDGET: usize = 30_000;

fn eigen_curve(tag: &str, r: &AdaptReport) -> (Vec<f64>, Vec<f64>) {
    let mut n = Vec::new();
    let mut e = Vec::new();
    let mut rows = Vec::new();
    for h in &r.history {
        let err = (eigen_lambdas(h)[0] - DAUGE_L1).abs() / DAUGE_L1;
        n.push(h.n_dofs as f64);
        e.push(err);
        rows.push((h.n_tets, h.n_dofs, err, h.eta_rel, marked_str(h)));
    }
    markdown_table(tag, &rows, "|λ_h − λ₁|/λ₁");
    (n, e)
}

/// Golden 1: the thick-L prism, PEC side walls, natural (PMC) top and
/// bottom. Its lowest nonzero eigenvalue is z-independent and equals the
/// 2-D L-shape Maxwell eigenvalue, Dauge's λ₁ = 1.47562182408.
///
/// Rates. The mode has `E ~ r^{-1/3}` at the re-entrant edge, so
/// `E ∈ H^{2/3−ε}` and the energy error under uniform refinement is
/// `O(h^{2/3})`. The eigenvalue error is the square of the energy error,
/// `O(h^{4/3})`, and `N ~ h^{-3}` in 3-D gives `|Δλ| ~ N^{-4/9}`. An
/// isotropic mesh graded towards the edge with `h(r)` equidistributing the
/// local error `h^5 r^{2(2/3)−4}` needs `N ~ ∫ r h(r)^{-3} dr`, finite
/// because the exponent `(6·(2/3) − 7)/5 = −3/5 > −1`; it recovers the
/// smooth p=1 rate `‖e‖_E ~ N^{-1/3}`, i.e. `|Δλ| ~ N^{-2/3}`.
///
/// Bars (issue #868): adaptive fitted rate ≥ 0.55, at least 0.1 above the
/// uniform rate, and ≥ 2× fewer DOFs than uniform at the finest uniform
/// error. The tracked mode always matches its predecessor (overlap ≥
/// 0.99), and no level exceeds the budget.
#[test]
fn golden1_thick_l_eigen_adaptive_beats_uniform() {
    let t0 = Instant::now();
    let (ad, _) = thick_l_eigen(Marking::Dorfler { theta: 0.5 }, BUDGET, 40, 1.0, 1);
    let (un, _) = thick_l_eigen(Marking::Uniform, BUDGET, 40, 1.0, 1);
    let (na, ea) = eigen_curve("golden1 adaptive (Dörfler θ = 0.5)", &ad);
    let (nu, eu) = eigen_curve("golden1 uniform (every tet bisected per level)", &un);
    // Fit the adaptive levels past 2000 DOFs and the uniform levels from 2
    // on (uniform bisection levels cycle with period 3; fit them all).
    let a0 = na
        .iter()
        .position(|&n| n >= 2000.0)
        .expect("adaptive passes 2000 DOFs");
    let rate_a = -fit_slope(&na[a0..], &ea[a0..]);
    let rate_u = -fit_slope(&nu[2..], &eu[2..]);
    let eta_a: Vec<f64> = ad.history.iter().map(|h| h.eta_rel).collect();
    let eta_u: Vec<f64> = un.history.iter().map(|h| h.eta_rel).collect();
    let eta_rate_a = -fit_slope(&na[a0..], &eta_a[a0..]);
    let eta_rate_u = -fit_slope(&nu[2..], &eta_u[2..]);
    let fine_u = *eu.last().unwrap();
    let n_u = *nu.last().unwrap();
    let n_a = dofs_to_reach(&na, &ea, fine_u).expect("adaptive reaches the uniform error");
    eprintln!(
        "golden1: |Δλ| rate adaptive {rate_a:.3} (optimal 2/3), uniform {rate_u:.3} (theory \
         4/9); eta_rel rate adaptive {eta_rate_a:.3} (1/3), uniform {eta_rate_u:.3} (2/9); \
         uniform finest error {fine_u:.3e} at {n_u} DOFs, adaptive reaches it at {n_a:.0} DOFs \
         ({:.1}x fewer); wall {:.1}s",
        n_u / n_a,
        t0.elapsed().as_secs_f64()
    );
    eprintln!("golden1 adaptive summary: {}", ad.summary());
    assert_eq!(ad.stop_reason, StopReason::MaxDofs);
    assert!(ad.history.iter().all(|h| h.n_dofs <= BUDGET));
    assert!(un.history.iter().all(|h| h.n_dofs <= BUDGET));
    for h in &ad.history[1..] {
        let LevelQuantities::Eigen(d) = &h.quantities else {
            unreachable!()
        };
        let o = d[0].overlap.expect("overlap on later levels");
        assert!(o >= 0.99, "level {} overlap {o}", h.level);
    }
    assert!(rate_a >= 0.55, "adaptive rate {rate_a}");
    assert!(
        rate_a >= rate_u + 0.1,
        "adaptive {rate_a} vs uniform {rate_u}"
    );
    assert!(n_u / n_a >= 2.0, "DOF saving {}", n_u / n_a);
}

/// Golden 1b (unit invariance): the same adaptive run with the mesh in µm
/// (`s = 1e-6`, `λ → λ/s²`) gives the same mesh sequence and the same
/// relative eigenvalues and estimates.
#[test]
fn golden1b_thick_l_adaptive_is_unit_invariant() {
    let (a, ma) = thick_l_eigen(Marking::Dorfler { theta: 0.5 }, 1_000_000, 8, 1.0, 1);
    let (b, mb) = thick_l_eigen(Marking::Dorfler { theta: 0.5 }, 1_000_000, 8, 1e-6, 1);
    let ta: Vec<usize> = a.history.iter().map(|h| h.n_tets).collect();
    let tb: Vec<usize> = b.history.iter().map(|h| h.n_tets).collect();
    eprintln!("golden1b: tets per level, unit mesh {ta:?}, µm mesh {tb:?}");
    assert_eq!(ta, tb);
    assert_eq!(ma.mesh.tets, mb.mesh.tets);
    for (x, y) in a.history.iter().zip(&b.history) {
        let (la, lb) = (eigen_lambdas(x)[0], eigen_lambdas(y)[0] * 1e-12);
        assert!((la - lb).abs() <= 1e-8 * la, "λ {la} vs {lb}");
        assert!(
            (x.eta_rel - y.eta_rel).abs() <= 1e-6 * x.eta_rel,
            "eta_rel {} vs {}",
            x.eta_rel,
            y.eta_rel
        );
    }
}

/// Golden 1c (multiple modes): tracking λ₁ and λ₂ with the combined (max)
/// indicator converges both towards Dauge's values, with every tracked mode
/// matched to its predecessor.
#[test]
fn golden1c_thick_l_two_tracked_modes() {
    let (r, _) = thick_l_eigen(Marking::Dorfler { theta: 0.5 }, 1_000_000, 9, 1.0, 2);
    for h in &r.history {
        let l = eigen_lambdas(h);
        eprintln!(
            "golden1c: level {} DOFs {} λ₁ {:.6} ({:.2e}) λ₂ {:.6} ({:.2e}) eta_rel {:.3e}",
            h.level,
            h.n_dofs,
            l[0],
            (l[0] - DAUGE_L1).abs() / DAUGE_L1,
            l[1],
            (l[1] - DAUGE_L2).abs() / DAUGE_L2,
            h.eta_rel
        );
        if let LevelQuantities::Eigen(d) = &h.quantities {
            assert_eq!(d.len(), 2);
            let max = d.iter().map(|m| m.eta_rel).fold(0.0, f64::max);
            assert_eq!(h.eta_rel, max, "level eta_rel is the max over modes");
            if h.level > 0 {
                assert!(d.iter().all(|m| m.overlap.unwrap() >= 0.95));
            }
        }
    }
    let first = eigen_lambdas(&r.history[0]);
    let last = eigen_lambdas(r.last());
    let (e1a, e1b) = (
        (first[0] - DAUGE_L1).abs() / DAUGE_L1,
        (last[0] - DAUGE_L1).abs() / DAUGE_L1,
    );
    let (e2a, e2b) = (
        (first[1] - DAUGE_L2).abs() / DAUGE_L2,
        (last[1] - DAUGE_L2).abs() / DAUGE_L2,
    );
    assert!(e1b < 0.5 * e1a, "λ₁ error {e1a} → {e1b}");
    assert!(e2b < 0.5 * e2a, "λ₂ error {e2a} → {e2b}");
    assert!(
        !r.warnings
            .iter()
            .any(|w| matches!(w, AdaptWarning::ModeTracking { .. }))
    );
}

// ---------------------------------------------------------------------------
// Golden 2: driven re-entrant edge, exact singular solution
// ---------------------------------------------------------------------------

const ALPHA: f64 = 2.0 / 3.0;

/// `E = ∇(r^{2/3} sin(2θ/3))`, θ ∈ [0, 3π/2] measured from the +x axis (the
/// L occupies every quadrant but the fourth). Tangential `E` vanishes on
/// the two re-entrant walls (θ = 0 and θ = 3π/2), and `∇×E = 0`.
fn singular_e(p: [f64; 3]) -> [f64; 3] {
    let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
    if r == 0.0 {
        return [0.0; 3];
    }
    let mut th = p[1].atan2(p[0]);
    if th < 0.0 {
        th += 2.0 * PI;
    }
    let g = ALPHA * r.powf(ALPHA - 1.0);
    [
        g * ((ALPHA - 1.0) * th).sin(),
        g * ((ALPHA - 1.0) * th).cos(),
        0.0,
    ]
}

/// Bey's 1:8 subdivision of the barycentric reference tet, `depth` times
/// (all children have equal volume).
fn subdivide(depth: usize) -> Vec<[[f64; 4]; 4]> {
    let mut cells: Vec<[[f64; 4]; 4]> = vec![std::array::from_fn(|i| {
        let mut e = [0.0; 4];
        e[i] = 1.0;
        e
    })];
    for _ in 0..depth {
        let mut next = Vec::with_capacity(cells.len() * 8);
        for cell in &cells {
            let m = |i: usize, j: usize| -> [f64; 4] {
                std::array::from_fn(|k| 0.5 * (cell[i][k] + cell[j][k]))
            };
            let (x0, x1, x2, x3) = (cell[0], cell[1], cell[2], cell[3]);
            let (x01, x02, x03) = (m(0, 1), m(0, 2), m(0, 3));
            let (x12, x13, x23) = (m(1, 2), m(1, 3), m(2, 3));
            next.extend_from_slice(&[
                [x0, x01, x02, x03],
                [x01, x1, x12, x13],
                [x02, x12, x2, x23],
                [x03, x13, x23, x3],
                [x01, x02, x03, x13],
                [x01, x02, x12, x13],
                [x02, x03, x13, x23],
                [x02, x12, x13, x23],
            ]);
        }
        cells = next;
    }
    cells
}

/// The relative exact energy error `‖E − E_h‖_E / ‖E‖_E` of the singular
/// solution (`∇×E = 0`, `k² = 1`). The quadrature is subdivided near the
/// singular edge: 8³ subtets (4-point rule) on tets touching it, 8² within
/// `2h_T` of it, the 64-point degree-4 rule elsewhere.
fn singular_rel_error(mesh: &TetMesh, x: &[c64]) -> f64 {
    let space = HcurlSpace::build(mesh, ElementOrder::P1);
    let quad = tet_quad_deg4();
    let (qa, qb) = (0.585_410_196_624_968_5, 0.138_196_601_125_010_5);
    let q4 = [
        [qa, qb, qb, qb],
        [qb, qa, qb, qb],
        [qb, qb, qa, qb],
        [qb, qb, qb, qa],
    ];
    let sub2 = subdivide(2);
    let sub3 = subdivide(3);
    let mut err2 = 0.0;
    let mut norm2 = 0.0;
    for t in 0..mesh.n_tets() {
        let tet = mesh.tets[t];
        let v: [[f64; 3]; 4] = std::array::from_fn(|i| mesh.nodes[tet[i] as usize]);
        let vol = tet_volume(&v);
        let curl = space.curl_at(mesh, t, [0.25; 4], x);
        err2 += curl.iter().map(|z| z.norm_sqr()).sum::<f64>() * vol;
        let rmin = v
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt())
            .fold(f64::INFINITY, f64::min);
        let mut h: f64 = 0.0;
        for i in 0..4 {
            for j in i + 1..4 {
                h = h.max(
                    (0..3)
                        .map(|d| (v[i][d] - v[j][d]).powi(2))
                        .sum::<f64>()
                        .sqrt(),
                );
            }
        }
        let mut point = |b: [f64; 4], w: f64| {
            let xq: [f64; 3] = std::array::from_fn(|d| (0..4).map(|i| b[i] * v[i][d]).sum());
            let eh = space.field_at(mesh, t, b, x);
            let ea = singular_e(xq);
            for d in 0..3 {
                err2 += w * vol * (c(ea[d]) - eh[d]).norm_sqr();
                norm2 += w * vol * ea[d] * ea[d];
            }
        };
        let cells = if rmin < 1e-12 {
            &sub3
        } else if rmin < 2.0 * h {
            &sub2
        } else {
            for (b, w) in &quad {
                point(*b, *w);
            }
            continue;
        };
        let w = 0.25 / cells.len() as f64;
        for cell in cells {
            for q in &q4 {
                let b: [f64; 4] = std::array::from_fn(|k| (0..4).map(|i| q[i] * cell[i][k]).sum());
                point(b, w);
            }
        }
    }
    (err2 / norm2).sqrt()
}

fn singular_bc(f: &FaceCtx) -> FaceBc {
    let on_y0 = f.points.iter().all(|p| p[1].abs() < 1e-12);
    let on_x0 = f.points.iter().all(|p| p[0].abs() < 1e-12);
    if on_y0 || on_x0 {
        FaceBc::Pec
    } else {
        FaceBc::Natural
    }
}

/// Per level: (tets, DOFs, true relative energy error, eta_rel, fraction
/// of the tets within 0.1 of the singular edge).
type DrivenRow = (usize, usize, f64, f64, f64);

fn singular_driven(marking: Marking, max_dofs: usize) -> (AdaptReport, Vec<DrivenRow>) {
    let eps = |_: &TetCtx| c(1.0);
    // ∇×∇×E − k²E = f with ∇×E = 0: f = −k²E (k = ω = 1), and f = iωJ.
    let current = |_: &TetCtx, x: [f64; 3]| singular_e(x).map(|v| c(-v) / c64::new(0.0, 1.0));
    let div = |_: &TetCtx, _: [f64; 3]| ZERO;
    let rows: Mutex<Vec<DrivenRow>> = Mutex::new(Vec::new());
    let observe = |ctx: &LevelContext<'_>, sols: &[DrivenSolution]| {
        let m = &ctx.mesh.mesh;
        let err = singular_rel_error(m, &sols[0].e_edges);
        let near = m
            .tets
            .iter()
            .filter(|tet| {
                let cx: f64 = tet.iter().map(|&v| m.nodes[v as usize][0]).sum::<f64>() / 4.0;
                let cy: f64 = tet.iter().map(|&v| m.nodes[v as usize][1]).sum::<f64>() / 4.0;
                (cx * cx + cy * cy).sqrt() < 0.1
            })
            .count();
        rows.lock()
            .unwrap()
            .push((m.n_tets(), 0, err, 0.0, near as f64 / m.n_tets() as f64));
    };
    let mut spec = DrivenAdaptSpec::new(thick_l(4, 1), 1.0, &eps, &singular_bc, &current, &div);
    spec.observer = Some(&observe);
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 60,
        max_dofs,
        marking,
        ..AdaptOptions::default()
    };
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("driven adapt");
    let mut rows = rows.into_inner().unwrap();
    for (row, h) in rows.iter_mut().zip(&r.report.history) {
        row.1 = h.n_dofs;
        row.3 = h.eta_rel;
    }
    (r.report, rows)
}

/// Golden 2: the thick-L driven at `k = 1` with the exact singular
/// solution `E = ∇(r^{2/3} sin(2θ/3))`: PEC on the two re-entrant walls,
/// natural (PMC) on the outer walls, top and bottom (`n × ∇×E = 0` holds
/// there since `∇×E = 0`), and `f = −k²E`. The energy error of `E ∈
/// H^{2/3−ε}` is `O(N^{-2/9})` uniform and `O(N^{-1/3})` adaptive; the bars
/// are stated on the squared energy error `‖e‖²_E` (the field-energy
/// error, the quantity the eigenvalue error tracks), so they match
/// golden 1: adaptive rate ≥ 0.55, ≥ uniform + 0.1, ≥ 2× fewer DOFs at the
/// finest uniform error. The refinement concentrates at the edge: at least
/// 20 % of the final adaptive tets (and 10× the uniform share) lie within
/// `r < 0.1` of it, a region holding 0.8 % of the volume.
#[test]
fn golden2_thick_l_driven_singular_adaptive_beats_uniform() {
    let t0 = Instant::now();
    let (ra, ad) = singular_driven(Marking::Dorfler { theta: 0.5 }, BUDGET);
    let (_, un) = singular_driven(Marking::Uniform, BUDGET);
    for (tag, rows) in [("golden2 adaptive", &ad), ("golden2 uniform", &un)] {
        let t: Vec<(usize, usize, f64, f64, String)> = rows
            .iter()
            .map(|r| (r.0, r.1, r.2, r.3, format!("near-edge fraction {:.2}", r.4)))
            .collect();
        markdown_table(tag, &t, "‖E − E_h‖_E/‖E‖_E");
    }
    let na: Vec<f64> = ad.iter().map(|r| r.1 as f64).collect();
    let ea2: Vec<f64> = ad.iter().map(|r| r.2 * r.2).collect();
    let nu: Vec<f64> = un.iter().map(|r| r.1 as f64).collect();
    let eu2: Vec<f64> = un.iter().map(|r| r.2 * r.2).collect();
    let a0 = na
        .iter()
        .position(|&n| n >= 2000.0)
        .expect("adaptive passes 2000 DOFs");
    let rate_a = -fit_slope(&na[a0..], &ea2[a0..]);
    let rate_u = -fit_slope(&nu[2..], &eu2[2..]);
    let fine_u = *eu2.last().unwrap();
    let n_u = *nu.last().unwrap();
    let n_a = dofs_to_reach(&na, &ea2, fine_u).expect("adaptive reaches the uniform error");
    let near = ad.last().unwrap().4;
    let near_u = un.last().unwrap().4;
    eprintln!(
        "golden2: ‖e‖²_E rate adaptive {rate_a:.3} (optimal 2/3), uniform {rate_u:.3} (theory \
         4/9); uniform finest {fine_u:.3e} at {n_u} DOFs, adaptive at {n_a:.0} DOFs ({:.1}x \
         fewer); final fraction of tets within r < 0.1 of the edge: adaptive {near:.2}, uniform \
         {near_u:.3} (its volume fraction is π/400 = 0.008); wall {:.1}s",
        n_u / n_a,
        t0.elapsed().as_secs_f64()
    );
    eprintln!("golden2 adaptive summary: {}", ra.summary());
    assert!(ad.iter().all(|r| r.1 <= BUDGET));
    assert!(rate_a >= 0.55, "adaptive rate {rate_a}");
    assert!(
        rate_a >= rate_u + 0.1,
        "adaptive {rate_a} vs uniform {rate_u}"
    );
    assert!(n_u / n_a >= 2.0, "DOF saving {}", n_u / n_a);
    assert!(
        near >= 0.2 && near >= 10.0 * near_u,
        "refinement did not concentrate at the edge: {near:.3} vs uniform {near_u:.3}"
    );
}

// ---------------------------------------------------------------------------
// Golden 3: smooth problem — adaptive is not worse than uniform
// ---------------------------------------------------------------------------

/// The driven manufactured PEC cube: `E = (0, 0, sin πx sin πy)`, `ω = π`,
/// `f = π² E`. Returns the per-level (DOFs, true relative energy error).
fn smooth_cube(
    marking: Marking,
    max_dofs: usize,
    max_iterations: usize,
    order: ElementOrder,
    solver: SolverMode,
    warm_start: bool,
    omegas: Vec<f64>,
) -> (AdaptReport, Vec<(f64, f64)>) {
    let omega = PI;
    let eps = |_: &TetCtx| c(1.0);
    let psi = |x: [f64; 3]| (PI * x[0]).sin() * (PI * x[1]).sin();
    let current = move |_: &TetCtx, x: [f64; 3]| {
        let j = c(PI * PI * psi(x)) / c64::new(0.0, omega);
        [ZERO, ZERO, j]
    };
    let div = |_: &TetCtx, _: [f64; 3]| ZERO;
    let rows: Mutex<Vec<(f64, f64)>> = Mutex::new(Vec::new());
    let observe = |ctx: &LevelContext<'_>, sols: &[DrivenSolution]| {
        let m = &ctx.mesh.mesh;
        let space = HcurlSpace::build(m, order);
        let quad = tet_quad_deg4();
        let (mut e2, mut n2) = (0.0, 0.0);
        let x = &sols[0].e_edges;
        for t in 0..m.n_tets() {
            let tet = m.tets[t];
            let v: [[f64; 3]; 4] = std::array::from_fn(|i| m.nodes[tet[i] as usize]);
            let vol = tet_volume(&v);
            for (b, w) in &quad {
                let p: [f64; 3] = std::array::from_fn(|d| (0..4).map(|i| b[i] * v[i][d]).sum());
                let (a, bb) = (PI * p[0], PI * p[1]);
                let ea = [0.0, 0.0, a.sin() * bb.sin()];
                let ca = [PI * a.sin() * bb.cos(), -PI * a.cos() * bb.sin(), 0.0];
                let eh = space.field_at(m, t, *b, x);
                let ch = space.curl_at(m, t, *b, x);
                for d in 0..3 {
                    e2 += w
                        * vol
                        * ((c(ca[d]) - ch[d]).norm_sqr()
                            + omega * omega * (c(ea[d]) - eh[d]).norm_sqr());
                    n2 += w * vol * (ca[d] * ca[d] + omega * omega * ea[d] * ea[d]);
                }
            }
        }
        rows.lock()
            .unwrap()
            .push((space.n_dofs() as f64, (e2 / n2).sqrt()));
    };
    let mut spec = DrivenAdaptSpec::new(unit_cube(2), omega, &eps, &pec, &current, &div);
    spec.observer = Some(&observe);
    spec.order = order;
    spec.solver = solver;
    spec.omegas = omegas;
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations,
        max_dofs,
        marking,
        warm_start,
        ..AdaptOptions::default()
    };
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("smooth adapt");
    (r.report, rows.into_inner().unwrap())
}

/// Golden 3: on a smooth problem adaptive refinement must not be worse than
/// uniform. At every adaptive level past 1000 DOFs inside the uniform
/// curve's range, its true error is within 15 % of the uniform error
/// interpolated at the same DOFs, and its rate over that range is not more
/// than 0.05 below the uniform rate. (Uniform refinement is near-optimal
/// here, so this is a no-pathology guard, not a win. Uniform bisection
/// levels cycle with period 3 on a Kuhn mesh, so the comparison is only
/// made where the uniform curve is interpolated, never extrapolated.)
#[test]
fn golden3_smooth_cube_adaptive_not_worse_than_uniform() {
    let (ra, ad) = smooth_cube(
        Marking::Dorfler { theta: 0.5 },
        30_000,
        40,
        ElementOrder::P1,
        SolverMode::Direct,
        false,
        vec![PI],
    );
    let (_, un) = smooth_cube(
        Marking::Uniform,
        40_000,
        40,
        ElementOrder::P1,
        SolverMode::Direct,
        false,
        vec![PI],
    );
    let nu: Vec<f64> = un.iter().map(|r| r.0).collect();
    let eu: Vec<f64> = un.iter().map(|r| r.1).collect();
    let n_max = *nu.last().unwrap();
    eprintln!("golden3 adaptive vs uniform (true relative energy error)");
    eprintln!("| level | DOFs | adaptive error | η_rel | uniform error at these DOFs | ratio |");
    eprintln!("|---|---|---|---|---|---|");
    let mut worst: f64 = 0.0;
    let (mut na, mut ea) = (Vec::new(), Vec::new());
    for (i, (n, e)) in ad.iter().enumerate() {
        let inside = *n >= 1000.0 && *n <= n_max;
        let (u, ratio) = if *n >= nu[0] && *n <= n_max {
            let u = error_at(&nu, &eu, *n);
            (format!("{u:.4e}"), format!("{:.3}", e / u))
        } else {
            ("-".into(), "-".into())
        };
        if inside {
            worst = worst.max(e / error_at(&nu, &eu, *n));
            na.push(*n);
            ea.push(*e);
        }
        eprintln!(
            "| {i} | {n} | {e:.4e} | {:.3e} | {u} | {ratio} |",
            ra.history[i].eta_rel
        );
    }
    eprintln!("golden3 uniform");
    for (i, (n, e)) in un.iter().enumerate() {
        eprintln!("  level {i}: {n} DOFs, rel energy error {e:.4e}");
    }
    let u0 = nu.iter().position(|&n| n >= 1000.0).unwrap();
    let rate_a = -fit_slope(&na, &ea);
    let rate_u = -fit_slope(&nu[u0..], &eu[u0..]);
    eprintln!(
        "golden3: worst adaptive/uniform error ratio at matched DOFs {worst:.3}; rates over \
         [1000, {n_max}] DOFs adaptive {rate_a:.3}, uniform {rate_u:.3} (theory 1/3)"
    );
    assert!(na.len() >= 4, "too few comparable adaptive levels");
    assert!(worst <= 1.15, "adaptive error is {worst:.3}x uniform");
    assert!(
        rate_a >= rate_u - 0.05,
        "adaptive {rate_a} vs uniform {rate_u}"
    );
}

// ---------------------------------------------------------------------------
// A synthetic level solver (no solve) for budget, stop and determinism
// ---------------------------------------------------------------------------

/// Returns a synthetic estimate `η_T² = |T| / (d_T² + δ²)²`, `d_T` the
/// distance of the centroid from `focus`, scaled so that `eta_rel` follows
/// `eta_rel(level)`; flags tets with `upml(centroid)`.
struct Synthetic {
    focus: [f64; 3],
    delta: f64,
    eta_rel: fn(usize) -> f64,
    pre_asymptotic: fn(usize) -> bool,
    upml: fn([f64; 3]) -> bool,
    only_upml_error: bool,
    /// Boundary faces reported uncovered (as `"wave_port"`) on every level.
    wave_port_faces: usize,
    prolongs: usize,
}

impl Synthetic {
    fn new(focus: [f64; 3], delta: f64) -> Self {
        Self {
            focus,
            delta,
            eta_rel: |l| 0.5f64.powi(l as i32),
            pre_asymptotic: |_| false,
            upml: |_| false,
            only_upml_error: false,
            wave_port_faces: 0,
            prolongs: 0,
        }
    }
}

impl LevelSolver for Synthetic {
    fn order(&self) -> ElementOrder {
        ElementOrder::P1
    }

    fn solve_level(&mut self, ctx: &LevelContext<'_>) -> Result<LevelOutcome, AdaptError> {
        let m = &ctx.mesh.mesh;
        let n = m.n_tets();
        let mut eta_t2 = Vec::with_capacity(n);
        let mut upml = Vec::with_capacity(n);
        for tet in &m.tets {
            let v: [[f64; 3]; 4] = std::array::from_fn(|i| m.nodes[tet[i] as usize]);
            let cen: [f64; 3] = std::array::from_fn(|d| v.iter().map(|p| p[d]).sum::<f64>() / 4.0);
            let d2: f64 = (0..3).map(|d| (cen[d] - self.focus[d]).powi(2)).sum();
            let u = (self.upml)(cen);
            upml.push(u);
            let val = tet_volume(&v) / (d2 + self.delta * self.delta).powi(2);
            eta_t2.push(if self.only_upml_error && !u { 0.0 } else { val });
        }
        let total: f64 = eta_t2.iter().sum();
        let target = (self.eta_rel)(ctx.level);
        let scale = target * target / total;
        for e in &mut eta_t2 {
            *e *= scale;
        }
        let pre = (self.pre_asymptotic)(ctx.level);
        let est = ErrorEstimate {
            eta_t2_terms: eta_t2
                .iter()
                .map(|&v| EstimateComponents {
                    volume: v,
                    ..Default::default()
                })
                .collect(),
            eta_t2,
            eta: target,
            eta_rel: target,
            energy_norm: 1.0,
            components: EstimateComponents {
                volume: target * target,
                ..Default::default()
            },
            kh_max: if pre { 2.0 } else { 0.5 },
            min_points_per_wavelength: if pre { PI } else { 4.0 * PI },
            pre_asymptotic: pre,
            coverage: EstimatorCoverage {
                n_tets: n,
                upml_tets: upml.iter().filter(|&&u| u).count(),
                uncovered: if self.wave_port_faces > 0 {
                    [("wave_port", self.wave_port_faces)].into_iter().collect()
                } else {
                    Default::default()
                },
                ..Default::default()
            },
        };
        Ok(LevelOutcome {
            estimates: vec![est],
            n_dofs: space_dofs(m, ElementOrder::P1),
            eligible: None,
            upml: Some(upml),
            quantities: LevelQuantities::Custom(vec![("level".into(), ctx.level as f64)]),
            solve_s: 0.0,
            estimate_s: 0.0,
        })
    }

    fn prolong(&mut self, _coarse: &TetMesh, _step: &Refined) -> Result<(), AdaptError> {
        self.prolongs += 1;
        Ok(())
    }
}

fn spiral() -> TaggedTetMesh {
    let fx = read_spiral_smoke_fixture().expect("spiral smoke fixture");
    TaggedTetMesh {
        mesh: fx.mesh,
        tet_physical_tags: fx.tet_physical_tags,
        boundary_triangles: fx.boundary_triangles,
        triangle_physical_tags: fx.triangle_physical_tags,
    }
}

/// A point inside the spiral fixture (the centroid of tet 0) and a length
/// scale (its bounding-box diagonal).
fn spiral_focus(m: &TetMesh) -> ([f64; 3], f64) {
    let tet = m.tets[m.n_tets() / 2];
    let focus =
        std::array::from_fn(|d| tet.iter().map(|&v| m.nodes[v as usize][d]).sum::<f64>() / 4.0);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &m.nodes {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let diag = (0..3).map(|d| (hi[d] - lo[d]).powi(2)).sum::<f64>().sqrt();
    (focus, diag)
}

/// Golden 4: the DOF budget is measured after the conformity closure. On
/// the gmsh spiral, a sharply focused indicator with a small Dörfler
/// fraction marks few tets, whose closure cascades (the #865 review
/// measured 27–49 bisections per mark at 1 % marking). The budget is set so
/// that the uncapped step overshoots it: every level stays within
/// `max_dofs`, the overshooting step is capped and reported, and the loop
/// stops on `MaxDofs` with the final level close to the budget.
#[test]
fn golden4_budget_respected_after_closure_on_gmsh_spiral() {
    let mesh = spiral();
    let (focus, diag) = spiral_focus(&mesh.mesh);
    let n0 = space_dofs(&mesh.mesh, ElementOrder::P1);
    let max_dofs = n0 + n0 / 4;
    let mut solver = Synthetic::new(focus, 1e-3 * diag);
    solver.eta_rel = |_| 0.3;
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 60,
        max_dofs,
        marking: Marking::Dorfler { theta: 0.02 },
        ..AdaptOptions::default()
    };
    let bm = bisection_mesh(mesh, None).unwrap();
    let (report, bm) = adapt_with(bm, &opts, &mut solver).expect("adapt");
    let mut worst_ratio: f64 = 0.0;
    for h in &report.history {
        if let Some(s) = h.refinement {
            worst_ratio = worst_ratio.max(s.closure_ratio);
            eprintln!(
                "golden4: level {} {} DOFs, marked {} of {} requested ({:.3}% of tets), {} \
                 bisections (closure ratio {:.1}), -> {} DOFs, capped {}, {} trial(s)",
                h.level,
                h.n_dofs,
                s.n_marked,
                s.n_requested,
                100.0 * s.marked_fraction,
                s.n_bisections,
                s.closure_ratio,
                s.n_dofs_after,
                s.capped,
                s.budget_trials
            );
        }
    }
    eprintln!(
        "golden4: n0 = {n0}, max_dofs = {max_dofs}; {}",
        report.summary()
    );
    assert!(report.history.iter().all(|h| h.n_dofs <= max_dofs));
    assert!(space_dofs(&bm.mesh().mesh, ElementOrder::P1) <= max_dofs);
    assert_eq!(report.stop_reason, StopReason::MaxDofs);
    let capped: Vec<_> = report
        .warnings
        .iter()
        .filter_map(|w| match w {
            AdaptWarning::MarkingCapped { uncapped_dofs, .. } => Some(*uncapped_dofs),
            _ => None,
        })
        .collect();
    assert!(!capped.is_empty(), "no capped step reported");
    assert!(capped.iter().all(|&u| u > max_dofs));
    assert!(
        worst_ratio > 5.0,
        "closure cascades expected (worst ratio {worst_ratio})"
    );
    let last = report.last().n_dofs;
    assert!(
        (max_dofs - last) as f64 <= 0.05 * max_dofs as f64,
        "final {last} DOFs vs budget {max_dofs}"
    );
    assert!(report.summary().contains("NOT met"));
    assert_eq!(solver.prolongs, report.history.len() - 1);
}

// ---------------------------------------------------------------------------
// Golden 5: stopping reasons and warnings
// ---------------------------------------------------------------------------

fn run_synthetic(solver: &mut Synthetic, opts: &AdaptOptions) -> AdaptReport {
    let bm = bisection_mesh(unit_cube(3), None).unwrap();
    adapt_with(bm, opts, solver).expect("adapt").0
}

/// Golden 5a: `TargetMet` (eta_rel = 2^-level, target 0.1 → level 4),
/// `MaxIterations`, `NothingToMark`, and the pre-asymptotic guard: a target
/// reached on a pre-asymptotic estimate is not accepted.
#[test]
fn golden5_stop_reasons_synthetic() {
    let base = AdaptOptions {
        target_rel_error: 0.1,
        max_iterations: 20,
        max_dofs: 10_000_000,
        ..AdaptOptions::default()
    };
    // TargetMet.
    let mut s = Synthetic::new([0.3, 0.4, 0.5], 0.05);
    let r = run_synthetic(&mut s, &base);
    assert_eq!(r.stop_reason, StopReason::TargetMet);
    assert_eq!(r.history.len(), 5);
    assert!(r.target_met());
    assert!(r.last().eta_rel <= 0.1);
    assert!(r.summary().contains("target 1.0e-1 met"), "{}", r.summary());

    // MaxIterations.
    let mut s = Synthetic::new([0.3, 0.4, 0.5], 0.05);
    let r = run_synthetic(
        &mut s,
        &AdaptOptions {
            max_iterations: 3,
            ..base
        },
    );
    assert_eq!(r.stop_reason, StopReason::MaxIterations);
    assert_eq!(r.history.len(), 3);
    assert!(r.last().refinement.is_none());
    let sum = r.summary();
    assert!(sum.contains("NOT met within 3 levels"), "{sum}");
    assert!(sum.contains("needs about"), "{sum}");

    // Pre-asymptotic: eta_rel reaches the target at level 4 but levels < 6
    // are pre-asymptotic, so the loop runs to level 6.
    let mut s = Synthetic::new([0.3, 0.4, 0.5], 0.05);
    s.pre_asymptotic = |l| l < 6;
    let r = run_synthetic(&mut s, &base);
    assert_eq!(r.stop_reason, StopReason::TargetMet);
    assert_eq!(r.history.len(), 7);
    let pre: Vec<usize> = r
        .warnings
        .iter()
        .filter_map(|w| match w {
            AdaptWarning::TargetMetPreAsymptotic { level, .. } => Some(*level),
            _ => None,
        })
        .collect();
    assert_eq!(pre, vec![4, 5]);
    assert!(r.history[..6].iter().all(|h| h.eta_rel_bracket.is_none()));
    assert!(r.last().eta_rel_bracket.is_some());

    // NothingToMark: all the error sits in UPML tets (x > 0.5), which are
    // excluded from marking.
    let mut s = Synthetic::new([0.9, 0.5, 0.5], 0.05);
    s.upml = |c| c[0] > 0.5;
    s.only_upml_error = true;
    let r = run_synthetic(&mut s, &base);
    assert_eq!(r.stop_reason, StopReason::NothingToMark);
    assert_eq!(r.history.len(), 1);
    assert!(r.summary().contains("exclude_upml"), "{}", r.summary());
    assert!(r.warnings.iter().any(
        |w| matches!(w, AdaptWarning::CoverageIncomplete { upml_tets, .. } if *upml_tets > 0)
    ));
    // ... and with exclude_upml = false the UPML tets are refined.
    let mut s = Synthetic::new([0.9, 0.5, 0.5], 0.05);
    s.upml = |c| c[0] > 0.5;
    s.only_upml_error = true;
    let r = run_synthetic(
        &mut s,
        &AdaptOptions {
            exclude_upml: false,
            max_iterations: 2,
            ..base
        },
    );
    assert_eq!(r.stop_reason, StopReason::MaxIterations);
    assert!(r.history[0].refinement.unwrap().n_marked > 0);

    // Invalid options and an over-budget initial mesh are typed errors.
    let mut s = Synthetic::new([0.3, 0.4, 0.5], 0.05);
    let bm = bisection_mesh(unit_cube(3), None).unwrap();
    let e = adapt_with(
        bm.clone(),
        &AdaptOptions {
            marking: Marking::Dorfler { theta: 1.5 },
            ..base
        },
        &mut s,
    )
    .unwrap_err();
    assert!(matches!(e, AdaptError::InvalidOptions(_)), "{e}");
    let e = adapt_with(
        bm,
        &AdaptOptions {
            max_dofs: 10,
            ..base
        },
        &mut s,
    )
    .unwrap_err();
    assert!(matches!(e, AdaptError::InitialMeshOverBudget { .. }), "{e}");
}

/// Dörfler marking: the minimal bulk set, rank order, tie completion,
/// eligibility.
#[test]
fn dorfler_marking_rules() {
    let eta = [1.0, 4.0, 0.5, 4.0, 0.5, 0.0];
    assert_eq!(dorfler_mark(&eta, 0.5, None), vec![1, 3]);
    assert_eq!(dorfler_mark(&eta, 0.81, None), vec![1, 3, 0]);
    // 9 reaches 0.9·10 exactly at tet 0.
    assert_eq!(dorfler_mark(&eta, 0.9, None), vec![1, 3, 0]);
    // 9.5 reaches 0.92·10 with tet 2; tet 4 ties with it and is added.
    assert_eq!(dorfler_mark(&eta, 0.92, None), vec![1, 3, 0, 2, 4]);
    // θ = 1 marks every tet with a positive indicator, never a zero one.
    assert_eq!(dorfler_mark(&eta, 1.0, None), vec![1, 3, 0, 2, 4]);
    // Ties at the top are completed: 4 = 4 even though one reaches 0.4.
    assert_eq!(dorfler_mark(&eta, 0.3, None), vec![1, 3]);
    let elig = [true, false, true, true, true, true];
    // Total 6: tet 3 (4) reaches 0.5·6.
    assert_eq!(dorfler_mark(&eta, 0.5, Some(&elig)), vec![3]);
    assert!(dorfler_mark(&[0.0; 4], 0.5, None).is_empty());
}

/// The golden-5b problem: a unit cube (`m` cells per axis) with a
/// Silver-Müller top (`z = 1`), a lumped port on the strip
/// `z = 0, x ∈ [1/3, 2/3]` and PEC elsewhere, at `ω = 2`.
fn port_cube_spec<'a>(
    m: usize,
    eps: &'a (dyn Fn(&TetCtx) -> c64 + Sync),
    bc: &'a (dyn Fn(&FaceCtx) -> FaceBc + Sync),
    current: &'a (dyn Fn(&TetCtx, [f64; 3]) -> [c64; 3] + Sync),
    div: &'a (dyn Fn(&TetCtx, [f64; 3]) -> c64 + Sync),
) -> DrivenAdaptSpec<'a> {
    let mut spec = DrivenAdaptSpec::new(unit_cube(m), 2.0, eps, bc, current, div);
    spec.surfaces = vec![SurfaceImpedanceModel::Fixed(c(1.0))];
    spec.lumped_ports = vec![LumpedPortSpec {
        e_hat: [0.0, 1.0, 0.0],
        resistance: 1.0,
        width: 1.0 / 3.0,
        length: 1.0,
        v_inc: c(1.0),
    }];
    spec
}

fn port_cube_bc(f: &FaceCtx) -> FaceBc {
    if f.points.iter().all(|p| (p[2] - 1.0).abs() < 1e-12) {
        FaceBc::Impedance(0)
    } else if port_face(f) {
        FaceBc::LumpedPort(0)
    } else {
        FaceBc::Pec
    }
}

fn port_face(f: &FaceCtx) -> bool {
    f.points.iter().all(|p| p[2].abs() < 1e-12)
        && f.points
            .iter()
            .all(|p| p[0] >= 1.0 / 3.0 - 1e-12 && p[0] <= 2.0 / 3.0 + 1e-12)
}

/// Golden 5b: an impedance (Silver-Müller) surface and a lumped port are
/// estimated (#879): every level's estimate is COMPLETE, both kinds are
/// counted as covered Robin faces, and neither the warnings nor the
/// summary say INCOMPLETE. (Before #879 this golden checked that the same
/// spec was reported INCOMPLETE.)
#[test]
fn golden5b_impedance_and_port_faces_are_covered() {
    let eps = |_: &TetCtx| c(1.0);
    let current = |_: &TetCtx, _: [f64; 3]| [ZERO; 3];
    let div = |_: &TetCtx, _: [f64; 3]| ZERO;
    let spec = port_cube_spec(3, &eps, &port_cube_bc, &current, &div);
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 3,
        ..AdaptOptions::default()
    };
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("adapt");
    let sum = r.report.summary();
    eprintln!("golden5b: {sum}");
    assert!(
        !r.report
            .warnings
            .iter()
            .any(|w| matches!(w, AdaptWarning::CoverageIncomplete { .. })),
        "{:?}",
        r.report.warnings
    );
    assert!(r.report.history.iter().all(|h| h.coverage_complete));
    assert!(!sum.contains("INCOMPLETE"), "{sum}");
    let cov = &r.estimates[0].coverage;
    eprintln!("golden5b final coverage: {cov:?}");
    assert!(cov.is_complete());
    assert!(
        cov.robin_faces.get("silver_muller").copied().unwrap_or(0) > 0,
        "{cov:?}"
    );
    assert!(
        cov.robin_faces.get("lumped_port").copied().unwrap_or(0) > 0,
        "{cov:?}"
    );
    assert!(cov.robin_edges > 0);
    assert!(r.estimates[0].components.boundary > 0.0);
    assert!(r.solutions[0].e_edges.iter().any(|z| z.norm() > 0.0));
    assert_eq!(r.report.stop_reason, StopReason::MaxIterations);

    // The loop hands the estimator exactly the Robin data of the BCs it
    // solved with: the final estimate equals a direct estimate built from
    // the spec by hand (c = iω/Z_s for the cap; c = iω/(R w/l) and
    // g = 2c (V_inc/l) ê for the port), and the face counts match the
    // classification of the final mesh.
    let m = &r.mesh.mesh;
    let (mut cap, mut port, mut pec_f) = (Vec::new(), Vec::new(), Vec::new());
    for f in m.boundary_faces() {
        let ctx = FaceCtx {
            nodes: f,
            points: std::array::from_fn(|i| m.nodes[f[i] as usize]),
            tag: None,
        };
        match port_cube_bc(&ctx) {
            FaceBc::Impedance(_) => cap.push(f),
            FaceBc::LumpedPort(_) => port.push(f),
            _ => pec_f.push(f),
        }
    }
    assert_eq!(cov.robin_faces.get("silver_muller"), Some(&cap.len()));
    assert_eq!(cov.robin_faces.get("lumped_port"), Some(&port.len()));
    assert_eq!(cov.pec_faces, pec_f.len());
    let kinds = BoundaryKinds::new(BoundaryFaceKind::Pec)
        .with(&cap, BoundaryFaceKind::Robin(0))
        .with(&port, BoundaryFaceKind::Robin(1));
    let kind = |f: [u32; 3]| kinds.kind(f);
    let omega = 2.0;
    let robin = [
        RobinBoundary::impedance("silver_muller", c64::new(0.0, omega)),
        RobinBoundary {
            name: "lumped_port",
            coefficient: c64::new(0.0, omega * 3.0),
            drive: [ZERO, c64::new(0.0, omega * 3.0) * 2.0, ZERO],
        },
    ];
    let space = HcurlSpace::build(m, ElementOrder::P1);
    let eps_v = vec![c(1.0); m.n_tets()];
    let nu = vec![1.0; m.n_tets()];
    let f0 = |_: usize, _: [f64; 3]| [ZERO; 3];
    let d0 = |_: usize, _: [f64; 3]| ZERO;
    let direct = estimate_hcurl(
        &EstimatorInput::new(
            m,
            &space,
            &r.solutions[0].e_edges,
            c(omega * omega),
            &eps_v,
            &nu,
            &kind,
        )
        .with_source(VolumeSource { f: &f0, div_f: &d0 })
        .with_robin(&robin),
    )
    .expect("direct estimate");
    let d = (direct.eta - r.estimates[0].eta).abs() / direct.eta;
    eprintln!(
        "golden5b: loop eta {:.12e} vs direct {:.12e} ({d:.1e})",
        r.estimates[0].eta, direct.eta
    );
    assert!(
        d <= 1e-12,
        "the loop's Robin data differ from the spec: {d:e}"
    );
}

/// Golden 5c: on the port-fed cube the port's face and edge terms are a
/// material part of `η` (the field is singular at the port's edges), and
/// the Dörfler set concentrates at the port: most marked tets touch the
/// port strip's neighbourhood. Measured numbers are printed.
#[test]
fn golden5c_port_terms_are_material_and_marking_concentrates_at_the_port() {
    let eps = |_: &TetCtx| c(1.0);
    let current = |_: &TetCtx, _: [f64; 3]| [ZERO; 3];
    let div = |_: &TetCtx, _: [f64; 3]| ZERO;
    let spec = port_cube_spec(6, &eps, &port_cube_bc, &current, &div);
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 1,
        ..AdaptOptions::default()
    };
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("adapt");
    let est = &r.estimates[0];
    let m = &r.mesh.mesh;
    // Tets with a face on the port, and tets near the port strip.
    let port_faces: std::collections::HashSet<[u32; 3]> = m
        .boundary_faces()
        .into_iter()
        .filter(|f| {
            port_face(&FaceCtx {
                nodes: *f,
                points: std::array::from_fn(|i| m.nodes[f[i] as usize]),
                tag: None,
            })
        })
        .collect();
    let on_port: Vec<bool> = m
        .tets
        .iter()
        .map(|t| {
            (0..4).any(|skip| {
                let mut f: Vec<u32> = (0..4).filter(|&i| i != skip).map(|i| t[i]).collect();
                f.sort_unstable();
                port_faces.contains(&[f[0], f[1], f[2]])
            })
        })
        .collect();
    let near_port = |t: usize| {
        let cen: [f64; 3] = std::array::from_fn(|d| {
            m.tets[t]
                .iter()
                .map(|&v| m.nodes[v as usize][d])
                .sum::<f64>()
                / 4.0
        });
        let dx = (1.0 / 3.0 - cen[0]).max(cen[0] - 2.0 / 3.0).max(0.0);
        (dx * dx + cen[2] * cen[2]).sqrt() <= 0.25
    };
    let eta2 = est.eta * est.eta;
    let port_robin: f64 = (0..m.n_tets())
        .filter(|&t| on_port[t])
        .map(|t| est.eta_t2_terms[t].boundary + est.eta_t2_terms[t].boundary_edge)
        .sum();
    let marked = dorfler_mark(&est.eta_t2, 0.5, None);
    let near = marked.iter().filter(|&&t| near_port(t)).count();
    let near_frac_all =
        (0..m.n_tets()).filter(|&t| near_port(t)).count() as f64 / m.n_tets() as f64;
    eprintln!(
        "golden5c: port face+edge share of eta^2 = {:.3}; boundary {:.3e}, edge {:.3e}, eta^2          {eta2:.3e}; Dörfler marks {} tets, {near} near the port ({:.2}; {:.2} of all tets are)",
        port_robin / eta2,
        est.components.boundary,
        est.components.boundary_edge,
        marked.len(),
        near as f64 / marked.len() as f64,
        near_frac_all
    );
    assert!(est.coverage.is_complete());
    assert!(
        port_robin / eta2 >= 0.05,
        "port terms {:.3} of eta^2",
        port_robin / eta2
    );
    assert!(
        near as f64 / marked.len() as f64 >= 0.6,
        "only {near} of {} marked tets are near the port",
        marked.len()
    );
}

/// Golden 5d: a target reached on an asymptotic but INCOMPLETE estimate
/// (uncovered wave-port faces, or UPML tets) is not declared met: the loop
/// stops with `TargetMetIncomplete`, `target_met()` is false and the summary
/// says the target is NOT verified.
#[test]
fn golden5d_target_on_an_incomplete_estimate_is_not_met() {
    let base = AdaptOptions {
        target_rel_error: 0.1,
        max_iterations: 20,
        max_dofs: 10_000_000,
        ..AdaptOptions::default()
    };
    for case in ["wave_port", "upml"] {
        let mut s = Synthetic::new([0.3, 0.4, 0.5], 0.05);
        if case == "wave_port" {
            s.wave_port_faces = 7;
        } else {
            s.upml = |c| c[0] > 0.9;
        }
        let r = run_synthetic(&mut s, &base);
        let sum = r.summary();
        eprintln!("golden5d {case}: {sum}");
        assert_eq!(r.stop_reason, StopReason::TargetMetIncomplete, "{case}");
        assert!(!r.target_met());
        assert_eq!(
            r.history.len(),
            5,
            "{case}: stops where the target is reached"
        );
        assert!(sum.contains("NOT verified"), "{sum}");
        assert!(
            !sum.contains("met;") && !sum.contains("1.0e-1 met"),
            "{sum}"
        );
        assert!(sum.contains("INCOMPLETE"), "{sum}");
        assert!(
            r.warnings
                .iter()
                .any(|w| matches!(w, AdaptWarning::CoverageIncomplete { .. }))
        );
        assert_eq!(r.stop_reason.name(), "target_met_incomplete");
    }
}

// ---------------------------------------------------------------------------
// Golden 6: determinism
// ---------------------------------------------------------------------------

/// Golden 6: the loop has no randomness (ties are broken by index and
/// completed at the Dörfler threshold), so two runs give bit-identical mesh
/// sequences: on a real eigen run (thick-L) and on the gmsh spiral with the
/// synthetic indicator.
#[test]
fn golden6_deterministic_mesh_sequence() {
    let (a, ma) = thick_l_eigen(Marking::Dorfler { theta: 0.5 }, 1_000_000, 7, 1.0, 1);
    let (b, mb) = thick_l_eigen(Marking::Dorfler { theta: 0.5 }, 1_000_000, 7, 1.0, 1);
    assert_eq!(ma, mb);
    assert_eq!(
        a.history.iter().map(|h| h.n_tets).collect::<Vec<_>>(),
        b.history.iter().map(|h| h.n_tets).collect::<Vec<_>>()
    );
    for (x, y) in a.history.iter().zip(&b.history) {
        assert_eq!(eigen_lambdas(x), eigen_lambdas(y));
        assert_eq!(x.eta_rel, y.eta_rel);
    }
    let run = || {
        let mesh = spiral();
        let (focus, diag) = spiral_focus(&mesh.mesh);
        let mut s = Synthetic::new(focus, 1e-2 * diag);
        let opts = AdaptOptions {
            target_rel_error: 0.0,
            max_iterations: 4,
            ..AdaptOptions::default()
        };
        adapt_with(bisection_mesh(mesh, None).unwrap(), &opts, &mut s)
            .unwrap()
            .1
            .into_mesh()
    };
    assert_eq!(run(), run());
}

// ---------------------------------------------------------------------------
// Golden 7: periodic
// ---------------------------------------------------------------------------

/// Golden 7: an x-periodic slab `[0,1] × [0,1] × [0,½]`, PEC on the y and z
/// faces, exact `E = (0, 0, sin 2πx sin πy)` at `ω = π`
/// (`f = (5π² − π²)E`). The loop refines through the mirrored periodic
/// bisection (re-matched by #839 after every step); the seam stays matched
/// node for node, and the true error falls level by level.
#[test]
fn golden7_periodic_driven_adapts_and_stays_matched() {
    let omega = PI;
    let mesh = untagged(box_mesh_with(
        [4, 4, 2],
        [1.0, 1.0, 0.5],
        [0.0; 3],
        |_, _, _| true,
    ));
    let pairs = box_periodic_pairs(&mesh.mesh, &[0]);
    let eps = |_: &TetCtx| c(1.0);
    let psi = |x: [f64; 3]| (2.0 * PI * x[0]).sin() * (PI * x[1]).sin();
    let current = move |_: &TetCtx, x: [f64; 3]| {
        [ZERO, ZERO, c(4.0 * PI * PI * psi(x)) / c64::new(0.0, omega)]
    };
    let div = |_: &TetCtx, _: [f64; 3]| ZERO;
    let errs: Mutex<Vec<(usize, f64, usize, usize)>> = Mutex::new(Vec::new());
    let observe = |ctx: &LevelContext<'_>, sols: &[DrivenSolution]| {
        let m = &ctx.mesh.mesh;
        assert!(ctx.periodic_map.is_some(), "periodic map on every level");
        let space = HcurlSpace::build(m, ElementOrder::P1);
        let quad = tet_quad_deg4();
        let (mut e2, mut n2) = (0.0, 0.0);
        for t in 0..m.n_tets() {
            let tet = m.tets[t];
            let v: [[f64; 3]; 4] = std::array::from_fn(|i| m.nodes[tet[i] as usize]);
            let vol = tet_volume(&v);
            for (b, w) in &quad {
                let p: [f64; 3] = std::array::from_fn(|d| (0..4).map(|i| b[i] * v[i][d]).sum());
                let ea = psi(p);
                let eh = space.field_at(m, t, *b, &sols[0].e_edges);
                e2 += w * vol * ((c(ea) - eh[2]).norm_sqr() + eh[0].norm_sqr() + eh[1].norm_sqr());
                n2 += w * vol * ea * ea;
            }
        }
        let x0 = m.nodes.iter().filter(|p| p[0].abs() < 1e-12).count();
        let x1 = m
            .nodes
            .iter()
            .filter(|p| (p[0] - 1.0).abs() < 1e-12)
            .count();
        errs.lock()
            .unwrap()
            .push((m.n_tets(), (e2 / n2).sqrt(), x0, x1));
    };
    let mut spec = DrivenAdaptSpec::new(mesh, omega, &eps, &pec, &current, &div);
    spec.periodic = Some(PeriodicSpec {
        pairs,
        options: PeriodicMatchOptions::default(),
    });
    spec.observer = Some(&observe);
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 6,
        ..AdaptOptions::default()
    };
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("periodic adapt");
    let errs = errs.into_inner().unwrap();
    for (l, e) in errs.iter().enumerate() {
        eprintln!(
            "golden7: level {l}: {} tets, rel L2 error {:.4e}, seam nodes x=0 {} / x=1 {}",
            e.0, e.1, e.2, e.3
        );
    }
    let map = r.periodic_map.as_ref().expect("final periodic map");
    assert_eq!(map.report().n_snapped(), 0);
    for (l, e) in errs.iter().enumerate() {
        assert_eq!(e.2, e.3, "level {l}: seam node counts differ");
        if l > 0 {
            assert!(e.1 < errs[l - 1].1, "level {l}: error did not fall");
        }
    }
    assert!(errs.last().unwrap().1 < 0.6 * errs[0].1);
    assert!(errs.last().unwrap().0 > 2 * errs[0].0);
}

/// Golden 7b: the periodic **eigen** path. The x-periodic slab
/// `[0,1] × [0,1] × [0,½]` with PEC y and z faces has the zero-phase mode
/// `E = (0, 0, sin πy)`, `λ = π²` (x-independent). Adapting it tracks the
/// mode through the mirrored refinement (overlap ≥ 0.95 from a 108-tet
/// start; the next zero-phase modes are at ≥ 4π², so this is
/// discretisation difference, not a swap), keeps the seam
/// matched, and converges `λ_h` towards π². The p=1 eigenvalue error of
/// this smooth mode is not monotone on bisection meshes (it changes sign);
/// uniform refinement oscillates the same way (measured: 4.6e-3, 7.1e-4,
/// 1.5e-3, 1.1e-3, 1.7e-4 over levels 3–7), and the periodic run matches
/// the equivalent natural-x run level by level, so the bar is on the
/// overall reduction.
#[test]
fn golden7b_periodic_eigen_adapts_and_tracks_the_mode() {
    let mesh = untagged(box_mesh_with(
        [3, 3, 2],
        [1.0, 1.0, 0.5],
        [0.0; 3],
        |_, _, _| true,
    ));
    let pairs = box_periodic_pairs(&mesh.mesh, &[0]);
    let eps = |_: &TetCtx| 1.0;
    let mut spec = EigenAdaptSpec::new(mesh, 0.8 * PI * PI, 1, &eps, &pec);
    spec.periodic = Some(PeriodicSpec {
        pairs,
        options: PeriodicMatchOptions::default(),
    });
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 6,
        ..AdaptOptions::default()
    };
    let opts = AdaptOptions {
        max_iterations: 8,
        ..opts
    };
    let r = adapt_eigen::<B>(&spec, &opts, &device()).expect("periodic eigen adapt");
    let lam = PI * PI;
    let errs: Vec<f64> = r
        .report
        .history
        .iter()
        .map(|h| (eigen_lambdas(h)[0] - lam).abs() / lam)
        .collect();
    for (h, e) in r.report.history.iter().zip(&errs) {
        eprintln!(
            "golden7b: level {} {} tets λ_h {:.8} rel err {e:.3e} eta_rel {:.3e}",
            h.level,
            h.n_tets,
            eigen_lambdas(h)[0],
            h.eta_rel
        );
        if let LevelQuantities::Eigen(d) = &h.quantities
            && h.level > 0
        {
            assert!(d[0].overlap.unwrap() >= 0.95, "overlap {:?}", d[0].overlap);
        }
    }
    let m = &r.mesh.mesh;
    let x0 = m.nodes.iter().filter(|p| p[0].abs() < 1e-12).count();
    let x1 = m
        .nodes
        .iter()
        .filter(|p| (p[0] - 1.0).abs() < 1e-12)
        .count();
    assert_eq!(x0, x1);
    assert!(r.periodic_map.is_some());
    assert!(*errs.last().unwrap() < 0.25 * errs[0], "λ errors {errs:?}");
    assert!(r.report.last().n_tets > 2 * r.report.history[0].n_tets);
}

// ---------------------------------------------------------------------------
// Golden 8: tagged (port) faces
// ---------------------------------------------------------------------------

/// Golden 8: a tagged planar boundary face (tag 7 on `z = 0`, bound to a
/// natural "port" condition by its tag; PEC elsewhere) under a source
/// concentrated next to it. On every level the tagged triangles stay
/// boundary faces on `z = 0` (planar), their area stays 1, and the face is
/// actually refined. This is the compatibility wave/hybrid port faces rely
/// on (#860); port-accuracy-driven marking is Phase 5.
#[test]
fn golden8_tagged_port_face_stays_planar_and_conserved() {
    let mut mesh = unit_cube(3);
    let bf = mesh.mesh.boundary_faces();
    for f in bf {
        if f.iter()
            .all(|&v| mesh.mesh.nodes[v as usize][2].abs() < 1e-12)
        {
            mesh.boundary_triangles.push(f);
            mesh.triangle_physical_tags.push(7);
        }
    }
    let n_tagged0 = mesh.boundary_triangles.len();
    let eps = |_: &TetCtx| c(1.0);
    let bc = |f: &FaceCtx| {
        if f.tag == Some(7) {
            FaceBc::Natural
        } else {
            FaceBc::Pec
        }
    };
    // J = g(x) ŷ with a Gaussian g centred just above the port face.
    let g = |x: [f64; 3]| {
        let d2 = (x[0] - 0.5).powi(2) + (x[1] - 0.5).powi(2) + (x[2] - 0.1).powi(2);
        (-d2 / 0.02).exp()
    };
    let current = move |_: &TetCtx, x: [f64; 3]| [ZERO, c(g(x)), ZERO];
    let div = move |_: &TetCtx, x: [f64; 3]| c(-2.0 * (x[1] - 0.5) / 0.02 * g(x));
    let rows: Mutex<Vec<(usize, f64, bool)>> = Mutex::new(Vec::new());
    let observe = |ctx: &LevelContext<'_>, _: &[DrivenSolution]| {
        let tm = ctx.mesh;
        let bset: std::collections::BTreeSet<[u32; 3]> =
            tm.mesh.boundary_faces().into_iter().collect();
        let mut area = 0.0;
        let mut ok = true;
        for (t, &tag) in tm.boundary_triangles.iter().zip(&tm.triangle_physical_tags) {
            if tag != 7 {
                continue;
            }
            let mut s = *t;
            s.sort_unstable();
            ok &= bset.contains(&s);
            let p: [[f64; 3]; 3] = std::array::from_fn(|i| tm.mesh.nodes[t[i] as usize]);
            ok &= p.iter().all(|q| q[2] == 0.0);
            let u: [f64; 3] = std::array::from_fn(|d| p[1][d] - p[0][d]);
            let v: [f64; 3] = std::array::from_fn(|d| p[2][d] - p[0][d]);
            area += 0.5 * (u[0] * v[1] - u[1] * v[0]).abs();
        }
        rows.lock()
            .unwrap()
            .push((tm.triangles_with_tag(7).len(), area, ok));
    };
    let mut spec = DrivenAdaptSpec::new(mesh, 2.0, &eps, &bc, &current, &div);
    spec.observer = Some(&observe);
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 6,
        ..AdaptOptions::default()
    };
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("adapt");
    let rows = rows.into_inner().unwrap();
    for (l, row) in rows.iter().enumerate() {
        eprintln!(
            "golden8: level {l}: {} tagged triangles, area {:.15}, planar+boundary {}",
            row.0, row.1, row.2
        );
        assert!(
            row.2,
            "level {l}: a tagged triangle left the plane or the boundary"
        );
        assert!((row.1 - 1.0).abs() < 1e-12, "level {l}: area {}", row.1);
    }
    assert!(
        rows.last().unwrap().0 > n_tagged0,
        "the port face was never refined"
    );
    assert!(r.report.history.iter().all(|h| h.coverage_complete));
}

// ---------------------------------------------------------------------------
// Golden 9: warm start, p=2, multi-frequency
// ---------------------------------------------------------------------------

fn iterations(r: &AdaptReport) -> Vec<usize> {
    r.history
        .iter()
        .map(|h| match &h.quantities {
            LevelQuantities::Driven(d) => d[0].iterations.expect("iterative"),
            _ => unreachable!(),
        })
        .collect()
}

/// Golden 9a: warm-starting the iterative path from the exactly prolonged
/// previous solution is **correct** (same mesh sequence, same errors to
/// solver tolerance, residual bar met) and its guard works (a guess no
/// better than zero is discarded). It is **not** an iteration saving: the
/// prolonged guess is Galerkin-orthogonal to the coarse space, so its whole
/// residual sits in the new fine-scale components, `‖b − A x₀‖/‖b‖` is
/// 0.5–2 (measured), and Jacobi / ILU(0) / AMS COCG with a relative
/// residual stop need as many iterations as from zero (measured on this
/// cube to 6k DOFs: Jacobi 902 warm vs 690 cold, ILU(0) 1150 vs 1106, AMS
/// 288 vs 280). This is why `warm_start` is off by default.
#[test]
fn golden9a_warm_start_is_correct_and_guarded() {
    let mode = SolverMode::Iterative(IterativeSettings::new(1e-10, 20_000));
    let (warm, ew) = smooth_cube(
        Marking::Dorfler { theta: 0.5 },
        1_000_000,
        7,
        ElementOrder::P1,
        mode,
        true,
        vec![PI],
    );
    let (cold, ec) = smooth_cube(
        Marking::Dorfler { theta: 0.5 },
        1_000_000,
        7,
        ElementOrder::P1,
        mode,
        false,
        vec![PI],
    );
    let (iw, ic) = (iterations(&warm), iterations(&cold));
    eprintln!("golden9a: Krylov iterations per level, warm {iw:?}, cold {ic:?}");
    assert_eq!(
        warm.history.iter().map(|h| h.n_tets).collect::<Vec<_>>(),
        cold.history.iter().map(|h| h.n_tets).collect::<Vec<_>>()
    );
    for (a, b) in ew.iter().zip(&ec) {
        assert!((a.1 - b.1).abs() <= 1e-6 * b.1, "error {} vs {}", a.1, b.1);
    }
    let mut n_warm = 0;
    for h in &warm.history[1..] {
        let LevelQuantities::Driven(d) = &h.quantities else {
            unreachable!()
        };
        let r0 = d[0]
            .warm_residual_rel
            .expect("a prolonged guess on every later level");
        eprintln!("golden9a: level {} guess residual {r0:.3}", h.level);
        assert_eq!(
            d[0].warm_started,
            r0 < 1.0,
            "the guard discards guesses with r0 >= 1"
        );
        n_warm += usize::from(d[0].warm_started);
        assert!(d[0].residual_rel <= 1e-9, "residual {}", d[0].residual_rel);
    }
    assert!(n_warm > 0, "no level was warm-started");
    for h in &cold.history {
        let LevelQuantities::Driven(d) = &h.quantities else {
            unreachable!()
        };
        assert!(!d[0].warm_started && d[0].warm_residual_rel.is_none());
    }
}

/// Golden 9b: p=2 runs through the same loop (exact p=2 prolongation, the
/// p=2 `HcurlSpace` rebuilt per level), its true error falls, and the
/// report flags the estimator's unvalidated effectivity at p=2.
#[test]
fn golden9b_p2_driven_runs_and_flags_unvalidated_order() {
    let (r, e) = smooth_cube(
        Marking::Dorfler { theta: 0.5 },
        1_000_000,
        4,
        ElementOrder::P2,
        SolverMode::Direct,
        true,
        vec![PI],
    );
    for (l, (n, err)) in e.iter().enumerate() {
        eprintln!("golden9b: level {l}: {n} p=2 DOFs, rel energy error {err:.4e}");
    }
    assert!(r.warnings.iter().any(|w| matches!(
        w,
        AdaptWarning::UnvalidatedOrder {
            order: ElementOrder::P2
        }
    )));
    for l in 1..e.len() {
        assert!(e[l].1 < e[l - 1].1);
    }
    // The budget counts p=2 DOFs (2 per edge + 2 per face), as the space.
    for (h, (n, _)) in r.history.iter().zip(&e) {
        assert_eq!(h.n_dofs as f64, *n);
    }
}

/// Golden 9c: with an adaptation frequency set, every level reports one
/// entry per frequency and `eta_rel` is their max.
#[test]
fn golden9c_multi_frequency_marks_on_the_max() {
    let (r, _) = smooth_cube(
        Marking::Dorfler { theta: 0.5 },
        1_000_000,
        4,
        ElementOrder::P1,
        SolverMode::Direct,
        true,
        vec![PI, 1.2 * PI],
    );
    for h in &r.history {
        let LevelQuantities::Driven(d) = &h.quantities else {
            unreachable!()
        };
        assert_eq!(d.len(), 2);
        let max = d.iter().map(|x| x.eta_rel).fold(0.0, f64::max);
        assert_eq!(h.eta_rel, max);
        eprintln!(
            "golden9c: level {} eta_rel(π) {:.3e} eta_rel(1.2π) {:.3e}",
            h.level, d[0].eta_rel, d[1].eta_rel
        );
    }
}

/// Unsupported combinations are typed errors, not silent fallbacks.
#[test]
fn unsupported_combinations_are_rejected() {
    let eps = |_: &TetCtx| c(1.0);
    let current = |_: &TetCtx, _: [f64; 3]| [ZERO; 3];
    let div = |_: &TetCtx, _: [f64; 3]| ZERO;
    let mesh = unit_cube(2);
    let opts = AdaptOptions::default();
    // Periodic + iterative.
    let mut spec = DrivenAdaptSpec::new(mesh.clone(), 1.0, &eps, &pec, &current, &div);
    spec.periodic = Some(PeriodicSpec {
        pairs: box_periodic_pairs(&mesh.mesh, &[0]),
        options: PeriodicMatchOptions::default(),
    });
    spec.solver = SolverMode::Iterative(IterativeSettings::new(1e-8, 100));
    assert!(matches!(
        adapt_driven::<B>(&spec, &opts, &device()),
        Err(AdaptError::Unsupported(_))
    ));
    // p=2 + periodic.
    let mut spec = DrivenAdaptSpec::new(mesh.clone(), 1.0, &eps, &pec, &current, &div);
    spec.order = ElementOrder::P2;
    spec.periodic = Some(PeriodicSpec {
        pairs: box_periodic_pairs(&mesh.mesh, &[0]),
        options: PeriodicMatchOptions::default(),
    });
    assert!(matches!(
        adapt_driven::<B>(&spec, &opts, &device()),
        Err(AdaptError::Unsupported(_))
    ));
    // p=2 + an impedance surface runs (#836 Phase 1b surface terms).
    let sm = |f: &FaceCtx| {
        if f.points.iter().all(|p| p[2].abs() < 1e-12) {
            FaceBc::Impedance(0)
        } else {
            FaceBc::Pec
        }
    };
    let src = |_: &TetCtx, x: [f64; 3]| [c(x[2]), ZERO, ZERO];
    let mut spec = DrivenAdaptSpec::new(mesh.clone(), 2.0, &eps, &sm, &src, &div);
    spec.order = ElementOrder::P2;
    spec.surfaces = vec![SurfaceImpedanceModel::Fixed(c(1.0))];
    let r = adapt_driven::<B>(
        &spec,
        &AdaptOptions {
            max_iterations: 2,
            target_rel_error: 0.0,
            ..opts
        },
        &device(),
    )
    .expect("p=2 with a Silver-Müller face");
    assert_eq!(r.report.history.len(), 2);
    // Static problem.
    let spec = DrivenAdaptSpec::new(mesh.clone(), 0.0, &eps, &pec, &current, &div);
    assert!(matches!(
        adapt_driven::<B>(&spec, &opts, &device()),
        Err(AdaptError::InvalidSpec(_))
    ));
    // Eigen with an impedance face.
    let eps_r = |_: &TetCtx| 1.0;
    let imp = |_: &FaceCtx| FaceBc::Impedance(0);
    let spec = EigenAdaptSpec::new(mesh, 10.0, 1, &eps_r, &imp);
    assert!(matches!(
        adapt_eigen::<B>(&spec, &opts, &device()),
        Err(AdaptError::Unsupported(_))
    ));
}

/// The near-degenerate pair of golden 5e: the `(1,0,1)` and `(0,1,1)` modes
/// of the PEC box `1 × 0.99 × 0.7` (`λ/π² = 3.0408, 3.0611`, 0.7 % apart),
/// with the shift between them and one tracked mode.
fn swapping_pair(marking: Marking, extra_candidates: usize) -> AdaptReport {
    let b = 0.99;
    let mesh = untagged(box_mesh_with(
        [3, 3, 2],
        [1.0, b, 0.7],
        [0.0; 3],
        |_, _, _| true,
    ));
    let eps = |_: &TetCtx| 1.0;
    let l101 = PI * PI * (1.0 + 1.0 / 0.49);
    let l011 = PI * PI * (1.0 / (b * b) + 1.0 / 0.49);
    let mut spec = EigenAdaptSpec::new(mesh, 0.5 * (l101 + l011), 1, &eps, &pec);
    spec.extra_candidates = extra_candidates;
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 5,
        marking,
        ..AdaptOptions::default()
    };
    adapt_eigen::<B>(&spec, &opts, &device())
        .expect("eigen adapt")
        .report
}

/// Golden 5e: a lost mode stops the loop **on the level it is lost**.
///
/// The near-degenerate pair swaps under refinement: with no extra
/// candidates (`extra_candidates = 0`) the only candidate on a refined mesh
/// is the mode closest to the shift, which becomes the neighbour. The
/// overlap is checked on every level: the loop stops with `ModeLost` on the
/// first level whose overlap is below 0.5 (that level is recorded but not
/// refined, and carries the `ModeTracking` warning), and every earlier level
/// has an overlap ≥ 0.5. Measured (overlap per level):
///
/// - uniform: 0.136 on level 1 → stops at level 1;
/// - Dörfler 0.5: 0.978, 0.865, 0.767, then 0.349 on level 4 → stops at
///   level 4.
///
/// Control: with the default two extra candidates the same runs keep the
/// mode (every overlap ≥ 0.5) and stop on `MaxIterations`.
#[test]
fn golden5e_lost_mode_stops_on_the_level_it_is_lost() {
    for marking in [Marking::Uniform, Marking::Dorfler { theta: 0.5 }] {
        let r = swapping_pair(marking, 0);
        let overlaps: Vec<Option<f64>> = r
            .history
            .iter()
            .map(|h| match &h.quantities {
                LevelQuantities::Eigen(d) => d[0].overlap,
                _ => unreachable!(),
            })
            .collect();
        let sum = r.summary();
        eprintln!("golden5e {marking:?}: overlaps {overlaps:?}; {sum}");
        assert_eq!(r.stop_reason, StopReason::ModeLost, "{marking:?}");
        assert!(!r.target_met());
        let lost = r.history.len() - 1;
        assert!(lost >= 1);
        assert!(overlaps[lost].unwrap() < 0.5, "{overlaps:?}");
        assert!(
            overlaps[1..lost].iter().all(|o| o.unwrap() >= 0.5),
            "an earlier level was already lost: {overlaps:?}"
        );
        assert!(r.last().refinement.is_none(), "the lost level was refined");
        assert!(r.history[..lost].iter().all(|h| h.refinement.is_some()));
        let tracking: Vec<usize> = r
            .warnings
            .iter()
            .filter_map(|w| match w {
                AdaptWarning::ModeTracking { level, .. } => Some(*level),
                _ => None,
            })
            .collect();
        assert_eq!(tracking, vec![lost]);
        assert!(sum.contains("LOST"), "{sum}");
        assert!(sum.contains("stopped on mode_lost"), "{sum}");

        let ok = swapping_pair(marking, 2);
        eprintln!("golden5e control {marking:?}: {}", ok.summary());
        assert_eq!(ok.stop_reason, StopReason::MaxIterations);
        assert!(
            !ok.warnings
                .iter()
                .any(|w| matches!(w, AdaptWarning::ModeTracking { .. }))
        );
    }
}

// ---------------------------------------------------------------------------
// Golden 5f / 5g: port-accuracy marks drive the loop (Epic #835 Phase 5,
// issue #1898)
// ---------------------------------------------------------------------------

const WAVE_PORT_TAG: i32 = 7;

/// A unit cube (`m` cells per axis) with its whole `z = 0` face tagged
/// [`WAVE_PORT_TAG`]: one wave port face of `2 m²` triangles, whose tag
/// carries through refinement.
fn wave_port_cube(m: usize) -> TaggedTetMesh {
    let mut mesh = unit_cube(m);
    for f in mesh.mesh.boundary_faces() {
        if f.iter()
            .all(|&v| mesh.mesh.nodes[v as usize][2].abs() < 1e-12)
        {
            mesh.boundary_triangles.push(f);
            mesh.triangle_physical_tags.push(WAVE_PORT_TAG);
        }
    }
    mesh
}

/// A matched propagating mode with the relative `β` estimate `estimate`.
fn mode_accuracy(estimate: f64) -> ModeAccuracy {
    ModeAccuracy {
        beta: c(1.0),
        beta_refined: c(1.0 + estimate),
        match_overlap: 1.0,
        rel_change: estimate / 4.0,
        rate: NOMINAL_RATE,
        estimate,
        ez_energy_fraction: 0.0,
    }
}

/// The marks a mode with the `β` estimate `estimate` makes on the port face
/// of `mesh`, against the port's default threshold
/// ([`DEFAULT_ACCURACY_THRESHOLD`], 0.5 %): over it, the mode marks the bulk
/// set of an indicator that is 1 on the triangles of the first column of
/// cells (`x ≤ 1/3`) and 0 elsewhere, so the owners of those triangles are
/// the marks.
fn wave_port_marks(mesh: &TaggedTetMesh, estimate: f64) -> PortMarks {
    let tris = mesh.triangles_with_tag(WAVE_PORT_TAG);
    let eta: Vec<f64> = tris
        .iter()
        .map(|t| {
            let first_column = t
                .iter()
                .all(|&v| mesh.mesh.nodes[v as usize][0] <= 1.0 / 3.0 + 1e-12);
            f64::from(first_column)
        })
        .collect();
    let owners = PortFaceOwners::new(&mesh.mesh, &tris).expect("the port face is on the mesh");
    let accuracy = mode_accuracy(estimate);
    let mut marks = PortMarks::new(0.5).expect("theta");
    marks
        .mark_face(
            &owners,
            DEFAULT_ACCURACY_THRESHOLD,
            &[ModeMarkInput {
                propagating: true,
                accuracy: Some(&accuracy),
                eta_t: &eta,
            }],
        )
        .expect("the indicator has one entry per face triangle");
    marks
}

/// The synthetic solver with one wave port on the tagged face: the volume
/// estimate leaves the face uncovered (`"wave_port"`), and every level's
/// [`LevelSolver::port_level`] reports the marks of [`wave_port_marks`] for
/// the fixed estimate, with the face covered unless `covered` is `false`.
struct WavePorted {
    volume: Synthetic,
    estimate: f64,
    covered: bool,
    last: Option<PortLevel>,
    /// The volume indicator of every level, as reported to the loop.
    indicators: Vec<Vec<f64>>,
    /// Per refinement, the coarse tets that were cut (more than one child).
    bisected: Vec<Vec<usize>>,
}

impl WavePorted {
    fn new(estimate: f64, covered: bool) -> Self {
        // A flat volume indicator (delta = 1/2) centred on the port face:
        // its Dörfler set is a large share of the cube that overlaps the
        // port marks without holding them, so the union deduplicates and
        // adds.
        let mut volume = Synthetic::new([0.5, 0.5, 0.0], 0.5);
        volume.eta_rel = |_| 0.05;
        Self {
            volume,
            estimate,
            covered,
            last: None,
            indicators: Vec::new(),
            bisected: Vec::new(),
        }
    }

    fn run(&mut self, opts: &AdaptOptions) -> AdaptReport {
        let bm = bisection_mesh(wave_port_cube(3), None).unwrap();
        adapt_with(bm, opts, self).expect("adapt").0
    }
}

impl LevelSolver for WavePorted {
    fn order(&self) -> ElementOrder {
        ElementOrder::P1
    }

    fn solve_level(&mut self, ctx: &LevelContext<'_>) -> Result<LevelOutcome, AdaptError> {
        self.volume.wave_port_faces = ctx.mesh.triangles_with_tag(WAVE_PORT_TAG).len();
        let out = self.volume.solve_level(ctx)?;
        self.indicators.push(out.estimates[0].eta_t2.clone());
        let marks = wave_port_marks(ctx.mesh, self.estimate);
        self.last = Some(PortLevel {
            marks,
            covered: if self.covered {
                [("wave_port", self.volume.wave_port_faces)]
                    .into_iter()
                    .collect()
            } else {
                Default::default()
            },
        });
        Ok(out)
    }

    fn port_level(&mut self, _level: usize) -> Option<PortLevel> {
        self.last.take()
    }

    fn prolong(&mut self, coarse: &TetMesh, step: &Refined) -> Result<(), AdaptError> {
        let mut children = vec![0usize; coarse.n_tets()];
        for &p in &step.parent_of_tet {
            children[p] += 1;
        }
        let cut: Vec<usize> = (0..coarse.n_tets()).filter(|&t| children[t] > 1).collect();
        self.bisected.push(cut);
        self.volume.prolong(coarse, step)
    }
}

/// Golden 5f: a port estimate over its threshold keeps the loop refining
/// after the volume target is met, and an estimated port face is no longer
/// uncovered.
///
/// Volume `eta_rel` = 0.05 against the target 0.1 on every level: without
/// port marks the loop stops on `TargetMet` at level 0 (golden 5a). With the
/// port's `β` estimate at 5 % against the 0.5 % threshold:
///
/// - budget available: levels 0, 1 and 2 are solved and the first two are
///   refined (`MaxIterations`), none stopping on the met volume target, each
///   recorded with `TargetMetPortAccuracy`; with the face reported covered
///   every level is COMPLETE and no coverage warning is raised;
/// - budget exhausted (`max_dofs` = the initial DOFs): nothing is refined
///   and the loop stops on `MaxDofs`, the target NOT met.
///
/// Controls: an estimate within the threshold stops on `TargetMet` at level 0
/// when the face is covered, and on `TargetMetIncomplete` with a warning
/// naming `wave_port` when it is not; neither raises `TargetMetPortAccuracy`.
/// Marks without coverage keep refining, and the warning stays.
#[test]
fn golden5f_port_estimates_drive_refinement_past_the_volume_target() {
    let base = AdaptOptions {
        target_rel_error: 0.1,
        max_iterations: 3,
        max_dofs: 10_000_000,
        ..AdaptOptions::default()
    };
    let n0 = space_dofs(&wave_port_cube(3).mesh, ElementOrder::P1);

    let mut s = WavePorted::new(0.05, true);
    let r = s.run(&base);
    eprintln!("golden5f over threshold, covered: {}", r.summary());
    assert_eq!(r.stop_reason, StopReason::MaxIterations);
    assert_eq!(r.history.len(), 3);
    assert!(!r.target_met());
    assert!(
        r.history.iter().all(|h| h.eta_rel <= 0.1),
        "the volume target is met on every level"
    );
    assert_eq!(s.volume.prolongs, 2, "refinements after the met target");
    assert!(r.history[..2].iter().all(|h| h.refinement.is_some()));
    assert!(r.history.iter().all(|h| h.coverage_complete));
    assert!(
        !r.warnings
            .iter()
            .any(|w| matches!(w, AdaptWarning::CoverageIncomplete { .. })),
        "an estimated port face is covered"
    );
    let not_accepted: Vec<usize> = r
        .warnings
        .iter()
        .filter_map(|w| match w {
            AdaptWarning::TargetMetPortAccuracy { level, .. } => Some(*level),
            _ => None,
        })
        .collect();
    assert_eq!(
        not_accepted,
        vec![0, 1, 2],
        "why the target was not accepted"
    );
    assert!(r.summary().contains("NOT met within 3 levels"));

    let opts = AdaptOptions {
        max_dofs: n0,
        ..base
    };
    let mut s = WavePorted::new(0.05, true);
    let r = s.run(&opts);
    let sum = r.summary();
    eprintln!("golden5f over threshold, budget exhausted: {sum}");
    assert_eq!(r.stop_reason, StopReason::MaxDofs);
    assert_eq!(r.history.len(), 1);
    assert!(!r.target_met());
    assert_eq!(s.volume.prolongs, 0);
    assert!(r.last().refinement.is_none());
    assert!(
        sum.contains("stopped on max_dofs") && sum.contains("NOT met"),
        "{sum}"
    );
    assert!(
        r.warnings
            .iter()
            .any(|w| matches!(w, AdaptWarning::TargetMetPortAccuracy { level: 0, .. })),
        "the met volume target was not accepted on the level: {sum}"
    );

    for covered in [true, false] {
        let mut s = WavePorted::new(0.001, covered);
        let r = s.run(&base);
        assert!(
            !r.warnings
                .iter()
                .any(|w| matches!(w, AdaptWarning::TargetMetPortAccuracy { .. })),
            "covered = {covered}: an estimate within its threshold marks nothing"
        );
    }

    let mut s = WavePorted::new(0.001, true);
    let r = s.run(&base);
    assert_eq!(r.stop_reason, StopReason::TargetMet);
    assert_eq!(r.history.len(), 1);
    assert!(r.target_met());
    assert!(r.last().coverage_complete);
    assert_eq!(s.volume.prolongs, 0);

    let mut s = WavePorted::new(0.001, false);
    let r = s.run(&base);
    let sum = r.summary();
    eprintln!("golden5f within threshold, not covered: {sum}");
    assert_eq!(r.stop_reason, StopReason::TargetMetIncomplete);
    assert!(!r.target_met());
    assert_eq!(r.history.len(), 1);
    assert!(!r.last().coverage_complete);
    let uncovered: Vec<_> = r
        .warnings
        .iter()
        .filter_map(|w| match w {
            AdaptWarning::CoverageIncomplete { uncovered, .. } => Some(uncovered),
            _ => None,
        })
        .collect();
    assert_eq!(
        uncovered.len(),
        1,
        "one coverage warning, on the final level"
    );
    assert_eq!(uncovered[0].get("wave_port"), Some(&18));
    assert!(sum.contains("NOT verified"), "{sum}");

    let mut s = WavePorted::new(0.05, false);
    let r = s.run(&base);
    assert_eq!(r.stop_reason, StopReason::MaxIterations);
    assert_eq!(r.history.len(), 3);
    assert!(r.history.iter().all(|h| !h.coverage_complete));
    assert!(
        r.warnings
            .iter()
            .any(|w| matches!(w, AdaptWarning::CoverageIncomplete { .. })),
        "an unestimated port face stays uncovered"
    );
}

/// `lead` followed by the entries of `rest` it does not hold, in order.
fn leading_union(lead: &[usize], rest: &[usize]) -> Vec<usize> {
    let mut out = lead.to_vec();
    for &t in rest {
        if !out.contains(&t) {
            out.push(t);
        }
    }
    out
}

/// Golden 5g: the graded port marks join the volume marks before the budget
/// cap, and lead them.
///
/// Volume `eta_rel` = 0.3 (target 0.1, not met) with the port estimate at
/// 5 %: the level-0 step asks for the union of the volume Dörfler set (a
/// flat indicator centred on the port face, so it overlaps the port marks
/// without holding them) and the port marks graded to the configured depth
/// (`n_port` is the graded set: the six owners at depth 0, one face layer
/// more per depth), each tet once, and every tet of the union is cut. With
/// the budget set to the DOFs of the port-only step, the full union does
/// not fit: the step is capped to the port marks alone, so the cap shrinks
/// the volume marks first.
#[test]
fn golden5g_port_marks_join_the_volume_marks_and_lead_them_under_the_cap() {
    let mesh = wave_port_cube(3);
    let theta = 0.5;
    let marks = wave_port_marks(&mesh, 0.05);
    assert_eq!(
        marks.tets.len(),
        6,
        "the owners of the first column of cells"
    );
    let adjacency = TetAdjacency::new(&mesh.mesh).unwrap();
    let port_tets: Vec<Vec<usize>> = (0..=2)
        .map(|d| marks.graded(&adjacency, d).unwrap())
        .collect();
    assert!(
        port_tets[0].len() < port_tets[1].len() && port_tets[1].len() < port_tets[2].len(),
        "each depth adds a face layer: {:?}",
        port_tets.iter().map(Vec::len).collect::<Vec<_>>()
    );
    let opts = AdaptOptions {
        target_rel_error: 0.1,
        max_iterations: 2,
        max_dofs: 10_000_000,
        ..AdaptOptions::default()
    };
    let mut volume_set = Vec::new();
    for (depth, port) in port_tets.iter().enumerate() {
        let mut s = WavePorted::new(0.05, true);
        s.volume.eta_rel = |_| 0.3;
        let r = s.run(&AdaptOptions {
            port_grading_depth: depth,
            ..opts
        });
        assert_eq!(
            r.history.len(),
            2,
            "depth {depth}: the volume target is not met"
        );
        let step = r.history[0].refinement.unwrap();
        let volume = dorfler_mark(&s.indicators[0], theta, None);
        let expected = leading_union(port, &volume);
        eprintln!(
            "golden5g: depth {depth}: {} port marks, {} volume marks, {} requested, {} cut, \
             {} -> {} DOFs",
            port.len(),
            volume.len(),
            step.n_requested,
            s.bisected[0].len(),
            r.history[0].n_dofs,
            step.n_dofs_after
        );
        assert_eq!(step.n_port, port.len(), "depth {depth}");
        assert_eq!(step.n_requested, expected.len(), "depth {depth}");
        assert!(!step.capped);
        assert_eq!(step.n_marked, step.n_requested);
        assert!(
            expected.iter().all(|t| s.bisected[0].contains(t)),
            "depth {depth}: a requested tet was not cut"
        );
        if depth == 0 {
            volume_set = volume;
        }
    }
    let expected = leading_union(&port_tets[0], &volume_set);
    let overlap = port_tets[0].len() + volume_set.len() - expected.len();
    assert!(
        overlap > 0 && overlap < port_tets[0].len() && expected.len() > port_tets[0].len(),
        "the fixture must overlap the two mark sets without either holding the other: {} port, \
         {} volume, {} in common",
        port_tets[0].len(),
        volume_set.len(),
        overlap
    );

    // The DOFs of the port-only step: the budget that fits exactly the port marks.
    let mut s = WavePorted::new(0.05, true);
    s.volume.eta_rel = |_| 0.0;
    let r = s.run(&opts);
    let step = r.history[0].refinement.unwrap();
    assert_eq!((step.n_port, step.n_requested), (6, 6), "port marks alone");
    let port_only_dofs = step.n_dofs_after;

    let mut s = WavePorted::new(0.05, true);
    s.volume.eta_rel = |_| 0.3;
    let r = s.run(&AdaptOptions {
        max_dofs: port_only_dofs,
        ..opts
    });
    let step = r.history[0].refinement.unwrap();
    eprintln!(
        "golden5g: capped at {port_only_dofs} DOFs: {} requested, {} marked ({} port), {} cut, \
         {} -> {} DOFs, {} trial(s); {}",
        step.n_requested,
        step.n_marked,
        step.n_port,
        s.bisected[0].len(),
        r.history[0].n_dofs,
        step.n_dofs_after,
        step.budget_trials,
        r.summary()
    );
    assert!(step.capped, "the full union exceeds the port-only budget");
    assert_eq!(step.n_requested, expected.len());
    assert!(step.n_marked >= port_tets[0].len(), "{}", step.n_marked);
    assert!(step.n_dofs_after <= port_only_dofs);
    assert!(
        port_tets[0].iter().all(|t| s.bisected[0].contains(t)),
        "a port mark was capped away: the port marks must lead the union"
    );
    let capped: Vec<_> = r
        .warnings
        .iter()
        .filter_map(|w| match w {
            AdaptWarning::MarkingCapped {
                requested, used, ..
            } => Some((*requested, *used)),
            _ => None,
        })
        .collect();
    assert_eq!(capped, vec![(expected.len(), step.n_marked)]);
}

// ---------------------------------------------------------------------------
// Golden 5h: the driven level solver reports port marks (Epic #835 Phase 5,
// issue #1898): a hybrid port rebuilt on every level drives the refinement
// ---------------------------------------------------------------------------

/// 2-D physical tag of the microstrip section's `z = 0` hybrid port.
const HYBRID_IN_TAG: i32 = 21;
/// 2-D physical tag of the microstrip section's `z = L` hybrid port.
const HYBRID_OUT_TAG: i32 = 22;
/// The two hybrid ports' tags, in `FaceBc::HybridPort` order.
const HYBRID_TAGS: [i32; 2] = [HYBRID_IN_TAG, HYBRID_OUT_TAG];

/// The coarse `8h × 5h` microstrip of the line-impedance golden
/// (`tests/hybrid_port_phase5.rs`: `w/h = 1.91`, `ε_r = 4.4`, `h = 1`), with
/// its strip `h/4` thick and **carved out** of the mesh, extruded through two
/// slabs of total length `h` into a section whose two end faces carry the
/// port tags. Every other boundary face (the shield and the strip tunnel) is
/// PEC. The strip is a tunnel because the loop classifies boundary faces
/// only: a zero-thickness PEC sheet inside the volume is not eliminated.
/// `k₀` is the golden's: only the quasi-TEM mode propagates.
fn microstrip_section() -> TaggedTetMesh {
    strip_section(8.0, 5.0, 0.25, 1.0)
}

/// [`microstrip_section`] on a `box_width × box_height` shield with a strip
/// of the given `thickness`, its cells growing to `h_max` away from the
/// strip: the `0.4` strip-edge cell size and the substrate below `y = h` are
/// the same, so [`microstrip_bc`] and [`microstrip_eps`] fit every such
/// section.
fn strip_section(box_width: f64, box_height: f64, thickness: f64, h_max: f64) -> TaggedTetMesh {
    let mut geometry = ShieldedStripFace::microstrip(box_width, box_height, 1.0, 1.91, 4.4);
    geometry.thickness = thickness;
    let face = geometry.build(&StripMeshOpts {
        h_min: 0.4,
        h_max,
        ratio: 1.5,
        mirror_symmetric: true,
    });
    let section = strip_line_section(&face, 2, 1.0);
    let ex = &section.extruded;
    let mut boundary_triangles = Vec::new();
    let mut triangle_physical_tags = Vec::new();
    for (tris, tag) in [
        (&ex.port1_faces, HYBRID_IN_TAG),
        (&ex.port2_faces, HYBRID_OUT_TAG),
    ] {
        for t in tris {
            boundary_triangles.push(*t);
            triangle_physical_tags.push(tag);
        }
    }
    TaggedTetMesh {
        mesh: ex.mesh.clone(),
        tet_physical_tags: vec![1; ex.mesh.n_tets()],
        boundary_triangles,
        triangle_physical_tags,
    }
}

fn microstrip_bc(f: &FaceCtx) -> FaceBc {
    match f.tag {
        Some(HYBRID_IN_TAG) => FaceBc::HybridPort(0),
        Some(HYBRID_OUT_TAG) => FaceBc::HybridPort(1),
        _ => FaceBc::Pec,
    }
}

/// The substrate (`ε_r = 4.4` below the interface `y = h`) of the microstrip
/// section, by the tet centroid: refinement keeps a tet inside its parent,
/// and the mesh is aligned with the interface.
fn microstrip_eps(t: &TetCtx) -> c64 {
    c(if t.centroid[1] < 1.0 { 4.4 } else { 1.0 })
}

/// [`microstrip_eps`] for a section whose substrate height is `h` in its
/// units instead of `1`.
fn substrate_eps(h: f64) -> impl Fn(&TetCtx) -> c64 + Sync {
    move |t: &TetCtx| c(if t.centroid[1] < h { 4.4 } else { 1.0 })
}

fn no_current(_: &TetCtx, _: [f64; 3]) -> [c64; 3] {
    [ZERO; 3]
}

fn no_div(_: &TetCtx, _: [f64; 3]) -> c64 {
    ZERO
}

/// `k₀` of the microstrip goldens in units of `h` (per substrate height):
/// only the quasi-TEM mode propagates.
const K0: f64 = 0.005;

/// A driven spec on a microstrip section with hybrid ports `ports` (one per
/// tag, in order), permittivity `eps` and **no volume source**: the volume
/// solution is zero, so the volume indicator is identically zero and every
/// tet the loop refines is a port-accuracy mark.
fn section_spec<'a>(
    mesh: TaggedTetMesh,
    k0: f64,
    eps: &'a (dyn Fn(&TetCtx) -> c64 + Sync),
    ports: Vec<HybridWavePortOpts>,
    observer: &'a DrivenObserver<'a>,
) -> DrivenAdaptSpec<'a> {
    let mut spec = DrivenAdaptSpec::new(mesh, k0, eps, &microstrip_bc, &no_current, &no_div);
    spec.hybrid_ports = ports;
    spec.observer = Some(observer);
    spec
}

/// [`section_spec`] on a section in units of `h = 1`.
fn microstrip_spec<'a>(
    mesh: TaggedTetMesh,
    ports: Vec<HybridWavePortOpts>,
    observer: &'a DrivenObserver<'a>,
) -> DrivenAdaptSpec<'a> {
    section_spec(mesh, K0, &microstrip_eps, ports, observer)
}

/// Per level and port, the tets behind the port face (their nodes), as the
/// observer records them: `levels[level][port]`.
type OwnerRows = Vec<Vec<Vec<[[f64; 3]; 4]>>>;

/// Record the tets behind every hybrid port face of the level.
fn record_owners<'a>(
    rows: &'a Mutex<OwnerRows>,
) -> impl Fn(&LevelContext<'_>, &[DrivenSolution]) + Sync + 'a {
    move |ctx: &LevelContext<'_>, _: &[DrivenSolution]| {
        let mesh = &ctx.mesh.mesh;
        let level: Vec<Vec<[[f64; 3]; 4]>> = HYBRID_TAGS
            .iter()
            .map(|&tag| {
                let owners = PortFaceOwners::new(mesh, &ctx.mesh.triangles_with_tag(tag))
                    .expect("tagged port face");
                let mut tets: Vec<usize> = owners.tet_of_tri().to_vec();
                tets.sort_unstable();
                tets.dedup();
                tets.iter()
                    .map(|&t| std::array::from_fn(|k| mesh.nodes[mesh.tets[t][k] as usize]))
                    .collect()
            })
            .collect();
        rows.lock().unwrap().push(level);
    }
}

/// The port-face owners of `coarse` (one level) that the finer mesh `fine`
/// bisected: a node of `fine` lies at the midpoint of one of their edges.
fn bisected_owners(coarse: &[[[f64; 3]; 4]], fine: &[[f64; 3]]) -> usize {
    coarse
        .iter()
        .filter(|tet| {
            (0..4).any(|a| {
                (a + 1..4).any(|b| {
                    let mid = std::array::from_fn::<f64, 3, _>(|d| 0.5 * (tet[a][d] + tet[b][d]));
                    fine.iter().any(|p| {
                        (0..3).all(|d| (p[d] - mid[d]).abs() <= 1e-9 * mid[d].abs().max(1.0))
                    })
                })
            })
        })
        .count()
}

/// Port options whose `β` threshold `beta` leaves the quasi-TEM mode's
/// estimate (0.8 % on this face) within it; `impedance` is the `Z₀`
/// threshold (`None`: the impedance is not marked).
fn port_opts(beta: f64, impedance: Option<f64>) -> HybridWavePortOpts {
    HybridWavePortOpts {
        accuracy: Some(PortAccuracyOpts {
            threshold: beta,
            impedance_threshold: impedance,
            ..PortAccuracyOpts::default()
        }),
        ..HybridWavePortOpts::default()
    }
}

fn quiet() -> HybridWavePortOpts {
    HybridWavePortOpts {
        accuracy: None,
        ..HybridWavePortOpts::default()
    }
}

/// Golden 5h: the built-in driven loop marks a hybrid port from its own
/// estimates. On the coarse microstrip face the quasi-TEM mode's `β`
/// estimate (0.8 %) is over its 0.5 % threshold and its `Z_PI` estimate
/// (9.7 %) over 1 %, while the volume indicator is zero (no source): the
/// volume target is met on every level, so without port marks the loop
/// would stop on `TargetMet` at level 0. With the ports estimated:
///
/// - every level is COMPLETE (both port faces are covered by their
///   estimates) and carries `TargetMetPortAccuracy`; the level-0 step refines
///   the port marks alone (`n_requested == n_port`, nothing capped), and on
///   level 1 the tets behind both port faces are bisected — the refinement
///   went to the port — and over the next levels the faces themselves grow
///   (a port face's edge is cut only when it is the refinement edge of a
///   marked owner);
/// - the final level's marks record the mode over its threshold and the
///   impedance over its own; with the `β` threshold at 2 % the mode is
///   within it and `Z_PI` alone marks the face;
/// - with both thresholds met (`Z₀` off, `β` at 2 %) nothing is marked and
///   the loop stops on `TargetMet` at level 0, the faces still covered;
/// - a port without an estimate (`accuracy` off) covers nothing: its faces
///   stay uncovered (`CoverageIncomplete` names `hybrid_port` with exactly
///   that port's face count), no mark lies behind it and its face is not
///   refined, while the other port still marks and the loop runs on to the
///   budget of levels.
#[test]
fn golden5h_driven_hybrid_ports_report_marks_and_refine_near_the_port() {
    let base = AdaptOptions {
        target_rel_error: 0.1,
        max_iterations: 2,
        max_dofs: 10_000_000,
        ..AdaptOptions::default()
    };
    let n0 = microstrip_section();
    let faces0: Vec<usize> = HYBRID_TAGS
        .iter()
        .map(|&t| n0.triangles_with_tag(t).len())
        .collect();
    assert!(
        faces0.iter().all(|&n| n > 0),
        "the fixture has no port faces"
    );
    let default = port_opts(
        DEFAULT_ACCURACY_THRESHOLD,
        Some(DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD),
    );

    let rows: Mutex<OwnerRows> = Mutex::new(Vec::new());
    let record = record_owners(&rows);
    let spec = microstrip_spec(microstrip_section(), vec![default; 2], &record);
    let r = adapt_driven::<B>(&spec, &base, &device()).expect("adapt");
    let report = &r.report;
    eprintln!("golden5h over threshold: {}", report.summary());
    assert_eq!(report.stop_reason, StopReason::MaxIterations);
    assert_eq!(report.history.len(), 2);
    assert!(!report.target_met());
    assert!(
        report.history.iter().all(|h| h.coverage_complete),
        "{:?}",
        report.warnings
    );
    assert!(
        !report
            .warnings
            .iter()
            .any(|w| matches!(w, AdaptWarning::CoverageIncomplete { .. })),
        "an estimated port face is covered"
    );
    let not_accepted: Vec<usize> = report
        .warnings
        .iter()
        .filter_map(|w| match w {
            AdaptWarning::TargetMetPortAccuracy { level, .. } => Some(*level),
            _ => None,
        })
        .collect();
    assert_eq!(not_accepted, vec![0, 1], "why the target was not accepted");
    let step = report.history[0].refinement.expect("level 0 was refined");
    assert!(step.n_port > 0, "the driven solver reported no port marks");
    assert_eq!(
        step.n_requested, step.n_port,
        "the volume indicator is zero"
    );
    assert!(!step.capped);
    assert_eq!(step.n_marked, step.n_requested);
    let rows = std::mem::take(&mut *rows.lock().unwrap());
    assert_eq!(rows.len(), 2, "an observer row per level");
    let fine_nodes = &r.mesh.mesh.nodes;
    let cut: Vec<usize> = rows[0]
        .iter()
        .map(|o| bisected_owners(o, fine_nodes))
        .collect();
    eprintln!(
        "golden5h: level 0: {} port marks of {} + {} face owners; bisected at level 1: {cut:?}",
        step.n_port,
        rows[0][0].len(),
        rows[0][1].len()
    );
    assert!(
        cut[0] > 0 && cut[1] > 0,
        "the tets behind both ports were refined"
    );
    let port = r.port.as_ref().expect("the final level's port marks");
    assert_eq!(
        port.covered.get("hybrid_port"),
        Some(
            &(HYBRID_TAGS
                .iter()
                .map(|&t| r.mesh.triangles_with_tag(t).len())
                .sum())
        ),
        "both port faces are covered on the final mesh"
    );
    assert!(!port.marks.tets.is_empty());
    assert!(
        port.marks
            .modes
            .iter()
            .any(|m| matches!(m, ModeMarking::AboveThreshold { .. })),
        "{:?}",
        port.marks.modes
    );
    assert!(
        port.marks
            .impedances
            .iter()
            .any(|m| matches!(m, ImpedanceMarking::AboveThreshold { .. })),
        "{:?}",
        port.marks.impedances
    );

    // `β` within its threshold: `Z_PI` alone marks the face.
    let rows: Mutex<OwnerRows> = Mutex::new(Vec::new());
    let record = record_owners(&rows);
    let spec = microstrip_spec(
        microstrip_section(),
        vec![port_opts(0.02, Some(0.01)); 2],
        &record,
    );
    let r = adapt_driven::<B>(&spec, &base, &device()).expect("adapt");
    eprintln!("golden5h Z_PI alone: {}", r.report.summary());
    assert_eq!(r.report.stop_reason, StopReason::MaxIterations);
    assert!(
        r.report.history.iter().all(|h| h.coverage_complete),
        "{:?}",
        r.report.warnings
    );
    let step = r.report.history[0].refinement.expect("level 0 was refined");
    assert!(step.n_port > 0, "Z_PI over its threshold marks the face");
    assert_eq!(step.n_requested, step.n_port);
    let rows = std::mem::take(&mut *rows.lock().unwrap());
    let cut: Vec<usize> = rows[0]
        .iter()
        .map(|o| bisected_owners(o, &r.mesh.mesh.nodes))
        .collect();
    assert!(cut.iter().all(|&c| c > 0), "refined at both ports: {cut:?}");
    let port = r.port.as_ref().expect("the final level's port marks");
    assert!(
        port.marks
            .modes
            .iter()
            .all(|m| !matches!(m, ModeMarking::AboveThreshold { .. })),
        "β is within 2 %: {:?}",
        port.marks.modes
    );
    assert!(
        port.marks
            .impedances
            .iter()
            .any(|m| matches!(m, ImpedanceMarking::AboveThreshold { .. })),
        "{:?}",
        port.marks.impedances
    );

    // Both within: nothing is marked, the target is met, the faces covered.
    let rows: Mutex<OwnerRows> = Mutex::new(Vec::new());
    let record = record_owners(&rows);
    let spec = microstrip_spec(
        microstrip_section(),
        vec![port_opts(0.02, None); 2],
        &record,
    );
    let r = adapt_driven::<B>(&spec, &base, &device()).expect("adapt");
    eprintln!("golden5h within: {}", r.report.summary());
    assert_eq!(r.report.stop_reason, StopReason::TargetMet);
    assert_eq!(r.report.history.len(), 1);
    assert!(r.report.target_met());
    assert!(r.report.last().refinement.is_none());
    let port = r.port.as_ref().expect("the final level's port marks");
    assert!(port.marks.is_empty());
    assert!(port.marks.impedances.is_empty(), "Z₀ is off");
    assert_eq!(
        port.covered.get("hybrid_port"),
        Some(&faces0.iter().sum::<usize>())
    );

    // A port without an estimate covers nothing and is not refined; the
    // other port still marks, so the loop refines and ends on the budget
    // of levels with the incomplete coverage on record.
    let rows: Mutex<OwnerRows> = Mutex::new(Vec::new());
    let record = record_owners(&rows);
    let spec = microstrip_spec(microstrip_section(), vec![quiet(), default], &record);
    let r = adapt_driven::<B>(&spec, &base, &device()).expect("adapt");
    eprintln!("golden5h one quiet port: {}", r.report.summary());
    assert_eq!(r.report.stop_reason, StopReason::MaxIterations);
    assert!(r.report.history.iter().all(|h| !h.coverage_complete));
    let uncovered: Vec<_> = r
        .report
        .warnings
        .iter()
        .filter_map(|w| match w {
            AdaptWarning::CoverageIncomplete { uncovered, .. } => Some(uncovered),
            _ => None,
        })
        .collect();
    assert_eq!(
        uncovered.len(),
        1,
        "one coverage warning, on the final level"
    );
    assert_eq!(
        uncovered[0].get("hybrid_port"),
        Some(&r.mesh.triangles_with_tag(HYBRID_IN_TAG).len()),
        "the quiet port's faces, and only those"
    );
    let port = r.port.as_ref().expect("the final level's port marks");
    assert_eq!(
        port.covered.get("hybrid_port"),
        Some(&r.mesh.triangles_with_tag(HYBRID_OUT_TAG).len())
    );
    // The marks are the estimated port's alone and its owners are bisected;
    // the quiet port's face is the coarse one. Conformity may bisect a tet
    // touching that face across the mid-plane it shares with the marked
    // slab, but no edge of the face is cut.
    let rows = std::mem::take(&mut *rows.lock().unwrap());
    let cut = bisected_owners(&rows[0][1], &r.mesh.mesh.nodes);
    eprintln!("golden5h: quiet port: {cut} owner tets bisected at the estimated port");
    assert!(cut > 0, "the estimated port's owners were not bisected");
    let mesh = &r.mesh.mesh;
    let quiet_owners = PortFaceOwners::new(mesh, &r.mesh.triangles_with_tag(HYBRID_IN_TAG))
        .expect("the quiet port's face");
    assert!(
        port.marks
            .tets
            .iter()
            .all(|t| !quiet_owners.tet_of_tri().contains(t)),
        "a mark behind the quiet port: {:?}",
        port.marks.tets
    );
    assert_eq!(
        r.mesh.triangles_with_tag(HYBRID_IN_TAG).len(),
        faces0[0],
        "the quiet port's face was refined"
    );

    // The refinement reaches the faces. Bisection cuts a port face's edge
    // only when it is the refinement edge of a marked owner, so the first
    // step bisects the owners (above) and the faces grow over the next
    // levels.
    let face_counts: Mutex<Vec<[usize; 2]>> = Mutex::new(Vec::new());
    let record = {
        let face_counts = &face_counts;
        move |ctx: &LevelContext<'_>, _: &[DrivenSolution]| {
            let counts = HYBRID_TAGS.map(|t| ctx.mesh.triangles_with_tag(t).len());
            face_counts.lock().unwrap().push(counts);
        }
    };
    let deep = AdaptOptions {
        target_rel_error: 0.1,
        max_iterations: 4,
        max_dofs: 10_000_000,
        ..AdaptOptions::default()
    };
    let spec = microstrip_spec(microstrip_section(), vec![default; 2], &record);
    let r = adapt_driven::<B>(&spec, &deep, &device()).expect("adapt");
    eprintln!("golden5h deep: {}", r.report.summary());
    assert_eq!(r.report.stop_reason, StopReason::MaxIterations);
    let steps: Vec<_> = r
        .report
        .history
        .iter()
        .filter_map(|h| h.refinement.as_ref())
        .collect();
    assert_eq!(steps.len(), 3, "one step per level but the last");
    assert!(
        steps
            .iter()
            .all(|s| s.n_port > 0 && s.n_requested == s.n_port),
        "every step refines the port marks alone: {:?}",
        steps
    );
    let face_counts = face_counts.lock().unwrap().clone();
    eprintln!("golden5h: port faces per level: {face_counts:?}");
    assert_eq!(
        face_counts.first(),
        Some(&[faces0[0], faces0[1]]),
        "level 0 is the coarse face"
    );
    let last = face_counts.last().copied().expect("a solved level");
    assert!(
        last[0] > faces0[0] && last[1] > faces0[1],
        "the port faces did not grow: {face_counts:?}"
    );
}

// ---------------------------------------------------------------------------
// Golden 10: a lumped port realised as an interior sheet (#1340)
// ---------------------------------------------------------------------------

const SHEET_TAG: i32 = 9;

/// A unit cube (`n` even) with the mid-plane strip `z = 1/2, x ∈ [1/4, 3/4]`
/// tagged [`SHEET_TAG`]: its triangles are faces shared by two tets.
fn sheet_cube(n: usize) -> TaggedTetMesh {
    let mut mesh = unit_cube(n);
    let boundary: std::collections::BTreeSet<[u32; 3]> =
        mesh.mesh.boundary_faces().into_iter().collect();
    for f in mesh.mesh.faces() {
        let p: [[f64; 3]; 3] = std::array::from_fn(|i| mesh.mesh.nodes[f[i] as usize]);
        let on_strip = p.iter().all(|q| (q[2] - 0.5).abs() < 1e-12)
            && p.iter()
                .all(|q| q[0] >= 0.25 - 1e-12 && q[0] <= 0.75 + 1e-12);
        if on_strip && !boundary.contains(&f) {
            mesh.boundary_triangles.push(f);
            mesh.triangle_physical_tags.push(SHEET_TAG);
        }
    }
    mesh
}

fn sheet_bc(f: &FaceCtx) -> FaceBc {
    if f.tag == Some(SHEET_TAG) {
        FaceBc::LumpedPort(0)
    } else {
        FaceBc::Pec
    }
}

fn sheet_spec<'a>(
    mesh: TaggedTetMesh,
    eps: &'a (dyn Fn(&TetCtx) -> c64 + Sync),
    bc: &'a (dyn Fn(&FaceCtx) -> FaceBc + Sync),
    current: &'a (dyn Fn(&TetCtx, [f64; 3]) -> [c64; 3] + Sync),
    div: &'a (dyn Fn(&TetCtx, [f64; 3]) -> c64 + Sync),
) -> DrivenAdaptSpec<'a> {
    let mut spec = DrivenAdaptSpec::new(mesh, 2.0, eps, bc, current, div);
    spec.lumped_ports = vec![LumpedPortSpec {
        e_hat: [0.0, 1.0, 0.0],
        resistance: 1.0,
        width: 0.5,
        length: 1.0,
        v_inc: c(1.0),
    }];
    spec
}

/// Golden 10: `adapt_driven` accepts a lumped port whose faces are all
/// interior, keeps the sheet tagged, interior, planar and area-conserving
/// on every level (it is refined), and the estimate is COMPLETE with the
/// sheet counted as covered `lumped_port` faces and `η` falling.
#[test]
fn golden10_interior_sheet_port_adapts_and_stays_conforming() {
    let eps = |_: &TetCtx| c(1.0);
    let current = |_: &TetCtx, _: [f64; 3]| [ZERO; 3];
    let div = |_: &TetCtx, _: [f64; 3]| ZERO;
    let mesh = sheet_cube(4);
    let n0 = mesh.triangles_with_tag(SHEET_TAG).len();
    assert!(n0 > 0, "the fixture has no interior sheet");
    let rows: Mutex<Vec<(usize, f64, bool)>> = Mutex::new(Vec::new());
    let observe = |ctx: &LevelContext<'_>, _: &[DrivenSolution]| {
        let tm = ctx.mesh;
        let bset: std::collections::BTreeSet<[u32; 3]> =
            tm.mesh.boundary_faces().into_iter().collect();
        let fset: std::collections::BTreeSet<[u32; 3]> = tm.mesh.faces().into_iter().collect();
        let (mut area, mut ok) = (0.0, true);
        for (t, &tag) in tm.boundary_triangles.iter().zip(&tm.triangle_physical_tags) {
            if tag != SHEET_TAG {
                continue;
            }
            let mut s = *t;
            s.sort_unstable();
            ok &= fset.contains(&s) && !bset.contains(&s);
            let p: [[f64; 3]; 3] = std::array::from_fn(|i| tm.mesh.nodes[t[i] as usize]);
            ok &= p.iter().all(|q| (q[2] - 0.5).abs() < 1e-12);
            let u: [f64; 3] = std::array::from_fn(|d| p[1][d] - p[0][d]);
            let v: [f64; 3] = std::array::from_fn(|d| p[2][d] - p[0][d]);
            area += 0.5 * (u[0] * v[1] - u[1] * v[0]).abs();
        }
        rows.lock()
            .unwrap()
            .push((tm.triangles_with_tag(SHEET_TAG).len(), area, ok));
    };
    let mut spec = sheet_spec(mesh, &eps, &sheet_bc, &current, &div);
    spec.observer = Some(&observe);
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 4,
        ..AdaptOptions::default()
    };
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("adapt");
    let rows = rows.into_inner().unwrap();
    for (l, row) in rows.iter().enumerate() {
        eprintln!(
            "golden10: level {l}: {} sheet triangles, area {:.15}, interior+planar {}",
            row.0, row.1, row.2
        );
        assert!(
            row.2,
            "level {l}: a sheet triangle left the plane or became a boundary face"
        );
        assert!((row.1 - 0.5).abs() < 1e-12, "level {l}: area {}", row.1);
    }
    assert!(rows.last().unwrap().0 > n0, "the sheet was never refined");
    assert!(r.report.history.iter().all(|h| h.coverage_complete));
    let cov = &r.estimates[0].coverage;
    assert!(cov.robin_faces.get("lumped_port").copied().unwrap_or(0) >= rows.last().unwrap().0);
    let eta: Vec<f64> = r.report.history.iter().map(|h| h.eta_rel).collect();
    eprintln!("golden10: eta_rel per level {eta:?}");
    assert!(eta.last().unwrap() < eta.first().unwrap(), "{eta:?}");
}

/// Golden 10b: the estimator carries the sheet term. On the final mesh and
/// solution of golden 10, the estimate that treats the sheet faces as a
/// lumped port differs from the one that leaves them plain interior faces,
/// and the volume and boundary terms (and the interior-face count) are
/// unchanged: only the jump terms and the Robin coverage move.
#[test]
fn golden10b_estimator_responds_to_the_sheet_term() {
    let eps = |_: &TetCtx| c(1.0);
    let current = |_: &TetCtx, _: [f64; 3]| [ZERO; 3];
    let div = |_: &TetCtx, _: [f64; 3]| ZERO;
    let spec = sheet_spec(sheet_cube(4), &eps, &sheet_bc, &current, &div);
    let opts = AdaptOptions {
        target_rel_error: 0.0,
        max_iterations: 2,
        ..AdaptOptions::default()
    };
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("adapt");
    let mesh = &r.mesh.mesh;
    let space = HcurlSpace::build(mesh, ElementOrder::P1);
    let sheet: std::collections::HashSet<[u32; 3]> = r
        .mesh
        .triangles_with_tag(SHEET_TAG)
        .into_iter()
        .map(|mut t| {
            t.sort_unstable();
            t
        })
        .collect();
    let eps_v = vec![c(1.0); mesh.n_tets()];
    let nu = vec![1.0; mesh.n_tets()];
    let robin = [RobinBoundary::lumped_port(
        2.0,
        [0.0, 1.0, 0.0],
        1.0,
        0.5,
        1.0,
        c(1.0),
    )];
    let with = |f: [u32; 3]| {
        if sheet.contains(&f) {
            BoundaryFaceKind::Robin(0)
        } else {
            BoundaryFaceKind::Pec
        }
    };
    let without = |_: [u32; 3]| BoundaryFaceKind::Pec;
    let x = &r.solutions[0].e_edges;
    let est = |k: &(dyn Fn([u32; 3]) -> BoundaryFaceKind + Sync)| {
        let input = EstimatorInput::new(mesh, &space, x, c(4.0), &eps_v, &nu, k).with_robin(&robin);
        estimate_hcurl(&input).expect("estimate")
    };
    let (a, b) = (est(&with), est(&without));
    eprintln!(
        "golden10b: eta with sheet {:.6e}, without {:.6e}",
        a.eta, b.eta
    );
    assert!(
        (a.eta - b.eta).abs() > 1e-6 * b.eta,
        "{} vs {}",
        a.eta,
        b.eta
    );
    assert_eq!(a.components.volume, b.components.volume);
    assert_eq!(a.components.boundary, b.components.boundary);
    assert_eq!(
        a.coverage.robin_faces.get("lumped_port"),
        Some(&sheet.len())
    );
    assert!(b.coverage.robin_faces.is_empty());
    assert_eq!(a.coverage.interior_faces, b.coverage.interior_faces);
}

/// The largest relative `Z_PI` estimate over the final level's channels.
fn max_impedance_estimate(port: &PortLevel) -> f64 {
    z_pi_estimates(port).into_iter().fold(f64::NAN, f64::max)
}

/// The final level's relative `Z_PI` estimate of every channel that has one
/// (one per propagating mode of each port, in port order).
fn z_pi_estimates(port: &PortLevel) -> Vec<f64> {
    port.marks
        .impedances
        .iter()
        .filter_map(|m| match m {
            ImpedanceMarking::AboveThreshold { estimate, .. }
            | ImpedanceMarking::WithinThreshold { estimate } => Some(*estimate),
            _ => None,
        })
        .collect()
}

/// A port face's triangles as node coordinates.
fn face_triangles(mesh: &TaggedTetMesh, tag: i32) -> Vec<[[f64; 3]; 3]> {
    mesh.triangles_with_tag(tag)
        .iter()
        .map(|t| t.map(|v| mesh.mesh.nodes[v as usize]))
        .collect()
}

/// A triangle as a sorted, rounded node list: the same triangle on a finer
/// level has the same key (refinement keeps every coarse node in place).
fn triangle_key(t: &[[f64; 3]; 3]) -> Vec<[i64; 3]> {
    let mut key: Vec<[i64; 3]> = t
        .iter()
        .map(|p| p.map(|x| (x * 1e9).round() as i64))
        .collect();
    key.sort_unstable();
    key
}

/// The face triangles of `tag` that the loop added to `coarse`, and how many
/// of them lie within `reach` of the nearest of `corners` (`(x, y)`, by
/// centroid): `(added, near)`. Added triangles are counted, not indicator
/// mass.
fn added_face_triangles(
    mesh: &TaggedTetMesh,
    coarse: &TaggedTetMesh,
    tag: i32,
    corners: &[(f64, f64)],
    reach: f64,
) -> (usize, usize) {
    let initial: std::collections::HashSet<_> = face_triangles(coarse, tag)
        .iter()
        .map(triangle_key)
        .collect();
    let added: Vec<_> = face_triangles(mesh, tag)
        .into_iter()
        .filter(|t| !initial.contains(&triangle_key(t)))
        .collect();
    let near = added
        .iter()
        .filter(|t| {
            let cx = t.iter().map(|p| p[0]).sum::<f64>() / 3.0;
            let cy = t.iter().map(|p| p[1]).sum::<f64>() / 3.0;
            corners
                .iter()
                .map(|&(x, y)| (cx - x).hypot(cy - y))
                .fold(f64::INFINITY, f64::min)
                <= reach
        })
        .count();
    (added.len(), near)
}

/// `section` with its substrate height `h` instead of the `1` it was built
/// with: every node scaled by `h`.
fn in_units(mut section: TaggedTetMesh, h: f64) -> TaggedTetMesh {
    for p in &mut section.mesh.nodes {
        for v in p.iter_mut() {
            *v *= h;
        }
    }
    section
}

/// Run the loop on `section` (a hybrid port on each tagged end face, the
/// default `β` and `Z₀` thresholds, no volume source) for `levels` levels
/// at most. `h` is `section`'s substrate height in its units.
fn port_section_run(section: TaggedTetMesh, h: f64, levels: usize) -> DrivenAdaptResult {
    let opts = AdaptOptions {
        target_rel_error: 0.1,
        max_iterations: levels,
        max_dofs: 10_000_000,
        ..AdaptOptions::default()
    };
    let default = port_opts(
        DEFAULT_ACCURACY_THRESHOLD,
        Some(DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD),
    );
    let none = |_: &LevelContext<'_>, _: &[DrivenSolution]| {};
    let eps = substrate_eps(h);
    let spec = section_spec(section, K0 / h, &eps, vec![default; 2], &none);
    let r = adapt_driven::<B>(&spec, &opts, &device()).expect("adapt");
    eprintln!("{}", r.report.summary());
    r
}

/// `Z_PI` of the quasi-TEM mode solved on the port face `tag` of `mesh`.
fn face_z_pi(mesh: &TaggedTetMesh, tag: i32, k0: f64) -> f64 {
    let m = &mesh.mesh;
    let eps: Vec<f64> = m
        .tets
        .iter()
        .map(|tet| {
            let cy = tet.iter().map(|&v| m.nodes[v as usize][1]).sum::<f64>() / 4.0;
            if cy < 1.0 { 4.4 } else { 1.0 }
        })
        .collect();
    let face = HybridPortFace::from_volume(m, &mesh.triangles_with_tag(tag), &eps)
        .expect("the port face of the final mesh");
    assert_eq!(face.conductors.len(), 1, "the strip is the one conductor");
    let set = face
        .solve_modes(
            k0,
            &HybridPortOpts {
                n_evanescent: 0,
                carry_complex_pairs: true,
                ..Default::default()
            },
        )
        .expect("the modes of the final face");
    assert_eq!(set.n_propagating, 1, "only the quasi-TEM mode propagates");
    let conductor = &face.conductors[0];
    mode_line_quantities(
        &face.projection.tri_mesh,
        &face.eps_r,
        &set.modes[0],
        k0,
        &conductor.nodes,
        Some(&conductor.voltage_path),
    )
    .expect("the line quantities assemble")
    .expect("the quasi-TEM mode has a line impedance")
    .z_pi
}

/// Golden 5i (issue #1898, slice 4a): the loop brings the `Z₀` estimate
/// under its threshold, and the face triangles it adds go to the strip
/// corners.
///
/// Measured on the coarse microstrip section of golden 5h (default
/// thresholds, no volume source, `port_grading_depth` 0; release build,
/// 4 CPUs, 2026-12-08): the `Z_PI` estimate is 9.7 % on level 0 and falls
/// through 6.7 % (level 2), 3.6 % (level 6) and 1.7 % (level 10) to 0.95 %
/// and 0.99 % on the two ports at level 13, where the loop stops on
/// `TargetMet`: 14 levels, 14 900 tets, 12 s. An over-threshold channel is
/// marked on its mode's field indicator (`port_marking` module docs); on
/// the signed impedance localisation the estimate stalled near 3 % (PR
/// #1967).
///
/// - the run stops on `TargetMet` by level 14: both ports' final `Z_PI`
///   estimates are at most the 1 % threshold, nothing is marked and only
///   the levels before the last carry `TargetMetPortAccuracy`; level 0's
///   estimate is over the threshold;
/// - at least half of the face triangles the loop adds lie within `2 h₀` of
///   the strip corners (`h₀ = 0.4`, the fixture's `h_min` at the strip
///   ends; measured 63 % on each port, 907 of 1436 and 884 of 1407): the
///   refinement went to the edge singularity.
#[test]
fn golden5i_loop_brings_the_z0_estimate_under_its_threshold_and_refines_the_strip_edges() {
    // The strip's corners in the (x, y) plane: a strip of width 1.91 centred
    // on x = 0, `h = 1` above the ground plane, 0.25 thick.
    let corners = [(-0.955, 1.0), (0.955, 1.0), (-0.955, 1.25), (0.955, 1.25)];
    let h0 = 0.4;
    let threshold = DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD;

    let coarse = microstrip_section();
    let first = port_section_run(microstrip_section(), 1.0, 1);
    let z_first = max_impedance_estimate(first.port.as_ref().expect("level 0 port marks"));
    let r = port_section_run(microstrip_section(), 1.0, 16);
    let z = z_pi_estimates(r.port.as_ref().expect("the final level's port marks"));
    eprintln!("golden5i: Z_PI estimate {z_first:.4} on level 0; final {z:?}");
    assert_eq!(r.report.stop_reason, StopReason::TargetMet);
    assert!(r.report.target_met());
    assert!(
        r.report.history.len() <= 15,
        "the Z₀ threshold was reached only after {} levels",
        r.report.history.len()
    );
    assert_eq!(z.len(), 2, "one Z_PI channel per port: {z:?}");
    assert!(
        z_first > threshold,
        "the coarse face is over its Z₀ threshold ({z_first})"
    );
    assert!(
        z.iter().all(|e| *e <= threshold),
        "a final Z_PI estimate is over its threshold: {z_first} -> {z:?}"
    );
    assert!(r.port.as_ref().expect("port marks").marks.is_empty());
    let not_accepted: Vec<usize> = r
        .report
        .warnings
        .iter()
        .filter_map(|w| match w {
            AdaptWarning::TargetMetPortAccuracy { level, .. } => Some(*level),
            _ => None,
        })
        .collect();
    assert_eq!(
        not_accepted,
        (0..r.report.history.len() - 1).collect::<Vec<_>>(),
        "every level but the last had a port estimate over its threshold"
    );

    for tag in HYBRID_TAGS {
        let (added, near) = added_face_triangles(&r.mesh, &coarse, tag, &corners, 2.0 * h0);
        eprintln!(
            "golden5i: port {tag}: {near} of {added} added face triangles lie within 2 h0 of the strip corners"
        );
        assert!(added > 0, "port {tag}: the loop refined no face");
        assert!(
            2 * near >= added,
            "port {tag}: only {near} of {added} added face triangles lie within 2 h0 of the strip corners"
        );
    }
}

/// Golden 5j (issue #1898, slice 4a): from a coarse shielded microstrip the
/// loop's final `Z_PI` is in the Hammerstad–Jensen band.
///
/// The band is the one of `tests/hybrid_port_microstrip.rs`
/// (`hammerstad_jensen_golden_with_a_measured_shield_bound`: `Z_PI` within
/// 3 % of HJ's zero-thickness `Z₀` on a `20h × 20h` shield), so the fixture
/// is that shield with the strip thin enough for the formula: a `0.025h`
/// tunnel carved out of a 432-triangle face, `h₀ = 0.4` at its ends. The
/// loop classifies boundary faces only, so the strip cannot be a sheet; and
/// golden 5h's `0.25h` strip in the `8h × 5h` shield converges 9.6 % under
/// HJ (3.2 % the shield, 6.4 % the thickness), which no refinement removes.
///
/// Measured (release build, 4 CPUs, 2026-12-08): the loop stops on
/// `TargetMet` at level 15 with `Z_PI` estimates of 0.93 % and 0.94 % (16
/// levels, 23 100 tets, 20 s). On its final faces `Z_PI` is 49.00 Ω on both
/// ports, 2.1 % under HJ's 50.06 Ω. Of that, 1.3 % is physics that
/// refinement cannot remove (the same face uniformly refined to 28 000
/// triangles, Richardson-extrapolated at the measured rate: a sheet strip
/// of the same width converges to 0.4 % under HJ in this shield, the
/// `0.025h` tunnel to 1.3 %); the remaining 0.8 % is the discretisation
/// error the 1 % threshold leaves.
///
/// - the run stops on `TargetMet` by level 17 with both estimates under
///   1 %;
/// - `Z_PI` of the quasi-TEM mode solved on each final port face is within
///   3 % of `hammerstad_jensen_z0(1.91, 4.4)`;
/// - at least half of the face triangles the loop adds lie within `2 h₀` of
///   the strip corners (measured 64 % and 63 %, 1357 of 2124 and 1329 of
///   2105).
#[test]
fn golden5j_loop_z_pi_lands_in_the_hammerstad_jensen_band() {
    // A strip of width 1.91 centred on x = 0, `h = 1` above the ground
    // plane, 0.025 thick.
    let corners = [(-0.955, 1.0), (0.955, 1.0), (-0.955, 1.025), (0.955, 1.025)];
    let h0 = 0.4;
    let threshold = DEFAULT_IMPEDANCE_ACCURACY_THRESHOLD;
    let z_hj = hammerstad_jensen_z0(1.91, 4.4);

    let coarse = strip_section(20.0, 20.0, 0.025, 3.0);
    let faces0: Vec<usize> = HYBRID_TAGS
        .iter()
        .map(|&t| coarse.triangles_with_tag(t).len())
        .collect();
    assert_eq!(faces0, [432, 432], "the coarse face of the measurements");

    let r = port_section_run(strip_section(20.0, 20.0, 0.025, 3.0), 1.0, 18);
    assert_eq!(r.report.stop_reason, StopReason::TargetMet);
    assert!(r.report.target_met());
    assert!(
        r.report.history.len() <= 17,
        "the Z₀ threshold was reached only after {} levels",
        r.report.history.len()
    );
    let port = r.port.as_ref().expect("the final level's port marks");
    let z = z_pi_estimates(port);
    eprintln!("golden5j: final Z_PI estimates {z:?}; Z_HJ {z_hj:.2} Ω");
    assert_eq!(z.len(), 2, "one Z_PI channel per port: {z:?}");
    assert!(
        z.iter().all(|e| *e <= threshold),
        "a final Z_PI estimate is over its threshold: {z:?}"
    );
    assert!(port.marks.is_empty());

    for tag in HYBRID_TAGS {
        let z_pi = face_z_pi(&r.mesh, tag, K0);
        eprintln!(
            "golden5j: port {tag}: Z_PI {z_pi:.2} Ω on the final face, {:+.2} % vs HJ",
            100.0 * (z_pi / z_hj - 1.0)
        );
        assert!(
            (z_pi / z_hj - 1.0).abs() <= 0.03,
            "port {tag}: Z_PI {z_pi:.2} Ω vs HJ Z₀ {z_hj:.2} Ω"
        );
        let (added, near) = added_face_triangles(&r.mesh, &coarse, tag, &corners, 2.0 * h0);
        eprintln!(
            "golden5j: port {tag}: {near} of {added} added face triangles lie within 2 h0 of the strip corners"
        );
        assert!(added > 0, "port {tag}: the loop refined no face");
        assert!(
            2 * near >= added,
            "port {tag}: only {near} of {added} added face triangles lie within 2 h0 of the strip corners"
        );
    }
}

/// Golden 5k's bar on two estimates of the same quantity: equal within
/// `1e-5` of their magnitude (relative), fifty times the measured spread.
const ESTIMATE_REL: f64 = 1e-5;

/// Whether the estimates `x` and `y` are the same number
/// ([`ESTIMATE_REL`]).
fn same_estimate(x: f64, y: f64) -> bool {
    (x - y).abs() <= ESTIMATE_REL * x.abs().max(y.abs())
}

/// Golden 5k (issue #1898, slice 4b): golden 5i with the section in µm,
/// the epic's scale-invariance rule (#835: every golden is repeated with
/// the mesh in µm) on the port-driven loop. The section is scaled by
/// `1e-6`, so its substrate height is `1 µm`, and `k₀` with it: the same
/// problem in other units.
///
/// Measured (release build, 2026-12-08): the µm run stops on `TargetMet`
/// at level 13 like the unit run, with the same tets, DOFs and port marks
/// on every level, and its final `Z_PI` estimates (0.95 % and 0.99 %) equal
/// the unit run's within 2e-7 (relative). Nothing the marking reads
/// depends on the mesh unit.
///
/// - the µm run stops on `TargetMet` at the same level with the same
///   warnings, and on every level has the same tets and DOFs and takes the
///   same refinement step (marks, port marks, bisections);
/// - the final level covers the same faces, nothing is marked, and every
///   propagating mode's `β` estimate and every channel's `Z_PI` estimate
///   equals the unit run's.
///
/// Two things are not compared. The node numbers: a Dörfler set is cut
/// where two face triangles carry nearly the same indicator, and estimates
/// that differ at the solver's tolerance can swap the two across the cut
/// (one triangle on level 3 here), which bisects the same edges in another
/// order and so numbers the new nodes differently. The estimates of
/// evanescent modes: whether a corner-refined face certifies its evanescent
/// window is decided at the solver's tolerance and differs between two
/// runs of the same problem (`port_marking` module docs), and an
/// evanescent mode never marks.
#[test]
fn golden5k_loop_is_unit_invariant_in_micrometres() {
    let unit = port_section_run(microstrip_section(), 1.0, 16);
    let um = port_section_run(in_units(microstrip_section(), 1e-6), 1e-6, 16);
    let (a, b) = (&unit.report, &um.report);
    assert_eq!(a.stop_reason, StopReason::TargetMet);
    assert_eq!(b.stop_reason, a.stop_reason);
    assert_eq!(b.history.len(), a.history.len(), "the levels of the µm run");
    fn step(h: &AdaptIteration) -> Option<(usize, usize, usize, usize, bool)> {
        let s = h.refinement.as_ref()?;
        Some((
            s.n_requested,
            s.n_marked,
            s.n_port,
            s.n_bisections,
            s.capped,
        ))
    }
    for (x, y) in a.history.iter().zip(&b.history) {
        assert_eq!(
            (y.n_tets, y.n_dofs),
            (x.n_tets, x.n_dofs),
            "level {}",
            x.level
        );
        assert_eq!(step(y), step(x), "level {}: the refinement step", x.level);
    }
    assert_eq!(b.warnings, a.warnings);
    let (pa, pb) = (
        unit.port.as_ref().expect("the unit run's final port marks"),
        um.port.as_ref().expect("the µm run's final port marks"),
    );
    assert_eq!(pb.covered, pa.covered);
    assert!(
        pa.marks.is_empty() && pb.marks.is_empty(),
        "the target was met"
    );
    let (ma, mb) = (&pa.marks, &pb.marks);
    eprintln!(
        "golden5k: final Z_PI estimates, unit mesh {:?}, µm mesh {:?}",
        z_pi_estimates(pa),
        z_pi_estimates(pb)
    );
    assert_eq!(mb.modes.len(), ma.modes.len());
    for (x, y) in ma.modes.iter().zip(&mb.modes) {
        let ok = match (x, y) {
            (ModeMarking::Evanescent { .. }, ModeMarking::Evanescent { .. })
            | (ModeMarking::NoEstimate, ModeMarking::NoEstimate) => true,
            (
                ModeMarking::WithinThreshold { estimate: u },
                ModeMarking::WithinThreshold { estimate: v },
            ) => same_estimate(*u, *v),
            _ => false,
        };
        assert!(ok, "β estimate {x:?} vs {y:?}");
    }
    assert_eq!(mb.impedances.len(), ma.impedances.len());
    for (x, y) in ma.impedances.iter().zip(&mb.impedances) {
        let ok = match (x, y) {
            (ImpedanceMarking::NotApplicable, ImpedanceMarking::NotApplicable) => true,
            (
                ImpedanceMarking::WithinThreshold { estimate: u },
                ImpedanceMarking::WithinThreshold { estimate: v },
            ) => same_estimate(*u, *v),
            _ => false,
        };
        assert!(ok, "Z₀ estimate {x:?} vs {y:?}");
    }
}
