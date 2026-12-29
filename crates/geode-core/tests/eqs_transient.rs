//! Electro-quasi-static transient and admittance (issue #1478).
//!
//! A two-layer leaky capacitor (layers `1`, `2` of thickness `d` across area
//! `A`) is a 1-D problem that P1 reproduces exactly in space, so only the time
//! integration errs. With `C_k = ε_k A/d`, `G_k = σ_k A/d`, a voltage `V₀`
//! applied at `x = 0` (ground at `x = L`) gives the interface potential
//! (Maxwell–Wagner): `(C₁+C₂) φ' + (G₁+G₂) φ = G₁ V₀`, so
//! `φ(t) = φ∞ + (φ₀ − φ∞) e^{−t/τ}` with `φ₀ = V₀ C₁/(C₁+C₂)` (capacitive
//! divider), `φ∞ = V₀ G₁/(G₁+G₂)` (resistive divider) and
//! `τ = (C₁+C₂)/(G₁+G₂)`. The admittance is
//! `Y(ω) = [ (G₁+jωC₁)⁻¹ + (G₂+jωC₂)⁻¹ ]⁻¹`.
//!
//! The axisymmetric sibling (issue #1977) runs the same Maxwell–Wagner
//! relaxation on two leaky coaxial shells, `C_j = 2π ε_j L / ln(r_out/j /
//! r_in/j)` in series, on a tagged `(r, z)` meridian triangle mesh.
//!
//! The periodic driver (issue #1978) steps the bar under one rectangular
//! pulse per period to the fixed point of the same lumped model.
#![allow(clippy::needless_range_loop)]

use geode_core::assembly::conduction::{
    ConductionOptions, ConductionTerminal, assemble_conduction,
};
use geode_core::assembly::eqs_transient::{
    EqsFloating, EqsOptions, EqsPeriodicOptions, EqsRegion, EqsTerminal, assemble_eqs,
    eqs_admittance,
};
use geode_core::mesh::{TetMesh, cube_tet_mesh};

const E0: f64 = 8.854_187_812_8e-12;
const L: f64 = 1.0e-2;
const AREA: f64 = L * L;
const V0: f64 = 10.0;

fn bar() -> TetMesh {
    let mut m = cube_tet_mesh(4, 1.0);
    for p in &mut m.nodes {
        *p = [p[0] * L, p[1] * L, p[2] * L];
    }
    m
}

fn centroid_x(m: &TetMesh, t: usize) -> f64 {
    m.tets[t]
        .iter()
        .map(|&v| m.nodes[v as usize][0])
        .sum::<f64>()
        / 4.0
}

fn nodes_where(m: &TetMesh, f: impl Fn(f64) -> bool) -> Vec<u32> {
    (0..m.n_nodes() as u32)
        .filter(|&i| f(m.nodes[i as usize][0]))
        .collect()
}

struct Case {
    m: TetMesh,
    eps: Vec<f64>,
    sigma: Vec<f64>,
    c: [f64; 2],
    g: [f64; 2],
}

fn case(s1: f64, s2: f64) -> Case {
    let m = bar();
    let (e, s) = ([4.0 * E0, 2.0 * E0], [s1, s2]);
    let layer = |t: usize| usize::from(centroid_x(&m, t) > 0.5 * L);
    let eps = (0..m.n_tets()).map(|t| e[layer(t)]).collect();
    let sigma = (0..m.n_tets()).map(|t| s[layer(t)]).collect();
    let d = 0.5 * L;
    Case {
        m,
        eps,
        sigma,
        c: [e[0] * AREA / d, e[1] * AREA / d],
        g: [s[0] * AREA / d, s[1] * AREA / d],
    }
}

fn terms(m: &TetMesh) -> Vec<EqsTerminal> {
    vec![
        EqsTerminal {
            name: "a".into(),
            nodes: nodes_where(m, |x| x < 1e-12),
        },
        EqsTerminal {
            name: "b".into(),
            nodes: nodes_where(m, |x| x > L * (1.0 - 1e-12)),
        },
    ]
}

fn mid(m: &TetMesh) -> Vec<u32> {
    nodes_where(m, |x| (x - 0.5 * L).abs() < 1e-12)
}

fn analytic(c: &Case, t: f64) -> (f64, f64, f64) {
    let p0 = V0 * c.c[0] / (c.c[0] + c.c[1]);
    let pinf = V0 * c.g[0] / (c.g[0] + c.g[1]);
    let tau = (c.c[0] + c.c[1]) / (c.g[0] + c.g[1]);
    (pinf + (p0 - pinf) * (-t / tau).exp(), p0, pinf)
}

fn tau(c: &Case) -> f64 {
    (c.c[0] + c.c[1]) / (c.g[0] + c.g[1])
}

fn step(_t: f64) -> Vec<f64> {
    vec![V0, 0.0]
}

fn max_err(c: &Case, dt: f64, theta: f64, t_end: f64) -> f64 {
    let fl = vec![EqsFloating {
        name: "plate".into(),
        nodes: mid(&c.m),
    }];
    let sys = assemble_eqs(
        &c.m,
        &c.eps,
        &c.sigma,
        &terms(&c.m),
        &fl,
        EqsOptions { dt, theta },
    )
    .unwrap();
    let n = (t_end / dt).round() as usize;
    let h = sys.run(&c.m, &step, n, &[]).unwrap();
    h.steps
        .iter()
        .map(|s| (s.floating_phi[0] - analytic(c, s.t).0).abs() / V0)
        .fold(0.0, f64::max)
}

#[test]
fn floating_plate_relaxes_with_analytic_time_constant() {
    let c = case(1e-10, 3e-10);
    let tau = tau(&c);
    let (_, p0, pinf) = analytic(&c, 0.0);
    assert!(p0 > pinf, "capacitive and resistive dividers must differ");
    let err = max_err(&c, tau / 1000.0, 1.0, 6.0 * tau);
    println!("floating plate max error {err:e} (tau = {tau:e} s)");
    assert!(err < 2e-3, "{err}");
}

#[test]
fn starts_capacitive_ends_resistive() {
    let c = case(1e-10, 3e-10);
    let tau = tau(&c);
    let fl = vec![EqsFloating {
        name: "plate".into(),
        nodes: mid(&c.m),
    }];
    let sys = assemble_eqs(
        &c.m,
        &c.eps,
        &c.sigma,
        &terms(&c.m),
        &fl,
        EqsOptions {
            dt: tau / 20.0,
            theta: 1.0,
        },
    )
    .unwrap();
    let h = sys.run(&c.m, &step, 400, &[]).unwrap();
    let (_, p0, pinf) = analytic(&c, 0.0);
    assert!((h.steps[0].floating_phi[0] - p0).abs() < 1e-9 * V0);
    // t = 0 equals the electrostatic solve.
    let es = sys.electrostatic_state(&[V0, 0.0]).unwrap();
    let probe = mid(&c.m)[0] as usize;
    assert!((es[probe] - p0).abs() < 1e-9 * V0);
    // t -> inf equals the DC conduction solution at every node.
    let ct: Vec<ConductionTerminal> = terms(&c.m)
        .into_iter()
        .map(|t| ConductionTerminal {
            name: t.name,
            nodes: t.nodes,
            r_ext: None,
        })
        .collect();
    let dc = assemble_conduction(&c.m, &c.sigma, &ct, ConductionOptions::default())
        .unwrap()
        .solve(&c.m, &[V0, 0.0])
        .unwrap();
    let worst = h
        .phi_final
        .iter()
        .zip(&dc.phi)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("t->inf vs DC conduction: {worst:e}, pinf {pinf}");
    assert!(worst < 1e-6 * V0, "{worst}");
}

#[test]
fn maxwell_wagner_interface_without_plate_and_currents() {
    let c = case(1e-10, 3e-10);
    let tau = tau(&c);
    let dt = tau / 2000.0;
    let sys = assemble_eqs(
        &c.m,
        &c.eps,
        &c.sigma,
        &terms(&c.m),
        &[],
        EqsOptions { dt, theta: 1.0 },
    )
    .unwrap();
    let layer1: Vec<usize> = (0..c.m.n_tets())
        .filter(|&t| centroid_x(&c.m, t) < 0.5 * L)
        .collect();
    let regions = [EqsRegion {
        name: "l1".into(),
        tets: layer1,
    }];
    let h = sys.run(&c.m, &step, 2000, &regions).unwrap(); // t = tau
    let s = h.steps.last().unwrap();
    let (phi, _, _) = analytic(&c, s.t);
    // Layer-1 field = (V0 - phi)/d.
    let e_x = (V0 - phi) / (0.5 * L);
    println!("E1 {} vs {e_x}", s.region_e[0][0]);
    assert!((s.region_e[0][0] - e_x).abs() / e_x < 2e-3);
    assert!(s.region_e[0][1].abs() < 1e-6 * e_x && s.region_e[0][2].abs() < 1e-6 * e_x);
    // Terminal current: conduction G1 (V0 - phi), displacement -C1 dphi/dt.
    let dphidt = -(phi - analytic(&c, s.t).2) / tau;
    let (ic, id) = (c.g[0] * (V0 - phi), -c.c[0] * dphidt);
    assert!(
        (s.i_cond[0] - ic).abs() / ic < 3e-3,
        "{} vs {ic}",
        s.i_cond[0]
    );
    assert!(
        (s.i_disp[0] - id).abs() / id.abs() < 3e-3,
        "{} vs {id}",
        s.i_disp[0]
    );
    // Conservation: terminal currents cancel; split sums to total.
    for st in &h.steps[1..] {
        assert!(
            st.charge_residual.unwrap() < 1e-8,
            "{:?}",
            st.charge_residual
        );
    }
    assert!(h.steps[0].charge_residual.is_none());
    let tot_a = s.i_cond[0] + s.i_disp[0];
    let tot_b = s.i_cond[1] + s.i_disp[1];
    assert!((tot_a + tot_b).abs() < 1e-8 * tot_a.abs());
}

#[test]
fn floating_plate_current_and_charge_conserved() {
    let c = case(1e-10, 3e-10);
    let tau = tau(&c);
    let fl = vec![EqsFloating {
        name: "plate".into(),
        nodes: mid(&c.m),
    }];
    let sys = assemble_eqs(
        &c.m,
        &c.eps,
        &c.sigma,
        &terms(&c.m),
        &fl,
        EqsOptions {
            dt: tau / 50.0,
            theta: 1.0,
        },
    )
    .unwrap();
    let h = sys.run(&c.m, &step, 200, &[]).unwrap();
    let scale = c.g[0] * V0;
    for st in &h.steps[1..] {
        assert!(
            st.floating_current[0].abs() < 1e-9 * scale,
            "{}",
            st.floating_current[0]
        );
        assert!(st.charge_residual.unwrap() < 1e-8);
    }
}

#[test]
fn convergence_first_order_backward_euler_second_order_cn() {
    let c = case(1e-10, 3e-10);
    let tau = tau(&c);
    for (theta, lo, hi) in [(1.0, 1.7, 2.3), (0.5, 3.4, 4.6)] {
        let e1 = max_err(&c, tau / 40.0, theta, 4.0 * tau);
        let e2 = max_err(&c, tau / 80.0, theta, 4.0 * tau);
        let ratio = e1 / e2;
        println!("theta {theta}: {e1:e} -> {e2:e}, ratio {ratio:.3}");
        assert!((lo..hi).contains(&ratio), "theta {theta} ratio {ratio}");
    }
}

#[test]
fn pure_dielectric_stays_at_capacitive_divider() {
    let c = case(0.0, 0.0);
    let dt = 1e-3;
    let fl = vec![EqsFloating {
        name: "plate".into(),
        nodes: mid(&c.m),
    }];
    let sys = assemble_eqs(
        &c.m,
        &c.eps,
        &c.sigma,
        &terms(&c.m),
        &fl,
        EqsOptions { dt, theta: 1.0 },
    )
    .unwrap();
    let h = sys.run(&c.m, &step, 20, &[]).unwrap();
    let (_, p0, _) = analytic(&c, 0.0);
    for st in &h.steps {
        assert!((st.floating_phi[0] - p0).abs() < 1e-9 * V0);
        assert!(st.i_cond.iter().all(|i| *i == 0.0));
    }
}

#[test]
fn sigma_zero_in_one_region_matches_series_rc() {
    // Layer 2 is a pure dielectric (G2 = 0): tau = (C1+C2)/G1, phi_inf = V0.
    let c = case(2e-10, 0.0);
    let tau = tau(&c);
    let fl = vec![EqsFloating {
        name: "plate".into(),
        nodes: mid(&c.m),
    }];
    let dt = tau / 1000.0;
    let sys = assemble_eqs(
        &c.m,
        &c.eps,
        &c.sigma,
        &terms(&c.m),
        &fl,
        EqsOptions { dt, theta: 1.0 },
    )
    .unwrap();
    let h = sys.run(&c.m, &step, 3000, &[]).unwrap();
    let err = h
        .steps
        .iter()
        .map(|s| (s.floating_phi[0] - analytic(&c, s.t).0).abs() / V0)
        .fold(0.0, f64::max);
    assert!(err < 2e-3, "{err}");
}

#[test]
fn admittance_matches_series_layers() {
    let c = case(1e-10, 3e-10);
    let fl = [EqsFloating {
        name: "plate".into(),
        nodes: mid(&c.m),
    }];
    for omega in [0.0, 1.0, 1.0 / tau(&c), 30.0 / tau(&c), 1e6] {
        for floating in [&[][..], &fl[..]] {
            let y = eqs_admittance(&c.m, &c.eps, &c.sigma, &terms(&c.m), floating, omega).unwrap();
            // Y = 1 / (1/(G1+jwC1) + 1/(G2+jwC2)).
            let (a1, b1) = (c.g[0], omega * c.c[0]);
            let (a2, b2) = (c.g[1], omega * c.c[1]);
            let (d1, d2) = (a1 * a1 + b1 * b1, a2 * a2 + b2 * b2);
            let (zr, zi) = (a1 / d1 + a2 / d2, -b1 / d1 - b2 / d2);
            let zz = zr * zr + zi * zi;
            let (yr, yi) = (zr / zz, -zi / zz);
            let mag = yr.hypot(yi);
            println!(
                "omega {omega:e}: Y = {:e} + j{:e} (exact {yr:e} + j{yi:e})",
                y.y_re[0][0], y.y_im[0][0]
            );
            assert!((y.y_re[0][0] - yr).abs() < 1e-8 * mag, "re");
            assert!((y.y_im[0][0] - yi).abs() < 1e-8 * mag, "im");
            assert!((y.y_re[0][1] + yr).abs() < 1e-8 * mag);
            assert!((y.y_im[1][0] + yi).abs() < 1e-8 * mag);
        }
    }
}

#[test]
fn error_paths() {
    let c = case(1e-10, 3e-10);
    let t = terms(&c.m);
    let o = EqsOptions {
        dt: 1.0,
        theta: 1.0,
    };
    assert!(assemble_eqs(&c.m, &c.eps[1..], &c.sigma, &t, &[], o).is_err());
    assert!(assemble_eqs(&c.m, &c.eps, &c.sigma, &[], &[], o).is_err());
    assert!(
        assemble_eqs(
            &c.m,
            &c.eps,
            &c.sigma,
            &t,
            &[],
            EqsOptions {
                dt: 0.0,
                theta: 1.0
            }
        )
        .is_err()
    );
    assert!(
        assemble_eqs(
            &c.m,
            &c.eps,
            &c.sigma,
            &t,
            &[],
            EqsOptions {
                dt: 1.0,
                theta: 0.2
            }
        )
        .is_err()
    );
    let overlap = vec![EqsFloating {
        name: "f".into(),
        nodes: t[0].nodes.clone(),
    }];
    assert!(assemble_eqs(&c.m, &c.eps, &c.sigma, &t, &overlap, o).is_err());
    let sys = assemble_eqs(&c.m, &c.eps, &c.sigma, &t, &[], o).unwrap();
    assert!(sys.run(&c.m, &|_| vec![1.0], 1, &[]).is_err());
}

#[cfg(feature = "tensor")]
mod axisymmetric {
    use super::{E0, EqsOptions, EqsRegion, EqsTerminal, V0, assemble_eqs, bar, case, step, terms};
    use geode_core::analytic::waveguide::TriMesh;
    use geode_core::assembly::eqs_transient::assemble_eqs_axisymmetric;

    /// Radii and length of the two-shell coax, in metres: shell 1 fills
    /// `a < r < b` and touches the grounded electrode at `r = a`, shell 2 fills
    /// `b < r < c` and touches the driven electrode at `r = c`. Both ends
    /// `z = 0, L` are insulated.
    const A_M: f64 = 1.0e-3;
    const B_M: f64 = 1.6e-3;
    const C_M: f64 = 2.5e-3;
    const LEN_M: f64 = 1.0e-3;
    /// Meridian resolution: radial divisions per shell and axial divisions
    /// (`2 · 2 · AXI_NR · AXI_NZ` P1 triangles).
    const AXI_NR: usize = 16;
    const AXI_NZ: usize = 4;
    /// Time step `dt = τ / AXI_STEPS_PER_TAU` (backward Euler).
    const AXI_STEPS_PER_TAU: usize = 500;
    /// Late sample time `t = AXI_LATE_TAU · τ`.
    const AXI_LATE_TAU: usize = 10;
    /// Error bar of every sampled interface voltage, relative to `V0`.
    const AXI_REL_TOL: f64 = 1e-3;

    /// Structured `(r, z)` meridian mesh of the two-shell coax, radial lines
    /// uniform within each shell and the junction `r = b` one shared node line.
    fn coax_meridian() -> TriMesh {
        let mut rs = Vec::with_capacity(2 * AXI_NR + 1);
        for i in 0..AXI_NR {
            rs.push(A_M + (B_M - A_M) * i as f64 / AXI_NR as f64);
        }
        rs.push(B_M);
        for i in 1..=AXI_NR {
            rs.push(B_M + (C_M - B_M) * i as f64 / AXI_NR as f64);
        }
        let mut nodes = Vec::with_capacity(rs.len() * (AXI_NZ + 1));
        for j in 0..=AXI_NZ {
            let z = LEN_M * j as f64 / AXI_NZ as f64;
            for &r in &rs {
                nodes.push([r, z]);
            }
        }
        let id = |i: usize, j: usize| (j * rs.len() + i) as u32;
        let mut tris = Vec::with_capacity(2 * (rs.len() - 1) * AXI_NZ);
        for j in 0..AXI_NZ {
            for i in 0..rs.len() - 1 {
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        TriMesh { nodes, tris }
    }

    struct Coax {
        m: TriMesh,
        eps: Vec<f64>,
        sigma: Vec<f64>,
        /// `C_j = 2π ε_j L / ln(r_out,j / r_in,j)` (F).
        c: [f64; 2],
        /// `G_j = 2π σ_j L / ln(r_out,j / r_in,j)` (S).
        g: [f64; 2],
    }

    fn coax(s1: f64, s2: f64) -> Coax {
        let m = coax_meridian();
        let (e, s) = ([4.0 * E0, 2.0 * E0], [s1, s2]);
        let r_mid = |t: usize| {
            m.tris[t]
                .iter()
                .map(|&v| m.nodes[v as usize][0])
                .sum::<f64>()
                / 3.0
        };
        let eps = (0..m.n_tris())
            .map(|t| e[usize::from(r_mid(t) > B_M)])
            .collect();
        let sigma = (0..m.n_tris())
            .map(|t| s[usize::from(r_mid(t) > B_M)])
            .collect();
        let k = std::f64::consts::TAU * LEN_M;
        let (l1, l2) = ((B_M / A_M).ln(), (C_M / B_M).ln());
        Coax {
            m,
            eps,
            sigma,
            c: [e[0] * k / l1, e[1] * k / l2],
            g: [s[0] * k / l1, s[1] * k / l2],
        }
    }

    /// Nodes on the meridian line `r`.
    fn nodes_at_r(m: &TriMesh, r: f64) -> Vec<u32> {
        (0..m.n_nodes() as u32)
            .filter(|&i| (m.nodes[i as usize][0] - r).abs() < 1e-12)
            .collect()
    }

    /// Driven electrode at `r = c` and ground at `r = a`. The junction nodes at
    /// `r = b` stay free unknowns: the voltage is applied at the electrodes only.
    fn coax_terms(m: &TriMesh) -> Vec<EqsTerminal> {
        vec![
            EqsTerminal {
                name: "drv".into(),
                nodes: nodes_at_r(m, C_M),
            },
            EqsTerminal {
                name: "gnd".into(),
                nodes: nodes_at_r(m, A_M),
            },
        ]
    }

    /// Maxwell–Wagner reference of the coax under the step `V0`:
    /// `(φ(t), V_init, V∞, τ)` with `V_init = V0 C₂/(C₁+C₂)`,
    /// `V∞ = V0 G₂/(G₁+G₂)` and `τ = (C₁+C₂)/(G₁+G₂)`.
    fn coax_reference(x: &Coax, t: f64) -> (f64, f64, f64, f64) {
        let v_init = V0 * x.c[1] / (x.c[0] + x.c[1]);
        let v_inf = V0 * x.g[1] / (x.g[0] + x.g[1]);
        let tau = (x.c[0] + x.c[1]) / (x.g[0] + x.g[1]);
        (
            v_inf + (v_init - v_inf) * (-t / tau).exp(),
            v_init,
            v_inf,
            tau,
        )
    }

    #[test]
    fn axisymmetric_two_shell_voltage_step_matches_maxwell_wagner() {
        // Mesh: a = 1 mm, b = 1.6 mm, c = 2.5 mm, L = 1 mm, 16 + 16 radial x 4
        // axial divisions. Time step dt = tau / 500, backward Euler. Samples at
        // the junction r = b: t = 0+ (capacitive divider), t = tau and the late
        // time t = 10 tau (near the DC limit).
        let x = coax(1e-10, 3e-10);
        let (t1, t2) = (x.c[0] / x.g[0], x.c[1] / x.g[1]);
        assert!(
            (t1 - t2).abs() > 0.5 * t1.max(t2),
            "the shells need distinct dielectric relaxation times"
        );
        let (_, v_init, v_inf, tau) = coax_reference(&x, 0.0);
        assert!(V0 != 0.0 && (v_init - v_inf).abs() > 0.1 * V0);
        let dt = tau / AXI_STEPS_PER_TAU as f64;
        let n_late = AXI_LATE_TAU * AXI_STEPS_PER_TAU;
        let v_late = coax_reference(&x, dt * n_late as f64).0;
        // Require the late reference to be within a tenth of the test tolerance of DC.
        assert!((v_late - v_inf).abs() / v_inf.abs() < 0.1 * AXI_REL_TOL);

        let sys = assemble_eqs_axisymmetric(
            &x.m,
            &x.eps,
            &x.sigma,
            &coax_terms(&x.m),
            &[],
            EqsOptions { dt, theta: 1.0 },
        )
        .unwrap();
        let junction = nodes_at_r(&x.m, B_M);
        assert_eq!(junction.len(), AXI_NZ + 1);
        for n_steps in [0, AXI_STEPS_PER_TAU, n_late] {
            let h = sys.run_axisymmetric(&x.m, &step, n_steps, &[]).unwrap();
            let t = h.steps.last().unwrap().t;
            let want = coax_reference(&x, t).0;
            // Worst junction node: the uniform-diagonal mesh is not mirror
            // symmetric in z, so the discrete solution carries an O(h²)
            // z-variation on top of the radial Maxwell-Wagner relaxation.
            let (worst, best) = junction
                .iter()
                .fold((f64::MIN, f64::MAX), |(worst, best), &k| {
                    let phi = h.phi_final[k as usize];
                    (worst.max(phi), best.min(phi))
                });
            let err = junction
                .iter()
                .map(|&k| (h.phi_final[k as usize] - want).abs() / want.abs())
                .fold(0.0, f64::max);
            println!(
                "axisymmetric coax t = {t:e} s: phi_b in [{best}, {worst}] V vs {want} (rel err              {err:e})"
            );
            assert!(
                err < AXI_REL_TOL,
                "t = {t:e} s: phi_b in [{best}, {worst}] vs {want} (rel err {err:e})"
            );
        }
    }

    fn shell2(m: &TriMesh) -> Vec<usize> {
        (0..m.n_tris())
            .filter(|&t| {
                m.tris[t]
                    .iter()
                    .map(|&v| m.nodes[v as usize][0])
                    .sum::<f64>()
                    / 3.0
                    > B_M
            })
            .collect()
    }

    #[test]
    fn axisymmetric_two_shell_terminal_currents_and_region_field() {
        // The driven electrode sees shell 2: conduction G2 (V0 - phi_b) and
        // displacement -C2 dphi_b/dt; the DC limit carries V0 / (1/G1 + 1/G2).
        // Same mesh and time step as the voltage regression; the late sample is
        // again t = 10 tau.
        let x = coax(1e-10, 3e-10);
        let (_, _, v_inf, tau) = coax_reference(&x, 0.0);
        let n_late = AXI_LATE_TAU * AXI_STEPS_PER_TAU;
        let sys = assemble_eqs_axisymmetric(
            &x.m,
            &x.eps,
            &x.sigma,
            &coax_terms(&x.m),
            &[],
            EqsOptions {
                dt: tau / AXI_STEPS_PER_TAU as f64,
                theta: 1.0,
            },
        )
        .unwrap();
        let h = sys.run_axisymmetric(&x.m, &step, n_late, &[]).unwrap();
        let s = &h.steps[AXI_STEPS_PER_TAU];
        let (phi, _, _, _) = coax_reference(&x, s.t);
        let dphidt = -(phi - v_inf) / tau;
        let (ic, id) = (x.g[1] * (V0 - phi), -x.c[1] * dphidt);
        assert!(
            (s.i_cond[0] - ic).abs() < AXI_REL_TOL * x.g[0] * V0,
            "{} vs {ic}",
            s.i_cond[0]
        );
        assert!(
            (s.i_disp[0] - id).abs() / id.abs() < 3e-3,
            "{} vs {id}",
            s.i_disp[0]
        );
        let last = h.steps.last().unwrap();
        let i_dc = V0 * x.g[0] * x.g[1] / (x.g[0] + x.g[1]);
        assert!(
            (last.i_cond[0] - i_dc).abs() < AXI_REL_TOL * i_dc,
            "{} vs {i_dc}",
            last.i_cond[0]
        );
        assert!(last.i_disp[0].abs() < AXI_REL_TOL * i_dc);
        for st in &h.steps[1..] {
            assert!(st.charge_residual.unwrap() < 1e-8);
        }
        // Revolved-volume mean of E over the driven shell, in cylindrical
        // components [Er, 0, Ez]: phi rises from phi_b to V0, so the field is
        // Er = -A / r and its mean -2 A / (b + c), A = (V0 - phi_b) / ln(c / b).
        let regions = [EqsRegion {
            name: "shell2".into(),
            tets: shell2(&x.m),
        }];
        let h = sys.run_axisymmetric(&x.m, &step, n_late, &regions).unwrap();
        let phi_b = h.phi_final[nodes_at_r(&x.m, B_M)[0] as usize];
        let e_r = -2.0 * (V0 - phi_b) / ((B_M + C_M) * (C_M / B_M).ln());
        let got = h.steps.last().unwrap().region_e[0];
        println!("axisymmetric coax shell-2 mean E: {got:?} vs Er = {e_r}");
        assert!((got[0] - e_r).abs() < 1e-3 * e_r.abs(), "{got:?} vs {e_r}");
        // No axial field beyond the O(h²) z-asymmetry of the diagonal split.
        assert!(got[1].abs() < 1e-9 * e_r.abs(), "{got:?}");
        assert!(got[2].abs() < 1e-3 * e_r.abs(), "{got:?}");
    }

    #[test]
    fn axisymmetric_error_paths() {
        let x = coax(1e-10, 3e-10);
        let t = coax_terms(&x.m);
        let o = EqsOptions {
            dt: 1.0,
            theta: 1.0,
        };
        assert!(assemble_eqs_axisymmetric(&x.m, &x.eps[1..], &x.sigma, &t, &[], o).is_err());
        assert!(assemble_eqs_axisymmetric(&x.m, &x.eps, &x.sigma, &[], &[], o).is_err());
        // A negative radius is rejected before assembly.
        let mut bad = coax_meridian();
        bad.nodes[0][0] = -A_M;
        assert!(assemble_eqs_axisymmetric(&bad, &x.eps, &x.sigma, &t, &[], o).is_err());
        // Each runner refuses the other mesh kind, even at matching counts.
        let tri_sys = assemble_eqs_axisymmetric(&x.m, &x.eps, &x.sigma, &t, &[], o).unwrap();
        assert!(tri_sys.run(&bar(), &step, 1, &[]).is_err());
        let c = case(1e-10, 3e-10);
        let tet_sys = assemble_eqs(&c.m, &c.eps, &c.sigma, &terms(&c.m), &[], o).unwrap();
        assert!(tet_sys.run_axisymmetric(&x.m, &step, 1, &[]).is_err());
        // Region index out of range on the meridian mesh.
        let oob = [EqsRegion {
            name: "oob".into(),
            tets: vec![x.m.n_tris()],
        }];
        assert!(tri_sys.run_axisymmetric(&x.m, &step, 1, &oob).is_err());
    }
}

#[test]
fn periodic_driver_keeps_the_state_and_checks_its_options() {
    let c = case(1e-10, 3e-10);
    let t = tau(&c);
    let n = 500;
    let dt = t / n as f64;
    let sys = assemble_eqs(
        &c.m,
        &c.eps,
        &c.sigma,
        &terms(&c.m),
        &[],
        EqsOptions { dt, theta: 1.0 },
    )
    .unwrap();
    // One pulse of `V0` over the first half of every period (`a` driven,
    // `b` grounded), closed at its falling edge.
    let period = t;
    let pulse = |ph: f64| vec![if ph <= 0.5 * period { V0 } else { 0.0 }, 0.0];
    let mid = mid(&c.m);
    let opts = EqsPeriodicOptions {
        steps_per_period: n,
        sample_nodes: mid.clone(),
        tol: 1e-9,
        max_cycles: 400,
    };
    let h = sys.run_periodic(&c.m, &pulse, opts.clone(), &[]).unwrap();
    assert!(h.converged);
    let k = h.cycles.len();
    assert!(k > 2 && k < opts.max_cycles);
    assert_eq!(h.cycles[k - 1].k, k);
    // The per-cycle change shrinks geometrically and ends within `tol`.
    for w in h.cycles.windows(2) {
        assert!(w[1].max_change < w[0].max_change);
    }
    assert!(h.cycles[k - 1].max_change <= opts.tol);
    assert!(h.cycles[..k - 1].iter().all(|c| c.max_change > opts.tol));
    // The state carries over: every cycle ends on a different potential.
    assert_ne!(h.sample_phi_0, h.cycles[0].sample_phi);
    for w in h.cycles.windows(2) {
        assert_ne!(w[0].sample_phi, w[1].sample_phi);
    }
    // The records of the last cycle only, with absolute times.
    assert_eq!(h.steps.len(), n + 1);
    assert_eq!(h.cycles[k - 1].t, (k * n) as f64 * dt);
    assert!((h.steps[0].t - ((k - 1) * n) as f64 * dt).abs() < 1e-12 * period);
    assert_eq!(h.steps[n].t, h.cycles[k - 1].t);
    assert_eq!(h.steps[n].v[0], V0);
    // Fixed point of the lumped model: the drive-side layer is layer 1,
    // `(C₁+C₂) φ' + (G₁+G₂) φ = C₁ V' + G₁ V`, so a drive jump `ΔV` moves
    // the interface by `J = ΔV C₁/(C₁+C₂)` and a held `V0` relaxes towards
    // `V₀ G₁/(G₁+G₂)`.
    let (c_sum, g_sum) = (c.c[0] + c.c[1], c.g[0] + c.g[1]);
    let (j, phi_inf) = (V0 * c.c[0] / c_sum, V0 * c.g[0] / g_sum);
    let (e_w, e_off) = ((-0.5 * period / t).exp(), (-0.5 * period / t).exp());
    let fixed = (e_off * (phi_inf * (1.0 - e_w) - j) + j) / (1.0 - e_w * e_off);
    assert!((fixed - j).abs() > 0.1 * V0);
    // P1 reproduces the electrostatic divider exactly ...
    assert!(h.sample_phi_0.iter().all(|p| (p - j).abs() < 1e-9 * V0));
    // ... and backward Euler reaches the fixed point to its O(dt) error.
    assert!(
        h.cycles[k - 1]
            .sample_phi
            .iter()
            .all(|p| (p - fixed).abs() < 2e-3 * V0),
        "{:?} against {fixed}",
        h.cycles[k - 1].sample_phi
    );
    // The cycle limit ends the run first.
    let short = sys
        .run_periodic(
            &c.m,
            &pulse,
            EqsPeriodicOptions {
                max_cycles: 2,
                ..opts.clone()
            },
            &[],
        )
        .unwrap();
    assert!(!short.converged);
    assert_eq!(short.cycles.len(), 2);
    assert_eq!(short.steps.len(), n + 1);
    assert_eq!(short.steps[0].t, n as f64 * dt);
    assert_eq!(short.cycles[0].sample_phi, h.cycles[0].sample_phi);
    // Option checks.
    let bad = |steps_per_period, sample_nodes: Vec<u32>, tol, max_cycles| {
        sys.run_periodic(
            &c.m,
            &pulse,
            EqsPeriodicOptions {
                steps_per_period,
                sample_nodes,
                tol,
                max_cycles,
            },
            &[],
        )
        .is_err()
    };
    assert!(bad(0, mid.clone(), 1.0, 1));
    assert!(bad(n, Vec::new(), 1.0, 1));
    assert!(bad(n, vec![c.m.n_nodes() as u32], 1.0, 1));
    assert!(bad(n, mid.clone(), -1.0, 1));
    assert!(bad(n, mid.clone(), f64::NAN, 1));
    assert!(bad(n, mid, 1.0, 0));
    assert!(bad(usize::MAX, vec![0], 1.0, usize::MAX));
}
