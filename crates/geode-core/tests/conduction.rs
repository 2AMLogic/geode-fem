//! Steady DC current conduction (issue #1476): `∇·(σ∇φ) = 0` on a P1 tet mesh.
//!
//! * Uniform bar `R = L/(σA)`; two materials in series and in parallel
//!   (closed forms, exact for P1 because the solution is linear in `x`).
//! * Radial spreading resistance of a square-pyramid sector between two
//!   spherical caps, `R = (1/σΩ)(1/r₁ − 1/r₂)` with solid angle
//!   `Ω = 4·atan(ab/√(1+a²+b²))` (textbook radial-flow resistance; Holm,
//!   *Electric Contacts*, ch. on constriction/spreading resistance).
//! * Power balance `P_Joule = Σ V_i I_i`, symmetry and zero row sums of `G`.
//! * 12-decade conductivity contrast; zero-σ region; lumped `r_ext`
//!   terminals against the analytic divider; error paths.
#![allow(clippy::needless_range_loop)]

use geode_core::assembly::conduction::{
    ConductionOptions, ConductionTerminal, assemble_conduction,
};
use geode_core::assembly::electrostatic::ElectrostaticError;
use geode_core::mesh::{TetMesh, cube_tet_mesh};

const EPS: f64 = 1e-9;

/// Bar `[0,lx]×[0,ly]×[0,lz]` from the unit cube mesh with `n` cells/side.
fn bar(n: usize, lx: f64, ly: f64, lz: f64) -> TetMesh {
    let mut m = cube_tet_mesh(n, 1.0);
    for p in &mut m.nodes {
        *p = [p[0] * lx, p[1] * ly, p[2] * lz];
    }
    m
}

fn centroid(m: &TetMesh, t: usize) -> [f64; 3] {
    let mut c = [0.0; 3];
    for &v in &m.tets[t] {
        for d in 0..3 {
            c[d] += m.nodes[v as usize][d] / 4.0;
        }
    }
    c
}

fn nodes_where(m: &TetMesh, f: impl Fn([f64; 3]) -> bool) -> Vec<u32> {
    (0..m.n_nodes() as u32)
        .filter(|&i| f(m.nodes[i as usize]))
        .collect()
}

fn term(name: &str, nodes: Vec<u32>, r_ext: Option<f64>) -> ConductionTerminal {
    ConductionTerminal {
        name: name.into(),
        nodes,
        r_ext,
    }
}

fn ends(m: &TetMesh, lx: f64) -> Vec<ConductionTerminal> {
    vec![
        term("a", nodes_where(m, |p| p[0] < 1e-12 * lx), None),
        term("b", nodes_where(m, |p| p[0] > lx * (1.0 - 1e-12)), None),
    ]
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn uniform_bar_matches_l_over_sigma_a() {
    let (lx, ly, lz, sigma) = (3.0, 0.5, 0.25, 5.8e7);
    let m = bar(4, lx, ly, lz);
    let sys = assemble_conduction(
        &m,
        &vec![sigma; m.n_tets()],
        &ends(&m, lx),
        ConductionOptions::default(),
    )
    .unwrap();
    let g = sys.conductance_matrix(&m).unwrap();
    let r_exact = lx / (sigma * ly * lz);
    let r = 1.0 / g.g[0][0];
    println!(
        "bar R = {r:e} vs {r_exact:e}, residual {:e}",
        g.max_residual
    );
    assert!(rel(r, r_exact) < EPS, "R {r} vs {r_exact}");
    assert!(g.max_rel_asymmetry() < 1e-12);
    assert!(g.max_rel_row_sum() < 1e-9);
    assert!(g.max_residual < 1e-12);

    // Operating point: J = sigma V / L uniform along +x, P = V^2 / R.
    let sol = sys.solve(&m, &[2.0, 0.0]).unwrap();
    for jt in &sol.j {
        assert!(rel(jt[0], sigma * 2.0 / lx) < EPS);
        assert!(jt[1].abs() < 1e-9 * jt[0].abs() && jt[2].abs() < 1e-9 * jt[0].abs());
    }
    assert!(rel(sol.power_volume, 4.0 / r_exact) < EPS);
    assert!(rel(sol.terminal_current[0], 2.0 / r_exact) < EPS);
    assert!(rel(sol.terminal_current[1], -2.0 / r_exact) < EPS);
    assert!(sol.power_rel_mismatch < 1e-9, "{}", sol.power_rel_mismatch);
    // Joule density = sigma |grad phi|^2 = sigma (V/L)^2 everywhere.
    for q in &sol.joule_density {
        assert!(rel(*q, sigma * (2.0 / lx) * (2.0 / lx)) < EPS);
    }
}

#[test]
fn two_materials_in_series_and_parallel() {
    let (lx, ly, lz) = (2.0, 1.0, 0.5);
    let (s1, s2) = (3.0, 0.07);
    let a = ly * lz;

    // Series: interface at x = lx/2 (a node plane of the n = 4 mesh).
    let m = bar(4, lx, ly, lz);
    let sigma: Vec<f64> = (0..m.n_tets())
        .map(|t| {
            if centroid(&m, t)[0] < 0.5 * lx {
                s1
            } else {
                s2
            }
        })
        .collect();
    let sys = assemble_conduction(&m, &sigma, &ends(&m, lx), ConductionOptions::default()).unwrap();
    let g = sys.conductance_matrix(&m).unwrap();
    let r_exact = 0.5 * lx / (s1 * a) + 0.5 * lx / (s2 * a);
    println!("series R = {:e} vs {r_exact:e}", 1.0 / g.g[0][0]);
    assert!(rel(1.0 / g.g[0][0], r_exact) < EPS);
    assert!(g.max_rel_asymmetry() < 1e-12);

    // Parallel: interface at y = ly/2.
    let sigma: Vec<f64> = (0..m.n_tets())
        .map(|t| {
            if centroid(&m, t)[1] < 0.5 * ly {
                s1
            } else {
                s2
            }
        })
        .collect();
    let sys = assemble_conduction(&m, &sigma, &ends(&m, lx), ConductionOptions::default()).unwrap();
    let g = sys.conductance_matrix(&m).unwrap();
    let g_exact = (s1 + s2) * 0.5 * a / lx;
    println!("parallel G = {:e} vs {g_exact:e}", g.g[0][0]);
    assert!(rel(g.g[0][0], g_exact) < EPS);
    let sol = sys.solve(&m, &[1.0, 0.0]).unwrap();
    assert!(sol.power_rel_mismatch < 1e-9, "{}", sol.power_rel_mismatch);
}

/// Radial spreading resistance of a square-pyramid sector (half-widths
/// `a = b = 1/2` at unit distance) between spherical caps `r₁ = 1`, `r₂ = 2`.
/// The side planes pass through the apex, so they are flux lines and the
/// exact potential is `∝ 1/r`.
#[test]
fn constriction_matches_radial_spreading_resistance() {
    let (a, r1, r2, sigma) = (0.5_f64, 1.0_f64, 2.0_f64, 2.5_f64);
    let omega = 4.0 * (a * a / (1.0 + 2.0 * a * a).sqrt()).atan();
    let r_exact = (1.0 / (sigma * omega)) * (1.0 / r1 - 1.0 / r2);

    let mut last = f64::NAN;
    for &n in &[8usize, 16] {
        let mut m = cube_tet_mesh(n, 1.0);
        let unit = m.nodes.clone();
        for (p, q) in m.nodes.iter_mut().zip(&unit) {
            let r = r1 + (r2 - r1) * q[0];
            let d = [1.0, a * (2.0 * q[1] - 1.0), a * (2.0 * q[2] - 1.0)];
            let nd = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            *p = [r * d[0] / nd, r * d[1] / nd, r * d[2] / nd];
        }
        let terms = vec![
            term(
                "inner",
                (0..m.n_nodes() as u32)
                    .filter(|&i| unit[i as usize][0] < 1e-12)
                    .collect(),
                None,
            ),
            term(
                "outer",
                (0..m.n_nodes() as u32)
                    .filter(|&i| unit[i as usize][0] > 1.0 - 1e-12)
                    .collect(),
                None,
            ),
        ];
        let sys = assemble_conduction(
            &m,
            &vec![sigma; m.n_tets()],
            &terms,
            ConductionOptions::default(),
        )
        .unwrap();
        let g = sys.conductance_matrix(&m).unwrap();
        let r = 1.0 / g.g[0][0];
        last = rel(r, r_exact);
        println!("n={n}: R = {r:.6e} vs {r_exact:.6e}, rel err {last:.3e}");
        let sol = sys.solve(&m, &[1.0, 0.0]).unwrap();
        assert!(sol.power_rel_mismatch < 1e-9, "{}", sol.power_rel_mismatch);
    }
    // P1 error is O(h^2): 3.0e-3 at n = 8, 7.6e-4 at n = 16 (ratio ~4).
    assert!(last < 2e-3, "constriction rel err {last}");
}

#[test]
fn three_terminal_network_is_symmetric_with_zero_row_sums() {
    let (lx, ly, lz) = (2.0, 1.0, 1.0);
    let m = bar(6, lx, ly, lz);
    let mut t = ends(&m, lx);
    t.push(term(
        "tap",
        nodes_where(&m, |p| {
            (p[0] - 0.5 * lx).abs() < 0.2 * lx && p[2] > lz * (1.0 - 1e-12)
        }),
        None,
    ));
    let sigma: Vec<f64> = (0..m.n_tets())
        .map(|t| 1.0 + 4.0 * centroid(&m, t)[1])
        .collect();
    let sys = assemble_conduction(&m, &sigma, &t, ConductionOptions::default()).unwrap();
    let g = sys.conductance_matrix(&m).unwrap();
    println!(
        "asym {:e} rowsum {:e}",
        g.max_rel_asymmetry(),
        g.max_rel_row_sum()
    );
    assert!(g.max_rel_asymmetry() < 1e-12);
    assert!(g.max_rel_row_sum() < 1e-9);
    assert!(g.g[0][2] < 0.0 && g.g[1][2] < 0.0 && g.g[2][2] > 0.0);
    assert_eq!(g.index_of("tap"), Some(2));

    let sol = sys.solve(&m, &[1.0, -0.5, 0.3]).unwrap();
    println!("power mismatch {:e}", sol.power_rel_mismatch);
    assert!(sol.power_rel_mismatch < 1e-9);
    let from_g: f64 = {
        let v = [1.0, -0.5, 0.3];
        (0..3)
            .map(|i| (0..3).map(|j| v[i] * g.g[i][j] * v[j]).sum::<f64>())
            .sum()
    };
    assert!(rel(sol.power_volume, from_g) < 1e-9);
    assert!(sol.terminal_current.iter().sum::<f64>().abs() < 1e-9 * sol.terminal_current[0].abs());
}

#[test]
fn twelve_decades_of_contrast_series_and_parallel() {
    let (lx, ly, lz) = (3.0, 1.0, 1.0);
    let a = ly * lz;
    let m = bar(6, lx, ly, lz);
    let (hi, lo) = (1.0, 1e-12);

    // Series hi | lo | hi: dominated by the 1e-12 slab.
    let sigma: Vec<f64> = (0..m.n_tets())
        .map(|t| {
            let x = centroid(&m, t)[0] / lx;
            if (1.0 / 3.0..2.0 / 3.0).contains(&x) {
                lo
            } else {
                hi
            }
        })
        .collect();
    let sys = assemble_conduction(&m, &sigma, &ends(&m, lx), ConductionOptions::default()).unwrap();
    let g = sys.conductance_matrix(&m).unwrap();
    let r_exact = (lx / 3.0) / (hi * a) * 2.0 + (lx / 3.0) / (lo * a);
    println!(
        "12-dec series: G = {:e} vs {:e}, residual {:e}",
        g.g[0][0],
        1.0 / r_exact,
        g.max_residual
    );
    assert!(rel(1.0 / g.g[0][0], r_exact) < 1e-8);
    assert!(g.max_residual < 1e-10);
    assert!(g.max_rel_asymmetry() < 1e-12);
    assert!(g.max_rel_row_sum() < 1e-6);

    // Parallel hi || lo (interface at y = ly/2).
    let sigma: Vec<f64> = (0..m.n_tets())
        .map(|t| {
            if centroid(&m, t)[1] < 0.5 * ly {
                hi
            } else {
                lo
            }
        })
        .collect();
    let sys = assemble_conduction(&m, &sigma, &ends(&m, lx), ConductionOptions::default()).unwrap();
    let g = sys.conductance_matrix(&m).unwrap();
    let g_exact = (hi + lo) * 0.5 * a / lx;
    println!("12-dec parallel: G = {:e} vs {g_exact:e}", g.g[0][0]);
    assert!(rel(g.g[0][0], g_exact) < 1e-9);
    assert!(g.max_residual < 1e-10);
    let sol = sys.solve(&m, &[1.0, 0.0]).unwrap();
    assert!(sol.residual < 1e-10);
    assert!(sol.power_rel_mismatch < 1e-6, "{}", sol.power_rel_mismatch);
}

#[test]
fn zero_sigma_region_is_dropped() {
    // Right half is an insulator (sigma = 0); terminals on x = 0 and the
    // interface plane x = lx/2. Nodes with x > lx/2 touch only dead tets.
    let (lx, ly, lz, s) = (2.0, 1.0, 1.0, 4.0);
    let m = bar(4, lx, ly, lz);
    let sigma: Vec<f64> = (0..m.n_tets())
        .map(|t| {
            if centroid(&m, t)[0] < 0.5 * lx {
                s
            } else {
                0.0
            }
        })
        .collect();
    let t = vec![
        term("a", nodes_where(&m, |p| p[0] < 1e-12), None),
        term(
            "b",
            nodes_where(&m, |p| (p[0] - 0.5 * lx).abs() < 1e-12),
            None,
        ),
    ];
    let sys = assemble_conduction(&m, &sigma, &t, ConductionOptions::default()).unwrap();
    let g = sys.conductance_matrix(&m).unwrap();
    assert!(rel(g.g[0][0], s * ly * lz / (0.5 * lx)) < EPS);
    let sol = sys.solve(&m, &[1.0, 0.0]).unwrap();
    let dead = nodes_where(&m, |p| p[0] > 0.5 * lx + 1e-12);
    assert!(dead.iter().all(|&n| sol.phi[n as usize] == 0.0));
    assert!(sol.power_rel_mismatch < 1e-9);
}

#[test]
fn r_ext_holds_a_conductor_at_the_analytic_divider_potential() {
    // Bar with 1 V at x = 0 and 0 V at x = L; the mid plane x = L/2 is one
    // equipotential conductor held to V_m = 0 through r_ext.
    let (lx, ly, lz, s) = (2.0, 1.0, 1.0, 3.0);
    let m = bar(4, lx, ly, lz);
    let r_half = 0.5 * lx / (s * ly * lz);
    for &k in &[1.0e3_f64, 1.0e9] {
        let r_ext = k * r_half;
        let mut t = ends(&m, lx);
        t.push(term(
            "mid",
            nodes_where(&m, |p| (p[0] - 0.5 * lx).abs() < 1e-12),
            Some(r_ext),
        ));
        let sys = assemble_conduction(&m, &vec![s; m.n_tets()], &t, ConductionOptions::default())
            .unwrap();

        let sol = sys.solve(&m, &[1.0, 0.0, 0.0]).unwrap();
        let (g1, g2, gx) = (1.0 / r_half, 1.0 / r_half, 1.0 / r_ext);
        let u_exact = g1 / (g1 + g2 + gx);
        let mid = t[2].nodes[0] as usize;
        println!("k={k:e}: u = {:.12e} vs {u_exact:.12e}", sol.phi[mid]);
        assert!(rel(sol.phi[mid], u_exact) < 1e-9);
        assert!(sol.power_rel_mismatch < 1e-8, "{}", sol.power_rel_mismatch);
        // Current into the holder: g (V_m - u) = -g u.
        assert!(rel(sol.terminal_current[2], -gx * u_exact) < 1e-8);

        // G of the network incl. the series resistor: Kron reduction.
        let g = sys.conductance_matrix(&m).unwrap();
        let den = g1 + g2 + gx;
        let g33 = gx - gx * gx / den;
        assert!(rel(g.g[2][2], g33) < 1e-8, "{} vs {g33}", g.g[2][2]);
        assert!(rel(g.g[0][2], -gx * g1 / den) < 1e-8);
        assert!(g.max_rel_asymmetry() < 1e-12);
        assert!(g.max_rel_row_sum() < 1e-8);
    }
}

#[test]
fn error_paths() {
    let m = bar(2, 1.0, 1.0, 1.0);
    let ok = ends(&m, 1.0);
    let o = ConductionOptions::default();
    let n = m.n_tets();
    assert!(matches!(
        assemble_conduction(&m, &vec![1.0; n - 1], &ok, o),
        Err(ElectrostaticError::ShapeMismatch(_))
    ));
    assert!(matches!(
        assemble_conduction(&m, &vec![-1.0; n], &ok, o),
        Err(ElectrostaticError::ShapeMismatch(_))
    ));
    assert!(matches!(
        assemble_conduction(&m, &vec![0.0; n], &ok, o),
        Err(ElectrostaticError::ShapeMismatch(_))
    ));
    let empty = vec![term("a", vec![], None), ok[1].clone()];
    assert!(matches!(
        assemble_conduction(&m, &vec![1.0; n], &empty, o),
        Err(ElectrostaticError::EmptyElectrode(_))
    ));
    let overlap = vec![ok[0].clone(), term("b", ok[0].nodes.clone(), None)];
    assert!(matches!(
        assemble_conduction(&m, &vec![1.0; n], &overlap, o),
        Err(ElectrostaticError::ShapeMismatch(_))
    ));
    let bad_r = vec![term("a", ok[0].nodes.clone(), Some(0.0)), ok[1].clone()];
    assert!(matches!(
        assemble_conduction(&m, &vec![1.0; n], &bad_r, o),
        Err(ElectrostaticError::ShapeMismatch(_))
    ));
    // Single terminal: G = [[0]] (nothing to drive current to).
    let one = vec![ok[0].clone()];
    let sys = assemble_conduction(&m, &vec![1.0; n], &one, o).unwrap();
    assert!(sys.conductance_matrix(&m).unwrap().g[0][0].abs() < 1e-12);
    // Wrong voltage count.
    let sys = assemble_conduction(&m, &vec![1.0; n], &ok, o).unwrap();
    assert!(sys.solve(&m, &[1.0]).is_err());
}

#[cfg(feature = "tensor")]
#[test]
fn meridian_annulus_resistance_and_current_balance() {
    use geode_core::analytic::waveguide::rect_tri_mesh;
    use geode_core::assembly::conduction::assemble_conduction_axisymmetric;
    // 32 radial by 4 axial cells (256 triangles), unpinned ends insulated.
    let (a, b, length, sigma) = (1.0_f64, 2.0_f64, 0.25, 3.0);
    let mut mesh = rect_tri_mesh(32, 4, b - a, length);
    for p in &mut mesh.nodes {
        p[0] += a;
    }
    let boundary = |radius| {
        mesh.nodes
            .iter()
            .enumerate()
            .filter(|(_, p)| p[0] == radius)
            .map(|(i, _)| i as u32)
            .collect()
    };
    let exact = (b / a).ln() / (std::f64::consts::TAU * sigma * length);
    for series in [None, Some(0.2)] {
        let terminals = [
            term("inner", boundary(a), series),
            term("outer", boundary(b), None),
        ];
        let sys = assemble_conduction_axisymmetric(
            &mesh,
            &vec![sigma; mesh.n_tris()],
            &terminals,
            Default::default(),
        )
        .unwrap();
        let (g, sol) = sys.conductance_matrix_with_first_solution(&mesh).unwrap();
        // Relative discretization tolerance 1e-4, including an optional series contact.
        assert!(rel(1.0 / g.g[0][0], exact + series.unwrap_or(0.0)) < 1e-4);
        let source = sol.terminal_current[0];
        assert!(rel(source, g.g[0][0]) < 1e-10);
        assert!(rel(-sol.terminal_current[1], source) < 1e-10);
        assert!(sol.power_rel_mismatch < 1e-10);
    }
}

#[test]
fn conductance_sensitivity_matches_all_three_terminal_differences_and_euler() {
    let mut m = bar(4, 2.0, 1.0, 1.0);
    // Break symmetry and regular spacing without moving the outer faces.
    for (i, p) in m.nodes.iter_mut().enumerate() {
        if p[0] > 0.0 && p[0] < 2.0 {
            p[0] += 0.06 * (i as f64).sin();
        }
    }
    let mut contacts = ends(&m, 2.0);
    contacts.push(term(
        "tap",
        nodes_where(&m, |p| p[2] == 1.0 && (p[0] - 1.0).abs() < 0.2),
        None,
    ));
    let labels: Vec<_> = (0..m.n_tets())
        .map(|t| Some((3.0 * centroid(&m, t)[1]) as usize))
        .collect();
    let sigma = [1.3, 3.1, 0.7];
    for series in [None, Some(0.4)] {
        contacts[0].r_ext = series;
        let assemble = |values: [f64; 3]| {
            let per_element: Vec<_> = labels.iter().map(|r| values[r.unwrap()]).collect();
            assemble_conduction(&m, &per_element, &contacts, ConductionOptions::default()).unwrap()
        };
        let sys = assemble(sigma);
        let result = sys.conductance_sensitivity(&m, &labels, 3).unwrap();
        let g = &result.matrix.g;
        assert_eq!(*g, sys.conductance_matrix(&m).unwrap().g);
        for k in 0..3 {
            let h = sigma[k] * 1e-5;
            let shifted = |delta| {
                let mut values = sigma;
                values[k] += delta;
                assemble(values).conductance_matrix(&m).unwrap().g
            };
            let plus = shifted(h);
            let minus = shifted(-h);
            for i in 0..3 {
                for j in 0..3 {
                    let fd = (plus[i][j] - minus[i][j]) / (2.0 * h);
                    let exact = result.dg_dsigma[k][i][j];
                    assert!(
                        rel(exact, fd) < 1e-6,
                        "{series:?} region {k} G[{i},{j}]: {exact} vs {fd}"
                    );
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                let field: f64 = (0..3).map(|k| sigma[k] * result.dg_dsigma[k][i][j]).sum();
                // Resistor drop under drive i is R G_0i.
                let resistor = series.unwrap_or(0.0) * g[0][i] * g[0][j];
                assert!((field + resistor - g[i][j]).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn interior_layer_sensitivity_requires_resolved_voltage_differences() {
    use geode_core::testing::mesh::box_mesh_with;

    // Five layers in series, or a three-layer bar in parallel with a uniform
    // bar sharing its two terminals. Only the center of the layered bar varies.
    for parallel in [false, true] {
        let nx = if parallel { 3 } else { 5 };
        let ny = if parallel { 3 } else { 1 };
        let mesh = box_mesh_with(
            [nx, ny, 1],
            [nx as f64, ny as f64, 1.0],
            [0.0; 3],
            |_, y, _| y != 1,
        );
        let mut terms = ends(&mesh, nx as f64);
        for weak in [1e-6, if parallel { 1e-16 } else { 1e-15 }] {
            let mut sigma = Vec::new();
            let mut regions = Vec::new();
            for t in 0..mesh.n_tets() {
                let [x, y, _] = centroid(&mesh, t);
                let layer = x.floor() as usize;
                let center = nx / 2;
                regions.push((y < 1.0 && layer == center).then_some(0));
                sigma.push(if y < 1.0 && layer.abs_diff(center) == 1 {
                    weak
                } else {
                    1.0
                });
            }
            for _ in 0..2 {
                terms.reverse();
                let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default())
                    .unwrap();
                let result = sys.conductance_sensitivity(&mesh, &regions, 1);
                if weak < 1e-14 {
                    let error = result.unwrap_err();
                    assert!(
                        matches!(error, ElectrostaticError::NotConverged(_))
                            && error.to_string().contains("unresolved conduct"),
                        "{error}"
                    );
                } else {
                    let result = result.unwrap();
                    // Unit cross section and center-layer length: the transfer
                    // derivative is minus the squared current in the layered bar,
                    // independent of current through the parallel branch.
                    let branch_r = (nx - 2) as f64 + 2.0 / weak;
                    let expected = -1.0 / (branch_r * branch_r);
                    let transfer = result.dg_dsigma[0][0][1];
                    assert!(rel(transfer, expected) < 1e-7, "{transfer} vs {expected}");
                    if !parallel {
                        let dr = -result.dg_dsigma[0][0][0] / result.matrix.g[0][0].powi(2);
                        assert!(rel(dr, -1.0) < 1e-7, "dR/dσ = {dr}");
                    }
                }
            }
        }
    }
}

#[test]
fn layered_bar_single_solve_matches_matrix_operating_point() {
    let mut mesh = geode_core::testing::mesh::box_mesh([48, 1, 1], [6.0, 1.0, 1.0]);
    for point in &mut mesh.nodes {
        *point = point.map(|x| x * 0.001);
    }
    let sigma: Vec<_> = (0..mesh.n_tets())
        .map(|t| match (centroid(&mesh, t)[0] / 0.001) as usize {
            1 | 3 => 1e-6,
            _ => 1e7,
        })
        .collect();
    let terminals = ends(&mesh, 0.006);
    let system =
        assemble_conduction(&mesh, &sigma, &terminals, ConductionOptions::default()).unwrap();
    let (_, first) = system
        .conductance_matrix_with_first_solution(&mesh)
        .unwrap();
    let g_expected = 0.001 / (2.0 / 1e-6 + 4.0 / 1e7);
    for (voltages, drive) in [([1.0, 0.0], 1.0), ([4.0, 2.0], 2.0), ([4.0, 4.0], 0.0)] {
        let result = system.solve(&mesh, &voltages).unwrap();
        for (current, unit_current) in result.terminal_current.iter().zip(&first.terminal_current) {
            assert!((current - drive * unit_current).abs() < EPS * g_expected);
        }
        assert!((result.terminal_current[0] - drive * g_expected).abs() < EPS * g_expected);
        assert!((result.power_volume - drive * drive * g_expected).abs() < EPS * g_expected);
    }
}

#[test]
fn unresolved_contact_reactions_reject_all_conduction_routes() {
    let mesh = geode_core::testing::mesh::box_mesh([12, 1, 1], [3.0, 1.0, 1.0]);
    let mut terms = ends(&mesh, 3.0);
    let sigma: Vec<_> = (0..mesh.n_tets())
        .map(|t| {
            if (1.0..2.0).contains(&centroid(&mesh, t)[0]) {
                1e-80
            } else {
                1.0
            }
        })
        .collect();
    let design: Vec<_> = (0..mesh.n_tets())
        .map(|t| (centroid(&mesh, t)[0] > 2.0).then_some(0))
        .collect();
    for drive_on_a in [[1.0, 0.0], [0.0, 1.0]] {
        let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
        for error in [
            sys.solve(&mesh, &drive_on_a).unwrap_err(),
            sys.conductance_matrix(&mesh).unwrap_err(),
            sys.conductance_matrix_with_first_solution(&mesh)
                .unwrap_err(),
            sys.conductance_sensitivity(&mesh, &design, 1).unwrap_err(),
            sys.conductance_sensitivity_for_resistance(&mesh, &design, 1)
                .unwrap_err(),
        ] {
            assert!(
                matches!(error, ElectrostaticError::NotConverged(_)),
                "{error}"
            );
        }
        terms.reverse();
    }
}

#[test]
fn unresolved_branch_rejects_matrix_even_with_an_independent_design_region() {
    let mesh = geode_core::testing::mesh::box_mesh([192, 1, 1], [6.0, 1.0, 1.0]);
    let terminals =
        [0.0, 5.0, 6.0].map(|x| term(&x.to_string(), nodes_where(&mesh, |p| p[0] == x), None));
    let sigma: Vec<_> = (0..mesh.n_tets())
        .map(|t| match centroid(&mesh, t)[0] as usize {
            1 | 3 => 1e-6,
            5 => 1.0,
            _ => 1e7,
        })
        .collect();
    let regions: Vec<_> = sigma.iter().map(|&s| (s == 1.0).then_some(0)).collect();
    let system =
        assemble_conduction(&mesh, &sigma, &terminals, ConductionOptions::default()).unwrap();
    for error in [
        system.conductance_matrix(&mesh).unwrap_err(),
        system
            .conductance_matrix_with_first_solution(&mesh)
            .unwrap_err(),
        system
            .conductance_sensitivity(&mesh, &regions, 1)
            .unwrap_err(),
        system.solve(&mesh, &[1.0, 0.0, 0.0]).unwrap_err(),
    ] {
        assert!(
            matches!(error, ElectrostaticError::NotConverged(_)),
            "{error}"
        );
    }

    // The self-heating path assembles this mesh in metres. Equal biases
    // on the first two contacts put the stalled branch at constant voltage.
    let mut si = mesh.clone();
    for p in &mut si.nodes {
        *p = p.map(|x| x * 1e-3);
    }
    let system =
        assemble_conduction(&si, &sigma, &terminals, ConductionOptions::default()).unwrap();
    for v in [[0.0, 0.0, 1.0], [0.0; 3], [1.0, 1.0, 0.0]] {
        let point = system.solve(&si, &v).unwrap();
        let current = 1e-3 * (v[2] - v[1]);
        for (actual, expected) in point.terminal_current.iter().zip([0.0, -current, current]) {
            assert!((actual - expected).abs() < 1e-13);
        }
        assert!((point.power_volume - current * (v[2] - v[1])).abs() < 1e-13);
    }
}

#[test]
fn resistive_design_layer_depends_on_neighboring_conductor_field() {
    use geode_core::testing::mesh::box_mesh_with;

    // Two parallel bars share only their pinned end faces. The design
    // parameter is the FIRST weak layer, whose own voltage drop is large.
    for (nx, thickness, weak) in [
        (5, 1.0, 1e-6),
        (5, 0.1, 1e-6),
        (5, 1.0, 1e-16),
        (5, 0.1, 1e-16),
        // Refine only along the bar. The middle conductor can drift even
        // when each individual link to the terminals passes the anchoring test.
        (160, 1.0, 1e-13),
    ] {
        let mesh = box_mesh_with([nx, 3, 1], [5.0, 3.0, thickness], [0.0; 3], |_, y, _| {
            y != 1
        });
        let mut terms = ends(&mesh, 5.0);
        let mut sigma = Vec::new();
        let mut design = Vec::new();
        let mut uniform = Vec::new();
        for t in 0..mesh.n_tets() {
            let [x, y, _] = centroid(&mesh, t);
            let layer = x.floor() as usize;
            sigma.push(if y < 1.0 && (layer == 1 || layer == 3) {
                weak
            } else {
                1.0
            });
            design.push((y < 1.0 && layer == 1).then_some(0));
            uniform.push((y > 2.0).then_some(0));
        }
        for _ in 0..2 {
            terms.reverse();
            let sys =
                assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
            let result = sys.conductance_sensitivity(&mesh, &design, 1);
            // Each branch's conductance is its cross section divided by Σ L/σ.
            let transfer = -thickness / (3.0 * weak + 2.0_f64).powi(2);
            let resistance = 1.0 / (thickness * (0.2 + 1.0 / (3.0 + 2.0 / weak)));
            match result {
                Ok(result) => {
                    let dg = result.dg_dsigma[0][0][1];
                    assert!(
                        rel(dg, transfer) < 1e-7,
                        "weak={weak}, dG01/dσ={dg}, expected {transfer}"
                    );
                    let dr = -result.dg_dsigma[0][0][0] / result.matrix.g[0][0].powi(2);
                    assert!(rel(dr, transfer * resistance * resistance) < 1e-7);
                }
                Err(ElectrostaticError::NotConverged(msg)) if weak <= 1e-13 => {
                    assert!(msg.contains("unresolved conduct"), "{msg}");
                }
                Err(error) => panic!("{error}"),
            }
            // The uniform bar's gradient can be resolved independently,
            // but the result also includes the matrix for both branches.
            let independent = sys.conductance_sensitivity(&mesh, &uniform, 1);
            match sys.conductance_matrix(&mesh) {
                Ok(plain) => {
                    let independent = independent.unwrap();
                    assert_eq!(independent.matrix.g, plain.g);
                    let dg = independent.dg_dsigma[0][0][1];
                    let tolerance = 1e-12_f64.max(f64::EPSILON * (nx * nx) as f64);
                    assert!(
                        rel(dg, -0.2 * thickness) < tolerance,
                        "nx={nx}, weak={weak}, uniform dG01/dσ={dg}"
                    );
                }
                Err(ElectrostaticError::NotConverged(_)) if weak <= 1e-13 => {
                    assert!(matches!(
                        independent,
                        Err(ElectrostaticError::NotConverged(_))
                    ));
                }
                Err(error) => panic!("{error}"),
            }
        }
    }
}

#[test]
fn balanced_bridge_sensitivity_accepts_zero_field_under_some_drives() {
    for cells in [1, 2] {
        check_bridge(cells);
    }
}

/// Five-arm Wheatstone bridge (a--c, c--b, a--d, d--b, c--d) of unit
/// cubes, with `cells[k]` axial cells in arm `k`. Contacts c and d have R = 1.
fn bridge(cells: [usize; 5]) -> (TetMesh, [ConductionTerminal; 4]) {
    use geode_core::testing::mesh::box_mesh_with;
    let mut mesh = TetMesh {
        nodes: Vec::new(),
        tets: Vec::new(),
        physical_groups: Default::default(),
    };
    let mut terms = [
        term("a", Vec::new(), None),
        term("b", Vec::new(), None),
        term("c", Vec::new(), Some(1.0)),
        term("d", Vec::new(), Some(1.0)),
    ];
    for (arm, (left, right)) in [(0, 2), (2, 1), (0, 3), (3, 1), (2, 3)]
        .into_iter()
        .enumerate()
    {
        let cube = box_mesh_with([cells[arm], 1, 1], [1.0; 3], [0.0; 3], |_, _, _| true);
        let offset = mesh.nodes.len() as u32;
        for (node, &[x, y, z]) in cube.nodes.iter().enumerate() {
            mesh.nodes.push([x, y + 2.0 * arm as f64, z]);
            if x == 0.0 || x == 1.0 {
                let terminal = if x == 0.0 { left } else { right };
                terms[terminal].nodes.push(offset + node as u32);
            }
        }
        mesh.tets
            .extend(cube.tets.iter().map(|t| t.map(|v| v + offset)));
    }
    (mesh, terms)
}

#[test]
fn unequal_refinement_keeps_the_balanced_bridge_gradient() {
    for cells in [[2, 1, 1, 1, 1], [3; 5], [2, 1, 1, 1, 7]] {
        let (mesh, terms) = bridge(cells);
        let first = 6 * cells[..4].iter().sum::<usize>();
        let labels: Vec<_> = (0..mesh.n_tets())
            .map(|t| (t >= first).then_some(0))
            .collect();
        let sigma = vec![1.0; mesh.n_tets()];
        let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
        let result = sys.conductance_sensitivity(&mesh, &labels, 1).unwrap();
        let drop = [0.0, 0.0, 0.2, -0.2];
        for i in 0..4 {
            for j in 0..4 {
                let actual = result.dg_dsigma[0][i][j];
                let expected = drop[i] * drop[j];
                assert!(
                    (actual - expected).abs() < 1e-13,
                    "{cells:?} G[{i}][{j}]: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn interior_design_cell_keeps_the_sign_behind_contact_cancellation() {
    let (mut mesh, terms) = bridge([1, 1, 1, 1, 3]);
    for node in &mut mesh.nodes[..8] {
        node[2] /= 16384.0;
    }
    // Arm c--d starts at tet 24, six tets per cell: take its middle cell.
    let labels: Vec<_> = (0..mesh.n_tets())
        .map(|t| (30..36).contains(&t).then_some(0))
        .collect();
    assert!((30..36).all(|t| (centroid(&mesh, t)[0] - 0.5).abs() < 1.0 / 6.0));
    for w in [1e-9, 1e-6] {
        let mut sigma = vec![1.0; mesh.n_tets()];
        sigma[..6].fill(16384.0 * (1.0 + w));
        let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
        let result = sys.conductance_sensitivity(&mesh, &labels, 1).unwrap();
        let expected = 2.0 * w / (15.0 + 4.0 * w).powi(2);
        let actual = result.dg_dsigma[0][0][2];
        assert!(
            rel(actual, expected) < 1e-6,
            "w={w}: {actual} vs {expected}"
        );
    }
}

#[test]
fn weak_series_layer_is_resolved_or_reported_as_underflow() {
    let mesh = bar(2, 2.0, 1.0, 1.0);
    let labels: Vec<_> = (0..mesh.n_tets())
        .map(|t| (centroid(&mesh, t)[0] < 1.0).then_some(0))
        .collect();
    let mut terms = ends(&mesh, 2.0);
    for weak in [1e-140, 1e-162] {
        let sigma: Vec<_> = labels
            .iter()
            .map(|r| if r.is_some() { 1.0 } else { weak })
            .collect();
        for _ in 0..2 {
            terms.reverse();
            let sys =
                assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
            let result = sys.conductance_sensitivity(&mesh, &labels, 1);
            if weak > 1e-150 {
                // R = 1 + 1/weak, so dR/dsigma of the strong layer is -1.
                let result = result.unwrap();
                let g = result.matrix.g[0][0];
                let dr = -result.dg_dsigma[0][0][0] / g / g;
                assert!(rel(dr, -1.0) < 1e-9, "{dr}");
            } else {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("energy underflow"), "{error}");
            }
        }
    }
}

fn check_bridge(cells: usize) {
    use geode_core::testing::mesh::box_mesh_with;
    // Five unit cubes realize unit-conductance branches. Only the terminal
    // constraints connect the branches, and contacts c and d each have R = 1.
    let branches = [(0, 2), (2, 1), (0, 3), (3, 1), (2, 3)];
    let mut mesh = TetMesh {
        nodes: Vec::new(),
        tets: Vec::new(),
        physical_groups: Default::default(),
    };
    let mut terms = [
        term("a", Vec::new(), None),
        term("b", Vec::new(), None),
        term("c", Vec::new(), Some(1.0)),
        term("d", Vec::new(), Some(1.0)),
    ];
    let mut regions = Vec::new();
    for (branch, (left, right)) in branches.into_iter().enumerate() {
        let cube = box_mesh_with([cells, 1, 1], [1.0; 3], [0.0; 3], |_, _, _| true);
        let offset = mesh.nodes.len() as u32;
        for (node, &[x, y, z]) in cube.nodes.iter().enumerate() {
            mesh.nodes.push([x, y + 2.0 * branch as f64, z]);
            if x != 0.0 && x != 1.0 {
                continue;
            }
            let terminal = if x == 0.0 { left } else { right };
            terms[terminal].nodes.push(offset + node as u32);
        }
        for tet in cube.tets {
            mesh.tets.push(tet.map(|node| node + offset));
            regions.push(Some(usize::from(branch == 4)));
        }
    }

    let sigma = vec![1.0; mesh.n_tets()];
    let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
    let result = sys.conductance_sensitivity(&mesh, &regions, 2).unwrap();
    // Rows give the internal contact potentials for each of the four drives.
    // For c and d, solve 4u_c - u_d = V_a + V_b + V_c and its counterpart.
    let u = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0 / 3.0, 1.0 / 3.0, 4.0 / 15.0, 1.0 / 15.0],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 15.0, 4.0 / 15.0],
    ];
    for (r, branches) in [&branches[..4], &branches[4..]].into_iter().enumerate() {
        for i in 0..4 {
            for j in 0..4 {
                let expected: f64 = branches
                    .iter()
                    .map(|&(a, b)| (u[a][i] - u[b][i]) * (u[a][j] - u[b][j]))
                    .sum();
                let actual = result.dg_dsigma[r][i][j];
                assert!(
                    (actual - expected).abs() < 1e-13,
                    "region {r}, G[{i}][{j}]: {actual} vs {expected}"
                );
            }
        }
    }
    if cells == 2 {
        return;
    }

    // Preserve the nominal conductance while making cancellation in
    // the fixed arm larger than the imbalance signal.
    let mut thin = mesh.clone();
    for node in &mut thin.nodes[..8] {
        node[2] /= 16384.0;
    }
    // Contact cancellation in the reduced equations must not reach the
    // derivatives: the exact values follow from the c--d voltage drop.
    for w in [0.0, 1e-8] {
        let mut material = sigma.clone();
        material[..6].fill(16384.0 * (1.0 + w));
        let system =
            assemble_conduction(&thin, &material, &terms, ConductionOptions::default()).unwrap();
        let labels: Vec<_> = regions
            .iter()
            .map(|&r| (r == Some(1)).then_some(0))
            .collect();
        let result = system.conductance_sensitivity(&thin, &labels, 1).unwrap();
        let det = 15.0 + 4.0 * w;
        let drop = [2.0 * w / det, -w / det, 3.0 / det, -(3.0 + w) / det];
        for i in 0..4 {
            for j in 0..4 {
                let actual = result.dg_dsigma[0][i][j];
                let expected = drop[i] * drop[j];
                assert!(
                    (actual - expected).abs() < 1e-15,
                    "w={w}, G[{i}][{j}]: {actual} vs {expected}"
                );
            }
        }
    }

    // Add a sub-ulp parallel arm to a--c. It changes the bridge drop
    // under drive a by 2w/(15+4w), even if assembly rounds it away.
    let offset = mesh.nodes.len() as u32;
    let cube = bar(1, 1.0, 1.0, 1.0);
    for (node, &[x, y, z]) in cube.nodes.iter().enumerate() {
        mesh.nodes.push([x, y + 10.0, z]);
        terms[if x == 0.0 { 0 } else { 2 }]
            .nodes
            .push(offset + node as u32);
    }
    let fixed = sigma.len();
    let mut sigma = sigma;
    for tet in cube.tets {
        mesh.tets.push(tet.map(|v| v + offset));
        regions.push(None);
        sigma.push(1e-16);
    }
    let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
    // Assembly would round this arm away; the refined residual keeps it.
    let tiny = sys.conductance_sensitivity(&mesh, &regions, 2).unwrap();
    let expected = 6.0 * 1e-16 / 225.0;
    assert!(rel(tiny.dg_dsigma[1][0][2], expected) < 1e-9);

    // Moving the balanced c,d potentials above 0.5 V under drive a
    // activates complement recovery. Drives c and d have opposing fields
    // much larger than the imbalance from the sub-ulp parallel arm.
    let mut strong_arms = sigma.clone();
    strong_arms[..6].fill(3.0);
    strong_arms[12..18].fill(3.0);
    let sys =
        assemble_conduction(&mesh, &strong_arms, &terms, ConductionOptions::default()).unwrap();
    let result = sys.conductance_sensitivity(&mesh, &regions, 2).unwrap();
    let expected = 10.0 * 1e-16 / 35.0_f64.powi(2);
    assert!(rel(result.dg_dsigma[1][0][2], expected) < 1e-9);

    // When that arm is resolvable, recover the positive transfer derivative.
    let w = 1e-3;
    sigma[fixed..].fill(w);
    let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
    let result = sys.conductance_sensitivity(&mesh, &regions, 2).unwrap();
    let expected = 6.0 * w / (15.0 + 4.0 * w).powi(2);
    assert!(rel(result.dg_dsigma[1][0][2], expected) < 1e-9);
}

/// Disjoint `length`×1×1 bars along x, one per `(left, right)` terminal pair.
fn bars<const N: usize>(
    cells: usize,
    length: f64,
    ends: &[(usize, usize)],
    mut terms: [ConductionTerminal; N],
) -> (TetMesh, [ConductionTerminal; N]) {
    use geode_core::testing::mesh::box_mesh;
    let mut mesh = TetMesh {
        nodes: Vec::new(),
        tets: Vec::new(),
        physical_groups: Default::default(),
    };
    for (bar, &(left, right)) in ends.iter().enumerate() {
        let part = box_mesh([cells, 1, 1], [length, 1.0, 1.0]);
        let offset = mesh.nodes.len() as u32;
        for (node, &[x, y, z]) in part.nodes.iter().enumerate() {
            mesh.nodes.push([x, y + 2.0 * bar as f64, z]);
            if x == 0.0 || x == length {
                let terminal = if x == 0.0 { left } else { right };
                terms[terminal].nodes.push(offset + node as u32);
            }
        }
        mesh.tets
            .extend(part.tets.iter().map(|t| t.map(|v| v + offset)));
    }
    (mesh, terms)
}

#[test]
fn a_strong_branch_does_not_certify_a_lost_field_in_another() {
    // Bars 0 and 1 join a and b in parallel; bar 2 joins b and c. The
    // design is bar 0's first cell plus bar 2, which has no field under a.
    for r_b in [None, Some(1e-3)] {
        for weak in [1e-16, 1e-32, 1e-33] {
            let (mesh, mut terms) = bars(
                2,
                2.0,
                &[(0, 1), (0, 1), (1, 2)],
                [
                    term("a", Vec::new(), Some(2.0)),
                    term("b", Vec::new(), r_b),
                    term("c", Vec::new(), None),
                ],
            );
            let mut sigma = vec![1.0; mesh.n_tets()];
            sigma[6..12].fill(weak);
            let labels: Vec<_> = (0..mesh.n_tets())
                .map(|t| (!(6..24).contains(&t)).then_some(0))
                .collect();
            for _ in 0..2 {
                terms.reverse();
                let a = terms.iter().position(|t| t.name == "a").unwrap();
                let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default())
                    .unwrap();
                match sys.conductance_sensitivity(&mesh, &labels, 1) {
                    Ok(result) => {
                        assert!(weak > 1e-20, "weak={weak} must be unresolved");
                        if r_b.is_none() {
                            let parallel = 1.0 / (1.0 / (1.0 + 1.0 / weak) + 0.5);
                            let drop = parallel / (parallel + 2.0) / (1.0 + 1.0 / weak);
                            let actual = result.dg_dsigma[0][a][a];
                            assert!(rel(actual, drop * drop) < 1e-7, "{actual}");
                        }
                    }
                    Err(ElectrostaticError::NotConverged(msg)) => {
                        assert!(weak < 1e-20, "{msg}");
                        assert!(msg.contains("unresolved conduct"), "{msg}");
                    }
                    Err(error) => panic!("{error}"),
                }
            }
        }
    }
}

#[test]
fn a_bias_on_an_isolated_conductor_does_not_stall_refinement() {
    let (mesh, terms) = bars(
        10,
        1.0,
        &[(0, 1), (2, 3)],
        ["a", "b", "c", "d"].map(|name| term(name, Vec::new(), None)),
    );
    let sigma = 5.8e7;
    let sys = assemble_conduction(
        &mesh,
        &vec![sigma; mesh.n_tets()],
        &terms,
        ConductionOptions::default(),
    )
    .unwrap();
    let delta = 2.0_f64.powi(-44);
    let current = sigma * delta;
    for bias in [0.0, -48.0, 48.0] {
        for (v, i) in [
            ([1.0 + delta, 1.0, bias, bias], current),
            ([1.0, 1.0 + delta, bias, bias], -current),
        ] {
            let solution = sys.solve(&mesh, &v).unwrap();
            assert!(rel(solution.terminal_current[0], i) < 1e-10);
            assert!(rel(solution.terminal_current[1], -i) < 1e-10);
            assert_eq!(&solution.terminal_current[2..], &[0.0, 0.0]);
            assert!(rel(solution.power_volume, current * delta) < 1e-10);
        }
    }
}

#[test]
fn a_separate_strip_does_not_certify_a_lost_blind_arm_field() {
    use geode_core::testing::mesh::{box_mesh, box_mesh_with};
    // A 50-row blind arm on a uniform conductor from a to b, plus a
    // separate strip from b to c. Design: the arm's tip and the strip.
    let mut mesh = box_mesh_with([3, 50, 1], [3.0, 50.0, 1.0], [0.0; 3], |x, y, _| {
        y == 0 || x == 1
    });
    let mut terms = [
        term("a", nodes_where(&mesh, |p| p[0] == 0.0), None),
        term("b", nodes_where(&mesh, |p| p[0] == 3.0), None),
        term("c", Vec::new(), None),
    ];
    let main = mesh.n_tets();
    let mut labels: Vec<_> = (0..main)
        .map(|t| (centroid(&mesh, t)[1] > 49.0).then_some(0))
        .collect();
    let strip = box_mesh([1, 1, 1], [1.0, 1.0, 1.0]);
    let offset = mesh.nodes.len() as u32;
    for (node, &[x, y, z]) in strip.nodes.iter().enumerate() {
        mesh.nodes.push([x, y, z + 3.0]);
        terms[if x == 0.0 { 1 } else { 2 }]
            .nodes
            .push(offset + node as u32);
    }
    mesh.tets
        .extend(strip.tets.iter().map(|t| t.map(|v| v + offset)));
    labels.resize(mesh.n_tets(), Some(0));
    let sigma = vec![1.0; mesh.n_tets()];
    let sys = assemble_conduction(&mesh, &sigma, &terms, ConductionOptions::default()).unwrap();
    let error = sys
        .conductance_sensitivity(&mesh, &labels, 1)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("unresolved conductivity sensitivity"),
        "{error}"
    );
}
