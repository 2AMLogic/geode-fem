//! 2-D electrostatic oracles and error-path checks (issue #1362).
//!
//! Validates `geode_core::assembly::electrostatic_2d` against closed forms,
//! held to the same bars as the 3-D `electrostatic_capacitance.rs`:
//!
//! 1. **Parallel plate** — `C/L = ε₀ε_r w/d`, uniform `E` recovered to
//!    roundoff on a structured mesh.
//! 2. **Coax** — `C/L = 2πε₀ε_r / ln(b/a)`, rel err ≤ 1%, ~O(h²) convergence.
//! 3. **Uniform `ρ` between grounded plates** — `φ = ρ y (d−y) / (2ε)`.
//!
//! Inverse tripwires (wrong `ε_r`, coarse mesh) must FAIL the 1% bar; bad
//! input returns `Err` and never panics.

use std::f64::consts::PI;

use geode_core::analytic::waveguide::TriMesh;
use geode_core::assembly::electrostatic::{EPS_0, Electrode, ElectrostaticError};
use geode_core::assembly::electrostatic_2d::{
    Geometry2d, assemble_electrostatic_2d, assemble_electrostatic_2d_with_geometry,
    assemble_electrostatic_axisymmetric, extract_capacitance_2d, recover_e_field_2d,
    tri_p1_local_2d, validate_mesh_2d,
};

fn electrode(name: &str, nodes: Vec<u32>, voltage: f64) -> Electrode {
    Electrode {
        name: name.into(),
        nodes,
        voltage,
    }
}

/// Structured `[0,w]×[0,d]` grid, `nx × ny` cells, each split into two
/// triangles. Node `(i, j)` has index `j*(nx+1) + i`.
fn rect_mesh(w: f64, d: f64, nx: usize, ny: usize) -> TriMesh {
    let mut nodes = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            nodes.push([w * i as f64 / nx as f64, d * j as f64 / ny as f64]);
        }
    }
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut tris = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh { nodes, tris }
}

fn row(nx: usize, j: usize) -> Vec<u32> {
    (0..=nx).map(|i| (j * (nx + 1) + i) as u32).collect()
}

struct Coax {
    mesh: TriMesh,
    inner: Vec<u32>,
    outer: Vec<u32>,
}

/// Annulus `a ≤ r ≤ b`, `n_theta` azimuthal × `n_r` radial cells.
fn coax_mesh(a: f64, b: f64, n_theta: usize, n_r: usize) -> Coax {
    let mut nodes = Vec::new();
    for k in 0..=n_r {
        let r = a + (b - a) * k as f64 / n_r as f64;
        for m in 0..n_theta {
            let th = 2.0 * PI * m as f64 / n_theta as f64;
            nodes.push([r * th.cos(), r * th.sin()]);
        }
    }
    let id = |k: usize, m: usize| (k * n_theta + m % n_theta) as u32;
    let mut tris = Vec::new();
    for k in 0..n_r {
        for m in 0..n_theta {
            tris.push([id(k, m), id(k + 1, m), id(k + 1, m + 1)]);
            tris.push([id(k, m), id(k + 1, m + 1), id(k, m + 1)]);
        }
    }
    let inner = (0..n_theta).map(|m| id(0, m)).collect();
    let outer = (0..n_theta).map(|m| id(n_r, m)).collect();
    Coax {
        mesh: TriMesh { nodes, tris },
        inner,
        outer,
    }
}

fn coax_c(a: f64, b: f64, n_theta: usize, n_r: usize, eps_r_val: f64) -> f64 {
    let fx = coax_mesh(a, b, n_theta, n_r);
    let n = fx.mesh.n_tris();
    let cond = [electrode("inner", fx.inner.clone(), 1.0)];
    let sys = assemble_electrostatic_2d(
        &fx.mesh,
        &vec![eps_r_val; n],
        &vec![0.0; n],
        &cond,
        &fx.outer,
    )
    .unwrap();
    extract_capacitance_2d(&sys, &cond, &fx.outer).unwrap().c[0][0]
}

fn coax_exact(a: f64, b: f64) -> f64 {
    2.0 * PI * EPS_0 / (b / a).ln()
}

#[test]
fn oracle_parallel_plate_exact_and_uniform_field() {
    let (w, d, eps_r_val) = (3.0, 0.5, 4.0);
    let (nx, ny) = (6, 5);
    let mesh = rect_mesh(w, d, nx, ny);
    let n = mesh.n_tris();
    let top = electrode("top", row(nx, ny), 1.0);
    let ground = row(nx, 0);
    let sys = assemble_electrostatic_2d(
        &mesh,
        &vec![eps_r_val; n],
        &vec![0.0; n],
        std::slice::from_ref(&top),
        &ground,
    )
    .unwrap();

    let cm = extract_capacitance_2d(&sys, std::slice::from_ref(&top), &ground).unwrap();
    let exact = EPS_0 * eps_r_val * w / d;
    let rel = (cm.c[0][0] - exact).abs() / exact;
    assert!(rel < 1e-10, "plate C rel err {rel}");
    assert!(cm.get("top", "top").is_some());

    // Forward solve at 1 V: phi = y/d, E = (0, -1/d) on every triangle.
    let phi = sys.solve().unwrap();
    let e = recover_e_field_2d(&mesh, &phi).unwrap();
    assert_eq!(e.len(), n);
    for ev in &e {
        assert!(ev[0].abs() < 1e-9 / d, "Ex = {}", ev[0]);
        assert!((ev[1] + 1.0 / d).abs() < 1e-9 / d, "Ey = {}", ev[1]);
    }
}

#[test]
fn oracle_coax_within_one_percent() {
    let (a, b) = (1.0, 2.5);
    let c = coax_c(a, b, 128, 8, 1.0);
    let rel = (c - coax_exact(a, b)).abs() / coax_exact(a, b);
    eprintln!("2-D coax rel err = {:.4}%", rel * 100.0);
    assert!(rel < 0.01, "coax C/L rel err {rel} exceeds 1% bar");
    // eps_r scales linearly.
    let c3 = coax_c(a, b, 128, 8, 3.0);
    assert!((c3 / c - 3.0).abs() < 1e-9);
}

#[test]
fn coax_converges_second_order() {
    let (a, b) = (1.0, 2.5);
    let exact = coax_exact(a, b);
    let e1 = (coax_c(a, b, 16, 2, 1.0) - exact).abs() / exact;
    let e2 = (coax_c(a, b, 32, 4, 1.0) - exact).abs() / exact;
    let e3 = (coax_c(a, b, 64, 8, 1.0) - exact).abs() / exact;
    eprintln!("coax errs {e1:.3e} {e2:.3e} {e3:.3e}");
    let order = (e2 / e3).log2();
    assert!(e1 > e2 && e2 > e3, "not monotone: {e1} {e2} {e3}");
    assert!((1.7..2.5).contains(&order), "observed order {order}");
}

#[test]
fn tripwire_wrong_epsilon_fails_the_bar() {
    let (a, b) = (1.0, 2.5);
    // Solver run with eps_r = 2 compared to the vacuum oracle must fail 1%.
    let c = coax_c(a, b, 128, 8, 2.0);
    let rel = (c - coax_exact(a, b)).abs() / coax_exact(a, b);
    assert!(rel > 0.01, "wrong-eps tripwire did not bite (rel {rel})");
}

#[test]
fn tripwire_coarse_mesh_fails_the_bar() {
    let (a, b) = (1.0, 2.5);
    let c = coax_c(a, b, 6, 1, 1.0);
    let rel = (c - coax_exact(a, b)).abs() / coax_exact(a, b);
    assert!(rel > 0.01, "coarse-mesh tripwire did not bite (rel {rel})");
}

#[test]
fn uniform_charge_between_grounded_plates_matches_closed_form() {
    let (w, d, eps_r_val, rho0) = (2.0, 1.0, 2.5, 1.0e-9);
    let (nx, ny) = (4, 8);
    let mesh = rect_mesh(w, d, nx, ny);
    let n = mesh.n_tris();
    let mut ground = row(nx, 0);
    ground.extend(row(nx, ny));
    let sys = assemble_electrostatic_2d(&mesh, &vec![eps_r_val; n], &vec![rho0; n], &[], &ground)
        .unwrap();
    let phi = sys.solve().unwrap();
    let eps = EPS_0 * eps_r_val;
    let scale = rho0 * d * d / (8.0 * eps);
    for (g, p) in mesh.nodes.iter().zip(&phi) {
        let y = g[1];
        let exact = rho0 * y * (d - y) / (2.0 * eps);
        assert!(
            (p - exact).abs() < 1e-9 * scale,
            "phi({y}) = {p} vs {exact}"
        );
    }
}

#[test]
fn two_conductor_maxwell_structure_and_symmetry() {
    let (w, d) = (2.0, 1.0);
    let (nx, ny) = (6, 6);
    let mesh = rect_mesh(w, d, nx, ny);
    let n = mesh.n_tris();
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let conds = [
        electrode("top", row(nx, ny), 1.0),
        electrode("bottom", row(nx, 0), 1.0),
    ];
    let ground: Vec<u32> = (1..ny).flat_map(|j| [id(0, j), id(nx, j)]).collect();
    let sys =
        assemble_electrostatic_2d(&mesh, &vec![1.0; n], &vec![0.0; n], &conds, &ground).unwrap();
    let cm = extract_capacitance_2d(&sys, &conds, &ground).unwrap();
    assert_eq!(cm.n(), 2);
    assert!(cm.max_rel_asymmetry() < 1e-9);
    assert!(cm.has_maxwell_sign_structure(1e-9));
    assert!(cm.c[0][1] < 0.0);
    // Mirror-symmetric geometry.
    assert!((cm.c[0][0] - cm.c[1][1]).abs() < 1e-9 * cm.c[0][0]);
    assert!(cm.c_sigma(0) > 0.0);
    assert!(cm.c_flux_diag.iter().all(Option::is_none));
}

#[test]
fn bad_input_returns_err_without_panicking() {
    let mesh = rect_mesh(1.0, 1.0, 2, 2);
    let n = mesh.n_tris();
    let ones = vec![1.0; n];
    let zeros = vec![0.0; n];
    let ground = row(2, 0);
    let top = electrode("top", row(2, 2), 1.0);

    let e = assemble_electrostatic_2d(&mesh, &ones[1..], &zeros, &[], &ground).unwrap_err();
    assert!(matches!(e, ElectrostaticError::ShapeMismatch(_)), "{e}");
    let e = assemble_electrostatic_2d(&mesh, &ones, &zeros[1..], &[], &ground).unwrap_err();
    assert!(matches!(e, ElectrostaticError::ShapeMismatch(_)), "{e}");

    let empty = electrode("float", vec![], 1.0);
    let e = assemble_electrostatic_2d(&mesh, &ones, &zeros, &[empty], &ground).unwrap_err();
    assert!(matches!(e, ElectrostaticError::EmptyElectrode(_)), "{e}");

    let e = assemble_electrostatic_2d(&mesh, &ones, &zeros, &[], &[]).unwrap_err();
    assert!(matches!(e, ElectrostaticError::Factorization(_)), "{e}");

    let e = assemble_electrostatic_2d(&mesh, &ones, &zeros, &[], &[999]).unwrap_err();
    assert!(matches!(e, ElectrostaticError::ShapeMismatch(_)), "{e}");
    let bad = electrode("bad", vec![999], 1.0);
    let e = assemble_electrostatic_2d(&mesh, &ones, &zeros, std::slice::from_ref(&bad), &ground)
        .unwrap_err();
    assert!(matches!(e, ElectrostaticError::ShapeMismatch(_)), "{e}");

    let mut broken = mesh.clone();
    broken.tris[0][0] = 999;
    let e = assemble_electrostatic_2d(&broken, &ones, &zeros, &[], &ground).unwrap_err();
    assert!(matches!(e, ElectrostaticError::ShapeMismatch(_)), "{e}");

    // recover_e_field_2d / extract_capacitance_2d error paths.
    assert!(recover_e_field_2d(&mesh, &[0.0; 3]).is_err());
    let sys = assemble_electrostatic_2d(&mesh, &ones, &zeros, std::slice::from_ref(&top), &ground)
        .unwrap();
    assert!(extract_capacitance_2d(&sys, &[bad], &ground).is_err());
    assert!(extract_capacitance_2d(&sys, &[top], &[999]).is_err());
}

// ---- axisymmetric (r, z) meridian tests (issue #1975) --------------------

/// Structured meridian rectangle `[r_min, r_max] × [0, len]` with `nr × nz`
/// cells (2 * nr * nz P1 triangles). Node `(i, j)` has index `j*(nr+1) + i`.
fn meridian_rect_mesh(r_min: f64, r_max: f64, len: f64, nr: usize, nz: usize) -> TriMesh {
    let mut nodes = Vec::with_capacity((nr + 1) * (nz + 1));
    for j in 0..=nz {
        let z = len * j as f64 / nz as f64;
        for i in 0..=nr {
            let r = r_min + (r_max - r_min) * i as f64 / nr as f64;
            nodes.push([r, z]);
        }
    }
    let id = |i: usize, j: usize| (j * (nr + 1) + i) as u32;
    let mut tris = Vec::with_capacity(2 * nr * nz);
    for j in 0..nz {
        for i in 0..nr {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh { nodes, tris }
}

fn col(nr: usize, nz: usize, i: usize) -> Vec<u32> {
    (0..=nz).map(|j| (j * (nr + 1) + i) as u32).collect()
}

fn axi_coax_c(a: f64, b: f64, len: f64, nr: usize, nz: usize, eps_r_val: f64) -> f64 {
    let mesh = meridian_rect_mesh(a, b, len, nr, nz);
    let n = mesh.n_tris();
    let inner = [electrode("inner", col(nr, nz, 0), 1.0)];
    let outer = col(nr, nz, nr);
    let sys = assemble_electrostatic_axisymmetric(
        &mesh,
        &vec![eps_r_val; n],
        &vec![0.0; n],
        &inner,
        &outer,
    )
    .unwrap();
    extract_capacitance_2d(&sys, &inner, &outer).unwrap().c[0][0]
}

fn axi_coax_exact(a: f64, b: f64, len: f64, eps_r_val: f64) -> f64 {
    2.0 * PI * EPS_0 * eps_r_val * len / (b / a).ln()
}

#[test]
fn axisymmetric_coax_annulus_matches_analytic_and_converges() {
    // Coaxial annulus: a = 1.0 m, b = 2.5 m, axial length L = 1.5 m,
    // eps_r = 2.25, insulated axial ends (z = 0, z = L natural Neumann),
    // fixed potentials at r = a and r = b.
    // Mesh resolution: nr = 32 radial x nz = 4 axial cells (256 P1 triangles).
    // Numerical tolerance: relative error <= 1e-3 against C = 2 pi eps L / ln(b/a).
    let (a, b, len, eps_r_val) = (1.0, 2.5, 1.5, 2.25);
    let exact = axi_coax_exact(a, b, len, eps_r_val);
    let c = axi_coax_c(a, b, len, 32, 4, eps_r_val);
    let rel = (c - exact).abs() / exact;
    eprintln!("axisymmetric coax (nr=32, nz=4) rel err = {rel:.3e}");
    assert!(rel < 1e-3, "axi coax rel err {rel:.3e} exceeds 1e-3 bar");

    // Second-order O(h^2) radial convergence across nr = 8, 16, 32 (nz = 2).
    let e1 = (axi_coax_c(a, b, len, 8, 2, eps_r_val) - exact).abs() / exact;
    let e2 = (axi_coax_c(a, b, len, 16, 2, eps_r_val) - exact).abs() / exact;
    let e3 = (axi_coax_c(a, b, len, 32, 2, eps_r_val) - exact).abs() / exact;
    let order = (e2 / e3).log2();
    assert!(e1 > e2 && e2 > e3, "not monotone: {e1} {e2} {e3}");
    assert!((1.8..2.2).contains(&order), "observed order {order}");

    // Linear scaling in axial length L (within the mesh discretization bar,
    // and much tighter when cell aspect ratio is held fixed by scaling nz) and
    // exact linear scaling in permittivity eps_r.
    let c_2l_scaled = axi_coax_c(a, b, 2.0 * len, 32, 8, eps_r_val);
    assert!(
        (c_2l_scaled / c - 2.0).abs() < 1e-5,
        "c_2l_scaled / c = {}",
        c_2l_scaled / c
    );
    let c_2l_fixed_nz = axi_coax_c(a, b, 2.0 * len, 32, 4, eps_r_val);
    assert!(
        (c_2l_fixed_nz / c - 2.0).abs() < 1e-3,
        "c_2l_fixed_nz / c = {}",
        c_2l_fixed_nz / c
    );
    let c_vac = axi_coax_c(a, b, len, 32, 4, 1.0);
    assert!((c / c_vac - eps_r_val).abs() < 1e-12);

    // Recovered field E = (E_r, E_z) has negligible axial component and
    // E_r ~ 1 / (r ln(b/a)) (outward, since phi(a)=1 > phi(b)=0).
    let mesh = meridian_rect_mesh(a, b, len, 32, 4);
    let n = mesh.n_tris();
    let inner = [electrode("inner", col(32, 4, 0), 1.0)];
    let outer = col(32, 4, 32);
    let sys = assemble_electrostatic_axisymmetric(
        &mesh,
        &vec![eps_r_val; n],
        &vec![0.0; n],
        &inner,
        &outer,
    )
    .unwrap();
    let phi = sys.solve().unwrap();
    let e = recover_e_field_2d(&mesh, &phi).unwrap();
    for (tri, ev) in mesh.tris.iter().zip(&e) {
        let r_mid = 0.5
            * (mesh.nodes[tri[0] as usize][0]
                .min(mesh.nodes[tri[1] as usize][0])
                .min(mesh.nodes[tri[2] as usize][0])
                + mesh.nodes[tri[0] as usize][0]
                    .max(mesh.nodes[tri[1] as usize][0])
                    .max(mesh.nodes[tri[2] as usize][0]));
        let er_exact = 1.0 / (r_mid * (b / a).ln());
        assert!(
            ev[1].abs() < 1e-3 * er_exact,
            "axial field Ez should be negligible vs Er: Ez={} Er_exact={er_exact}",
            ev[1]
        );
        let er_rel = (ev[0] - er_exact).abs() / er_exact;
        assert!(er_rel < 2e-2, "Er rel err {er_rel} at r={r_mid}");
    }
}

#[test]
fn axisymmetric_axis_touching_triangles_work_for_plate_and_charge() {
    // 1. Solid circular parallel-plate capacitor: 0 <= r <= R, 0 <= z <= L.
    // Meridian triangles along r = 0 touch the symmetry axis at both 1 vertex
    // and 2 vertices (an entire edge on r = 0). Exact solution phi = z / L is
    // linear, so P1 reproduces C = eps_0 eps_r pi R^2 / L to round-off.
    let (r_max, len, eps_r_val) = (2.0, 0.5, 3.0);
    let (nr, nz) = (8, 4);
    let mesh = meridian_rect_mesh(0.0, r_max, len, nr, nz);
    let n = mesh.n_tris();
    let top = electrode("top", row(nr, nz), 1.0);
    let bottom = row(nr, 0);
    let sys = assemble_electrostatic_axisymmetric(
        &mesh,
        &vec![eps_r_val; n],
        &vec![0.0; n],
        std::slice::from_ref(&top),
        &bottom,
    )
    .unwrap();
    let cm = extract_capacitance_2d(&sys, std::slice::from_ref(&top), &bottom).unwrap();
    let exact_c = EPS_0 * eps_r_val * PI * r_max * r_max / len;
    let rel = (cm.c[0][0] - exact_c).abs() / exact_c;
    assert!(rel < 1e-11, "circular plate C rel err {rel:.3e}");

    let phi = sys.solve().unwrap();
    let e = recover_e_field_2d(&mesh, &phi).unwrap();
    for ev in &e {
        assert!(ev[0].abs() < 1e-10 / len, "Er = {}", ev[0]);
        assert!((ev[1] + 1.0 / len).abs() < 1e-10 / len, "Ez = {}", ev[1]);
    }

    // 2. Uniform volume charge rho0 inside a grounded cylinder 0 <= r <= R,
    // insulated ends z = 0, L, natural symmetry axis at r = 0:
    // -(1/r) d/dr (r eps dphi/dr) = rho0  =>  phi(r) = rho0 (R^2 - r^2) / (4 eps).
    let rho0 = 1.0e-9;
    let eps = EPS_0 * eps_r_val;
    let phi_max = rho0 * r_max * r_max / (4.0 * eps);
    let charge_err = |nr_q: usize, nz_q: usize| -> f64 {
        let mesh_q = meridian_rect_mesh(0.0, r_max, len, nr_q, nz_q);
        let n_q = mesh_q.n_tris();
        let outer = col(nr_q, nz_q, nr_q);
        let sys_q = assemble_electrostatic_axisymmetric(
            &mesh_q,
            &vec![eps_r_val; n_q],
            &vec![rho0; n_q],
            &[],
            &outer,
        )
        .unwrap();
        let phi_q = sys_q.solve().unwrap();
        mesh_q
            .nodes
            .iter()
            .zip(&phi_q)
            .map(|(&[r, _z], &p)| {
                let exact_p = rho0 * (r_max * r_max - r * r) / (4.0 * eps);
                (p - exact_p).abs() / phi_max
            })
            .fold(0.0_f64, f64::max)
    };
    let e_coarse = charge_err(16, 2);
    let e_mid = charge_err(32, 4);
    let e_fine = charge_err(64, 8);
    assert!(
        e_fine < 1e-3,
        "uniform-charge cylinder (64x8) max rel err {e_fine:.3e} exceeds 1e-3 \
         (16x2={e_coarse:.3e}, 32x4={e_mid:.3e})"
    );
    assert!(
        e_mid < e_coarse * 0.35 && e_fine < e_mid * 0.35,
        "uniform-charge cylinder not converging ~O(h^2): {e_coarse:.3e} -> {e_mid:.3e} -> {e_fine:.3e}"
    );
}

#[test]
fn axisymmetric_local_kernel_handles_axis_touching_and_rejects_bad_radii() {
    // Triangle with an edge on r = 0: vertices (0, 0), (R, 0), (0, H).
    let (r, h) = (1.5, 2.0);
    let tri_edge_on_axis = [[0.0, 0.0], [r, 0.0], [0.0, h]];
    let loc = tri_p1_local_2d(&tri_edge_on_axis, Geometry2d::Axisymmetric).unwrap();
    let area = 0.5 * r * h;
    let vol = 2.0 * PI * (r / 3.0) * area;
    assert!((loc.area - area).abs() < 1e-15);
    assert!((loc.measure - vol).abs() < 1e-15);
    // Sum of all consistent-mass entries equals the revolved 3-D volume.
    let m_sum: f64 = loc.m_local.iter().flatten().sum();
    assert!((m_sum - vol).abs() < 1e-14 * vol, "m_sum={m_sum} vs {vol}");
    // Stiffness row sums vanish (constant mode is in nullspace) and K is symmetric.
    for p in 0..3 {
        let row_sum: f64 = loc.k_local[p].iter().sum();
        assert!(row_sum.abs() < 1e-14 * loc.k_local[p][p]);
        for q in 0..3 {
            assert!((loc.k_local[p][q] - loc.k_local[q][p]).abs() < 1e-15);
            assert!((loc.m_local[p][q] - loc.m_local[q][p]).abs() < 1e-15);
        }
    }

    // Invalid radii rejected without panicking at local, validator, and assembler levels.
    for bad_r in [-1e-9, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_tri = [[bad_r, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let err = tri_p1_local_2d(&bad_tri, Geometry2d::Axisymmetric).unwrap_err();
        assert!(matches!(err, ElectrostaticError::ShapeMismatch(_)), "{err}");

        let mesh = TriMesh {
            nodes: vec![[bad_r, 0.0], [1.0, 0.0], [1.0, 1.0]],
            tris: vec![[0, 1, 2]],
        };
        assert!(matches!(
            validate_mesh_2d(&mesh, Geometry2d::Axisymmetric),
            Err(ElectrostaticError::ShapeMismatch(_))
        ));
        assert!(matches!(
            assemble_electrostatic_axisymmetric(&mesh, &[1.0], &[0.0], &[], &[1]),
            Err(ElectrostaticError::ShapeMismatch(_))
        ));
    }

    // Non-finite axial coordinate z and degenerate all-on-axis triangle are rejected.
    let bad_z = [[0.5, f64::NAN], [1.0, 0.0], [1.0, 1.0]];
    assert!(matches!(
        tri_p1_local_2d(&bad_z, Geometry2d::Axisymmetric),
        Err(ElectrostaticError::ShapeMismatch(_))
    ));
    let on_axis_degen = [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]];
    assert!(matches!(
        tri_p1_local_2d(&on_axis_degen, Geometry2d::Axisymmetric),
        Err(ElectrostaticError::ShapeMismatch(_))
    ));
}

#[test]
fn planar_behavior_preserved_with_explicit_geometry_and_negative_x() {
    // Planar 2-D meshes (like coax centered at the origin) legitimately have x < 0
    // and continue to return per-unit-length F/m identical to assemble_electrostatic_2d.
    let fx = coax_mesh(1.0, 2.5, 32, 4);
    assert!(fx.mesh.nodes.iter().any(|p| p[0] < 0.0));
    let n = fx.mesh.n_tris();
    let cond = [electrode("inner", fx.inner.clone(), 1.0)];
    let sys_default =
        assemble_electrostatic_2d(&fx.mesh, &vec![1.0; n], &vec![0.0; n], &cond, &fx.outer)
            .unwrap();
    let sys_planar = assemble_electrostatic_2d_with_geometry(
        &fx.mesh,
        Geometry2d::Planar,
        &vec![1.0; n],
        &vec![0.0; n],
        &cond,
        &fx.outer,
    )
    .unwrap();
    let c_default = extract_capacitance_2d(&sys_default, &cond, &fx.outer)
        .unwrap()
        .c[0][0];
    let c_planar = extract_capacitance_2d(&sys_planar, &cond, &fx.outer)
        .unwrap()
        .c[0][0];
    assert_eq!(c_default, c_planar);
    // Axisymmetric rejects the same origin-centered mesh because it has x = r < 0.
    assert!(matches!(
        assemble_electrostatic_axisymmetric(
            &fx.mesh,
            &vec![1.0; n],
            &vec![0.0; n],
            &cond,
            &fx.outer
        ),
        Err(ElectrostaticError::ShapeMismatch(_))
    ));
}
