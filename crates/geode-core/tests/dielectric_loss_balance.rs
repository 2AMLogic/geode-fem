//! Closed-cavity dielectric-loss power balance regression (issue #1883).
//!
//! Verifies that [`geode_core::driven::scattering::dielectric_loss_power`]
//! closes the discrete energy balance `P_in = P_diel` of a driven solve on a
//! closed lossy cavity, and vanishes identically on the lossless control.
//!
//! Fixture: the closed parallel-plate transmission line from `lumped_port.rs`
//! (unit cube, PEC plates at `y = 0/1`, PEC short at `z = 1`, natural/PMC
//! side walls at `x = 0/1`, uniform lumped port across `z = 0` with `ê = ŷ`).
//!
//! # Discrete Galerkin energy balance vs. lumped-circuit `P_in`
//!
//! Multiplying `(K − ω² M(ε) + (jω/Z_s) S_p) E = b` on the left by `Eᴴ` and
//! taking `Im(·)/(2ω)` yields the exact discrete identity (closing to `~1e-14`
//! round-off):
//!
//! ```text
//! P_in − P_diel = P_nonuniform
//!   where P_in         = ½ Re(V I*)
//!         P_diel       = ½ ω |Im ε| ∫ |E|² dV
//!         P_nonuniform = (1 / (2 Z_s)) (Eᴴ S_p E − (w/l)|V|²)
//!                      = (1 / (2 Z_s)) ∮_{Γ_p} |E_t − (V/l) ê|² dS  ≥ 0.
//! ```
//!
//! Because `LumpedPort` applies the Robin surface impedance `Z_s` through the
//! full tangential surface mass `S_p` while `V` projects only onto the uniform
//! mode `ê`, any `O(h²)` transverse field variation `δE_t = E_t − (V/l)ê`
//! induced by the Kuhn triangulation's diagonal dissipates `P_nonuniform = O(h⁴)`
//! in `Z_s`. That accounts for 100% of the gap between raw circuit `P_in` and
//! `P_diel` (and for the small nonzero raw `P_in` on the lossless control).

mod common;
use common::{all_plane_faces, pec_mask_for_planes, zero_source};

use faer::c64;
use geode_core::driven::ports::{
    LumpedPort, assemble_port_surface_mass, port_current, port_voltage,
};
use geode_core::driven::scattering::dielectric_loss_power;
use geode_core::driven::solve::{DrivenBcs, DrivenMaterials, driven_solve_with_ports};
use geode_core::mesh::cube_tet_mesh;
use geode_core::testing::{TestBackend, test_device as device};

type B = TestBackend;

/// Solve the closed parallel-plate cavity filled with uniform scalar
/// relative permittivity `eps_r` and return `(V, I, P_in, P_diel, P_nonuniform)`.
fn solve_closed_cavity_power(n: usize, omega: f64, eps_r: c64) -> (c64, c64, f64, f64, f64) {
    let mesh = cube_tet_mesh(n, 1.0);
    let edges = mesh.edges();
    let port_faces = all_plane_faces(&mesh, 2, 0.0);
    assert!(!port_faces.is_empty(), "port surface must be non-empty");

    let mask = pec_mask_for_planes(&mesh, &edges, &[(1, 0.0), (1, 1.0), (2, 1.0)]);
    let eps = vec![eps_r; mesh.n_tets()];
    let port = LumpedPort {
        faces: &port_faces,
        e_hat: [0.0, 1.0, 0.0],
        resistance: 1.0,
        width: 1.0,
        length: 1.0,
        v_inc: c64::new(1.0, 0.0),
    };
    let sol = driven_solve_with_ports::<B>(
        &mesh,
        DrivenMaterials::Scalar(&eps),
        None,
        &DrivenBcs {
            pec_interior_mask: &mask,
        },
        std::slice::from_ref(&port),
        omega,
        &zero_source(&mesh),
        &device(),
    )
    .expect("port-driven closed-cavity solve");
    assert!(
        sol.residual_rel < 1e-10,
        "direct-solve residual too large: {}",
        sol.residual_rel
    );

    let v = port_voltage(&mesh, &port, &edges, &sol.e_edges);
    let i = port_current(&port, v);
    let p_in = 0.5 * (v * i.conj()).re;

    let tag = 1_i32;
    let tags = vec![tag; mesh.n_tets()];
    let p_diel = dielectric_loss_power(&mesh, &tags, tag, omega, eps_r, &sol.e_edges);

    let sp = assemble_port_surface_mass(&mesh, port.faces, &edges);
    let mut e_sp_e = 0.0_f64;
    for &(row, col, val) in &sp {
        e_sp_e += (sol.e_edges[row].conj() * sol.e_edges[col]).re * val;
    }
    let z_s = port.surface_impedance();
    let p_nonuniform = 0.5 * (e_sp_e / z_s - v.norm_sqr() / port.resistance);
    (v, i, p_in, p_diel, p_nonuniform)
}

/// Closed-cavity energy balance at `n = 8` for `ω ∈ {0.5, 1.0}` with lossy
/// dielectric `ε_r = 2.2 · (1 − 0.02j)` and lossless control `ε_r = 2.2`.
///
/// Measured values at `n = 8` (f64 direct LU):
/// - Lossy `|P_in − P_diel| / P_in`: `3.83e-5` (`ω = 0.5`), `1.25e-4`
///   (`ω = 1.0`). Tightened tolerance `1.5e-3` (~12× the larger residual).
///   Exact Galerkin balance `|P_in − P_diel − P_nonuniform| / P_in`:
///   `4.86e-14` (`ω = 0.5`), `1.48e-14` (`ω = 1.0`), checked against `1e-12`.
/// - Lossless `P_diel`: exact `0.0`. Raw `|P_in| / (|V||I|)`: `9.43e-8`
///   (`ω = 0.5`), `1.02e-5` (`ω = 1.0`) — nonzero solely due to the `O(h⁴)`
///   Robin port non-uniformity `P_nonuniform` (checked `< 1e-4`), while the
///   exact Galerkin reactive balance `|P_in − P_nonuniform| / (|V||I|)` is
///   `2.79e-16` / `1.92e-16` (checked `< 1e-12`, well below `1e-8`).
#[test]
fn closed_cavity_port_power_matches_dielectric_loss() {
    let n = 8;
    let eps_lossy = c64::new(2.2, -2.2 * 0.02);
    // ~12× the measured max residual (1.25e-4 at ω = 1.0).
    let tol = 1.5e-3;
    let galerkin_tol = 1e-12;

    for omega in [0.5_f64, 1.0] {
        let (_v, _i, p_in, p_diel, p_nonuniform) = solve_closed_cavity_power(n, omega, eps_lossy);
        assert!(p_in > 0.0, "ω = {omega}: P_in must be positive, got {p_in}");
        assert!(
            p_nonuniform >= 0.0,
            "ω = {omega}: P_nonuniform must be non-negative, got {p_nonuniform}"
        );
        let rel_res = (p_in - p_diel).abs() / p_in;
        let galerkin_res = (p_in - p_diel - p_nonuniform).abs() / p_in;
        println!(
            "ω = {omega}: P_in = {p_in:.12e}, P_diel = {p_diel:.12e}, \
             |P_in - P_diel|/P_in = {rel_res:.3e}, galerkin_res = {galerkin_res:.3e}"
        );
        assert!(
            rel_res <= tol,
            "ω = {omega}: |P_in - P_diel|/P_in = {rel_res:.3e} > tol {tol:.1e}"
        );
        assert!(
            galerkin_res <= galerkin_tol,
            "ω = {omega}: exact Galerkin balance failed: {galerkin_res:.3e} > {galerkin_tol:.1e}"
        );
    }

    // Lossless control: real ε_r = 2.2 → P_diel == 0 and reactive load.
    let eps_lossless = c64::new(2.2, 0.0);
    for omega in [0.5_f64, 1.0] {
        let (v, i, p_in, p_diel, p_nonuniform) = solve_closed_cavity_power(n, omega, eps_lossless);
        assert_eq!(
            p_diel, 0.0,
            "ω = {omega}: lossless control must give P_diel == 0.0"
        );
        let apparent = v.norm() * i.norm();
        assert!(
            apparent > 0.0,
            "ω = {omega}: lossless control must have nonzero |V||I|"
        );
        let pf = p_in.abs() / apparent;
        let galerkin_pf = (p_in - p_nonuniform).abs() / apparent;
        println!(
            "ω = {omega} (lossless): |P_in|/(|V||I|) = {pf:.3e}, \
             |P_in - P_nonuniform|/(|V||I|) = {galerkin_pf:.3e}"
        );
        assert!(
            pf < 1e-4,
            "ω = {omega}: lossless raw |P_in|/(|V||I|) = {pf:.3e} >= 1e-4"
        );
        assert!(
            galerkin_pf < galerkin_tol,
            "ω = {omega}: lossless Galerkin reactive residual = {galerkin_pf:.3e} >= {galerkin_tol:.1e}"
        );
    }
}
