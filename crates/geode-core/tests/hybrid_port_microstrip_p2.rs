//! Epic #836 Phase 3b (issue #1906): the line impedances `Z_PI` / `Z_PV` /
//! `Z_VI` of the quasi-TEM mode of a shielded microstrip at **p=2**
//! (`mode_line_quantities_p2` on the modes of
//! `solve_hybrid_port_modes_p2`), beside the p=1 goldens of
//! `hybrid_port_microstrip.rs` and on the same fixtures.
//!
//! 1. **Amplitude invariance**: scaling the mode fields by a real nonzero
//!    `a` scales the power by `a²` and `|I|`, `|V|` by `|a|`, and leaves the
//!    three impedances unchanged, with `Z_PI·Z_PV = Z_VI²`.
//! 2. **Exact discrete TEM** on homogeneous multiply connected faces (a
//!    zero-thickness strip in a box, a carved-out square coax): `Z_PI =
//!    Z_PV = η₀/(√ε c₁)` equals the P2 electrostatic `Z_qs` on the same
//!    mesh.
//! 3. **Quasi-static limit at p=2**: `ε_eff = β²/k₀²` tends to the P2
//!    electrostatic capacitance ratio `C(ε)/C(1)` on the same mesh with an
//!    O(k₀²) gap, and `Z_PI`, `Z_PV` tend to its `Z_qs`.
//! 4. **Hammerstad–Jensen**: `Z_PI` against `Z₀` at fixed `h_min`, p=2
//!    beside p=1 on the same face mesh, material and frequency (measured and
//!    reported, no rate gate).
//!
//! Run: `cargo test -p geode-core --release --test hybrid_port_microstrip_p2 -- --nocapture`.

use geode_core::analytic::microstrip::{
    ShieldedStripFace, StripFaceMesh, StripMeshOpts, hammerstad_jensen_eps_eff,
    hammerstad_jensen_z0, quasi_static_line, quasi_static_line_p2, square_coax_face,
};
use geode_core::analytic::port_modes::{
    HybridPortMode, HybridPortModeSet, HybridPortOpts, ModeLineQuantities, conductor_nodes_p2,
    mode_line_quantities, mode_line_quantities_p2, n_dof_2d_p2_lagrange, solve_hybrid_port_modes,
    solve_hybrid_port_modes_p2,
};
use geode_core::constants::ETA_0_OHM;

fn mesh_opts(h_min: f64) -> StripMeshOpts {
    StripMeshOpts {
        h_min,
        h_max: 0.5,
        ratio: 1.25,
        mirror_symmetric: true,
    }
}

fn n_ev(k: usize) -> HybridPortOpts {
    HybridPortOpts {
        n_evanescent: k,
        ..Default::default()
    }
}

fn solve_p2(f: &StripFaceMesh, k0: f64, opts: &HybridPortOpts) -> HybridPortModeSet {
    let masks = f.masks.p2_masks(&f.mesh);
    solve_hybrid_port_modes_p2(
        &f.mesh,
        &f.eps_r,
        &masks.interior_dof_mask,
        &masks.free_node_mask,
        k0,
        opts,
    )
    .unwrap_or_else(|e| panic!("p=2 hybrid solve at k0 = {k0}: {e}"))
}

fn solve_p1(f: &StripFaceMesh, k0: f64, opts: &HybridPortOpts) -> HybridPortModeSet {
    solve_hybrid_port_modes(
        &f.mesh,
        &f.eps_r,
        &f.masks.interior_edge_mask,
        &f.masks.free_node_mask,
        k0,
        opts,
    )
    .unwrap_or_else(|e| panic!("p=1 hybrid solve at k0 = {k0}: {e}"))
}

/// p=2 line quantities of `mode` on `f`: the strip `conductor_nodes[0]` at
/// its P2 nodes and the voltage along `path` (`None`: no voltage).
fn line_p2_on(
    f: &StripFaceMesh,
    mode: &HybridPortMode,
    k0: f64,
    path: Option<&[u32]>,
) -> Option<ModeLineQuantities> {
    mode_line_quantities_p2(
        &f.mesh,
        &f.eps_r,
        mode,
        k0,
        &conductor_nodes_p2(&f.mesh, &f.conductor_nodes[0], &f.masks.pec_edges),
        path,
    )
    .unwrap()
}

/// p=2 line quantities of the strip conductor, the voltage taken along the
/// face's own vertex path.
fn line_p2(f: &StripFaceMesh, mode: &HybridPortMode, k0: f64) -> ModeLineQuantities {
    line_p2_on(f, mode, k0, Some(&f.voltage_paths[0])).unwrap()
}

fn line_p1(f: &StripFaceMesh, mode: &HybridPortMode, k0: f64) -> ModeLineQuantities {
    mode_line_quantities(
        &f.mesh,
        &f.eps_r,
        mode,
        k0,
        &f.conductor_nodes[0],
        Some(&f.voltage_paths[0]),
    )
    .unwrap()
    .unwrap()
}

/// `|x/y − 1|`.
fn rel(x: f64, y: f64) -> f64 {
    (x / y - 1.0).abs()
}

/// The same geometric path as a vertex path, with the midpoint of every
/// edge inserted: a P2-Lagrange node sequence (`n_nodes + e` for edge `e`).
fn midpoint_path(f: &StripFaceMesh, path: &[u32]) -> Vec<u32> {
    let n_nodes = f.mesh.n_nodes();
    let lookup: std::collections::HashMap<(u32, u32), usize> = f
        .mesh
        .edges()
        .iter()
        .enumerate()
        .map(|(i, e)| ((e[0], e[1]), i))
        .collect();
    let mut out = vec![path[0]];
    for w in path.windows(2) {
        out.push((n_nodes + lookup[&(w[0].min(w[1]), w[0].max(w[1]))]) as u32);
        out.push(w[1]);
    }
    out
}

/// A small shielded microstrip, quick enough at p=2 for the invariance
/// checks: `10h × 10h` box, `ε_r = 4.4`, `w = h`, `h_min = 0.1`.
fn small_face() -> StripFaceMesh {
    ShieldedStripFace::microstrip(10.0, 10.0, 1.0, 1.0, 4.4).build(&mesh_opts(0.1))
}

/// **1. Amplitude invariance at p=2.** The line quantities of the quasi-TEM
/// mode scale with the mode's amplitude exactly as they must: power by `a²`,
/// current and voltage magnitudes by `|a|`, impedances not at all, and
/// `Z_PI·Z_PV = Z_VI²`. The power equals `β/(2 k₀η₀)`, the value implied by
/// the stored normalization `xᵀBx = β²`, and the P2 node path through the
/// edge midpoints gives the same voltage as the vertex path (the gradient
/// DOF of an edge cancels between its halves).
///
/// Measured (release, `k₀h = 0.3`, two propagating modes): `P = 2.439471249e-3 =
/// β/(2k₀η₀)`, `Z_PI = 72.383493232 Ω`, `Z_PV = 81.703713869 Ω`, `Z_VI =
/// 76.902537148 Ω`. For `a ∈ {−3.5, 0.37, 1024}` the impedances move by
/// `≤ 3e-15` relative, the voltage of the midpoint path equals the vertex-path
/// voltage `0.631369718806` to `1e-15`.
#[test]
fn p2_line_quantities_are_amplitude_invariant() {
    let f = small_face();
    let k0 = 0.3;
    let set = solve_p2(&f, k0, &n_ev(1));
    assert!(set.n_propagating >= 1);
    // The quasi-TEM mode has the largest β² of the face.
    let mode = &set.modes[0];
    assert_eq!(
        mode.e_t.len(),
        2 * f.mesh.edges().len() + 2 * f.mesh.n_tris()
    );
    assert_eq!(mode.e_z.len(), n_dof_2d_p2_lagrange(&f.mesh));
    let base = line_p2(&f, mode, k0);
    let (v0, z_pv, z_vi) = (
        base.voltage.unwrap(),
        base.z_pv.unwrap(),
        base.z_vi.unwrap(),
    );
    println!(
        "k₀ = {k0} ({} propagating): P {:.9e}, |I| {:.9e}, |V| {:.9e}; Z_PI {:.9} Z_PV {:.9} \
         Z_VI {:.9} Ω; β/(2k₀η₀) = {:.9e}",
        set.n_propagating,
        base.power,
        base.current,
        v0,
        base.z_pi,
        z_pv,
        z_vi,
        mode.beta.re / (2.0 * k0 * ETA_0_OHM),
    );
    assert!(base.power > 0.0 && base.current > 0.0 && v0 > 0.0);
    assert!(rel(base.power, mode.beta.re / (2.0 * k0 * ETA_0_OHM)) <= 1e-9);
    assert!(rel(base.z_pi * z_pv, z_vi * z_vi) <= 1e-12);

    for a in [-3.5, 0.37, 1024.0] {
        let scaled = HybridPortMode {
            e_t: mode.e_t.iter().map(|v| a * v).collect(),
            e_z: mode.e_z.iter().map(|v| a * v).collect(),
            ..mode.clone()
        };
        let lq = line_p2(&f, &scaled, k0);
        println!(
            "a = {a}: P/P₀ = {:.15}, |I|/|I₀| = {:.15}, |V|/|V₀| = {:.15}; \
             Z_PI {:.15} Z_PV {:.15} Z_VI {:.15}",
            lq.power / base.power,
            lq.current / base.current,
            lq.voltage.unwrap() / v0,
            lq.z_pi,
            lq.z_pv.unwrap(),
            lq.z_vi.unwrap(),
        );
        assert!(rel(lq.power, a * a * base.power) <= 1e-10, "power by a²");
        assert!(
            rel(lq.current, a.abs() * base.current) <= 1e-10,
            "|I| by |a|"
        );
        assert!(
            rel(lq.voltage.unwrap(), a.abs() * v0) <= 1e-10,
            "|V| by |a|"
        );
        assert!(
            rel(lq.z_pi, base.z_pi) <= 1e-12,
            "Z_PI is amplitude-independent"
        );
        assert!(
            rel(lq.z_pv.unwrap(), z_pv) <= 1e-12,
            "Z_PV is amplitude-independent"
        );
        assert!(
            rel(lq.z_vi.unwrap(), z_vi) <= 1e-12,
            "Z_VI is amplitude-independent"
        );
    }

    // The P2 node path: through the edge midpoints, the same voltage.
    let through_midpoints =
        line_p2_on(&f, mode, k0, Some(&midpoint_path(&f, &f.voltage_paths[0]))).unwrap();
    println!(
        "voltage: vertex path {v0:.12e}, midpoint path {:.12e}",
        through_midpoints.voltage.unwrap()
    );
    assert!(
        rel(through_midpoints.voltage.unwrap(), v0) <= 1e-12,
        "midpoint path voltage {} vs vertex path {v0}",
        through_midpoints.voltage.unwrap()
    );
    assert_eq!(through_midpoints.current, base.current);
    assert_eq!(through_midpoints.power, base.power);

    // No path: no voltage, no Z_PV / Z_VI; Z_PI needs no contour.
    let no_path = line_p2_on(&f, mode, k0, None).unwrap();
    assert_eq!(
        (no_path.voltage, no_path.z_pv, no_path.z_vi),
        (None, None, None)
    );
    assert_eq!(no_path.z_pi, base.z_pi);

    // An evanescent mode has no real line impedance.
    let evanescent = &set.modes[set.n_propagating];
    assert!(
        !evanescent.is_propagating(),
        "one evanescent mode requested"
    );
    assert!(line_p2_on(&f, evanescent, k0, Some(&f.voltage_paths[0])).is_none());

    // Each order's helper refuses the other order's mode instead of
    // truncating it.
    let p1 = solve_p1(&f, k0, &n_ev(0));
    let message = |r: std::thread::Result<Option<ModeLineQuantities>>| {
        r.unwrap_err()
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default()
    };
    let p1_message = message(std::panic::catch_unwind(|| {
        mode_line_quantities(
            &f.mesh,
            &f.eps_r,
            mode,
            k0,
            &f.conductor_nodes[0],
            Some(&f.voltage_paths[0]),
        )
        .unwrap()
    }));
    assert!(p1_message.contains("needs a p=1 mode"), "{p1_message}");
    let p2_message = message(std::panic::catch_unwind(|| {
        line_p2_on(&f, &p1.modes[0], k0, Some(&f.voltage_paths[0]))
    }));
    assert!(p2_message.contains("needs a p=2 mode"), "{p2_message}");
}

/// **2. Exact discrete TEM at p=2.** On a homogeneous multiply connected
/// face the mode `ẽ_t = Dψ`, `ẽ_z = 0` (ψ discrete-harmonic in P2, `ψ = 1`
/// on the inner conductor) lies in the p=2 pencil exactly as at p=1, because
/// `∇P2 ⊂ Nédélec-2` with the matched gradient: `β² = k₀²ε` and `ẽ_z ≡ 0`.
/// Its line quantities are then the electrostatic ones on the same mesh, at
/// both orders of the same argument: the Ampère sum is `ψᵀSψ`, the B-form
/// `ψᵀSψ`, and the path integral of `Dψ` is the potential difference `1`, so
/// `Z_PI = Z_PV = η₀/(√ε c₁)` with `c₁` the **P2** vacuum capacitance
/// (`quasi_static_line_p2`).
///
/// Measured (release, `ε = 2.2`; `Z` in ohms):
///
/// | face | β²/(k₀²ε) − 1 | ‖ẽ_z‖/‖ẽ_t‖ | Z_PI = Z_PV | Z_qs p=2 | Z_qs p=1 |
/// |---|---|---|---|---|---|
/// | sheet strip, `10 × 6` box, `h_min = 0.05`, `k₀ = 0.3` | 2.3e-13 | 1.7e-11 | 82.757609591 | 82.757609591 | 81.411579865 |
/// | square coax `24 × 24` grid, `k₀ = 2` | −3.2e-15 | 3.3e-14 | 40.765477579 | 40.765477579 | 40.282928969 |
///
/// The conductor's **edge midpoints carry most of the discrete current**: the
/// same Ampère row summed over the strip's vertices alone leaves `Z_PI` at
/// 5.65 × `Z_qs` (sheet) and 6.38 × `Z_qs` (coax), i.e. the vertex sum holds
/// only 42 % and 40 % of `|I|`.
#[test]
fn p2_exact_discrete_tem_on_homogeneous_faces() {
    let eps = 2.2;
    let mut sheet = ShieldedStripFace::microstrip(10.0, 6.0, 1.0, 1.0, eps);
    sheet.eps_above = eps;
    let faces = [
        (
            "zero-thickness strip (sheet mask)",
            sheet.build(&mesh_opts(0.05)),
            0.3,
        ),
        (
            "square coax (hole, rim only)",
            square_coax_face(1.0, 12, 4, eps),
            2.0,
        ),
    ];
    for (label, f, k0) in &faces {
        let (f, k0) = (f, *k0);
        let set = solve_p2(f, k0, &n_ev(1));
        let tem = &set.modes[0];
        let rel_beta = tem.beta_sq / (k0 * k0 * eps) - 1.0;
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let ez = norm(&tem.e_z) / norm(&tem.e_t);
        let lq = line_p2(f, tem, k0);
        let (qs2, qs1) = (quasi_static_line_p2(f, 0), quasi_static_line(f, 0));
        println!(
            "{label}: β²/(k₀²ε) − 1 = {rel_beta:.2e}, ‖ẽ_z‖/‖ẽ_t‖ = {ez:.2e}, residual {:.1e}; \
             Z_PI {:.9} Z_PV {:.9} Z_qs,p2 {:.9} (Z_qs,p1 {:.9}) Ω; next β²/(k₀²ε) = {:.4}",
            tem.residual,
            lq.z_pi,
            lq.z_pv.unwrap(),
            qs2.z0,
            qs1.z0,
            set.modes[1].beta_sq / (k0 * k0 * eps)
        );
        assert!(
            rel_beta.abs() <= 1e-9,
            "{label}: TEM β² off by {rel_beta:e}"
        );
        assert!(ez <= 1e-9, "{label}: TEM carries ẽ_z ({ez:e})");
        assert!(
            set.modes[1].beta_sq < (1.0 - 1e-3) * k0 * k0 * eps,
            "{label}: a single TEM mode"
        );
        for (z, name) in [(lq.z_pi, "Z_PI"), (lq.z_pv.unwrap(), "Z_PV")] {
            assert!(
                rel(z, qs2.z0) <= 1e-7,
                "{label}: {name} {z} vs P2 electrostatic {}",
                qs2.z0
            );
        }
        assert!(rel(lq.z_pi * lq.z_pv.unwrap(), lq.z_vi.unwrap().powi(2)) <= 1e-12);
        // Each order is consistent with its own electrostatics: the p=2
        // capacitance (the lower Dirichlet bound) gives a smaller Z_qs than
        // p=1, by more than round-off.
        assert!(qs2.c_eps < qs1.c_eps, "{label}: P2 energy below P1");
        assert!(
            rel(lq.z_pi, qs1.z0) > 1e-6,
            "{label}: p=2 Z_PI is not the p=1 Z_qs"
        );

        // The midpoints are part of the conductor: the same Ampère row summed
        // over the strip's vertices alone (the p=1 node set, on the same p=2
        // field) misses part of the current.
        let mut vertices_only =
            conductor_nodes_p2(&f.mesh, &f.conductor_nodes[0], &f.masks.pec_edges);
        vertices_only.truncate(f.mesh.n_nodes());
        vertices_only.resize(n_dof_2d_p2_lagrange(&f.mesh), false);
        let lq_vertices = mode_line_quantities_p2(
            &f.mesh,
            &f.eps_r,
            tem,
            k0,
            &vertices_only,
            Some(&f.voltage_paths[0]),
        )
        .unwrap()
        .unwrap();
        let miss = lq_vertices.z_pi / qs2.z0 - 1.0;
        println!(
            "{label}: Z_PI from the conductor's vertices alone {:+.3e} off Z_qs,p2",
            miss
        );
        assert!(
            miss.abs() > 1e-3,
            "{label}: the vertex-only Ampère sum missed nothing ({miss:e})"
        );
    }
}

/// **3. Quasi-static limit at p=2.** On the `20h × 20h` microstrip
/// (`ε_r = 4.4`, `w = h`, `h_min = 0.02`), the p=2 quasi-TEM `ε_eff(k₀)`
/// tends to the **P2** electrostatic ratio `C(ε)/C(1)` on the same mesh, and
/// the gap is the line's own O(k₀²) dispersion: halving `k₀` divides it by
/// 4. `Z_PI` and `Z_PV` tend to the P2 `Z_qs`.
///
/// Measured (release; the P2 electrostatic reference on this mesh is
/// `ε_eff,qs = 3.159331626`, `Z_qs = 70.705903 Ω`, against the P1 one
/// `3.161461964`, `70.084944 Ω`):
///
/// | k₀W | ε_eff | ε_eff/ε_eff,qs − 1 | Z_PI | Z_PV | Z_PI/Z_qs − 1 | Z_PV/Z_qs − 1 |
/// |---|---|---|---|---|---|---|
/// | 0.1 | 3.159514245 | 5.78e-5 | 70.704472 | 70.716020 | −2.0e-5 | +1.4e-4 |
/// | 0.05 | 3.159377319 | 1.45e-5 | 70.705543 | 70.708435 | −5.1e-6 | +3.6e-5 |
/// | 0.025 | 3.159343004 | 3.60e-6 | 70.705813 | 70.706537 | −1.3e-6 | +9.0e-6 |
///
/// Gap ratios on halving `k₀`: 3.997 and 4.016. The `Z` gaps shrink by 4 per
/// halving as well.
#[test]
fn p2_quasi_static_limit_is_the_p2_capacitance_ratio() {
    let (wb, er) = (20.0, 4.4);
    let f = ShieldedStripFace::microstrip(wb, wb, 1.0, 1.0, er).build(&mesh_opts(0.02));
    let (qs2, qs1) = (quasi_static_line_p2(&f, 0), quasi_static_line(&f, 0));
    println!(
        "quasi-static: ε_eff p2 {:.9} p1 {:.9}; Z_qs p2 {:.6} p1 {:.6} Ω; {} triangles, {} P2 nodes",
        qs2.eps_eff,
        qs1.eps_eff,
        qs2.z0,
        qs1.z0,
        f.mesh.n_tris(),
        n_dof_2d_p2_lagrange(&f.mesh)
    );
    let mut gaps = Vec::new();
    for k0w in [0.1, 0.05, 0.025] {
        let k0 = k0w / wb;
        let set = solve_p2(&f, k0, &n_ev(0));
        assert_eq!(set.n_propagating, 1, "only the quasi-TEM mode propagates");
        let m = &set.modes[0];
        let eeff = m.beta_sq / (k0 * k0);
        let gap = eeff / qs2.eps_eff - 1.0;
        let lq = line_p2(&f, m, k0);
        println!(
            "k₀W = {k0w}: ε_eff = {eeff:.9}, qs(p2) = {:.9}, gap = {gap:.4e}; residual {:.2e} \
             (floor {:.2e}); Z_PI {:.6} Z_PV {:.6} Z_qs(p2) {:.6} Ω; ΔZ_PI {:+.2e}, ΔZ_PV {:+.2e}",
            qs2.eps_eff,
            m.residual,
            m.residual_floor,
            lq.z_pi,
            lq.z_pv.unwrap(),
            qs2.z0,
            lq.z_pi / qs2.z0 - 1.0,
            lq.z_pv.unwrap() / qs2.z0 - 1.0,
        );
        assert!(
            gap.abs() <= 2e-3,
            "ε_eff vs P2 electrostatic at k₀W = {k0w}"
        );
        assert!(gap > 0.0, "dispersion raises ε_eff above its static value");
        assert!(m.residual <= m.residual_floor.max(1e-8));
        for z in [lq.z_pi, lq.z_pv.unwrap()] {
            assert!(rel(z, qs2.z0) <= 1e-3, "Z {z} vs Z_qs(p2) {}", qs2.z0);
        }
        assert!(rel(lq.z_pi * lq.z_pv.unwrap(), lq.z_vi.unwrap().powi(2)) <= 1e-12);
        gaps.push(gap);
    }
    for w in gaps.windows(2) {
        let ratio = w[0] / w[1];
        println!("gap ratio on halving k₀: {ratio:.3}");
        assert!((3.6..=4.4).contains(&ratio), "O(k₀²) gap: ratio {ratio}");
    }
}

/// **4. Microstrip `Z_PI` against Hammerstad–Jensen at fixed `h_min`.**
///
/// `Z_PI = 2P/|I|²` of the quasi-TEM mode at `k₀h = 0.0025` on the `20h × 20h`
/// box, at p=1 and at p=2 **on the same face mesh** (`h_min = 0.02·min(w/h, 1)`),
/// with the same material and frequency, against the common reference `Z₀`
/// of [`hammerstad_jensen_z0`] (an open microstrip; the shielded box biases
/// both orders the same way).
///
/// Measured (release; ohms; `err = Z_PI/Z₀ − 1`):
///
/// | ε_r | w/h | Z₀ HJ | Z_PI p=1 | err p=1 | Z_PI p=2 | err p=2 |
/// |---|---|---|---|---|---|---|
/// | 4.4 | 0.5 | 95.453 | 94.304 | −1.20 % | 95.094 | −0.38 % |
/// | 4.4 | 1 | 71.031 | 70.085 | −1.33 % | 70.706 | −0.46 % |
/// | 4.4 | 2 | 48.686 | 48.168 | −1.06 % | 48.452 | −0.48 % |
/// | 9.8 | 0.5 | 66.538 | 65.777 | −1.15 % | 66.331 | −0.31 % |
/// | 9.8 | 1 | 49.289 | 48.664 | −1.27 % | 49.099 | −0.39 % |
/// | 9.8 | 2 | 33.569 | 33.234 | −1.00 % | 33.431 | −0.41 % |
///
/// At the same `h_min` the p=2 error is 0.31–0.48 %, where p=1 has
/// 1.00–1.33 %; the two orders differ by 0.6–0.9 %. Each order reproduces its
/// own electrostatic `Z_qs` (the p=1 golden does this at 1e-3), and on these
/// meshes the P1 electrostatic energy is about 2 % above the P2 one (on the
/// `w = h`, `ε_r = 4.4` face: `Z_qs` 70.084944 vs 70.705903 Ω). Both are
/// Dirichlet lower bounds of the exact capacitance, so that difference is
/// p=1's own error near the `r^{-1/2}` strip-edge singularity the mesh is
/// graded for. It cancels in the ratio `ε_eff = C(ε)/C(1)` — against HJ's
/// `ε_eff`, p=1 is within 0.54 % and p=2 within 0.58 %, all below HJ — but
/// not in `Z = η₀/√(C(ε)C(1))`. What remains at p=2 is shared with the
/// shield (HJ is an open line) and with the closed form's own 1 % accuracy.
/// `Z_PV` is within 3e-5 of `Z_PI` at this frequency.
///
/// No rate gate: the two relative errors are reported, not asserted to
/// shrink by any factor. The bars are the p=1 golden's own (2 % for
/// `ε_eff`, 3 % for `Z_PI`, both against HJ), applied to both orders, and
/// the two orders agree within 2 %.
#[test]
fn p2_z_pi_vs_hammerstad_jensen_at_fixed_h_min() {
    let k0 = 0.0025;
    let wb = 20.0;
    println!(
        "| ε_r | w/h | h_min | ε_eff p=1 | ε_eff p=2 | HJ | Z_PI p=1 | err | Z_PI p=2 | err | \
         Z_PV p=2 | Z_VI p=2 | Z_PV/Z_PI | Z₀ HJ |"
    );
    let (mut worst_e1, mut worst_e2) = (0.0_f64, 0.0_f64);
    let (mut worst_g1, mut worst_g2, mut worst_between) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &er in &[4.4, 9.8] {
        for &u in &[0.5, 1.0, 2.0] {
            let f = ShieldedStripFace::microstrip(wb, wb, 1.0, u, er)
                .build(&mesh_opts(0.02 * u.min(1.0)));
            let (h_min, n_tris) = (f.min_edge(), f.mesh.n_tris());
            let (s1, s2) = (solve_p1(&f, k0, &n_ev(0)), solve_p2(&f, k0, &n_ev(0)));
            assert_eq!(s1.n_propagating, 1);
            assert_eq!(s2.n_propagating, 1);
            let (l1, l2) = (line_p1(&f, &s1.modes[0], k0), line_p2(&f, &s2.modes[0], k0));
            let (z0, e_hj) = (
                hammerstad_jensen_z0(u, er),
                hammerstad_jensen_eps_eff(u, er),
            );
            let (e1, e2) = (l1.z_pi / z0 - 1.0, l2.z_pi / z0 - 1.0);
            let (g1, g2) = (
                s1.modes[0].beta_sq / (k0 * k0) / e_hj - 1.0,
                s2.modes[0].beta_sq / (k0 * k0) / e_hj - 1.0,
            );
            worst_e1 = worst_e1.max(e1.abs());
            worst_e2 = worst_e2.max(e2.abs());
            worst_g1 = worst_g1.max(g1.abs());
            worst_g2 = worst_g2.max(g2.abs());
            worst_between = worst_between.max(rel(l2.z_pi, l1.z_pi));
            println!(
                "| {er} | {u} | {h_min:.3} | {:.4} | {:.4} | {e_hj:.4} | {:.3} | {:+.3}% | {:.3} | \
                 {:+.3}% | {:.3} | {:.3} | {:.4} | {z0:.3} | {n_tris} tris; p2 residual {:.1e}, \
                 Z_PV p1 {:.3}",
                s1.modes[0].beta_sq / (k0 * k0),
                s2.modes[0].beta_sq / (k0 * k0),
                l1.z_pi,
                100.0 * e1,
                l2.z_pi,
                100.0 * e2,
                l2.z_pv.unwrap(),
                l2.z_vi.unwrap(),
                l2.z_pv.unwrap() / l2.z_pi,
                s2.modes[0].residual,
                l1.z_pv.unwrap(),
            );
            assert!(
                g1.abs() <= 0.02,
                "p=1 ε_eff vs HJ (εr {er}, w/h {u}): {g1:e}"
            );
            assert!(
                g2.abs() <= 0.02,
                "p=2 ε_eff vs HJ (εr {er}, w/h {u}): {g2:e}"
            );
            assert!(
                e1.abs() <= 0.03,
                "p=1 Z_PI vs HJ Z₀ (εr {er}, w/h {u}): {e1:e}"
            );
            assert!(
                e2.abs() <= 0.03,
                "p=2 Z_PI vs HJ Z₀ (εr {er}, w/h {u}): {e2:e}"
            );
            assert!(
                rel(l2.z_pi, l1.z_pi) <= 0.02,
                "p=2 Z_PI {} vs p=1 Z_PI {} (εr {er}, w/h {u})",
                l2.z_pi,
                l1.z_pi
            );
            assert!(rel(l2.z_pi * l2.z_pv.unwrap(), l2.z_vi.unwrap().powi(2)) <= 1e-12);
        }
    }
    println!(
        "worst |err| vs HJ: ε_eff p=1 {:.3}% p=2 {:.3}%; Z_PI p=1 {:.3}% p=2 {:.3}%; \
         worst |Z_PI(p2)/Z_PI(p1) − 1| {:.3}%",
        100.0 * worst_g1,
        100.0 * worst_g2,
        100.0 * worst_e1,
        100.0 * worst_e2,
        100.0 * worst_between
    );
}
