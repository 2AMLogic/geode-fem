//! Epic #836 Phase 3b (issue #1908): **hybrid wave ports in the 3-D driven
//! path at p=2** — the hybrid arm of `wave_p2.rs`
//! (`solve_wave_port_spec_sweep_on_space` on a p=2 `HcurlSpace`), with the
//! modes of the p=2 Nédélec-2 + P2-Lagrange face pencil.
//!
//! Fixtures: those of `hybrid_strip_line.rs` (p=1), extruded with
//! [`strip_line_section`]; the PEC mask of the p=2 space is built from the
//! lateral triangles of every PEC face edge, the p=2 counterpart of the
//! triangle-tag route, and each port face reads the strip through the
//! volume's PEC set. Natural units (`c = 1`, `k₀ = ω`).
//!
//! Goldens:
//!
//! 1. **Homogeneous limit at p=2**: a rim-only hybrid port on a uniform
//!    rectangular guide reproduces the geometric p=2 `PortMedium` path
//!    (S elementwise ≤ 1e-6, `β` ≤ 1e-8): the p=2 hybrid flux is the p=2
//!    geometric flux when `E_z = 0`.
//! 2. **Straight shielded microstrip at p=2**: the #817 S bars
//!    (`|S21| − 1`, `|S11|`, `|S21 − e^{−jβL}|`, reciprocity, passivity);
//!    the port `β` equals the p=2 2-D face solve; `Z_PI`, `Z_PV`, `Z_VI`
//!    and the currents equal [`mode_line_quantities_p2`] on the same face
//!    and path; the accuracy reports are filled (observed rates).
//! 3. **Exactly degenerate pair at p=2** (homogeneous two-strip
//!    stripline): the two TEM modes form one cluster, captured at the first
//!    frequency in the canonical even / odd basis and tracked as a subspace
//!    by the Procrustes rotation (overlaps ≥ 1 − 1e-9), with `Z` equal to
//!    the P2 quasi-static even / odd values; S bars; no warning.
//! 4. **A cluster without a canonical basis at p=2** (C4v square coax):
//!    warned, tracked as a subspace; a split reported count is an error.
//! 5. **The Phase 2 guards at p=2**: the completeness guard, the split
//!    cluster, and the typed errors (a lossy hybrid face names its issue, a
//!    p=1 mask on a p=2 space, the matrix-free path).
//! 6. **Evanescent termination and the complex-pair 2×2 block at p=2** on
//!    the slab-loaded guide: the window beyond the reported channels, a
//!    mesh-induced pair terminated as its reciprocal 2×2 block with its
//!    warning, and a pair refused as a reported channel.
//!
//! Run: `cargo test -p geode-core --release --test hybrid_strip_line_p2 -- --nocapture`.

use faer::c64;
use geode_core::analytic::microstrip::{
    ShieldedStripFace, StripFaceMesh, StripMeshOpts, electrostatic_2d_p2, quasi_static_line_p2,
    square_coax_face,
};
use geode_core::analytic::port_modes::{
    HybridPortOpts, conductor_nodes_p2, mode_line_quantities_p2, n_dof_2d_p2_lagrange,
    solve_hybrid_port_modes_p2,
};
use geode_core::assembly::hcurl_space::HcurlSpace;
use geode_core::constants::ETA_0_OHM;
use geode_core::driven::ports::{
    HybridChannelReport, HybridPortFace, HybridWavePort, HybridWavePortOpts, PortMedium,
    PortWarningKind, WavePortSpec, WavePortSpecSweep, extruded_rect_waveguide_mesh,
    solve_wave_port_spec_sweep_on_space, solve_wave_port_sweep_on_space, strip_line_section,
    wave_port_from_faces_on_space,
};
use geode_core::driven::solve::{
    DrivenBcs, DrivenError, DrivenMaterials, IterativeSettings, SolverMode,
};
use geode_core::elements::ElementOrder;
use geode_core::testing::{TestBackend, test_device as device};

type B = TestBackend;

fn one() -> c64 {
    c64::new(1.0, 0.0)
}

fn mesh_opts() -> StripMeshOpts {
    StripMeshOpts {
        h_min: 0.2,
        h_max: 1.0,
        ratio: 1.5,
        mirror_symmetric: true,
    }
}

fn quiet() -> HybridWavePortOpts {
    HybridWavePortOpts {
        accuracy: None,
        ..Default::default()
    }
}

/// A straight section with its p=2 space and PEC mask: the lateral
/// triangles of every PEC face edge, over every slab.
struct SectionP2 {
    sec: geode_core::driven::ports::StripLineSection,
    space: HcurlSpace,
    mask: Vec<bool>,
}

impl SectionP2 {
    fn new(face: &StripFaceMesh, nz: usize, len: f64) -> Self {
        let sec = strip_line_section(face, nz, len);
        let ex = &sec.extruded;
        let walls: Vec<[u32; 3]> = (0..ex.n_slabs())
            .flat_map(|slab| {
                face.masks
                    .pec_edges
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| **p)
                    .flat_map(move |(e, _)| ex.lateral_triangles(e, slab))
            })
            .collect();
        let space = HcurlSpace::build(&ex.mesh, ElementOrder::P2);
        let mask = space
            .pec_interior_mask(&ex.mesh, &[&walls])
            .expect("the p=2 PEC mask");
        Self { sec, space, mask }
    }

    fn eps_c(&self) -> Vec<c64> {
        self.sec.eps_tet.iter().map(|&e| c64::new(e, 0.0)).collect()
    }

    fn try_sweep(
        &self,
        ports: &[WavePortSpec],
        omegas: &[f64],
    ) -> Result<WavePortSpecSweep, DrivenError> {
        let eps = self.eps_c();
        solve_wave_port_spec_sweep_on_space::<B>(
            &self.space,
            &self.sec.extruded.mesh,
            DrivenMaterials::Scalar(&eps),
            None,
            &DrivenBcs {
                pec_interior_mask: &self.mask,
            },
            ports,
            &[],
            omegas,
            SolverMode::Direct,
            &device(),
        )
    }

    fn sweep(&self, ports: &[WavePortSpec], omegas: &[f64]) -> WavePortSpecSweep {
        self.try_sweep(ports, omegas)
            .expect("p=2 strip-line spec sweep")
    }

    /// [`Self::try_sweep`] with an explicit solver mode.
    fn try_sweep_with_mode(
        &self,
        ports: &[WavePortSpec],
        omegas: &[f64],
        mode: SolverMode,
    ) -> Result<WavePortSpecSweep, DrivenError> {
        let eps = self.eps_c();
        solve_wave_port_spec_sweep_on_space::<B>(
            &self.space,
            &self.sec.extruded.mesh,
            DrivenMaterials::Scalar(&eps),
            None,
            &DrivenBcs {
                pec_interior_mask: &self.mask,
            },
            ports,
            &[],
            omegas,
            mode,
            &device(),
        )
    }
}

/// `e^{−jβL}`.
fn phase(beta: f64, len: f64) -> c64 {
    c64::new(0.0, -beta * len).exp()
}

/// Largest `σ_max(S)²` bound used here: `max_j Σ_i |S_ij|²` (column power).
fn max_column_power(s: &[c64], n: usize) -> f64 {
    (0..n)
        .map(|j| (0..n).map(|i| s[i * n + j].norm_sqr()).sum::<f64>())
        .fold(0.0, f64::max)
}

fn max_asym(s: &[c64], n: usize) -> f64 {
    let mut w = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            w = w.max((s[i * n + j] - s[j * n + i]).norm());
        }
    }
    w
}

fn line(c: &HybridChannelReport) -> &geode_core::driven::ports::HybridLineReport {
    c.line.as_ref().expect("line quantities on a strip face")
}

// ---------------------------------------------------------------------------
// 1. Homogeneous limit at p=2: pins the flux
// ---------------------------------------------------------------------------

/// **Homogeneous limit at p=2.** The `hybrid_wave_port.rs` fixture
/// (`8 × 4 × 4`, uniform `ε_r = 2.2`, single-mode band): the hybrid path
/// through `wave_p2.rs` reproduces the geometric p=2 [`PortMedium`] path —
/// S elementwise ≤ 1e-6 and `β` ≤ 1e-8 — because the p=2 hybrid flux
/// `f̂ = S_p w` is the p=2 geometric flux `S_p e` when `E_z = 0`, and the
/// hybrid `y = β` is the isotropic medium's `β/μ_r`. The lifted hybrid flux
/// satisfies `f̂ᵀE_t = 1` with the p=2 trace mass
/// ([`HybridWavePort::modal_fluxes_on_space`]). The hybrid report is
/// present with one channel per port and `E_z` energy fraction at round-off.
#[test]
fn homogeneous_limit_matches_the_port_medium_path_at_p2() {
    let g = extruded_rect_waveguide_mesh(8, 4, 4, 2.0, 1.0, 1.2);
    let eps_r = 2.2;
    let eps = vec![eps_r; g.mesh.n_tets()];
    let omegas = [1.3, 1.6, 1.9];
    let space = HcurlSpace::build(&g.mesh, ElementOrder::P2);
    let mask = space
        .pec_interior_mask(&g.mesh, &[&g.sidewall_faces])
        .expect("p=2 PEC mask");
    let bcs = DrivenBcs {
        pec_interior_mask: &mask,
    };
    let eps_c: Vec<c64> = eps.iter().map(|&e| c64::new(e, 0.0)).collect();
    let mat = DrivenMaterials::Scalar(&eps_c);

    let medium = PortMedium::isotropic(c64::new(eps_r, 0.0), 1.0);
    let geo = |faces: &[[u32; 3]]| {
        wave_port_from_faces_on_space(&space, &g.mesh, faces, &[one()])
            .expect("geometric p=2 port")
            .with_medium(medium)
    };
    let reference = solve_wave_port_sweep_on_space::<B>(
        &space,
        &g.mesh,
        mat,
        None,
        &bcs,
        &[geo(&g.port1_faces), geo(&g.port2_faces)],
        &[],
        &omegas,
        SolverMode::Direct,
        &device(),
    )
    .unwrap();

    let mk = |faces: &[[u32; 3]]| {
        WavePortSpec::from(
            HybridWavePort::new(
                HybridPortFace::from_volume(&g.mesh, faces, &eps).expect("hybrid face"),
                vec![one()],
            )
            .with_opts(quiet()),
        )
    };
    let ports = [mk(&g.port1_faces), mk(&g.port2_faces)];
    let hybrid = solve_wave_port_spec_sweep_on_space::<B>(
        &space,
        &g.mesh,
        mat,
        None,
        &bcs,
        &ports,
        &[],
        &omegas,
        SolverMode::Direct,
        &device(),
    )
    .unwrap();
    assert_eq!(hybrid.hybrid.len(), 2, "one report per port");
    // f̂ᵀE_t = 1 on the p=2 DOFs.
    if let WavePortSpec::Hybrid(h) = &ports[0] {
        for &w in &omegas {
            let ch = h.modal_fluxes_on_space(&space, &g.mesh, w).unwrap();
            assert_eq!(ch[0].e_t.len(), space.n_dofs());
            let n: c64 = ch[0]
                .flux
                .iter()
                .zip(&ch[0].e_t)
                .fold(c64::new(0.0, 0.0), |a, (&f, &e)| a + f * e);
            println!("ω = {w}: f̂ᵀE_t = {n}");
            assert!((n - 1.0).norm() < 1e-12, "f̂ᵀE_t = {n}");
        }
    }
    let mut worst_s = 0.0_f64;
    let mut worst_b = 0.0_f64;
    for (r, h) in reference.iter().zip(&hybrid.points) {
        for (a, b) in r.s.iter().zip(&h.s) {
            worst_s = worst_s.max((a - b).norm());
        }
        for (a, b) in r.beta.iter().zip(&h.beta) {
            worst_b = worst_b.max((a - b).norm() / a.norm());
        }
        println!(
            "ω = {}: S11 {:.6e} / {:.6e}, S21 {:.8} / {:.8}, β {} / {}",
            r.omega, r.s[0], h.s[0], r.s[2], h.s[2], r.beta[0], h.beta[0]
        );
    }
    println!("p=2 homogeneous limit: max |ΔS| = {worst_s:.3e}, max |Δβ|/|β| = {worst_b:.3e}");
    assert!(worst_s <= 1e-6, "max |ΔS| = {worst_s:e}");
    assert!(worst_b <= 1e-8, "max |Δβ|/|β| = {worst_b:e}");
    for rep in &hybrid.hybrid {
        for pt in &rep.points {
            assert_eq!(pt.channels.len(), 1);
            assert_eq!(pt.n_propagating, 1);
            assert!(pt.multiplicity_certified);
            assert!(pt.channels[0].ez_energy_fraction <= 1e-10);
        }
    }
    assert!(hybrid.warnings.is_empty(), "{:?}", hybrid.warnings);
}

// ---------------------------------------------------------------------------
// 2. Straight shielded microstrip at p=2
// ---------------------------------------------------------------------------

/// Shielded microstrip, `ε_r = 4.4`, `w/h = 1`, `8h × 5h` box, with the
/// mesh of [`mesh_opts`] (`h_min = 0.2`, 288 triangles: the p=2 3-D solve
/// is the cost of this file, about 10 s per frequency for the direct
/// factorization of a 25k-complex-DOF section on this host).
fn microstrip_face() -> StripFaceMesh {
    ShieldedStripFace::microstrip(8.0, 5.0, 1.0, 1.0, 4.4).build(&mesh_opts())
}

/// **Straight shielded microstrip section at p=2** (`L = 2h`, 4 slabs),
/// the p=2 machinery driven by the quasi-TEM mode of the p=2 face pencil,
/// over two frequencies.
/// Bars from #817, as at p=1: `|S21| − 1` within 0.02, `|S11| < 0.03`,
/// `|S21 − e^{−jβL}| < 0.05`, reciprocity 1e-8, column power ≤ 1 + 1e-6.
/// The default accuracy estimate stays on: every channel reports a `β`
/// estimate at an observed rate in `[0.5, 4]` and a `Z` estimate at an
/// observed impedance rate, with no unavailable-estimate warning. The port's
/// `β` equals the p=2 2-D solve of the source face to 1e-10, and `Z_PI`,
/// `Z_PV`, `Z_VI` and the current equal [`mode_line_quantities_p2`] on the
/// port's own face and voltage path to 1e-9. The face masks built through the p=2 space
/// ([`HybridPortFace::with_interior_pec_on_space`]) are those of the p=1
/// volume-mask route.
///
/// Measured (release, `L = 6h`, 12 slabs, `h_min = 0.1`): `β/k₀` 1.7597 at
/// `k₀h = 0.05` (p=1: 1.7631), `|S11|` 4.0e-4 (p=1: 2.3e-3),
/// `|S21 − e^{−jβL}|` 1.4e-4 (p=1: 2.2e-3); `Z_PI` 68.52 Ω with an observed
/// singular rate of 1.04, the `β` estimate 0.09 %.
#[test]
fn straight_microstrip_section_goldens_at_p2() {
    let face = microstrip_face();
    let len = 2.0;
    let s2 = SectionP2::new(&face, 4, len);
    let (mesh, space, mask) = (&s2.sec.extruded.mesh, &s2.space, &s2.mask);
    println!(
        "3-D p=2: {} tets, {} DOFs, {} free (p=1: {} edges, {} free); face {} tris, {} p=2 \
         transverse DOFs, max modes {}",
        mesh.n_tets(),
        space.n_dofs(),
        mask.iter().filter(|&&k| k).count(),
        mesh.edges().len(),
        s2.sec.pec_interior_mask.iter().filter(|&&k| k).count(),
        face.mesh.n_tris(),
        face.masks.p2_masks(&face.mesh).interior_dof_mask.len(),
        face.masks
            .p2_masks(&face.mesh)
            .interior_dof_mask
            .iter()
            .filter(|&&k| k)
            .count()
    );

    // The p=2 mask route to a port face: the same PEC set as the p=1 one.
    let p1 = s2.sec.port_faces().unwrap();
    for (i, faces) in [&s2.sec.extruded.port1_faces, &s2.sec.extruded.port2_faces]
        .into_iter()
        .enumerate()
    {
        let via_space = HybridPortFace::from_volume(mesh, faces, &s2.sec.eps_tet)
            .unwrap()
            .with_interior_pec_on_space(space, mask)
            .unwrap();
        assert_eq!(via_space.interior_edge_mask, p1[i].interior_edge_mask);
        assert_eq!(via_space.free_node_mask, p1[i].free_node_mask);
        assert_eq!(via_space.conductors.len(), 1);
        assert_eq!(via_space.conductors[0].nodes, p1[i].conductors[0].nodes);
        assert_eq!(
            via_space.conductors[0].voltage_path,
            p1[i].conductors[0].voltage_path
        );
    }

    let ports = s2
        .sec
        .hybrid_ports(1, HybridWavePortOpts::default())
        .unwrap();
    let omegas = [0.1, 0.2];
    let out = s2.sweep(&ports, &omegas);
    for w in &out.warnings {
        println!("warning: {}", w.message);
    }
    let mut worst = [0.0_f64; 5];
    for (i, p) in out.points.iter().enumerate() {
        let (s11, s21, s12, s22) = (p.s[0], p.s[2], p.s[1], p.s[3]);
        let b = p.beta[0].re;
        let d21 = (s21 - phase(b, len)).norm();
        let col = max_column_power(&p.s, 2);
        println!(
            "ω = {}: β/k₀ = {:.6} (ε_eff {:.5}), |S11| = {:.3e}, |S22| = {:.3e}, |S21| − 1 = \
             {:+.2e}, |S21 − e^(−jβL)| = {:.3e}, |S12 − S21| = {:.1e}, column power {:.10}",
            p.omega,
            b / p.omega,
            (b / p.omega).powi(2),
            s11.norm(),
            s22.norm(),
            s21.norm() - 1.0,
            d21,
            (s12 - s21).norm(),
            col
        );
        worst[0] = worst[0].max((s21.norm() - 1.0).abs());
        worst[1] = worst[1].max(s11.norm().max(s22.norm()));
        worst[2] = worst[2].max(d21);
        worst[3] = worst[3].max((s12 - s21).norm());
        worst[4] = worst[4].max(col);
        assert!((s21.norm() - 1.0).abs() <= 0.02);
        assert!(s11.norm() < 0.03 && s22.norm() < 0.03);
        assert!(d21 < 0.05);
        assert!((s12 - s21).norm() < 1e-8);
        assert!(col <= 1.0 + 1e-6);

        // Same β and current as the p=2 2-D solve of the source face.
        let masks = face.masks.p2_masks(&face.mesh);
        let set = solve_hybrid_port_modes_p2(
            &face.mesh,
            &face.eps_r,
            &masks.interior_dof_mask,
            &masks.free_node_mask,
            p.omega,
            &HybridPortOpts::default(),
        )
        .unwrap();
        assert_eq!(set.n_propagating, 1, "single-mode band");
        let rel_b = (set.modes[0].beta.re - b).abs() / b;
        assert!(rel_b <= 1e-10, "β vs the 2-D p=2 face solve: {rel_b:e}");
        for r in &out.hybrid {
            let pt = &r.points[i];
            assert_eq!(pt.n_propagating, 1);
            assert!(pt.multiplicity_certified && !pt.multiplicity_retried);
            assert_eq!(pt.channels.len(), 1);
            let c = &pt.channels[0];
            let l = line(c);
            assert_eq!(l.currents.len(), 1);
            assert!(l.z_pi.is_finite() && l.z_pi > 0.0);
            assert!(l.z_pv.is_some_and(|z| z.is_finite() && z > 0.0));
            assert!(l.z_vi.is_some_and(|z| z.is_finite() && z > 0.0));
            assert!(!l.no_net_current);
            // The line quantities are those of the p=2 2-D solve on the
            // port's own face and voltage path.
            let WavePortSpec::Hybrid(h) = &ports[r.port] else {
                panic!("a hybrid port");
            };
            let pf = &h.face;
            let (pm, conductor) = (&pf.projection.tri_mesh, &pf.conductors[0]);
            let two_d = pf
                .solve_modes_p2(p.omega, &HybridPortOpts::default())
                .unwrap();
            let pec: Vec<bool> = pf.interior_edge_mask.iter().map(|&f| !f).collect();
            let lq = mode_line_quantities_p2(
                pm,
                &pf.eps_r,
                &two_d.modes[0],
                p.omega,
                &conductor_nodes_p2(pm, &conductor.nodes, &pec),
                Some(&conductor.voltage_path),
            )
            .unwrap()
            .unwrap();
            let rel = |a: f64, b: f64| (a - b).abs() / b;
            assert!(rel(l.currents[0].abs(), lq.current) <= 1e-9);
            assert!(
                rel(l.z_pi, lq.z_pi) <= 1e-9,
                "Z_PI: {} vs {}",
                l.z_pi,
                lq.z_pi
            );
            assert!(rel(l.z_pv.unwrap(), lq.z_pv.unwrap()) <= 1e-9);
            assert!(rel(l.z_vi.unwrap(), lq.z_vi.unwrap()) <= 1e-9);
            let acc = c.accuracy.as_ref().expect("a β accuracy estimate");
            let za = c
                .impedance_accuracy
                .as_ref()
                .expect("a line-impedance accuracy estimate");
            assert!(
                (0.5..=4.0).contains(&acc.rate),
                "observed β rate {}",
                acc.rate
            );
            assert!(za.z_pv.is_some_and(|z| z.rate_observed));
            assert!(
                (0.5..=2.0).contains(&za.z_pi.rate),
                "observed impedance rate {}",
                za.z_pi.rate
            );
            println!(
                "  port {}: Z_PI {:.4}, Z_PV {:.4}, Z_VI {:.4}, |I| {:.6e}; |Δβ|/β vs 2-D = \
                 {rel_b:.1e}; residual {:.1e} floor {:.1e} accepted-at-floor {}; β estimate \
                 {:.3} % at rate {:.3} (E_z fraction {:.2}); Z_PI estimate {:.3} % at rate \
                 {:.3}; Z_PV estimate {:.3} % at rate {:.3}",
                r.port,
                l.z_pi,
                l.z_pv.unwrap(),
                l.z_vi.unwrap(),
                l.currents[0].abs(),
                c.residual,
                c.residual_floor,
                c.floor_accepted,
                100.0 * acc.estimate,
                acc.rate,
                acc.ez_energy_fraction,
                100.0 * za.z_pi.estimate,
                za.z_pi.rate,
                100.0 * za.z_pv.as_ref().unwrap().estimate,
                za.z_pv.as_ref().unwrap().rate,
            );
        }
    }
    println!(
        "worst: ||S21|−1| {:.2e}, |S11| {:.2e}, |S21 − e^(−jβL)| {:.2e}, reciprocity {:.1e}, \
         column power {:.10}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
    for w in &out.warnings {
        assert!(
            !matches!(
                w.kind,
                PortWarningKind::AccuracyUnavailable { .. }
                    | PortWarningKind::ImpedanceAccuracyUnavailable { .. }
                    | PortWarningKind::MultiplicityUncertified { .. }
            ),
            "{}",
            w.message
        );
    }
    assert_eq!(out.hybrid.len(), 2);
    assert!(out.hybrid.iter().all(|r| r.observed_rates.is_some()));
    assert!(out.hybrid.iter().all(|r| r.n_conductors == 1));
}

// ---------------------------------------------------------------------------
// 3. Exactly degenerate pair at p=2: cluster capture and Procrustes tracking
// ---------------------------------------------------------------------------

/// Quasi-static per-line even / odd `(ε_eff, Z)` of a symmetric two-strip
/// face from the **P2** electrostatic capacitance matrix: strips at
/// `(1, 1)` / `(1, −1)`, the shield at 0; per-line `c = E/2` with
/// `E = ψᵀS_εψ` on the P2-Lagrange nodes (the p=2 twin of `even_odd_qs`).
fn even_odd_qs_p2(face: &StripFaceMesh) -> [(f64, f64); 2] {
    let mesh = &face.mesh;
    let n_nodes = mesh.n_nodes();
    let edges = mesh.edges();
    let ones = vec![1.0; mesh.n_tris()];
    [1.0, -1.0].map(|v2| {
        let dir: Vec<Option<f64>> = (0..n_dof_2d_p2_lagrange(mesh))
            .map(|k| {
                let (c0, c1) = (&face.conductor_nodes[0], &face.conductor_nodes[1]);
                if k < n_nodes {
                    if c0[k] {
                        Some(1.0)
                    } else if c1[k] {
                        Some(v2)
                    } else if face.shield_nodes[k] {
                        Some(0.0)
                    } else {
                        None
                    }
                } else {
                    let e = k - n_nodes;
                    if !face.masks.pec_edges[e] {
                        return None;
                    }
                    let [a, b] = edges[e];
                    let (a, b) = (a as usize, b as usize);
                    if c0[a] && c0[b] {
                        Some(1.0)
                    } else if c1[a] && c1[b] {
                        Some(v2)
                    } else {
                        Some(0.0)
                    }
                }
            })
            .collect();
        let c_eps = 0.5 * electrostatic_2d_p2(mesh, &face.eps_r, &dir).energy;
        let c_air = 0.5 * electrostatic_2d_p2(mesh, &ones, &dir).energy;
        (c_eps / c_air, ETA_0_OHM / (c_eps * c_air).sqrt())
    })
}

/// **Homogeneous two-strip stripline at p=2** (`ε_r = 2.2` everywhere): the
/// two TEM modes are **exactly** degenerate (`β = k₀√ε`, the discrete
/// gradient of the P2 electrostatic potential), so the solver's basis inside
/// the cluster is arbitrary. The p=2 port captures the cluster at the first
/// frequency, rotates it to the canonical even / odd basis (orthogonal
/// conductor currents, odd first) and tracks it as a subspace by the
/// orthogonal Procrustes rotation. Checks: `degenerate_clusters = 1`,
/// `cluster_size = 2`, currents `I₂/I₁ = −1, +1` to 1e-9, tracking overlaps
/// ≥ 1 − 1e-9 at every later frequency (the TEM subspace is ω-independent),
/// `β/(k₀√ε) − 1 ≤ 1e-9`, per-line `Z_PI = Z_PV = Z_VI` equal to the P2
/// quasi-static even / odd impedances to 1e-7, each mode's `S21` is
/// `e^{−jβL}` within 0.05, even–odd conversion ≤ 2e-3, reciprocity and
/// passivity; no warning. The canonical cluster basis is biorthogonal on
/// the p=2 DOFs (`f̂_mᵀE_{t,n} = δ_mn` to 1e-10,
/// [`HybridWavePort::modal_fluxes_on_space`]). Section `L = 2h` (4 slabs) over three
/// frequencies.
#[test]
fn degenerate_stripline_pair_is_captured_and_tracked_at_p2() {
    let (w, gap, eps) = (1.0, 0.5, 2.2);
    let face = ShieldedStripFace {
        box_width: 10.0,
        box_height: 4.0,
        h: 2.0,
        strips: vec![[-0.5 * gap - w, -0.5 * gap], [0.5 * gap, 0.5 * gap + w]],
        thickness: 0.0,
        eps_below: eps,
        eps_above: eps,
    }
    .build(&mesh_opts());
    let qs = even_odd_qs_p2(&face);
    println!(
        "P2 quasi-static: even ε_eff {:.6} Z {:.6} Ω; odd ε_eff {:.6} Z {:.6} Ω; single-strip \
         Z_qs {:.6} Ω",
        qs[0].0,
        qs[0].1,
        qs[1].0,
        qs[1].1,
        quasi_static_line_p2(&face, 0).z0
    );
    let len = 2.0;
    let s2 = SectionP2::new(&face, 4, len);
    let ports = s2.sec.hybrid_ports(2, quiet()).unwrap();
    let omegas = [0.05, 0.1, 0.2];
    let out = s2.sweep(&ports, &omegas);
    // f̂_mᵀE_{t,n} = δ_mn on the p=2 DOFs, inside the canonical cluster.
    if let WavePortSpec::Hybrid(h) = &ports[0] {
        for &w in &omegas {
            let ch = h
                .modal_fluxes_on_space(&s2.space, &s2.sec.extruded.mesh, w)
                .unwrap();
            let mut pairing = [[c64::new(0.0, 0.0); 2]; 2];
            for (m, a) in ch.iter().enumerate() {
                for (n, b) in ch.iter().enumerate() {
                    pairing[m][n] = a
                        .flux
                        .iter()
                        .zip(&b.e_t)
                        .fold(c64::new(0.0, 0.0), |acc, (&f, &e)| acc + f * e);
                }
            }
            let worst = pairing
                .iter()
                .enumerate()
                .map(|(m, row)| {
                    row.iter()
                        .enumerate()
                        .map(|(n, &x)| (x - if m == n { one() } else { c64::new(0.0, 0.0) }).norm())
                        .fold(0.0_f64, f64::max)
                })
                .fold(0.0_f64, f64::max);
            println!("ω = {w}: f̂ᵀE_t pairing {pairing:?}, worst |Δ| from δ {worst:.2e}");
            assert!(worst <= 1e-10, "biorthogonality {worst:e}");
        }
    }
    for (i, p) in out.points.iter().enumerate() {
        let n = 4;
        assert!(max_asym(&p.s, n) < 1e-8);
        assert!(max_column_power(&p.s, n) <= 1.0 + 1e-6);
        let conv = p.s[2 * n + 1].norm().max(p.s[3 * n].norm());
        for (r, rep) in out.hybrid.iter().enumerate() {
            let pt = &rep.points[i];
            assert_eq!((pt.n_propagating, pt.degenerate_clusters), (2, 1));
            assert!(pt.multiplicity_certified);
            for (c, ch) in pt.channels.iter().enumerate() {
                assert_eq!(ch.cluster_size, 2);
                let l = line(ch);
                let ratio = l.currents[1] / l.currents[0];
                // Canonical order: odd (larger current per unit power) first.
                let (want, (_, z_qs)) = if c == 0 { (-1.0, qs[1]) } else { (1.0, qs[0]) };
                let rb = ch.beta.re / (p.omega * eps.sqrt()) - 1.0;
                if r == 0 {
                    println!(
                        "ω = {}: ch {c} ({}): β/(k₀√ε) − 1 = {rb:+.1e}, I₂/I₁ {ratio:+.12}, Z_PI \
                         {:.6} Z_PV {:.6} Z_VI {:.6} (P2 quasi-static {z_qs:.6}), overlap {:?}, \
                         |S21 − e^(−jβL)| {:.2e}",
                        p.omega,
                        if c == 0 { "odd" } else { "even" },
                        l.z_pi,
                        l.z_pv.unwrap(),
                        l.z_vi.unwrap(),
                        ch.track_overlap,
                        (p.s[(2 + c) * n + c] - phase(ch.beta.re, len)).norm()
                    );
                    assert!((p.s[(2 + c) * n + c] - phase(ch.beta.re, len)).norm() < 0.05);
                }
                assert!(rb.abs() <= 1e-9, "exact TEM at p=2: {rb:e}");
                assert!((ratio - want).abs() <= 1e-9, "canonical basis: {ratio}");
                assert!(l.z_pv.is_some() && l.z_vi.is_some());
                for z in [l.z_pi, l.z_pv.unwrap(), l.z_vi.unwrap()] {
                    assert!(
                        (z / z_qs - 1.0).abs() <= 1e-7,
                        "Z {z} vs P2 quasi-TEM {z_qs}"
                    );
                }
                if let Some(ov) = ch.track_overlap {
                    assert!(ov >= 1.0 - 1e-9, "subspace tracking overlap {ov}");
                }
            }
        }
        println!("  even–odd conversion max |S| = {conv:.2e}");
        assert!(conv <= 2e-3);
    }
    for w in &out.warnings {
        println!("warning: {}", w.message);
    }
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
}

// ---------------------------------------------------------------------------
// 4. A degenerate cluster without a canonical basis at p=2
// ---------------------------------------------------------------------------

/// **C4v square coax at p=2** above the TE11-like cutoff (`ε_r = 1`): the
/// TE11-like pair is exactly degenerate on the symmetric face, but one
/// conductor cannot separate two modes, so the port keeps the solver's basis,
/// warns ([`PortWarningKind::NonCanonicalClusterBasis`], once per port) and
/// still tracks the pair as a subspace across the sweep (overlaps ≥ 0.99);
/// S stays reciprocal and passive. Reporting only the TEM plus one member of
/// the pair is an `InvalidPort` (it would split the cluster). A short
/// section (`L = a`, 2 slabs) over two frequencies.
#[test]
fn degenerate_cluster_without_canonical_basis_warns_and_tracks_at_p2() {
    let face = square_coax_face(1.0, 6, 2, 1.0);
    let s2 = SectionP2::new(&face, 2, 1.0);
    let masks = face.masks.p2_masks(&face.mesh);
    let set = solve_hybrid_port_modes_p2(
        &face.mesh,
        &face.eps_r,
        &masks.interior_dof_mask,
        &masks.free_node_mask,
        2.0,
        &HybridPortOpts::default(),
    )
    .unwrap();
    println!(
        "coax at k₀ = 2, p=2: {} propagating, β² = {:?}, clusters {}",
        set.n_propagating,
        set.modes.iter().map(|m| m.beta_sq).collect::<Vec<_>>(),
        set.diagnostics.degenerate_clusters
    );
    let omegas = [1.9, 2.1];
    let out = s2.sweep(&s2.sec.hybrid_ports(3, quiet()).unwrap(), &omegas);
    for (i, p) in out.points.iter().enumerate() {
        let n = 6;
        let asym = max_asym(&p.s, n);
        let col = max_column_power(&p.s, n);
        let pt = &out.hybrid[0].points[i];
        let sizes: Vec<usize> = pt.channels.iter().map(|c| c.cluster_size).collect();
        let ovs: Vec<Option<f64>> = pt.channels.iter().map(|c| c.track_overlap).collect();
        println!(
            "ω = {}: n_prop {}, cluster sizes {sizes:?}, overlaps {ovs:?}, reciprocity \
             {asym:.1e}, column power {col:.10}",
            p.omega, pt.n_propagating
        );
        assert_eq!(pt.n_propagating, 3);
        assert_eq!(sizes, vec![1, 2, 2]);
        assert!(ovs.iter().flatten().all(|&o| o >= 0.99));
        assert!(asym < 1e-8 && col <= 1.0 + 1e-6);
    }
    let w: Vec<_> = out
        .warnings
        .iter()
        .filter(|w| matches!(w.kind, PortWarningKind::NonCanonicalClusterBasis { .. }))
        .collect();
    for x in &w {
        println!("warning: {}", x.message);
    }
    assert_eq!(w.len(), 2, "one per port");
    for x in &w {
        assert!(matches!(
            &x.kind,
            PortWarningKind::NonCanonicalClusterBasis { channels, omega, .. }
                if channels == &vec![1, 2] && *omega == 1.9
        ));
    }
    let err = s2
        .try_sweep(&s2.sec.hybrid_ports(2, quiet()).unwrap(), &omegas[..1])
        .expect_err("a split cluster");
    println!("K = 2: {err}");
    assert!(
        matches!(&err, DrivenError::InvalidPort { reason, .. } if reason.contains("degenerate cluster"))
    );
}

// ---------------------------------------------------------------------------
// 5. The Phase 2 guards at p=2
// ---------------------------------------------------------------------------

/// **The Phase 2 guards at p=2.** On the two-strip stripline both TEM modes
/// form one exactly degenerate cluster, so a one-channel port would split
/// it: an `InvalidPort` that names the cluster. On the coax the TEM channel
/// is a simple mode, so a one-channel port is instead refused by the
/// **completeness guard**: the TE11-like pair would be unterminated. Typed
/// errors: a **lossy** hybrid face at p=2 is `UnsupportedAtOrder` naming
/// issue #1905 (no longer "Phase 3b"); a p=1 edge mask on the p=2 space is
/// `MaskDimMismatch`; the matrix-free path is `UnsupportedMatrixFree`. None
/// of these reaches a 3-D factorization.
#[test]
fn phase2_guards_hold_at_p2() {
    let eps = 2.2;
    let face = ShieldedStripFace {
        box_width: 10.0,
        box_height: 4.0,
        h: 2.0,
        strips: vec![[-1.5, -0.5], [0.5, 1.5]],
        thickness: 0.0,
        eps_below: eps,
        eps_above: eps,
    }
    .build(&mesh_opts());
    let s2 = SectionP2::new(&face, 2, 1.0);
    let err = s2
        .try_sweep(&s2.sec.hybrid_ports(1, quiet()).unwrap(), &[0.1])
        .expect_err("a split cluster");
    println!("K = 1 on two strips: {err}");
    assert!(
        matches!(&err, DrivenError::InvalidPort { reason, .. } if reason.contains("would split an exactly degenerate cluster of 2 modes"))
    );

    let coax = square_coax_face(1.0, 6, 2, 1.0);
    let c2 = SectionP2::new(&coax, 2, 1.0);
    let err = c2
        .try_sweep(&c2.sec.hybrid_ports(1, quiet()).unwrap(), &[2.0])
        .expect_err("an unterminated pair");
    println!("K = 1 on coax: {err}");
    assert!(matches!(&err, DrivenError::InvalidPort { reason, .. }
            if reason.contains("3 propagating mode(s) but only 1 reported channel(s)")
                && reason.contains("raise the port's mode count")));

    let mut lossy = s2.eps_c();
    for e in &mut lossy {
        *e = c64::new(e.re, -0.02 * e.re);
    }
    let mesh = &s2.sec.extruded.mesh;
    let mk = |faces: &[[u32; 3]]| {
        WavePortSpec::from(HybridWavePort::new(
            HybridPortFace::from_volume_lossy(mesh, faces, &lossy)
                .unwrap()
                .with_interior_pec(&mesh.edges(), &s2.sec.pec_interior_mask)
                .unwrap(),
            vec![one(); 2],
        ))
    };
    let ports = [
        mk(&s2.sec.extruded.port1_faces),
        mk(&s2.sec.extruded.port2_faces),
    ];
    let err = solve_wave_port_spec_sweep_on_space::<B>(
        &s2.space,
        mesh,
        DrivenMaterials::Scalar(&lossy),
        None,
        &DrivenBcs {
            pec_interior_mask: &s2.mask,
        },
        &ports,
        &[],
        &[0.1],
        SolverMode::Direct,
        &device(),
    )
    .expect_err("a lossy hybrid face at p=2");
    match &err {
        DrivenError::UnsupportedAtOrder { order, feature } => {
            assert_eq!(*order, ElementOrder::P2);
            println!("lossy at p=2: {feature}");
            assert!(feature.contains("#1905"), "{feature}");
            assert!(
                !feature.contains("Phase 3b") && !feature.contains("P3b"),
                "{feature}"
            );
        }
        other => panic!("expected UnsupportedAtOrder, got {other:?}"),
    }

    let ports = s2.sec.hybrid_ports(2, quiet()).unwrap();
    let eps = s2.eps_c();
    let err = solve_wave_port_spec_sweep_on_space::<B>(
        &s2.space,
        mesh,
        DrivenMaterials::Scalar(&eps),
        None,
        &DrivenBcs {
            pec_interior_mask: &s2.sec.pec_interior_mask,
        },
        &ports,
        &[],
        &[0.1],
        SolverMode::Direct,
        &device(),
    )
    .expect_err("a p=1 edge mask on a p=2 space");
    assert!(matches!(err, DrivenError::MaskDimMismatch { .. }));
    let err = s2
        .try_sweep_with_mode(
            &ports,
            &[0.1],
            SolverMode::IterativeMatrixFree(IterativeSettings::default()),
        )
        .expect_err("the matrix-free path");
    assert!(matches!(err, DrivenError::UnsupportedMatrixFree { .. }));
}

// ---------------------------------------------------------------------------
// 6. Evanescent termination and the complex-pair 2×2 block at p=2
// ---------------------------------------------------------------------------

/// **Evanescent termination and the complex-pair 2×2 block at p=2.** The
/// `hybrid_wave_port.rs` fixture (slab `ε_r = 4` below `y = b/2`), on an
/// `8 × 4` face where the p=2 pencil collides the LSE₁₁/LSM₁₁ evanescent
/// pair (#1904; measured `β² = −2.021 ± 0.043j` at `k₀ = 1.96`), with 3
/// termination slots: two propagating modes are reported and the window is
/// filled beyond them — one real evanescent mode and the pair, the pair
/// terminated as its reciprocal 2×2 modal block (one
/// [`PortWarningKind::ComplexPairTerminated`] per port naming the mode
/// indices 3–4), or three real evanescent modes where the face resolves
/// the pair (`k₀ = 2.0`). S is reciprocal to 1e-8 and passive, and moves
/// only slightly against the unterminated run (a straight guide barely
/// excites the evanescent modes). A pair in a reported slot is an explicit
/// error.
#[test]
fn complex_pair_is_terminated_as_a_reciprocal_block_at_p2() {
    let g = extruded_rect_waveguide_mesh(8, 4, 2, 2.0, 1.0, 0.6);
    let eps: Vec<f64> = g
        .mesh
        .tets
        .iter()
        .map(|t| {
            let yc = t.iter().map(|&v| g.mesh.nodes[v as usize][1]).sum::<f64>() / 4.0;
            if yc < 0.5 { 4.0 } else { 1.0 }
        })
        .collect();
    let space = HcurlSpace::build(&g.mesh, ElementOrder::P2);
    let mask = space
        .pec_interior_mask(&g.mesh, &[&g.sidewall_faces])
        .expect("p=2 PEC mask");
    let run = |k: usize, opts: HybridWavePortOpts| {
        let one = vec![one(); k];
        let mk = |faces: &[[u32; 3]]| {
            WavePortSpec::from(
                HybridWavePort::new(
                    HybridPortFace::from_volume(&g.mesh, faces, &eps).expect("hybrid face"),
                    one.clone(),
                )
                .with_opts(opts),
            )
        };
        let ports = [mk(&g.port1_faces), mk(&g.port2_faces)];
        let eps_c: Vec<c64> = eps.iter().map(|&e| c64::new(e, 0.0)).collect();
        solve_wave_port_spec_sweep_on_space::<B>(
            &space,
            &g.mesh,
            DrivenMaterials::Scalar(&eps_c),
            None,
            &DrivenBcs {
                pec_interior_mask: &mask,
            },
            &ports,
            &[],
            &[1.96, 2.0],
            SolverMode::Direct,
            &device(),
        )
    };
    let face = HybridPortFace::from_volume(&g.mesh, &g.port1_faces, &eps).unwrap();
    let raw = face
        .solve_modes_p2(
            1.96,
            &HybridPortOpts {
                n_evanescent: 3,
                carry_complex_pairs: true,
                ..Default::default()
            },
        )
        .unwrap();
    println!(
        "p=2 slab face (8 × 4) at k₀ = 1.96: {} propagating, β² = {:?}, pairs {:?}",
        raw.n_propagating,
        raw.modes.iter().map(|m| m.beta_sq).collect::<Vec<_>>(),
        raw.complex_pairs
            .iter()
            .map(|p| p.mode.beta_sq)
            .collect::<Vec<_>>()
    );
    assert!(
        !raw.complex_pairs.is_empty(),
        "the p=2 pencil carries the pair"
    );

    let opts = HybridWavePortOpts {
        n_termination_evanescent: 3,
        accuracy: None,
        ..Default::default()
    };
    let out = run(2, opts).expect("the terminated p=2 sweep");
    let pair_warnings: Vec<_> = out
        .warnings
        .iter()
        .filter(|w| matches!(w.kind, PortWarningKind::ComplexPairTerminated { .. }))
        .collect();
    for w in &out.warnings {
        println!("WARNING [port {}] {}", w.port, w.message);
    }
    assert_eq!(pair_warnings.len(), 2, "one per port");
    let mut pair_points = [0usize; 2];
    for (port, r) in out.hybrid.iter().enumerate() {
        for p in &r.points {
            println!(
                "port {port}, k₀ = {}: β² = {:?}, termination: {} real, {} pair(s)",
                p.omega,
                p.channels.iter().map(|c| c.beta_sq).collect::<Vec<_>>(),
                p.termination_real,
                p.termination_pairs
            );
            assert_eq!(p.channels.len(), 2);
            // The window is filled: a pair takes two slots.
            assert_eq!(p.termination_real + 2 * p.termination_pairs, 3);
            pair_points[port] += p.termination_pairs;
        }
    }
    for (port, w) in pair_warnings.iter().enumerate() {
        assert_eq!(w.port, port);
        let PortWarningKind::ComplexPairTerminated {
            mode_indices,
            beta_sq,
            n_omegas,
            ..
        } = &w.kind
        else {
            unreachable!()
        };
        println!(
            "port {port}: pair modes {mode_indices:?}, β² = {:.5} ± {:.3e}j, {n_omegas} frequency(ies)",
            beta_sq.re,
            beta_sq.im.abs()
        );
        assert_eq!(*mode_indices, [3, 4]);
        assert!(beta_sq.im.abs() > 1e-3 && beta_sq.re < 0.0);
        assert_eq!(*n_omegas, pair_points[port]);
        assert!(*n_omegas >= 1);
    }
    let bare = run(2, quiet()).expect("the unterminated p=2 sweep");
    for (p, b) in out.points.iter().zip(&bare.points) {
        let n = p.n_channels;
        let rec = max_asym(&p.s, n);
        let col = max_column_power(&p.s, n);
        let diff =
            p.s.iter()
                .zip(&b.s)
                .map(|(x, y)| (x - y).norm())
                .fold(0.0, f64::max);
        println!(
            "k0 = {}: β = {:?}, recip {rec:.1e}, column power {col:.10}, max |ΔS| vs unterminated {diff:.2e}",
            p.omega, p.beta
        );
        assert!(rec < 1e-8, "reciprocity {rec}");
        assert!(col <= 1.0 + 1e-6, "column power {col}");
        assert!(diff < 0.05, "terminating the pair moved S by {diff}");
    }
    // A pair in a reported slot is an explicit error.
    let err = run(4, quiet()).expect_err("a reported pair");
    println!("K_p = 4: {err}");
    assert!(
        matches!(&err, DrivenError::InvalidPort { reason, .. } if reason.contains("complex-conjugate pair"))
    );
}
