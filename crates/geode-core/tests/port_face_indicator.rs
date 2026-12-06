//! Epic #835 Phase 5a (issue #1884): the per-triangle port-face error
//! indicator of
//! [`mode_local_indicator`](geode_core::analytic::port_mode_accuracy::mode_local_indicator).
//!
//! Golden (the epic's Phase 5 golden, restated per indicator): on a
//! deliberately coarse shielded microstrip face, at least 50 % of the
//! quasi-TEM mode's indicator mass `Σ η_T²` lies within `2 h₀` of the strip
//! edges, where the field has its `r^{-1/2}` singularity. `h₀` is the coarse
//! [`mesh_size`](geode_core::analytic::port_mode_accuracy::mesh_size).
//!
//! Phase 5b (issue #1898) turns the indicator into marks:
//! [`PortMarks`](geode_core::adapt::port_marking::PortMarks) decides, per
//! propagating mode, **whether** the face is refined (its `β` estimate above
//! the configured threshold), **where** (the Dörfler bulk set of `η_T²`) and
//! **whom** (the tets behind the selected triangles of the tagged face). On
//! the same face, extruded into a volume whose `z = 0` end is tagged as the
//! port, the tests pin the owner tet IDs of an over-threshold mode, the empty
//! selection at or below the threshold, and the difference between a missing
//! mode match and a measured zero error.

use std::sync::OnceLock;

use geode_core::adapt::driver::dorfler_mark;
use geode_core::adapt::port_marking::{ModeMarkInput, ModeMarking, PortFaceOwners, PortMarks};
use geode_core::analytic::microstrip::{ShieldedStripFace, StripMeshOpts};
use geode_core::analytic::port_mode_accuracy::{
    DEFAULT_ACCURACY_THRESHOLD, MATCH_MIN_OVERLAP, ModeAccuracy, UniformRefinement,
    match_refined_modes, mesh_size, mode_accuracy, mode_accuracy_from_matches,
    mode_local_indicator,
};
use geode_core::analytic::port_modes::{
    HybridPortMode, HybridPortModeSet, HybridPortOpts, assemble_hybrid_blocks,
    solve_hybrid_port_modes, sparse_matvec, transverse_pairing_vector,
};
use geode_core::analytic::waveguide::TriMesh;
use geode_core::driven::ports::{HybridPortFace, strip_line_section};
use geode_core::mesh::{TaggedTetMesh, TetMesh};

fn solve(
    mesh: &TriMesh,
    eps_r: &[f64],
    interior_edge_mask: &[bool],
    free_node_mask: &[bool],
    k0: f64,
    opts: &HybridPortOpts,
) -> HybridPortModeSet {
    solve_hybrid_port_modes(mesh, eps_r, interior_edge_mask, free_node_mask, k0, opts)
        .unwrap_or_else(|e| panic!("hybrid solve at k0 = {k0}: {e}"))
}

/// Distance from a triangle centroid to the nearest strip edge (the two ends
/// of the strip on the interface line).
fn distance_to_strip_edges(mesh: &TriMesh, t: &[u32; 3], strip: [f64; 2], y: f64) -> f64 {
    let c = t.iter().fold([0.0; 2], |mut c, &v| {
        let p = mesh.nodes[v as usize];
        c[0] += p[0] / 3.0;
        c[1] += p[1] / 3.0;
        c
    });
    [strip[0], strip[1]]
        .into_iter()
        .map(|x| (c[0] - x).hypot(c[1] - y))
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn indicator_mass_lies_within_two_mesh_sizes_of_the_strip_edges() {
    let (wb, h, w, er, k0) = (20.0, 1.0, 1.0, 4.4, 0.0025);
    let opts = StripMeshOpts {
        h_min: 0.5,
        h_max: 2.0,
        ratio: 1.25,
        mirror_symmetric: true,
    };
    let spec = ShieldedStripFace::microstrip(wb, wb, h, w, er);
    let face = spec.build(&opts);
    let h0 = mesh_size(&face.mesh);
    let solve_opts = HybridPortOpts {
        n_evanescent: 0,
        carry_complex_pairs: true,
        ..Default::default()
    };
    let coarse = solve(
        &face.mesh,
        &face.eps_r,
        &face.masks.interior_edge_mask,
        &face.masks.free_node_mask,
        k0,
        &solve_opts,
    );
    let r = UniformRefinement::new(
        &face.mesh,
        &face.eps_r,
        &face.masks.interior_edge_mask,
        &face.masks.free_node_mask,
    );
    let refined = solve(
        &r.mesh,
        &r.eps_r,
        &r.interior_edge_mask,
        &r.free_node_mask,
        k0,
        &solve_opts,
    );
    assert_eq!(
        coarse.n_propagating, 1,
        "only the quasi-TEM mode propagates"
    );

    let modes: Vec<_> = coarse.modes.iter().collect();
    let matches = match_refined_modes(&r, &modes, &refined);
    let (j, overlap) = matches[0].expect("the quasi-TEM mode is matched");
    assert!(overlap >= MATCH_MIN_OVERLAP, "match overlap {overlap}");
    let eta = mode_local_indicator(&r, &coarse.modes[0], &refined.modes[j]);
    assert_eq!(eta.len(), face.mesh.n_tris());
    assert!(eta.iter().all(|&e| e >= 0.0));

    let strip = spec.strips[0];
    let (mut near, mut total) = (0.0, 0.0);
    for (t, &e) in face.mesh.tris.iter().zip(&eta) {
        total += e;
        if distance_to_strip_edges(&face.mesh, t, strip, h) <= 2.0 * h0 {
            near += e;
        }
    }
    let fraction = near / total;
    let tem = &coarse.modes[0];
    println!(
        "coarse face: {} triangles, h₀ = {h0:.3}, h_min = {}; refined: {} triangles",
        face.mesh.n_tris(),
        face.min_edge(),
        r.mesh.n_tris()
    );
    println!(
        "quasi-TEM at k₀ = {k0}: β²/k₀² = {:.6} (coarse) vs {:.6} (refined), match overlap {overlap:.6}",
        tem.beta_sq / (k0 * k0),
        refined.modes[j].beta_sq / (k0 * k0)
    );
    println!(
        "Σ η_T² = {total:.3e}; within 2h₀ = {near:.3e} ({:.1} %)",
        100.0 * fraction
    );
    assert!(
        fraction >= 0.5,
        "only {:.1} % of the indicator mass lies within 2h₀ of the strip edges",
        100.0 * fraction
    );
}

/// 2-D physical tag of the extruded guide's `z = 0` end face.
const TAG_PORT_IN: i32 = 21;
/// 2-D physical tag of the extruded guide's `z = L` end face.
const TAG_PORT_OUT: i32 = 22;

/// Box width, substrate height, strip width, substrate `ε_r` and `k₀` of
/// the localisation golden.
const GEOMETRY: (f64, f64, f64, f64, f64) = (20.0, 1.0, 1.0, 4.4, 0.0025);

/// The coarse graded mesh of the localisation golden.
fn coarse_mesh_opts() -> StripMeshOpts {
    StripMeshOpts {
        h_min: 0.5,
        h_max: 2.0,
        ratio: 1.25,
        mirror_symmetric: true,
    }
}

/// Solve options of the marking fixture: two evanescent modes next to the
/// propagating one (marking must leave them alone). The multiplicity pass is
/// off: the marking does not read it.
fn marking_solve_opts() -> HybridPortOpts {
    HybridPortOpts {
        n_evanescent: 2,
        carry_complex_pairs: true,
        verify_multiplicity: false,
        ..Default::default()
    }
}

/// A face solved at `k₀`, refined once (`h/2`) and re-solved, with the `h/2`
/// estimate of every coarse mode.
struct SolvedFace {
    coarse: HybridPortModeSet,
    refined: UniformRefinement,
    set_h2: HybridPortModeSet,
    /// Refined counterpart of each coarse mode (`None`: no match).
    matched: Vec<Option<(usize, f64)>>,
    /// Accuracy of each coarse mode (`None`: no refined counterpart).
    accuracy: Vec<Option<ModeAccuracy>>,
}

/// Solve a face at `k0`, refine it once, re-solve and estimate each coarse
/// mode against its refined counterpart.
fn solve_pair(
    mesh: &TriMesh,
    eps_r: &[f64],
    interior_edge_mask: &[bool],
    free_node_mask: &[bool],
    k0: f64,
    opts: &HybridPortOpts,
) -> SolvedFace {
    let coarse = solve(mesh, eps_r, interior_edge_mask, free_node_mask, k0, opts);
    let refined = UniformRefinement::new(mesh, eps_r, interior_edge_mask, free_node_mask);
    let set_h2 = solve(
        &refined.mesh,
        &refined.eps_r,
        &refined.interior_edge_mask,
        &refined.free_node_mask,
        k0,
        opts,
    );
    let modes: Vec<&HybridPortMode> = coarse.modes.iter().collect();
    let matched = match_refined_modes(&refined, &modes, &set_h2);
    let accuracy = mode_accuracy_from_matches(&modes, &set_h2, &matched, None);
    SolvedFace {
        coarse,
        refined,
        set_h2,
        matched,
        accuracy,
    }
}

/// The coarse microstrip face, extruded into a guide whose two end faces
/// carry the port tags, with its modes and their estimates and the tets
/// behind the `z = 0` face. One coarse and one refined solve, shared by the
/// marking tests.
struct MarkingFace {
    tagged: TaggedTetMesh,
    /// The port face built from the tagged triangles of `z = 0`.
    port: HybridPortFace,
    owners: PortFaceOwners,
    solved: SolvedFace,
    /// The refined window without the quasi-TEM mode: a counterpart the
    /// matching cannot find.
    missed: HybridPortModeSet,
    /// Indicator `η_T²` of each matched coarse mode (empty when unmatched).
    eta: Vec<Vec<f64>>,
}

fn marking_face() -> &'static MarkingFace {
    static MARKING_FACE: OnceLock<MarkingFace> = OnceLock::new();
    MARKING_FACE.get_or_init(|| {
        let (wb, h, w, er, k0) = GEOMETRY;
        let face = ShieldedStripFace::microstrip(wb, wb, h, w, er).build(&coarse_mesh_opts());
        let section = strip_line_section(&face, 2, 4.0);
        let ex = &section.extruded;
        let (mut boundary_triangles, mut triangle_physical_tags) = (Vec::new(), Vec::new());
        for (tris, tag) in [
            (&ex.port1_faces, TAG_PORT_IN),
            (&ex.port2_faces, TAG_PORT_OUT),
        ] {
            for t in tris {
                boundary_triangles.push(*t);
                triangle_physical_tags.push(tag);
            }
        }
        let tagged = TaggedTetMesh {
            mesh: ex.mesh.clone(),
            tet_physical_tags: vec![1; ex.mesh.n_tets()],
            boundary_triangles,
            triangle_physical_tags,
        };
        let faces = tagged.triangles_with_tag(TAG_PORT_IN);
        let port = HybridPortFace::from_volume_with_pec(
            &tagged.mesh,
            &faces,
            &section.eps_tet,
            &section.pec_interior_mask,
        )
        .expect("port face from the tagged triangles");
        let owners =
            PortFaceOwners::new(&tagged.mesh, &faces).expect("tets behind the tagged face");
        let projection = &port.projection;
        let solved = solve_pair(
            &projection.tri_mesh,
            &port.eps_r,
            &port.interior_edge_mask,
            &port.free_node_mask,
            k0,
            &marking_solve_opts(),
        );
        let eta: Vec<Vec<f64>> = (0..solved.coarse.modes.len())
            .map(|m| match solved.matched[m] {
                Some((j, _)) => mode_local_indicator(
                    &solved.refined,
                    &solved.coarse.modes[m],
                    &solved.set_h2.modes[j],
                ),
                None => Vec::new(),
            })
            .collect();
        let mut missed = solved.set_h2.clone();
        let (j, _) = solved.matched[0].expect("the quasi-TEM mode is matched");
        missed.modes.remove(j);
        missed.n_propagating -= 1;
        MarkingFace {
            tagged,
            port,
            owners,
            solved,
            missed,
            eta,
        }
    })
}

impl MarkingFace {
    /// The quasi-TEM mode, the only propagating one, and its estimate.
    fn quasi_tem(&self) -> (usize, ModeAccuracy) {
        assert_eq!(
            self.solved.coarse.n_propagating, 1,
            "only the quasi-TEM mode propagates"
        );
        let m = 0;
        (
            m,
            self.solved.accuracy[m].expect("the quasi-TEM mode is matched"),
        )
    }

    /// Mode `m` of the face as the marking reads it.
    fn input(&self, m: usize) -> ModeMarkInput<'_> {
        ModeMarkInput {
            propagating: self.solved.coarse.modes[m].is_propagating(),
            accuracy: self.solved.accuracy[m].as_ref(),
            eta_t: &self.eta[m],
        }
    }
}

/// The one tet of `mesh` that contains a triangle's three nodes.
fn containing_tet(mesh: &TetMesh, tri: &[u32; 3]) -> usize {
    let hits: Vec<usize> = mesh
        .tets
        .iter()
        .enumerate()
        .filter(|(_, t)| tri.iter().all(|v| t.contains(v)))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "triangle {tri:?} must bound exactly one tet, found {hits:?}"
    );
    hits[0]
}

/// The tets behind face triangles `tris`, ascending and listed once each,
/// each found by searching `mesh` rather than through the marking.
fn owners_by_search(mesh: &TetMesh, faces: &[[u32; 3]], tris: &[usize]) -> Vec<usize> {
    let mut tets: Vec<usize> = tris
        .iter()
        .map(|&t| containing_tet(mesh, &faces[t]))
        .collect();
    tets.sort_unstable();
    tets.dedup();
    tets
}

/// The indicator mass carried by face triangles `tris`.
fn carried(eta: &[f64], tris: &[usize]) -> f64 {
    tris.iter().map(|&t| eta[t]).sum()
}

/// The largest B-pairing overlap of the prolonged coarse mode `m` with the
/// modes of `set` on `r`: the quantity [`match_refined_modes`] thresholds.
fn best_overlap(r: &UniformRefinement, m: &HybridPortMode, set: &HybridPortModeSet) -> Option<f64> {
    let blocks = assemble_hybrid_blocks(&r.mesh, &r.eps_r).unwrap();
    let m1p = sparse_matvec(blocks.m1.as_ref(), &r.prolong_edges(&m.e_t));
    set.modes
        .iter()
        .map(|fm| {
            let w = transverse_pairing_vector(&r.mesh, fm);
            m1p.iter().zip(w).map(|(a, b)| a * b).sum::<f64>().abs()
                / (m.norm.abs() * fm.norm.abs()).sqrt()
        })
        .fold(None, |best: Option<f64>, o| {
            Some(best.map_or(o, |b| b.max(o)))
        })
}

/// The `h/2` estimate of the quasi-TEM mode of the homogeneous strip line:
/// its discrete TEM is exact (`β² = k₀²ε` on every mesh), so the estimate
/// measures zero error.
fn measured_zero_estimate() -> ModeAccuracy {
    let (wb, h, w, er, k0) = GEOMETRY;
    let mut spec = ShieldedStripFace::microstrip(wb, wb, h, w, er);
    spec.eps_above = er;
    let face = spec.build(&coarse_mesh_opts());
    let solved = solve_pair(
        &face.mesh,
        &face.eps_r,
        &face.masks.interior_edge_mask,
        &face.masks.free_node_mask,
        k0,
        &marking_solve_opts(),
    );
    assert_eq!(
        solved.coarse.n_propagating, 1,
        "only the quasi-TEM mode propagates"
    );
    solved.accuracy[0].expect("the quasi-TEM mode is matched")
}

/// The tagged triangles are the port face the modes were solved on, triangle
/// for triangle, and each of them has an owner tet of its own, so a
/// mis-mapped triangle index would show as a wrong tet ID.
#[test]
fn tagged_port_face_owners_are_the_tets_behind_each_triangle() {
    let f = marking_face();
    let faces = f.tagged.triangles_with_tag(TAG_PORT_IN);
    assert_eq!(faces, f.port.projection.faces);
    assert_eq!(f.owners.n_tris(), faces.len());
    let expected: Vec<usize> = faces
        .iter()
        .map(|t| containing_tet(&f.tagged.mesh, t))
        .collect();
    assert_eq!(f.owners.tet_of_tri(), expected);
    assert_eq!(f.port.tet_of_tri.as_deref(), Some(expected.as_slice()));
    let mut unique = expected.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), faces.len());
}

/// The quasi-TEM estimate of the coarse face is above the port's default
/// threshold. The mode then marks the Dörfler bulk set of its indicator
/// (which carries `θ` of the indicator mass, and no unmarked triangle
/// outranks the last marked one), and the marked tets are exactly the
/// owners of those triangles.
#[test]
fn over_threshold_mode_marks_the_tets_behind_its_indicator_bulk() {
    let f = marking_face();
    let faces = f.tagged.triangles_with_tag(TAG_PORT_IN);
    let (m, acc) = f.quasi_tem();
    let theta = 0.5;
    println!(
        "quasi-TEM estimate {:.3e} vs the default threshold {:.1e}",
        acc.estimate, DEFAULT_ACCURACY_THRESHOLD
    );
    assert!(
        acc.estimate > DEFAULT_ACCURACY_THRESHOLD,
        "the coarse face must be above the default threshold"
    );
    let eta = &f.eta[m];
    let bulk = dorfler_mark(eta, theta, None);
    assert!(
        !bulk.is_empty() && bulk.len() < eta.len(),
        "the bulk set is a strict, non-empty subset"
    );
    let total: f64 = eta.iter().sum();
    println!(
        "bulk set: {} of {} triangles carry {:.1} % of the indicator",
        bulk.len(),
        eta.len(),
        100.0 * carried(eta, &bulk) / total
    );

    let mut marks = PortMarks::new(theta).unwrap();
    marks
        .mark_face(&f.owners, DEFAULT_ACCURACY_THRESHOLD, &[f.input(m)])
        .unwrap();
    assert_eq!(
        marks.modes,
        vec![ModeMarking::AboveThreshold {
            estimate: acc.estimate,
            tris: bulk.clone(),
        }]
    );
    assert_eq!(
        marks.tets,
        owners_by_search(&f.tagged.mesh, &faces, &bulk),
        "owner IDs of the marked triangles"
    );

    let last = bulk.iter().map(|&t| eta[t]).fold(f64::INFINITY, f64::min);
    let unmarked = eta
        .iter()
        .enumerate()
        .filter(|(t, _)| !bulk.contains(t))
        .map(|(_, &e)| e)
        .fold(0.0, f64::max);
    assert!(carried(eta, &bulk) >= theta * total);
    assert!(
        unmarked <= last,
        "an unmarked triangle ({unmarked:.3e}) outranks the last marked one ({last:.3e})"
    );
}

/// At the threshold, and below it, nothing is marked; the outcome says the
/// mode was measured.
#[test]
fn at_or_below_threshold_marks_nothing() {
    let f = marking_face();
    let (m, acc) = f.quasi_tem();
    for threshold in [acc.estimate, 2.0 * acc.estimate] {
        let mut marks = PortMarks::new(0.5).unwrap();
        marks
            .mark_face(&f.owners, threshold, &[f.input(m)])
            .unwrap();
        assert_eq!(
            marks.modes,
            vec![ModeMarking::WithinThreshold {
                estimate: acc.estimate
            }],
            "threshold {threshold:.3e}"
        );
        assert!(marks.is_empty(), "threshold {threshold:.3e}");
    }
}

/// A mode with no refined counterpart is a missing measurement, not a
/// measured zero error: the two outcomes differ, and neither marks. The
/// missing match is a refined window without the quasi-TEM counterpart; the
/// measured zero is the estimate of the exact discrete TEM.
#[test]
fn missing_mode_match_is_not_a_measured_zero_error() {
    let f = marking_face();
    let (m, _) = f.quasi_tem();

    let best = best_overlap(&f.solved.refined, &f.solved.coarse.modes[m], &f.missed)
        .expect("modes remain in the window");
    let missed = mode_accuracy(
        &f.solved.refined,
        &[&f.solved.coarse.modes[m]],
        &f.missed,
        None,
    );
    println!("missed window: best remaining overlap {best:.3e}");
    assert!(missed[0].is_none(), "best remaining overlap {best:.3e}");
    assert!(
        best < 0.5 * MATCH_MIN_OVERLAP,
        "the missed window is a borderline match ({best:.3e})"
    );

    let zero = measured_zero_estimate();
    println!("measured zero error: estimate {:.3e}", zero.estimate);
    assert!(zero.estimate < 1e-9, "measured estimate {}", zero.estimate);

    let mut marks = PortMarks::new(0.5).unwrap();
    for accuracy in [missed[0].as_ref(), Some(&zero)] {
        marks
            .mark_face(
                &f.owners,
                DEFAULT_ACCURACY_THRESHOLD,
                &[ModeMarkInput {
                    propagating: true,
                    accuracy,
                    eta_t: &[],
                }],
            )
            .unwrap();
    }
    assert_eq!(
        marks.modes,
        vec![
            ModeMarking::NoEstimate,
            ModeMarking::WithinThreshold {
                estimate: zero.estimate
            },
        ]
    );
    assert!(marks.is_empty());
}

/// Only propagating modes drive marking: with a threshold that every
/// evanescent mode of the face exceeds, they are reported as such and add
/// no tets.
#[test]
fn evanescent_modes_never_drive_marking() {
    let f = marking_face();
    let faces = f.tagged.triangles_with_tag(TAG_PORT_IN);
    let (m, _) = f.quasi_tem();
    let n = f.solved.coarse.modes.len();
    assert!(n > 1, "the fixture tracks evanescent modes");
    let estimates: Vec<Option<f64>> = f.solved.accuracy[1..]
        .iter()
        .map(|a| a.map(|a| a.estimate))
        .collect();
    let smallest = estimates
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(smallest.is_finite(), "every evanescent mode is matched");
    let threshold = 0.5 * smallest;
    println!("threshold {threshold:.3e} under every estimate {estimates:?}");

    let inputs: Vec<ModeMarkInput<'_>> = (0..n).map(|m| f.input(m)).collect();
    let mut marks = PortMarks::new(0.5).unwrap();
    marks.mark_face(&f.owners, threshold, &inputs).unwrap();
    let ModeMarking::AboveThreshold { tris, .. } = &marks.modes[m] else {
        panic!("the quasi-TEM mode must be marked: {:?}", marks.modes[m])
    };
    let expected: Vec<ModeMarking> = estimates
        .into_iter()
        .map(|estimate| ModeMarking::Evanescent { estimate })
        .collect();
    assert_eq!(&marks.modes[1..], expected);
    assert_eq!(marks.tets, owners_by_search(&f.tagged.mesh, &faces, tris));
}

/// Marks accumulate across the modes of a face and across the faces of a
/// level, each owner tet once: the quasi-TEM mode at two adaptation
/// frequencies, then the far end face.
#[test]
fn marks_accumulate_across_faces_and_modes_each_tet_once() {
    let f = marking_face();
    let faces_in = f.tagged.triangles_with_tag(TAG_PORT_IN);
    let faces_out = f.tagged.triangles_with_tag(TAG_PORT_OUT);
    let owners_out = PortFaceOwners::new(&f.tagged.mesh, &faces_out).unwrap();
    let (m, _) = f.quasi_tem();
    let bulk = dorfler_mark(&f.eta[m], 0.5, None);

    let mut marks = PortMarks::new(0.5).unwrap();
    marks
        .mark_face(
            &f.owners,
            DEFAULT_ACCURACY_THRESHOLD,
            &[f.input(m), f.input(m)],
        )
        .unwrap();
    marks
        .mark_face(&owners_out, DEFAULT_ACCURACY_THRESHOLD, &[f.input(m)])
        .unwrap();

    assert_eq!(marks.modes.len(), 3);
    let mut expected = owners_by_search(&f.tagged.mesh, &faces_in, &bulk);
    expected.extend(owners_by_search(&f.tagged.mesh, &faces_out, &bulk));
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(marks.tets, expected);
}
