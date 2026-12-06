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
//!
//! The marks are then graded along the feed
//! ([`PortMarks::graded`](geode_core::adapt::port_marking::PortMarks::graded)):
//! from the owners, every depth adds the tets sharing a face with the layer
//! before it. On a small extruded guide with known tet IDs, and again on its
//! refinement (a plain tagged mesh), the tests pin the graded set at depth
//! zero and at each further depth up to where grading stops.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use faer::c64;
use geode_core::adapt::driver::dorfler_mark;
use geode_core::adapt::port_marking::{
    ModeMarkInput, ModeMarking, PortFaceOwners, PortMarks, TetAdjacency,
};
use geode_core::adapt::refine::{BisectionMesh, RefineOpts};
use geode_core::analytic::microstrip::{ShieldedStripFace, StripMeshOpts};
use geode_core::analytic::port_mode_accuracy::{
    DEFAULT_ACCURACY_THRESHOLD, MATCH_MIN_OVERLAP, ModeAccuracy, NOMINAL_RATE, UniformRefinement,
    match_refined_modes, mesh_size, mode_accuracy, mode_accuracy_from_matches,
    mode_local_indicator,
};
use geode_core::analytic::port_modes::{
    HybridPortMode, HybridPortModeSet, HybridPortOpts, assemble_hybrid_blocks,
    solve_hybrid_port_modes, sparse_matvec, transverse_pairing_vector,
};
use geode_core::analytic::waveguide::{TriMesh, rect_tri_mesh};
use geode_core::driven::ports::{HybridPortFace, strip_line_section};
use geode_core::mesh::{TaggedTetMesh, TetMesh, extrude_tri_mesh};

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

// ---------------------------------------------------------------------------
// Feed grading (issue #1898): the owners, extended along the feed
// ---------------------------------------------------------------------------

/// A unit square cut along its diagonal ([`rect_tri_mesh`] with one quad)
/// and extruded through three unit slabs, its end faces tagged as the ports:
/// the smallest tagged guide with a selected port triangle and a neighbouring
/// unselected one.
///
/// Every slab holds two prisms of three tets, one prism per triangle, so tet
/// `3 · (2 · slab + triangle) + {0, 1, 2}` is, in the prism over `triangle`
/// of `slab`, its tet on the bottom face (`0`), its middle tet (`1`) and its
/// tet on the top face (`2`). Tets `0` and `3` are behind the two `z = 0`
/// triangles, tets `14` and `17` behind the `z = 3` ones. The two prisms of a
/// slab meet along the diagonal: their bottom tets share a face, and so do
/// their top tets.
fn grading_section() -> TaggedTetMesh {
    let ex = extrude_tri_mesh(&rect_tri_mesh(1, 1, 1.0, 1.0), 3, 3.0);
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
    TaggedTetMesh {
        tet_physical_tags: vec![1; ex.mesh.n_tets()],
        mesh: ex.mesh,
        boundary_triangles,
        triangle_physical_tags,
    }
}

/// A propagating mode whose estimate is over the default threshold, with
/// its indicator `eta_t` on the face triangles: a marking input with no
/// solve behind it.
fn over_threshold(eta_t: &[f64]) -> ModeMarkInput<'_> {
    const ACCURACY: ModeAccuracy = ModeAccuracy {
        beta: c64::new(1.0, 0.0),
        beta_refined: c64::new(1.0375, 0.0),
        match_overlap: 1.0,
        rel_change: 0.0375,
        rate: NOMINAL_RATE,
        estimate: 0.05,
        ez_energy_fraction: 0.0,
    };
    ModeMarkInput {
        propagating: true,
        accuracy: Some(&ACCURACY),
        eta_t,
    }
}

/// The tets within `depth` face-adjacency layers of `seeds`, straight from
/// the definition: `depth` times over, every tet that shares three nodes
/// with a tet of the last layer and none before it joins. It reads node
/// sets only, so it has nothing in common with the adjacency the grading
/// walks.
fn graded_by_definition(mesh: &TetMesh, seeds: &[usize], depth: usize) -> Vec<usize> {
    let mut around_node: Vec<Vec<usize>> = vec![Vec::new(); mesh.n_nodes()];
    for (t, tet) in mesh.tets.iter().enumerate() {
        for &v in tet {
            around_node[v as usize].push(t);
        }
    }
    let shares_face = |a: usize, b: usize| {
        mesh.tets[a]
            .iter()
            .filter(|v| mesh.tets[b].contains(v))
            .count()
            == 3
    };
    let mut reached: BTreeSet<usize> = seeds.iter().copied().collect();
    let mut layer: Vec<usize> = seeds.to_vec();
    for _ in 0..depth {
        let mut next = BTreeSet::new();
        for &s in &layer {
            for &v in &mesh.tets[s] {
                for &t in &around_node[v as usize] {
                    if !reached.contains(&t) && shares_face(s, t) {
                        next.insert(t);
                    }
                }
            }
        }
        layer = next.iter().copied().collect();
        reached.extend(layer.iter().copied());
    }
    reached.into_iter().collect()
}

/// The mode marks the first `z = 0` triangle only, whose owner is tet `0`.
/// Depth zero is the mark set of PR #1909 exactly: that owner, and not tet
/// `3` behind the neighbouring triangle. Each further depth adds the tets
/// sharing a face with the layer before: the middle tet of the same prism
/// and the neighbour's owner at depth 1, a whole slab every three depths
/// with a tet of the next one, and nothing left to add once the far end
/// face is reached.
#[test]
fn feed_grading_adds_one_face_layer_per_depth() {
    let tagged = grading_section();
    let faces = tagged.triangles_with_tag(TAG_PORT_IN);
    let owners = PortFaceOwners::new(&tagged.mesh, &faces).unwrap();
    assert_eq!(owners.tet_of_tri(), [0, 3]);
    let adjacency = TetAdjacency::new(&tagged.mesh).unwrap();

    let mut marks = PortMarks::new(0.5).unwrap();
    marks
        .mark_face(
            &owners,
            DEFAULT_ACCURACY_THRESHOLD,
            &[over_threshold(&[1.0, 0.0])],
        )
        .unwrap();
    assert_eq!(marks.tets, [0], "the owner behind the first triangle");
    assert_eq!(
        marks.graded(&adjacency, 0).unwrap(),
        [0],
        "depth zero returns the owner IDs"
    );

    let whole: Vec<usize> = (0..18).collect();
    for (depth, expected) in [
        (1usize, vec![0, 1, 3]),
        (2, vec![0, 1, 2, 3, 4]),
        (3, vec![0, 1, 2, 3, 4, 5, 6]),
        (4, vec![0, 1, 2, 3, 4, 5, 6, 7, 9]),
        (5, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        (6, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        (7, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]),
        (
            8,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        ),
    ] {
        assert_eq!(
            marks.graded(&adjacency, depth).unwrap(),
            expected,
            "depth {depth}"
        );
    }
    for depth in [9, 10, 100] {
        assert_eq!(
            marks.graded(&adjacency, depth).unwrap(),
            whole,
            "grading stops at the far end face (depth {depth})"
        );
    }
    for depth in 0..=9 {
        assert_eq!(
            marks.graded(&adjacency, depth).unwrap(),
            graded_by_definition(&tagged.mesh, &marks.tets, depth),
            "depth {depth}"
        );
    }
}

/// Graded regions overlap, and each tet is still listed once: both triangles
/// of the near face, whose regions share the lateral faces, then both end
/// faces, whose regions meet in the middle slab.
#[test]
fn overlapping_feed_gradings_list_each_tet_once() {
    let tagged = grading_section();
    let mesh = &tagged.mesh;
    let adjacency = TetAdjacency::new(mesh).unwrap();
    let faces_in = tagged.triangles_with_tag(TAG_PORT_IN);
    let faces_out = tagged.triangles_with_tag(TAG_PORT_OUT);
    let owners_in = PortFaceOwners::new(mesh, &faces_in).unwrap();
    let owners_out = PortFaceOwners::new(mesh, &faces_out).unwrap();
    assert_eq!(owners_out.tet_of_tri(), [14, 17]);
    let threshold = DEFAULT_ACCURACY_THRESHOLD;
    let first = over_threshold(&[1.0, 0.0]);

    let mut both = PortMarks::new(0.9).unwrap();
    both.mark_face(&owners_in, threshold, &[over_threshold(&[4.0, 1.0])])
        .unwrap();
    assert_eq!(both.tets, [0, 3]);
    for (depth, expected) in [
        (1usize, vec![0, 1, 3, 4]),
        (2, vec![0, 1, 2, 3, 4, 5]),
        (5, (0..12).collect()),
        (
            7,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16],
        ),
    ] {
        assert_eq!(
            both.graded(&adjacency, depth).unwrap(),
            expected,
            "depth {depth}"
        );
    }

    let mut near = PortMarks::new(0.5).unwrap();
    near.mark_face(&owners_in, threshold, &[first]).unwrap();
    let mut far = PortMarks::new(0.5).unwrap();
    far.mark_face(&owners_out, threshold, &[first]).unwrap();
    let mut ends = PortMarks::new(0.5).unwrap();
    ends.mark_face(&owners_in, threshold, &[first]).unwrap();
    ends.mark_face(&owners_out, threshold, &[first]).unwrap();
    assert_eq!(near.tets, [0]);
    assert_eq!(far.tets, [14]);
    assert_eq!(ends.tets, [0, 14]);
    for (depth, expected) in [
        (1usize, vec![0, 1, 3, 13, 14, 17]),
        (
            4,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17],
        ),
    ] {
        assert_eq!(
            ends.graded(&adjacency, depth).unwrap(),
            expected,
            "depth {depth}"
        );
    }
    let whole: Vec<usize> = (0..18).collect();
    assert_eq!(ends.graded(&adjacency, 5).unwrap(), whole);
    for depth in 0..=8 {
        let mut union = near.graded(&adjacency, depth).unwrap();
        union.extend(far.graded(&adjacency, depth).unwrap());
        union.sort_unstable();
        union.dedup();
        assert_eq!(
            ends.graded(&adjacency, depth).unwrap(),
            union,
            "depth {depth}"
        );
    }
}

/// A refinement leaves a plain tagged mesh: the extrusion bookkeeping is
/// gone and the port face has more triangles. Grading reads the same
/// connectivity there. At every depth the graded set is the definition's
/// set from the refined owners, and every graded fine tet descends from a
/// coarse tet that the coarse grading reaches at the same depth. The walk
/// only stops once the refined mesh is exhausted.
#[test]
fn feed_grading_reads_the_plain_connectivity_of_a_refined_mesh() {
    let coarse = grading_section();
    let coarse_faces = coarse.triangles_with_tag(TAG_PORT_IN);
    let coarse_adjacency = TetAdjacency::new(&coarse.mesh).unwrap();
    let coarse_owners = PortFaceOwners::new(&coarse.mesh, &coarse_faces).unwrap();
    let mut coarse_marks = PortMarks::new(1.0).unwrap();
    coarse_marks
        .mark_face(
            &coarse_owners,
            DEFAULT_ACCURACY_THRESHOLD,
            &[over_threshold(&[1.0; 2])],
        )
        .unwrap();
    assert_eq!(coarse_marks.tets, [0, 3]);

    let mut bisection = BisectionMesh::new(coarse.clone()).unwrap();
    let mut mesh = coarse.clone();
    let mut faces = coarse_faces.clone();
    let mut coarse_ancestor: Vec<usize> = (0..coarse.mesh.n_tets()).collect();
    for _ in 0..3 {
        let marked: Vec<usize> = (0..mesh.mesh.n_tets()).collect();
        let refined = bisection.refine(&marked, &RefineOpts::default()).unwrap();
        coarse_ancestor = refined
            .parent_of_tet
            .iter()
            .map(|&p| coarse_ancestor[p])
            .collect();
        faces = refined.mesh.triangles_with_tag(TAG_PORT_IN);
        mesh = refined.mesh;
    }
    let mesh = &mesh.mesh;
    assert!(mesh.n_tets() > coarse.mesh.n_tets());
    assert!(
        faces.len() > coarse_faces.len(),
        "the port face is refined with the volume"
    );
    assert!(
        faces
            .iter()
            .all(|t| t.iter().all(|&v| mesh.nodes[v as usize][2] == 0.0))
    );

    let adjacency = TetAdjacency::new(mesh).unwrap();
    let owners = PortFaceOwners::new(mesh, &faces).unwrap();
    let mut marks = PortMarks::new(1.0).unwrap();
    marks
        .mark_face(
            &owners,
            DEFAULT_ACCURACY_THRESHOLD,
            &[over_threshold(&vec![1.0; faces.len()])],
        )
        .unwrap();
    let every: Vec<usize> = (0..faces.len()).collect();
    assert_eq!(marks.tets, owners_by_search(mesh, &faces, &every));

    let mut previous = 0;
    for depth in 0.. {
        let graded = marks.graded(&adjacency, depth).unwrap();
        assert_eq!(
            graded,
            graded_by_definition(mesh, &marks.tets, depth),
            "depth {depth}"
        );
        let coarse_graded = coarse_marks.graded(&coarse_adjacency, depth).unwrap();
        assert!(
            graded
                .iter()
                .all(|&t| coarse_graded.contains(&coarse_ancestor[t])),
            "depth {depth}: a graded fine tet descends from a coarse tet the coarse \
             grading has not reached"
        );
        assert!(
            graded.len() > previous || depth == 0,
            "depth {depth} adds nothing before the mesh is exhausted"
        );
        previous = graded.len();
        if previous == mesh.n_tets() {
            println!(
                "refined guide: {previous} tets, {} port triangles; the coarse grading reaches \
                 {} tets at the same depth {depth}; exhausted here",
                faces.len(),
                coarse_graded.len(),
            );
            break;
        }
    }
}

/// On the microstrip guide (two slabs) the layers read like the slabs. Depth
/// zero is the owner set of PR #1909. The next two depths stay inside the
/// port's slab: a tet of the second slab is only reached across the top face
/// of a prism's third tet, which depth 2 has just added. Depth 3 crosses
/// into the second slab. The graded set is the definition's set over the
/// first depths and grows strictly until the mesh is exhausted. The two end
/// faces select the same triangles, so their graded regions overlap by
/// depth 3, and the marks of both faces grade to the union of the two.
#[test]
fn feed_grading_crosses_into_the_next_slab_at_depth_three() {
    let f = marking_face();
    let mesh = &f.tagged.mesh;
    let adjacency = TetAdjacency::new(mesh).unwrap();
    let (m, _) = f.quasi_tem();
    let faces_in = f.tagged.triangles_with_tag(TAG_PORT_IN);
    let faces_out = f.tagged.triangles_with_tag(TAG_PORT_OUT);
    let bulk = dorfler_mark(&f.eta[m], 0.5, None);
    let (slab, length) = (2.0, 4.0);
    let top = |tets: &[usize]| {
        tets.iter()
            .flat_map(|&t| mesh.tets[t])
            .map(|v| mesh.nodes[v as usize][2])
            .fold(f64::NEG_INFINITY, f64::max)
    };

    let mut near = PortMarks::new(0.5).unwrap();
    near.mark_face(&f.owners, DEFAULT_ACCURACY_THRESHOLD, &[f.input(m)])
        .unwrap();
    assert_eq!(near.tets, owners_by_search(mesh, &faces_in, &bulk));
    assert_eq!(near.graded(&adjacency, 0).unwrap(), near.tets);

    let n = mesh.n_tets();
    let mut previous = 0;
    let mut depth = 0;
    while previous < n {
        let graded = near.graded(&adjacency, depth).unwrap();
        if depth <= 8 {
            assert_eq!(
                graded,
                graded_by_definition(mesh, &near.tets, depth),
                "depth {depth}"
            );
        }
        assert!(
            graded.len() > previous || depth == 0,
            "depth {depth} adds nothing before the mesh is exhausted"
        );
        let reach = top(&graded);
        if depth <= 2 {
            assert_eq!(reach, slab, "depth {depth} stays in the port's slab");
        }
        previous = graded.len();
        depth += 1;
    }
    let second = near.graded(&adjacency, 2).unwrap();
    assert!(
        second.len() < n / 2,
        "depth 2 is a strict subset of the first slab"
    );
    assert_eq!(
        top(&near.graded(&adjacency, 3).unwrap()),
        length,
        "depth 3 crosses into the second slab"
    );
    println!(
        "microstrip guide: {n} tets in two slabs; {} owners; depth 2 keeps {} tets below \
         z = {slab}; the mesh is exhausted at depth {depth}",
        near.tets.len(),
        second.len(),
    );

    let owners_out = PortFaceOwners::new(mesh, &faces_out).unwrap();
    let mut far = PortMarks::new(0.5).unwrap();
    far.mark_face(&owners_out, DEFAULT_ACCURACY_THRESHOLD, &[f.input(m)])
        .unwrap();
    assert_eq!(far.tets, owners_by_search(mesh, &faces_out, &bulk));
    let mut ends = PortMarks::new(0.5).unwrap();
    ends.mark_face(&f.owners, DEFAULT_ACCURACY_THRESHOLD, &[f.input(m)])
        .unwrap();
    ends.mark_face(&owners_out, DEFAULT_ACCURACY_THRESHOLD, &[f.input(m)])
        .unwrap();
    let whole: Vec<usize> = (0..n).collect();
    for graded in [
        near.graded(&adjacency, n).unwrap(),
        far.graded(&adjacency, n).unwrap(),
        ends.graded(&adjacency, n).unwrap(),
    ] {
        assert_eq!(graded, whole, "an exhausted mesh grades to all of its tets");
    }
    let (near_three, far_three) = (
        near.graded(&adjacency, 3).unwrap(),
        far.graded(&adjacency, 3).unwrap(),
    );
    assert!(
        near_three.iter().any(|t| far_three.contains(t)),
        "the two graded regions overlap at depth 3"
    );
    for depth in 0..=6 {
        let mut union = near.graded(&adjacency, depth).unwrap();
        union.extend(far.graded(&adjacency, depth).unwrap());
        union.sort_unstable();
        union.dedup();
        assert_eq!(
            ends.graded(&adjacency, depth).unwrap(),
            union,
            "depth {depth}"
        );
    }
}
