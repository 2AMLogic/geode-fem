//! Epic #835 Phase 5a (issue #1884): the per-triangle port-face error
//! indicator of
//! [`mode_local_indicator`](geode_core::analytic::port_mode_accuracy::mode_local_indicator).
//!
//! Golden (the epic's Phase 5 golden, restated per indicator): on a
//! deliberately coarse shielded microstrip face, at least 50 % of the
//! quasi-TEM mode's indicator mass `Σ η_T²` lies within `2 h₀` of the strip
//! edges, where the field has its `r^{-1/2}` singularity. `h₀` is the coarse
//! [`mesh_size`](geode_core::analytic::port_mode_accuracy::mesh_size).

use geode_core::analytic::microstrip::{ShieldedStripFace, StripMeshOpts};
use geode_core::analytic::port_mode_accuracy::{
    MATCH_MIN_OVERLAP, UniformRefinement, match_refined_modes, mesh_size, mode_local_indicator,
};
use geode_core::analytic::port_modes::{
    HybridPortModeSet, HybridPortOpts, solve_hybrid_port_modes,
};
use geode_core::analytic::waveguide::TriMesh;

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
