//! Per-mode **accuracy estimate** for the p=1 and p=2 hybrid port-mode solvers
//! ([`super::port_modes`]), Epic #778 Phase 2 (issue #804, operator
//! decision 2).
//!
//! # Estimator
//!
//! The port face is refined uniformly once (every triangle split into four
//! at its edge midpoints, `h → h/2`, [`UniformRefinement`]) and the hybrid
//! pencil is re-solved there at the same `k₀`. Each coarse mode is matched to
//! its refined counterpart through the **nested prolongation**: lowest-order
//! Whitney/P1 spaces and quadratic Nédélec/P2 spaces each contain their
//! respective coarse spaces exactly,
//! so the prolonged coarse eigenvector keeps its B-form, and the B-pairing
//! `|x_Pᵀ B_h/2 x_j| / √(|N_P||N_j|)` against the refined eigenvectors is ≈ 1
//! for the same mode and ≈ 0 for every other one (B-biorthogonality). The
//! estimate of the coarse relative `β` error is the Richardson form
//!
//! ```text
//!   est = |β_h − β_{h/2}| / |β_{h/2}| / (1 − 2^{−p}),
//! ```
//!
//! with `p = 2` (the `O(h²)` rate in `β²`, hence in `β`, measured at
//! 1.98–2.22 in `tests/hybrid_port_modes.rs`) unless an **observed** rate from
//! a third level `h/4` is supplied ([`observed_rate`]). The resolution hint
//! for a target relative error `τ` is `h_req = h·(τ/est)^{1/p}`.
//!
//! The estimate is per mode, so it already reflects which space carries the
//! mode: an `E_z`-dominated (TM-like) mode is carried by the P1 Laplacian,
//! whose constant is about 10× larger than the Whitney one at the same `k_c`
//! (P1 review), and shows a correspondingly larger estimate. The mode's
//! `E_z` energy fraction `1 − η` is reported next to it
//! ([`ModeAccuracy::ez_energy_fraction`]) rather than a TE/TM label.
//!
//! # Local indicator
//!
//! The same `h/2` solve also says **where** on the face the error lives: the
//! per-coarse-triangle `M₁` energy of `ẽ_t,h/2 − α P ẽ_t,h`
//! ([`mode_local_indicator`]) is a hierarchical indicator available at no
//! extra solve (Epic #835 Phase 5).

use std::collections::HashMap;

use faer::c64;

use super::port_mode_sensitivity::PortFace;
use super::port_modes::{
    HybridPecMasksP2, HybridPortError, HybridPortMode, HybridPortModeSet, HybridPortOpts,
    assemble_hybrid_blocks, assemble_hybrid_blocks_p2, solve_hybrid_port_modes_p2, sparse_matvec,
    transverse_pairing_vector, transverse_pairing_vector_p2,
};
use super::waveguide::{
    TRI_LOCAL_EDGES, TriMesh, tri_bary_grads, tri_nedelec_local, tri_nedelec2_basis,
};

/// Default threshold (relative `β` error) above which a propagating mode's
/// estimate raises a warning: 0.5 %.
pub const DEFAULT_ACCURACY_THRESHOLD: f64 = 5e-3;

/// Nominal convergence order of `β` used when no observed rate is supplied.
pub const NOMINAL_RATE: f64 = 2.0;

/// Smallest B-pairing overlap accepted when matching a coarse mode to its
/// refined counterpart; below it the estimate is reported as unavailable.
pub const MATCH_MIN_OVERLAP: f64 = 0.5;

/// A uniformly refined (`h → h/2`) copy of a 2-D port face with its PEC masks
/// and the exact nested prolongations of Whitney edge and P1 node vectors.
#[derive(Debug, Clone)]
pub struct UniformRefinement {
    /// The refined mesh: coarse nodes first, then one midpoint per coarse
    /// edge (node `n_coarse + e`); four CCW children per coarse triangle.
    pub mesh: TriMesh,
    /// Per-refined-triangle `ε_r` (inherited from the parent).
    pub eps_r: Vec<f64>,
    /// Free (non-PEC) refined edges: a refined edge is PEC iff it is half
    /// of a PEC coarse edge.
    pub interior_edge_mask: Vec<bool>,
    /// Free refined nodes: a coarse node keeps its flag; an edge midpoint is
    /// free iff its coarse edge is free.
    pub free_node_mask: Vec<bool>,
    coarse_edge_count: usize,
    /// Refined edge → up to three `(coarse edge, coefficient)` terms.
    prolong_t: Vec<[(usize, f64); 3]>,
}

impl UniformRefinement {
    /// Refine `mesh` (CCW triangles) once, carrying `eps_r` (per triangle)
    /// and the coarse PEC masks (`interior_edge_mask` over
    /// [`TriMesh::edges`], `free_node_mask` over the nodes).
    ///
    /// # Panics
    ///
    /// Panics on a length mismatch of `eps_r` or the masks.
    pub fn new(
        mesh: &TriMesh,
        eps_r: &[f64],
        interior_edge_mask: &[bool],
        free_node_mask: &[bool],
    ) -> Self {
        let edges = mesh.edges();
        assert_eq!(eps_r.len(), mesh.n_tris(), "eps_r per triangle");
        assert_eq!(interior_edge_mask.len(), edges.len(), "edge mask length");
        assert_eq!(free_node_mask.len(), mesh.n_nodes(), "node mask length");
        let n0 = mesh.n_nodes();
        let edge_idx: HashMap<(u32, u32), usize> = edges
            .iter()
            .enumerate()
            .map(|(i, e)| ((e[0], e[1]), i))
            .collect();
        let mid = |a: u32, b: u32| -> u32 {
            let key = (a.min(b), a.max(b));
            (n0 + edge_idx[&key]) as u32
        };
        let mut nodes = mesh.nodes.clone();
        let mut free_node_mask_f = free_node_mask.to_vec();
        for (i, e) in edges.iter().enumerate() {
            let (p, q) = (mesh.nodes[e[0] as usize], mesh.nodes[e[1] as usize]);
            nodes.push([0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])]);
            free_node_mask_f.push(interior_edge_mask[i]);
        }
        let mut tris = Vec::with_capacity(4 * mesh.n_tris());
        let mut eps_f = Vec::with_capacity(4 * mesh.n_tris());
        for (t, &eps) in mesh.tris.iter().zip(eps_r) {
            let [a, b, c] = *t;
            let (ab, bc, ca) = (mid(a, b), mid(b, c), mid(c, a));
            tris.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
            eps_f.extend([eps; 4]);
        }
        let fine = TriMesh { nodes, tris };
        let fine_edges = fine.edges();
        let fine_idx: HashMap<(u32, u32), usize> = fine_edges
            .iter()
            .enumerate()
            .map(|(i, e)| ((e[0], e[1]), i))
            .collect();

        // Whitney prolongation: a fine edge [p, q] (p < q) inside coarse
        // triangle T gets ∫_p^q E·t ds = E(midpoint)·(x_q − x_p), exact since
        // the coarse Whitney field is affine on T.
        let mut prolong_t: Vec<Option<[(usize, f64); 3]>> = vec![None; fine_edges.len()];
        let tri_edges = mesh.tri_edges();
        for (t, row) in mesh.tris.iter().zip(&tri_edges) {
            let coords = t.map(|v| mesh.nodes[v as usize]);
            let (grad, _, _, _) = tri_bary_grads(&coords);
            // Barycentric coordinates of the 6 refined points of T.
            let mut bary: HashMap<u32, [f64; 3]> = HashMap::new();
            for (k, &v) in t.iter().enumerate() {
                let mut l = [0.0; 3];
                l[k] = 1.0;
                bary.insert(v, l);
            }
            for &(i, j) in &[(0usize, 1usize), (1, 2), (2, 0)] {
                let mut l = [0.0; 3];
                l[i] = 0.5;
                l[j] = 0.5;
                bary.insert(mid(t[i], t[j]), l);
            }
            let pts: Vec<u32> = bary.keys().copied().collect();
            for (pi, &p) in pts.iter().enumerate() {
                for &q in &pts[pi + 1..] {
                    let (lo, hi) = (p.min(q), p.max(q));
                    let Some(&fe) = fine_idx.get(&(lo, hi)) else {
                        continue;
                    };
                    if prolong_t[fe].is_some() {
                        continue;
                    }
                    let (lp, lq) = (bary[&lo], bary[&hi]);
                    let lm = [
                        0.5 * (lp[0] + lq[0]),
                        0.5 * (lp[1] + lq[1]),
                        0.5 * (lp[2] + lq[2]),
                    ];
                    let (xp, xq) = (fine.nodes[lo as usize], fine.nodes[hi as usize]);
                    let dx = [xq[0] - xp[0], xq[1] - xp[1]];
                    let mut terms = [(0usize, 0.0f64); 3];
                    for (slot, (&(la, lb), &(ge, sgn))) in
                        terms.iter_mut().zip(TRI_LOCAL_EDGES.iter().zip(row.iter()))
                    {
                        // N_ab = λ_a ∇λ_b − λ_b ∇λ_a.
                        let n = [
                            lm[la] * grad[lb][0] - lm[lb] * grad[la][0],
                            lm[la] * grad[lb][1] - lm[lb] * grad[la][1],
                        ];
                        *slot = (ge as usize, f64::from(sgn) * (n[0] * dx[0] + n[1] * dx[1]));
                    }
                    prolong_t[fe] = Some(terms);
                }
            }
        }
        let prolong_t: Vec<[(usize, f64); 3]> = prolong_t
            .into_iter()
            .map(|t| t.expect("every refined edge lies in a coarse triangle"))
            .collect();
        // A refined edge is PEC iff it halves a PEC coarse edge.
        let interior_edge_mask_f: Vec<bool> = fine_edges
            .iter()
            .map(|e| {
                let (p, q) = (e[0] as usize, e[1] as usize);
                // Half edges join a coarse node (< n0) to a midpoint of an
                // edge containing it.
                let (c, m) = if p < n0 && q >= n0 {
                    (p, q - n0)
                } else if q < n0 && p >= n0 {
                    (q, p - n0)
                } else {
                    return true;
                };
                let ce = edges[m];
                if ce[0] as usize == c || ce[1] as usize == c {
                    interior_edge_mask[m]
                } else {
                    true
                }
            })
            .collect();
        Self {
            mesh: fine,
            eps_r: eps_f,
            interior_edge_mask: interior_edge_mask_f,
            free_node_mask: free_node_mask_f,
            coarse_edge_count: edges.len(),
            prolong_t,
        }
    }

    /// Prolong a coarse Whitney edge vector (coarse [`TriMesh::edges`]
    /// ordering) to the refined edge ordering (exact, nested spaces).
    ///
    /// # Panics
    ///
    /// Panics unless the input has one coefficient per coarse edge.
    pub fn prolong_edges(&self, coarse: &[f64]) -> Vec<f64> {
        assert_eq!(
            coarse.len(),
            self.coarse_edge_count,
            "coarse e_t must have one coefficient per coarse edge"
        );
        self.prolong_t
            .iter()
            .map(|t| t.iter().map(|&(e, w)| w * coarse[e]).sum())
            .collect()
    }
}

/// Largest edge length of a 2-D mesh (the `h` of the resolution hints).
pub fn mesh_size(mesh: &TriMesh) -> f64 {
    mesh.edges()
        .iter()
        .map(|e| {
            let (p, q) = (mesh.nodes[e[0] as usize], mesh.nodes[e[1] as usize]);
            (q[0] - p[0]).hypot(q[1] - p[1])
        })
        .fold(0.0, f64::max)
}

/// Accuracy estimate of one coarse mode against its refined counterpart.
#[derive(Debug, Clone, Copy)]
pub struct ModeAccuracy {
    /// Coarse `β`.
    pub beta: c64,
    /// Matched refined (`h/2`) `β`.
    pub beta_refined: c64,
    /// B-pairing overlap of the match (`≈ 1`).
    pub match_overlap: f64,
    /// `|β_h − β_{h/2}| / |β_{h/2}|`.
    pub rel_change: f64,
    /// Rate `p` used in the Richardson factor.
    pub rate: f64,
    /// Estimated relative error of the coarse `β`:
    /// `rel_change / (1 − 2^{−p})`.
    pub estimate: f64,
    /// `E_z` energy fraction `1 − η` of the coarse mode
    /// ([`HybridPortMode::transverse_fraction`]).
    pub ez_energy_fraction: f64,
}

impl ModeAccuracy {
    /// The face resolution `h_req = h·(threshold/estimate)^{1/rate}` that
    /// brings the estimate down to `threshold`, for a coarse mesh size `h`.
    pub fn required_h(&self, h: f64, threshold: f64) -> f64 {
        if self.estimate <= threshold || self.estimate <= 0.0 {
            return h;
        }
        h * (threshold / self.estimate).powf(1.0 / self.rate)
    }
}

/// Match each of `coarse` (modes of the coarse face) to one mode of
/// `refined` (modes of `refinement.mesh` at the same `k₀`) by the B-pairing
/// of the nested prolongation (module docs). Returns, per coarse mode, the
/// refined index and the overlap, or `None` when no refined mode reaches
/// [`MATCH_MIN_OVERLAP`].
///
/// # Panics
///
/// Panics if a coarse transverse field or a refined mode has a non-P1 layout.
pub fn match_refined_modes(
    refinement: &UniformRefinement,
    coarse: &[&HybridPortMode],
    refined: &HybridPortModeSet,
) -> Vec<Option<(usize, f64)>> {
    let blocks = assemble_hybrid_blocks(&refinement.mesh, &refinement.eps_r)
        .expect("refined blocks assemble (validated coarse mesh)");
    let pair_vecs: Vec<Vec<f64>> = refined
        .modes
        .iter()
        .map(|m| transverse_pairing_vector(&refinement.mesh, m))
        .collect();
    coarse
        .iter()
        .map(|cm| {
            let p_t = refinement.prolong_edges(&cm.e_t);
            let m1p = sparse_matvec(blocks.m1.as_ref(), &p_t);
            best_match(cm, refined, &pair_vecs, &m1p)
        })
        .collect()
}

fn best_match(
    cm: &HybridPortMode,
    refined: &HybridPortModeSet,
    pair_vecs: &[Vec<f64>],
    m1p: &[f64],
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (j, (fm, w)) in refined.modes.iter().zip(pair_vecs).enumerate() {
        let o = m1p.iter().zip(w).map(|(a, b)| a * b).sum::<f64>().abs()
            / (cm.norm.abs() * fm.norm.abs()).sqrt();
        if best.is_none_or(|(_, bo)| o > bo) {
            best = Some((j, o));
        }
    }
    best.filter(|&(_, o)| o >= MATCH_MIN_OVERLAP)
}

// Return the canonical (sorted vertex) local basis indices used by the p=2 pencil.
fn p2_indices(vertices: [u32; 3], edges: &[[u32; 2]], t: usize) -> [usize; 8] {
    let mut dofs = [0; 8];
    for (k, (a, b)) in TRI_LOCAL_EDGES.into_iter().enumerate() {
        let e = edges.binary_search(&[vertices[a], vertices[b]]).unwrap();
        dofs[2 * k] = 2 * e;
        dofs[2 * k + 1] = 2 * e + 1;
    }
    dofs[6] = 2 * (edges.len() + t);
    dofs[7] = dofs[6] + 1;
    dofs
}

// Express a parent field exactly in the child's eight basis functions.
// Work on the reference parent. Dotting with a child edge vector gives
// the covariant pullback, independent of the physical triangle's shape.
fn restrict_p2(parent: [f64; 8], vertices: [[f64; 3]; 3]) -> [f64; 8] {
    let grad = [[-1., -1.], [1., 0.], [0., 1.]];
    let field = |lambda, coeff: &[f64; 8]| {
        let basis = tri_nedelec2_basis(&grad, lambda).0;
        std::array::from_fn::<_, 2, _>(|d| {
            basis.iter().zip(coeff).map(|(b, c)| b[d] * c).sum::<f64>()
        })
    };
    let tangent = |v: [f64; 2], a: usize, b: usize| {
        v[0] * (vertices[b][1] - vertices[a][1]) + v[1] * (vertices[b][2] - vertices[a][2])
    };
    let mut child = [0.; 8];
    let at_vertices = vertices.map(|lambda| field(lambda, &parent));
    // At the oriented edge endpoints the tangential values are W+Q and W-Q.
    for (k, (a, b)) in TRI_LOCAL_EDGES.into_iter().enumerate() {
        let start = tangent(at_vertices[a], a, b);
        let end = tangent(at_vertices[b], a, b);
        child[2 * k] = (start + end) * 0.5;
        child[2 * k + 1] = (start - end) * 0.5;
    }
    let center = field(
        std::array::from_fn(|d| vertices.iter().map(|v| v[d]).sum::<f64>() / 3.),
        &parent,
    );
    let edge_part = field([1. / 3.; 3], &child);
    let x = tangent(center, 0, 1) - edge_part[0];
    let y = tangent(center, 0, 2) - edge_part[1];
    // At the reference centroid the two interior bubbles are (2,1)/9 and (-1,1)/9.
    child[6] = 3. * (x + y);
    child[7] = 3. * (2. * y - x);
    child
}

fn prolong_p2(mesh: &TriMesh, fine: &TriMesh, coarse: &[f64]) -> Vec<f64> {
    let edges = mesh.edges();
    let fine_edges = fine.edges();
    assert_eq!(coarse.len(), 2 * (edges.len() + mesh.n_tris()));
    let mut out = vec![0.; 2 * (fine_edges.len() + fine.n_tris())];
    for (t, tri) in mesh.tris.iter().enumerate() {
        let mut parent = *tri;
        parent.sort_unstable();
        let coeff = p2_indices(parent, &edges, t).map(|i| coarse[i]);
        let first_child = 4 * t;
        for (offset, mut child) in fine.tris[first_child..first_child + 4]
            .iter()
            .copied()
            .enumerate()
        {
            let c = first_child + offset;
            child.sort_unstable();
            let vertices = child.map(|v| {
                if (v as usize) < mesh.n_nodes() {
                    parent.map(|n| f64::from(n == v))
                } else {
                    let edge = edges[v as usize - mesh.n_nodes()];
                    parent.map(|n| if edge.contains(&n) { 0.5 } else { 0. })
                }
            });
            for (i, value) in p2_indices(child, &fine_edges, c)
                .into_iter()
                .zip(restrict_p2(coeff, vertices))
            {
                out[i] = value;
            }
        }
    }
    out
}

struct MatchedLevelP2 {
    refinement: UniformRefinement,
    modes: HybridPortModeSet,
    matches: Vec<Option<(usize, f64)>>,
}

fn p2_level(
    face: PortFace<'_>,
    eps: &[f64],
    coarse: &[&HybridPortMode],
    opts: &HybridPortOpts,
) -> Result<MatchedLevelP2, HybridPortError> {
    let r = UniformRefinement::new(face.mesh, eps, face.interior_edge_mask, face.free_node_mask);
    let RefinedLevel { modes, matches } = p2_matched_level(face.mesh, &r, face.k0, coarse, opts)?;
    Ok(MatchedLevelP2 {
        refinement: r,
        modes,
        matches,
    })
}

/// A refined (`h/2`) solve of the accuracy estimate with the matches of the
/// coarse modes onto it (issue #1908: the p=2 hybrid wave port evaluates the
/// matched refined modes and their line quantities on the same level).
pub(crate) struct RefinedLevel {
    /// The mode set of the refined face.
    pub(crate) modes: HybridPortModeSet,
    /// Per coarse mode: the matched refined index and B-pairing overlap
    /// (`None` below [`MATCH_MIN_OVERLAP`]).
    pub(crate) matches: Vec<Option<(usize, f64)>>,
}

/// The refined solve and matches of [`p2_level`] on a refinement the caller
/// already holds: the p=2 modes of `refinement` (built from `coarse_mesh`)
/// at `k0` and, per coarse mode, the index and B-pairing overlap of its
/// counterpart — the p=2 twin of [`solve_refined`] followed by
/// [`match_refined_modes`].
pub(crate) fn p2_matched_level(
    coarse_mesh: &TriMesh,
    refinement: &UniformRefinement,
    k0: f64,
    coarse: &[&HybridPortMode],
    opts: &HybridPortOpts,
) -> Result<RefinedLevel, HybridPortError> {
    let r = refinement;
    let masks =
        HybridPecMasksP2::from_free_masks(&r.mesh, &r.interior_edge_mask, &r.free_node_mask);
    let refined = solve_hybrid_port_modes_p2(
        &r.mesh,
        &r.eps_r,
        &masks.interior_dof_mask,
        &masks.free_node_mask,
        k0,
        &HybridPortOpts {
            carry_complex_pairs: true,
            ..*opts
        },
    )?;
    let mass = assemble_hybrid_blocks_p2(&r.mesh, &r.eps_r)?.m1;
    let pairs: Vec<_> = refined
        .modes
        .iter()
        .map(|m| transverse_pairing_vector_p2(&r.mesh, m))
        .collect();
    let matches = coarse
        .iter()
        .map(|m| {
            let prolonged = prolong_p2(coarse_mesh, &r.mesh, &m.e_t);
            best_match(
                m,
                &refined,
                &pairs,
                &sparse_matvec(mass.as_ref(), &prolonged),
            )
        })
        .collect();
    Ok(RefinedLevel {
        modes: refined,
        matches,
    })
}

/// Estimate coarse quadratic-mode errors by a matched h/2 re-solve. When
/// `third_level` is set, re-solve at h/4 to measure the Richardson exponent.
/// An unavailable h/4 match leaves the two-level estimate at its nominal rate.
pub fn mode_accuracy_p2(
    face: PortFace<'_>,
    eps: &[f64],
    coarse: &[&HybridPortMode],
    opts: &HybridPortOpts,
    third_level: bool,
) -> Result<Vec<Option<ModeAccuracy>>, HybridPortError> {
    let MatchedLevelP2 {
        refinement: r,
        modes: refined,
        matches,
    } = p2_level(face, eps, coarse, opts)?;
    let mut rates = vec![NOMINAL_RATE; coarse.len()];
    if third_level {
        let selected: Vec<_> = matches
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.map(|(j, _)| (i, &refined.modes[j])))
            .collect();
        if !selected.is_empty() {
            let next = PortFace {
                mesh: &r.mesh,
                interior_edge_mask: &r.interior_edge_mask,
                free_node_mask: &r.free_node_mask,
                ..face
            };
            let modes: Vec<_> = selected.iter().map(|&(_, m)| m).collect();
            let finest = p2_level(next, &r.eps_r, &modes, opts)?;
            for ((i, m), matched) in selected.into_iter().zip(finest.matches) {
                if let Some((j, _)) = matched {
                    rates[i] = observed_rate(coarse[i].beta, m.beta, finest.modes.modes[j].beta);
                }
            }
        }
    }
    Ok(mode_accuracy_from_matches(
        coarse,
        &refined,
        &matches,
        Some(&rates),
    ))
}

/// Per-mode accuracy of `coarse` from a refined solve `refined` on
/// `refinement` ([`match_refined_modes`] + the Richardson estimate with
/// rate `rates[i]`, or [`NOMINAL_RATE`]).
pub fn mode_accuracy(
    refinement: &UniformRefinement,
    coarse: &[&HybridPortMode],
    refined: &HybridPortModeSet,
    rates: Option<&[f64]>,
) -> Vec<Option<ModeAccuracy>> {
    let matches = match_refined_modes(refinement, coarse, refined);
    mode_accuracy_from_matches(coarse, refined, &matches, rates)
}

/// [`mode_accuracy`] from precomputed [`match_refined_modes`] matches (so a
/// caller that also needs the refined indices assembles the refined blocks
/// once).
pub fn mode_accuracy_from_matches(
    coarse: &[&HybridPortMode],
    refined: &HybridPortModeSet,
    matches: &[Option<(usize, f64)>],
    rates: Option<&[f64]>,
) -> Vec<Option<ModeAccuracy>> {
    matches
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let (j, overlap) = (*m)?;
            let cm = coarse[i];
            let fm = &refined.modes[j];
            let rel_change = (cm.beta - fm.beta).norm() / fm.beta.norm();
            let rate = rates.map_or(NOMINAL_RATE, |r| r[i]);
            Some(ModeAccuracy {
                beta: cm.beta,
                beta_refined: fm.beta,
                match_overlap: overlap,
                rel_change,
                rate,
                estimate: rel_change / (1.0 - 2f64.powf(-rate)),
                ez_energy_fraction: 1.0 - cm.transverse_fraction,
            })
        })
        .collect()
}

/// Per-coarse-triangle hierarchical indicator of one **matched** mode pair
/// (Epic #835 Phase 5a, issue #1884):
///
/// ```text
///   η_T² = Σ_{children c of T} ∫_c |ẽ_t,h/2 − α P ẽ_t,h|² dA,
///   α   = (P ẽ_t,h)ᵀ M₁ ẽ_t,h/2 / ((P ẽ_t,h)ᵀ M₁ (P ẽ_t,h)),
/// ```
///
/// with `P` the exact nested Whitney prolongation
/// ([`UniformRefinement::prolong_edges`]) and `M₁` the refined face's unit
/// Whitney mass. `α` is the least-squares scale that minimizes the global
/// `M₁` norm of the difference, so the indicator does not depend on the
/// eigenvectors' arbitrary scale and sign. The entry is `η_T²` itself, and
/// the sum over all triangles is `‖ẽ_t,h/2 − α P ẽ_t,h‖²_{M₁}`.
///
/// `coarse` lives on the face `refinement` was built from and `refined` on
/// `refinement.mesh` at the same `k₀`; take it from [`match_refined_modes`].
/// The children of coarse triangle `t` are the refined triangles `4t..4t+3`.
///
/// **Transverse part only.** The longitudinal `ẽ_z` part is left out: it
/// would need a P1 node prolongation, which [`UniformRefinement`] does not
/// carry. An `E_z`-dominated mode is therefore under-indicated (see
/// [`ModeAccuracy::ez_energy_fraction`]).
///
/// # Panics
///
/// Panics if `coarse.e_t` does not have the coarse edge count, if
/// `refined.e_t` does not have the refined edge count, or if the refined
/// blocks fail to assemble.
pub fn mode_local_indicator(
    refinement: &UniformRefinement,
    coarse: &HybridPortMode,
    refined: &HybridPortMode,
) -> Vec<f64> {
    local_indicator_from_vectors(refinement, &coarse.e_t, &refined.e_t)
}

/// [`mode_local_indicator`] from the two transverse edge vectors; `α = 0`
/// when the prolonged coarse vector vanishes.
fn local_indicator_from_vectors(
    refinement: &UniformRefinement,
    coarse_e_t: &[f64],
    refined_e_t: &[f64],
) -> Vec<f64> {
    let p_t = refinement.prolong_edges(coarse_e_t);
    assert_eq!(
        refined_e_t.len(),
        p_t.len(),
        "refined e_t must have the refined edge count"
    );
    let blocks = assemble_hybrid_blocks(&refinement.mesh, &refinement.eps_r)
        .expect("refined blocks assemble (validated coarse mesh)");
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let m1_p = sparse_matvec(blocks.m1.as_ref(), &p_t);
    let m1_r = sparse_matvec(blocks.m1.as_ref(), refined_e_t);
    let den = dot(&p_t, &m1_p);
    let alpha = if den > 0.0 {
        dot(&p_t, &m1_r) / den
    } else {
        0.0
    };
    let diff: Vec<f64> = refined_e_t
        .iter()
        .zip(&p_t)
        .map(|(r, p)| r - alpha * p)
        .collect();
    let n_coarse = refinement.mesh.n_tris() / 4;
    let mut eta = vec![0.0; n_coarse];
    for (c, row) in refinement.mesh.tri_edges().iter().enumerate() {
        let tri = refinement.mesh.tris[c];
        let coords = tri.map(|v| refinement.mesh.nodes[v as usize]);
        let (_, m_loc, _) = tri_nedelec_local(&coords);
        let d = row.map(|(e, s)| f64::from(s) * diff[e as usize]);
        let mut q = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                q += d[i] * m_loc[i][j] * d[j];
            }
        }
        eta[c / 4] += q.max(0.0);
    }
    eta
}

/// Observed convergence rate of `β` from three nested levels:
/// `log₂(|β_h − β_{h/2}| / |β_{h/2} − β_{h/4}|)`, clamped to `[0.5, 4]`;
/// [`NOMINAL_RATE`] when the differences are at round-off.
pub fn observed_rate(beta_h: c64, beta_h2: c64, beta_h4: c64) -> f64 {
    let d1 = (beta_h - beta_h2).norm();
    let d2 = (beta_h2 - beta_h4).norm();
    let floor = 1e-13 * beta_h4.norm().max(1e-300);
    if d1 <= floor || d2 <= floor {
        return NOMINAL_RATE;
    }
    (d1 / d2).log2().clamp(0.5, 4.0)
}

/// Solve the hybrid pencil on a refinement level with the same window
/// options (complex pairs carried, so a mesh-level pair on the refined face
/// does not abort the estimate).
pub(crate) fn solve_refined(
    refinement: &UniformRefinement,
    k0: f64,
    opts: &HybridPortOpts,
) -> Result<HybridPortModeSet, super::port_modes::HybridPortError> {
    let opts = HybridPortOpts {
        carry_complex_pairs: true,
        ..*opts
    };
    super::port_modes::solve_hybrid_port_modes(
        &refinement.mesh,
        &refinement.eps_r,
        &refinement.interior_edge_mask,
        &refinement.free_node_mask,
        k0,
        &opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytic::waveguide::{
        rect_pec_interior_edges, rect_pec_interior_nodes, rect_tri_mesh,
    };

    fn jittered() -> TriMesh {
        let mut mesh = rect_tri_mesh(5, 4, 2.0, 1.0);
        for (i, p) in mesh.nodes.iter_mut().enumerate() {
            let on_wall = p[0] < 1e-12
                || (p[0] - 2.0).abs() < 1e-12
                || p[1] < 1e-12
                || (p[1] - 1.0).abs() < 1e-12;
            if !on_wall {
                p[0] += 0.03 * ((i as f64) * 1.7).sin();
                p[1] += 0.02 * ((i as f64) * 2.3).cos();
            }
        }
        mesh
    }

    /// Nested spaces: the prolongation preserves the Whitney mass and
    /// curl-curl forms exactly; the refined PEC masks equal the rim masks
    /// of the refined rectangle.
    #[test]
    fn prolongation_is_exact_on_nested_spaces() {
        let mesh = jittered();
        let eps: Vec<f64> = (0..mesh.n_tris()).map(|t| 1.0 + (t % 3) as f64).collect();
        let (_, em) = rect_pec_interior_edges(&mesh, 2.0, 1.0);
        let nm = rect_pec_interior_nodes(&mesh, 2.0, 1.0);
        let r = UniformRefinement::new(&mesh, &eps, &em, &nm);
        assert_eq!(r.mesh.n_tris(), 4 * mesh.n_tris());

        let n_e = mesh.edges().len();
        let u: Vec<f64> = (0..n_e).map(|k| ((k as f64) * 0.71).cos()).collect();
        let v: Vec<f64> = (0..n_e).map(|k| ((k as f64) * 1.13).sin()).collect();
        let bc = assemble_hybrid_blocks(&mesh, &eps).unwrap();
        let bf = assemble_hybrid_blocks(&r.mesh, &r.eps_r).unwrap();
        let (pu, pv) = (r.prolong_edges(&u), r.prolong_edges(&v));
        let form = |m: faer::sparse::SparseColMatRef<'_, usize, f64>, a: &[f64], b: &[f64]| {
            sparse_matvec(m, b)
                .iter()
                .zip(a)
                .map(|(x, y)| x * y)
                .sum::<f64>()
        };
        for (what, c, f) in [
            ("M1", bc.m1.as_ref(), bf.m1.as_ref()),
            ("M_eps", bc.m_eps.as_ref(), bf.m_eps.as_ref()),
            ("K", bc.k.as_ref(), bf.k.as_ref()),
        ] {
            let (want, got) = (form(c, &u, &v), form(f, &pu, &pv));
            assert!(
                (want - got).abs() <= 1e-12 * want.abs().max(1.0),
                "{what}: {got} vs {want}"
            );
        }

        // Refined masks = rim masks of the refined rectangle.
        let (_, em_f) = rect_pec_interior_edges(&r.mesh, 2.0, 1.0);
        let nm_f = rect_pec_interior_nodes(&r.mesh, 2.0, 1.0);
        assert_eq!(r.interior_edge_mask, em_f);
        assert_eq!(r.free_node_mask, nm_f);
    }

    #[test]
    fn quadratic_prolongation_preserves_mass_and_curl_energy() {
        let (mesh, r) = refined_jittered();
        let eps = vec![1.; mesh.n_tris()];
        let coarse = assemble_hybrid_blocks_p2(&mesh, &eps).unwrap();
        let fine = assemble_hybrid_blocks_p2(&r.mesh, &r.eps_r).unwrap();
        let u: Vec<_> = (0..coarse.m1.ncols())
            .map(|i| (i as f64 * 0.73).sin())
            .collect();
        let pu = prolong_p2(&mesh, &r.mesh, &u);
        let energy = |matrix: faer::sparse::SparseColMatRef<'_, usize, f64>, v: &[f64]| {
            sparse_matvec(matrix, v)
                .iter()
                .zip(v)
                .map(|(x, y)| x * y)
                .sum::<f64>()
        };
        for (a, b) in [(coarse.m1, fine.m1), (coarse.k, fine.k)] {
            let want = energy(a.as_ref(), &u);
            assert!((energy(b.as_ref(), &pu) / want - 1.).abs() < 1e-12);
        }
    }

    fn refined_jittered() -> (TriMesh, UniformRefinement) {
        let mesh = jittered();
        let eps: Vec<f64> = (0..mesh.n_tris()).map(|t| 1.0 + (t % 3) as f64).collect();
        let (_, em) = rect_pec_interior_edges(&mesh, 2.0, 1.0);
        let nm = rect_pec_interior_nodes(&mesh, 2.0, 1.0);
        let r = UniformRefinement::new(&mesh, &eps, &em, &nm);
        (mesh, r)
    }

    fn synthetic_mode(e_t: Vec<f64>) -> HybridPortMode {
        HybridPortMode {
            beta_sq: 1.0,
            beta: c64::new(1.0, 0.0),
            e_t,
            e_z: Vec::new(),
            norm: 1.0,
            residual: 0.0,
            residual_floor: 0.0,
            transverse_fraction: 1.0,
        }
    }

    /// Nested spaces: a refined transverse vector `c · P u` lies in the
    /// coarse space, so every `η_T` is at round-off whatever the scale and
    /// sign `c` (absorbed by `α`), relative to `‖Pu‖²_{M₁}`.
    #[test]
    fn local_indicator_is_exact_on_the_coarse_space() {
        let (mesh, r) = refined_jittered();
        let n_e = mesh.edges().len();
        let u: Vec<f64> = (0..n_e).map(|k| ((k as f64) * 0.71).cos()).collect();
        let p = r.prolong_edges(&u);
        let blocks = assemble_hybrid_blocks(&r.mesh, &r.eps_r).unwrap();
        let scale: f64 = p
            .iter()
            .zip(sparse_matvec(blocks.m1.as_ref(), &p))
            .map(|(a, b)| a * b)
            .sum();
        assert!(scale > 0.0);
        for c in [1.0, -3.7, 1e-3] {
            let refined = synthetic_mode(p.iter().map(|x| c * x).collect());
            let eta = mode_local_indicator(&r, &synthetic_mode(u.clone()), &refined);
            assert_eq!(eta.len(), mesh.n_tris());
            for (t, &e) in eta.iter().enumerate() {
                assert!(
                    (0.0..=1e-12 * scale).contains(&e),
                    "c = {c}, triangle {t}: η_T {e} vs ‖Pu‖² {scale}"
                );
            }
        }
    }

    /// The per-child Whitney masses partition the global `M₁` form: the sum
    /// of the indicator is `‖v − α P u‖²_{M₁}` with the least-squares `α`.
    #[test]
    fn local_indicator_partitions_the_global_m1_norm() {
        let (mesh, r) = refined_jittered();
        let n_e = mesh.edges().len();
        let u: Vec<f64> = (0..n_e).map(|k| ((k as f64) * 0.71).cos()).collect();
        let v: Vec<f64> = (0..r.mesh.edges().len())
            .map(|k| ((k as f64) * 1.13).sin())
            .collect();
        let eta = mode_local_indicator(&r, &synthetic_mode(u.clone()), &synthetic_mode(v.clone()));
        let p = r.prolong_edges(&u);
        let blocks = assemble_hybrid_blocks(&r.mesh, &r.eps_r).unwrap();
        let m1 = blocks.m1.as_ref();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let m1p = sparse_matvec(m1, &p);
        let alpha = dot(&p, &sparse_matvec(m1, &v)) / dot(&p, &m1p);
        let d: Vec<f64> = v.iter().zip(&p).map(|(x, p)| x - alpha * p).collect();
        let want = dot(&d, &sparse_matvec(m1, &d));
        let total: f64 = eta.iter().sum();
        assert!(total > 0.0);
        assert!(
            (total - want).abs() <= 1e-12 * want.abs().max(1.0),
            "Σ η_T {total} vs ‖v − αPu‖² {want}"
        );
    }
}
