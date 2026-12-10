//! Shared slab-loaded port face for the hybrid port suites
//! (`hybrid_port_modes.rs`, `hybrid_port_modes_p2.rs`,
//! `hybrid_port_pencil_p2.rs`, `hybrid_port_lossy.rs`).
//!
//! Pulled in with
//! `#[path = "common/slab_port_fixture.rs"] mod slab_port_fixture;`.
//!
//! # The fixture
//!
//! PEC guide `a = 2`, `b = 1`, slab `0 ≤ y ≤ d = b/2`, on a structured
//! [`rect_tri_mesh`] with `nx = 2·ny` and `ny` even so the interface lies on
//! mesh edges. Each triangle is tagged by its centroid: `in_slab` iff
//! `y_c < d`. The p=1/p=2 goldens and the lossy goldens all solve this one
//! face; each suite maps the membership to its own material (real `eps_slab`
//! / `eps_top`, or complex with a vacuum upper layer) and builds its own PEC
//! masks. The analytic oracle is
//! [`geode_core::analytic::loaded_guide::SlabLoadedGuide`] on `(A, B, D)`.

use geode_core::analytic::waveguide::{TriMesh, rect_tri_mesh};

/// Guide width `a`.
pub const A: f64 = 2.0;
/// Guide height `b`.
pub const B: f64 = 1.0;
/// Slab thickness `d = b/2`: the slab fills `0 ≤ y ≤ d`.
pub const D: f64 = 0.5;

/// The `2·ny × ny` structured face and its per-triangle slab membership.
pub struct SlabPortFace {
    pub mesh: TriMesh,
    /// Per triangle: the centroid lies below `y = d`.
    pub in_slab: Vec<bool>,
}

/// The slab-loaded guide at `h = b/ny`; panics unless `ny` is even.
pub fn slab_port_face(ny: usize) -> SlabPortFace {
    assert!(
        ny.is_multiple_of(2),
        "ny must be even so y = d is a grid line"
    );
    let mesh = rect_tri_mesh(2 * ny, ny, A, B);
    let in_slab = mesh
        .tris
        .iter()
        .map(|t| t.iter().map(|&v| mesh.nodes[v as usize][1]).sum::<f64>() / 3.0 < D)
        .collect();
    SlabPortFace { mesh, in_slab }
}
