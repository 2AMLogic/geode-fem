//! Quadratic (Tet10) geometry for the p=2 PEC cavity (issue #2095, Epic #836
//! Phase 6):
//!
//! 1. Tagged Gmsh tet10 import (sparse, scrambled node tags; material groups;
//!    PEC triangles), rejection of mixed / non-conforming / invalid meshes.
//! 2. Curved assembly: quadrature accuracy, tangential continuity across a
//!    curved shared face, equivalence with the affine path on straight edges.
//! 3. Unsupported consumers refuse curved input.
//! 4. The sphere cavity: affine (flat) vs quadratic geometry on matched
//!    corner meshes. Reproduce the retained table with
//!
//! ```sh
//! cargo test -p geode-core --release --test curved_tet10 sphere -- --nocapture
//! ```

mod common;
use common::box_fixtures::fit_slope;

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use geode_core::assembly::nedelec_p2::{P2DofMap, assemble_p2_km, assemble_p2_km_curved};
use geode_core::eigen::pec_cavity::{
    PecCavityError, PecCavitySettings, solve_tagged_curved_pec_cavity_modes,
    solve_tagged_pec_cavity_modes_at_order,
};
use geode_core::elements::ElementOrder;
use geode_core::elements::nedelec_p2::tet_nedelec2_shapes;
use geode_core::elements::tet10::{
    TET10_QUAD_POINTS, check_tet10_validity, tet_quad_conical, tet10_barycentric_gradients,
    tet10_nedelec2_local, tet10_point,
};
use geode_core::mesh::{
    GmshReader, MeshError, MeshReader, QuadraticTetMesh, TET_LOCAL_EDGES, TaggedTetMesh, TetMesh,
    cube_tet_mesh, read_tagged_quadratic_tet_mesh, read_tagged_tet_mesh,
};
use geode_core::testing::{TestBackend, test_device as device};

type B = TestBackend;

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

fn midpoint(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| 0.5 * (a[k] + b[k]))
}

// ---------------------------------------------------------------------------
// 1. Import
// ---------------------------------------------------------------------------

/// Gmsh tet10 mid-edge order (file positions 4..10) as corner pairs.
const GMSH_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)];

/// Two curved tets sharing face (p1, p2, p3), in two material volumes, with
/// six tri6 wall triangles. Node tags are sparse and listed out of order.
/// Every mid-edge node has its own offset from the edge midpoint, so a
/// swapped association is visible.
struct TwoTets {
    coords: BTreeMap<u64, [f64; 3]>,
    corners: [u64; 5],
    mids: BTreeMap<(u64, u64), u64>,
    tets: [[u64; 4]; 2],
}

fn two_tets() -> TwoTets {
    let corners = [901, 17, 350, 4, 77];
    let xyz = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let tets = [
        [corners[0], corners[1], corners[2], corners[3]],
        [corners[4], corners[1], corners[3], corners[2]],
    ];
    let mut coords: BTreeMap<u64, [f64; 3]> =
        corners.iter().copied().zip(xyz.iter().copied()).collect();
    let mut mids = BTreeMap::new();
    for tet in &tets {
        for &(a, b) in &GMSH_EDGES {
            let key = (tet[a].min(tet[b]), tet[a].max(tet[b]));
            let next = 2000 - 13 * mids.len() as u64;
            let tag = *mids.entry(key).or_insert(next);
            let mut x = midpoint(coords[&key.0], coords[&key.1]);
            x[0] += 0.004 * ((tag % 7) as f64 - 3.0);
            x[1] += 0.003 * ((tag % 5) as f64 - 2.0);
            x[2] += 0.002 * ((tag % 11) as f64 - 5.0);
            coords.insert(tag, x);
        }
    }
    TwoTets {
        coords,
        corners,
        mids,
        tets,
    }
}

impl TwoTets {
    fn mid(&self, a: u64, b: u64) -> u64 {
        self.mids[&(a.min(b), a.max(b))]
    }

    fn tet_row(&self, i: usize) -> Vec<u64> {
        let v = self.tets[i];
        let mut row = v.to_vec();
        row.extend(GMSH_EDGES.iter().map(|&(a, b)| self.mid(v[a], v[b])));
        row
    }

    /// The six boundary faces (all but the shared one) as tri6 rows.
    fn wall_rows(&self) -> Vec<Vec<u64>> {
        let [p0, p1, p2, p3, p4] = self.corners;
        [
            [p0, p1, p2],
            [p0, p1, p3],
            [p0, p2, p3],
            [p4, p1, p2],
            [p4, p1, p3],
            [p4, p2, p3],
        ]
        .iter()
        .map(|&[a, b, c]| vec![a, b, c, self.mid(a, b), self.mid(b, c), self.mid(c, a)])
        .collect()
    }

    /// `(entityDim, entityTag, elementType, rows)` element blocks.
    fn blocks(&self) -> Vec<(i32, i32, i32, Vec<Vec<u64>>)> {
        vec![
            (2, 1, 9, self.wall_rows()),
            (3, 1, 11, vec![self.tet_row(0)]),
            (3, 2, 11, vec![self.tet_row(1)]),
        ]
    }
}

/// Element tags start at 101 and run in block order (walls 101..=106, tets
/// 107 and 108 for [`TwoTets::blocks`]).
fn msh(coords: &BTreeMap<u64, [f64; 3]>, blocks: &[(i32, i32, i32, Vec<Vec<u64>>)]) -> String {
    let mut s = String::from("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n");
    s += "$PhysicalNames\n3\n2 5 \"wall\"\n3 7 \"air\"\n3 8 \"slab\"\n$EndPhysicalNames\n";
    s += "$Entities\n0 0 1 2\n1 0 0 0 1 1 1 1 5 0\n";
    s += "1 0 0 0 1 1 1 1 7 0\n2 0 0 0 1 1 1 1 8 0\n$EndEntities\n";
    let (lo, hi) = (
        coords.keys().next().unwrap(),
        coords.keys().next_back().unwrap(),
    );
    let _ = writeln!(
        s,
        "$Nodes\n1 {} {lo} {hi}\n3 1 0 {}",
        coords.len(),
        coords.len()
    );
    // Descending tag order: nothing may rely on ascending or consecutive tags.
    for tag in coords.keys().rev() {
        let _ = writeln!(s, "{tag}");
    }
    for x in coords.values().rev() {
        let _ = writeln!(s, "{:?} {:?} {:?}", x[0], x[1], x[2]);
    }
    s += "$EndNodes\n";
    let total: usize = blocks.iter().map(|b| b.3.len()).sum();
    let _ = writeln!(s, "$Elements\n{} {total} 101 {}", blocks.len(), 100 + total);
    let mut element = 101;
    for (dim, entity, kind, rows) in blocks {
        let _ = writeln!(s, "{dim} {entity} {kind} {}", rows.len());
        for r in rows {
            let nodes: Vec<String> = r.iter().map(u64::to_string).collect();
            let _ = writeln!(s, "{element} {}", nodes.join(" "));
            element += 1;
        }
    }
    s + "$EndElements\n"
}

#[test]
fn import_keeps_coordinates_edges_faces_groups_and_walls() {
    let t = two_tets();
    let mesh = read_tagged_quadratic_tet_mesh(msh(&t.coords, &t.blocks()).as_bytes())
        .expect("two-tet mesh");
    let tagged = mesh.corner_mesh();
    assert_eq!(tagged.mesh.n_nodes(), 5, "mid-edge nodes are not corners");
    assert_eq!(tagged.mesh.n_tets(), 2);
    assert_eq!(mesh.edge_midpoints().len(), 9);
    assert_eq!(tagged.tet_physical_tags, vec![7, 8]);
    assert_eq!(tagged.physical_group_tag(3, "air"), Some(7));
    assert_eq!(tagged.physical_group_tag(3, "slab"), Some(8));
    assert_eq!(tagged.physical_group_tag(2, "wall"), Some(5));

    for (i, tet) in t.tets.iter().enumerate() {
        let nodes = mesh.tet_nodes(i, [0, 1, 2, 3]);
        for k in 0..4 {
            assert_eq!(nodes[k], t.coords[&tet[k]], "tet {i} corner {k}");
        }
        for (e, &(a, b)) in TET_LOCAL_EDGES.iter().enumerate() {
            assert_eq!(
                nodes[4 + e],
                t.coords[&t.mid(tet[a], tet[b])],
                "tet {i} edge ({a},{b})"
            );
        }
    }

    // PEC triangles: same corners, and every one is a mesh face.
    let walls = tagged.triangles_with_tag(5);
    assert_eq!(walls.len(), 6);
    for (tri, row) in walls.iter().zip(t.wall_rows()) {
        for k in 0..3 {
            assert_eq!(tagged.mesh.nodes[tri[k] as usize], t.coords[&row[k]]);
        }
    }
    let mut keys: Vec<[u32; 3]> = walls
        .iter()
        .map(|t| {
            let mut s = *t;
            s.sort_unstable();
            s
        })
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, tagged.mesh.boundary_faces());
}

/// A file written by Gmsh itself (straight box, so every mid-edge node must
/// sit at its edge midpoint: this pins the gmsh edge ordering).
#[test]
fn gmsh_written_tet10_box_has_midpoints_on_their_edges() {
    let mesh = read_tagged_quadratic_tet_mesh(include_bytes!("fixtures/pec_box_tet10.msh"))
        .expect("gmsh tet10 box");
    let tagged = mesh.corner_mesh();
    for (e, m) in tagged.mesh.edges().iter().zip(mesh.edge_midpoints()) {
        let v = e.map(|i| tagged.mesh.nodes[i as usize]);
        assert!(dist(*m, midpoint(v[0], v[1])) < 1e-12, "edge {e:?}");
    }
    let wall = tagged.physical_group_tag(2, "wall").unwrap();
    assert_eq!(
        tagged.triangles_with_tag(wall).len(),
        tagged.mesh.boundary_faces().len()
    );
}

fn quadratic_err(text: &str) -> MeshError {
    read_tagged_quadratic_tet_mesh(text.as_bytes()).expect_err("must be rejected")
}

#[test]
fn mixed_nonconforming_and_invalid_files_are_rejected() {
    let t = two_tets();

    // A tet4 volume block next to the tet10 ones.
    let mut blocks = t.blocks();
    blocks[2] = (3, 2, 4, vec![t.tets[1].to_vec()]);
    let err = quadratic_err(&msh(&t.coords, &blocks)).to_string();
    assert!(
        err.contains("element type 4") && err.contains("mixed"),
        "{err}"
    );

    // First-order wall triangles.
    let mut blocks = t.blocks();
    blocks[0] = (2, 1, 2, vec![t.corners[..3].to_vec()]);
    let err = quadratic_err(&msh(&t.coords, &blocks)).to_string();
    assert!(err.contains("element type 2"), "{err}");

    // The second tet uses its own node on a shared edge.
    let mut coords = t.coords.clone();
    let shared = t.mid(t.corners[1], t.corners[2]);
    coords.insert(5000, coords[&shared]);
    let mut blocks = t.blocks();
    for tag in &mut blocks[2].3[0] {
        if *tag == shared {
            *tag = 5000;
        }
    }
    match quadratic_err(&msh(&coords, &blocks)) {
        MeshError::InvalidCurvedElement { element, reason } => {
            assert_eq!(element, 108, "{reason}");
            assert!(reason.contains("non-conforming"), "{reason}");
        }
        other => panic!("{other:?}"),
    }

    // A wall triangle carrying the wrong mid-edge node.
    let mut blocks = t.blocks();
    blocks[0].3[0].swap(3, 4);
    let err = quadratic_err(&msh(&t.coords, &blocks)).to_string();
    assert!(err.contains("boundary triangle"), "{err}");

    // A folded second element is named by its gmsh element tag.
    let mut coords = t.coords.clone();
    let lone = t.mid(t.corners[4], t.corners[1]);
    coords.insert(lone, [3.0, 2.0, 2.0]);
    match quadratic_err(&msh(&coords, &t.blocks())) {
        MeshError::InvalidCurvedElement { element, .. } => assert_eq!(element, 108),
        other => panic!("{other:?}"),
    }
}

/// Data the reader would not consume, or a physical group it could not store,
/// is an error rather than a silently smaller wall or a vacuum region.
#[test]
fn dropped_sections_blocks_and_physical_groups_are_rejected() {
    let t = two_tets();
    let text = msh(&t.coords, &t.blocks());

    // Wall triangles split off into a second $Elements section.
    let again = "$EndElements\n$Elements\n1 1 201 201\n2 1 9 1\n201 1 2 3 4 5 6\n$EndElements\n";
    let err = quadratic_err(&text.replace("$EndElements\n", again)).to_string();
    assert!(err.contains("repeated $Elements"), "{err}");

    // A header declaring fewer blocks than the section holds.
    let short = text.replace("$Elements\n3 ", "$Elements\n2 ");
    assert_ne!(short, text);
    let err = quadratic_err(&short).to_string();
    assert!(err.contains("more data than its headers declare"), "{err}");

    // A surface, then a volume, in two physical groups.
    for (row, entity) in [
        ("1 0 0 0 1 1 1 1 5 0\n", "surface entity 1"),
        ("2 0 0 0 1 1 1 1 8 0\n", "volume entity 2"),
    ] {
        let doubled = row.replace("1 1 1 1 ", "1 1 1 2 9 ");
        let changed = text.replace(row, &doubled);
        assert_ne!(changed, text);
        let err = quadratic_err(&changed).to_string();
        assert!(
            err.contains(entity) && err.contains("multiple physical groups"),
            "{err}"
        );
    }
}

// ---------------------------------------------------------------------------
// Validity criterion
// ---------------------------------------------------------------------------

/// The reference tet's ten nodes with offsets on chosen edges.
fn reference_nodes(offsets: &[(usize, [f64; 3])]) -> [[f64; 3]; 10] {
    let v = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut n = [[0.0; 3]; 10];
    n[..4].copy_from_slice(&v);
    for (e, &(a, b)) in TET_LOCAL_EDGES.iter().enumerate() {
        n[4 + e] = midpoint(v[a], v[b]);
    }
    for &(e, d) in offsets {
        for k in 0..3 {
            n[4 + e][k] += d[k];
        }
    }
    n
}

/// Positive `det J` at all four corners, negative inside: only a test of the
/// whole element can see it.
const INTERIOR_FOLD: [(usize, [f64; 3]); 2] = [(2, [0.0, 0.55, 0.15]), (5, [0.05, -0.05, 0.2])];

#[test]
fn inverted_singular_and_folded_elements_are_rejected() {
    check_tet10_validity(&reference_nodes(&[])).expect("straight reference tet");
    check_tet10_validity(&reference_nodes(&[(0, [0.0, -0.15, -0.1])])).expect("mildly curved");

    let mut inverted = reference_nodes(&[]);
    inverted.swap(1, 2);
    inverted.swap(5, 4); // m02 <-> m01
    inverted.swap(8, 9); // m13 <-> m23
    assert!(check_tet10_validity(&inverted).is_err(), "inverted");

    let flat = reference_nodes(&[]).map(|p| [p[0], p[1], 0.0]);
    assert!(check_tet10_validity(&flat).is_err(), "singular");

    let folded = reference_nodes(&INTERIOR_FOLD);
    for p in 0..4 {
        let lam = std::array::from_fn(|q| if p == q { 1.0 } else { 0.0 });
        let det = tet10_barycentric_gradients(&folded, &lam).1;
        assert!(det > 0.1, "corner {p} det {det}");
    }
    let det = tet10_barycentric_gradients(&folded, &[0.35, 0.0, 0.0, 0.65]).1;
    assert!(det < -0.1, "interior det {det}");
    let reason = check_tet10_validity(&folded).expect_err("folded");
    assert!(reason.contains("folded"), "{reason}");

    // The same through the in-memory constructor, with the tet index.
    let mut two = cube_tet_mesh(1, 1.0);
    two.tets.truncate(2);
    let second_only = two.tets[1];
    let edge = [second_only[1], second_only[2]];
    let edge = [edge[0].min(edge[1]), edge[0].max(edge[1])];
    assert!(!two.tets[0].contains(&edge[0]) || !two.tets[0].contains(&edge[1]));
    let nodes = two.nodes.clone();
    let err = QuadraticTetMesh::new(tagged(two), |e| {
        let mut m = midpoint(nodes[e[0] as usize], nodes[e[1] as usize]);
        if e == edge {
            m = [-3.0, 4.0, -3.0];
        }
        m
    })
    .expect_err("folded second tet");
    assert!(
        matches!(err, MeshError::InvalidCurvedElement { element: 1, .. }),
        "{err:?}"
    );
}

// ---------------------------------------------------------------------------
// 2. Assembly
// ---------------------------------------------------------------------------

/// Wrap a tet mesh with one volume group `vol` (tag 1) and its boundary
/// faces as `wall` (tag 2).
fn tagged(mut mesh: TetMesh) -> TaggedTetMesh {
    mesh.physical_groups = BTreeMap::from([((3, 1), "vol".into()), ((2, 2), "wall".into())]);
    let boundary_triangles = mesh.boundary_faces();
    TaggedTetMesh {
        tet_physical_tags: vec![1; mesh.n_tets()],
        triangle_physical_tags: vec![2; boundary_triangles.len()],
        boundary_triangles,
        mesh,
    }
}

fn frobenius_rel<const N: usize>(a: &[[f64; N]; N], b: &[[f64; N]; N]) -> f64 {
    let (mut d, mut s) = (0.0, 0.0);
    for i in 0..N {
        for j in 0..N {
            d += (a[i][j] - b[i][j]).powi(2);
            s += b[i][j].powi(2);
        }
    }
    (d / s).sqrt()
}

#[test]
fn curved_quadrature_matches_a_finer_rule() {
    let nodes = reference_nodes(&[(0, [0.0, -0.12, -0.08]), (3, [0.1, 0.1, 0.06])]);
    check_tet10_validity(&nodes).unwrap();
    let (k, m) = tet10_nedelec2_local(&nodes, &tet_quad_conical(TET10_QUAD_POINTS));
    let (k_ref, m_ref) = tet10_nedelec2_local(&nodes, &tet_quad_conical(14));
    let (ek, em) = (frobenius_rel(&k, &k_ref), frobenius_rel(&m, &m_ref));
    eprintln!("curved quadrature rel diff: K {ek:.3e}, M {em:.3e}");
    assert!(ek < 1e-5 && em < 1e-5, "K {ek:e} M {em:e}");
    // The element really is curved: the flat one differs by much more.
    let (kf, mf) = tet10_nedelec2_local(&reference_nodes(&[]), &tet_quad_conical(14));
    assert!(frobenius_rel(&kf, &k_ref) > 1e-2 && frobenius_rel(&mf, &m_ref) > 1e-2);
}

/// The Jacobian uses relative coordinates, so a translation by an exactly
/// representable offset changes neither validity nor the matrices.
#[test]
fn a_translated_element_keeps_its_matrices() {
    let nodes = reference_nodes(&[]);
    let rule = tet_quad_conical(TET10_QUAD_POINTS);
    let (k, m) = tet10_nedelec2_local(&nodes, &rule);
    for shift in [2.0_f64.powi(30), 2.0_f64.powi(50)] {
        let moved = nodes.map(|p| p.map(|x| x + shift));
        check_tet10_validity(&moved).expect("translated reference tet");
        let (k_moved, m_moved) = tet10_nedelec2_local(&moved, &rule);
        let (ek, em) = (frobenius_rel(&k_moved, &k), frobenius_rel(&m_moved, &m));
        assert!(
            ek < 1e-13 && em < 1e-13,
            "shift {shift:e}: K {ek:e} M {em:e}"
        );
    }
}

#[test]
fn straight_edges_reproduce_the_affine_global_matrices() {
    // A sheared cube, so no element is axis-aligned or equal-sized.
    let mut mesh = cube_tet_mesh(2, 1.0);
    for p in &mut mesh.nodes {
        let [x, y, z] = *p;
        *p = [x + 0.2 * y * y + 0.1 * z, y + 0.15 * x * z, z + 0.1 * x * x];
    }
    let dofs = P2DofMap::build(&mesh);
    let eps: Vec<f64> = (0..mesh.n_tets()).map(|t| 1.0 + (t % 3) as f64).collect();
    let (k, m) = assemble_p2_km(&mesh, &dofs, &eps);
    let curved = QuadraticTetMesh::straight(tagged(mesh)).expect("straight");
    let (kc, mc) = assemble_p2_km_curved(&curved, &dofs, &eps, TET10_QUAD_POINTS);
    for (name, a, c) in [("K", &k, &kc), ("M", &m, &mc)] {
        let (a, c) = (a.to_dense(), c.to_dense());
        let scale = a.norm_max();
        let diff = (&a - &c).norm_max();
        eprintln!("affine vs straight tet10 {name}: max diff {diff:.3e}, scale {scale:.3e}");
        assert!(diff < 1e-12 * scale, "{name}: {diff:e}");
    }
}

/// Two tets with a curved shared face, every local vertex order of the second:
/// the tangential trace of each global DOF on that face is single valued, and
/// DOFs seen by one side only have none.
#[test]
fn tangential_continuity_across_a_curved_shared_face() {
    let xyz = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let perms = [
        [1, 2, 3, 4],
        [4, 3, 2, 1],
        [2, 4, 1, 3],
        [3, 1, 4, 2],
        [2, 1, 3, 4],
        [4, 1, 2, 3],
    ];
    for second in perms {
        let mesh = TetMesh {
            nodes: xyz.to_vec(),
            tets: vec![[0, 1, 2, 3], second],
            physical_groups: BTreeMap::new(),
        };
        let nodes = mesh.nodes.clone();
        // Bulge the three edges of the shared face {1, 2, 3}.
        let curved = QuadraticTetMesh::new(tagged_any_orientation(mesh), |e| {
            let mut m = midpoint(nodes[e[0] as usize], nodes[e[1] as usize]);
            if e[0] != 0 && e[1] != 0 && e[1] != 4 {
                m[0] += 0.09;
                m[1] += 0.07;
                m[2] += 0.11;
            }
            m
        })
        .expect("valid curved pair");
        // The local order actually stored (positively oriented).
        let mesh = &curved.corner_mesh().mesh;
        let dofs = P2DofMap::build(mesh);

        for face_bary in [[0.2, 0.3, 0.5], [0.6, 0.1, 0.3], [1.0 / 3.0; 3]] {
            // global DOF -> tangential components seen by each side
            let mut sides: [HashMap<usize, [f64; 2]>; 2] = Default::default();
            let mut point = [[0.0; 3]; 2];
            let mut tangents = [[[0.0; 3]; 2]; 2];
            for t in 0..2 {
                let perm = dofs.tet_perm[t];
                let tet = mesh.tets[t];
                // Barycentrics in sorted-vertex order: weight of global
                // nodes 1, 2, 3; zero on the opposite vertex.
                let lam: [f64; 4] = std::array::from_fn(|i| match tet[perm[i]] {
                    g @ 1..=3 => face_bary[g as usize - 1],
                    _ => 0.0,
                });
                let local = curved.tet_nodes(t, perm);
                point[t] = tet10_point(&local, &lam);
                // Physical face tangents: derivative of the map along the
                // face's barycentric directions.
                let h = 1e-6;
                let slot = |g: u32| (0..4).position(|i| tet[perm[i]] == g).unwrap();
                for (d, g) in [2u32, 3].into_iter().enumerate() {
                    let (mut up, mut down) = (lam, lam);
                    up[slot(g)] += h;
                    up[slot(1)] -= h;
                    down[slot(g)] -= h;
                    down[slot(1)] += h;
                    let (a, b) = (tet10_point(&local, &up), tet10_point(&local, &down));
                    tangents[t][d] = std::array::from_fn(|k| (a[k] - b[k]) / (2.0 * h));
                }
                let (grad, _) = tet10_barycentric_gradients(&local, &lam);
                let (n, _) = tet_nedelec2_shapes(&lam, &grad);
                for (i, v) in n.iter().enumerate() {
                    let tr = tangents[t].map(|s| v[0] * s[0] + v[1] * s[1] + v[2] * s[2]);
                    sides[t].insert(dofs.tet_dofs[t][i], tr);
                }
            }
            assert!(dist(point[0], point[1]) < 1e-12, "same physical point");
            let mut shared_nonzero = 0;
            for t in 0..2 {
                for (dof, tr) in &sides[t] {
                    let other = sides[1 - t].get(dof).copied().unwrap_or([0.0; 2]);
                    for d in 0..2 {
                        assert!(
                            (tr[d] - other[d]).abs() < 1e-8,
                            "{second:?} dof {dof}: {tr:?} vs {other:?}"
                        );
                    }
                    shared_nonzero += usize::from(tr[0].abs() + tr[1].abs() > 1e-3);
                }
            }
            assert!(shared_nonzero >= 10, "the face trace is not vacuous");
        }
    }
}

/// [`tagged`] for the continuity test, orienting each tet positively first
/// (an odd permutation would be rejected as inverted).
fn tagged_any_orientation(mut mesh: TetMesh) -> TaggedTetMesh {
    for tet in &mut mesh.tets {
        let v = tet.map(|i| mesh.nodes[i as usize]);
        let e: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|k| v[i + 1][k] - v[0][k]));
        let det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
            - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
            + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
        if det < 0.0 {
            tet.swap(2, 3);
        }
    }
    tagged(mesh)
}

// ---------------------------------------------------------------------------
// 3. Unsupported consumers
// ---------------------------------------------------------------------------

/// Every affine consumer (p=1 and p=2 cavities, driven, ports, CLI) reads a
/// mesh through `GmshReader`, which must refuse a second-order file instead
/// of skipping its tet10 blocks; a curved mesh in memory is not a `TetMesh`,
/// and the curved eigensolve refuses p=1.
#[test]
fn unsupported_paths_refuse_curved_input() {
    let t = two_tets();
    let text = msh(&t.coords, &t.blocks());
    let mut mixed = t.blocks();
    mixed[2] = (3, 2, 4, vec![t.tets[1].to_vec()]);
    for text in [text, msh(&t.coords, &mixed)] {
        for err in [
            GmshReader.read_tet_mesh(text.as_bytes()).map(|_| ()),
            read_tagged_tet_mesh(text.as_bytes()).map(|_| ()),
        ] {
            let err = err.expect_err("affine reader must refuse").to_string();
            assert!(err.contains("Tet10") || err.contains("Tri6"), "{err}");
        }
    }

    let curved = QuadraticTetMesh::straight(tagged(cube_tet_mesh(2, 1.0))).unwrap();
    let err = solve_tagged_curved_pec_cavity_modes(
        &curved,
        &["wall"],
        &[],
        ElementOrder::P1,
        &PecCavitySettings::new(10.0, 1),
    )
    .expect_err("p=1 on curved geometry");
    assert!(
        matches!(&err, PecCavityError::InvalidInput(m) if m.contains("p=2")),
        "{err}"
    );
}

// ---------------------------------------------------------------------------
// 4. Sphere cavity: flat vs curved geometry
// ---------------------------------------------------------------------------

/// Unit ball: the 20 cones of an icosahedron, each split into `n³` tets
/// (Freudenthal), mapped radially so layer `i` lies on radius `i/n`.
fn ball(n: usize) -> TetMesh {
    let g = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let mut ico = Vec::new();
    for a in [-1.0, 1.0] {
        for b in [-g, g] {
            ico.extend([[0.0, a, b], [a, b, 0.0], [b, 0.0, a]]);
        }
    }
    // Faces: the vertex triples at mutual edge length 2.
    let near = |i: usize, j: usize| (dist(ico[i], ico[j]) - 2.0).abs() < 1e-9;
    let mut faces = Vec::new();
    for i in 0..12 {
        for j in i + 1..12 {
            for k in j + 1..12 {
                if near(i, j) && near(j, k) && near(i, k) {
                    faces.push([i, j, k]);
                }
            }
        }
    }
    assert_eq!(faces.len(), 20);

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut index: HashMap<Vec<(usize, usize)>, u32> = HashMap::new();
    let mut tets = Vec::new();
    for f in &faces {
        // Kuhn coordinates n ≥ x ≥ y ≥ z ≥ 0; the weights of (centre, a, b,
        // c) are (n−x, x−y, y−z, z) with a < b < c globally, so neighbouring
        // cones split their shared face the same way.
        let mut node = |x: [usize; 3]| -> u32 {
            let w = [x[0] - x[1], x[1] - x[2], x[2]];
            let key: Vec<(usize, usize)> =
                (0..3).filter(|&s| w[s] > 0).map(|s| (f[s], w[s])).collect();
            *index.entry(key).or_insert_with(|| {
                let dir: [f64; 3] = std::array::from_fn(|d| {
                    (0..3).map(|s| w[s] as f64 * ico[f[s]][d]).sum::<f64>()
                });
                let len = dist(dir, [0.0; 3]);
                let r = x[0] as f64 / n as f64;
                nodes.push(if x[0] == 0 {
                    [0.0; 3]
                } else {
                    dir.map(|c| r * c / len)
                });
                nodes.len() as u32 - 1
            })
        };
        for cell in 0..n * n * n {
            let c = [cell / (n * n), cell / n % n, cell % n];
            for order in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let mut x = [c; 4];
                for step in 0..3 {
                    x[step + 1] = x[step];
                    x[step + 1][order[step]] += 1;
                }
                if x.iter().all(|p| p[0] <= n && p[1] <= p[0] && p[2] <= p[1]) {
                    tets.push(x.map(&mut node));
                }
            }
        }
    }
    assert_eq!(tets.len(), 20 * n * n * n);
    for tet in &mut tets {
        let v = tet.map(|i| nodes[i as usize]);
        let e: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|k| v[i + 1][k] - v[0][k]));
        let det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
            - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
            + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
        if det < 0.0 {
            tet.swap(2, 3);
        }
    }
    TetMesh {
        nodes,
        tets,
        physical_groups: BTreeMap::new(),
    }
}

/// The ball with boundary mid-edge nodes projected onto the sphere (interior
/// edges stay straight).
fn curved_ball(flat: TaggedTetMesh) -> QuadraticTetMesh {
    let nodes = flat.mesh.nodes.clone();
    let boundary: std::collections::HashSet<[u32; 2]> = flat
        .boundary_triangles
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [a, c], [b, c]])
        .map(|[a, b]| [a.min(b), a.max(b)])
        .collect();
    QuadraticTetMesh::new(flat, |e| {
        let m = midpoint(nodes[e[0] as usize], nodes[e[1] as usize]);
        if boundary.contains(&e) {
            let r = dist(m, [0.0; 3]);
            m.map(|x| x / r)
        } else {
            m
        }
    })
    .expect("curved ball is valid")
}

/// Lowest PEC eigenvalue `λ = k²` of the unit ball: the TM₁ mode, first
/// positive root of `(x j₁(x))' = cos x / x − sin x / x² + sin x`.
fn analytic_lambda() -> f64 {
    let f = |x: f64| x.cos() / x - x.sin() / (x * x) + x.sin();
    let (mut lo, mut hi) = (2.0, 3.5);
    assert!(f(lo) > 0.0 && f(hi) < 0.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo * lo
}

#[test]
fn sphere_cavity_converges_at_second_order_flat_and_fourth_order_curved() {
    let exact = analytic_lambda();
    assert!((exact.sqrt() - 2.743_707_27).abs() < 1e-7);
    let settings = PecCavitySettings {
        tol: 1e-12,
        residual_tol: 1e-8,
        ..PecCavitySettings::new(0.8 * exact, 3)
    };
    eprintln!(
        "sphere R=1, exact λ = {exact:.10}; sigma = {:.4}, Lanczos tol = {:e}, residual_tol = {:e}",
        settings.sigma, settings.tol, settings.residual_tol
    );
    let (mut hs, mut flat_err, mut curved_err) = (Vec::new(), Vec::new(), Vec::new());
    for n in [2, 3, 4, 6] {
        let flat = tagged(ball(n));
        let curved = curved_ball(flat.clone());
        let f = solve_tagged_pec_cavity_modes_at_order::<B>(
            &flat,
            &["wall"],
            &[],
            ElementOrder::P2,
            &settings,
            &device(),
        )
        .expect("flat solve");
        let c = solve_tagged_curved_pec_cavity_modes(
            &curved,
            &["wall"],
            &[],
            ElementOrder::P2,
            &settings,
        )
        .expect("curved solve");
        let (lf, lc) = (f.modes.modes[0].lambda, c.modes.modes[0].lambda);
        let (ef, ec) = ((lf - exact).abs() / exact, (lc - exact).abs() / exact);
        let res =
            |s: &geode_core::eigen::pec_cavity::SpaceCavityModes| s.modes.modes[0].residual_rel;
        let h = 1.0 / n as f64;
        eprintln!(
            "h = {h:.4} tets = {:5} dofs = {:6}  flat λ = {lf:.10} err {ef:.3e} res {:.1e}  \
             curved λ = {lc:.10} err {ec:.3e} res {:.1e}",
            flat.mesh.n_tets(),
            c.modes.n_interior,
            res(&f),
            res(&c),
        );
        hs.push(h);
        flat_err.push(ef);
        curved_err.push(ec);
    }
    let (sf, sc) = (fit_slope(&hs, &flat_err), fit_slope(&hs, &curved_err));
    eprintln!("log-error vs log-h slope (all levels): flat {sf:.3}, curved {sc:.3}");
    assert!((1.5..=2.5).contains(&sf), "flat slope {sf}");
    assert!((3.5..=4.5).contains(&sc), "curved slope {sc}");
}
