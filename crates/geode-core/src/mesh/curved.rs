//! Quadratic (Tet10) tetrahedral meshes (issue #2095, Epic #836 Phase 6).
//!
//! A [`QuadraticTetMesh`] is deliberately **not** a [`TetMesh`]: every
//! `TetMesh` consumer assumes affine elements, so none of them can receive a
//! curved mesh by accident. The only supported consumer is the lossless
//! `p=2` PEC eigensolve
//! ([`crate::eigen::pec_cavity::solve_tagged_curved_pec_cavity_modes`]) and
//! its assembly
//! ([`crate::assembly::nedelec_p2::assemble_p2_km_curved`]). Ports, driven
//! solves, `p=1`, open boundaries, adaptivity, CLI support and geometry
//! gradients are not implemented for curved geometry.
//!
//! The mesh is stored as a corner-only [`TaggedTetMesh`] plus exactly one
//! mid-edge coordinate per global edge, so two tets sharing an edge or face
//! share its geometry by construction.

use std::collections::{BTreeMap, HashMap};

use super::{MeshError, TET_LOCAL_EDGES, TaggedTetMesh, TetMesh, msh_tags, parse_physical_names};
use crate::elements::tet10::check_tet10_validity;

/// Gmsh element type of the 10-node tetrahedron.
const GMSH_TET10: i32 = 11;
/// Gmsh element type of the 6-node triangle.
const GMSH_TRI6: i32 = 9;
/// Gmsh types skipped outright: 2/3-node lines and points.
const GMSH_SKIPPED: [i32; 3] = [1, 8, 15];

/// Local edge of each gmsh tet10 mid-edge node (file positions 4..10):
/// `(0,1), (1,2), (0,2), (0,3), (2,3), (1,3)`, as indices into
/// [`TET_LOCAL_EDGES`].
const GMSH_TET10_EDGES: [usize; 6] = [0, 3, 1, 2, 5, 4];

/// A validated quadratic tetrahedral mesh with physical tags. See the module
/// docs.
#[derive(Clone, Debug, PartialEq)]
pub struct QuadraticTetMesh {
    corners: TaggedTetMesh,
    edges: Vec<[u32; 2]>,
    edge_midpoints: Vec<[f64; 3]>,
}

impl QuadraticTetMesh {
    /// Curve the corner mesh `corners`: `midpoint([a, b])` is the mid-edge
    /// node of global edge `[a, b]` (`a < b`, corner-node indices).
    ///
    /// # Errors
    ///
    /// [`MeshError::InvalidCurvedElement`] (with the 0-based tet index) if
    /// any element fails the validity criterion of
    /// [`crate::elements::tet10`].
    pub fn new(
        corners: TaggedTetMesh,
        midpoint: impl FnMut([u32; 2]) -> [f64; 3],
    ) -> Result<Self, MeshError> {
        let edges = corners.mesh.edges();
        let edge_midpoints = edges.iter().copied().map(midpoint).collect();
        let out = Self {
            corners,
            edges,
            edge_midpoints,
        };
        out.validate(|t| t as u64)?;
        Ok(out)
    }

    /// The corner mesh with every mid-edge node at the exact edge midpoint
    /// (affine geometry expressed as quadratic).
    ///
    /// # Errors
    ///
    /// As [`QuadraticTetMesh::new`] (an inverted or degenerate corner tet).
    pub fn straight(corners: TaggedTetMesh) -> Result<Self, MeshError> {
        let nodes = corners.mesh.nodes.clone();
        Self::new(corners, |[a, b]| {
            std::array::from_fn(|k| 0.5 * (nodes[a as usize][k] + nodes[b as usize][k]))
        })
    }

    /// The corner-node topology and physical tags. **This is flat geometry**:
    /// handing it to an affine path discards the curvature.
    pub fn corner_mesh(&self) -> &TaggedTetMesh {
        &self.corners
    }

    /// Mid-edge coordinates, parallel to `corner_mesh().mesh.edges()`.
    pub fn edge_midpoints(&self) -> &[[f64; 3]] {
        &self.edge_midpoints
    }

    /// The ten nodes of tet `t` with its corners taken in the local order
    /// `perm` (identity: `[0, 1, 2, 3]`), in the
    /// [`crate::elements::tet10`] layout: four corners then the mid-edge
    /// nodes in [`TET_LOCAL_EDGES`] order.
    pub fn tet_nodes(&self, t: usize, perm: [usize; 4]) -> [[f64; 3]; 10] {
        let tet = &self.corners.mesh.tets[t];
        let v: [u32; 4] = std::array::from_fn(|i| tet[perm[i]]);
        let mut out = [[0.0; 3]; 10];
        for i in 0..4 {
            out[i] = self.corners.mesh.nodes[v[i] as usize];
        }
        for (e, &(a, b)) in TET_LOCAL_EDGES.iter().enumerate() {
            let key = [v[a].min(v[b]), v[a].max(v[b])];
            let ge = self
                .edges
                .binary_search(&key)
                .expect("edge of a tet is in the edge table");
            out[4 + e] = self.edge_midpoints[ge];
        }
        out
    }

    fn validate(&self, element_id: impl Fn(usize) -> u64) -> Result<(), MeshError> {
        for t in 0..self.corners.mesh.n_tets() {
            check_tet10_validity(&self.tet_nodes(t, [0, 1, 2, 3])).map_err(|reason| {
                MeshError::InvalidCurvedElement {
                    element: element_id(t),
                    reason,
                }
            })?;
        }
        Ok(())
    }
}

/// Refuse a repeated section: only the first would be read, silently dropping
/// the rest (e.g. PEC triangles).
fn reject_repeated_sections(text: &str) -> Result<(), MeshError> {
    for name in [
        "MeshFormat",
        "PhysicalNames",
        "Entities",
        "Nodes",
        "Elements",
    ] {
        let open = format!("${name}");
        if text.lines().filter(|l| l.trim() == open).count() > 1 {
            return Err(MeshError::Parse(format!(
                "repeated {open} section: each section may appear only once"
            )));
        }
    }
    Ok(())
}

/// Refuse lines left over after the blocks a section header declares.
fn expect_end<'a>(
    mut lines: impl Iterator<Item = &'a str>,
    section: &str,
) -> Result<(), MeshError> {
    match lines.next() {
        None => Ok(()),
        Some(line) => Err(MeshError::Parse(format!(
            "{section} holds more data than its headers declare, from line {line:?}"
        ))),
    }
}

/// The non-empty lines of section `$name`.
fn section<'a>(text: &'a str, name: &str) -> Result<impl Iterator<Item = &'a str>, MeshError> {
    let open = format!("${name}");
    let close = format!("$End{name}");
    let start = text
        .find(&open)
        .ok_or_else(|| MeshError::Parse(format!("missing {open} section")))?
        + open.len();
    let len = text[start..]
        .find(&close)
        .ok_or_else(|| MeshError::Parse(format!("missing {close} terminator")))?;
    Ok(text[start..start + len]
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty()))
}

/// The next line of `lines` split into numbers, at least `min` of them.
fn row<'a, T: std::str::FromStr>(
    lines: &mut impl Iterator<Item = &'a str>,
    min: usize,
    what: &str,
) -> Result<Vec<T>, MeshError> {
    let line = lines
        .next()
        .ok_or_else(|| MeshError::Parse(format!("unexpected end of {what}")))?;
    let out = line
        .split_ascii_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<T>, _>>()
        .map_err(|_| MeshError::Parse(format!("bad {what} line: {line:?}")))?;
    if out.len() < min {
        return Err(MeshError::Parse(format!("short {what} line: {line:?}")));
    }
    Ok(out)
}

/// `node tag → coordinates` from `$Nodes`, reading every tag explicitly.
fn node_table(text: &str) -> Result<BTreeMap<u64, [f64; 3]>, MeshError> {
    let mut lines = section(text, "Nodes")?;
    let header: Vec<u64> = row(&mut lines, 4, "$Nodes header")?;
    let mut out = BTreeMap::new();
    for _ in 0..header[0] {
        let block: Vec<i64> = row(&mut lines, 4, "node block header")?;
        let mut tags = Vec::new();
        for _ in 0..block[3] {
            tags.push(row::<u64>(&mut lines, 1, "node tag")?[0]);
        }
        for tag in tags {
            // Parametric blocks append (u, v, w) after the coordinates.
            let x: Vec<f64> = row(&mut lines, 3, "node coordinates")?;
            if out.insert(tag, [x[0], x[1], x[2]]).is_some() {
                return Err(MeshError::Parse(format!("duplicate node tag {tag}")));
            }
        }
    }
    expect_end(lines, "$Nodes")?;
    Ok(out)
}

/// Load a tagged second-order Gmsh mesh (MSH 4.1 ASCII, 10-node tets with
/// 6-node boundary triangles) as a validated [`QuadraticTetMesh`].
///
/// Node tags may be sparse and in any order. Corner nodes are numbered in
/// ascending tag order.
///
/// # Errors
///
/// - [`MeshError::Parse`] for a binary or malformed file, any element type
///   other than tet10 / tri6 / lines / points (in particular a **mixed**
///   mesh with tet4 or other volume blocks, or 3-node surface triangles), a
///   repeated section or more data than a section header declares, a surface
///   or volume in more than one physical group, no tet10 elements, an untagged volume, mid-edge nodes that disagree
///   between elements sharing an edge, or a boundary triangle that is not on
///   the volume mesh.
/// - [`MeshError::InvalidNodeRef`] for a dangling node reference.
/// - [`MeshError::InvalidCurvedElement`] (with the gmsh element tag) for an
///   inverted, singular or folded element.
pub fn read_tagged_quadratic_tet_mesh(source: &[u8]) -> Result<QuadraticTetMesh, MeshError> {
    let text = std::str::from_utf8(source)
        .map_err(|e| MeshError::Parse(format!("mesh is not UTF-8: {e}")))?;
    reject_repeated_sections(text)?;
    let format: Vec<String> = row(&mut section(text, "MeshFormat")?, 3, "$MeshFormat")?;
    if format[0] != "4.1" || format[1] != "0" {
        return Err(MeshError::Parse(format!(
            "the quadratic reader needs MSH 4.1 ASCII, got version {} file-type {}",
            format[0], format[1]
        )));
    }
    let physical_groups = parse_physical_names(source)?;
    let entity_phys = msh_tags::parse_single_physical_tags_2d_3d(text)?;
    let coords = node_table(text)?;
    let coord = |tag: u64| coords.get(&tag).ok_or(MeshError::InvalidNodeRef(tag));

    // (element tag, physical tag, node tags)
    let mut tets: Vec<(u64, i32, Vec<u64>)> = Vec::new();
    let mut tris: Vec<(i32, Vec<u64>)> = Vec::new();
    let mut lines = section(text, "Elements")?;
    let header: Vec<u64> = row(&mut lines, 4, "$Elements header")?;
    for _ in 0..header[0] {
        let block: Vec<i64> = row(&mut lines, 4, "element block header")?;
        let (dim, entity, kind, count) = (block[0], block[1], block[2], block[3]);
        let phys = entity_phys.get(&(dim as i32, entity as i32)).copied();
        let n_nodes = match i32::try_from(kind).unwrap_or(-1) {
            GMSH_TET10 => 10,
            GMSH_TRI6 => 6,
            k if GMSH_SKIPPED.contains(&k) => 0,
            _ => {
                return Err(MeshError::Parse(format!(
                    "unsupported gmsh element type {kind} ({count} elements, entity dim {dim}, \
                     tag {entity}) in a second-order mesh: only 10-node tets and 6-node \
                     triangles are accepted; mixed-order or mixed-shape meshes are not supported"
                )));
            }
        };
        for _ in 0..count {
            let r: Vec<u64> = row(&mut lines, 1 + n_nodes, "element")?;
            if n_nodes == 0 {
                continue;
            }
            if r.len() != 1 + n_nodes {
                return Err(MeshError::Parse(format!(
                    "element {} has {} nodes, expected {n_nodes}",
                    r[0],
                    r.len() - 1
                )));
            }
            if n_nodes == 10 {
                let phys = phys.ok_or_else(|| {
                    MeshError::Parse(format!(
                        "tet block (dim=3, tag={entity}) has no physical tag"
                    ))
                })?;
                tets.push((r[0], phys, r[1..].to_vec()));
            } else {
                tris.push((phys.unwrap_or(0), r[1..].to_vec()));
            }
        }
    }
    expect_end(lines, "$Elements")?;
    if tets.is_empty() {
        return Err(MeshError::Parse("no 10-node tetrahedra in the mesh".into()));
    }

    // Compact the corner nodes (ascending tag order).
    let mut corner_tags: Vec<u64> = tets.iter().flat_map(|t| t.2[..4].to_vec()).collect();
    corner_tags.sort_unstable();
    corner_tags.dedup();
    let mut nodes = Vec::with_capacity(corner_tags.len());
    let mut index: HashMap<u64, u32> = HashMap::with_capacity(corner_tags.len());
    for &tag in &corner_tags {
        let i = u32::try_from(nodes.len()).map_err(|_| MeshError::NodeTagOverflow(tag))?;
        index.insert(tag, i);
        nodes.push(*coord(tag)?);
    }
    let corner = |tag: u64| -> Result<u32, MeshError> {
        index.get(&tag).copied().ok_or_else(|| {
            coords
                .get(&tag)
                .map_or(MeshError::InvalidNodeRef(tag), |_| {
                    MeshError::Parse(format!(
                        "boundary triangle corner node {tag} is not a tet corner"
                    ))
                })
        })
    };

    // One mid-edge node per global edge, one edge per mid-edge node.
    let mut edge_mid: BTreeMap<[u32; 2], u64> = BTreeMap::new();
    let mut mid_edge: HashMap<u64, [u32; 2]> = HashMap::new();
    let mut tet_corners = Vec::with_capacity(tets.len());
    for (element, _, tags) in &tets {
        let mut v = [0u32; 4];
        for (slot, &tag) in v.iter_mut().zip(tags) {
            *slot = corner(tag)?;
        }
        for (&e, &mid) in GMSH_TET10_EDGES.iter().zip(&tags[4..]) {
            let (a, b) = TET_LOCAL_EDGES[e];
            let key = [v[a].min(v[b]), v[a].max(v[b])];
            coord(mid)?;
            let same_node = *edge_mid.entry(key).or_insert(mid) == mid;
            let same_edge = *mid_edge.entry(mid).or_insert(key) == key;
            if !same_node || !same_edge || index.contains_key(&mid) || key[0] == key[1] {
                return Err(MeshError::InvalidCurvedElement {
                    element: *element,
                    reason: format!(
                        "non-conforming mid-edge node {mid}: every edge needs exactly one \
                         mid-edge node, shared by all its elements and by no other edge"
                    ),
                });
            }
        }
        tet_corners.push(v);
    }

    let mesh = TetMesh {
        nodes,
        tets: tet_corners,
        physical_groups,
    };

    // Boundary triangles: on a mesh face, with that face's mid-edge nodes
    // (gmsh tri6 order: corners, then (0,1), (1,2), (2,0)).
    let faces = mesh.faces();
    let mut boundary_triangles = Vec::with_capacity(tris.len());
    let mut triangle_physical_tags = Vec::with_capacity(tris.len());
    for (phys, tags) in &tris {
        let v = [corner(tags[0])?, corner(tags[1])?, corner(tags[2])?];
        let mut key = v;
        key.sort_unstable();
        let on_mesh = faces.binary_search(&key).is_ok()
            && [(0, 1), (1, 2), (2, 0)]
                .iter()
                .zip(&tags[3..])
                .all(|(&(a, b), mid)| edge_mid.get(&[v[a].min(v[b]), v[a].max(v[b])]) == Some(mid));
        if !on_mesh {
            return Err(MeshError::Parse(format!(
                "boundary triangle with nodes {tags:?} does not match a tet face and its \
                 mid-edge nodes"
            )));
        }
        boundary_triangles.push(v);
        triangle_physical_tags.push(*phys);
    }

    let edges = mesh.edges();
    let edge_midpoints = edges
        .iter()
        .map(|e| coord(edge_mid[e]).copied())
        .collect::<Result<Vec<_>, _>>()?;
    let out = QuadraticTetMesh {
        corners: TaggedTetMesh {
            mesh,
            tet_physical_tags: tets.iter().map(|t| t.1).collect(),
            boundary_triangles,
            triangle_physical_tags,
        },
        edges,
        edge_midpoints,
    };
    out.validate(|t| tets[t].0)?;
    Ok(out)
}
