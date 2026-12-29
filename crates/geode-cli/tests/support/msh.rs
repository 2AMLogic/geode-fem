//! Gmsh MSH 4.1 ASCII writers for the `geode` CLI integration tests: a tet
//! mesh with named volume and surface physical groups (one entity each), and
//! a tagged 2-D `(r, z)` meridian triangle mesh for the axisymmetric
//! commands (dim-2 regions, dim-1 boundary curves; issues #1975 / #1977).
//! Include with `#[path = "support/msh.rs"] mod msh;`.
#![allow(dead_code)] // each test binary uses a different subset

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use geode_core::mesh::TetMesh;

/// Write a bar mesh with tagged end faces at x = 0 and x = length.
pub fn write_uniform_bar(dir: &Path, mesh: &TetMesh, length: f64) -> PathBuf {
    let face_at = |x: f64| -> Vec<[u32; 3]> {
        mesh.boundary_faces()
            .into_iter()
            .filter(|f| {
                f.iter()
                    .all(|&n| (mesh.nodes[n as usize][0] - x).abs() < 1e-12)
            })
            .collect()
    };
    let (left, right) = (face_at(0.0), face_at(length));
    assert!(!left.is_empty() && !right.is_empty());
    let text = write_msh_volumes(
        &mesh.nodes,
        &[(1, "bar", mesh.tets.as_slice())],
        &[
            (11, "left", left.as_slice()),
            (12, "right", right.as_slice()),
        ],
    );
    let path = dir.join("bar.msh");
    std::fs::write(&path, text).unwrap();
    path
}

/// Serialize `nodes` / `volumes` (tag, name, tets) / `surfaces` (tag, name,
/// triangles) as Gmsh MSH 4.1 ASCII (0-based node indices in, 1-based out).
pub fn write_msh_volumes(
    nodes: &[[f64; 3]],
    volumes: &[(i32, &str, &[[u32; 4]])],
    surfaces: &[(i32, &str, &[[u32; 3]])],
) -> String {
    let mut s = String::from("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n");
    let _ = writeln!(s, "{}", surfaces.len() + volumes.len());
    for (tag, name, _) in surfaces {
        let _ = writeln!(s, "2 {tag} \"{name}\"");
    }
    for (tag, name, _) in volumes {
        let _ = writeln!(s, "3 {tag} \"{name}\"");
    }
    s.push_str("$EndPhysicalNames\n");
    let _ = writeln!(s, "$Entities\n0 0 {} {}", surfaces.len(), volumes.len());
    for (i, (tag, _, _)) in surfaces.iter().enumerate() {
        let _ = writeln!(s, "{} 0 0 0 1 1 1 1 {tag} 0", i + 1);
    }
    let bound: Vec<String> = (1..=surfaces.len()).map(|i| i.to_string()).collect();
    for (i, (tag, _, _)) in volumes.iter().enumerate() {
        let _ = writeln!(
            s,
            "{} 0 0 0 1 1 1 1 {tag} {} {}",
            i + 1,
            surfaces.len(),
            bound.join(" ")
        );
    }
    s.push_str("$EndEntities\n");
    let n = nodes.len();
    let _ = writeln!(s, "$Nodes\n1 {n} 1 {n}\n3 1 0 {n}");
    for i in 1..=n {
        let _ = writeln!(s, "{i}");
    }
    for p in nodes {
        let _ = writeln!(s, "{:.17e} {:.17e} {:.17e}", p[0], p[1], p[2]);
    }
    let n_tris: usize = surfaces.iter().map(|(_, _, t)| t.len()).sum();
    let n_el = n_tris + volumes.iter().map(|(_, _, t)| t.len()).sum::<usize>();
    let _ = writeln!(
        s,
        "$EndNodes\n$Elements\n{} {n_el} 1 {n_el}",
        surfaces.len() + volumes.len()
    );
    let mut id = 1;
    for (i, (_, _, tris)) in surfaces.iter().enumerate() {
        let _ = writeln!(s, "2 {} 2 {}", i + 1, tris.len());
        for t in *tris {
            let _ = writeln!(s, "{id} {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
            id += 1;
        }
    }
    for (i, (_, _, tets)) in volumes.iter().enumerate() {
        let _ = writeln!(s, "3 {} 4 {}", i + 1, tets.len());
        for t in *tets {
            let _ = writeln!(
                s,
                "{id} {} {} {} {}",
                t[0] + 1,
                t[1] + 1,
                t[2] + 1,
                t[3] + 1
            );
            id += 1;
        }
    }
    s.push_str("$EndElements\n");
    s
}

/// Serialize a tagged 2-D `(r, z)` meridian triangle mesh (dim-2 regions,
/// dim-1 boundary curves) as Gmsh MSH 4.1 ASCII (`z_gmsh = 0`).
pub fn write_meridian_msh(
    nodes: &[[f64; 2]],
    regions: &[(i32, &str, &[[u32; 3]])],
    curves: &[(i32, &str, &[[u32; 2]])],
) -> String {
    use std::fmt::Write as _;
    let mut s = String::from("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n");
    let _ = writeln!(s, "{}", curves.len() + regions.len());
    for (tag, name, _) in curves {
        let _ = writeln!(s, "1 {tag} \"{name}\"");
    }
    for (tag, name, _) in regions {
        let _ = writeln!(s, "2 {tag} \"{name}\"");
    }
    s.push_str("$EndPhysicalNames\n");
    let _ = writeln!(s, "$Entities\n0 {} {} 0", curves.len(), regions.len());
    for (i, (tag, _, _)) in curves.iter().enumerate() {
        let _ = writeln!(s, "{} 0 0 0 1 1 0 1 {tag} 0", i + 1);
    }
    for (i, (tag, _, _)) in regions.iter().enumerate() {
        let _ = writeln!(s, "{} 0 0 0 1 1 0 1 {tag} 0", i + 1);
    }
    s.push_str("$EndEntities\n");
    let n = nodes.len();
    let _ = writeln!(s, "$Nodes\n1 {n} 1 {n}\n2 1 0 {n}");
    for i in 1..=n {
        let _ = writeln!(s, "{i}");
    }
    for p in nodes {
        let _ = writeln!(s, "{:.17e} {:.17e} 0.0", p[0], p[1]);
    }
    let n_lines: usize = curves.iter().map(|(_, _, l)| l.len()).sum();
    let n_tris: usize = regions.iter().map(|(_, _, t)| t.len()).sum();
    let n_el = n_lines + n_tris;
    let _ = writeln!(
        s,
        "$EndNodes\n$Elements\n{} {n_el} 1 {n_el}",
        curves.len() + regions.len()
    );
    let mut id = 1;
    for (i, (_, _, lines)) in curves.iter().enumerate() {
        let _ = writeln!(s, "1 {} 1 {}", i + 1, lines.len());
        for l in *lines {
            let _ = writeln!(s, "{id} {} {}", l[0] + 1, l[1] + 1);
            id += 1;
        }
    }
    for (i, (_, _, tris)) in regions.iter().enumerate() {
        let _ = writeln!(s, "2 {} 2 {}", i + 1, tris.len());
        for t in *tris {
            let _ = writeln!(s, "{id} {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
            id += 1;
        }
    }
    s.push_str("$EndElements\n");
    s
}

/// Structured meridian mesh of a two-shell coaxial annulus `[a, m] ∪ [m, b]`
/// of axial length `len` (`z ∈ [0, len]`), with `nr_inner` + `nr_outer`
/// radial divisions and `nz` axial divisions. Tagged regions:
/// `dielectric_inner` (dim 2, tag 10), `dielectric_outer` (dim 2, tag 11).
/// Tagged boundary lines: `inner` at `r = a` (tag 1), `shield` at `r = m`
/// (tag 2), `outer` at `r = b` (tag 3), `bottom` at `z = 0` (tag 4).
pub fn coaxial_meridian_msh(
    a: f64,
    m: f64,
    b: f64,
    len: f64,
    nr_inner: usize,
    nr_outer: usize,
    nz: usize,
) -> String {
    let nr = nr_inner + nr_outer;
    let mut rs = Vec::with_capacity(nr + 1);
    for i in 0..=nr_inner {
        rs.push(a + (m - a) * i as f64 / nr_inner as f64);
    }
    for i in 1..=nr_outer {
        rs.push(m + (b - m) * i as f64 / nr_outer as f64);
    }
    let mut nodes = Vec::with_capacity((nr + 1) * (nz + 1));
    for j in 0..=nz {
        let z = len * j as f64 / nz as f64;
        for &r in &rs {
            nodes.push([r, z]);
        }
    }
    let id = |i: usize, j: usize| (j * (nr + 1) + i) as u32;
    let mut inner_tris = Vec::with_capacity(2 * nr_inner * nz);
    let mut outer_tris = Vec::with_capacity(2 * nr_outer * nz);
    for j in 0..nz {
        for i in 0..nr {
            let t0 = [id(i, j), id(i + 1, j), id(i + 1, j + 1)];
            let t1 = [id(i, j), id(i + 1, j + 1), id(i, j + 1)];
            if i < nr_inner {
                inner_tris.push(t0);
                inner_tris.push(t1);
            } else {
                outer_tris.push(t0);
                outer_tris.push(t1);
            }
        }
    }
    let col_lines =
        |col: usize| -> Vec<[u32; 2]> { (0..nz).map(|j| [id(col, j), id(col, j + 1)]).collect() };
    let inner_lines = col_lines(0);
    let shield_lines = col_lines(nr_inner);
    let outer_lines = col_lines(nr);
    let bottom_lines: Vec<[u32; 2]> = (0..nr).map(|i| [id(i, 0), id(i + 1, 0)]).collect();
    write_meridian_msh(
        &nodes,
        &[
            (10, "dielectric_inner", &inner_tris),
            (11, "dielectric_outer", &outer_tris),
        ],
        &[
            (1, "inner", &inner_lines),
            (2, "shield", &shield_lines),
            (3, "outer", &outer_lines),
            (4, "bottom", &bottom_lines),
        ],
    )
}
