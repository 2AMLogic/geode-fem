//! Resolve thermoelastic inputs and check stability before either heat solve.

use std::collections::BTreeMap;

use faer::Mat;
use geode_core::assembly::current_path::edge_node_components;
use geode_core::assembly::electrostatic::face_to_tet_map;
use geode_core::assembly::thermoelastic::{DisplacementConstraint, ThermoelasticMaterial};
use geode_core::mesh::{TET_LOCAL_FACES, TetMesh};

use super::{CliError, GroupTags, HeatRegion, Surface, invalid};
use crate::spec::StressSpec;

#[derive(Debug, Clone)]
pub struct StressTarget {
    pub materials: Vec<ThermoelasticMaterial>,
    pub constraints: Vec<DisplacementConstraint>,
    pub t_ref_k: f64,
    pub region_index: Vec<usize>,
}

pub(super) fn resolve(
    spec: Option<&StressSpec>,
    regions: &[HeatRegion],
    region_index: &[usize],
    tags: &GroupTags,
    mesh: &TetMesh,
    surface: &dyn Fn(&str, i32, &str) -> Result<Surface, CliError>,
) -> Result<Option<StressTarget>, CliError> {
    let Some(spec) = spec else {
        return Ok(None);
    };
    if !spec.t_ref_k.is_finite() || spec.t_ref_k < 0.0 {
        return Err(invalid("stress.t_ref_k must be finite and nonnegative"));
    }
    let mut by_name = BTreeMap::new();
    for r in &spec.regions {
        let name = r.physical_group.as_str();
        if !(r.youngs_modulus_pa.is_finite()
            && r.youngs_modulus_pa > 0.0
            && r.poisson_ratio > -1.0
            && r.poisson_ratio < 0.5
            && r.alpha_per_k.is_finite())
        {
            return Err(invalid(format!(
                "stress.regions[{name}] requires finite youngs_modulus_pa > 0, -1 < poisson_ratio < 0.5 and finite alpha_per_k"
            )));
        }
        let material = ThermoelasticMaterial {
            youngs_modulus: r.youngs_modulus_pa,
            poisson_ratio: r.poisson_ratio,
            alpha: r.alpha_per_k,
        };
        if by_name.insert(name, material).is_some() {
            return Err(invalid(format!("duplicate stress region `{name}`")));
        }
    }
    let mut materials = Vec::new();
    for r in regions {
        if r.n_tets == 0 {
            return Err(invalid(format!(
                "stress region `{}` has no tetrahedra",
                r.name
            )));
        }
        materials.push(by_name.remove(r.name.as_str()).ok_or_else(|| {
            invalid(format!(
                "stress.regions missing elastic constants for `{}`",
                r.name
            ))
        })?);
    }
    if let Some(name) = by_name.keys().next() {
        return Err(invalid(format!("unknown stress region `{name}`")));
    }

    let mut constraints = Vec::new();
    let mut fixed = vec![[None; 3]; mesh.n_nodes()];
    for (c, &tag) in spec.constraints.iter().zip(&tags.stress_surfaces) {
        if !c.value_m.is_finite() || !c.components.contains(&true) {
            return Err(invalid(format!(
                "stress constraint on `{}` needs finite value_m and at least one fixed component",
                c.surface
            )));
        }
        let s = surface(&c.surface, tag, "stress constraint")?;
        let mut nodes: Vec<_> = s.triangles.into_iter().flatten().collect();
        nodes.sort_unstable();
        nodes.dedup();
        for &node in &nodes {
            for (axis, selected) in c.components.iter().enumerate() {
                if *selected
                    && fixed[node as usize][axis]
                        .replace(c.value_m)
                        .is_some_and(|v| v != c.value_m)
                {
                    return Err(invalid(format!(
                        "conflicting stress constraints on `{}` at node {node}, component {}",
                        c.surface,
                        ["x", "y", "z"][axis]
                    )));
                }
            }
        }
        constraints.push(DisplacementConstraint {
            nodes,
            components: c.components,
            value: c.value_m,
        });
    }
    check_rigid_modes(mesh, &fixed)?;
    Ok(Some(StressTarget {
        materials: region_index.iter().map(|&i| materials[i]).collect(),
        constraints,
        t_ref_k: spec.t_ref_k,
        region_index: region_index.to_vec(),
    }))
}

// Two rigid motions agreeing on a triangle coincide. Across an edge or a
// vertex they need only agree at the shared nodes, so keep separate sets
// of six unknowns and add explicit continuity equations there.
fn check_rigid_modes(mesh: &TetMesh, fixed: &[[Option<f64>; 3]]) -> Result<(), CliError> {
    let owner = face_to_tet_map(mesh, None);
    let pairs = mesh.tets.iter().enumerate().flat_map(|(i, tet)| {
        let owner = &owner;
        TET_LOCAL_FACES.map(|face| {
            let mut key = face.map(|j| tet[j]);
            key.sort_unstable();
            [i as u32, owner[&key] as u32]
        })
    });
    let bodies = edge_node_components(mesh.n_tets(), pairs);
    drop(owner);
    let mut body_nodes = vec![Vec::new(); bodies.count];
    for (tet, label) in mesh.tets.iter().zip(bodies.label) {
        body_nodes[label.expect("each tet has faces") as usize].extend_from_slice(tet);
    }
    let mut constraints = vec![Vec::new(); bodies.count];
    let mut first = vec![None; mesh.n_nodes()];
    for (body, nodes) in body_nodes.iter_mut().enumerate() {
        nodes.sort_unstable();
        nodes.dedup();
        // Centre and scale each body independently in mesh units.
        let origin = mesh.nodes[nodes[0] as usize];
        let offset =
            |n: u32| -> [f64; 3] { std::array::from_fn(|i| mesh.nodes[n as usize][i] - origin[i]) };
        let scale = nodes
            .iter()
            .flat_map(|&n| offset(n))
            .map(f64::abs)
            .fold(0.0, f64::max);
        if scale == 0.0 || !scale.is_finite() {
            return Err(invalid("invalid extent of stress body"));
        }
        for &n in nodes.iter() {
            let node = n as usize;
            let motion = MotionAtNode {
                body,
                position: offset(n).map(|v| v / scale),
            };
            for (axis, prescribed) in fixed[node].iter().enumerate() {
                let other = if prescribed.is_some() {
                    None
                } else if let Some(first_motion) = first[node] {
                    Some(first_motion)
                } else {
                    continue;
                };
                constraints[body].push(RigidConstraint {
                    axis,
                    motion,
                    other,
                });
            }
            first[node].get_or_insert(motion);
        }
    }

    // Only continuity equations couple bodies. Analyze independent sets
    // separately so the matrix for a single body always has six columns.
    let ties = constraints.iter().flatten().filter_map(|row| {
        row.other
            .map(|other| [row.motion.body as u32, other.body as u32])
    });
    let groups = edge_node_components(
        bodies.count,
        (0..bodies.count as u32).map(|b| [b, b]).chain(ties),
    );
    let mut members = vec![Vec::new(); groups.count];
    for (body, group) in groups.label.into_iter().enumerate() {
        members[group.expect("each body belongs to a group") as usize].push(body);
    }
    let mut offsets = vec![0; bodies.count];
    for group in members {
        let first_body = group[0] + 1;
        let free_motion = |motion| {
            invalid(format!(
                "stress constraints leave a free rigid motion ({motion} on or coupled to body {first_body}); add displacement constraints"
            ))
        };
        let rows = || group.iter().flat_map(|&body| &constraints[body]);
        let mut fixed_axes = [false; 3];
        for row in rows().filter(|row| row.other.is_none()) {
            fixed_axes[row.axis] = true;
        }
        if let Some(axis) = fixed_axes.iter().position(|&fixed| !fixed) {
            return Err(free_motion(
                [
                    "translation along x",
                    "translation along y",
                    "translation along z",
                ][axis],
            ));
        }

        let n_rows = rows().count();
        let n_cols = 6 * group.len();
        if n_rows < n_cols {
            return Err(free_motion("rotation"));
        }
        for (local, &body) in group.iter().enumerate() {
            offsets[body] = 6 * local;
        }
        let mut matrix = Mat::<f64>::zeros(n_rows, n_cols);
        for (i, row) in rows().enumerate() {
            row.motion
                .fill(&mut matrix, i, offsets[row.motion.body], row.axis, 1.);
            if let Some(other) = row.other {
                other.fill(&mut matrix, i, offsets[other.body], row.axis, -1.);
            }
        }

        // Test numerical rank relative to the largest singular value. This
        // avoids normalizing by a small elimination pivot on a skew hinge.
        let singular = matrix.singular_values().map_err(|e| {
            invalid(format!(
                "could not check rigid motions on body {first_body}: {e:?}"
            ))
        })?;
        let largest = singular[0];
        let smallest = singular[n_cols - 1];
        if !largest.is_finite() || !smallest.is_finite() {
            return Err(invalid(format!(
                "non-finite singular values while checking rigid motions on body {first_body}"
            )));
        }
        if smallest <= 1e-12 * largest {
            return Err(free_motion("rotation"));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct MotionAtNode {
    body: usize,
    position: [f64; 3],
}

impl MotionAtNode {
    fn fill(self, matrix: &mut Mat<f64>, row: usize, col: usize, axis: usize, sign: f64) {
        // One row of translation + rotation cross position.
        let [x, y, z] = self.position;
        let spin = [[0., z, -y], [-z, 0., x], [y, -x, 0.]][axis];
        matrix[(row, col + axis)] = sign;
        for (i, value) in spin.into_iter().enumerate() {
            matrix[(row, col + 3 + i)] = sign * value;
        }
    }
}

#[derive(Clone, Copy)]
struct RigidConstraint {
    axis: usize,
    motion: MotionAtNode,
    other: Option<MotionAtNode>,
}
