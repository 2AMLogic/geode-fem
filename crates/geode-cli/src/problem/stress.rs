//! Resolve thermoelastic inputs and check stability before either heat solve.

use std::collections::BTreeMap;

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
    let mut nodes = vec![Vec::new(); bodies.count];
    for (tet, label) in mesh.tets.iter().zip(bodies.label) {
        nodes[label.expect("each tet has faces") as usize].extend_from_slice(tet);
    }
    let mut pivots = vec![None; 6 * bodies.count];
    let mut first = vec![None; mesh.n_nodes()];
    for (body, group) in nodes.iter_mut().enumerate() {
        group.sort_unstable();
        group.dedup();
        // Centre and scale each body independently in mesh units.
        let origin = mesh.nodes[group[0] as usize];
        let offset =
            |n: u32| -> [f64; 3] { std::array::from_fn(|i| mesh.nodes[n as usize][i] - origin[i]) };
        let scale = group
            .iter()
            .flat_map(|&n| offset(n))
            .map(f64::abs)
            .fold(0.0, f64::max);
        if scale == 0.0 || !scale.is_finite() {
            return Err(invalid("invalid extent of stress body"));
        }
        for &n in group.iter() {
            let node = n as usize;
            let position = offset(n).map(|v| v / scale);
            for (axis, prescribed) in fixed[node].iter().enumerate() {
                let mut row = Row::new();
                if prescribed.is_none() {
                    let Some((other, other_position)) = first[node] else {
                        continue;
                    };
                    add_motion(&mut row, other, axis, other_position, -1.);
                }
                add_motion(&mut row, body, axis, position, 1.);
                insert_row(row, &mut pivots);
            }
            first[node].get_or_insert((body, position));
        }
    }
    if let Some(col) = pivots.iter().position(Option::is_none) {
        let motion = [
            "translation along x",
            "translation along y",
            "translation along z",
            "rotation about x",
            "rotation about y",
            "rotation about z",
        ][col % 6];
        return Err(invalid(format!(
            "stress constraints leave a free rigid motion ({motion} component on body {}); add displacement constraints",
            col / 6 + 1
        )));
    }
    Ok(())
}

type Row = BTreeMap<usize, f64>;

fn add_motion(row: &mut Row, body: usize, axis: usize, [x, y, z]: [f64; 3], sign: f64) {
    // One row of translation + rotation cross position.
    let spin = [[0., z, -y], [-z, 0., x], [y, -x, 0.]][axis];
    row.insert(6 * body + axis, sign);
    for (i, v) in spin.into_iter().enumerate() {
        row.insert(6 * body + 3 + i, sign * v);
    }
}

// Incremental elimination stores only independent rows. Columns are
// ordered with translations first so a missing rotation pivot identifies
// a spin even when its axis does not pass through the local origin.
fn insert_row(mut row: Row, pivots: &mut [Option<Row>]) {
    while let Some((col, value)) = row.pop_first() {
        if value.abs() <= 1e-12 {
            continue;
        }
        if let Some(pivot) = &pivots[col] {
            for (&j, &v) in pivot {
                *row.entry(j).or_default() -= value * v;
            }
        } else {
            for v in row.values_mut() {
                *v /= value;
            }
            pivots[col] = Some(row);
            break;
        }
    }
}
