//! The two-lumped-port waveguide box shared by the `geode` CLI integration
//! tests of the `adaptive_mesh` S-parameter goal (Epic #835 Phase 4, issue
//! #1897): the synthetic rectangular box of
//! [`extruded_rect_waveguide_mesh`] written as Gmsh MSH 4.1, with a lumped
//! port on each end face (`port_in` at the near end, `port_out` at the far
//! end) and PEC `walls`.
//!
//! Include with `#[path = "support/two_port_box.rs"] mod two_port_box;`,
//! alongside `#[path = "support/msh.rs"] mod msh;` — this module writes
//! the mesh through the including crate's `msh` module rather than loading
//! `support/msh.rs` a second time (`clippy::duplicate_mod`).
#![allow(dead_code)] // each test binary uses a different subset

use std::path::{Path, PathBuf};

use geode_core::driven::ports::extruded_rect_waveguide_mesh;
use serde_json::{Value, json};

use crate::msh::write_msh_volumes as write_msh;

/// Metres per mesh unit (the box is 2 cm × 1 cm × 1.2 cm).
pub const LENGTH_UNIT_M: f64 = 1e-2;

/// Write the `2 × 1 × 1.2` box (6 × 3 × 3 cells) to `box.msh` in `dir`.
pub fn write(dir: &Path) -> PathBuf {
    let g = extruded_rect_waveguide_mesh(6, 3, 3, 2.0, 1.0, 1.2);
    let text = write_msh(
        &g.mesh.nodes,
        &[(1, "air", &g.mesh.tets)],
        &[
            (11, "port_in", &g.port1_faces),
            (12, "port_out", &g.port2_faces),
            (13, "walls", &g.sidewall_faces),
        ],
    );
    let path = dir.join("box.msh");
    std::fs::write(&path, text).unwrap();
    path
}

/// A `driven` spec on the box: two 50 Ω lumped ports (`port_in` is index
/// 0, `port_out` index 1), solving `frequencies`, plus an optional
/// `adaptive_mesh` section.
pub fn spec(mesh: &Path, frequencies: Value, adaptive: Option<Value>) -> Value {
    let mut v = json!({
        "schema_version": 1,
        "mesh": {"path": mesh, "length_unit_m": LENGTH_UNIT_M},
        "boundary_conditions": {"pec": ["walls"]},
        "ports": [
            {"physical_group": "port_in", "e_hat": [0.0, 1.0, 0.0], "resistance_ohm": 50.0},
            {"physical_group": "port_out", "e_hat": [0.0, 1.0, 0.0], "resistance_ohm": 50.0},
        ],
        "frequencies": frequencies,
        "solver": {"mode": "direct"},
    });
    if let Some(a) = adaptive {
        v["adaptive_mesh"] = a;
    }
    v
}
