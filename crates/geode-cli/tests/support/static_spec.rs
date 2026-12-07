//! The full-wave sections every static analysis rejects before the mesh is
//! read (issue #1934): `ports`, `wave_ports`, a top-level `frequencies`,
//! `absorbing_regions` and an iterative `solver`. `capacitance`,
//! `inductance`, `conduction`, `eqs`, `thermal` and `self-heating` each
//! carry the same five-check block in their validator, so this is the one
//! rejection table they all share; the analysis-specific rows (boundary
//! conditions, materials, terminals, a second analysis section) stay in
//! the per-file tables.
//!
//! Include with `#[path = "support/static_spec.rs"] mod static_spec;`,
//! alongside `#[path = "support/cli.rs"] mod cli_support;` — each row runs
//! through the including crate's `cli_support::run_err_in` rather than
//! loading `support/cli.rs` a second time (`clippy::duplicate_mod`).
#![allow(dead_code)] // each test binary uses a different subset

use std::path::Path;

use serde_json::{Value, json};

use crate::cli_support::run_err_in;

/// Assert `geode <sub>` rejects `base` — a spec that is otherwise valid up
/// to the mesh read — with each of the five full-wave sections replacing
/// its top-level key: an `invalid_spec` whose message names the key (the
/// solver row names `"direct"`). No mesh is read, so `base` may point at a
/// path that does not exist.
pub fn assert_rejects_full_wave_sections(dir: &Path, sub: &str, base: &Value) {
    let with = |key: &str, val: Value| {
        let mut v = base.clone();
        v[key] = val;
        v
    };
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "ports",
            with(
                "ports",
                json!([{"physical_group": "p", "e_hat": [0, 0, 1], "resistance_ohm": 50}]),
            ),
            "`ports`",
        ),
        (
            "wave-ports",
            with("wave_ports", json!([{"physical_group": "w"}])),
            "`wave_ports`",
        ),
        (
            "frequencies",
            with("frequencies", json!({"unit": "ghz", "values": [1]})),
            "`frequencies`",
        ),
        (
            "upml",
            with(
                "absorbing_regions",
                json!([{"physical_group": "u", "thickness": 1, "sigma_0": 25}]),
            ),
            "`absorbing_regions`",
        ),
        (
            "iterative",
            with("solver", json!({"mode": "iterative"})),
            "direct",
        ),
    ];
    for (name, spec, needle) in cases {
        let (code, msg) = run_err_in(dir, sub, name, spec);
        assert_eq!(code, "invalid_spec", "{sub} {name}: {msg}");
        assert!(
            msg.contains(needle),
            "{sub} {name}: {msg:?} lacks {needle:?}"
        );
    }
}
