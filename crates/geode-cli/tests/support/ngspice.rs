//! ngspice batch runner shared by the `geode` CLI integration tests that
//! run an optional independent AC check of an exported SPICE subcircuit
//! (issue #2041): `spice_golden` (capacitance) and
//! `inductance_spice_golden`. Each suite keeps its own circuit and
//! comparison; this module owns the executable discovery, the batch
//! invocation and the scalar readback.
//!
//! ngspice is **not** a CI dependency: the binary is `GEODE_NGSPICE` if
//! set, else `ngspice` on `PATH`, and when it is not runnable the probe
//! prints a loud `SKIPPED` line on stderr and returns `None` (not a
//! silent pass, not a failure).
//!
//! Include with `#[path = "support/ngspice.rs"] mod ngspice;`.
#![allow(dead_code)] // each test binary uses a different subset

use std::path::Path;
use std::process::Command;

/// Probe once per check: `Some(bin)` when ngspice (`GEODE_NGSPICE`, else
/// `ngspice` on `PATH`) spawns, else the loud `SKIPPED` line for `what` on
/// stderr and `None`.
pub fn available(what: &str) -> Option<String> {
    let bin = std::env::var("GEODE_NGSPICE").unwrap_or_else(|_| "ngspice".into());
    if Command::new(&bin).arg("--version").output().is_err() {
        eprintln!(
            "SKIPPED ngspice check ({what}): `{bin}` is not runnable (set GEODE_NGSPICE or put \
             ngspice on PATH to enable; not a CI dependency)"
        );
        return None;
    }
    Some(bin)
}

/// Write `deck` to `tb_<k>.cir` in `dir`, run `bin -b` on it, assert a
/// zero exit status (panicking with stdout and stderr otherwise) and
/// return stdout.
pub fn run_deck(bin: &str, dir: &Path, k: usize, deck: &str) -> String {
    let path = dir.join(format!("tb_{k}.cir"));
    std::fs::write(&path, deck).unwrap();
    let o = Command::new(bin)
        .arg("-b")
        .arg(&path)
        .output()
        .expect("run ngspice");
    let stdout = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(
        o.status.success(),
        "ngspice failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    stdout
}

/// The value of the exactly named scalar `name` in a `print` block of
/// `stdout` (its `<name> = <value>` line), panicking with the output when
/// it is absent or not a number.
pub fn scalar(stdout: &str, name: &str) -> f64 {
    let key = format!("{name} = ");
    stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix(&key))
        .unwrap_or_else(|| panic!("no `{key}` in ngspice output:\n{stdout}"))
        .trim()
        .parse()
        .unwrap()
}
