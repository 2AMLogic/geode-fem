#!/usr/bin/env python3
"""Regression tests for run_flow.py: output isolation and GDS provenance.

Both classes run the driver on the committed two_bars.gds fixture with stub
`geode` / `gmsh` executables, and differ in the converter and the layer map
they pass: `RunFlow` uses the real KLayout and the two_bars layer map (skipped
when `klayout` is not installed); `RunFlowWithStubTools` uses a stub KLayout
and the driver's default IHP layer map and stackup, so it needs no KLayout
(`cargo test -p geode-cli` runs it through `mesh_golden.rs`).
"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN_FLOW = HERE / "run_flow.py"
GDS = REPO / "crates/geode-cli/tests/fixtures/gds/two_bars.gds"
LAYERMAP = REPO / "crates/geode-cli/tests/fixtures/gds/two_bars.layermap"

KLAYOUT_STUB = """
import json, sys
a = sys.argv[1:]
if "-v" in a:
    print("KLayout stub")
    sys.exit(0)
out = [x[4:] for x in a if x.startswith("out=")][0]
json.dump({
    "schema_version": 1, "length_unit_m": 1e-6, "margin": 5.0,
    "mesh": {"size_max": 5.0, "size_conductor": 1.0},
    "description": "STUBCELL flattened from stub.gds by gds2geode-layout.py",
    "conductors": [{"name": "Metal1", "polygons": [
        {"name": "Metal1_0", "outer": [[0, 0], [10, 0], [10, 2], [0, 2]]}]}]},
    open(out, "w"))
"""
GEODE_STUB = """
import json, os, sys
a = sys.argv[1:]
def value(flag):
    return a[a.index(flag) + 1]
if a == ["--version"]:
    print("geode stub")
    sys.exit(0)
if a[0] == "mesh":
    open(value("--mesh-out"), "w").write("stub mesh\\n")
    json.dump({"schema_version": 1, "mesh": {"path": "inductor.msh", "length_unit_m": 1e-6}},
              open(value("--spec-out"), "w"))
    json.dump({"kind": "mesh", "status": "ok",
               "mesh": {"n_nodes": 7, "n_tets": 5, "n_triangles": 3, "sha256": "stub"}},
              open(value("-o"), "w"))
    sys.exit(0)
if a[0] == "check":
    if os.environ.get("STUB_CHECK_FAIL"):
        sys.exit(3)
    n = int(os.environ.get("STUB_DOF", "4242"))
    json.dump({"kind": "check", "status": "ok", "mesh": {"n_edges": n, "n_dofs": n}},
              open(value("-o"), "w"))
    sys.exit(0)
sys.exit(9)
"""
GMSH_STUB = """
print("0.0.0-stub")
"""


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FlowCase(unittest.TestCase):
    """The driver on two_bars.gds with stub `geode` / `gmsh`: invocation and output readers."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.out = self.tmp / "out"
        self.geode = self.stub("geode", GEODE_STUB)
        self.gmsh = self.stub("gmsh", GMSH_STUB)

    def stub(self, name, text):
        path = self.tmp / name
        path.write_text(f"#!/usr/bin/env python3\n{text}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def converter_args(self):
        """The arguments that select the converter and its layer map."""
        return ()

    def run_flow(self, *extra, cell, dof=None, sha256=None, env=None):
        """`run_flow.py` on two_bars.gds; `extra` follows the fixed arguments."""
        cmd = [sys.executable, str(RUN_FLOW), "--out", str(self.out), "--gds", str(GDS),
               "--sha256", sha256 or sha256_of(GDS), "--cell", cell, *self.converter_args(),
               "--geode", str(self.geode), "--gmsh", str(self.gmsh), *extra]
        stubs = {} if dof is None else {"STUB_DOF": str(dof)}
        return subprocess.run(cmd, capture_output=True, text=True,
                              env={**os.environ, **stubs, **(env or {})})

    def generated(self, name):
        """A file the flow writes under `--out`."""
        return self.out / name

    def summary(self):
        return json.loads(self.generated("summary.json").read_text())


@unittest.skipUnless(shutil.which("klayout"), "klayout not installed")
class RunFlow(FlowCase):
    def converter_args(self):
        return ("--layermap", str(LAYERMAP))

    def test_custom_gds_records_its_own_provenance(self):
        p = self.run_flow(cell=self.cell_name(), dof=7)
        self.assertEqual(p.returncode, 0, p.stderr)
        gds = self.summary()["gds"]
        self.assertEqual(gds["sha256"], sha256_of(GDS))
        self.assertEqual(gds["source"], str(GDS))
        self.assertNotIn("repo_chain", gds)
        self.assertNotIn("path", gds)

    def test_rerun_in_one_directory_does_not_reuse_old_outputs(self):
        cell = self.cell_name()
        self.assertEqual(self.run_flow(cell=cell).returncode, 0)
        self.assertEqual((self.out / "dof.txt").read_text().strip(), "4242")
        # A cell that is not in the GDS must fail, not pass on the old layout.
        p = self.run_flow(cell=cell + "Missing")
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(self.summary()["status"], "failed")
        self.assertFalse((self.out / "dof.txt").exists())
        self.assertFalse((self.out / "layout.json").exists())
        # A later failing check also leaves no previous DOF count.
        self.assertEqual(self.run_flow(cell=cell).returncode, 0)
        p = self.run_flow(cell=cell, dof=0)
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.out / "dof.txt").exists())

    def test_cell_name_must_match_exactly(self):
        cell = self.cell_name()
        self.assertEqual(self.run_flow(cell=cell, dof=5).returncode, 0)
        doc = json.loads((self.out / "layout.json").read_text())
        self.assertTrue(doc["description"].startswith(f"{cell} flattened from "))
        # A name that is a substring of the real cell name is refused.
        p = self.run_flow(cell=cell[:-1], dof=5)
        self.assertNotEqual(p.returncode, 0)

    def test_empty_cell_name_is_an_argument_error(self):
        p = self.run_flow(cell="", dof=5)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--cell requires a nonempty cell name", p.stderr)

    def test_unrelated_logs_survive_and_custom_description_works(self):
        cell = self.cell_name()
        self.assertEqual(self.run_flow(cell=cell, dof=9).returncode, 0)
        keep = self.out / "logs" / "manual" / "measurement.csv"
        keep.parent.mkdir(parents=True)
        keep.write_text("1,2\n")
        operator_log = self.out / "logs" / "operator.log"
        operator_log.write_text("measurement 42\n")
        # Conversion fails before the mesh and check steps can run.
        self.assertNotEqual(self.run_flow(cell=cell + "Missing", dof=9).returncode, 0)
        self.assertEqual(keep.read_text(), "1,2\n")
        self.assertEqual(operator_log.read_text(), "measurement 42\n")
        self.assertFalse((self.out / "logs" / "check.log").exists())
        self.assertFalse((self.out / "dof.txt").exists())
        # A layer map whose template sets its own description still converts.
        lm = json.loads(LAYERMAP.read_text())
        lm.setdefault("template", {})["description"] = "custom description"
        custom = self.tmp / "custom.layermap"
        custom.write_text(json.dumps(lm))
        p = self.run_flow("--layermap", str(custom), cell=cell, dof=9)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.summary()["status"], "ok")
        self.assertTrue(keep.exists())

    def cell_name(self):
        script = self.tmp / "cells.py"
        script.write_text(
            "import pya\nl = pya.Layout()\nl.read(%r)\nprint('CELL=' + l.top_cells()[0].name)\n" % str(GDS)
        )
        r = subprocess.run(["klayout", "-b", "-r", str(script)], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if line.startswith("CELL="):
                return line[5:]
        self.fail(f"no top cell: {r.stdout} {r.stderr}")


class RunFlowWithStubTools(FlowCase):
    """The driver's default IHP layer map and stackup, with every tool a stub."""

    def setUp(self):
        super().setUp()
        self.klayout = self.stub("klayout", KLAYOUT_STUB)

    def converter_args(self):
        return ("--klayout", str(self.klayout))

    def test_default_inputs_reach_the_tools_and_the_dof_is_recorded(self):
        p = self.run_flow(cell="STUBCELL")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.generated("dof.txt").read_text(), "4242\n")
        v = self.summary()
        self.assertEqual(v["status"], "ok")
        self.assertEqual(v["dof"], 4242)
        self.assertEqual(v["mesh"]["n_tets"], 5)
        self.assertEqual(v["gds"]["sha256"], sha256_of(GDS))
        self.assertEqual(v["gds"]["top_cell"], "STUBCELL")
        commands = self.generated("commands.txt").read_text()
        for needle in [
            "klayout -b -r",
            "gds2geode-layout.py",
            "cell=STUBCELL",
            "inductor_500pH.layermap",
            "geode mesh ",
            "--stackup",
            "sg13g2_becol.stackup.xml",
            "--analysis capacitance",
            "--mesh-out",
            "geode check ",
        ]:
            self.assertIn(needle, commands)

    def test_dof_is_whatever_the_check_report_says(self):
        p = self.run_flow(cell="STUBCELL", dof=7)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.generated("dof.txt").read_text(), "7\n")

    def test_failing_check_is_a_failed_run_without_a_dof_file(self):
        p = self.run_flow(cell="STUBCELL", env={"STUB_CHECK_FAIL": "1"})
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(self.generated("dof.txt").exists())
        v = self.summary()
        self.assertEqual(v["status"], "failed")
        self.assertIn("`check` exited 3", v["reason"])

    def test_gds_of_another_hash_is_refused_before_any_tool_runs(self):
        p = self.run_flow(cell="STUBCELL", sha256="0" * 64)
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(self.generated("dof.txt").exists())
        v = self.summary()
        self.assertEqual(v["status"], "failed")
        self.assertIn("expected", v["reason"])
        self.assertEqual(self.generated("commands.txt").read_text(), "")


if __name__ == "__main__":
    unittest.main()
