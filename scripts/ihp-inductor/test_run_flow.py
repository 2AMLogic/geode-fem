#!/usr/bin/env python3
"""Regression tests for run_flow.py: output isolation and GDS provenance.

Uses real KLayout on the committed two_bars.gds fixture and stub `geode` /
`gmsh` executables; skipped when `klayout` is not installed.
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

GEODE_STUB = """#!/bin/sh
case "$1" in
  --version) echo "geode-stub 0" ;;
  mesh)
    while [ $# -gt 0 ]; do case "$1" in -o) rep="$2";; esac; shift; done
    echo '{"mesh": {"n_nodes": 1, "n_tets": 1, "n_triangles": 1, "sha256": "x"}}' > "$rep" ;;
  check)
    while [ $# -gt 0 ]; do case "$1" in -o) rep="$2";; esac; shift; done
    echo '{"status": "ok", "mesh": {"n_dofs": %(dof)s, "n_edges": %(dof)s}}' > "$rep" ;;
esac
"""
GMSH_STUB = '#!/bin/sh\necho "gmsh-stub 0"\n'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipUnless(shutil.which("klayout"), "klayout not installed")
class RunFlow(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.out = self.tmp / "out"
        self.gmsh = self.stub("gmsh", GMSH_STUB)

    def stub(self, name, text):
        path = self.tmp / name
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def run_flow(self, dof, *extra, cell="top"):
        geode = self.stub("geode", GEODE_STUB % {"dof": dof})
        cmd = [sys.executable, str(RUN_FLOW), "--out", str(self.out), "--gds", str(GDS),
               "--sha256", sha256(GDS), "--layermap", str(LAYERMAP), "--cell", cell,
               "--geode", str(geode), "--gmsh", str(self.gmsh), *extra]
        return subprocess.run(cmd, capture_output=True, text=True)

    def summary(self):
        return json.loads((self.out / "summary.json").read_text())

    def test_custom_gds_records_its_own_provenance(self):
        p = self.run_flow(7, cell=self.cell_name())
        self.assertEqual(p.returncode, 0, p.stderr)
        gds = self.summary()["gds"]
        self.assertEqual(gds["sha256"], sha256(GDS))
        self.assertEqual(gds["source"], str(GDS))
        self.assertNotIn("repo_chain", gds)
        self.assertNotIn("path", gds)

    def test_rerun_in_one_directory_does_not_reuse_old_outputs(self):
        cell = self.cell_name()
        self.assertEqual(self.run_flow(4242, cell=cell).returncode, 0)
        self.assertEqual((self.out / "dof.txt").read_text().strip(), "4242")
        # A cell that is not in the GDS must fail, not pass on the old layout.
        p = self.run_flow(4242, cell=cell + "Missing")
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(self.summary()["status"], "failed")
        self.assertFalse((self.out / "dof.txt").exists())
        self.assertFalse((self.out / "layout.json").exists())
        # A later failing check also leaves no previous DOF count.
        self.assertEqual(self.run_flow(4242, cell=cell).returncode, 0)
        p = self.run_flow(0, cell=cell)
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.out / "dof.txt").exists())

    def test_cell_name_must_match_exactly(self):
        cell = self.cell_name()
        self.assertEqual(self.run_flow(5, cell=cell).returncode, 0)
        doc = json.loads((self.out / "layout.json").read_text())
        self.assertTrue(doc["description"].startswith(f"{cell} flattened from "))
        # A name that is a substring of the real cell name is refused.
        p = self.run_flow(5, cell=cell[:-1])
        self.assertNotEqual(p.returncode, 0)

    def test_empty_cell_name_is_an_argument_error(self):
        p = self.run_flow(5, cell="")
        self.assertEqual(p.returncode, 2)
        self.assertIn("--cell requires a nonempty cell name", p.stderr)

    def test_unrelated_logs_survive_and_custom_description_works(self):
        cell = self.cell_name()
        self.assertEqual(self.run_flow(9, cell=cell).returncode, 0)
        keep = self.out / "logs" / "manual" / "measurement.csv"
        keep.parent.mkdir(parents=True)
        keep.write_text("1,2\n")
        operator_log = self.out / "logs" / "operator.log"
        operator_log.write_text("measurement 42\n")
        # Conversion fails before the mesh and check steps can run.
        self.assertNotEqual(self.run_flow(9, cell=cell + "Missing").returncode, 0)
        self.assertEqual(keep.read_text(), "1,2\n")
        self.assertEqual(operator_log.read_text(), "measurement 42\n")
        self.assertFalse((self.out / "logs" / "check.log").exists())
        self.assertFalse((self.out / "dof.txt").exists())
        # A layer map whose template sets its own description still converts.
        lm = json.loads(LAYERMAP.read_text())
        lm.setdefault("template", {})["description"] = "custom description"
        custom = self.tmp / "custom.layermap"
        custom.write_text(json.dumps(lm))
        p = self.run_flow(9, "--layermap", str(custom), cell=cell)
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


if __name__ == "__main__":
    unittest.main()
