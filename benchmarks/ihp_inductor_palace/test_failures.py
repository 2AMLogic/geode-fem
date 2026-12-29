#!/usr/bin/env python3
"""Failed and undefined samples must never reach a verdict (standard library only).

    python3 benchmarks/ihp_inductor_palace/test_failures.py
"""
import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import compare
import run

HERE = Path(__file__).resolve().parent


class Failures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        shutil.copytree(HERE / "results", self.tmp / "results")
        for module, name, value in ((compare, "RESULTS", self.tmp / "results"), (run, "HERE", self.tmp)):
            patch = mock.patch.object(module, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def verdict(self):
        return compare.gate(compare.geode("L0", 1)[0], compare.palace("L0", 1)[0])[2]

    def test_failed_retry_replaces_the_old_sample(self):
        self.assertEqual(self.verdict(), "L pass, Q pass")
        work = self.tmp / "work"
        (work / "L0").mkdir(parents=True)
        shutil.copy(self.tmp / "results" / "L0" / "geode_p1.json", work / "L0")
        binary = self.tmp / "geode"
        binary.write_text("#!/bin/sh\nexit 1\n")
        binary.chmod(0o755)
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)
        # Exercise the executable and working directory without requiring GNU time.
        def execute(cmd, log, cwd):
            result = subprocess.run(cmd, cwd=cwd)
            log.write_text(f"exit={result.returncode}\n")
            return result.returncode

        with mock.patch.object(run, "timed", execute), contextlib.redirect_stdout(io.StringIO()):
            # A caller-relative path, although the solve runs in the mesh directory.
            self.assertEqual(run.geode(work, "L0", 1, "./geode", 1, [40], ""), 1)
        data, bad = compare.geode("L0", 1)
        self.assertEqual(list(bad), [40.0])
        self.assertIn("exit 1", bad[40.0])
        self.assertTrue(math.isnan(data[40.0].real))
        self.assertIn("L not evaluated (undefined at 40 GHz)", self.verdict())

    def test_undefined_samples_keep_the_rest(self):
        singular = compare.differential({(0, 0): 1, (0, 1): 0, (1, 0): 0, (1, 1): 1})
        self.assertTrue(all(map(math.isnan, compare.lq(10, singular))))
        inductance, q = compare.lq(10, 10j)
        self.assertTrue(math.isfinite(inductance) and math.isnan(q))
        g, p = compare.geode("L0", 1)[0], compare.palace("L0", 1)[0]
        g[10.0] = complex(0, p[10.0].imag)
        wl, wq, verdict = compare.gate(g, p)
        self.assertEqual(verdict, "L pass, Q not evaluated (undefined at 10 GHz)")
        self.assertTrue(wl and wq)

    def test_missing_refinement_logs_cannot_promote_l0(self):
        for level in ("L1", "L2"):
            (compare.RESULTS / level / "palace_p2" / "palace.log").unlink()
            with contextlib.redirect_stdout(io.StringIO()) as text:
                compare.report()
            self.assertIn("Phase 2 tapeout gate: not evaluated", text.getvalue())
            self.assertIn("L pass, Q pass", text.getvalue())

    def test_second_excitation_failure_above_gate(self):
        log = compare.RESULTS / "L0" / "palace_p1" / "palace.log"
        before, outcome, after = log.read_text().rpartition("GMRES solver converged")
        self.assertTrue(outcome)
        log.write_text(before + "GMRES solver did NOT converge" + after)
        data, bad = compare.palace("L0", 1)
        self.assertEqual(bad, {60: "GMRES did not converge for excitation 2"})
        self.assertTrue(math.isnan(data[60].real))
        self.assertEqual(self.verdict(), "L pass, Q pass")

    def test_invalid_geode_coefficient_is_local(self):
        path = compare.RESULTS / "L0" / "geode_p1" / "f40.json"
        report = json.loads(path.read_text())
        for value in (None, math.nan, math.inf):
            with self.subTest(value=value):
                report["results"][0]["s"][0][0][0] = value
                path.write_text(json.dumps(report))
                with contextlib.redirect_stdout(io.StringIO()) as text:
                    compare.report()
                self.assertIn("| geode | L0 | 1 | 40 | f40.json: non-finite S coefficient", text.getvalue())
                self.assertIn("Q not evaluated (undefined at 40 GHz)", text.getvalue())
                self.assertTrue(math.isfinite(compare.geode("L0", 1)[0][20].real))

    def test_unfinished_palace_run_is_unavailable(self):
        (self.tmp / "results" / "L0" / "palace_p1" / "palace.log").write_text("started\n")
        data, bad = compare.palace("L0", 1)
        self.assertEqual(len(bad), len(data))
        with contextlib.redirect_stdout(io.StringIO()) as text:
            compare.report()
        self.assertIn("| palace | L0 | 1 | 40 | Palace run failed or did not finish |", text.getvalue())


if __name__ == "__main__":
    unittest.main()
