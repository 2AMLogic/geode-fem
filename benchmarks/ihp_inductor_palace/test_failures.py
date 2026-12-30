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
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import bench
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
            self.assertEqual(run.geode(work, "L0", 1, "./geode", 1, [40]), 1)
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
        wl, wq, verdict, _ = compare.gate(g, p)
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

    def report(self):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            compare.report()
        return text.getvalue()

    def test_another_mesh_or_order_cannot_pass_as_the_finest(self):
        for name in ("geode_p2", "palace_p2"):
            shutil.copytree(compare.RESULTS / "L0" / name, compare.RESULTS / "L2" / name, dirs_exist_ok=True)
        text = self.report()
        self.assertIn("Phase 2 tapeout gate: not evaluated", text)
        self.assertIn("f40.json: mesh hash is not L2's", text)
        self.assertIn("log does not show the L2 mesh", text)
        # Right mesh, wrong order.
        shutil.copytree(compare.RESULTS / "L0" / "geode_p1", compare.RESULTS / "L0" / "geode_p2", dirs_exist_ok=True)
        self.assertIn("element order 1, expected 2", compare.geode("L0", 2)[1][40])
        shutil.copytree(compare.RESULTS / "L0" / "palace_p1", compare.RESULTS / "L0" / "palace_p2", dirs_exist_ok=True)
        self.assertIn("order-2 solve", compare.palace("L0", 2)[1][40])

    def test_unconverged_refinement_leaves_the_tapeout_gate_open(self):
        frequencies = (1, 10, 20, 40)
        runs = {("palace", "L1", 2): {f: 1 + 10j for f in frequencies},
                ("palace", "L2", 2): {f: 1 + 11j for f in frequencies},
                ("geode", "L2", 2): {f: 1 + 11j for f in frequencies}}
        self.assertIn("not evaluated (Palace L moves 9.09%", compare.tapeout_gate(runs))

    def test_tapeout_checks_additional_common_refinement_points(self):
        frequencies = compare.palace("L0", 1)[0]
        fine = dict.fromkeys(frequencies, 1 + 10j)
        coarse = dict(fine)
        runs = {("palace", "L1", 2): coarse, ("palace", "L2", 2): fine, ("geode", "L2", 2): fine}
        coarse[60] = 0.1 + 10j  # diagnostic only
        self.assertEqual(compare.tapeout_gate(runs), "at L2 p=2: L pass, Q pass")
        coarse[30] = 0.8 + 10j  # 25% Q change at an extra through-40-GHz point
        self.assertEqual(compare.tapeout_gate(runs),
                         "not evaluated (Palace Q moves 25.00% from L1 to L2 p=2 at 30 GHz, over the 5% limit)")
        with contextlib.redirect_stdout(io.StringIO()) as table:
            compare.changes(runs, "palace")
        self.assertIn("| L1 p2 | L2 p2 | 0.00% | 40 | 25.00% | 30 | 14 |", table.getvalue())
        coarse[30] = compare.UNDEFINED
        self.assertEqual(compare.tapeout_gate(runs), "not evaluated (undefined Palace refinement from L1 to L2 p=2 at 30 GHz)")

    def test_partial_coverage_reports_every_measured_miss(self):
        palace = compare.palace("L0", 1)[0]
        geode = dict(palace)
        del geode[10]
        for f, factor in ((25, 10 / 9), (30, 1.25)):
            z = palace[f]
            geode[f] = complex(z.real / factor, z.imag)
        with mock.patch.object(compare, "geode", return_value=(geode, {})), \
             mock.patch.object(compare, "palace", return_value=(palace, {})), \
             mock.patch.object(compare, "LEVELS", ("L0",)):
            report = self.report()
        self.assertIn("Q not evaluated (13 of 14 grid points through 40 GHz, missing at 10 GHz)", report)
        self.assertIn("| L0 | 1 | Q | 25 | 11.1111% | 5% |", report)
        self.assertIn("| L0 | 1 | Q | 30 | 25% | 5% |", report)

    def test_successful_retry_replaces_the_sample_and_its_verdict(self):
        work = self.tmp / "work"
        (work / "L0").mkdir(parents=True)
        shutil.copy(compare.RESULTS / "L0" / "geode_p1.json", work / "L0")
        report = json.loads((compare.RESULTS / "L0" / "geode_p1" / "f40.json").read_text())
        report["results"][0]["s"][0][0][0] += 0.1
        (self.tmp / "retry.json").write_text(json.dumps(report))
        binary = self.tmp / "geode"
        binary.write_text(f'#!/bin/sh\ncp "{self.tmp}/retry.json" "$6"\n')
        binary.chmod(0o755)

        def execute(cmd, log, cwd):
            result = subprocess.run(cmd, cwd=cwd)
            log.write_text(f"exit={result.returncode}\n")
            return result.returncode

        with mock.patch.object(run, "timed", execute), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.geode(work, "L0", 1, str(binary), 1, [40]), 0)
        self.assertIn("MISS", self.verdict())

    def test_overlapping_retries_publish_one_attempt_at_a_time(self):
        first, retry = self.tmp / "first", self.tmp / "retry"
        for work in (first, retry):
            (work / "L0").mkdir(parents=True)
            shutil.copy(compare.RESULTS / "L0" / "geode_p1.json", work / "L0")
        sample = compare.RESULTS / "L0" / "geode_p1" / "f40.json"
        old_report = sample.read_text()
        first_started, finish_first, retry_waiting, retry_started = (threading.Event() for _ in range(4))
        flock = run.fcntl.flock

        def observe_lock(fd, operation):
            if first_started.is_set():
                with self.assertRaises(BlockingIOError):
                    flock(fd, operation | run.fcntl.LOCK_NB)
                retry_waiting.set()
            flock(fd, operation)

        def execute(cmd, log, cwd):
            if cwd == first / "L0":
                first_started.set()
                self.assertTrue(finish_first.wait(5))
                Path(cmd[-1]).write_text(old_report)
                log.write_text("attempt=first exit=0\n")
                return 0
            retry_started.set()
            log.write_text("attempt=retry exit=1\n")
            return 1

        with mock.patch.object(run.fcntl, "flock", observe_lock), mock.patch.object(run, "timed", execute), \
             contextlib.redirect_stdout(io.StringIO()), ThreadPoolExecutor(2) as pool:
            initial = pool.submit(run.geode, first, "L0", 1, "/bin/sh", 1, [40])
            try:
                self.assertTrue(first_started.wait(5))
                replacement = pool.submit(run.geode, retry, "L0", 1, "/bin/sh", 1, [40])
                self.assertTrue(retry_waiting.wait(5))
                self.assertFalse(retry_started.is_set())
            finally:
                finish_first.set()
            self.assertEqual(initial.result(timeout=5), 0)
            self.assertEqual(replacement.result(timeout=5), 1)
        self.assertEqual(sample.with_suffix(".log").read_text(), "attempt=retry exit=1\n")
        self.assertEqual(json.loads(sample.read_text()), {"status": "failed", "frequency_hz": 40e9, "exit": 1})
        self.assertIn("Q not evaluated (undefined at 40 GHz)", self.verdict())

    def test_conflicting_attempts_are_unevaluated(self):
        directory = compare.RESULTS / "L0" / "geode_p1"
        shutil.copy(directory / "f40.json", directory / "check-f40.json")
        data, bad = compare.geode("L0", 1)
        self.assertEqual(bad, {40: "conflicting attempts: check-f40.json, f40.json"})
        self.assertIn("Q not evaluated (undefined at 40 GHz)", self.verdict())
        (directory / "check-f40.json").unlink()
        (directory / "f40.json").write_text('{"status": "ok"')
        self.assertEqual(compare.geode("L0", 1)[1], {40: "f40.json: unreadable report"})

    def test_incomplete_palace_row_is_local(self):
        path = compare.RESULTS / "L0" / "palace_p1" / "port-S.csv"
        lines = path.read_text().splitlines()
        fields = lines[-1].split(",")
        for row in (fields[:-1], fields[:-1] + [""], fields[:-1] + ["inf"]):
            with self.subTest(last=row[-1]):
                path.write_text("\n".join(lines[:-1] + [",".join(row)]) + "\n")
                data, bad = compare.palace("L0", 1)
                self.assertEqual(bad, {60: "incomplete or invalid row in port-S.csv"})
                self.assertEqual(self.verdict(), "L pass, Q pass")
                self.assertIn("| palace | L0 | 1 | 60 | incomplete", self.report())

    def test_unfinished_palace_run_is_unavailable(self):
        (self.tmp / "results" / "L0" / "palace_p1" / "palace.log").write_text("started\n")
        data, bad = compare.palace("L0", 1)
        self.assertEqual(len(bad), len(data))
        with contextlib.redirect_stdout(io.StringIO()) as text:
            compare.report()
        self.assertIn("| palace | L0 | 1 | 40 | Palace run failed or did not finish |", text.getvalue())

    def test_a_missing_palace_log_is_an_unavailable_attempt(self):
        full = compare.full_grid()
        good = {f: 1 + 10j for f in full}
        runs = {(s, m, 2): dict(good) for s in ("geode", "palace") for m in ("L1", "L2")}
        self.assertEqual(compare.tapeout_gate(runs), "at L2 p=2: L pass, Q pass")
        directory = compare.RESULTS / "L3" / "palace_p2"
        directory.mkdir(parents=True)
        config = json.loads((compare.RESULTS / "L0" / "palace_p2.json").read_text())
        config["Solver"]["Driven"]["Samples"][0]["Freq"] = [40]
        (directory / "config.json").write_text(json.dumps(config))
        runs["palace", "L3", 2], bad = compare.palace("L3", 2)
        self.assertEqual(bad, {40: "Palace run has outputs but no palace.log"})
        self.assertIn("not evaluated", compare.tapeout_gate(runs))
        self.assertIn("| palace | L3 | 2 | 40 | Palace run has outputs but no palace.log |", self.report())
        # Port output alone: no config says what was requested.
        (directory / "config.json").unlink()
        (directory / "port-S.csv").write_text("")
        self.assertEqual(set(compare.palace("L3", 2)[1]), set(full))

    def test_new_run_logs_are_not_ignored_by_git(self):
        for name in ("L3/palace_p2/palace.log", "L2/geode_p2/f40.log"):
            path = HERE / "results" / name
            ignored = subprocess.run(["git", "check-ignore", "-q", "--no-index", str(path)], cwd=HERE)
            self.assertEqual(ignored.returncode, 1, name)

    def test_a_failed_finer_attempt_keeps_the_usable_comparison(self):
        def table():
            return self.report().split("### Finest usable sample")[1].split("###")[0]

        before = table()
        self.assertEqual(before.count("| L2 p1 |"), 4)
        directory = compare.RESULTS / "L2" / "geode_p2"
        directory.mkdir(parents=True)
        (directory / "f40.json").write_text('{"status": "failed", "frequency_hz": 40e9, "exit": 1}')
        self.assertEqual(table(), before)
        self.assertIn("| geode | L2 | 2 | 40 | f40.json: status 'failed', exit 1 |", self.report())
        self.assertIn("Phase 2 tapeout gate: at L2 p=2: L not evaluated (undefined at 40 GHz", self.report())
        # A partly successful finer run takes over only where it has a sample.
        runs = {("geode", "L2", 1): {10: 1 + 10j, 40: 1 + 10j},
                ("geode", "L2", 2): {10: 1 + 11j, 40: compare.UNDEFINED}}
        self.assertEqual(compare.finest_usable(runs, "geode"), {10: ("L2", 2), 40: ("L2", 1)})

    def test_overlapping_palace_runs_publish_one_attempt(self):
        first, retry = self.tmp / "first", self.tmp / "retry"
        archive = compare.RESULTS / "L0" / "palace_p1"
        csvs = {n: (archive / n).read_text() for n in ("port-S.csv", "port-V.csv", "port-I.csv")}
        log_text = (archive / "palace.log").read_text()
        without_40 = "".join(x for x in csvs["port-S.csv"].splitlines(True) if not x.lstrip().startswith("4.00000000e+01,"))
        self.assertNotEqual(without_40, csvs["port-S.csv"])
        for work in (first, retry):
            (work / "L0").mkdir(parents=True)
            shutil.copy(compare.RESULTS / "L0" / "palace_p1.json", work / "L0")
            (work / "L0" / "mesh22.msh").write_text("mesh")
        publishing, finish_first, retry_waiting = (threading.Event() for _ in range(3))
        flock, copy, sha = run.fcntl.flock, shutil.copy, "mesh_sha256="

        def observe_lock(fd, operation):
            if publishing.is_set() and not retry_waiting.is_set():
                with self.assertRaises(BlockingIOError):
                    flock(fd, operation | run.fcntl.LOCK_NB)
                retry_waiting.set()
            flock(fd, operation)

        def pause_first(src, dst):
            # The exit-1 run stops half way through publishing its outputs.
            if Path(src) == first / "L0" / "postpro_p1" / "port-V.csv":
                publishing.set()
                self.assertTrue(finish_first.wait(5))
            return copy(src, dst)

        def docker(cmd, **kwargs):
            if "cat" in cmd:
                return subprocess.CompletedProcess(cmd, 0, f"palace_commit={run.PALACE_COMMIT}\n")
            d = Path(cmd[cmd.index("-v") + 1].removesuffix(":/work"))
            failed = d == first / "L0"
            (d / "postpro_p1").mkdir()
            for name, text in csvs.items():
                (d / "postpro_p1" / name).write_text(text if failed or name != "port-S.csv" else without_40)
            kept = [x for x in log_text.splitlines(True) if not x.startswith(("exit=", sha))]
            kwargs["stdout"].write("".join(kept))
            kwargs["stdout"].flush()
            return subprocess.CompletedProcess(cmd, int(failed))

        with mock.patch.object(run.fcntl, "flock", observe_lock), mock.patch.object(run.shutil, "copy", pause_first), \
             mock.patch.object(run.subprocess, "run", docker), \
             mock.patch.object(run.hashlib, "sha256") as digest, \
             contextlib.redirect_stdout(io.StringIO()), ThreadPoolExecutor(2) as pool:
            digest.return_value.hexdigest.return_value = compare.mesh_info("L0")["mesh_sha256"]["mesh22.msh"]
            initial = pool.submit(run.palace, first, "L0", 1, 1, "1g", None)
            try:
                self.assertTrue(publishing.wait(5))
                self.assertEqual((archive / "palace.log").read_text(), "started\n")
                second = pool.submit(run.palace, retry, "L0", 1, 1, "1g", None)
                self.assertTrue(retry_waiting.wait(5))
            finally:
                finish_first.set()
            self.assertEqual((initial.result(5), second.result(5)), (1, 0))
        # The successful retry supplied both the log and the (absent) 40 GHz row.
        self.assertIn("\nexit=0 ", (archive / "palace.log").read_text())
        self.assertEqual((archive / "port-S.csv").read_text(), without_40)
        self.assertEqual(compare.palace("L0", 1)[1], {40: "no row in port-S.csv"})

    def test_the_finest_supported_level_is_not_skipped(self):
        full = json.loads((compare.RESULTS / "L1" / "geode_p1.json").read_text())["frequencies"]["values"]
        good = {f: 1 + 10j for f in full}
        finest = list(bench.LEVELS)[-1]
        runs = {(s, m, 2): dict(good) for s in ("geode", "palace") for m in ("L1", "L2", "L3", finest)}
        self.assertEqual(compare.tapeout_gate(runs), f"at {finest} p=2: L pass, Q pass")
        runs["geode", finest, 2][40] = 1.25 + 10j
        self.assertEqual(compare.tapeout_gate(runs), f"at {finest} p=2: L pass, Q MISS")
        # A failed attempt there, through the sample reader and the report.
        directory = compare.RESULTS / finest / "geode_p2"
        directory.mkdir(parents=True)
        (directory / "f40.json").write_text('{"status": "failed", "frequency_hz": 40e9, "exit": 137}')
        self.assertIn(f"| geode | {finest} | 2 | 40 | f40.json: status 'failed', exit 137 |", self.report())
        runs["geode", finest, 2] = compare.geode(finest, 2)[0]
        self.assertIn("not evaluated", compare.tapeout_gate(runs))

    def test_a_retry_cannot_publish_into_a_read(self):
        archive = compare.RESULTS / "L0" / "palace_p1"
        csvs = {n: (archive / n).read_text() for n in ("port-S.csv", "port-V.csv", "port-I.csv")}
        log_text = (archive / "palace.log").read_text()
        # The published attempt succeeded but has no 40 GHz row; the retry has it and fails.
        (archive / "port-S.csv").write_text(
            "".join(x for x in csvs["port-S.csv"].splitlines(True) if not x.lstrip().startswith("4.00000000e+01,")))
        work = self.tmp / "work"
        (work / "L0").mkdir(parents=True)
        shutil.copy(compare.RESULTS / "L0" / "palace_p1.json", work / "L0")
        (work / "L0" / "mesh22.msh").write_text("mesh")
        log_read, finish_read, writer_waiting = (threading.Event() for _ in range(3))
        flock, read_text = run.fcntl.flock, Path.read_text

        def pause_reader(path, *args, **kwargs):
            text = read_text(path, *args, **kwargs)
            if path == archive / "palace.log" and not log_read.is_set():
                log_read.set()
                self.assertTrue(finish_read.wait(5))
            return text

        def observe_lock(fd, operation):
            if operation == run.fcntl.LOCK_EX and log_read.is_set() and not writer_waiting.is_set():
                try:
                    flock(fd, operation | run.fcntl.LOCK_NB)
                except BlockingIOError:
                    writer_waiting.set()
            flock(fd, operation)

        def docker(cmd, **kwargs):
            if "cat" in cmd:
                return subprocess.CompletedProcess(cmd, 0, f"palace_commit={run.PALACE_COMMIT}\n")
            d = work / "L0" / "postpro_p1"
            d.mkdir()
            for name, text in csvs.items():
                (d / name).write_text(text)
            kwargs["stdout"].write("".join(x for x in log_text.splitlines(True) if not x.startswith("exit=")))
            kwargs["stdout"].flush()
            return subprocess.CompletedProcess(cmd, 1)

        with mock.patch.object(run.fcntl, "flock", observe_lock), mock.patch.object(Path, "read_text", pause_reader), \
             mock.patch.object(run.subprocess, "run", docker), \
             contextlib.redirect_stdout(io.StringIO()), ThreadPoolExecutor(2) as pool:
            reading = pool.submit(compare.palace, "L0", 1)
            try:
                self.assertTrue(log_read.wait(5))
                retry = pool.submit(run.palace, work, "L0", 1, 1, "1g", None)
                self.assertTrue(writer_waiting.wait(5))
            finally:
                finish_read.set()
            self.assertEqual(reading.result(5)[1], {40: "no row in port-S.csv"})
            self.assertEqual(retry.result(5), 1)
        self.assertEqual(compare.palace("L0", 1)[1][40], "Palace run failed or did not finish")

    def test_finer_run_must_hold_before_a_tapeout_pass(self):
        full = json.loads((compare.RESULTS / "L1" / "geode_p1.json").read_text())["frequencies"]["values"]
        good = {f: 1 + 10j for f in full}
        runs = {("palace", m, 2): dict(good) for m in ("L1", "L2", "L3")}
        runs["geode", "L2", 2] = dict(good)
        self.assertIn("not evaluated (no GEODE result at L3", compare.tapeout_gate(runs))
        runs["geode", "L3", 2] = dict(good)
        self.assertEqual(compare.tapeout_gate(runs), "at L3 p=2: L pass, Q pass")
        runs["geode", "L3", 2][40] = 1.25 * good[40].real + 1j * good[40].imag * 0.9375
        self.assertIn("at L3 p=2: L MISS, Q MISS", compare.tapeout_gate(runs))
        runs["geode", "L3", 2][40] = 1.25 + 10j
        self.assertEqual(compare.tapeout_gate(runs), "at L3 p=2: L pass, Q MISS")
        del runs["palace", "L3", 2]
        self.assertIn("incomplete Palace refinement from L2 to L3", compare.tapeout_gate(runs))


if __name__ == "__main__":
    unittest.main()
