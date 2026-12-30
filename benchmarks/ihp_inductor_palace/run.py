#!/usr/bin/env python3
"""Run the IHP inductor GEODE / Palace benchmark (issue #2096).

    run.py --work DIR mesh L1 L2 L3
    run.py --work DIR palace L1 --order 1 [--ranks 4]
    run.py --work DIR geode  L1 --order 1 --geode PATH [--procs 4] [--freqs 40]

DIR holds the downloaded GDS, the Gmsh SDK and the meshes (none committed).
Raw solver outputs are copied to `results/<level>/` beside this script.
`geode` splits the frequency grid over `--procs` single-threaded processes
and writes one report per frequency, replacing any earlier attempt.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts" / "ihp-inductor"))
import run_flow  # noqa: E402  (pinned GDS / Gmsh identities)
from bench import LEVELS, publication_lock  # noqa: E402

PALACE_IMAGE = "palace:cpu"
PALACE_COMMIT = "fba6a5b9d17ef09db2907e9c4c6f92d123d131c0"


def fetch(url, dest, sha256):
    if not dest.is_file():
        urllib.request.urlretrieve(url, dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != sha256:
        raise SystemExit(f"{dest} hashes to {digest}, expected {sha256}")
    return dest


def mesh(work, levels):
    gds = fetch(run_flow.GDS_URL, work / "inductor.gds", run_flow.GDS_SHA256)
    tgz = fetch(run_flow.GMSH_SDK_URL, work / "gmsh-sdk.tgz", run_flow.GMSH_SDK_SHA256)
    sdk = work / "gmsh-4.15.2-nox-Linux64-sdk"
    if not sdk.is_dir():
        with tarfile.open(tgz) as t:
            t.extractall(work, filter="data")
    layout = work / "layout.json"
    subprocess.run(
        ["klayout", "-b", "-r", str(REPO / "scripts" / "gds2geode-layout.py"), "-rd", f"gds={gds}",
         "-rd", f"cell={run_flow.TOP_CELL}", "-rd", f"layermap={HERE / 'layermap.json'}",
         "-rd", f"out={layout}"], check=True)
    for level in levels:
        subprocess.run(
            [sys.executable, str(HERE / "model.py"), str(layout), str(work / level), level],
            check=True, env={**os.environ, "PYTHONPATH": str(sdk / "lib")})
        out = HERE / "results" / level
        out.mkdir(parents=True, exist_ok=True)
        for name in ("mesh_info.json", "geode_p1.json", "geode_p2.json", "palace_p1.json", "palace_p2.json"):
            shutil.copy(work / level / name, out / name)


def timed(cmd, log, cwd):
    """Run under GNU time; the log ends with wall seconds and peak RSS."""
    with open(log, "w") as f:
        return subprocess.run(["/usr/bin/time", "-f", "exit=%x wall_s=%e max_rss_kb=%M", *cmd],
                              cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode


def palace(work, level, order, ranks, memory, freqs):
    d = work / level
    pin = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", PALACE_IMAGE,
                          "/opt/palace/palace-build-info.txt"], capture_output=True, text=True, check=True).stdout
    if f"palace_commit={PALACE_COMMIT}" not in pin:
        raise SystemExit(f"{PALACE_IMAGE} is not built at {PALACE_COMMIT}")
    out = HERE / "results" / level / f"palace_p{order}"
    out.mkdir(parents=True, exist_ok=True)
    # One attempt at a time, from invalidation through publication: retries
    # share the destination (whatever their work directory) and the working
    # files in `d`. Always lock in this order; keep the lock files.
    with (out / ".lock").open("a") as out_lock, (d / f".palace_p{order}.lock").open("a") as work_lock:
        fcntl.flock(out_lock, fcntl.LOCK_EX)
        fcntl.flock(work_lock, fcntl.LOCK_EX)
        return palace_attempt(d, out, level, order, ranks, memory, freqs)


def palace_attempt(d, out, level, order, ranks, memory, freqs):
    """One Palace run and its publication; the caller holds the locks."""
    config = f"palace_p{order}.json"
    if freqs:  # a subset of the grid, for the costlier refinement runs
        cfg = json.loads((d / config).read_text())
        cfg["Solver"]["Driven"]["Samples"][0]["Freq"] = freqs
        config = f"palace_p{order}_subset.json"
        (d / config).write_text(json.dumps(cfg, indent=1) + "\n")
    script = (f"palace -np {ranks} {config}; rc=$?; "
              "echo cgroup_peak_bytes=$(cat /sys/fs/cgroup/memory.peak); exit $rc")
    # Invalidate the previous attempt first and drop its outputs, so a run that
    # fails or is killed cannot leave them to be compared. compare.py reads the
    # "started" log until the finished log replaces it, after everything else.
    # The publication lock keeps compare.py from reading half of either change;
    # it is not held during the solve.
    with publication_lock(out, fcntl.LOCK_EX):
        (out / "palace.log").write_text("started\n")
        for name in ("port-S.csv", "port-V.csv", "port-I.csv"):
            (out / name).unlink(missing_ok=True)
        shutil.copy(d / config, out / "config.json")
    shutil.rmtree(d / f"postpro_p{order}", ignore_errors=True)
    mesh_sha256 = hashlib.sha256((d / "mesh22.msh").read_bytes()).hexdigest()
    start = time.time()
    with open(d / f"palace_p{order}.log", "w") as f:
        rc = subprocess.run(
            ["docker", "run", "--rm", "--ipc=host", "--memory", memory, "-e", "OMP_NUM_THREADS=1",
             "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{d}:/work", "-w", "/work",
             "--entrypoint", "/bin/sh", PALACE_IMAGE, "-c", script],
            stdout=f, stderr=subprocess.STDOUT).returncode
        f.write(f"mesh_sha256={mesh_sha256}\n")
        f.write(f"exit={rc} wall_s={time.time() - start:.1f} ranks={ranks} memory_limit={memory}\n")
    with publication_lock(out, fcntl.LOCK_EX):
        for name in ("port-S.csv", "port-V.csv", "port-I.csv"):
            src = d / f"postpro_p{order}" / name
            if src.is_file():
                shutil.copy(src, out / name)
        shutil.copy(d / f"palace_p{order}.log", out / "palace.log.new")
        (out / "palace.log.new").replace(out / "palace.log")
    print(f"palace {level} p{order}: exit {rc}, {time.time() - start:.0f} s")
    return rc


def geode(work, level, order, binary, procs, freqs):
    found = shutil.which(binary)
    if not found:
        raise SystemExit(f"--geode {binary}: not an executable")
    binary = os.path.abspath(found)  # each solve runs inside the mesh directory
    d = work / level
    spec = json.loads((d / f"geode_p{order}.json").read_text())
    grid = freqs or spec["frequencies"]["values"]
    out = HERE / "results" / level / f"geode_p{order}"
    staging = out / ".attempts"
    staging.mkdir(parents=True, exist_ok=True)

    def one(f_ghz):
        name = f"f{f_ghz:g}"
        # Lock the destination even when invocations use separate work dirs.
        # Keep the lock file so every retry locks the same inode.
        with (staging / f"{name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with tempfile.TemporaryDirectory(prefix=f"{name}-", dir=staging) as attempt:
                report, log = Path(attempt) / "report.json", Path(attempt) / "solve.log"
                published, published_log = out / f"{name}.json", out / f"{name}.log"
                failed = {"status": "failed", "frequency_hz": f_ghz * 1e9}
                # The JSON is authoritative. Invalidate the old sample before
                # replacing its log, then publish the final JSON after the log.
                report.write_text(json.dumps(failed) + "\n")
                report.replace(published)
                log.write_text("started\n")
                log.replace(published_log)
                # GEODE resolves the mesh path relative to the spec.
                with tempfile.NamedTemporaryFile(mode="w", suffix=".json", dir=d) as spec_file:
                    json.dump({**spec, "frequencies": {"unit": "ghz", "values": [f_ghz]}}, spec_file)
                    spec_file.flush()
                    rc = timed([binary, "driven", spec_file.name, "--threads", "1", "-o", str(report)], log, d)
                log.replace(published_log)
                if rc != 0 or not report.is_file():
                    rc = rc or 1
                    report.write_text(json.dumps({**failed, "exit": rc}) + "\n")
                report.replace(published)
                lines = published_log.read_text().strip().splitlines()
                detail = f": {lines[-1]}" if lines else ""
                print(f"geode {level} p{order} {f_ghz} GHz: exit {rc}{detail}", flush=True)
        return rc

    with ThreadPoolExecutor(procs) as pool:
        return max(pool.map(one, grid))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mesh").add_argument("levels", nargs="+", choices=list(LEVELS))
    for name in ("palace", "geode"):
        p = sub.add_parser(name)
        p.add_argument("level", choices=list(LEVELS))
        p.add_argument("--order", type=int, default=1, choices=[1, 2])
        p.add_argument("--freqs", type=float, nargs="+")
    sub.choices["palace"].add_argument("--ranks", type=int, default=4)
    sub.choices["palace"].add_argument("--memory", default="14g")
    sub.choices["geode"].add_argument("--geode", required=True)
    sub.choices["geode"].add_argument("--procs", type=int, default=1)
    a = ap.parse_args()
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if a.cmd == "mesh":
        mesh(work, a.levels)
        return 0
    freqs = [int(f) if f == int(f) else f for f in a.freqs] if a.freqs else None
    if a.cmd == "palace":
        return palace(work, a.level, a.order, a.ranks, a.memory, freqs)
    return geode(work, a.level, a.order, a.geode, a.procs, freqs)


if __name__ == "__main__":
    sys.exit(main())
