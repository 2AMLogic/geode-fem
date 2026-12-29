#!/usr/bin/env python3
"""driver.py — one `repo-script` shard of the L3 many-mode harmonic-coupling benchmark (#1187).

stage.py cuts the tarball this travels in and puts it at
benchmarks/motor_reference/forward_harmonic/many_modes/driver.py;
repo-script-job-run.sh runs it from the source root with no arguments.

    driver.py [BUILD ...] [--cases smoke,h45,h381,hall] [--out DIR] [--scratch DIR]
    driver.py selftest

The source root is the `main` tree (the reduced constraints `C` stored as
sparse columns, #1292). `payload/pre_change.tar.gz` is `main` before #1292
merged (`pre`, dense `C`), and `payload/source.json` names both commits, the
pinned Rust toolchain and the L3 mesh.

Per build, in order: ensure a C toolchain and the pinned Rust toolchain, build
the `icem_initial_torque` example in release, then run each case once as a
fresh process and record its wall time, CPU time and peak resident set size
(`os.wait4` rusage of that process alone, so an earlier `cargo build` cannot
raise it). Each case is one nonlinear solve at full current and 0 degrees from
a zero initial guess: `smoke` (L0, every order), then `h45`, `h381` and `hall`
on L3 (16, 128 and 960 constraints).

`out/` (the declared output) receives `results.json`, `summary.md`,
`host.json`, a progressive `status.json` and, per build, the build log, the
run logs and the example's own JSON record per case. A failure of one stage
ends that build with a message in `status.json`; the first failure sets the
exit code. Under the batch harness (`EDA_OUTPUT_DIR` set) `out/` is also
mirrored to `$EDA_OUTPUT_DIR/files/` as it is written, so a job killed at its
cap still returns what it had; a script that exits on its own removes the
mirror and leaves the copy to the runner.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
CRATE = "geode-core"
EXAMPLE = "icem_initial_torque"
MESH_DIR = Path("benchmarks/motor_reference/geometry/meshes")
RUSTUP_URL = "https://sh.rustup.rs"
BUILD_ARGS = ["build", "--locked", "-p", CRATE, "--example", EXAMPLE, "--release"]
KIB = 1024


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(message):
    print(f"[many-modes {utc()}] {message}", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def capture(cmd, env=None, cwd=None):
    """Run `cmd`; return `(exit code, stdout)`."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as err:
        return 127, f"{err}"
    return proc.returncode, proc.stdout


def run_logged(cmd, log_path, cwd, env=None):
    """Run `cmd` with its output appended to `log_path`; return `(exit code, wall seconds)`."""
    with open(log_path, "a") as logf:
        logf.write(f"$ {' '.join(map(str, cmd))}\n")
        logf.flush()
        t0 = time.monotonic()
        try:
            code = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=logf,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        except OSError as err:
            logf.write(f"os error: {err}\n")
            code = 127
    return code, time.monotonic() - t0


def measure(cmd, log_path, cwd):
    """Run `cmd` once; return its exit code, wall, CPU seconds and peak RSS (KiB, Linux).

    `os.wait4` reports the usage of this child alone.
    """
    with open(log_path, "a") as logf:
        logf.write(f"$ {' '.join(map(str, cmd))}\n")
        logf.flush()
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
        _, wait_status, usage = os.wait4(proc.pid, 0)
        wall = time.monotonic() - t0
    return {
        "exit_code": os.waitstatus_to_exitcode(wait_status),
        "wall_s": round(wall, 3),
        "user_s": round(usage.ru_utime, 3),
        "sys_s": round(usage.ru_stime, 3),
        "peak_rss_kb": usage.ru_maxrss,
        "peak_rss_mib": round(usage.ru_maxrss / KIB, 1),
    }


def physical_cores():
    try:
        out = subprocess.run(
            ["lscpu", "-p=CORE,SOCKET"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return os.cpu_count() or 1
    rows = {line for line in out.splitlines() if line and not line.startswith("#")}
    return len(rows) if rows else (os.cpu_count() or 1)


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def instance_type():
    imds = "http://169.254.169.254/latest"
    try:
        token = subprocess.run(
            [
                "curl",
                "-fsS",
                "-m",
                "3",
                "-X",
                "PUT",
                f"{imds}/api/token",
                "-H",
                "X-aws-ec2-metadata-token-ttl-seconds: 300",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
            check=False,
        ).stdout
        if token:
            return subprocess.run(
                [
                    "curl",
                    "-fsS",
                    "-m",
                    "3",
                    "-H",
                    f"X-aws-ec2-metadata-token: {token}",
                    f"{imds}/meta-data/instance-type",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                stdin=subprocess.DEVNULL,
                check=False,
            ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def host_info():
    info = {
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu": cpu_model(),
        "python": platform.python_version(),
        "nproc": os.cpu_count(),
        "physical_cores": physical_cores(),
        "image": read_json("/etc/eda-batch-image.json"),
        "thread_env": {
            key: os.environ[key]
            for key in ("RAYON_NUM_THREADS", "GEODE_NUM_THREADS", "EDA_JOB_CONCURRENCY")
            if os.environ.get(key)
        },
    }
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                info["os"] = line.split("=", 1)[1].strip('"')
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                info["mem_total_gib"] = round(int(line.split()[1]) / KIB, 2)
    except (OSError, ValueError):
        pass
    instance = instance_type()
    if instance:
        info["instance_type"] = instance
    return info


class Status:
    """Progressive record of the shard: the current stage, every ended one, the errors."""

    def __init__(self, path, mirror):
        self.path = path
        self.mirror = mirror
        self.errors = []
        self.state = {
            "pid": os.getpid(),
            "started_at": utc(),
            "stage": None,
            "stages": {},
        }
        self.write()

    def write(self):
        self.state["errors"] = self.errors
        self.state["updated_at"] = utc()
        self.path.write_text(json.dumps(self.state, indent=1) + "\n")
        self.mirror()

    def start(self, name, **info):
        self.state["stage"] = name
        self.state["stages"][name] = {"started_at": utc(), **info}
        self.write()

    def end(self, name, **info):
        self.state["stages"][name].update({"ended_at": utc(), **info})
        self.state["stage"] = None
        self.write()

    def fail(self, name, message):
        self.errors.append({"stage": name, "message": message})
        self.state["stage"] = None
        self.write()
        log(f"FAIL [{name}]: {message}")


def ensure_c_toolchain(status, out):
    """`cc` on PATH: the heavy image ships none, and rustc needs one to link."""
    status.start("c-toolchain")
    if shutil.which("cc"):
        status.end("c-toolchain", cc=shutil.which("cc"), installed=False)
        return True
    if os.geteuid() != 0:
        status.fail(
            "c-toolchain",
            "no `cc` on PATH and not root: cannot install build-essential",
        )
        return False
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    commands = (
        ["apt-get", "update", "-qq"],
        [
            "apt-get",
            "install",
            "-y",
            "-qq",
            "--no-install-recommends",
            "build-essential",
        ],
    )
    codes = [run_logged(cmd, out / "toolchain.log", ROOT, env)[0] for cmd in commands]
    if any(codes) or not shutil.which("cc"):
        status.fail(
            "c-toolchain",
            f"apt-get build-essential failed ({codes}); see out/toolchain.log",
        )
        return False
    status.end("c-toolchain", cc=shutil.which("cc"), installed=True)
    return True


def ensure_toolchain(version, scratch, status, out):
    """The Rust toolchain `version`: the one this tree already selects, or a private one.

    Returns `(cargo, env)`, or `(None, None)` after a recorded failure. A
    private rustup lives under `<scratch>/rust`, so the host's own toolchains
    are never touched; `RUSTUP_TOOLCHAIN` then pins the version ahead of the
    tree's `rust-toolchain.toml` (`stable`).
    """
    status.start("rust-toolchain")
    rustc = shutil.which("rustc")
    cargo = shutil.which("cargo")
    found = capture([rustc, "--version"], None, ROOT)[1].strip() if rustc else ""
    if cargo and version in found:
        status.end("rust-toolchain", rustc=found, installed=False)
        return cargo, dict(os.environ)

    cargo_home = scratch / "rust" / "cargo"
    rustup_home = scratch / "rust" / "rustup"
    env = dict(os.environ)
    env.update(
        PATH=f"{cargo_home / 'bin'}{os.pathsep}{env.get('PATH', '')}",
        CARGO_HOME=str(cargo_home),
        RUSTUP_HOME=str(rustup_home),
        RUSTUP_TOOLCHAIN=version,
    )
    scratch.mkdir(parents=True, exist_ok=True)
    init = scratch / "rustup-init.sh"
    code, _ = run_logged(
        [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--connect-timeout",
            "20",
            RUSTUP_URL,
            "-o",
            init,
        ],
        out / "toolchain.log",
        ROOT,
    )
    if code != 0:
        status.fail(
            "rust-toolchain", f"cannot download {RUSTUP_URL} (curl exit {code})"
        )
        return None, None
    code, _ = run_logged(
        [
            "sh",
            init,
            "-y",
            "--no-modify-path",
            "--default-toolchain",
            "none",
            "--profile",
            "minimal",
        ],
        out / "toolchain.log",
        ROOT,
        env,
    )
    if code != 0:
        status.fail(
            "rust-toolchain", f"rustup-init exited {code}; see out/toolchain.log"
        )
        return None, None
    code, wall = run_logged(
        [
            cargo_home / "bin" / "rustup",
            "toolchain",
            "install",
            version,
            "--profile",
            "minimal",
        ],
        out / "toolchain.log",
        ROOT,
        env,
    )
    found = capture([cargo_home / "bin" / "rustc", "--version"], env, ROOT)[1].strip()
    if code != 0 or version not in found:
        status.fail(
            "rust-toolchain", f"rustc {version} not installed (exit {code}): {found}"
        )
        return None, None
    status.end("rust-toolchain", rustc=found, installed=True, install_s=round(wall, 1))
    return str(cargo_home / "bin" / "cargo"), env


def stage_tree(build, payload, payload_dir, scratch, status):
    """The build's source tree, with the staged meshes at the example's default mesh path."""
    name = build["name"]
    status.start(f"{name}:tree")
    tree = ROOT
    if build.get("tree"):
        tree = scratch / name
        if tree.exists():
            shutil.rmtree(tree)
        tree.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["tar", "-xzf", str(payload_dir / build["tree"]), "-C", str(tree)],
            check=True,
        )
    if not (tree / "Cargo.toml").is_file():
        return status.fail(f"{name}:tree", f"{tree} is not a source tree")
    mesh_dir = ROOT / MESH_DIR
    wanted = payload["mesh"]["file"]
    if not (mesh_dir / wanted).is_file():
        return status.fail(f"{name}:tree", f"no mesh at {mesh_dir / wanted}")
    if tree.resolve() != ROOT.resolve():
        (tree / MESH_DIR).mkdir(parents=True, exist_ok=True)
        for mesh in sorted(mesh_dir.glob("icem_initial_sector_L*.msh")):
            shutil.copy2(mesh, tree / MESH_DIR / mesh.name)
    digest = sha256(tree / MESH_DIR / wanted)
    if digest != payload["mesh"]["sha256"]:
        return status.fail(
            f"{name}:tree", f"mesh sha256 {digest} is not the staged one"
        )
    status.end(f"{name}:tree", path=str(tree), mesh_sha256=digest)
    return tree


def build_tree(build, tree, cargo, env, args, status, out):
    """Build the example in `tree`; return `(binary, info)` or `(None, None)`."""
    name = build["name"]
    target = args.target_dir or args.scratch / f"target-{name}"
    build_env = dict(env)
    build_env.update(
        CARGO_TARGET_DIR=str(target),
        CARGO_NET_RETRY="5",
        CARGO_TERM_COLOR="never",
    )
    if args.jobs:
        build_env["CARGO_BUILD_JOBS"] = str(args.jobs)
    status.start(f"{name}:build")
    log(
        f"build {name}: {build['label']} ({build['commit'][:12]}, C {build['constraint_c']})"
    )
    code, wall = run_logged(
        [cargo, *BUILD_ARGS], out / name / "build.log", tree, build_env
    )
    built = target / "release" / "examples" / EXAMPLE
    if code != 0:
        status.fail(
            f"{name}:build", f"cargo build exited {code}; see out/{name}/build.log"
        )
        return None, None
    if not built.is_file():
        status.fail(f"{name}:build", f"no binary at {built}")
        return None, None
    binary = args.scratch / "bin" / f"{name}-{EXAMPLE}"
    binary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, binary)
    info = {
        "command": ["cargo", *BUILD_ARGS],
        "wall_s": round(wall, 1),
        "binary_sha256": sha256(binary),
    }
    status.end(f"{name}:build", wall_s=info["wall_s"])
    log(f"{name}: build ok in {wall:.0f} s")
    return binary, info


def solve_summary(record, level):
    """What the example's JSON record says about its one solve."""
    if not record or not record.get("rows"):
        return None
    row = record["rows"][0]
    orders = record.get("coupling_orders") or []
    return {
        "level": level,
        "nodes": record["nodes"],
        "triangles": record["triangles"],
        "n_coupling": record["n_coupling"],
        "orders": len(orders),
        "constraints": sum(1 if n == 0 else 2 for n in orders),
        "i_peak_A": row["i_peak_A"],
        "angle_deg": row["angle_deg"],
        "setup_s": record["setup_s"],
        "solve_wall_s": row["wall_s"],
        "newton_iterations": row["newton_iterations"],
        "status": row["status"],
        "residual": row["residual"],
        "tolerance": row["tolerance"],
        "T_arkkio": row["T_arkkio"],
        "T_coupling": row["T_coupling"],
        "constraint_violation": row["constraint_violation"],
    }


def case_args(case):
    return [
        "--level",
        str(case["level"]),
        "--coupling",
        case["coupling"],
        "--currents",
        case["currents"],
        "--angles",
        case["angles"],
    ]


def selftest(scratch, out):
    """The peak-RSS measurement on a throwaway process that touches a 300 MiB block."""
    code = (
        "import resource\n"
        "block = bytearray(300 << 20)\n"
        "block[::4096] = b'x' * len(block[::4096])\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)\n"
    )
    work = scratch / "selftest"
    work.mkdir(parents=True, exist_ok=True)
    log_path = out / "selftest.log"
    result = measure([sys.executable, "-c", code], log_path, work)
    reported = int(log_path.read_text().strip().splitlines()[-1])
    ok = result["exit_code"] == 0 and abs(reported - result["peak_rss_kb"]) < 64 * KIB
    log(
        f"selftest: wait4 peak {result['peak_rss_kb']} KiB, the process reported {reported}; "
        f"{'ok' if ok else 'FAILED'}"
    )
    return {**result, "self_reported_kb": reported, "ok": ok}


def compare(results):
    """`pre` (dense C) over `main` (sparse C), per case that both builds ran."""
    runs = {
        name: record.get("runs") or {} for name, record in results["builds"].items()
    }
    out = {}
    for case in results["case_order"]:
        pre = (runs.get("pre") or {}).get(case)
        main = (runs.get("main") or {}).get(case)
        if not (pre and main and pre.get("solve") and main.get("solve")):
            continue
        out[case] = {
            "wall_ratio": round(pre["wall_s"] / main["wall_s"], 4),
            "peak_rss_ratio": round(pre["peak_rss_kb"] / main["peak_rss_kb"], 4),
            "peak_rss_saved_mib": round(
                (pre["peak_rss_kb"] - main["peak_rss_kb"]) / KIB, 1
            ),
            "same_newton_iterations": (
                pre["solve"]["newton_iterations"] == main["solve"]["newton_iterations"]
            ),
            "rel_T_arkkio_diff": (
                abs(pre["solve"]["T_arkkio"] - main["solve"]["T_arkkio"])
                / max(abs(main["solve"]["T_arkkio"]), 1e-300)
            ),
        }
    return out


def write_summary(out, results):
    host = results["host"]
    lines = [
        "# L3 many-mode harmonic coupling: pre-#1292 (dense C) against main (sparse C)",
        "",
        (
            f"Host: {host.get('instance_type', '?')} ({host.get('cpu', '')}), "
            f"{host['nproc']} vCPU / {host['physical_cores']} cores. One cold solve per row: "
            "full current, 0 deg, zero initial guess."
        ),
        "",
        (
            "| case | level | constraints | build | C | Newton | wall s | user s | peak RSS MiB "
            "| T_arkkio N m | status |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for case in results["case_order"]:
        for name, record in results["builds"].items():
            run = (record.get("runs") or {}).get(case)
            if not run or not run.get("solve"):
                continue
            solve = run["solve"]
            lines.append(
                f"| {case} | {solve['level']} | {solve['constraints']} | {name} | "
                f"{record['constraint_c']} | {solve['newton_iterations']} | {run['wall_s']:.2f} "
                f"| {run['user_s']:.1f} | {run['peak_rss_mib']:.1f} | "
                f"{solve['T_arkkio']:.9f} | {solve['status']} |"
            )
    lines += [
        "",
        "Ratios are `pre` (dense) over `main` (sparse).",
        "",
        (
            "| case | wall ratio | peak RSS ratio | RSS saved MiB | same Newton its "
            "| rel dT_arkkio |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for case, ratio in results["compare"].items():
        lines.append(
            f"| {case} | {ratio['wall_ratio']:.3f} | {ratio['peak_rss_ratio']:.3f} | "
            f"{ratio['peak_rss_saved_mib']:.1f} | {ratio['same_newton_iterations']} | "
            f"{ratio['rel_T_arkkio_diff']:.2e} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def flush(path, results, status):
    results["errors"] = status.errors
    path.write_text(json.dumps(results, indent=1) + "\n")
    status.mirror()


def selftest_command():
    scratch = Path(os.environ.get("GEODE_MM_SCRATCH", "/var/tmp/geode-many-modes"))
    out = Path(os.environ.get("GEODE_MM_OUT", str(HERE / "out")))
    out.mkdir(parents=True, exist_ok=True)
    return 0 if selftest(scratch, out)["ok"] else 1


def run_build(build, cargo, env, args, cases, order, payload, results, status, out):
    """One build from tree to last case; everything it measured lands in `results`."""
    name = build["name"]
    results["builds"][name] = {
        "label": build["label"],
        "commit": build["commit"],
        "constraint_c": build["constraint_c"],
        "runs": {},
    }
    record = results["builds"][name]
    (out / name).mkdir(parents=True, exist_ok=True)
    flush(out / "results.json", results, status)
    tree = stage_tree(build, payload, args.payload, args.scratch, status)
    if tree is None:
        return
    binary, info = build_tree(build, tree, cargo, env, args, status, out)
    if binary is None:
        return
    record["build"] = info
    flush(out / "results.json", results, status)
    for case in order:
        stage = f"{name}:{case}"
        status.start(stage)
        record_path = out / name / f"record-{case}.json"
        run = measure(
            [binary, *case_args(cases[case]), "--out", record_path],
            out / name / f"run-{case}.log",
            tree,
        )
        record["runs"][case] = {**run, "args": case_args(cases[case])}
        if run["exit_code"] != 0 or not record_path.is_file():
            status.fail(
                stage,
                f"{EXAMPLE} exited {run['exit_code']}; see out/{name}/run-{case}.log",
            )
            continue
        solve = solve_summary(read_json(record_path), cases[case]["level"])
        record["runs"][case]["solve"] = solve
        status.end(stage, wall_s=run["wall_s"], peak_rss_mib=run["peak_rss_mib"])
        log(
            f"RESULT build={name} case={case} constraints={solve['constraints']} "
            f"wall_s={run['wall_s']:.1f} peak_rss_mib={run['peak_rss_mib']:.1f} "
            f"newton={solve['newton_iterations']} status={solve['status']}"
        )
        flush(out / "results.json", results, status)


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest_command()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "builds", nargs="*", help="keys of payload/source.json (default: all)"
    )
    ap.add_argument(
        "--cases", default="smoke,h45,h381,hall", help="cases to run, in this order"
    )
    ap.add_argument("--out", default=str(HERE / "out"), help="output directory")
    ap.add_argument(
        "--payload",
        default=str(ROOT / "payload"),
        help="directory holding source.json and pre_change.tar.gz",
    )
    ap.add_argument(
        "--scratch",
        default=os.environ.get("GEODE_MM_SCRATCH", "/var/tmp/geode-many-modes"),
        help="toolchain, trees, targets and binaries, outside the source tree",
    )
    ap.add_argument(
        "--target-dir",
        default=None,
        help="one CARGO_TARGET_DIR for every build (default: <scratch>/target-BUILD)",
    )
    ap.add_argument(
        "--jobs", type=int, default=None, help="cargo --jobs (default: cargo's own)"
    )
    ap.add_argument(
        "--level",
        type=int,
        default=None,
        help="mesh level of h45, h381 and hall (default: the payload's)",
    )
    args = ap.parse_args()
    args.out, args.payload, args.scratch = (
        Path(args.out),
        Path(args.payload),
        Path(args.scratch),
    )
    args.target_dir = Path(args.target_dir) if args.target_dir else None

    payload = read_json(args.payload / "source.json")
    if not payload:
        ap.error(f"no source.json under {args.payload}: stage.py writes it")
    builds = {b["name"]: b for b in payload["builds"]}
    names = args.builds or list(builds)
    unknown = [name for name in names if name not in builds]
    if unknown:
        ap.error(f"unknown builds {unknown}; known: {list(builds)}")
    if (
        any(b.get("tree") for b in builds.values())
        and not (args.payload / "pre_change.tar.gz").is_file()
    ):
        ap.error(f"no pre_change.tar.gz under {args.payload}")

    level = payload["level"] if args.level is None else args.level
    cases = {
        "smoke": {
            "level": 0,
            "coupling": "harmonic:all",
            "currents": "0",
            "angles": "0",
        },
        "h45": {
            "level": level,
            "coupling": "harmonic:3:6:45",
            "currents": "2",
            "angles": "0",
        },
        "h381": {
            "level": level,
            "coupling": "harmonic:3:6:381",
            "currents": "2",
            "angles": "0",
        },
        "hall": {
            "level": level,
            "coupling": "harmonic:all",
            "currents": "2",
            "angles": "0",
        },
    }
    order = args.cases.split(",")
    bad = [name for name in order if name not in cases]
    if bad:
        ap.error(f"unknown cases {bad}; known: {list(cases)}")

    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    args.scratch.mkdir(parents=True, exist_ok=True)

    def mirrored():
        """Where out/ is mirrored for the harness, or None when not under a batch job."""
        target = os.environ.get("EDA_OUTPUT_DIR")
        if not target or not out.resolve().is_relative_to(ROOT.resolve()):
            return None
        return Path(target) / "files" / out.resolve().relative_to(ROOT.resolve())

    def mirror():
        destination = mirrored()
        if destination is None:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(out, destination)

    def unmirror():
        """Leave out/ to the runner, which copies it itself once this script exits."""
        destination = mirrored()
        if destination is not None and destination.exists():
            shutil.rmtree(destination)

    status = Status(out / "status.json", mirror)
    host = host_info()
    (out / "host.json").write_text(json.dumps(host, indent=1) + "\n")
    results = {
        "issue": payload["issue"],
        "generated_at": utc(),
        "host": host,
        "provenance": payload,
        "case_order": order,
        "builds": {},
        "compare": {},
    }
    log(
        f"builds {names}, cases {order} on {host.get('instance_type', 'this host')} "
        f"{host.get('os', '?')}, {host['nproc']} vCPU / {host['physical_cores']} cores"
    )

    def on_term(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, on_term)
    try:
        results["selftest"] = selftest(args.scratch, out)
        if not results["selftest"]["ok"]:
            status.fail(
                "selftest", "the peak-RSS measurement does not agree with the process"
            )
        if ensure_c_toolchain(status, out):
            cargo, env = ensure_toolchain(
                payload["toolchain"], args.scratch, status, out
            )
            if cargo:
                for name in names:
                    run_build(
                        builds[name],
                        cargo,
                        env,
                        args,
                        cases,
                        order,
                        payload,
                        results,
                        status,
                        out,
                    )
        results["compare"] = compare(results)
        write_summary(out, results)
    except SystemExit as err:
        status.fail(status.state["stage"] or "run", f"terminated with exit {err.code}")
        flush(out / "results.json", results, status)
        log(
            f"terminated with exit {err.code}: out/ stays mirrored under EDA_OUTPUT_DIR/files"
        )
        return err.code or 1
    flush(out / "results.json", results, status)
    log("done" if not status.errors else "done, with failures")
    status.mirror = unmirror
    status.mirror()
    return 1 if status.errors else 0


if __name__ == "__main__":
    sys.exit(main())
