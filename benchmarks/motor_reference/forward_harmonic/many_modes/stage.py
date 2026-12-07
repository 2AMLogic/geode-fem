#!/usr/bin/env python3
"""stage.py — cut the source tarball of the L3 many-mode harmonic-coupling benchmark (#1187),
then print the command that submits it to the Spot batch fleet.

    python3 benchmarks/motor_reference/forward_harmonic/many_modes/stage.py \
        --mesh <icem_initial_sector_L3.msh> [--out DIR] [--commit SHA] [--pre-commit SHA]

The tarball is the `main` tree at --commit (default HEAD), pruned to what the
build and the run read (the workspace manifests and lockfile, `crates/`,
`examples/`, `vendor/` and the two ICEM reference JSON files; `crates/` stays
whole because the libraries `include_bytes!` fixtures from under `tests/`),
with three additions the commit cannot carry:

- the L3 mesh, gitignored, regenerated with the command in
  `benchmarks/motor_reference/geometry/README.md` (L1-L3 are gitignored; L0
  ships with the tree);
- `payload/pre_change.tar.gz`: the tree at --pre-commit (`main` before #1292
  merged, which stores the reduced constraints `C` dense), pruned the same way;
- `payload/source.json`: both commits, the pinned Rust toolchain and the mesh.

The job never clones anything (infra/aws/repo-script-batch.md in 2am), so the
driver, `driver.py` beside this script, travels in the tarball too.

The bytes are a pure function of the two commits, the mesh, the generator
report beside it (with a mesh that is not the pinned one, its node and
triangle counts go into source.json) and this directory's driver.py: `git
archive` orders and stamps each tree, the added entries take the commit's
time, and the gzip headers carry no name or time. Two stagings hash the same,
so the source sha256 in run.json identifies a submission.

A mesh whose sha256 is the one pinned in the committed L3 report is taken as
is. gmsh does not reproduce that pin on every platform (the committed reports
were written on macOS), so a different mesh is accepted only with the report
the generator wrote beside it, agreeing with the committed one on the coupling
segment count, the minimum angle and the minimum quality, and on the node and
triangle counts to within 0.5 %. Anything else is refused.

--out receives source.tar.gz, payload/source.json and
payload/pre_change.tar.gz. The last two are what `driver.py --payload DIR`
reads for a local run; `tree` in source.json names a file in that directory.
"""

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
DRIVER_AT = str(HERE.relative_to(REPO) / "driver.py")
OUTPUT_AT = str(HERE.relative_to(REPO) / "out")
MESH_DIR = Path("benchmarks/motor_reference/geometry/meshes")
TREE_PATHS = [
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "crates",
    "examples",
    "vendor",
    "benchmarks/motor_reference/reference_data.json",
    "benchmarks/motor_reference/geometry/exact_areas.json",
    "benchmarks/motor_reference/geometry/meshes/icem_initial_sector_L0.msh",
]
PRE_COMMIT = "135b57e75cc1cebd9bf8ec542153862b861f9054"
TOOLCHAIN = "1.100.0"
LEVEL = 3
SPARSE_MARKER = "fn reduced_constraint_columns"
SOLVER = "crates/geode-core/src/assembly/magnetostatic_nonlinear.rs"
CAPACITY_WAIT_S = 600
SUBMITTER = "~/GitHub/2am/infra/aws/repo-script-submit.py"
TOLERANCE = 0.005


def die(message, code=1):
    print(
        f"stage.py: {'usage: ' if code == 2 else ''}{message}",
        file=sys.stderr,
        flush=True,
    )
    sys.exit(code)


def say(message):
    print(f"[stage] {message}", flush=True)


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=REPO, check=check, capture_output=True)


def resolve(commit):
    got = git("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}", check=False)
    if got.returncode != 0:
        die(f"{REPO} has no commit {commit}")
    return got.stdout.decode().strip()


def copy_members(src, dst):
    for member in src:
        if member.name == "pax_global_header":
            continue
        if member.isfile():
            with src.extractfile(member) as data:
                dst.addfile(member, io.BytesIO(data.read()))
        else:
            dst.addfile(member)


def tree_tar(commit, extra):
    """A tar of `commit` pruned to TREE_PATHS plus `extra` paths, as bytes.

    Entries keep the time `git archive` stamps them with.
    """
    paths = TREE_PATHS + list(extra)
    raw = git("archive", "--format=tar", commit, "--", *paths).stdout
    out = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(raw), mode="r|") as src,
        tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as dst,
    ):
        copy_members(src, dst)
    return out.getvalue()


def gzip_bytes(data):
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(data)
    return out.getvalue()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_mesh(path, committed):
    """The staged L3 mesh against the committed report: its record, or die."""
    digest = file_sha256(path)
    record = {
        "file": path.name,
        "sha256": digest,
        "bytes": path.stat().st_size,
        "matches_committed_pin": digest == committed["msh_sha256"],
        "committed_pin_sha256": committed["msh_sha256"],
    }
    if record["matches_committed_pin"]:
        return record
    report_path = path.with_name(f"{path.stem}_report.json")
    if not report_path.is_file():
        die(
            f"{path} has sha256 {digest}, not the committed pin "
            f"{committed['msh_sha256']}, and no generator report beside it"
        )
    report = json.loads(report_path.read_text())
    mesh, want = report["mesh"], committed["mesh"]
    same = (
        report["coupling_segments_N"] == committed["coupling_segments_N"]
        and abs(mesh["min_angle_deg"] - want["min_angle_deg"]) < 1e-9
        and abs(mesh["quality_min"] - want["quality_min"]) < 1e-9
    )
    counts = all(
        abs(mesh[key] - want[key]) <= TOLERANCE * want[key]
        for key in ("nodes", "triangles")
    )
    if not (same and counts):
        die(f"{path} is not an L{LEVEL} mesh of the committed family: {report['mesh']}")
    record.update(
        nodes=mesh["nodes"],
        triangles=mesh["triangles"],
        coupling_segments_N=report["coupling_segments_N"],
        committed_nodes=want["nodes"],
        committed_triangles=want["triangles"],
        gmsh_version=report["gmsh_version"],
        generator_report=report_path.name,
    )
    return record


def added(name, data, stamp):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = stamp
    return info


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--mesh",
        required=True,
        type=Path,
        help=f"icem_initial_sector_L{LEVEL}.msh, regenerated per geometry/README.md",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/geode-many-modes"),
        help="where source.tar.gz and payload/ land",
    )
    ap.add_argument(
        "--commit", default="HEAD", help="the `main` commit to archive (default HEAD)"
    )
    ap.add_argument(
        "--pre-commit",
        default=PRE_COMMIT,
        help="the dense-C commit, `main` before #1292 merged",
    )
    ap.add_argument(
        "--issue", default="1187", help="recorded as loom.issue on the shard"
    )
    ap.add_argument(
        "--toolchain", default=TOOLCHAIN, help="the Rust version the job installs"
    )
    args = ap.parse_args()
    if not args.issue.isdigit():
        die("--issue must be a number", 2)

    commit, pre = resolve(args.commit), resolve(args.pre_commit)
    if git("cat-file", "-e", f"{commit}:{DRIVER_AT}", check=False).returncode != 0:
        die(f"{commit[:12]} has no {DRIVER_AT}: commit the harness, or pass --commit")
    if SPARSE_MARKER not in git("show", f"{commit}:{SOLVER}").stdout.decode():
        die(f"{commit[:12]} does not store C as sparse columns")
    if SPARSE_MARKER in git("show", f"{pre}:{SOLVER}").stdout.decode():
        die(f"{pre[:12]} already stores C as sparse columns: not a pre-change tree")
    remote = git("remote", "get-url", "origin", check=False).stdout.decode().strip()
    repo = remote.rsplit("github.com/", 1)[-1].removesuffix(".git") if remote else ""

    committed_path = REPO / MESH_DIR / f"icem_initial_sector_L{LEVEL}_report.json"
    committed = json.loads(committed_path.read_text())
    mesh = check_mesh(args.mesh, committed)
    stamp = int(git("show", "-s", "--format=%ct", commit).stdout)
    payload = {
        "issue": int(args.issue),
        "repo": repo,
        "toolchain": args.toolchain,
        "level": LEVEL,
        "mesh": mesh,
        "tree_paths": TREE_PATHS + [DRIVER_AT],
        "builds": [
            {
                "name": "main",
                "constraint_c": "sparse",
                "commit": commit,
                "label": "main: C stored as sparse columns (#1292 and later)",
                "tree": None,
            },
            {
                "name": "pre",
                "constraint_c": "dense",
                "commit": pre,
                "label": "main before #1292 merged: C dense",
                "tree": "pre_change.tar.gz",
            },
        ],
    }
    pre_tar = gzip_bytes(tree_tar(pre, []))
    source = (json.dumps(payload, indent=1) + "\n").encode()

    args.out.mkdir(parents=True, exist_ok=True)
    tarball = args.out / "source.tar.gz"
    main_tar = tree_tar(commit, [DRIVER_AT])
    with (
        open(tarball, "wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as dst,
        tarfile.open(fileobj=io.BytesIO(main_tar), mode="r|") as src,
    ):
        copy_members(src, dst)
        mesh_data = args.mesh.read_bytes()
        additions = (
            (str(MESH_DIR / mesh["file"]), mesh_data),
            ("payload/pre_change.tar.gz", pre_tar),
            ("payload/source.json", source),
        )
        for name, data in additions:
            dst.addfile(added(name, data, stamp), io.BytesIO(data))
    (args.out / "payload").mkdir(exist_ok=True)
    (args.out / "payload" / "pre_change.tar.gz").write_bytes(pre_tar)
    (args.out / "payload" / "source.json").write_bytes(source)

    say(f"main {commit[:12]}, pre {pre[:12]}, toolchain {args.toolchain}")
    say(
        f"mesh {mesh['file']}: sha256 {mesh['sha256']}"
        + (
            ""
            if mesh["matches_committed_pin"]
            else f" (regenerated; the committed pin is {mesh['committed_pin_sha256']})"
        )
    )
    say(f"{tarball}: {tarball.stat().st_size} bytes, sha256 {file_sha256(tarball)}")
    run_dir = args.out / f"run-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    print(
        "\nSubmit (the worker host rules' --wait-for-capacity):\n\n"
        f"  {SUBMITTER} --tarball {tarball} \\\n"
        f"      --script {DRIVER_AT} \\\n"
        f"      --output {OUTPUT_AT} \\\n"
        f"      --repo {repo} --commit {commit} --issue {args.issue} --requirements '' \\\n"
        f"      --max-launch-attempts 2 --wait-for-capacity {CAPACITY_WAIT_S} --out {run_dir}\n"
    )


if __name__ == "__main__":
    main()
