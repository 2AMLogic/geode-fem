#!/usr/bin/env python3
"""IHP "Inductor 400pH @ 40 GHz" verification flow (issue #1288).

    GDS -> scripts/gds2geode-layout.py -> `geode mesh --stackup` -> `geode check`

records the exact commands and the GEODE degree-of-freedom count: the
edge DOFs of the generated mesh (`mesh.n_dofs` of the check report).

The same script runs on a worker (Gmsh from a venv, a built `geode`) and
as a Spot `repo-script` job, which has neither: there it installs the Rust
toolchain when `cargo` is missing, builds `geode`, and downloads the
pinned no-X11 Gmsh SDK build when `gmsh` is not on `PATH` (the PyPI wheel's
`libgmsh` needs the X11 / OpenGL runtime libraries, which the headless
batch image does not carry). It exits 0 only when every step succeeded and
a positive DOF count was read; `dof.txt` and the `ok` summary are written
on that path alone, so a failed or skipped step is never a pass. Nothing it
downloads (the GDS, the SDK) or derives from the GDS is committed.

The input GDS is identified by revision, path and sha256 below; a copy
whose hash differs is refused.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONVERTER = REPO / "scripts" / "gds2geode-layout.py"

# The example of the IHP EM simulation docs ("Trace width is 5 um and
# spacing is 4 um, with the Metal1 ground cut out underneath the
# inductor", two ports, the center tap floating). IHP-Open-PDK pins the
# gds2palace repository as submodule `ihp-sg13g2/libs.tech/palace`; the
# cell name encodes the geometry (octagonal, differential tap, 0.5 nH
# nominal, 2 turns, w 5, s 4, d 88 um).
IHP_REPO = "IHP-GmbH/IHP-Open-PDK"
IHP_REV = "e73adb4045731ddec21634146d536380057f6a26"
GDS_REPO = "VolkerMuehlhaus/gds2palace_ihp_sg13g2"
GDS_REV = "c8abeadc6ef8e4126d82f02a6adfd58c5b893c50"
GDS_SUBMODULE = "ihp-sg13g2/libs.tech/palace"
GDS_PATH = "workflow/inductor_500pH_with_ports.gds"
GDS_SHA256 = "7a9da52bdbfdc0d84eff07d840738678dc648bb0061a9780d5ef6bf5281b4e6f"
TOP_CELL = "OctaDiffTap_0n50_N2_w5_s4_d88"
GDS_URL = f"https://raw.githubusercontent.com/{GDS_REPO}/{GDS_REV}/{GDS_PATH}"

# Gmsh: the version the repository's CI installs, as the no-X11 SDK build
# (its `libgmsh` needs no display libraries). The sha256 is of the archive
# gmsh.info served for that name, pinned here.
GMSH_SDK_URL = "https://gmsh.info/bin/Linux/gmsh-4.15.2-nox-Linux64-sdk.tgz"
GMSH_SDK_SHA256 = "2f81d19efb0dd94426bdab010131da59b7dac1939a3073890dc32c86ecbaa8db"

RUSTUP_INIT_URL = "https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"


class Fail(Exception):
    """A step failed; the message names the step and its log."""


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Flow:
    """Runs the steps, logs each, and remembers every command."""

    def __init__(self, out):
        self.out = out
        self.logs = out / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.commands = []

    def run(self, what, cmd, cwd=None, env=None):
        cmd = [str(c) for c in cmd]
        self.commands.append(shlex.join(cmd))
        log = self.logs / f"{what}.log"
        with open(log, "w") as f:
            f.write(f"$ {shlex.join(cmd)}\n")
            f.flush()
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env).returncode
        if rc != 0:
            raise Fail(f"`{what}` exited {rc}; see {log}")
        return log

    def version(self, what, cmd):
        """`cmd --version`'s first output line; the output goes to a log."""
        cmd = [str(c) for c in cmd]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:
            raise Fail(f"`{what}` is not runnable ({cmd[0]}): {e}") from e
        text = (p.stdout + p.stderr).strip()
        (self.logs / f"{what}.log").write_text(f"$ {shlex.join(cmd)}\n{text}\n")
        if p.returncode != 0 or not text:
            tail = " | ".join(text.splitlines()[-3:])
            raise Fail(f"`{what}` exited {p.returncode}: {tail or 'no output'}")
        self.commands.append(shlex.join(cmd))
        return text.splitlines()[0]


def download(url, dest):
    """Fetch `url` to `dest` (no curl: the base AMI need not carry it)."""
    with urllib.request.urlopen(url, timeout=120) as response, open(dest, "wb") as f:
        shutil.copyfileobj(response, f)


def obtain_gds(args, flow):
    """The input GDS: a local copy, or downloaded at the pinned revision."""
    if args.gds:
        gds = Path(args.gds)
        if not gds.is_file():
            raise Fail(f"--gds {gds} is not a file")
        source = str(gds)
    else:
        gds = flow.out / Path(GDS_PATH).name
        download(GDS_URL, gds)
        flow.commands.append(f"# urllib.request: {GDS_URL} -> {gds}")
        source = GDS_URL
    digest = sha256_of(gds)
    if digest != args.sha256:
        raise Fail(
            f"{gds} hashes to {digest}, expected {args.sha256}: not the identified layout"
        )
    return gds, source


def ensure_gmsh(args, flow):
    """`--gmsh`, else `gmsh` on `PATH`, else the pinned no-X11 SDK build,
    unpacked under the output directory."""
    if args.gmsh:
        gmsh = Path(args.gmsh)
    else:
        found = shutil.which("gmsh")
        gmsh = Path(found) if found else gmsh_sdk(flow)
    return gmsh, flow.version("gmsh-version", [gmsh, "--version"])


def gmsh_sdk(flow):
    """The pinned no-X11 SDK build, downloaded once per output directory."""
    name = Path(GMSH_SDK_URL).name
    tools = flow.out / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    gmsh = tools / name[: -len(".tgz")] / "bin" / "gmsh"
    if not gmsh.is_file():
        archive = tools / name
        download(GMSH_SDK_URL, archive)
        flow.commands.append(f"# urllib.request: {GMSH_SDK_URL} -> {archive}")
        digest = sha256_of(archive)
        if digest != GMSH_SDK_SHA256:
            raise Fail(f"{archive} hashes to {digest}, expected {GMSH_SDK_SHA256}")
        with tarfile.open(archive) as tar:
            tar.extractall(tools, filter="data")
    return gmsh


def ensure_toolchain(flow):
    """`cargo`, installing the Rust toolchain when the image has none."""
    cargo = shutil.which("cargo")
    if cargo:
        return cargo
    if not shutil.which("cc"):
        apt = ["apt-get"] if os.geteuid() == 0 else ["sudo", "-n", "apt-get"]
        flow.run("apt-build-essential", apt + ["install", "-y", "build-essential"])
    # rustup-init fetches its own downloads; `--default-toolchain none`
    # leaves the choice to the repository's rust-toolchain.toml.
    init = flow.out / "rustup-init"
    download(RUSTUP_INIT_URL, init)
    init.chmod(0o755)
    flow.run("rustup-install", [init, "-y", "--profile", "minimal", "--default-toolchain", "none"])
    cargo = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo") / "bin" / "cargo"
    if not cargo.is_file():
        raise Fail(f"rustup installed no cargo at {cargo}")
    return cargo


def ensure_geode(args, flow):
    """`--geode`, else `geode` on `PATH`, else built from this source tree."""
    if args.geode:
        geode = args.geode
    else:
        geode = shutil.which("geode")
    if not geode:
        cargo = ensure_toolchain(flow)
        env = dict(os.environ)
        cargo_home = Path(cargo).resolve().parent
        env["PATH"] = os.pathsep.join([str(cargo_home), env.get("PATH", "")])
        # Eight parallel rustc processes at most: the sim instances carry
        # 16 or 32 vCPU but only 32 GiB on the smaller row.
        flow.run(
            "cargo-build",
            [cargo, "build", "--release", "-p", "geode-cli", "-j", str(min(8, max(1, os.cpu_count() or 1)))],
            cwd=REPO,
            env=env,
        )
        target = Path(env.get("CARGO_TARGET_DIR") or REPO / "target")
        geode = target / "release" / "geode"
    if not Path(geode).is_file():
        raise Fail(f"no `geode` binary at {geode}")
    version = flow.version("geode-version", [geode, "--version"])
    return geode, version


def bbox_um(layout):
    """Lateral extent of every conductor polygon, in um."""
    xs, ys = [], []
    for c in layout["conductors"]:
        for p in c["polygons"]:
            xs += [pt[0] for pt in p["outer"]]
            ys += [pt[1] for pt in p["outer"]]
    return [min(xs), min(ys), max(xs), max(ys)] if xs else None


# What one attempt generates under `--out`. They are removed when the next
# attempt starts, so a file read or left behind is always this run's: a
# failed run never sits next to a previous run's `dof.txt` or layout.
# (`tools/` is a download cache and the GDS is hash-checked on every run.)
GENERATED = (
    "layout.json", "inductor.msh", "spec.json", "mesh_report.json",
    "check_report.json", "summary.json", "commands.txt", "dof.txt",
    "logs/klayout-version.log", "logs/gmsh-version.log", "logs/geode-version.log",
    "logs/apt-build-essential.log", "logs/rustup-install.log", "logs/cargo-build.log",
    "logs/convert.log", "logs/mesh.log", "logs/check.log",
)


def clear_previous_attempt(out):
    for name in GENERATED:
        (out / name).unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "out"), help="output directory")
    ap.add_argument("--gds", help="a local copy of the GDS (default: download it)")
    ap.add_argument("--sha256", default=GDS_SHA256, help="the sha256 the GDS must have")
    ap.add_argument("--cell", default=TOP_CELL, help="top cell to flatten")
    ap.add_argument("--layermap", default=str(HERE / "inductor_500pH.layermap"))
    ap.add_argument("--stackup", default=str(REPO / "crates/geode-cli/tests/fixtures/sg13g2_becol.stackup.xml"))
    ap.add_argument("--analysis", default="capacitance", choices=["capacitance", "eigen"])
    ap.add_argument("--geode", help="geode binary (default: PATH, else built with cargo)")
    ap.add_argument("--klayout", default="klayout", help="KLayout binary")
    ap.add_argument("--gmsh", help="gmsh binary (default: PATH, else the pinned SDK build)")
    args = ap.parse_args(argv)
    if args.cell == "":
        ap.error("--cell requires a nonempty cell name")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    clear_previous_attempt(out)
    flow = Flow(out)
    summary = {"schema": "geode.ihp-inductor-flow/1", "status": "failed"}
    try:
        gds, source = obtain_gds(args, flow)
        klayout_version = flow.version("klayout-version", [args.klayout, "-v"])
        gmsh, gmsh_version = ensure_gmsh(args, flow)
        geode, geode_version = ensure_geode(args, flow)

        layout = out / "layout.json"
        mesh = out / "inductor.msh"
        spec = out / "spec.json"
        mesh_report = out / "mesh_report.json"
        check_report = out / "check_report.json"
        flow.run(
            "convert",
            [args.klayout, "-b", "-r", CONVERTER, "-rd", f"gds={gds}", "-rd", f"cell={args.cell}",
             "-rd", f"layermap={args.layermap}", "-rd", f"out={layout}"],
        )
        # The converter looks the cell up by exact name and writes nothing
        # (KLayout still exits 0) when it is absent; `layout.json` was
        # cleared at the start, so its presence means this run converted
        # `args.cell`. The free-text `description` is not evidence: a layer
        # map template may override it.
        if not layout.is_file():
            raise Fail(f"conversion wrote no {layout}: cell {args.cell} not found in {gds}; see {flow.logs / 'convert.log'}")
        doc = json.loads(layout.read_text())
        conductors = [c["name"] for c in doc["conductors"]]
        if not conductors:
            raise Fail(f"{layout} has no conductors for cell {args.cell}")
        flow.run(
            "mesh",
            [geode, "mesh", layout, "--stackup", args.stackup, "--analysis", args.analysis,
             "--gmsh", gmsh, "--mesh-out", mesh, "--spec-out", spec, "-o", mesh_report],
        )
        flow.run("check", [geode, "check", spec, "-o", check_report])

        check = json.loads(check_report.read_text())
        m = check.get("mesh", {})
        dof = m.get("n_dofs")
        if check.get("status") != "ok" or not isinstance(dof, int) or dof <= 0 or dof != m.get("n_edges"):
            raise Fail(f"{check_report} reports no edge DOF count: status {check.get('status')!r}, mesh {m}")
        meshed = json.loads(mesh_report.read_text())["mesh"]
        gds_info = {"source": source, "sha256": sha256_of(gds), "top_cell": args.cell}
        if gds_info["sha256"] == GDS_SHA256:
            # Only the pinned file is the IHP example; a custom input
            # records just where it came from and its verified hash.
            gds_info.update(
                repo_chain=f"{IHP_REPO}@{IHP_REV}:{GDS_SUBMODULE} -> {GDS_REPO}@{GDS_REV}",
                path=GDS_PATH,
            )
        summary.update(
            status="ok",
            gds=gds_info,
            tools={"klayout": klayout_version, "gmsh": gmsh_version, "geode": geode_version},
            source_commit=os.environ.get("RS_SOURCE_COMMIT") or None,
            synthetic_head=os.environ.get("RS_SYNTHETIC_HEAD") == "1",
            stackup=os.path.basename(args.stackup),
            analysis=args.analysis,
            layout={"conductors": conductors, "bbox_um": bbox_um(doc), "sha256": sha256_of(layout)},
            mesh={k: meshed[k] for k in ("n_nodes", "n_tets", "n_triangles", "sha256")},
            dof=dof,
        )
    except Fail as e:
        summary["reason"] = str(e)
    except (OSError, ValueError, KeyError, TypeError) as e:
        summary["reason"] = f"{type(e).__name__}: {e}"

    (out / "commands.txt").write_text("".join(f"{c}\n" for c in flow.commands))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["status"] != "ok":
        print(f"FAIL: {summary.get('reason')}", file=sys.stderr)
        return 1
    (out / "dof.txt").write_text(f"{summary['dof']}\n")
    print(f"GEODE DOF (edge count of the mesh): {summary['dof']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
