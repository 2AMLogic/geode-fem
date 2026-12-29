#!/usr/bin/env python3
"""Run the `geode` cookbook at element_order 1 and 2 (issue #2067).

Usage: python3 -I run.py --geode BIN --repo CHECKOUT --work EMPTY_DIR
           [--gmsh BIN] [--mem-gb N] [--timeout S] [SPEC:ORDER ...]

Copies the cookbook and its meshes into --work (the committed examples are
never edited), meshes the three layouts, then for every spec and order runs
`geode check` and the solve under a systemd memory cap and GNU time. Linux
only. With no SPEC:ORDER arguments it runs everything.
"""

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path

THREADS = "8"
LAYOUTS = {
    "guard_ring": "capacitance",
    "shielded_microstrip": "inductance",
    "spiral_inductor": "driven",
}
# A `sensitivity` section rides on another analysis.
SENSITIVITY = {
    "capacitance_coax.json": "capacitance",
    "driven_spiral.json": "driven",
    "eigen_box_cavity.json": "eigen",
    "inductance_triax.toml": "inductance",
    "microstrip_strip_width.json": "driven",
}


def specs(examples):
    for kind in (
        "capacitance",
        "driven",
        "eigen",
        "eqs",
        "extract",
        "inductance",
        "sensitivity",
    ):
        for f in sorted((examples / kind).iterdir()):
            if f.suffix in (".json", ".toml") and ".__p" not in f.name:
                command = SENSITIVITY[f.name] if kind == "sensitivity" else kind
                yield f"{kind}/{f.name}", command
    for name, command in LAYOUTS.items():
        yield f"mesh/{name}.spec.json", command


def variant(examples, rel, order):
    """A copy of the spec, beside the original, with `element_order` set."""
    src = examples / rel
    dst = src.with_name(f"{src.stem}.__p{order}{src.suffix}")
    text = src.read_text()
    if src.suffix == ".json":
        spec = json.loads(text)
        spec["element_order"] = order
        dst.write_text(json.dumps(spec, indent=2))
    else:
        text = re.sub(r"(?m)^element_order\s*=.*\n", "", text)
        dst.write_text(f"element_order = {order}\n{text}")
    return dst


def run(a, examples, rel, command, order):
    out = a.work / "out" / f"{rel.replace('/', '__')}.p{order}"
    out.mkdir(parents=True, exist_ok=True)
    spec = variant(examples, rel, order)
    with open(out / "check.json", "w") as o, open(out / "check.err", "w") as e:
        check_rc = subprocess.run(
            [a.geode, "check", spec], check=False, stdout=o, stderr=e, timeout=900
        ).returncode
    # choom: if the host itself runs short, this job is the one killed.
    cmd = [
        "choom",
        "-n",
        "1000",
        "--",
        "systemd-run",
        "--user",
        "--scope",
        "-q",
        "-p",
        f"MemoryMax={a.mem_gb}G",
        "-p",
        "MemorySwapMax=0",
        "/usr/bin/time",
        "-v",
        "-o",
        out / "time.txt",
        "timeout",
        str(a.timeout),
        a.geode,
        command,
        spec,
        "--threads",
        THREADS,
        "-o",
        out / "report.json",
    ]
    if rel == "sensitivity/microstrip_strip_width.json":
        cmd.append("--check-gradient")
    load = os.getloadavg()[0]
    start = time.monotonic()
    with open(out / "run.err", "w") as e:
        rc = subprocess.run(cmd, check=False, stdout=e, stderr=e).returncode
    wall = time.monotonic() - start
    timing = out / "time.txt"
    rss = re.search(
        r"Maximum resident set size \(kbytes\): (\d+)",
        timing.read_text() if timing.exists() else "",
    )
    meta = {
        "spec": rel,
        "order": order,
        "check_rc": check_rc,
        "rc": rc,
        "wall_s": round(wall, 2),
        "rss_kib": int(rss[1]) if rss else None,
        "load_start": round(load, 1),
        "mem_cap_gib": a.mem_gb,
        "host": socket.gethostname(),
        "threads": int(THREADS),
    }
    (out / "meta.json").write_text(json.dumps(meta))
    print(meta, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--geode", required=True, type=Path)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--gmsh", default="gmsh")
    p.add_argument("--mem-gb", type=int, default=32)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("only", nargs="*", metavar="SPEC:ORDER")
    a = p.parse_args()
    a.geode, a.work = a.geode.resolve(), a.work.resolve()

    tree = a.work / "tree" / "crates"
    for part in ("geode-cli/examples", "geode-core/tests/fixtures"):
        if not (tree / part).exists():
            shutil.copytree(a.repo / "crates" / part, tree / part)
    examples = tree / "geode-cli" / "examples"
    for name, command in LAYOUTS.items():
        mesh = examples / "mesh" / name
        if not mesh.with_suffix(".msh").exists():
            subprocess.run(
                [
                    a.geode,
                    "mesh",
                    f"{mesh}.layout.json",
                    "--gmsh",
                    a.gmsh,
                    "--analysis",
                    command,
                    "--mesh-out",
                    f"{mesh}.msh",
                    "--spec-out",
                    f"{mesh}.spec.json",
                    "-o",
                    a.work / f"{name}.mesh.json",
                ],
                check=True,
            )

    for rel, command in specs(examples):
        for order in (1, 2):
            if not a.only or f"{rel}:{order}" in a.only:
                run(a, examples, rel, command, order)


if __name__ == "__main__":
    main()
