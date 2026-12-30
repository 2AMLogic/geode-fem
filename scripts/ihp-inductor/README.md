# IHP "Inductor 400pH @ 40 GHz" verification (issue #1288)

End-to-end run of the open SG13G2 flow (Phase 1b of #1251) on the real
IHP example layout:

    GDS → scripts/gds2geode-layout.py → geode mesh --stackup → geode check

`run_flow.py` runs the four steps and records the exact commands
(`commands.txt`) and the GEODE degree-of-freedom count: the edge DOFs of the
generated mesh, `mesh.n_dofs` of the `geode check` report (`dof.txt`,
`summary.json`). It exits 0 only when every step succeeded and a positive
DOF count was read; `dof.txt` and the `ok` summary are written on that path
alone, so a failed or skipped step is never a pass. Each run first removes
the previous run's generated files from `--out` (`layout.json`, `dof.txt`,
reports, logs), so a rerun in the same directory never reuses them. The
summary names the IHP repository chain only when the input matches the pinned
sha256; any other `--gds` records its own path and hash. Tests:
`python3 scripts/ihp-inductor/test_run_flow.py`: the `RunFlowWithStubTools`
cases need only `python3` (`cargo test -p geode-cli` runs them); the `RunFlow`
cases convert with the real KLayout and need `klayout`.

## Inputs

| File | What it is |
|---|---|
| [`run_flow.py`](run_flow.py) | The flow: identity check, conversion, mesh, check, summaries. Builds `geode` when it is not on `PATH` (installing the Rust toolchain first if the image has none) and downloads the pinned no-X11 Gmsh SDK build when `gmsh` is not on `PATH`, so the same script runs on a worker and as a Spot `repo-script` job (2am#6381) |
| [`inductor_500pH.layermap`](inductor_500pH.layermap) | Layer map for the example cell: the Metal1 ground frame as its own group (listed in `ground`), TopMetal1 + TopVia2 + TopMetal2 on one net `ind`. No z or thickness: `geode mesh --stackup` fills them from the stackup layers of the same names |
| [`../../crates/geode-cli/tests/fixtures/sg13g2_becol.stackup.xml`](../../crates/geode-cli/tests/fixtures/sg13g2_becol.stackup.xml) | Self-authored SG13G2 BEOL stackup in the public gds2palace XML format (thicknesses and z from IHP's own cross-section; sources in its header) |

The GDS itself is never committed. `run_flow.py` downloads it at the pinned
revision and refuses a file whose sha256 differs:

| | |
|---|---|
| Repository chain | `IHP-GmbH/IHP-Open-PDK` @ `e73adb4045731ddec21634146d536380057f6a26`, submodule `ihp-sg13g2/libs.tech/palace` → `VolkerMuehlhaus/gds2palace_ihp_sg13g2` @ `c8abeadc6ef8e4126d82f02a6adfd58c5b893c50` |
| Path | `workflow/inductor_500pH_with_ports.gds` |
| sha256 | `7a9da52bdbfdc0d84eff07d840738678dc648bb0061a9780d5ef6bf5281b4e6f` |
| Top cell | `OctaDiffTap_0n50_N2_w5_s4_d88` (single top cell) |

That is the layout behind the IHP EM simulation docs' example: an octagonal
2-turn spiral whose name encodes 5 µm width, 4 µm spacing and 88 µm
diameter, over a 172 µm Metal1 frame with a 132 µm cutout ("the Metal1
ground cut out underneath the inductor"), two port marks and a floating
center tap. The stackup and the layout it produces are derived facts of
this cell, so neither the GDS nor the mesh is committed; only the numbers
below are.

## Run

On a worker (a venv Gmsh and a built `geode`):

```sh
uv venv .venv && uv pip install --python .venv/bin/python gmsh==4.15.2
cargo build --release -p geode-cli
PATH=.venv/bin:$PATH python3 scripts/ihp-inductor/run_flow.py --geode target/release/geode
```

As a Spot `repo-script` job, from a checkout of the commit (2am
`infra/aws/repo-script-submit.py`; `--wait-for-capacity 600` per the worker
host rules):

```sh
infra/aws/repo-script-submit.py --source-dir <checkout> --commit <sha> \
    --script scripts/ihp-inductor/run_flow.py --output scripts/ihp-inductor/out \
    --image-profile sim --timeout 3000 --max-launch-attempts 2 \
    --repo 2AMLogic/geode-fem --issue 1288 --wait-for-capacity 600 --out <dir>
```

The job lands on the sim image (KLayout 0.30.12), downloads the pinned
no-X11 Gmsh 4.15.2 SDK, installs Rust and builds `geode` from the submitted
tree, then runs the flow. Outputs come back under `<dir>/s00/files/`. The
PyPI `gmsh` wheel is not usable there: its `libgmsh` links the X11 and
OpenGL runtime libraries, which the headless image does not carry (the
first attempt, `rs-20261206T080704Z-d5f37437`, failed on exactly that).

## Result

Spot `repo-script` job `rs-20261206T081216Z-f01f70b2-s00` (2026-12-06,
08:12:54–08:17:59 UTC): one `c7i.4xlarge` Spot instance on the sim image
`ami-09c14f55df4958cbd`, script wall 284 s, exit 0, no retry. It ran the
tree of commit `f01f70b2`; the `geode` reports carry the job's own
synthetic commit as `git_sha`, and `summary.json` records
`source_commit` beside it.

| | |
|---|---|
| Tools | KLayout 0.30.12 (the image), Gmsh `4.15.2-nox` (the pinned SDK), `geode` 0.9.0 built in the job (`cargo build --release -p geode-cli -j 8`) |
| Layout | conductors `Metal1`, `TopMetal1`, `TopVia2`, `TopMetal2`; footprint −42…130 µm in x and y (the 172 µm ground frame) |
| Mesh | 27,648 nodes / 151,936 tets / 12,828 tagged triangles, sha256 `be0fe2439eb49e142a3ee7f626d5c51876881d400714085db06097ac86a42b29` |
| `geode check` | `status: ok`, `mesh.n_edges = mesh.n_dofs = 186002`, `element_order: 1` |
| **GEODE DOF** | **186,002** |

Physical groups of the mesh report: `substrate` 30,174 tets, `epi`
23,420, `oxide` 67,650, `passivation` 12,441, `air` 18,251; `Metal1`
(PEC shell, 5,720 triangles), `ind` (PEC shell: TopMetal2 + TopVia2 +
TopMetal1 on one net, 3,872 triangles), `outer_boundary` (3,236). The
starter spec is the capacitance one: terminal `ind`, ground
`outer_boundary` and `Metal1`.

The same flow on a worker with the same Gmsh build reproduces the mesh
byte for byte (same sha256) and the count; Gmsh 4.13.1 gives 185,996.

The three commands of the flow, as `commands.txt` records them (paths
abbreviated):

```sh
klayout -b -r scripts/gds2geode-layout.py -rd gds=<gds> -rd cell=OctaDiffTap_0n50_N2_w5_s4_d88 \
    -rd layermap=scripts/ihp-inductor/inductor_500pH.layermap -rd out=<out>/layout.json
geode mesh <out>/layout.json --stackup crates/geode-cli/tests/fixtures/sg13g2_becol.stackup.xml \
    --analysis capacitance --gmsh <gmsh> --mesh-out <out>/inductor.msh --spec-out <out>/spec.json \
    -o <out>/mesh_report.json
geode check <out>/spec.json -o <out>/check_report.json
```

For scale: the IHP docs report 231k degrees of freedom for this example in
Palace at order 2 with `refined_cellsize = 3 µm` (135k at 5 µm). GEODE's
number is the edge count of an order-1 mesh at `size_conductor = 3 µm`,
`size_max = 20 µm`: a mesh-size datum for the #1251 Phase 2 comparison,
not an `L` or `Q`.
The Phase 2 `L` / `Q` comparison with Palace is in
[`benchmarks/ihp_inductor_palace/`](../../benchmarks/ihp_inductor_palace/README.md).
