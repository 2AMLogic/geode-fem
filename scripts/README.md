# scripts/

Repository maintenance scripts used by CI and by the release flow.

| File | Purpose |
|---|---|
| [`version.sh`](version.sh) | Reads and bumps the workspace version. The single source is `[workspace.package].version` in the root `Cargo.toml`; every crate inherits it. Implements the interface `/loom:release` and `/repo:release` expect |
| [`ci-test-coverage.py`](ci-test-coverage.py) | CI guard (issue #785): lists every Cargo integration-test target and fails if no enforced `cargo test` step in `.github/workflows/*.yml` runs it, unless it is allowlisted |
| [`ci-test-coverage-allowlist.txt`](ci-test-coverage-allowlist.txt) | Integration-test targets that intentionally run in no CI workflow, each with a reason |
| [`ci-test-coverage-ignored-allowlist.txt`](ci-test-coverage-ignored-allowlist.txt) | `#[ignore]`d tests that intentionally run in no CI workflow (issue #793) |
| [`aws/geode-worker.sh`](aws/geode-worker.sh) | The AWS worker pool: launch, bootstrap, ssh into, sync results from, stop and cost tagged EC2 workers (`project=geode-fem`) that stop themselves when idle, so heavy builds and solver runs leave the local Mac. Guide: [`aws/README.md`](aws/README.md) |
| [`gds2geode-layout.py`](gds2geode-layout.py) | KLayout batch script (issue #1288): flattens a GDS/OASIS cell (hierarchy and arrays) to `geode mesh` layout JSON v1, given a layer map JSON. Run as `klayout -b -r scripts/gds2geode-layout.py -rd gds=… -rd cell=… -rd layermap=… -rd out=…`; a map entry may omit `z_bottom` / `thickness` (then `geode mesh --stackup` fills them from the stackup layer of the same name) and may set a `net`. Example map `crates/geode-cli/tests/fixtures/gds/two_bars.layermap` (not `.json`, so the `schema` test walker skips it) |
| [`ihp-inductor/`](ihp-inductor/README.md) | The IHP "Inductor 400pH @ 40 GHz" verification of issue #1288: `run_flow.py` takes the example GDS through the converter, `geode mesh --stackup` and `geode check`, and records the commands and the GEODE DOF count; it builds `geode` and installs Gmsh itself, so it runs unchanged as a Spot `repo-script` job. Inputs: [`inductor_500pH.layermap`](ihp-inductor/inductor_500pH.layermap) and the self-authored SG13G2 stackup `crates/geode-cli/tests/fixtures/sg13g2_becol.stackup.xml` |
| [`write-repo-handoff.py`](write-repo-handoff.py) | Publishes a handoff from stdin without replacing a pending note; `--consume` deletes only the note that was read |
| [`test-repo-handoff.sh`](test-repo-handoff.sh) | Checks the Antigravity opt-out and competing handoffs. Pass the path to the pinned Repo Skills `install.sh` to include the reinstall check |
| [`test-repo-update-tools.sh`](test-repo-update-tools.sh) | Runs the published tool-update blocks against interleaved Git worktrees and checks the dirty-tree and Loom reinstall guards |

Usage, from the repository root:

```sh
./scripts/version.sh                    # print the current version
./scripts/version.sh bump minor --tag   # patch | minor | major
./scripts/version.sh set 0.9.0

python3 scripts/ci-test-coverage.py --table       # what the ci-test-coverage workflow runs
python3 scripts/ci-test-coverage.py --self-test
```

When you add a `tests/*.rs` target, wire it into a workflow step or add it to
the allowlist with a reason, or the `ci-test-coverage` workflow fails.
