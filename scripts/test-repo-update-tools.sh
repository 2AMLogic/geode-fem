#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

lift_block() {
    awk -v needle="$2" '
        /^[[:space:]]*```bash$/ { block = ""; in_block = 1; found = 0; next }
        in_block && /^[[:space:]]*```$/ {
            if (found) { printf "%s", block; exit }
            in_block = 0; next
        }
        in_block { block = block $0 "\n"; if (index($0, needle)) found = 1 }
    ' "$1"
}

refs="$repo_root/.claude/skills/repo/references"
update="$refs/update-tools-update.md"
landing="$refs/update-tools-landing.md"
lift_block "$update" 'mktemp -d /tmp/repo-update-tools.' > "$scratch/allocate"
lift_block "$update" 'RESYNC=(' | sed 's/<tool-root>/.test-tool/g' > "$scratch/bind"
lift_block "$update" '> "<run-dir>/update-tools-dryrun.txt"' > "$scratch/local-modifications"
lift_block "$landing" 'ERROR: %s has uncommitted changes' > "$scratch/before"
lift_block "$landing" 'Stage the updater' > "$scratch/stage"
lift_block "$landing" "Landed on '\$BRANCH' in \$LAND" > "$scratch/commit"
# shellcheck disable=SC2016
lift_block "$update" 'land_common_dir=' | sed 's#<source>/install.sh#"$INSTALLER"#' > "$scratch/reinstall"

for block in allocate bind local-modifications before stage commit reinstall; do
    test -s "$scratch/$block"
    bash -n "$scratch/$block"
done

primary="$scratch/primary"
git init --quiet --template= "$primary"
git -C "$primary" config user.name "Update Test"
git -C "$primary" config user.email "update-test@example.invalid"
mkdir -p "$primary/.test-tool/scripts"
printf 'v1\n' > "$primary/version.txt"
cat > "$primary/.test-tool/scripts/resync-installed.sh" <<'UPDATER'
#!/usr/bin/env bash
set -eu
case "$(git branch --show-current):${1:-}" in
    tooling/a:--dry-run) echo 'would update version.txt'; exit 2 ;;
    tooling/a:) printf 'v2\n' > version.txt ;;
esac
UPDATER
chmod +x "$primary/.test-tool/scripts/resync-installed.sh"
git -C "$primary" add .
git -C "$primary" commit --quiet -m "Seed update fixture"
worktree_a="$scratch/tooling-a"
worktree_b="$scratch/tooling-b"
git -C "$primary" worktree add --quiet -b tooling/a "$worktree_a"
git -C "$primary" worktree add --quiet -b tooling/b "$worktree_b"
# Both invocations allocate from the same parent. Keep the test directories
# under the fixture, whose EXIT trap cleans them up.
sed "s#/tmp/repo-update-tools.#$scratch/repo-update-tools.#" "$scratch/allocate" > "$scratch/test-allocate"
run_a=$(bash "$scratch/test-allocate")
run_b=$(bash "$scratch/test-allocate")

{
    cat "$scratch/bind" "$scratch/local-modifications" "$scratch/before"
    # shellcheck disable=SC2016
    printf '%s\n' '(cd "$LAND" && "${RESYNC[@]}")'
    cat "$scratch/stage"
} > "$scratch/stage-update"

stage_update() {
    sed "s#<run-dir>#$2#g" "$scratch/stage-update" > "$2/run-stage"
    LAND="$1" APPLY="$1" LAND_SHAPE=tooling bash -euo pipefail "$2/run-stage"
}

land_update() {
    sed "s#<run-dir>#$2#g" "$scratch/commit" > "$2/run-commit"
    LAND="$1" APPLY="$1" BRANCH="$3" LAND_SHAPE=tooling CUR=main \
        PROTECTION_SOURCE=branch MSG="Update fixture" bash "$2/run-commit"
}

# Interrupt A after staging. B's no-op runs all the way through landing
# before A reads its changed-file list and commits.
stage_update "$worktree_a" "$run_a"
stage_update "$worktree_b" "$run_b"
test "$run_a" != "$run_b"
test "$(cat "$run_a/update-tools-would-update.txt")" = version.txt
test ! -s "$run_b/update-tools-would-update.txt"
test "$(cat "$run_a/update-tools-changed.txt")" = version.txt
test ! -s "$run_b/update-tools-changed.txt"
land_update "$worktree_b" "$run_b" tooling/b
land_update "$worktree_a" "$run_a" tooling/a
test "$(git -C "$worktree_a" show HEAD:version.txt)" = v2
test "$(git -C "$worktree_b" show HEAD:version.txt)" = v1
test "$(git -C "$primary" show HEAD:version.txt)" = v1
test -z "$(git -C "$worktree_a" status --short)"
echo "PASS: a no-op update cannot suppress another worktree's commit"

# A direct update must not start over local work: an unstaged edit to a file the
# updater rewrites would be lost, and a staged draft would enter its commit.
refuses_dirty() {
    local run
    run=$(bash "$scratch/test-allocate")
    sed "s#<run-dir>#$run#g" "$scratch/stage-update" > "$run/run-stage"
    if LAND="$worktree_a" APPLY="$worktree_a" LAND_SHAPE=tooling \
        bash -euo pipefail "$run/run-stage" > "$run/out" 2>&1; then
        echo "FAIL: a direct update ran over $1" >&2
        exit 1
    fi
    grep -Fq 'has uncommitted changes' "$run/out"
}
head_a=$(git -C "$worktree_a" rev-parse HEAD)
printf 'my edit\n' > "$worktree_a/version.txt"
refuses_dirty "a local edit"
test "$(cat "$worktree_a/version.txt")" = "my edit"
git -C "$worktree_a" checkout --quiet -- version.txt
printf 'draft\n' > "$worktree_a/unrelated-draft"
git -C "$worktree_a" add unrelated-draft
refuses_dirty "a staged draft"
test "$(git -C "$worktree_a" diff --cached --name-only)" = unrelated-draft
test "$(git -C "$worktree_a" rev-parse HEAD)" = "$head_a"
echo "PASS: a direct update preserves local edits and staged drafts"

export INSTALLER="$scratch/install.sh" REINSTALL_LOG="$scratch/reinstall.log"
cat > "$INSTALLER" <<'INSTALLER_SCRIPT'
#!/usr/bin/env bash
printf '%s\n' "$@" > "$REINSTALL_LOG"
INSTALLER_SCRIPT
chmod +x "$INSTALLER"

reinstall() {
    LAND="$1" LAND_SHAPE="$2" bash "$scratch/reinstall"
}

if reinstall "$worktree_a" tooling || reinstall "$worktree_a" feature ||
    FORCE_BRANCH=1 reinstall "$primary" uncommitted; then
    echo "FAIL: Loom reinstall accepted an isolated or linked checkout" >&2
    exit 1
fi
test ! -e "$REINSTALL_LOG"
(cd "$worktree_a" && reinstall "$primary" default)
test "$(tail -n 1 "$REINSTALL_LOG")" = "$primary"
echo "PASS: Loom reinstall refuses linked destinations and targets the selected primary checkout"
