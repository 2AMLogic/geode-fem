#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
# git reports physical paths; TMPDIR may go through a symlink.
scratch=$(cd -- "$scratch" && pwd -P)
checkout="$scratch/main"

git init --quiet --template= "$checkout"
git -C "$checkout" config user.name "Handoff Test"
git -C "$checkout" config user.email "handoff-test@example.invalid"

copy_fixture_file() {
    mkdir -p "$checkout/$(dirname "$1")"
    cp "$repo_root/$1" "$checkout/$1"
}

copy_fixture_file .gitignore
copy_fixture_file .agents/hooks.json
copy_fixture_file .repo/resync-ignore
while IFS= read -r pinned; do
    case "$pinned" in ''|\#*) continue ;; esac
    if [[ -f "$repo_root/$pinned" ]]; then
        copy_fixture_file "$pinned"
    fi
done < "$repo_root/.repo/resync-ignore"
git -C "$checkout" add .
git -C "$checkout" commit --quiet -m "Seed handoff fixture"

check_agy_preflight() {
    local runtime_guide="$checkout/.agents/skills/repo/references/handoff-runtimes.md"
    awk '/^```bash$/ { in_block=1; next } in_block && /^```$/ { exit } in_block' \
        "$runtime_guide" > "$scratch/agy-preflight"
    test -s "$scratch/agy-preflight"
    (cd "$checkout" && ANTIGRAVITY_AGENT=1 bash "$scratch/agy-preflight")
    cmp "$repo_root/.agents/hooks.json" "$checkout/.agents/hooks.json"
}

check_agy_preflight

# Optional real install round trip. The installer takes a disposable target.
if [[ $# -eq 1 ]]; then
    if ! bash "$1" -y --no-guard "$checkout" > "$scratch/install.log" 2>&1; then
        cat "$scratch/install.log" >&2
        exit 1
    fi
    check_agy_preflight
    while IFS= read -r pinned; do
        case "$pinned" in ''|\#*) continue ;; esac
        if [[ -f "$repo_root/$pinned" ]]; then
            cmp "$repo_root/$pinned" "$checkout/$pinned"
        else
            test ! -e "$checkout/$pinned"
        fi
    done < "$repo_root/.repo/resync-ignore"
    echo "PASS: copy reinstall preserved the opt-out and pinned procedures"
fi

# Extract the same root selection the published Claude/Codex workflow uses.
awk '/^NOTE_ROOT=/ { in_block=1 }
     in_block && /^```$/ { exit }
     in_block' "$checkout/.claude/commands/repo/handoff.md" > "$scratch/note-root"
test -s "$scratch/note-root"
git -C "$checkout" worktree add --quiet -b handoff-a "$scratch/worktree-a"
git -C "$checkout" worktree add --quiet -b handoff-b "$scratch/worktree-b"

publish() (
    cd "$1"
    # shellcheck disable=SC1091
    source "$scratch/note-root"
    test "$NOTE_ROOT" = "$checkout"
    printf '%s\n' "$2" | python3 "$repo_root/scripts/write-repo-handoff.py" "$NOTE_ROOT"
)

publish "$scratch/worktree-a" "first pending note"
if publish "$scratch/worktree-b" "second note" > "$scratch/collision" 2>&1; then
    echo "FAIL: the second worktree overwrote the pending handoff" >&2
    exit 1
fi
grep -Fq 'already pending' "$scratch/collision"
test "$(cat "$checkout/.claude/handoff.md")" = "first pending note"

rm -- "$checkout/.claude/handoff.md"
publish "$scratch/worktree-a" "concurrent a" > "$scratch/out-a" 2>&1 &
pid_a=$!
publish "$scratch/worktree-b" "concurrent b" > "$scratch/out-b" 2>&1 &
pid_b=$!
status_a=0
status_b=0
wait "$pid_a" || status_a=$?
wait "$pid_b" || status_b=$?
case "$status_a:$status_b" in
    0:1) test "$(cat "$checkout/.claude/handoff.md")" = "concurrent a" ;;
    1:0) test "$(cat "$checkout/.claude/handoff.md")" = "concurrent b" ;;
    *) cat "$scratch/out-a" "$scratch/out-b" >&2; exit 1 ;;
esac
echo "PASS: linked worktree handoffs preserve the first complete note"

# Two sessions are handed the same note; the second cleans up after the first
# one did and a new note arrived. Run each cleanup exactly as the hook printed it.
hook="$repo_root/.claude/skills/repo/hooks/session-start-handoff.sh"
mkdir -p "$checkout/scripts"
cp "$repo_root/scripts/write-repo-handoff.py" "$checkout/scripts/"
deliver() {
    printf '{"source":"startup","cwd":"%s"}' "$1" |
        env -u LOOM_ROLE -u CLAUDE_PROJECT_DIR bash "$hook" |
        jq -r '.hookSpecificOutput.additionalContext' | grep -- ' --consume '
}
rm -- "$checkout/.claude/handoff.md"
publish "$scratch/worktree-a" "note A" > /dev/null
cleanup_a=$(deliver "$scratch/worktree-a")
cleanup_b=$(deliver "$scratch/worktree-b")
bash -c "$cleanup_a"
test ! -e "$checkout/.claude/handoff.md"
bash -c "$cleanup_b" > /dev/null
publish "$scratch/worktree-a" "note B" > /dev/null
if bash -c "$cleanup_b" 2> "$scratch/late"; then
    echo "FAIL: a late reader's cleanup accepted a newer note" >&2
    exit 1
fi
grep -Fq 'different note' "$scratch/late"
test "$(cat "$checkout/.claude/handoff.md")" = "note B"
echo "PASS: a late reader cannot delete the next handoff"
