#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkout=$(mktemp -d)
trap 'rm -rf -- "$checkout"' EXIT

git -C "$checkout" init --quiet --template=
cp "$repo_root/.gitignore" "$checkout/"
git -C "$checkout" -c core.excludesFile=/dev/null check-ignore -v .claude/handoff.md

# The Antigravity SessionStart hook stays unwired while Repo Skills copies the
# note's text into a system message, even for a tracked or symlinked note
# (2AMLogic/repo#1606). The Repo Skills installer adds this entry back, so run
# this after a bump and drop the entry until a release carries the fix.
jq -e '[.[] | objects | .SessionStart // empty] == []' \
    "$repo_root/.agents/hooks.json" >/dev/null || {
    echo "FAIL: .agents/hooks.json wires a SessionStart hook (2AMLogic/repo#1606)" >&2
    exit 1
}
