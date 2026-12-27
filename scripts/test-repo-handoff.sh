#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkout=$(mktemp -d)
trap 'rm -rf -- "$checkout"' EXIT

git -C "$checkout" init --quiet --template=
cp "$repo_root/.gitignore" "$checkout/"
git -C "$checkout" -c core.excludesFile=/dev/null check-ignore -v .claude/handoff.md

hook_dir=.claude/skills/repo/hooks
mkdir -p "$checkout/.agents" "$checkout/$hook_dir"
cp "$repo_root/.agents/hooks.json" "$checkout/.agents/"
cp "$repo_root/$hook_dir/"{guard-agy-bridge,session-start-handoff}.sh "$checkout/$hook_dir/"

note='Sample handoff for the next interactive session'
printf '%s\n' "$note" > "$checkout/.claude/handoff.md"
payload=$(jq -cn --arg cwd "$checkout" '{cwd: $cwd, hookEventName: "SessionStart"}')

cd "$checkout/.agents"
hook=$(jq -er '."repo-skills-handoff" | select(.enabled != false)
  | .SessionStart[] | select(.enabled != false and .type == "command")
  | .command' hooks.json)

LOOM_ROLE='' "$hook" <<< "$payload" | jq -es --arg note "$note" \
    'length == 1 and (.[0].injectSteps[0].systemMessage.systemMessage | contains($note))' >/dev/null
LOOM_ROLE=judge "$hook" <<< "$payload" | jq -es '. == [{}]' >/dev/null
