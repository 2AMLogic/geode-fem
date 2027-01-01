# `/repo:handoff` — Antigravity CLI and Codex CLI

## Antigravity preflight (step 0)

For `ANTIGRAVITY_AGENT=1`, geode-fem delivers the new note in chat. The
v0.31.17 copy installer skips the Repo Skills hook when its bridge is
gitignored and `.agents/hooks.json` is shared. The repository pins this
procedure and keeps the bridge untracked until a release fixes
[repo#1606](https://github.com/2AMLogic/repo/issues/1606).

Run this read-only check from the repository root:

```bash
git check-ignore -q -- .claude/skills/repo/hooks/guard-agy-bridge.sh &&
  git ls-files --error-unmatch -- .agents/hooks.json >/dev/null &&
  jq -se 'length == 1 and (.[0] | type == "object" and (has("repo-skills-handoff") | not))' \
    .agents/hooks.json >/dev/null
```

A pass selects chat delivery even under `--dry-run`. If the check fails,
restore the repository's bridge ignore rule and shared hook configuration
before restarting Antigravity. If a restored hook entry is present, remove
only `repo-skills-handoff`, preserving the Loom hooks. Keep the Repo Skills
bridge untracked. Recheck before proceeding.

In step 4, print the complete note in the current conversation. In step 5,
ask the operator to copy it before quitting and paste it into the next
session. This path needs neither an on-disk note nor a memory pointer.

## Version check (step 3)

```bash
agy --version                    # Antigravity: no upstream check, so latest is unknown
codex --version                  # Codex
npm view @openai/codex version 2>/dev/null   # latest Codex, if npm is available
```

`agy update` applies any available Antigravity upgrade.

## Codex restart block (step 5)

After step 4 saves the note, quit with `Ctrl+C` or `/exit`, update with
`npm update -g @openai/codex` if an update was available, and relaunch with
`cd <repo-root> && codex`. The next session reads the saved note with
`cat <note-path>` (expand `$NOTE_ROOT/.claude/handoff.md`), then removes it with
`python3 scripts/write-repo-handoff.py <note-root> --consume <digest>` (the digest
the writer printed), never `rm`. For a note
delivered in chat, copy it before quitting and paste it into the next session.
