#!/usr/bin/env python3
"""Publish a complete handoff note without replacing a pending one."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def ignored(root: Path, path: Path) -> bool:
    result = subprocess.run(
        ["git", "-C", root, "check-ignore", "-q", "--", path], check=False
    )
    return result.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("note_root", type=Path, help="checkout where the note belongs")
    root = parser.parse_args().note_root
    relative_note = Path(".claude/handoff.md")
    note = root / relative_note

    try:
        if note.parent.is_symlink() or not ignored(root, relative_note):
            print(f"Cannot save a handoff at {note}: expected an ignored path.", file=sys.stderr)
            return 1

        note.parent.mkdir(exist_ok=True)
        staged = tempfile.NamedTemporaryFile(dir=note.parent, prefix=".handoff-", delete=False)
        temporary_note = Path(staged.name)
        try:
            with staged:
                if not ignored(root, Path(".claude") / temporary_note.name):
                    print(f"Cannot save a handoff: {temporary_note} is not ignored.", file=sys.stderr)
                    return 1
                shutil.copyfileobj(sys.stdin.buffer, staged)
            os.link(temporary_note, note)
        finally:
            temporary_note.unlink()
    except FileExistsError:
        print(f"A handoff is already pending at {note}. Share the new note in chat.", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"Could not save handoff at {note}: {error}", file=sys.stderr)
        return 1

    print(note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
