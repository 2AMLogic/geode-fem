#!/usr/bin/env python3
"""Publish a handoff note without replacing one, and delete only the note read."""

import argparse
import contextlib
import fcntl
import hashlib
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


@contextlib.contextmanager
def locked(directory: Path):
    """Serialize publication and deletion across every checkout's sessions."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def consume(note: Path, digest: str) -> int:
    """Delete the pending note only if it is still the one with this digest."""
    try:
        with locked(note.parent):
            if not note.is_symlink() and hashlib.sha256(note.read_bytes()).hexdigest() == digest:
                note.unlink()
                return 0
    except FileNotFoundError:
        print(f"The note at {note} was already removed.")
        return 0
    except OSError as error:
        print(f"Could not remove the handoff at {note}: {error}", file=sys.stderr)
        return 1
    print(f"{note} now holds a different note. Leave it in place.", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("note_root", type=Path, help="checkout where the note belongs")
    parser.add_argument("--consume", metavar="SHA256", help="delete the note with this digest")
    args = parser.parse_args()
    root = args.note_root
    relative_note = Path(".claude/handoff.md")
    note = root / relative_note
    if args.consume:
        return consume(note, args.consume)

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
            digest = hashlib.sha256(temporary_note.read_bytes()).hexdigest()
            with locked(note.parent):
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
    print(digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
