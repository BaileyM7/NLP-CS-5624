"""Appending lines to a file that several processes write at the same time, e.g. the full run's lanes sharing
started.jsonl, errors.jsonl and llm_usage.jsonl.

Windows emulates append mode by moving to the end of the file and then writing, so two processes can write at the
same offset and one line overwrites the other. Each append here holds an OS lock on a companion `<file>.lock` file,
which is created once and left in place. Readers never touch the lock file, so they are never blocked.
"""
from __future__ import annotations

import sys
from pathlib import Path

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


def append_line(path, text: str) -> None:
    """Append `text` and a newline while holding the file's lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.lock", "a+b") as lock:
        hold(lock)
        try:
            with path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(text + "\n")
        finally:
            release(lock)


def hold(lock) -> None:
    """Wait until this process holds the lock."""
    if sys.platform == "win32":
        lock.seek(0)
        # LK_LOCK retries once a second and gives up after 10 tries; an append takes far less than that
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
    else:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)


def release(lock) -> None:
    if sys.platform == "win32":
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
