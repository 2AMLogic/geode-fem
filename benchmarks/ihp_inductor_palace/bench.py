"""What run.py, model.py and compare.py must agree on (standard library only)."""
import contextlib
import fcntl
import os

# Every supported mesh level, coarsest first:
# (size on conductors and ports, far-field size), um.
LEVELS = {"L0": (12.0, 80.0), "L1": (6.0, 50.0), "L2": (4.0, 40.0), "L3": (2.7, 30.0), "L4": (1.8, 25.0)}


@contextlib.contextmanager
def publication_lock(directory, operation):
    """flock a result directory: LOCK_EX to change its files, LOCK_SH to read them.

    The lock is on the directory itself, so readers create no file.
    """
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, operation)
        yield
    finally:
        os.close(fd)
