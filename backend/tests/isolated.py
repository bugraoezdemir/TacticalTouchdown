"""Tests that make a ladder game run in their own process: the ladder's setup (app/ladder/arena.setup) changes the
engine for the whole process (the genes' range, the judgement's wrapper, engine switches), which other tests would
then see."""
import os
import subprocess
import sys

import pytest

CHILD = os.environ.get("FB_ISOLATED") == "1"
inner = pytest.mark.skipif(not CHILD, reason="runs in its own process (see tests/isolated.py)")


def run_in_own_process(path):
    """The test file's own tests in a child pytest; their output if one fails."""
    backend = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.abspath(path)],
                       cwd=backend, env=dict(os.environ, FB_ISOLATED="1"), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
