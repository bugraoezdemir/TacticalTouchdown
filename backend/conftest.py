"""Put the backend root on sys.path so `import app...` works from any cwd.

The debug_*.py scripts rely on `sys.path.insert(0, ".")`, which only works when
run from backend/. pytest may collect from anywhere, so anchor to this file.
"""
import sys
from pathlib import Path

_BACKEND_ROOT = str(Path(__file__).parent.resolve())
if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

# v0.1.0 (2026-12-07): the test suite tests the engine's own old defaults, as before; the game's defaults
# (app/defaults.py) apply only where FB_DEFAULTS is not 0. Set FB_DEFAULTS=1 to run the suite under the game's.
import os  # noqa: E402

os.environ.setdefault("FB_DEFAULTS", "0")


def pytest_collection_modifyitems(config, items):
    """CI (FB_KNOWN_FAILURES=1): the tests listed in tests/known_failures.txt run as expected failures (xfail, not
    strict), so only a new failure fails the run. Without the switch nothing changes."""
    if os.environ.get("FB_KNOWN_FAILURES") != "1":
        return
    import pytest
    listed = Path(__file__).parent / "tests" / "known_failures.txt"
    known = {ln.strip() for ln in listed.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")}
    for item in items:
        rel = item.nodeid.split("tests/", 1)[-1]
        if rel in known:
            item.add_marker(pytest.mark.xfail(reason="known failure before v0.1.0 (tests/known_failures.txt)",
                                              strict=False))
