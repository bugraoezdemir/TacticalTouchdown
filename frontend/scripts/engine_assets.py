"""Gather what the browser build needs into frontend/public/engine: Pyodide, the
packages the engine imports, the two Rust wheels (fb_core and, since v0.1.0, the
engine fb_engine), the game's source with its data (the start minds among it) and
the grip table. Run with the backend venv, from anywhere. Downloads are cached
there and checked against Pyodide's lock file. The wheels come from
backend/fb_core/build_pyodide.sh (the same for fb_engine), copied to each crate's
dist_pyodide folder.
"""
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

PYODIDE = "314.0.7"      # as in build_pyodide.sh
CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/"
CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
NEEDED = ["numpy", "fastapi"]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend" / "public" / "engine"
BACKEND = ROOT / "backend"


def fetch(name: str, sha256: str | None = None) -> None:
    path = OUT / name
    if not path.exists():
        print("download", name)
        urllib.request.urlretrieve(CDN + name, path)
    if sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        path.unlink()
        sys.exit(f"{name}: checksum does not match Pyodide's lock file")


def packages(lock: dict) -> dict:
    """The lock entries of NEEDED and everything they depend on."""
    by_name = {name.lower().replace("_", "-"): entry for name, entry in lock["packages"].items()}
    seen, todo = {}, list(NEEDED)
    while todo:
        name = todo.pop().lower().replace("_", "-")
        if name not in seen:
            seen[name] = by_name[name]
            todo += seen[name].get("depends", [])
    return seen


# The game's source and the data it reads (models and tables, .json). The start minds (task 6.8) are files of their
# own, which only the engine worker loads (a sim worker never makes a game).
SOURCE = (".py", ".json")


def engine_source() -> None:
    with zipfile.ZipFile(OUT / "app.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for folder, dirs, files in os.walk(BACKEND / "app"):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in files:
                if name.endswith(SOURCE):
                    path = Path(folder) / name
                    z.write(path, path.relative_to(BACKEND))


def start_minds() -> list[str]:
    """The start minds gzipped (half the size; app/ladder/startminds.load reads <mode>.pkl.gz)."""
    import gzip

    for old in OUT.glob("start_*"):
        old.unlink()
    names = []
    for path in sorted((BACKEND / "app" / "ladder" / "start").glob("*.pkl")):
        name = path.name + ".gz"
        (OUT / f"start_{name}").write_bytes(gzip.compress(path.read_bytes(), 9, mtime=0))
        names.append(name)
    return names


def grip_table() -> str:
    """The grip table, ready made: building it in the browser would take far
    longer than downloading it. Built as the game builds it (its defaults, then
    the arena's setup, so the H2 settings), in a separate process so this one's
    settings stay clean. Returns the name kinematics looks for."""
    import subprocess

    code = ("import app; from app.ladder import arena as A; A.setup(); "
            "from app.engine import kinematics; kinematics.grip_table(); print(kinematics._table_path())")
    path = Path(subprocess.check_output([sys.executable, "-c", code], cwd=BACKEND, text=True).strip().splitlines()[-1])
    shutil.copy(path, OUT / "grip_table.npy")
    return path.name


def wheel(crate: str) -> str:
    wheels = sorted((BACKEND / crate / "dist_pyodide").glob("*.whl"))
    if not wheels:
        sys.exit(f"no {crate} wheel: build it for Pyodide (backend/fb_core/build_pyodide.sh) and copy it to "
                 f"backend/{crate}/dist_pyodide")
    for old in OUT.glob(f"{crate}-*.whl"):
        old.unlink()
    shutil.copy(wheels[-1], OUT / wheels[-1].name)
    return wheels[-1].name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in CORE:
        fetch(name)
    lock = json.loads((OUT / "pyodide-lock.json").read_text(encoding="utf-8"))
    for entry in packages(lock).values():
        fetch(entry["file_name"], entry["sha256"])
    core, engine = wheel("fb_core"), wheel("fb_engine")
    engine_source()
    for old in OUT.glob("fb_grip_table_*.npy"):
        old.unlink()
    manifest = {"wheel": core, "wheels": [core, engine], "table": grip_table(), "start": start_minds()}
    (OUT / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    total = sum(f.stat().st_size for f in OUT.iterdir())
    print(f"{OUT}: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
