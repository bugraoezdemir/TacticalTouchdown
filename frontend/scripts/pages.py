"""Publish the browser game on GitHub Pages, one folder per version, and keep the README's Play section in step.

The site (the gh-pages branch, checked out next to the repo as WS-FB_pages):

    /             the latest release (the link that always works)
    /v0.1.0/      every release in its own folder, never changed once published
    /next/        the preview of the version in progress, replaced at each publish
    versions.json the list the README's Play section is written from

    python scripts/pages.py release 0.1.0 --note "What is new"   # /v0.1.0/ and the root
    python scripts/pages.py next 0.1.1 --note "What is coming"   # /next/
    python scripts/pages.py drop-next                            # the preview is gone (after its release)
    python scripts/pages.py readme                               # only the README, from versions.json

Each release line keeps its own save in the browser ("game-0.1" for every 0.1.x, "game-next" for the preview): all
versions share the site's storage, so a game started in one line is neither read nor overwritten by another.
Nothing is committed or pushed: the gh-pages checkout and the README are left for you to commit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SITE = "https://bugraoezdemir.github.io/TacticalTouchdown/"
BASE = "/TacticalTouchdown/"
FRONTEND = Path(__file__).resolve().parents[1]
REPO = FRONTEND.parent
README = REPO / "README.md"
START, END = "<!-- play:start -->", "<!-- play:end -->"
# What a build puts at the root: replaced when a new release becomes the latest (the version folders stay).
ROOT_NAMES = ("index.html", "assets", "engine", "favicon.svg", "icons.svg")


def _pages_dir(arg: str | None) -> Path:
    path = Path(arg) if arg else REPO.parent / "WS-FB_pages"
    if not (path / ".git").exists():
        sys.exit(f"{path} is not a checkout of the gh-pages branch (give it with --pages)")
    return path


def _load(pages: Path) -> dict:
    f = pages / "versions.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"latest": None, "next": None, "releases": []}


def _store(pages: Path, data: dict) -> None:
    (pages / "versions.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _build(out: Path, base: str, save_key: str, label: str) -> None:
    """The browser build with the engine assets of this checkout, for one place on the site."""
    subprocess.run([sys.executable, str(FRONTEND / "scripts" / "engine_assets.py")], check=True, cwd=FRONTEND)
    env = dict(os.environ, VITE_SAVE_KEY=save_key, VITE_GAME_VERSION=label)
    subprocess.run(f'npx tsc -b && npx vite build --mode browser --base={base} --outDir "{out}" --emptyOutDir',
                   shell=True, check=True, cwd=FRONTEND, env=env)
    html = (out / "index.html").read_text(encoding="utf-8")
    if f'src="{base}assets/' not in html:   # e.g. a shell that rewrote the base into a file path
        sys.exit(f"the build in {out} does not load from {base}")


def _today() -> str:
    return dt.date.today().isoformat()


def release(pages: Path, version: str, note: str, force: bool) -> None:
    folder = pages / f"v{version}"
    if folder.exists() and not force:
        sys.exit(f"{folder} exists: a published release does not change (--force to replace it anyway)")
    line = "game-" + ".".join(version.split(".")[:2])
    _build(folder, f"{BASE}v{version}/", line, f"v{version}")
    with tempfile.TemporaryDirectory() as tmp:   # the same build at the root: the latest
        _build(Path(tmp) / "root", BASE, line, f"v{version}")
        for name in ROOT_NAMES:
            old = pages / name
            if old.is_dir():
                shutil.rmtree(old)
            elif old.exists():
                old.unlink()
        for item in (Path(tmp) / "root").iterdir():
            (shutil.copytree if item.is_dir() else shutil.copy2)(item, pages / item.name)
    data = _load(pages)
    data["releases"] = [r for r in data["releases"] if r["version"] != version]
    data["releases"].insert(0, {"version": version, "date": _today(), "note": note})
    data["latest"] = version
    _store(pages, data)
    print(f"v{version}: {SITE}v{version}/ and the root {SITE}")


def next_(pages: Path, version: str, note: str) -> None:
    _build(pages / "next", f"{BASE}next/", "game-next", f"v{version} preview")
    data = _load(pages)
    data["next"] = {"version": version, "date": _today(), "note": note}
    _store(pages, data)
    print(f"preview of v{version}: {SITE}next/")


def drop_next(pages: Path) -> None:
    shutil.rmtree(pages / "next", ignore_errors=True)
    data = _load(pages)
    data["next"] = None
    _store(pages, data)


def play_section(data: dict) -> str:
    """The README's Play section: the latest link first, then the preview, then every version with its own link."""
    lines = [START]
    if data.get("latest"):
        lines.append(f"**Play the latest version, v{data['latest']}: {SITE}**")
    if data.get("next"):
        n = data["next"]
        lines += ["", f"Preview of v{n['version']}, still changing: {SITE}next/ (updated {n['date']}). "
                      "Its games are saved apart from the releases and may not carry over."]
    if data.get("releases"):
        lines += ["", "Every version keeps its own link, and a game you started in one stays there.", "",
                  "| Version | Released | Play | What's new |", "|---|---|---|---|"]
        for r in data["releases"]:
            name = f"v{r['version']}" + (" (latest)" if r["version"] == data.get("latest") else "")
            lines.append(f"| {name} | {r['date']} | [play]({SITE}v{r['version']}/) | {r['note']} |")
    lines.append(END)
    return "\n".join(lines)


def readme(pages: Path) -> None:
    text = README.read_text(encoding="utf-8")
    section = play_section(_load(pages))
    if START in text and END in text:
        head, rest = text.split(START, 1)
        text = head + section + rest.split(END, 1)[1]
    else:   # first time: under the title, so the latest link is the first thing on the page
        title, _, rest = text.partition("\n")
        text = f"{title}\n\n{section}\n{rest}"
    README.write_text(text, encoding="utf-8")
    print(f"{README}: Play section written")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["release", "next", "drop-next", "readme"])
    ap.add_argument("version", nargs="?")
    ap.add_argument("--note", default="")
    ap.add_argument("--pages", help="the gh-pages checkout (default: WS-FB_pages next to the repo)")
    ap.add_argument("--force", action="store_true", help="replace a release folder that is already published")
    a = ap.parse_args()
    pages = _pages_dir(a.pages)
    if a.what in ("release", "next") and not a.version:
        sys.exit("give the version, e.g. 0.1.0")
    if a.what == "release":
        release(pages, a.version.lstrip("v"), a.note, a.force)
    elif a.what == "next":
        next_(pages, a.version.lstrip("v"), a.note)
    elif a.what == "drop-next":
        drop_next(pages)
    readme(pages)


if __name__ == "__main__":
    main()
