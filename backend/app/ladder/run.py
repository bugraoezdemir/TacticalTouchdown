"""The playable training ladder, v0.1.0 (WS-FB_next39, 2026-12-07): the game's server in ladder mode and the page
(frontend/dist_ladder). The user manages Freiburg's tactics and plays its match each matchday; the rest of the
matchday (the other league games, every club's training, the learning) runs behind it on worker processes.

The game is the one the user played as play_h2 (next38's run_ladder_live.py --h2 of 2026-12-07 evening), now the
default (Workplan task 6.6): app/defaults.py sets every switch that is not set already, in the server and in its
workers, so a plain start plays it; a switch set in the environment wins (0 gives that switch's old behaviour back,
FB_DEFAULTS=0 none of the defaults). The Rust engine in the venv is built with the H2 constants by default.

usage (the venv): python -m app.ladder.run [--league] [--no-browser]   (--league: League mode, saves/league, 8818/8004)   (cwd = backend; ladder_live.bat at the repo's top does it)
State: FB_LADDER_DIR, else <repo>/saves/ladder (state.pkl, games.log; FB_SAVES moves saves). Ports: FB_LADDER_PAGE_PORT and
FB_LADDER_API_PORT, else 8817 and 8003, so it runs beside the next38 games (8814-8816, 8000-8002)."""
import http.server
import os
import subprocess
import sys
import threading
import time
import webbrowser

LEAGUE = "--league" in sys.argv          # League mode (task 6.7): one league of 18; its own saves and ports
if LEAGUE:
    os.environ["TL_MODE"] = "league"
MODE = os.environ.get("TL_MODE", "ladder")
PAGE_PORT = int(os.environ.get("FB_LADDER_PAGE_PORT") or (8818 if MODE == "league" else 8817))
API_PORT = int(os.environ.get("FB_LADDER_API_PORT") or (8004 if MODE == "league" else 8003))
BACKEND = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAGE = os.environ.get("FB_LADDER_PAGE") or os.path.join(os.path.dirname(BACKEND), "frontend", "dist_ladder")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=PAGE, **k)

    def log_message(self, *a):
        pass

    def do_GET(self):
        # the page was built with its server at localhost:8000: on another port, say so in its script as it is served
        if API_PORT != 8000 and self.path.split("?")[0].endswith(".js") and "/assets/" in self.path:
            path = self.translate_path(self.path.split("?")[0])
            if os.path.isfile(path):
                body = open(path, "rb").read().replace(b"http://localhost:8000", f"http://localhost:{API_PORT}".encode())
                self.send_response(200)
                self.send_header("Content-Type", "text/javascript")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    env = dict(os.environ)
    if not env.get("FB_LADDER_DIR"):
        from app.ladder import SAVES
        env["FB_LADDER_DIR"] = os.path.join(SAVES, MODE)
    env["PYTHONPATH"] = BACKEND + os.pathsep + env.get("PYTHONPATH", "")
    print(f"the {'league' if MODE == 'league' else 'training ladder'} (v0.1.0 defaults); game folder",
          env["FB_LADDER_DIR"], flush=True)
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                               "--port", str(API_PORT)], env=env, cwd=BACKEND)
    page = http.server.ThreadingHTTPServer(("127.0.0.1", PAGE_PORT), Quiet)
    threading.Thread(target=page.serve_forever, daemon=True).start()
    print(f"the training ladder: http://127.0.0.1:{PAGE_PORT}/  (server on port {API_PORT})", flush=True)
    if "--no-browser" not in sys.argv:
        time.sleep(4)
        webbrowser.open(f"http://127.0.0.1:{PAGE_PORT}/")
    try:
        server.wait()
    finally:
        page.shutdown()
        if server.poll() is None:
            server.terminate()


if __name__ == "__main__":
    main()
