"""One game in a Web Worker (frontend/src/simWorker.ts): the browser's stand-in for the server's worker processes.
Games and results cross between workers pickled, as they cross between processes on the server.

Two kinds of game:
  - the ladder's (v0.1.0): ("ladder", tag, k, job) -> ("ladder", tag, k, result, error), played by arena.play as the
    server's pool plays it (app/ladder/ladder_live.run_matchday);
  - before the ladder: a MatchSpec -> its MatchResult, by headless.simulate.
"""
from __future__ import annotations

import pickle
from collections.abc import Callable

_ARENA = {}


def _arena():
    """The ladder's arena, set up as a server worker is: the game's defaults (import app), then arena.setup() before
    the engine is imported."""
    if "A" not in _ARENA:
        import app  # noqa: F401
        from app.ladder import arena as A
        A.setup()
        _ARENA["A"] = A
    return _ARENA["A"]


class _LiveScores(dict):
    """Passes each running score on, where the server writes it to a shared dict."""

    def __init__(self, post: Callable[..., None]) -> None:
        super().__init__()
        self.post = post

    def __setitem__(self, key: tuple[int, int], value: tuple[int, int, int]) -> None:
        self.post(key[0], key[1], value[0], value[1], value[2])


def warm() -> None:
    """Load the engine before the first game arrives (the worker calls this once it is up)."""
    _arena()


def run(data, post: Callable[..., None]) -> bytes:
    obj = pickle.loads(data.to_bytes() if hasattr(data, "to_bytes") else data)
    if isinstance(obj, tuple) and obj and obj[0] == "ladder":
        _, tag, k, job = obj
        try:
            r, err = _arena().play(job), None
        except Exception as ex:                       # noqa: BLE001  the engine worker retries the game
            r, err = None, f"{type(ex).__name__}: {ex}"[:300]
        except BaseException as ex:                   # a Rust panic is not an Exception
            if isinstance(ex, (KeyboardInterrupt, SystemExit)):
                raise
            r, err = None, f"{type(ex).__name__}: {ex}"[:300]
        return pickle.dumps(("ladder", tag, k, r, err), protocol=pickle.HIGHEST_PROTOCOL)
    from .engine.tournament import REACTIVE
    return pickle.dumps(simulate(obj, live=_LiveScores(post), reactive=REACTIVE))


def simulate(spec, live, reactive):
    """The game before the ladder (headless.simulate, imported only when such a game comes)."""
    from .engine.headless import simulate as play
    return play(spec, live=live, reactive=reactive)
