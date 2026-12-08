
# v0.1.0 (2026-12-07): the game's default switches, before any module reads them (app/defaults.py)
from app import defaults as _defaults  # noqa: E402

_defaults.apply()
