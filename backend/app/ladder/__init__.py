"""The training ladder (v0.1.0, 2026-12-07; moved here from backend/scratch/personal): the game's seasons, the clubs'
learning minds and the managers.

  arena        the worker side: one match of two minds on the Rust engine (setup, the wide minds, the records)
  judge_params the judgement's parameters as one vector (the minds' genes)
  tleague      the training league: the minds, the learning step, training and league games on worker processes
  tladder      the ladder of three leagues: seasons, promotion and relegation, the draft, the managers
  ladder_live  the playable ladder behind the game's server (FB_LADDER=1): the user's club and its matchday
  value        the value of the ball (the credit of a player's action)
  run          the launcher: the server and the page (python -m app.ladder.run)

Saved games and headless runs go to SAVES (FB_SAVES, else <repo>/saves), never into the package.
"""
import os

SAVES = os.environ.get("FB_SAVES") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "saves")
