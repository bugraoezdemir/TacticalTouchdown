# Tactical Touchdown

<!-- play:start -->
**Play the latest version, v0.1.0: https://bugraoezdemir.github.io/TacticalTouchdown/**

Every version keeps its own link, and a game you started in one stays there.

| Version | Released | Play | What's new |
|---|---|---|---|
| v0.1.0 (latest) | 2026-12-09 | [play](https://bugraoezdemir.github.io/TacticalTouchdown/v0.1.0/) | Two ways to play: a ladder of 4 leagues with promotion and relegation, or one league of 18. You manage one club over many seasons, with transfers, and every player's mind learns as it goes. |
| v0.0.9.1 | 2026-11-03 | [play](https://bugraoezdemir.github.io/TacticalTouchdown/v0.0.9.1/) | An 18-team season with your tactics: the first version that runs in the browser. |
<!-- play:end -->

Tactical Touchdown is a football simulation. You manage one club: you set its tactics and its strategy, and you buy and sell players in the transfer window between seasons. Every match is played by the full engine, including the ones you do not watch.

Every player has a mind of his own that learns from each match and each training game. The other clubs are run by AI managers, each with its own style, who review their season and change course. Because of this, the clubs change as the seasons go by. A new game does not start from random players: every club starts with the minds from a game that was played over many seasons, in the league it had reached there.

## Two ways to play

- **Ladder:** 24 clubs in 4 leagues of 6. Each league plays home and away, and two clubs go up and two go down each season.
- **League:** 18 clubs in one league, home and away, which makes 34 matchdays a season.

You choose the mode and your club when you start a new game.

## Playing in the browser

The game runs entirely in your browser, with nothing to install and no account. The first load downloads 12 to 25 MB, depending on the version. A computer works best; phones have not been tested yet.

Your game is saved in that browser. It stays on that device, and clearing the site's data deletes it.

## Playing on your own computer

A game on your own computer runs faster than one in the browser. You need Python 3.12 or newer, Rust (stable, from https://rustup.rs) and Node.js 22.

1. Clone the repository and open a terminal in its folder.
2. Make the Python environment and build the engine:

   ```
   python -m venv backend/venv
   backend/venv/Scripts/python -m pip install -r backend/requirements.txt maturin   # macOS and Linux: backend/venv/bin/python
   backend/venv/Scripts/python -m pip install ./backend/fb_engine ./backend/fb_core
   ```

3. Build the game's page:

   ```
   cd frontend
   npm ci
   npx vite build --outDir dist_ladder
   cd ..
   ```

4. Start a game. On Windows, double-click `ladder_live.bat` for the Ladder or `league_live.bat` for the League. On macOS and Linux, run this from the `backend` folder:

   ```
   venv/bin/python -m app.ladder.run            # Ladder, at http://127.0.0.1:8817/
   venv/bin/python -m app.ladder.run --league   # League, at http://127.0.0.1:8818/
   ```

   The page opens in your browser. The game is saved in the `saves` folder (`saves/ladder` or `saves/league`), and it continues from there the next time you start it.

The older version of this game is kept under the tag [`v0.0.1`](https://github.com/bugraoezdemir/TacticalTouchdown/tree/v0.0.1).

## What's here

- `backend/app`: the game: the engine, the learning, the AI managers and the server, in Python
- `backend/fb_engine`: the match engine, in Rust
- `backend/fb_core`: the solvers the game needs beside the engine, in Rust
- `frontend`: the game's page, in React
