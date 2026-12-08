# Tactical Touchdown

<!-- play:start -->
**Play the latest version, v0.0.9.1: https://bugraoezdemir.github.io/TacticalTouchdown/**

Preview of v0.1.0, still changing: https://bugraoezdemir.github.io/TacticalTouchdown/next/ (updated 2026-12-08). Its games are saved apart from the releases and may not carry over.

Every version keeps its own link, and a game you started in one stays there.

| Version | Released | Play | What's new |
|---|---|---|---|
| v0.0.9.1 (latest) | 2026-11-03 | [play](https://bugraoezdemir.github.io/TacticalTouchdown/v0.0.9.1/) | An 18-team season with your tactics: the first version that runs in the browser. |
<!-- play:end -->

A football simulation where you set your team's tactics and manage it through an 18-team season. Every match, including the ones you don't watch, is played by the full engine.

It runs entirely in your browser, with nothing to install and no account. The first load downloads 12 to 25 MB, depending on the version. A computer works best; phones are not tested yet.

Your game is saved in that browser, so it stays on that device, and clearing the site's data deletes it.

The older version of this game is kept under the tag [`v0.0.1`](https://github.com/bugraoezdemir/TacticalTouchdown/tree/v0.0.1).

## What's here

- `backend/app`: the game engine and its API, in Python
- `backend/fb_core`: the slowest parts of the engine, in Rust
- `frontend`: the game's interface, in React
