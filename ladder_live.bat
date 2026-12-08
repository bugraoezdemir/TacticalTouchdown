@echo off
rem v0.1.0 in the making (WS-FB_next39, 2026-12-07): the training ladder with the game you played as play_h2 as
rem the default -- the new pass decision, aerial physics, momentum 0.6, facing and the blind strike off, the
rem strategy functions with all their parts, every AI club its own profile, the managers' season reviews.
rem The game is saved in saves\ladder (a new game, season 1, while that folder is empty).
rem Page http://127.0.0.1:8817/  (server 8003), so it runs beside your next38 games.
title WS-FB v0.1.0 (next39)
cd /d "%~dp0backend"
venv\Scripts\python.exe -u -m app.ladder.run %*
pause
