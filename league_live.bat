@echo off
rem v0.1.0 in the making (WS-FB_next39, 2026-12-07): League mode -- one league of 18 clubs (yours and 17 others),
rem 34 matchdays, no promotion or relegation; the bottom 3 replace 2 players each at the season end. Everything
rem else as in the ladder: the learning, the AI managers, the transfer window with money.
rem The game is saved in saves\league (a new game, season 1, while that folder is empty).
rem Page http://127.0.0.1:8818/  (server 8004), so it runs beside the ladder and your next38 games.
title WS-FB v0.1.0 League (next39)
cd /d "%~dp0backend"
venv\Scripts\python.exe -u -m app.ladder.run --league %*
pause
