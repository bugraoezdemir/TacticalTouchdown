"""Team kits, and the rule that keeps two sides apart on the pitch.

The user, 2026-11-05: "give each team distinct jerseys with own colour
combinations. Make sure they are distinguishable on the pitch."

Every city has a home kit and a change kit; no two home kits are the same
combination. A shirt colour may repeat (there are only so many colours that
read on a green pitch), so a match checks the two kits it is about to show:
when the away side's colours are too close to the home side's -- measured as a
distance in CIE Lab, the space where equal distances look equally different --
the away side changes. A player is a small disc on the pitch, so what counts is
the colour that fills most of it: the shirt, and for "halves" the trim too.
"""
from __future__ import annotations

import math

from .models import Kit

DEFAULT_HOME_KIT = Kit("#42a5f5", "#1565c0", "plain")
DEFAULT_AWAY_KIT = Kit("#ef5350", "#b71c1c", "plain")

# Two worn kits clash below this Lab distance between their shirts (50 since
# 2026-11-06: at 35, claret against magenta was hard to tell apart).
# ~2.3 is the smallest difference an eye notices side by side; red against
# dark red is ~25, white against light grey ~20, red against blue ~110.
KIT_CLASH_DE = 50.0
# A shirt must also stand off the grass (Pitch.tsx's two stripes).
PITCH_GREENS = ("#2d8a2d", "#319631")
PITCH_CLASH_DE = 30.0

# city -> (home kit, change kit)
CITY_KITS: dict[str, tuple[Kit, Kit]] = {
    "Aachen":     (Kit("#fdd835", "#212121", "plain"),  Kit("#212121", "#fdd835", "plain")),
    "Augsburg":   (Kit("#e53935", "#fafafa", "stripe"), Kit("#fafafa", "#e53935", "plain")),
    "Berlin":     (Kit("#1a237e", "#fafafa", "plain"),  Kit("#fafafa", "#1a237e", "plain")),
    "Bielefeld":  (Kit("#212121", "#fafafa", "stripe"), Kit("#fafafa", "#212121", "plain")),
    "Bochum":     (Kit("#1e88e5", "#fafafa", "halves"), Kit("#fafafa", "#1e88e5", "plain")),
    "Bonn":       (Kit("#7b1e3a", "#81d4fa", "plain"),  Kit("#81d4fa", "#7b1e3a", "plain")),
    "Bremen":     (Kit("#fafafa", "#2e7d32", "stripe"), Kit("#ef6c00", "#fafafa", "plain")),
    "Dortmund":   (Kit("#fb8c00", "#212121", "plain"),  Kit("#212121", "#fb8c00", "plain")),
    "Dresden":    (Kit("#6a1b9a", "#ffca28", "plain"),  Kit("#ffca28", "#6a1b9a", "plain")),
    "Erfurt":     (Kit("#4fc3f7", "#1a237e", "plain"),  Kit("#1a237e", "#4fc3f7", "plain")),
    "Essen":      (Kit("#d81b60", "#fafafa", "plain"),  Kit("#fafafa", "#d81b60", "plain")),
    "Freiburg":   (Kit("#6d4c41", "#ffb74d", "plain"),  Kit("#ffb74d", "#6d4c41", "plain")),
    "Hamburg":    (Kit("#b0bec5", "#c62828", "plain"),  Kit("#c62828", "#b0bec5", "plain")),
    "Hannover":   (Kit("#26c6da", "#212121", "plain"),  Kit("#212121", "#26c6da", "plain")),
    "Karlsruhe":  (Kit("#f48fb1", "#212121", "plain"),  Kit("#212121", "#f48fb1", "plain")),
    "Kassel":     (Kit("#e53935", "#fdd835", "halves"), Kit("#fafafa", "#e53935", "plain")),
    "Kiel":       (Kit("#3949ab", "#fafafa", "stripe"), Kit("#fafafa", "#3949ab", "plain")),
    "Leipzig":    (Kit("#fafafa", "#e53935", "plain"),  Kit("#e53935", "#fafafa", "plain")),
    "Lubeck":     (Kit("#b39ddb", "#4a148c", "plain"),  Kit("#4a148c", "#b39ddb", "plain")),
    "Mainz":      (Kit("#c62828", "#fafafa", "plain"),  Kit("#fafafa", "#c62828", "stripe")),
    "Munster":    (Kit("#37474f", "#4fc3f7", "plain"),  Kit("#4fc3f7", "#37474f", "plain")),
    "Nurnberg":   (Kit("#8b1a1a", "#fafafa", "stripe"), Kit("#fafafa", "#8b1a1a", "plain")),
    "Rostock":    (Kit("#fafafa", "#1a237e", "stripe"), Kit("#1a237e", "#fafafa", "plain")),
    "Stuttgart":  (Kit("#fafafa", "#c62828", "stripe"), Kit("#c62828", "#fafafa", "plain")),
}


def _lab(hex_colour: str) -> tuple[float, float, float]:
    """sRGB "#rrggbb" -> CIE Lab (D65)."""
    rgb = [int(hex_colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883

    def f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 216.0 / 24389.0 else (24389.0 / 27.0 * t + 16.0) / 116.0

    fx, fy, fz = f(x), f(y), f(z)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def colour_distance(a: str, b: str) -> float:
    """CIE76 distance: how different two colours look."""
    return math.dist(_lab(a), _lab(b))


def main_colours(kit: Kit) -> tuple[str, ...]:
    """The colours a player shows on the pitch: only the shirt. The pitch draws
    one solid colour per side (the user, 2026-11-06: stripes, halves and rims
    were too busy), so the trim and pattern only matter off the pitch."""
    return (kit.shirt,)


def kits_clash(a: Kit, b: Kit) -> bool:
    return min(
        colour_distance(x, y) for x in main_colours(a) for y in main_colours(b)
    ) < KIT_CLASH_DE


def kits_for(name: str) -> tuple[Kit, Kit]:
    return CITY_KITS.get(name, (DEFAULT_HOME_KIT, DEFAULT_AWAY_KIT))


def match_kits(home_name: str, away_name: str) -> tuple[Kit, Kit]:
    """(home, away) as worn: home in its home kit; away in its own unless that
    looks like the home side, then its change kit, then plain white or black
    with its colour as trim."""
    home = kits_for(home_name)[0]
    own, change = kits_for(away_name)
    for candidate in (
        own,
        change,
        Kit("#fafafa", own.shirt, "plain"),
        Kit("#212121", own.shirt, "plain"),
        DEFAULT_AWAY_KIT,
    ):
        if not kits_clash(home, candidate):
            return home, candidate
    return home, DEFAULT_AWAY_KIT
