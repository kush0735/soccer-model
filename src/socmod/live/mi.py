"""PY Match Insights – "Midnight Pro" layout.

How it switches games instantly: every upcoming game is pre-computed into a hidden data tab
(_PY MI Data: one column per game, one row per value / colour code). The visible tab is a fixed template
whose cells are INDEX() formulas pointing at the column of the game chosen in the dropdown. Colours come
from conditional-format rules that read a hidden mirror of colour codes (columns AF:AZ). The template is
repainted only when its version changes; every run just rewrites the data tab (one write)."""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import model as M
from .config import BY_FD, TZ, tab
from .sheets import Painter, hex_rgb, _a1

log = logging.getLogger(__name__)
VERSION = "mi-midnight-v1"
LAST: dict = {}   # last run's games + tables, mirrored to Supabase by supabase_sync
DATA_TAB = "_MI Data"
MIRROR = 30            # colour-code column = content column + 30 (hidden)
HELPER_C = 63          # BL: row of the chosen game / template version
NCOLS = 64
L0, R0 = 1, 12         # left block cols 1..10, right block 12..21, gap col 11
FULL = (1, 21)

# ---------------------------------------------------------------- palette (Midnight Pro)
P = dict(bg="#0b1220", nav="#070d18", panel="#111a2e", panel2="#0f1729", text="#e5e9f2", muted="#8b97b0", line="#1f2a44",
         head="#17223b", headT="#9fb0d0", foot="#141f36", home="#0e7490", away="#b45309", center="#0f1729", accent="#22d3ee")
TONES = {  # code: (background, text, bold)
    "g2": ("#065f46", "#a7f3d0", True), "g1": ("#064e3b", "#6ee7b7", True), "ev": ("#1e293b", "#cbd5e1", True),
    "b1": ("#4c1d1d", "#fca5a5", True), "b2": ("#7f1d1d", "#fecaca", True), "hard": ("#78350f", "#fde68a", True),
    "soft": ("#0c4a6e", "#bae6fd", True), "info": ("#312e81", "#c7d2fe", True), "lean": ("#0e7490", "#ecfeff", True),
    "home": ("#0e7490", "#ffffff", True), "away": ("#b45309", "#ffffff", True),
    "hm2": ("#0e7490", "#ffffff", True), "hm1": ("#164e63", "#a5f3fc", True), "aw2": ("#b45309", "#ffffff", True), "aw1": ("#713f12", "#fde68a", True),
}
BODY_FONT, HEAD_FONT = "Inter", "Space Grotesk"


class Tpl(Painter):
    """Painter + dynamic slots (formula cells) + font/borders."""

    def __init__(self, sid=-1):
        super().__init__(sid, NCOLS)
        self.slots: list[str] = []

    def font(self, r, c, nr, nc, fam):
        self.reqs.append({"repeatCell": {"range": self._rng(r, c, nr, nc), "cell": {"userEnteredFormat": {"textFormat": {"fontFamily": fam}}},
                                         "fields": "userEnteredFormat.textFormat.fontFamily"}})

    def border(self, r, c, nr, nc, color, side="bottom", style="SOLID_MEDIUM"):
        self.reqs.append({"updateBorders": {"range": self._rng(r, c, nr, nc), side: {"style": style, "colorStyle": {"rgbColor": hex_rgb(color)}}}})

    def box(self, r, c, nc=1, text=None, key=None, nr=1, **fmt):
        """Static text or a dynamic slot (key) in a (merged) box."""
        self.merge(r, c, nr, nc)
        if key is not None:
            i = len(self.slots)
            self.slots.append(key)
            vrow, trow = 2 + 2 * i, 3 + 2 * i
            ref = f"$" + _a1(HELPER_C) + "$1"
            dt = f"'{tab(DATA_TAB)}'!$B$1:$HZ$4000"
            self.put(r, c, f"=INDEX({dt},{vrow},{ref})")
            self.put(r, c + MIRROR, f"=INDEX({dt},{trow},{ref})")
        elif text is not None:
            self.put(r, c, text)
        if fmt:
            self.fmt(r, c, nr, nc, **fmt)


def build_template(nav_links: dict | None = None) -> tuple[Tpl, int]:
    """Returns the painter and the picker row."""
    t = Tpl()
    W = FULL[1] - FULL[0] + 1
    r = 0
    # ---------------- nav bar
    t.fmt(0, 0, 1, 23, bg=P["nav"])
    t.box(0, 1, 4, "⚽  SOCCER MODEL", fg=P["accent"], bold=True, size=13, valign="MIDDLE")
    t.font(0, 1, 1, 4, HEAD_FONT)
    c = 5
    for name in ("Quick Board", "Projections", "Picks", "Match Insights", "Results"):
        gid = (nav_links or {}).get(name)
        txt = f'=HYPERLINK("#gid={gid}","{name}")' if gid is not None and name != "Match Insights" else name
        on = name == "Match Insights"
        t.box(0, c, 2, txt, fg="#e5e9f2" if on else P["muted"], bold=on, size=10, align="CENTER", valign="MIDDLE")
        if on:
            t.border(0, c, 1, 2, P["accent"])
        c += 2
    t.box(0, 16, 6, key="stamp", fg=P["muted"], size=9, align="RIGHT", valign="MIDDLE")
    t.height(0, 40)
    t.height(1, 8)
    # ---------------- hero (left 1-7 home, centre 8-14, right 15-21 away)
    r = 2
    t.fmt(r, 1, 4, 7, bg=P["home"], fg="#ffffff", valign="MIDDLE")
    t.fmt(r, 8, 4, 7, bg=P["center"], fg=P["text"], valign="MIDDLE")
    t.fmt(r, 15, 4, 7, bg=P["away"], fg="#ffffff", valign="MIDDLE")
    t.box(r, 1, 7, "HOME", fg="#cffafe", size=9, bold=True)
    t.box(r, 8, 7, key="mid.top", fg=P["muted"], size=9, align="CENTER", bold=True)
    t.box(r, 15, 7, "AWAY", fg="#ffedd5", size=9, bold=True, align="RIGHT")
    t.box(r + 1, 1, 7, key="h.name", size=26, bold=True)
    t.box(r + 1, 8, 7, key="mid.proj", size=26, bold=True, align="CENTER")
    t.box(r + 1, 15, 7, key="a.name", size=26, bold=True, align="RIGHT")
    t.font(r + 1, 1, 1, 21, HEAD_FONT)
    t.box(r + 2, 1, 7, key="h.sub", fg="#cffafe", size=10)
    t.box(r + 2, 8, 2, key="p.h", align="CENTER", size=11, bold=True, bg=P["home"], fg="#ffffff")
    t.box(r + 2, 10, 3, key="p.d", align="CENTER", size=11, bg="#1e293b", fg="#cbd5e1")
    t.box(r + 2, 13, 2, key="p.a", align="CENTER", size=11, bold=True, bg=P["away"], fg="#ffffff")
    t.box(r + 2, 15, 7, key="a.sub", fg="#ffedd5", size=10, align="RIGHT")
    t.box(r + 3, 1, 7, key="h.form", fg="#cffafe", size=10, bold=True)
    t.box(r + 3, 8, 7, key="mid.call", fg=P["accent"], size=10, bold=True, align="CENTER")
    t.box(r + 3, 15, 7, key="a.form", fg="#ffedd5", size=10, bold=True, align="RIGHT")
    for i, h in enumerate((22, 52, 26, 26)):
        t.height(r + i, h)
    r += 4
    t.height(r, 14); r += 1
    # ---------------- picker
    t.box(r, 1, 3, "SELECT GAME ▾", bg=P["accent"], fg=P["bg"], bold=True, size=10, align="CENTER", valign="MIDDLE")
    t.merge(r, 4, 1, 18)
    t.fmt(r, 4, 1, 18, bg=P["panel2"], fg=P["text"], bold=True, size=11, valign="MIDDLE")
    t.border(r, 1, 1, 21, P["accent"], "top"); t.border(r, 1, 1, 21, P["accent"], "bottom")
    t.border(r, 21, 1, 1, P["accent"], "right")
    pick_row = r
    t.height(r, 34); r += 1
    t.height(r, 10); r += 1
    # ---------------- strips
    for lab, key, toned in (("MODEL", "s.model", False), ("MARKET", "s.market", False), (None, "s.best", True), ("CALLS", "s.calls", False)):
        if toned:
            t.box(r, 1, 3, key="s.best_lab", bg=P["head"], fg=P["headT"], bold=True, size=9, valign="MIDDLE")
        else:
            t.box(r, 1, 3, lab, bg=P["head"], fg=P["headT"], bold=True, size=9, valign="MIDDLE")
        t.box(r, 4, 18, key=key, bg=P["panel"], fg=P["text"], size=10, valign="MIDDLE")
        t.border(r, 1, 1, 21, P["line"], "bottom", "SOLID")
        t.height(r, 26); r += 1
    r = _gap(t, r, 16)

    # ---------------- at a glance (labels in the middle)
    r = _section(t, r, "AT A GLANCE")
    t.box(r, 1, 7, key="gl.hh", bg=P["home"], fg="#ffffff", bold=True, size=9, align="RIGHT", valign="MIDDLE")
    t.box(r, 8, 7, "", bg=P["head"])
    t.box(r, 15, 7, key="gl.ah", bg=P["away"], fg="#ffffff", bold=True, size=9, valign="MIDDLE")
    t.height(r, 26); r += 1
    for i, lab in enumerate(GLANCE_LABELS):
        bg = P["panel2"] if i % 2 else P["panel"]
        t.box(r, 1, 7, key=f"gl.{i}.h", bg=bg, fg=P["text"], align="RIGHT", valign="MIDDLE")
        t.box(r, 8, 7, lab, bg=P["head"], fg=P["muted"], align="CENTER", valign="MIDDLE", size=9)
        t.box(r, 15, 7, key=f"gl.{i}.a", bg=bg, fg=P["text"], valign="MIDDLE")
        t.height(r, 26); r += 1
    r = _gap(t, r, 16)

    # ---------------- recent games
    r = _section(t, r, "RECENT GAMES", "Tbl = opponent's table position · Str = opponent's strength rank · schedule rated by average opponent")
    for kind, title in (("o", "Last 5 overall"), ("hm", "Last 5 at home"), ("aw", "Last 5 away")):
        for side, c0 in (("h", L0), ("a", R0)):
            t.box(r, c0, 10, key=f"rg.{side}.{kind}.t", bg=P["home"] if side == "h" else P["away"], fg="#ffffff", bold=True, size=10, valign="MIDDLE")
            t.font(r, c0, 1, 10, HEAD_FONT)
            for lab, cc, n, al in (("DATE", 0, 1, "LEFT"), ("OPPONENT", 1, 4, "LEFT"), ("TBL", 5, 1, "CENTER"), ("STR", 6, 1, "CENTER"),
                                   ("VENUE", 7, 1, "CENTER"), ("SCORE", 8, 1, "CENTER"), ("RES", 9, 1, "CENTER")):
                t.box(r + 1, c0 + cc, n, lab, bg=P["head"], fg=P["headT"], bold=True, size=8, align=al, valign="MIDDLE")
            for j in range(5):
                rr = r + 2 + j
                bg = P["panel2"] if j % 2 else P["panel"]
                for k, cc, n, al, extra in (("d", 0, 1, "LEFT", dict(fg=P["muted"])), ("opp", 1, 4, "LEFT", dict(bold=True)), ("tbl", 5, 1, "CENTER", {}),
                                            ("str", 6, 1, "CENTER", {}), ("ven", 7, 1, "CENTER", dict(fg=P["muted"])), ("sc", 8, 1, "CENTER", dict(bold=True)),
                                            ("res", 9, 1, "CENTER", dict(bold=True))):
                    t.box(rr, c0 + cc, n, key=f"rg.{side}.{kind}.{j}.{k}", bg=bg, fg=extra.get("fg", P["text"]), bold=extra.get("bold"), align=al, valign="MIDDLE")
            rf = r + 7
            t.box(rf, c0, 4, key=f"rg.{side}.{kind}.rec", bg=P["foot"], fg=P["text"], size=9, valign="MIDDLE")
            t.box(rf, c0 + 4, 4, key=f"rg.{side}.{kind}.avg", bg=P["foot"], fg=P["text"], size=9, valign="MIDDLE")
            t.box(rf, c0 + 8, 2, key=f"rg.{side}.{kind}.lvl", bg=P["foot"], fg=P["text"], size=9, bold=True, align="CENTER", valign="MIDDLE")
        t.height(r, 28); t.height(r + 1, 22)
        for j in range(5):
            t.height(r + 2 + j, 26)
        t.height(r + 7, 26)
        r += 8
        r = _gap(t, r, 12)
    r = _gap(t, r, 6)

    # ---------------- matchup (Area between attack rank and defence)
    r = _section(t, r, "MATCHUP", "attack vs defence both ways · rank 1 = best attack / best defence in the league · edge cell takes the colour of the team it favours")
    for side, c0 in (("h", L0), ("a", R0)):
        t.box(r, c0, 4, key=f"mu.{side}.att", bg=P["home"] if side == "h" else P["away"], fg="#ffffff", bold=True, size=10, valign="MIDDLE")
        t.box(r, c0 + 4, 2, "vs", bg=P["head"], fg=P["headT"], bold=True, align="CENTER", valign="MIDDLE")
        t.box(r, c0 + 6, 4, key=f"mu.{side}.def", bg=P["away"] if side == "h" else P["home"], fg="#ffffff", bold=True, size=10, align="RIGHT", valign="MIDDLE")
        t.font(r, c0, 1, 10, HEAD_FONT)
        for lab, cc, n in (("ATTACK", 0, 2), ("RANK", 2, 1), ("AREA", 3, 2), ("DEFENCE", 5, 2), ("RANK", 7, 1), ("EDGE", 8, 2)):
            t.box(r + 1, c0 + cc, n, lab, bg=P["head"], fg=P["headT"], bold=True, size=8, align="CENTER", valign="MIDDLE")
        for j, (area, _, _) in enumerate(MATCHUP_AREAS):
            rr = r + 2 + j
            bg = P["panel2"] if j % 2 else P["panel"]
            t.box(rr, c0, 2, key=f"mu.{side}.{j}.av", bg=bg, fg=P["text"], bold=True, align="CENTER", valign="MIDDLE")
            t.box(rr, c0 + 2, 1, key=f"mu.{side}.{j}.ar", bg=bg, fg=P["text"], align="CENTER", valign="MIDDLE")
            t.box(rr, c0 + 3, 2, area, bg=P["head"], fg=P["muted"], size=9, align="CENTER", valign="MIDDLE", wrap=True)
            t.box(rr, c0 + 5, 2, key=f"mu.{side}.{j}.dv", bg=bg, fg=P["text"], bold=True, align="CENTER", valign="MIDDLE")
            t.box(rr, c0 + 7, 1, key=f"mu.{side}.{j}.dr", bg=bg, fg=P["text"], align="CENTER", valign="MIDDLE")
            t.box(rr, c0 + 8, 2, key=f"mu.{side}.{j}.e", bg=bg, fg=P["text"], size=9, align="CENTER", valign="MIDDLE", wrap=True)
        t.box(r + 2 + len(MATCHUP_AREAS), c0, 10, key=f"mu.{side}.foot", bg=P["foot"], fg=P["text"], size=9, valign="MIDDLE")
    t.height(r, 28); t.height(r + 1, 22)
    for j in range(len(MATCHUP_AREAS)):
        t.height(r + 2 + j, 32)
    t.height(r + 2 + len(MATCHUP_AREAS), 26)
    r += 3 + len(MATCHUP_AREAS)
    r = _gap(t, r, 16)

    # ---------------- home / away split (labels between Venezia all and Sassuolo away)
    r = _section(t, r, "HOME / AWAY SPLIT", "this season · coloured vs the league average")
    cols = (("sp.hdr.hh", 1, 4), ("sp.hdr.ha", 5, 3), (None, 8, 7), ("sp.hdr.aa", 15, 3), ("sp.hdr.at", 18, 2), ("LEAGUE AVG", 20, 2))
    for k, c0, n in cols:
        if k is None:
            t.box(r, c0, n, "THIS SEASON", bg=P["head"], fg=P["headT"], bold=True, size=8, align="CENTER", valign="MIDDLE")
        elif k.startswith("sp."):
            t.box(r, c0, n, key=k, bg=P["head"], fg=P["headT"], bold=True, size=8, align="CENTER", valign="MIDDLE", wrap=True)
        else:
            t.box(r, c0, n, k, bg=P["head"], fg=P["headT"], bold=True, size=8, align="CENTER", valign="MIDDLE")
    t.height(r, 30); r += 1
    for i, (lab, _, _) in enumerate(SPLIT_ROWS):
        bg = P["panel2"] if i % 2 else P["panel"]
        for k, c0, n in (("hh", 1, 4), ("ha", 5, 3), (None, 8, 7), ("aa", 15, 3), ("at", 18, 2), ("lg", 20, 2)):
            if k is None:
                t.box(r, c0, n, lab, bg=P["head"], fg=P["muted"], size=9, align="CENTER", valign="MIDDLE")
            else:
                dim = k in ("ha", "at", "lg")
                t.box(r, c0, n, key=f"sp.{i}.{k}", bg=bg, fg=P["muted"] if dim else P["text"], bold=not dim, align="CENTER", valign="MIDDLE")
        t.height(r, 26); r += 1
    r = _gap(t, r, 16)

    # ---------------- skill ratings (skill in the middle)
    r = _section(t, r, "SKILL RATINGS", "0-100 vs the rest of the league · 50 = average · higher = better (tempo: higher = more open games)")
    t.box(r, 1, 6, key="sk.hh", bg=P["home"], fg="#ffffff", bold=True, size=9, align="RIGHT", valign="MIDDLE")
    t.box(r, 7, 1, "", bg=P["home"])
    t.box(r, 8, 7, "SKILL", bg=P["head"], fg=P["headT"], bold=True, size=8, align="CENTER", valign="MIDDLE")
    t.box(r, 15, 1, "", bg=P["away"])
    t.box(r, 16, 6, key="sk.ah", bg=P["away"], fg="#ffffff", bold=True, size=9, valign="MIDDLE")
    t.height(r, 26); r += 1
    for i, lab in enumerate(SKILL_LABELS):
        bg = P["panel2"] if i % 2 else P["panel"]
        t.box(r, 1, 6, key=f"sk.{i}.hm", bg=bg, fg=P["text"], align="RIGHT", valign="MIDDLE")
        t.box(r, 7, 1, key=f"sk.{i}.hp", bg=bg, fg=P["text"], bold=True, size=12, align="CENTER", valign="MIDDLE")
        t.box(r, 8, 7, lab, bg=P["head"], fg=P["muted"], size=9, align="CENTER", valign="MIDDLE")
        t.box(r, 15, 1, key=f"sk.{i}.ap", bg=bg, fg=P["text"], bold=True, size=12, align="CENTER", valign="MIDDLE")
        t.box(r, 16, 6, key=f"sk.{i}.am", bg=bg, fg=P["text"], valign="MIDDLE")
        t.height(r, 26); r += 1
    r = _gap(t, r, 16)

    # ---------------- head to head
    r = _section(t, r, "HEAD TO HEAD", "league meetings in the loaded history (newest first)")
    t.box(r, 1, 21, key="h2.sum", bg=P["foot"], fg=P["text"], bold=True, valign="MIDDLE")
    t.height(r, 28); r += 1
    for lab, c0, n, al in (("DATE", 1, 3, "LEFT"), ("HOME", 4, 5, "RIGHT"), ("SCORE", 9, 5, "CENTER"), ("AWAY", 14, 5, "LEFT"), ("WINNER", 19, 3, "CENTER")):
        t.box(r, c0, n, lab, bg=P["head"], fg=P["headT"], bold=True, size=8, align=al, valign="MIDDLE")
    t.height(r, 22); r += 1
    for j in range(6):
        bg = P["panel2"] if j % 2 else P["panel"]
        for k, c0, n, al, b in (("d", 1, 3, "LEFT", False), ("hm", 4, 5, "RIGHT", True), ("sc", 9, 5, "CENTER", True), ("aw", 14, 5, "LEFT", True), ("w", 19, 3, "CENTER", True)):
            t.box(r, c0, n, key=f"h2.{j}.{k}", bg=bg, fg=P["muted"] if k == "d" else P["text"], bold=b, align=al, valign="MIDDLE")
        t.height(r, 24); r += 1
    r = _gap(t, r, 16)
    # ---------------- legend
    c = 1
    for code, txt in (("g2", "Much better"), ("g1", "Better"), ("ev", "Average / even"), ("b1", "Worse"), ("b2", "Much worse"),
                      ("hard", "Top-6 opponent"), ("soft", "Bottom-6 opponent")):
        bg, fg, _ = TONES[code]
        t.box(r, c, 3, txt, bg=bg, fg=fg, bold=True, size=9, align="CENTER", valign="MIDDLE")
        c += 3
    t.height(r, 24); r += 2
    t.box(r, 1, 21, "Data: football-data.co.uk results, shots and corners (xG estimated from shots when Understat is unavailable), "
          "SportsGameOdds / The Odds API prices, model ratings. No AI summary.", fg=P["muted"], size=8, italic=True, valign="MIDDLE")
    r += 2
    t.row = r
    # base colours / fonts first (prepended so later formats win)
    base = [{"repeatCell": {"range": t._rng(0, 0, r + 30, 23), "cell": {"userEnteredFormat": {
        "backgroundColor": hex_rgb(P["bg"]), "textFormat": {"foregroundColor": hex_rgb(P["text"]), "fontFamily": BODY_FONT, "fontSize": 10},
        "verticalAlignment": "MIDDLE"}}, "fields": "userEnteredFormat.backgroundColor,userEnteredFormat.textFormat,userEnteredFormat.verticalAlignment"}}]
    t.reqs = base + t.reqs
    widths = [24] + [62] * 10 + [22] + [62] * 10 + [24]
    t.widths(widths)
    return t, pick_row


def _gap(t, r, h):
    t.height(r, h)
    return r + 1


def _section(t, r, title, sub=""):
    t.box(r, 1, 6, title, fg=P["accent"], bold=True, size=12, valign="BOTTOM")
    t.font(r, 1, 1, 6, HEAD_FONT)
    if sub:
        t.box(r, 7, 15, sub, fg=P["muted"], size=9, valign="BOTTOM")
    t.border(r, 1, 1, 21, P["line"], "bottom", "SOLID_MEDIUM")
    t.height(r, 30)
    t.height(r + 1, 8)
    return r + 2


GLANCE_LABELS = ["Table position", "Strength rank (ratings)", "Form (last 5, newest first)", "Goals last 5 (for - against)",
                 "Opponents faced, last 5 (avg table pos)", "Scored vs expected (opp-adjusted)", "Conceded vs expected (opp-adjusted)"]
MATCHUP_AREAS = [("Chance quality (xG)", "xgf", "xga"), ("Shots / game", "sh", "sha"), ("On target / game", "sot", "sota"),
                 ("Finishing vs keeper", "fin", "sv"), ("Goals / game", "gf", "ga"), ("Corners / game", "cor", "cora")]
SPLIT_ROWS = [("Games", "gp", None), ("Record (W-D-L)", "wdl", None), ("Points per game", "ppg", True), ("Goals scored / game", "gf", True),
              ("Goals conceded / game", "ga", False), ("Chances created (xG) / game", "xgf", True), ("Chances allowed (xG) / game", "xga", False),
              ("Over 2.5 goals", "o25", None), ("Both teams scored", "btts", None), ("Clean sheets", "cs", True)]
SKILLS = [  # label, metric, higher better (None = neutral), meaning
    ("Attack (chance quality)", "xgf", True, lambda v: f"{v:.2f} xG/game"),
    ("Shot volume", "sh", True, lambda v: f"{v:.1f} shots/game"),
    ("Shooting accuracy", "acc", True, lambda v: f"{v * 100:.0f}% on target"),
    ("Finishing", "fin", True, lambda v: f"{v * 100:+.0f}% goals vs xG"),
    ("Defence (chances allowed)", "xga", False, lambda v: f"{v:.2f} xG against/game"),
    ("Shots allowed", "sha", False, lambda v: f"{v:.1f} shots against/game"),
    ("Goalkeeping (save %)", "sv", True, lambda v: f"{v * 100:.0f}% of shots on target saved"),
    ("Control (shot share)", "ctl", True, lambda v: f"{v * 100:.0f}% of shots in their games"),
    ("Set-piece threat", "cor", True, lambda v: f"{v:.1f} corners/game"),
    ("Discipline", "cards", False, lambda v: f"{v:.1f} card pts/game"),
    ("Game tempo", "tempo", None, lambda v: f"{v:.1f} total shots/game"),
]
SKILL_LABELS = [s[0] for s in SKILLS]


# ---------------------------------------------------------------- facts
def _nz(x, alt):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), x, alt)


def _team_rows(cur: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game with own/against stats."""
    xh = _nz(cur.xgh if "xgh" in cur else np.nan, cur.hg); xa = _nz(cur.xga if "xga" in cur else np.nan, cur.ag)
    base = dict(date=cur.date.values, season=cur.season.values)
    h = pd.DataFrame({**base, "team": cur.home.values, "opp": cur.away.values, "venue": "H", "gf": cur.hg.values, "ga": cur.ag.values,
                      "xgf": xh, "xga": xa, "sh": cur.hs.values, "sha": cur.as_.values, "sot": cur.hst.values, "sota": cur.ast.values,
                      "cor": cur.hc.values, "cora": cur.ac.values, "cards": (cur.hy + 2.5 * cur.hr.fillna(0)).values})
    a = pd.DataFrame({**base, "team": cur.away.values, "opp": cur.home.values, "venue": "A", "gf": cur.ag.values, "ga": cur.hg.values,
                      "xgf": xa, "xga": xh, "sh": cur.as_.values, "sha": cur.hs.values, "sot": cur.ast.values, "sota": cur.hst.values,
                      "cor": cur.ac.values, "cora": cur.hc.values, "cards": (cur.ay + 2.5 * cur.ar.fillna(0)).values})
    return pd.concat([h, a], ignore_index=True)


def _agg(tr: pd.DataFrame) -> dict:
    n = len(tr)
    if not n:
        return dict(gp=0)
    w = int((tr.gf > tr.ga).sum()); d = int((tr.gf == tr.ga).sum())
    m = lambda c: float(np.nanmean(tr[c])) if tr[c].notna().any() else np.nan
    o = dict(gp=n, w=w, d=d, l=n - w - d, ppg=(3 * w + d) / n, gf=tr.gf.mean(), ga=tr.ga.mean(), xgf=m("xgf"), xga=m("xga"),
             sh=m("sh"), sha=m("sha"), sot=m("sot"), sota=m("sota"), cor=m("cor"), cora=m("cora"), cards=m("cards"),
             o25=float(((tr.gf + tr.ga) > 2.5).mean()), btts=float(((tr.gf > 0) & (tr.ga > 0)).mean()), cs=float((tr.ga == 0).mean()))
    sh, sha, sot, sota = (np.nansum(tr[c]) for c in ("sh", "sha", "sot", "sota"))
    o["acc"] = sot / sh if sh else np.nan
    o["fin"] = tr.gf.sum() / np.nansum(tr.xgf) - 1 if np.nansum(tr.xgf) > 0 else np.nan
    o["sv"] = 1 - tr.ga.sum() / sota if sota else np.nan
    o["ctl"] = sh / (sh + sha) if (sh + sha) else np.nan
    o["tempo"] = (sh + sha) / n if n else np.nan
    return o


H2H_LEAGUES = {"SP1"}   # La Liga ranks ties on head-to-head during the season; Serie A tables (like EPL / Bundesliga / Ligue 1) use goal difference, then goals scored


def _standings(cur: pd.DataFrame, tab_: dict, h2h_first: bool) -> list:
    """Official-style ordering: points, then (La Liga) the head-to-head mini-league among the tied teams,
    then goal difference, then goals scored."""
    base = lambda t: (-tab_[t][1], -tab_[t][3])
    out = []
    for pts in sorted({v[0] for v in tab_.values()}, reverse=True):
        grp = [t for t in tab_ if tab_[t][0] == pts]
        if len(grp) > 1 and h2h_first:
            m = cur[cur.home.isin(grp) & cur.away.isin(grp) & cur.hg.notna()]
            mp = {t: [0, 0] for t in grp}
            for x in m.itertuples():
                for a, b, ga, gb in ((x.home, x.away, x.hg, x.ag), (x.away, x.home, x.ag, x.hg)):
                    mp[a][0] += 3 if ga > gb else 1 if ga == gb else 0
                    mp[a][1] += ga - gb
            grp.sort(key=lambda t: (-mp[t][0], -mp[t][1]) + base(t))
        else:
            grp.sort(key=base)
        out += grp
    return out


class League:
    def __init__(self, hist: pd.DataFrame, lg: str, day: int):
        g = hist[hist.lg == lg].sort_values("date")
        self.all = g
        cur = g[g.season == g.season.max()]
        if len(cur) < 30:
            cur = g[g.day >= day - 365]
        self.cur = cur
        self.tr = _team_rows(cur)
        teams = sorted(set(cur.home) | set(cur.away))
        self.n = len(teams)
        self.stats = {t: _agg(self.tr[self.tr.team == t]) for t in teams}
        self.lg_avg = _agg(self.tr)
        # league table
        tab_ = {t: (3 * s["w"] + s["d"], (s["gf"] - s["ga"]) * s["gp"], s["gp"], s["gf"] * s["gp"]) for t, s in self.stats.items()}
        order = _standings(cur, tab_, h2h_first=lg in H2H_LEAGUES)
        self.table = {t: dict(rank=i + 1, pts=tab_[t][0], gd=int(round(tab_[t][1])), gp=tab_[t][2]) for i, t in enumerate(order)}
        # strength (market ratings): net goals/game vs an average team on neutral ground
        self.mu = self.hfa = None
        self.att, self.de, self.net, self.srank = {}, {}, {}, {}
        self.pnet, self.prank = {}, {}
        try:
            allteams = pd.Index(sorted(set(g.home) | set(g.away)))
            fit = M._fit_components(g, day, int(g.season.max()), allteams)
            if fit is not None:
                mu, hfa, att, de = fit[0][:4]
                self.mu, self.hfa = float(mu), float(hfa)
                for i, t in enumerate(allteams):
                    self.att[t], self.de[t] = float(att[i]), float(de[i])
                    self.net[t] = float(np.exp(mu + hfa / 2 + att[i]) - np.exp(mu + hfa / 2 - de[i]))
                rk = sorted([t for t in teams if t in self.net], key=lambda t: -self.net[t])
                self.srank = {t: i + 1 for i, t in enumerate(rk)}
            if fit is not None and fit[1] is not None:   # performance (xG) ratings: what the shots say, no market input
                mu2, hfa2, att2, de2 = fit[1][:4]
                self.pnet = {t: float(np.exp(mu2 + hfa2 / 2 + att2[i]) - np.exp(mu2 + hfa2 / 2 - de2[i])) for i, t in enumerate(allteams)}
                rk2 = sorted([t for t in teams if t in self.pnet], key=lambda t: -self.pnet[t])
                self.prank = {t: i + 1 for i, t in enumerate(rk2)}
        except Exception as e:  # ratings are a nice-to-have here
            log.warning("MI strength fit failed for %s: %s", lg, e)
        # ranks (1 = best) for matchup metrics
        self.rank = {}
        better = dict(xgf=True, sh=True, sot=True, fin=True, gf=True, cor=True, xga=False, sha=False, sota=False, sv=True, ga=False, cora=False)
        for k, hb in better.items():
            vals = {t: s.get(k, np.nan) for t, s in self.stats.items() if np.isfinite(s.get(k, np.nan))}
            o = sorted(vals, key=lambda t: -vals[t] if hb else vals[t])
            self.rank[k] = {t: i + 1 for i, t in enumerate(o)}
        # skill percentiles
        self.pct = {}
        for lab, k, hb, _ in SKILLS:
            vals = {t: s.get(k, np.nan) for t, s in self.stats.items()}
            ok = {t: v for t, v in vals.items() if np.isfinite(v)}
            arr = np.array(list(ok.values()))
            for t, v in ok.items():
                below = (arr < v).sum() + 0.5 * ((arr == v).sum() - 1)
                p = below / max(1, len(arr) - 1) * 100
                if hb is False:
                    p = 100 - p
                self.pct[(t, k)] = int(round(p))

    def exp_goals(self, team, opp, home: bool):
        if self.mu is None or team not in self.att or opp not in self.de:
            return np.nan
        return float(np.exp(self.mu + (self.hfa if home else 0) + self.att[team] - self.de[opp]))

    def games(self, team, venue=None, n=5):
        g = self.all
        m = (g.home == team) | (g.away == team)
        if venue == "H":
            m = g.home == team
        elif venue == "A":
            m = g.away == team
        out = []
        for x in g[m & g.hg.notna()].sort_values("date", ascending=False).head(n).itertuples():
            h = x.home == team
            gf, ga = (int(x.hg), int(x.ag)) if h else (int(x.ag), int(x.hg))
            opp = x.away if h else x.home
            out.append(dict(date=pd.Timestamp(x.date), opp=opp, h=h, gf=gf, ga=ga, res="W" if gf > ga else "D" if gf == ga else "L",
                            tbl=self.table.get(opp, {}).get("rank"), str=self.srank.get(opp),
                            xf=self.exp_goals(team, opp, h), xa=self.exp_goals(opp, team, not h)))
        return out


def _ord(n):
    if n is None:
        return "—"
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _rel(x, avg, hb):
    if hb is None or not np.isfinite(x) or not avg or not np.isfinite(avg):
        return ""
    rel = (x - avg) / avg if hb else (avg - x) / avg
    return "g2" if rel > .2 else "g1" if rel > .06 else "b2" if rel < -.2 else "b1" if rel < -.06 else ""


def _skill_tone(p, neutral):
    if p is None:
        return ""
    if neutral:
        return "info"
    return "g2" if p >= 70 else "g1" if p >= 55 else "ev" if p >= 45 else "b1" if p >= 30 else "b2"


def _skill_label(p, neutral):
    if neutral:
        return "Very open" if p >= 70 else "Open" if p >= 55 else "Average" if p >= 45 else "Tight" if p >= 30 else "Very tight"
    return "Elite" if p >= 85 else "Strong" if p >= 70 else "Above avg" if p >= 55 else "Average" if p >= 45 else "Below avg" if p >= 30 else "Weak"


def _f(x, d=2, pct=False, sign=False):
    if x is None or not np.isfinite(x):
        return "—"
    if pct:
        return f"{x * 100:+.0f}%" if sign else f"{x * 100:.0f}%"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def game_slots(LG: League, g: dict, stamp: str) -> tuple[str, dict]:
    """All slot values for one game: {key: (value, tone)} and the dropdown label."""
    f, c, mk = g["f"], g["calls"], g["mk"]
    H, A = f.home, f.away
    n = LG.n
    ko = pd.Timestamp(f.kickoff).tz_convert(TZ)
    lgc = BY_FD[f.lg]
    label = f"{lgc.code} · {ko.strftime('%a %-m/%-d %-I:%M %p')} · {H} vs {A}"
    S = {}

    def put(k, v, tone=""):
        S[k] = ("" if v is None else str(v), tone)

    put("stamp", f"Updated {stamp} · refreshes every 20 min")
    put("mid.top", f"{lgc.name.upper()} · {ko.strftime('%a %-m/%-d · %-I:%M %p').upper()} ET")
    put("h.name", H); put("a.name", A)
    put("mid.proj", f"{g['lh']:.2f} – {g['la']:.2f}")
    put("p.h", f"{H} {c['pH']:.0%}"); put("p.d", f"Draw {c['pD']:.0%}"); put("p.a", f"{A} {c['pA']:.0%}")
    put("mid.call", c["winner_call"] if c["tier"] == "NO CLEAR WINNER" else f"{c['tier'].title()} · {c['winner_call']}")
    for side, t in (("h", H), ("a", A)):
        tb = LG.table.get(t, {})
        put(f"{side}.sub", f"{'Home' if side == 'h' else 'Away'} · {_ord(tb.get('rank'))} of {n} · {tb.get('pts', '—')} pts · GD {tb.get('gd', 0):+d}")
        last5 = LG.games(t)
        put(f"{side}.form", "Form  " + " ".join(m["res"] for m in last5))
    # ---- strips
    fa = c.get("fair_ah"); ft = c.get("fair_tot")
    fair = (f"   ·   fair {H} {'+' if fa > 0 else ''}{fa:g}, total {ft:g}" if fa is not None and ft is not None and np.isfinite(fa) and np.isfinite(ft) else "")
    put("s.model", f"{H} {c['pH']:.0%}  ·  Draw {c['pD']:.0%}  ·  {A} {c['pA']:.0%}   ·   projected {g['lh']:.2f} – {g['la']:.2f}{fair}")
    if np.isfinite(mk.get("pH", np.nan) if mk else np.nan):
        imp = f"   ·   implied {mk['mk_lh']:.2f} – {mk['mk_la']:.2f}" if np.isfinite(mk.get("mk_lh", np.nan)) else ""
        put("s.market", f"{H} {mk['pH']:.0%}  ·  Draw {mk['pD']:.0%}  ·  {A} {mk['pA']:.0%}{imp}   ({mk.get('sharp', '')})")
    else:
        put("s.market", "No market prices yet")
    bb = c.get("best_bet")
    if bb and bb["label"] in ("BET", "LEAN"):
        put("s.best_lab", f"BEST BET · {bb['label']}", "g2" if bb["label"] == "BET" else "lean")
        put("s.best", f"{bb['pick']} at {bb['am']} ({bb['book']})   ·   EV {bb['ev'] * 100:+.1f}%   ·   score {bb['score']:.1f}   ·   "
                      f"model {bb['p_model']:.0%} vs market {bb['p_market']:.0%}")
    else:
        put("s.best_lab", "BEST BET · PASS", "ev")
        put("s.best", "No bet clears the EV bar" if bb else "No line yet")
    calls = [f"Winner: {c['winner_call']}" if c["tier"] == "NO CLEAR WINNER" else f"Winner: {c['winner_call']} ({c['tier'].title()})"]
    if c.get("ah_call"):
        calls.append(f"Spread (projection only): {c['ah_call']} · {c['ah_p']:.0%}")
    if c.get("tot_call"):
        calls.append(f"Total: {c['tot_call']} · {c['tot_p']:.0%}")
    put("s.calls", "   ·   ".join(calls))
    # ---- at a glance
    put("gl.hh", f"{H.upper()} (HOME)"); put("gl.ah", f"{A.upper()} (AWAY)")
    for side, t, home in (("h", H, True), ("a", A, False)):
        tb = LG.table.get(t, {}); s5 = LG.games(t)
        rk = tb.get("rank")
        put(f"gl.0.{side}", f"{_ord(rk)} of {n} · {tb.get('pts', '—')} pts · GD {tb.get('gd', 0):+d}",
            "" if rk is None else "g1" if rk <= n / 4 else "b1" if rk > n * 3 / 4 else "")
        sr = LG.srank.get(t)
        put(f"gl.1.{side}", f"{_ord(sr)} · net {LG.net.get(t, np.nan):+.2f} goals/game" if sr else "—",
            "" if sr is None else "g1" if sr <= n / 4 else "b1" if sr > n * 3 / 4 else "")
        pts = sum(3 if m["res"] == "W" else 1 if m["res"] == "D" else 0 for m in s5)
        put(f"gl.2.{side}", " ".join(m["res"] for m in s5) + f" · {pts} pts", "g1" if pts >= 10 else "b1" if pts <= 4 else "")
        gf = sum(m["gf"] for m in s5); ga = sum(m["ga"] for m in s5)
        put(f"gl.3.{side}", f"{gf} - {ga}", "g1" if gf - ga >= 3 else "b1" if gf - ga <= -3 else "")
        tb5 = [m["tbl"] for m in s5 if m["tbl"]]
        avg = float(np.mean(tb5)) if tb5 else np.nan
        lvl = _sched(avg, n)
        put(f"gl.4.{side}", f"{avg:.1f} · {lvl.lower()} run" if np.isfinite(avg) else "—", {"Tough": "hard", "Soft": "soft"}.get(lvl, ""))
        xf = np.nansum([m["xf"] for m in s5]); xa = np.nansum([m["xa"] for m in s5])
        if LG.mu is not None and s5:
            d1, d2 = gf - xf, ga - xa
            put(f"gl.5.{side}", f"{d1:+.1f} {'above' if d1 >= 0 else 'below'} expected", "g1" if d1 >= .75 else "b1" if d1 <= -.75 else "")
            put(f"gl.6.{side}", f"{d2:+.1f} {'more' if d2 >= 0 else 'fewer'} than expected", "b1" if d2 >= .75 else "g1" if d2 <= -.75 else "")
        else:
            put(f"gl.5.{side}", "—"); put(f"gl.6.{side}", "—")
    # ---- recent games
    for side, t in (("h", H), ("a", A)):
        for kind, ven, title in (("o", None, "Last 5 overall"), ("hm", "H", "Last 5 at home"), ("aw", "A", "Last 5 away")):
            gs = LG.games(t, ven)
            put(f"rg.{side}.{kind}.t", f"{t}  ·  {title}")
            for j in range(5):
                k = f"rg.{side}.{kind}.{j}."
                if j < len(gs):
                    m = gs[j]
                    put(k + "d", m["date"].strftime("%m/%d")); put(k + "opp", m["opp"])
                    put(k + "tbl", m["tbl"] or "—", _opp_tone(m["tbl"], n)); put(k + "str", m["str"] or "—", _opp_tone(m["str"], n))
                    put(k + "ven", "Home" if m["h"] else "Away"); put(k + "sc", f"{m['gf']}-{m['ga']}")
                    put(k + "res", m["res"], {"W": "g2", "D": "ev", "L": "b2"}[m["res"]])
                else:
                    for x in ("d", "opp", "tbl", "str", "ven", "sc", "res"):
                        put(k + x, "")
            if gs:
                w = sum(m["res"] == "W" for m in gs); d = sum(m["res"] == "D" for m in gs); l = len(gs) - w - d
                put(f"rg.{side}.{kind}.rec", f"Record {w}-{d}-{l} · {3 * w + d} pts · goals {sum(m['gf'] for m in gs)}-{sum(m['ga'] for m in gs)}")
                tb = [m["tbl"] for m in gs if m["tbl"]]; st = [m["str"] for m in gs if m["str"]]
                at = float(np.mean(tb)) if tb else np.nan
                put(f"rg.{side}.{kind}.avg", f"Avg opp table {_f(at, 1)} · strength {_f(float(np.mean(st)) if st else np.nan, 1)}")
                lvl = _sched(at, n)
                put(f"rg.{side}.{kind}.lvl", f"{lvl} schedule", {"Tough": "hard", "Soft": "soft", "Average": "ev"}.get(lvl, ""))
            else:
                put(f"rg.{side}.{kind}.rec", "No games yet"); put(f"rg.{side}.{kind}.avg", ""); put(f"rg.{side}.{kind}.lvl", "")
    # ---- matchup
    for side, att, dfn in (("h", H, A), ("a", A, H)):
        put(f"mu.{side}.att", f"{att} attack"); put(f"mu.{side}.def", f"{dfn} defence")
        sa, sd = LG.stats.get(att, {}), LG.stats.get(dfn, {})
        na = nd = 0
        for j, (area, ka, kd) in enumerate(MATCHUP_AREAS):
            ar = LG.rank.get(ka, {}).get(att); dr = LG.rank.get(kd, {}).get(dfn)
            va, vd = sa.get(ka, np.nan), sd.get(kd, np.nan)
            fmt = (lambda v: _f(v, pct=True, sign=True)) if ka == "fin" else (lambda v: _f(v, 2) if ka in ("xgf", "gf") else _f(v, 1))
            fmtd = (lambda v: _f(v, pct=True)) if kd == "sv" else (lambda v: _f(v, 2) if kd in ("xga", "ga") else _f(v, 1))
            put(f"mu.{side}.{j}.av", fmt(va)); put(f"mu.{side}.{j}.dv", fmtd(vd))
            put(f"mu.{side}.{j}.ar", ar or "—", _rank_tone(ar, n)); put(f"mu.{side}.{j}.dr", dr or "—", _rank_tone(dr, n))
            if ar and dr:
                dlt = dr - ar
                big = max(6, round(n * .3)); small = max(3, round(n * .15))
                tt = lambda team, bigg: ("hm" if team == H else "aw") + ("2" if bigg else "1")
                if dlt >= small:
                    na += 1; put(f"mu.{side}.{j}.e", f"{'Big edge' if dlt >= big else 'Edge'} · {att}", tt(att, dlt >= big))
                elif dlt <= -small:
                    nd += 1; put(f"mu.{side}.{j}.e", f"{'Big edge' if dlt <= -big else 'Edge'} · {dfn}", tt(dfn, dlt <= -big))
                else:
                    put(f"mu.{side}.{j}.e", "Even", "ev")
            else:
                put(f"mu.{side}.{j}.e", "—")
        put(f"mu.{side}.foot", f"Edges:  {att} {na}  ·  {dfn} {nd}  ·  even {len(MATCHUP_AREAS) - na - nd}   (this season, all venues)")
    # ---- split
    hh = _agg(LG.tr[(LG.tr.team == H) & (LG.tr.venue == "H")]); ha = LG.stats.get(H, dict(gp=0))
    aa = _agg(LG.tr[(LG.tr.team == A) & (LG.tr.venue == "A")]); at = LG.stats.get(A, dict(gp=0))
    put("sp.hdr.hh", f"{H.upper()} AT HOME"); put("sp.hdr.ha", f"{H.upper()} ALL")
    put("sp.hdr.aa", f"{A.upper()} AWAY"); put("sp.hdr.at", f"{A.upper()} ALL")
    LA = LG.lg_avg
    for i, (lab, k, hb) in enumerate(SPLIT_ROWS):
        for col, s in (("hh", hh), ("ha", ha), ("aa", aa), ("at", at)):
            if not s.get("gp"):
                put(f"sp.{i}.{col}", "—"); continue
            v = s.get(k)
            if k == "gp":
                txt = str(s["gp"])
            elif k == "wdl":
                txt = f"{s['w']}-{s['d']}-{s['l']}"
            elif k in ("o25", "btts", "cs"):
                txt = _f(v, pct=True)
            else:
                txt = _f(v, 2)
            put(f"sp.{i}.{col}", txt, _rel(v, LA.get(k), hb) if col in ("hh", "aa") and k not in ("gp", "wdl") else "")
        lv = LA.get(k)
        put(f"sp.{i}.lg", "—" if k in ("gp", "wdl") else _f(lv, pct=True) if k in ("o25", "btts", "cs") else _f(lv, 2))
    # ---- skills
    put("sk.hh", H.upper()); put("sk.ah", A.upper())
    for i, (lab, k, hb, mean) in enumerate(SKILLS):
        for side, t in (("h", H), ("a", A)):
            p = LG.pct.get((t, k)); v = LG.stats.get(t, {}).get(k, np.nan)
            if p is None or not np.isfinite(v):
                put(f"sk.{i}.{side}p", "—"); put(f"sk.{i}.{side}m", "no data"); continue
            put(f"sk.{i}.{side}p", p, _skill_tone(p, hb is None))
            put(f"sk.{i}.{side}m", f"{_skill_label(p, hb is None)} · {mean(v)}")
    # ---- head to head
    g_ = LG.all
    h2 = g_[(((g_.home == H) & (g_.away == A)) | ((g_.home == A) & (g_.away == H))) & g_.hg.notna()]
    h2 = h2[h2.date >= h2.date.max() - pd.Timedelta(days=7 * 365)] if len(h2) else h2
    h2 = h2.sort_values("date", ascending=False)
    if len(h2):
        hw = int((((h2.home == H) & (h2.hg > h2.ag)) | ((h2.away == H) & (h2.ag > h2.hg))).sum())
        aw = int((((h2.home == A) & (h2.hg > h2.ag)) | ((h2.away == A) & (h2.ag > h2.hg))).sum())
        d = len(h2) - hw - aw; tg = (h2.hg + h2.ag)
        put("h2.sum", f"{H} {hw}W  ·  {d}D  ·  {A} {aw}W   ·   {tg.mean():.1f} goals/game   ·   both scored {((h2.hg > 0) & (h2.ag > 0)).mean():.0%}"
                      f"   ·   over 2.5 {(tg > 2.5).mean():.0%}   ({len(h2)} meetings)")
    else:
        put("h2.sum", "No league meetings in the loaded history")
    rows = list(h2.head(6).itertuples())
    for j in range(6):
        k = f"h2.{j}."
        if j < len(rows):
            x = rows[j]
            w = x.home if x.hg > x.ag else x.away if x.ag > x.hg else "Draw"
            put(k + "d", pd.Timestamp(x.date).strftime("%Y-%m-%d")); put(k + "hm", x.home); put(k + "sc", f"{int(x.hg)} - {int(x.ag)}")
            put(k + "aw", x.away); put(k + "w", w, "home" if w == H else "away" if w == A else "ev")
        else:
            for y in ("d", "hm", "sc", "aw", "w"):
                put(k + y, "")
    return label, S


def _sched(avg, n):
    if not np.isfinite(avg):
        return "—"
    return "Tough" if avg <= n * .425 else "Average" if avg <= n * .625 else "Soft"


def _opp_tone(rank, n):
    if not rank:
        return ""
    return "hard" if rank <= 6 else "soft" if rank > n - 6 else ""


def _rank_tone(rank, n):
    if not rank:
        return ""
    return "g1" if rank <= 6 else "b1" if rank > n - 6 else ""


# ---------------------------------------------------------------- writing
def data_frame(tpl: Tpl, games: list[tuple[str, dict]]) -> pd.DataFrame:
    keys = tpl.slots
    rows = []
    for k in keys:
        rows.append(["v:" + k] + [S.get(k, ("", ""))[0] for _, S in games])
        rows.append(["t:" + k] + [S.get(k, ("", ""))[1] for _, S in games])
    labels, seen = [], {}
    for lab, _ in games:
        seen[lab] = seen.get(lab, 0) + 1
        labels.append(lab if seen[lab] == 1 else f"{lab} ({seen[lab]})")
    return pd.DataFrame(rows, columns=["key"] + labels)


def with_recent_results(hist: pd.DataFrame, ev: pd.DataFrame | None) -> tuple[pd.DataFrame, int]:
    """football-data.co.uk updates its files a couple of times a week; ESPN finals from the last few days fill the gap
    so the table, form and last-5 lists are current."""
    if ev is None or not len(ev) or "completed" not in ev:
        return hist, 0
    done = ev[ev.completed.astype(bool) & ev.hg.notna() & ev.ag.notna()]
    if not len(done):
        return hist, 0
    cur_season = hist.groupby("lg").season.max()
    have = set(zip(hist.lg, hist.season, hist.home, hist.away))
    add = []
    for x in done.itertuples():
        if x.lg not in cur_season:
            continue
        sz = int(cur_season[x.lg])
        if (x.lg, sz, x.home, x.away) in have:
            continue
        d = pd.Timestamp(x.kickoff).tz_convert(TZ).tz_localize(None).normalize()
        add.append(dict(lg=x.lg, season=sz, date=d, home=x.home, away=x.away, hg=float(x.hg), ag=float(x.ag),
                        hc=getattr(x, "hc", np.nan), ac=getattr(x, "ac", np.nan), day=(d - M.EPOCH).days))
    if not add:
        return hist, 0
    return pd.concat([hist, pd.DataFrame(add)], ignore_index=True).sort_values("date"), len(add)


def publish(book, hist: pd.DataFrame, rows_out: list[dict], now: pd.Timestamp, stamp: str, ev: pd.DataFrame | None = None) -> str:
    """Writes the data tab and (re)paints the template when needed. Returns a status line."""
    day = (now.tz_convert(None).normalize() - M.EPOCH).days
    hist, n_new = with_recent_results(hist, ev)
    leagues = {}
    games, ok_rows = [], []
    for g in rows_out:
        lg = g["f"].lg
        if lg not in leagues:
            leagues[lg] = League(hist, lg, day)
        try:
            games.append(game_slots(leagues[lg], g, stamp)); ok_rows.append(g)
        except Exception as e:
            log.warning("MI facts failed for %s vs %s: %s", g["f"].home, g["f"].away, e)
    # every league gets a table and team ratings in the app, even with no game on the board this week
    for lg in sorted(set(hist.lg)):
        if lg in BY_FD and lg not in leagues:
            try:
                leagues[lg] = League(hist, lg, day)
            except Exception as e:
                log.warning("MI league %s failed: %s", lg, e)
    nav = {}
    for nm in ("Quick Board", "Projections", "Picks", "Results"):
        for cand in (tab(nm), tab(nm + " Results"), tab("Projection Results") if nm == "Results" else None):
            if cand and cand in book._ws:
                nav[nm] = book._ws[cand].id
                break
    trows = []
    for lg, L_ in leagues.items():
        for t, v in sorted(L_.table.items(), key=lambda kv: kv[1]["rank"]):
            s_ = L_.stats[t]
            trows.append(dict(league=BY_FD[lg].code, pos=v["rank"], team=t, p=s_["gp"], w=s_["w"], d=s_["d"], l=s_["l"],
                              gf=int(round(s_["gf"] * s_["gp"])), ga=int(round(s_["ga"] * s_["gp"])), gd=v["gd"], pts=v["pts"]))
    if trows:
        book.write_table(tab("_Tables"), pd.DataFrame(trows), hidden=True)
    LAST.clear()
    LAST["tables"] = [dict(lg=t["league"], team=t["team"], pos=t["pos"], p=t["p"], w=t["w"], d=t["d"], l=t["l"], gf=t["gf"], ga=t["ga"],
                           gd=t["gd"], pts=t["pts"], strength_rank=leagues[next(k for k, v in BY_FD.items() if v.code == t["league"])].srank.get(t["team"]),
                           perf_rank=leagues[next(k for k, v in BY_FD.items() if v.code == t["league"])].prank.get(t["team"]))
                      for t in trows]
    today = now.tz_convert(TZ).strftime("%Y-%m-%d")
    LAST["ratings"] = []
    for lg, L_ in leagues.items():
        for t in L_.table:
            fin = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)
            sk = {k: int(p) for (tt, k), p in L_.pct.items() if tt == t and p is not None and np.isfinite(p)}
            LAST["ratings"].append(dict(lg=BY_FD[lg].code, team=t, day=today, net=fin(L_.net.get(t)), att=fin(L_.att.get(t)),
                                        **{"def": fin(L_.de.get(t))}, strength_rank=L_.srank.get(t), table_pos=L_.table[t]["rank"], skills=sk,
                                        perf_net=fin(L_.pnet.get(t)), perf_rank=L_.prank.get(t)))
    LAST["games"] = {}
    for g, (lab, S) in zip(ok_rows, games):
        f = g["f"]
        gid = f"{BY_FD[f.lg].code}|{pd.Timestamp(f.kickoff).tz_convert(TZ).strftime('%Y-%m-%d')}|{f.home}|{f.away}"
        LAST["games"][gid] = dict(lg=BY_FD[f.lg].code, kickoff=pd.Timestamp(f.kickoff).isoformat(), label=lab, slots={k: list(v) for k, v in S.items()})
    tpl, pick_row = build_template(nav)
    df = data_frame(tpl, games)
    book.write_table(tab(DATA_TAB), df, hidden=True)
    labels = list(df.columns[1:])
    title = tab("Match Insights")
    w = book.ws(title, rows=tpl.row + 40, cols=NCOLS)
    try:
        cur = w.get(f"{_a1(HELPER_C)}2:{_a1(HELPER_C)}2")
        ver = cur[0][0] if cur and cur[0] else ""
        pv = w.get(f"E{pick_row + 1}")
        prev_pick = pv[0][0] if pv and pv[0] else ""
    except Exception:
        ver, prev_pick = "", ""
    repainted = False
    if ver != VERSION + json.dumps(nav, sort_keys=True):
        _paint(book, w, tpl, pick_row, nav)
        repainted = True
    pick = prev_pick if prev_pick in labels else (labels[0] if labels else "")
    if pick != prev_pick or repainted:
        w.update([[pick]], f"E{pick_row + 1}", value_input_option="RAW")
    return f"{len(games)} games · {n_new} recent ESPN results added{' · template repainted' if repainted else ''}"


def _paint(book, w, tpl: Tpl, pick_row: int, nav: dict):
    sid = w.id
    # drop old conditional formats
    meta = book.sh.fetch_sheet_metadata({"fields": "sheets(properties(sheetId),conditionalFormats)"})
    n_cf = 0
    for s in meta.get("sheets", []):
        if s["properties"]["sheetId"] == sid:
            n_cf = len(s.get("conditionalFormats", []))
    reqs = [{"deleteConditionalFormatRule": {"sheetId": sid, "index": i}} for i in range(n_cf - 1, -1, -1)]
    if w.row_count < tpl.row + 40 or w.col_count < NCOLS:
        w.resize(rows=max(w.row_count, tpl.row + 40), cols=max(w.col_count, NCOLS))
    reqs += [{"unmergeCells": {"range": {"sheetId": sid}}},
             {"updateCells": {"range": {"sheetId": sid}, "fields": "userEnteredValue,userEnteredFormat,dataValidation"}},
             {"updateSheetProperties": {"properties": {"sheetId": sid, "gridProperties": {"frozenRowCount": 1, "hideGridlines": True},
                                                       "tabColorStyle": {"rgbColor": hex_rgb(P["accent"])}},
                                        "fields": "gridProperties.frozenRowCount,gridProperties.hideGridlines,tabColorStyle"}},
             {"updateDimensionProperties": {"range": {"sheetId": sid, "dimension": "COLUMNS", "startIndex": 23, "endIndex": NCOLS},
                                            "properties": {"hiddenByUser": True}, "fields": "hiddenByUser"}},
             {"updateDimensionProperties": {"range": {"sheetId": sid, "dimension": "COLUMNS", "startIndex": 0, "endIndex": 23},
                                            "properties": {"hiddenByUser": False}, "fields": "hiddenByUser"}}]
    for r in tpl.reqs:
        reqs.append(json.loads(json.dumps(r).replace('"sheetId": -1', f'"sheetId": {sid}')))
    rng = {"sheetId": sid, "startRowIndex": 0, "endRowIndex": tpl.row + 30, "startColumnIndex": 1, "endColumnIndex": 22}
    mc = _a1(1 + MIRROR)
    for code, (bg, fg, bold) in TONES.items():
        reqs.append({"addConditionalFormatRule": {"index": 0, "rule": {"ranges": [rng], "booleanRule": {
            "condition": {"type": "CUSTOM_FORMULA", "values": [{"userEnteredValue": f'={mc}1="{code}"'}]},
            "format": {"backgroundColor": hex_rgb(bg), "textFormat": {"foregroundColor": hex_rgb(fg), "bold": bold}}}}}})
    reqs.append({"setDataValidation": {"range": {"sheetId": sid, "startRowIndex": pick_row, "endRowIndex": pick_row + 1, "startColumnIndex": 4, "endColumnIndex": 5},
                                       "rule": {"condition": {"type": "ONE_OF_RANGE", "values": [{"userEnteredValue": f"='{tab(DATA_TAB)}'!$B$1:$HZ$1"}]},
                                                "showCustomUi": True, "strict": True}}})
    book.sh.batch_update({"requests": reqs})
    # values: helper (row lookup + version), then all formulas
    dt = f"'{tab(DATA_TAB)}'!$B$1:$HZ$1"
    tpl.put(0, HELPER_C, f"=IFERROR(MATCH($E${pick_row + 1},{dt},0),1)")
    tpl.put(1, HELPER_C, VERSION + json.dumps(nav, sort_keys=True))
    static = {k: v for k, v in tpl.cells.items() if not (isinstance(v, str) and v.startswith("="))}
    formulas = {k: v for k, v in tpl.cells.items() if isinstance(v, str) and v.startswith("=")}
    nr = max(r for r, _ in tpl.cells) + 1
    grid = [[""] * NCOLS for _ in range(nr)]
    for (r, c), v in static.items():
        grid[r][c] = v
    w.update(grid, "A1", value_input_option="RAW")
    fx = [{"range": f"{_a1(c)}{r + 1}", "values": [[v]]} for (r, c), v in formulas.items()]
    for i in range(0, len(fx), 500):
        w.batch_update(fx[i:i + 500], value_input_option="USER_ENTERED")
