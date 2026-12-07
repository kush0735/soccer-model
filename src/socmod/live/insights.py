"""Match Insights: per-game facts (no AI) and four candidate Sheet layouts.

Facts come from the same history the model uses (football-data + xG): each team's record at home and away
this season, last 6 games, head-to-head, league table, plus the model's numbers for the game."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import probs1x2, score_mat
from .config import BY_FD, TZ
from .sheets import C, Painter

CHIP = {"W": (C["good"], C["goodT"]), "D": (C["gray"], C["muted"]), "L": (C["bad"], C["badT"])}
H_TINT, A_TINT = "#eff6ff", "#fff7ed"   # home team = blue tint, away team = orange tint


# ------------------------------------------------------------------ facts
def _record(rows, team, venue=None):
    if venue == "H":
        r = rows[rows.home == team]; gf, ga, xf, xa, cf, ca = r.hg, r.ag, r.xgh, r.xga, r.hc, r.ac
    elif venue == "A":
        r = rows[rows.away == team]; gf, ga, xf, xa, cf, ca = r.ag, r.hg, r.xga, r.xgh, r.ac, r.hc
    else:
        a, b = _record(rows, team, "H"), _record(rows, team, "A")
        n = a["gp"] + b["gp"]
        if not n:
            return dict(gp=0)
        o = {"gp": n, "w": a.get("w", 0) + b.get("w", 0), "d": a.get("d", 0) + b.get("d", 0), "l": a.get("l", 0) + b.get("l", 0)}
        for k in ("gf", "ga", "xgf", "xga", "o25", "btts", "cs", "cf", "ca", "ppg"):
            va, vb = a.get(k, np.nan), b.get(k, np.nan)
            o[k] = np.nansum([va * a["gp"] if a["gp"] else np.nan, vb * b["gp"] if b["gp"] else np.nan]) / n
        return o
    n = len(r)
    if not n:
        return dict(gp=0)
    w, d = int((gf > ga).sum()), int((gf == ga).sum())
    return dict(gp=n, w=w, d=d, l=n - w - d, ppg=(3 * w + d) / n, gf=gf.mean(), ga=ga.mean(), xgf=xf.mean(), xga=xa.mean(),
                o25=((gf + ga) > 2.5).mean(), btts=((gf > 0) & (ga > 0)).mean(), cs=(ga == 0).mean(), cf=cf.mean(), ca=ca.mean())


def _form(rows_all, team, n=6):
    r = rows_all[(rows_all.home == team) | (rows_all.away == team)].sort_values("date", ascending=False).head(n)
    out = []
    for x in r.itertuples():
        h = x.home == team
        gf, ga = (x.hg, x.ag) if h else (x.ag, x.hg)
        out.append(dict(date=x.date, opp=x.away if h else x.home, venue="H" if h else "A", gf=int(gf), ga=int(ga),
                        res="W" if gf > ga else "D" if gf == ga else "L"))
    return out


def _table(rows):
    pts = {}
    for x in rows.itertuples():
        for t, gf, ga in ((x.home, x.hg, x.ag), (x.away, x.ag, x.hg)):
            p = pts.setdefault(t, [0, 0, 0])
            p[0] += 1; p[1] += 3 if gf > ga else 1 if gf == ga else 0; p[2] += gf - ga
    order = sorted(pts, key=lambda t: (-pts[t][1], -pts[t][2]))
    return {t: dict(rank=i + 1, gp=pts[t][0], pts=pts[t][1], gd=pts[t][2]) for i, t in enumerate(order)}, len(order)


def game_facts(hist: pd.DataFrame, g: dict) -> dict:
    f = g["f"]
    lg = f.lg
    rows_lg = hist[hist.lg == lg]
    cur = rows_lg[rows_lg.season == rows_lg.season.max()]
    table, n_teams = _table(cur)
    M = score_mat([g["lh"]], [g["la"]], -0.08)[0].reshape(11, 11)
    I, J = np.indices(M.shape)
    h2h = rows_lg[((rows_lg.home == f.home) & (rows_lg.away == f.away)) | ((rows_lg.home == f.away) & (rows_lg.away == f.home))]
    h2h = h2h.sort_values("date", ascending=False).head(6)
    c = g["calls"]
    return dict(
        f=f, lg=BY_FD[lg].code, lg_name=BY_FD[lg].name, ko=pd.Timestamp(f.kickoff).tz_convert(TZ).strftime("%a %-m/%-d %-I:%M %p"),
        home=f.home, away=f.away, lh=g["lh"], la=g["la"], pH=c["pH"], pD=c["pD"], pA=c["pA"], tier=c["tier"], winner=c["winner_call"],
        score=c["score"], ah=c.get("ah_call", "—"), ah_p=c.get("ah_p"), tot=c.get("tot_call", "—"), tot_p=c.get("tot_p"),
        o25=float(M[(I + J) > 2.5].sum()), btts=float(M[(I > 0) & (J > 0)].sum()),
        mk=g["mk"], inj=g["inj"],
        rec={(t, v): _record(cur, t, v) for t in (f.home, f.away) for v in ("H", "A", None)},
        form={t: _form(rows_lg, t) for t in (f.home, f.away)},
        h2h=[dict(date=x.date, home=x.home, away=x.away, hg=int(x.hg), ag=int(x.ag)) for x in h2h.itertuples()],
        table={t: table.get(t) for t in (f.home, f.away)}, n_teams=n_teams)


# ------------------------------------------------------------------ helpers
def _pct(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def _n(x, d=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _wdl(r):
    return f"{r['w']}-{r['d']}-{r['l']}" if r.get("gp") else "—"


STATS = [  # label, key, fmt, higher_is_better
    ("Record (W-D-L)", "wdl", None, None), ("Points per game", "ppg", lambda v: _n(v), True),
    ("Goals scored / game", "gf", lambda v: _n(v), True), ("Goals conceded / game", "ga", lambda v: _n(v), False),
    ("xG for / game", "xgf", lambda v: _n(v), True), ("xG against / game", "xga", lambda v: _n(v), False),
    ("Over 2.5 goals", "o25", _pct, None), ("Both teams scored", "btts", _pct, None), ("Clean sheets", "cs", _pct, True),
    ("Corners for / game", "cf", lambda v: _n(v, 1), None), ("Corners against / game", "ca", lambda v: _n(v, 1), None),
]


def _val(r, key, fmt):
    if not r.get("gp"):
        return "—"
    return _wdl(r) if key == "wdl" else fmt(r.get(key, np.nan))


def _tier_style(t):
    return {"STRONG": (C["strongBg"], C["strong"]), "LEAN": (C["leanBg"], C["lean"])}.get(t, (C["noneBg"], C["none"]))


def _header(p: Painter, F, picker=True):
    """Shared match header: picker, teams + projected score, H/D/A, calls."""
    n = p.ncols
    if picker:
        p.put(p.row, 0, "GAME ▾"); p.fmt(p.row, 0, 1, 2, bold=True, fg=C["muted"], size=9, valign="MIDDLE")
        p.merge(p.row, 0, 1, 2)
        p.put(p.row, 2, f"{F['lg']}  ·  {F['ko']}  ·  {F['home']} vs {F['away']}"); p.merge(p.row, 2, 1, n - 2)
        p.fmt(p.row, 2, 1, n - 2, bg="#fef9c3", fg="#713f12", bold=True, size=11, valign="MIDDLE")
        p.height(p.row, 30); p.row += 2
    third = n // 3
    r = p.row
    for c0, w, txt, sz, bg, fg in ((0, third, F["home"], 18, H_TINT, C["blueT"]), (third, n - 2 * third, F["score"].replace(" - ", " – "), 26, C["head"], C["headT"]),
                                   (n - third, third, F["away"], 18, A_TINT, C["amberT"])):
        p.put(r, c0, txt); p.merge(r, c0, 1, w)
        p.fmt(r, c0, 1, w, bg=bg, fg=fg, bold=True, size=sz, align="CENTER", valign="MIDDLE")
    p.height(r, 54)
    r += 1
    tb, tf = _tier_style(F["tier"])
    for c0, w, txt in ((0, third, f"Win {F['pH']:.0%}"), (third, n - 2 * third, f"Draw {F['pD']:.0%}   ·   {F['tier'].title()}"), (n - third, third, f"Win {F['pA']:.0%}")):
        p.put(r, c0, txt); p.merge(r, c0, 1, w)
    p.fmt(r, 0, 1, third, bg=H_TINT, fg=C["blueT"], bold=True, align="CENTER")
    p.fmt(r, third, 1, n - 2 * third, bg=tb, fg=tf, bold=True, align="CENTER")
    p.fmt(r, n - third, 1, third, bg=A_TINT, fg=C["amberT"], bold=True, align="CENTER")
    r += 1
    mk = F["mk"]
    line = (f"Model xG {F['lh']:.2f} – {F['la']:.2f}   ·   Spread: {F['ah']} ({_pct(F['ah_p'])})   ·   Total: {F['tot']} ({_pct(F['tot_p'])})"
            f"   ·   Over 2.5 {F['o25']:.0%}   ·   BTTS {F['btts']:.0%}")
    if mk and np.isfinite(mk.get("pH", np.nan)):
        line += f"   ·   Pinnacle {mk['pH']:.0%} / {mk['pD']:.0%} / {mk['pA']:.0%}"
    p.put(r, 0, line); p.merge(r, 0, 1, n); p.fmt(r, 0, 1, n, fg=C["muted"], size=9, align="CENTER", wrap=True)
    p.height(r, 30)
    p.row = r + 2


def _chips(p, r, c0, form, label=None, lc=None):
    if label is not None:
        p.put(r, lc, label); p.fmt(r, lc, bold=True, size=10)
    for k, m in enumerate(form):
        bg, fg = CHIP[m["res"]]
        p.put(r, c0 + k, m["res"]); p.fmt(r, c0 + k, bg=bg, fg=fg, bold=True, align="CENTER", size=10)


def _h2h(p, F):
    p.section(f"HEAD TO HEAD  ·  last {len(F['h2h'])} league meetings")
    if not F["h2h"]:
        p.note("No league meetings in the last 4 seasons.")
        return
    cols = [dict(h="DATE", key="d", span=2), dict(h="HOME", key="h", span=3), dict(h="SCORE", key="s", align="CENTER"), dict(h="AWAY", key="a", span=3),
            dict(h="RESULT FOR " + F["home"].upper()[:14], key="r", span=max(1, p.ncols - 9), align="CENTER")]
    rows = []
    for m in F["h2h"]:
        gf = m["hg"] if m["home"] == F["home"] else m["ag"]; ga = m["ag"] if m["home"] == F["home"] else m["hg"]
        rows.append(dict(d=pd.Timestamp(m["date"]).strftime("%b %-d, %Y"), h=m["home"], s=f"{m['hg']} – {m['ag']}", a=m["away"],
                         r="W" if gf > ga else "D" if gf == ga else "L"))
    p.table(cols, rows, lambda r, k: dict(bg=CHIP[r["r"]][0], fg=CHIP[r["r"]][1], bold=True) if k == "r" else None)


def _form_table(p, F, team, c0, w, tint):
    p.put(p.row, c0, f"{team}  ·  last 6 (newest first)"); p.merge(p.row, c0, 1, w)
    p.fmt(p.row, c0, 1, w, bg=tint, bold=True, size=10)
    r = p.row + 1
    for k, m in enumerate(F["form"][team]):
        bg, fg = CHIP[m["res"]]
        p.put(r + k, c0, m["res"]); p.fmt(r + k, c0, bg=bg, fg=fg, bold=True, align="CENTER")
        p.put(r + k, c0 + 1, f"{m['gf']} – {m['ga']}"); p.fmt(r + k, c0 + 1, align="CENTER", bold=True)
        p.put(r + k, c0 + 2, ("vs " if m["venue"] == "H" else "at ") + m["opp"]); p.merge(r + k, c0 + 2, 1, w - 3)
        p.put(r + k, c0 + w - 1, pd.Timestamp(m["date"]).strftime("%-m/%-d")); p.fmt(r + k, c0 + w - 1, fg=C["muted"], size=9, align="RIGHT")
    return r + 6


# ------------------------------------------------------------------ layout A: match card (two panels)
def layout_a(F) -> Painter:
    p = Painter(-1, 12)
    p.widths([40, 64, 150, 70, 70, 20, 20, 40, 64, 150, 70, 70])
    p.title("🧭 MATCH INSIGHTS — layout A · match card", "Pick a game in the yellow bar. Left = home team, right = away team.")
    _header(p, F)
    r0 = p.row
    for c0, team, venue, tint, other in ((0, F["home"], "H", H_TINT, "A"), (7, F["away"], "A", A_TINT, "H")):
        t = F["table"][team]
        p.row = r0
        p.put(r0, c0, f"{team}  ·  {t['rank']}{_ord(t['rank'])} of {F['n_teams']}, {t['pts']} pts" if t else team); p.merge(r0, c0, 1, 5)
        p.fmt(r0, c0, 1, 5, bg=C["head"], fg=C["headT"], bold=True, size=11, valign="MIDDLE"); p.height(r0, 28)
        p.put(r0 + 1, c0, "STAT"); p.merge(r0 + 1, c0, 1, 3)
        p.put(r0 + 1, c0 + 3, "AT HOME" if venue == "H" else "AWAY"); p.put(r0 + 1, c0 + 4, "SEASON")
        p.fmt(r0 + 1, c0, 1, 5, bg=tint, bold=True, size=9)
        p.fmt(r0 + 1, c0 + 3, 1, 2, align="CENTER")
        for k, (lab, key, fmt, _) in enumerate(STATS):
            rr = r0 + 2 + k
            p.put(rr, c0, lab); p.merge(rr, c0, 1, 3)
            p.put(rr, c0 + 3, _val(F["rec"][(team, venue)], key, fmt)); p.put(rr, c0 + 4, _val(F["rec"][(team, None)], key, fmt))
            p.fmt(rr, c0, 1, 5, bg=C["band"] if k % 2 else C["bg"], size=10)
            p.fmt(rr, c0 + 3, 1, 1, bold=True, align="CENTER"); p.fmt(rr, c0 + 4, 1, 1, fg=C["muted"], align="CENTER")
        p.row = r0 + 2 + len(STATS) + 1
        _form_table(p, F, team, c0, 5, tint)
    p.row = r0 + 2 + len(STATS) + 1 + 8
    _h2h(p, F)
    return p


def _ord(n):
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


# ------------------------------------------------------------------ layout B: tale of the tape (bars)
def layout_b(F) -> Painter:
    p = Painter(-1, 10)
    p.widths([60, 170, 30, 190, 30, 170, 60, 20, 20, 20])
    p.title("🥊 MATCH INSIGHTS — layout B · tale of the tape", "Home team at home vs away team away, this season. Longer bar = more. Green value = the better side of that stat.")
    _header(p, F)
    p.section(f"{F['home'].upper()} AT HOME   vs   {F['away'].upper()} AWAY")
    hr, ar = F["rec"][(F["home"], "H")], F["rec"][(F["away"], "A")]
    for k, (lab, key, fmt, better) in enumerate(STATS):
        r = p.row
        hv, av = _val(hr, key, fmt), _val(ar, key, fmt)
        p.put(r, 0, hv); p.put(r, 3, lab); p.put(r, 6, av)
        p.fmt(r, 0, 1, 7, bg=C["band"] if k % 2 else C["bg"], valign="MIDDLE")
        p.fmt(r, 0, bold=True, align="CENTER", size=11); p.fmt(r, 6, bold=True, align="CENTER", size=11)
        p.fmt(r, 3, align="CENTER", fg=C["muted"], size=10)
        x, y = hr.get(key, np.nan) if hr.get("gp") else np.nan, ar.get(key, np.nan) if ar.get("gp") else np.nan
        if key == "wdl":
            x, y = hr.get("ppg", np.nan), ar.get("ppg", np.nan)
        if np.isfinite(x) and np.isfinite(y):
            mx = max(x, y, 1e-9) * 1.15
            p.put(r, 1, f'=SPARKLINE({x:.4f},{{"charttype","bar";"max",{mx:.4f};"color1","#2563eb";"rtl",true}})')
            p.put(r, 5, f'=SPARKLINE({y:.4f},{{"charttype","bar";"max",{mx:.4f};"color1","#ea580c"}})')
            if better is not None and abs(x - y) > 1e-9:
                win = 0 if (x > y) == better else 6
                p.fmt(r, win, fg=C["goodT"])
        p.height(r, 26)
        p.row += 1
    p.row += 1
    p.section("FORM  ·  last 6, newest on the left")
    r = p.row
    _chips_row(p, r, F["form"][F["home"]], F["form"][F["away"]], F)
    p.row = r + 3
    _h2h(p, F)
    return p


def _chips_row(p, r, fh, fa, F):
    p.put(r, 3, "  ".join(m["res"] for m in fh)); p.fmt(r, 3, bold=True, align="CENTER", size=12, fg=C["blueT"])
    p.put(r, 0, F["home"]); p.merge(r, 0, 1, 3); p.fmt(r, 0, 1, 3, bold=True, align="RIGHT")
    p.put(r + 1, 3, "  ".join(m["res"] for m in fa)); p.fmt(r + 1, 3, bold=True, align="CENTER", size=12, fg=C["amberT"])
    p.put(r + 1, 0, F["away"]); p.merge(r + 1, 0, 1, 3); p.fmt(r + 1, 0, 1, 3, bold=True, align="RIGHT")
    pts = lambda f: sum(3 if m["res"] == "W" else 1 if m["res"] == "D" else 0 for m in f)
    p.put(r, 5, f"{pts(fh)} pts of {3 * len(fh)}"); p.fmt(r, 5, fg=C["muted"], size=9)
    p.put(r + 1, 5, f"{pts(fa)} pts of {3 * len(fa)}"); p.fmt(r + 1, 5, fg=C["muted"], size=9)


# ------------------------------------------------------------------ layout C: four-way records
def layout_c(F) -> Painter:
    p = Painter(-1, 12)
    p.widths([190, 104, 104, 104, 104, 20, 40, 40, 40, 40, 40, 40])
    p.title("📊 MATCH INSIGHTS — layout C · four-way records", "Both teams at home AND away this season. The two columns that matter for this game are tinted.")
    _header(p, F)
    p.tiles([dict(label="MODEL WIN", value=f"{max(F['pH'], F['pA']):.0%}", sub=F["winner"][:40], tone="dark"),
             dict(label="PROJ SCORE", value=F["score"].replace(" - ", " – "), sub=f"xG {F['lh']:.2f} – {F['la']:.2f}"),
             dict(label="OVER 2.5", value=f"{F['o25']:.0%}", sub=F["tot"]),
             dict(label="BOTH SCORE", value=f"{F['btts']:.0%}", sub="model"),
             dict(label="SPREAD", value=F["ah"], sub=_pct(F["ah_p"]) + " cover"),
             dict(label="CONFIDENCE", value=F["tier"].title().replace("No Clear Winner", "No clear"), sub="winner tier",
                  tone="good" if F["tier"] == "STRONG" else None)], span=2)
    p.section("HOME / AWAY RECORDS  ·  this season")
    r = p.row
    heads = ["", f"{F['home']} at home", f"{F['home']} away", f"{F['away']} at home", f"{F['away']} away"]
    for c, h in enumerate(heads):
        p.put(r, c, h)
    p.fmt(r, 0, 1, 5, bg=C["head"], fg=C["headT"], bold=True, size=9, align="CENTER", wrap=True, valign="MIDDLE"); p.height(r, 34)
    keys = [(F["home"], "H"), (F["home"], "A"), (F["away"], "H"), (F["away"], "A")]
    for k, (lab, key, fmt, better) in enumerate(STATS):
        rr = r + 1 + k
        p.put(rr, 0, lab)
        p.fmt(rr, 0, 1, 5, bg=C["band"] if k % 2 else C["bg"], size=10, align="CENTER")
        p.fmt(rr, 0, align="LEFT", fg=C["muted"])
        for c, kk in enumerate(keys):
            p.put(rr, c + 1, _val(F["rec"][kk], key, fmt))
        p.fmt(rr, 1, bg=H_TINT, bold=True); p.fmt(rr, 4, bg=A_TINT, bold=True)
    p.row = r + 1 + len(STATS) + 1
    p.section("FORM  ·  last 6, newest on the left")
    rr = p.row
    for k, team in enumerate((F["home"], F["away"])):
        p.put(rr + k, 0, team); p.fmt(rr + k, 0, bold=True)
        form = F["form"][team]
        for j, m in enumerate(form):
            bg, fg = CHIP[m["res"]]
            p.put(rr + k, 6 + j, m["res"]); p.fmt(rr + k, 6 + j, bg=bg, fg=fg, bold=True, align="CENTER")
        p.put(rr + k, 1, " · ".join(f"{m['gf']}-{m['ga']} {'v' if m['venue'] == 'H' else '@'} {m['opp'][:10]}" for m in form[:3]))
        p.merge(rr + k, 1, 1, 4); p.fmt(rr + k, 1, 1, 4, fg=C["muted"], size=9)
    p.row = rr + 3
    _h2h(p, F)
    return p


# ------------------------------------------------------------------ layout D: slate grid (every game, one row)
def layout_d(FS: list[dict]) -> Painter:
    nc = 26
    p = Painter(-1, nc)
    p.widths([112, 36, 190, 70, 48, 54, 64, 44, 64, 44, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 56, 56, 140, 110])
    p.title("🗓 MATCH INSIGHTS — layout D · whole slate", "Every upcoming game on one screen. HOME = home team's home record, AWAY = away team's away record. Form chips newest on the left.")
    r = p.row
    hdr = ["KICKOFF (ET)", "LG", "GAME", "TIER", "WIN %", "SCORE", "HOME W-D-L", "PPG", "AWAY W-D-L", "PPG"] + ["HOME FORM"] + [""] * 5 + ["AWAY FORM"] + [""] * 5 + ["O2.5 %", "BTTS %", "SPREAD", "TOTAL"]
    for c, h in enumerate(hdr):
        p.put(r, c, h)
    p.merge(r, 10, 1, 6); p.merge(r, 16, 1, 6)
    p.fmt(r, 0, 1, nc, bg=C["head"], fg=C["headT"], bold=True, size=9, align="CENTER", valign="MIDDLE", wrap=True); p.height(r, 30)
    for k, F in enumerate(FS):
        rr = r + 1 + k
        hr, ar = F["rec"][(F["home"], "H")], F["rec"][(F["away"], "A")]
        vals = [F["ko"], F["lg"], f"{F['home']} vs {F['away']}", F["tier"].replace("NO CLEAR WINNER", "NO CLEAR"),
                f"{max(F['pH'], F['pA']):.0%}" if F["tier"] != "NO CLEAR WINNER" else "—", F["score"], _wdl(hr), _n(hr.get("ppg", np.nan)),
                _wdl(ar), _n(ar.get("ppg", np.nan))]
        for c, v in enumerate(vals):
            p.put(rr, c, v)
        p.fmt(rr, 0, 1, nc, bg=C["band"] if k % 2 else C["bg"], size=10, align="CENTER", valign="MIDDLE")
        p.fmt(rr, 0, 1, 1, align="LEFT"); p.fmt(rr, 2, align="LEFT", bold=True)
        tb, tf = _tier_style(F["tier"]); p.fmt(rr, 3, bg=tb, fg=tf, bold=True, size=9)
        p.fmt(rr, 6, 1, 2, bg=H_TINT); p.fmt(rr, 8, 1, 2, bg=A_TINT)
        for base, team in ((10, F["home"]), (16, F["away"])):
            for j, m in enumerate(F["form"][team][:6]):
                bg, fg = CHIP[m["res"]]
                p.put(rr, base + j, m["res"]); p.fmt(rr, base + j, bg=bg, fg=fg, bold=True, size=9)
        o25 = np.nanmean([hr.get("o25", np.nan), ar.get("o25", np.nan)]); bt = np.nanmean([hr.get("btts", np.nan), ar.get("btts", np.nan)])
        for c, v in ((22, _pct(o25)), (23, _pct(bt)), (24, F["ah"]), (25, F["tot"])):
            p.put(rr, c, v)
        p.height(rr, 26)
    p.row = r + 2 + len(FS)
    p.note("O2.5 % and BTTS % = average of the home team's home games and the away team's away games this season.")
    return p
