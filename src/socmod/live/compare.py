"""Model Comparison tab: the Apps Script model vs the Python model on the same games, over time.

Both models log every projection and pick with the same game id (LG|YYYY-MM-DD|Home|Away), so the fair
comparison is on games both of them projected and graded. Picks are compared on their own (each model only
bets when it finds value, so the bets differ)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sheets import C, Painter


def read_apps_log(book, title: str) -> pd.DataFrame:
    """Apps Script logs keep a note in row 1 and the header in row 3."""
    if title not in book._ws:
        return pd.DataFrame()
    vals = book._ws[title].get_values()
    hi = next((i for i, r in enumerate(vals[:6]) if r and r[0] in ("Event ID", "Logged (ET)")), None)
    if hi is None:
        return pd.DataFrame()
    hdr = vals[hi]
    rows = [r + [""] * (len(hdr) - len(r)) for r in vals[hi + 1:] if any(x != "" for x in r)]
    return pd.DataFrame([r[:len(hdr)] for r in rows], columns=hdr)


def _n(s):
    """Numbers as the sheet shows them: '+0.91', '-1.2%', '45%' -> floats (percent -> fraction)."""
    t = pd.Series(s).astype(str).str.replace(",", "").str.replace("+", "", regex=False).str.strip()
    pc = t.str.endswith("%")
    v = pd.to_numeric(t.str.rstrip("%"), errors="coerce")
    return v.where(~pc, v / 100).values if not isinstance(s, pd.Series) else v.where(~pc, v / 100).set_axis(s.index)


def _res(x):
    x = str(x or "").upper()
    return 1.0 if x == "WIN" else 0.5 if x == "HALF WIN" else -0.5 if x == "HALF LOSS" else 0.0 if x == "LOSS" else np.nan


def _right(series):
    """Share right for line calls: win = 1, half win = 0.5 right, half loss = 0.5 wrong, pushes skipped."""
    v = series.map(_res).dropna()
    if not len(v):
        return np.nan, 0
    score = v.map(lambda z: 1.0 if z == 1 else 0.75 if z == 0.5 else 0.25 if z == -0.5 else 0.0)
    return float(score.mean()), len(v)


def _proj_frames(app: pd.DataFrame, py: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = pd.DataFrame()
    if len(app):
        g = app[app.get("Status", "") == "GRADED"]
        p = np.c_[_n(g["Home %"]), _n(g["Draw %"]), _n(g["Away %"])] if len(g) else np.zeros((0, 3))
        a = pd.DataFrame(dict(id=g["Event ID"].values, lg=g["League"].values, iso=g["Kickoff ISO"].values, match=(g["Home"] + " vs " + g["Away"]).values,
                              res=g["Outcome"].values, pick=np.array(["H", "D", "A"])[np.nanargmax(np.nan_to_num(p, nan=-1), axis=1)] if len(g) else [],
                              ll=_n(g["Model log loss"]).values, mll=_n(g["Market log loss"]).values,
                              sp_call=g.get("Spread pick", pd.Series([""] * len(g))).values, sp=g.get("Spread result", pd.Series([""] * len(g))).values,
                              tt_call=g.get("Total pick", pd.Series([""] * len(g))).values, tt=g.get("Total result", pd.Series([""] * len(g))).values))
    b = pd.DataFrame()
    if len(py):
        g = py[py.status == "GRADED"]
        p = np.c_[_n(g.pH), _n(g.pD), _n(g.pA)] if len(g) else np.zeros((0, 3))
        b = pd.DataFrame(dict(id=g.game_id.values, lg=g.lg.values, iso=g.kickoff_iso.values, match=(g.home + " vs " + g.away).values,
                              res=g.result.values, pick=np.array(["H", "D", "A"])[np.nanargmax(np.nan_to_num(p, nan=-1), axis=1)] if len(g) else [],
                              ll=_n(g.model_ll).values, mll=_n(g.market_ll).values, sp_call=g.ah_call.values, sp=g.ah_result.values,
                              tt_call=g.tot_call.values, tt=g.tot_result.values))
    for d in (a, b):
        if len(d):
            d["t"] = pd.to_datetime(d.iso, utc=True, errors="coerce")
            d["ok"] = (d.pick == d.res).astype(float)
    return a, b


def _proj_stats(d: pd.DataFrame) -> dict:
    if not len(d):
        return dict(n=0)
    sp, nsp = _right(d.sp); tt, ntt = _right(d.tt)
    both = d.ll.notna() & d.mll.notna()
    return dict(n=len(d), win=d.ok.mean(), ll=d.ll.mean(), vs=(d.mll[both] - d.ll[both]).mean() if both.any() else np.nan,
                sp=sp, nsp=nsp, tt=tt, ntt=ntt)


def _pick_frames(app: pd.DataFrame, py: pd.DataFrame):
    a = pd.DataFrame()
    if len(app):
        g = app[app.get("Status", "") == "GRADED"]
        a = pd.DataFrame(dict(iso=g["Kickoff ISO"].values, market=g["Market"].values, call=g["Call"].values, res=g["Result"].values,
                              u=_n(g["Units (1u)"]).values, clv=_n(g["CLV %"]).values))
    b = pd.DataFrame()
    if len(py):
        g = py[py.status == "GRADED"]
        b = pd.DataFrame(dict(iso=g.kickoff_iso.values, market=g.market.values, call=g.label.values, res=g.result.values,
                              u=_n(g.units).values, clv=_n(g.clv).values))
    for d in (a, b):
        if len(d):
            d["t"] = pd.to_datetime(d.iso, utc=True, errors="coerce")
    return a, b


def _pick_stats(d: pd.DataFrame) -> dict:
    if not len(d):
        return dict(n=0)
    r = d.res.astype(str).str.upper()
    w = r.str.contains("WIN").sum(); l = r.str.contains("LOSS").sum(); p = (r == "PUSH").sum()
    return dict(n=len(d), rec=f"{w}-{l}-{p}", u=d.u.sum(), roi=d.u.sum() / len(d), clv=d.clv.mean(), beat=(d.clv > 0).mean() if d.clv.notna().any() else np.nan)


def _pct(x, d=0):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _u(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.2f}u"


def comparison_tab(app_proj, app_picks, py_proj, py_picks, stamp, now: pd.Timestamp) -> Painter:
    p = Painter(-1, 13)
    p.widths([170, 110, 110, 110, 110, 24, 170, 110, 110, 110, 110, 24, 14])
    p.title("⚖️ MODEL COMPARISON · Apps Script vs Python",
            f"Updated {stamp} · Projections are compared on games BOTH models projected and graded (same game, same result). "
            "Winner = the most likely result in each model's H/D/A. Spread / total = each model's call at its line (half win = half right, pushes skipped). "
            "Log loss: lower = better probabilities. Picks are each model's own bets.")
    A, B = _proj_frames(app_proj, py_proj)
    common = sorted(set(A.id) & set(B.id)) if len(A) and len(B) else []
    Ac, Bc = (A[A.id.isin(common)], B[B.id.isin(common)]) if common else (A.iloc[0:0], B.iloc[0:0])
    windows = [("Last 7 days", 7), ("Last 30 days", 30), ("All time", None)]

    def cut(d, days):
        return d if days is None or not len(d) else d[d.t >= now - pd.Timedelta(days=days)]

    # ---------------- headline tiles (all time, common games)
    sa, sb = _proj_stats(Ac), _proj_stats(Bc)

    def lead(x, y, higher=True):
        if not (np.isfinite(x) and np.isfinite(y)) or abs(x - y) < 1e-9:
            return "Even", None
        better = (x > y) if higher else (x < y)
        return ("Apps Script" if better else "Python"), "good"
    tiles = [dict(label="GAMES BOTH GRADED", value=str(len(common)), sub=f"Apps {len(A)} · Python {len(B)} on their own", tone="dark")]
    for lab, k, hb, f in (("WINNER CALLS", "win", True, _pct), ("SPREAD CALLS", "sp", True, _pct), ("TOTAL CALLS", "tt", True, _pct),
                          ("LOG LOSS (LOWER = BETTER)", "ll", False, lambda v: "—" if not np.isfinite(v) else f"{v:.3f}")):
        x, y = sa.get(k, np.nan), sb.get(k, np.nan)
        who, tone = lead(x, y, hb) if sa["n"] and sb["n"] else ("—", None)
        tiles.append(dict(label=lab, value=who, sub=f"Apps {f(x)} · Python {f(y)}" if sa["n"] else "no common games yet", tone=tone))
    p.tiles(tiles[:6], span=2)
    p.section("PROJECTIONS · SAME GAMES")
    cols = [dict(h="WINDOW", key="w", span=2), dict(h="GAMES", key="n", align="CENTER"),
            dict(h="WINNER: APPS / PY", key="win", align="CENTER", span=2), dict(h="SPREAD: APPS / PY", key="sp", align="CENTER", span=2),
            dict(h="TOTAL: APPS / PY", key="tt", align="CENTER", span=2), dict(h="LOG LOSS: APPS / PY", key="ll", align="CENTER", span=2),
            dict(h="BEAT PINNACLE?", key="vs", align="CENTER", span=2)]
    rows = []
    for lab, days in windows:
        a_, b_ = _proj_stats(cut(Ac, days)), _proj_stats(cut(Bc, days))
        if not a_["n"]:
            rows.append(dict(w=lab, n=0, win="—", sp="—", tt="—", ll="—", vs="—")); continue
        vs = lambda s: "yes" if s["vs"] > 0.005 else "no" if s["vs"] < -0.005 else "even"
        rows.append(dict(w=lab, n=a_["n"], win=f"{_pct(a_['win'])} / {_pct(b_['win'])}", sp=f"{_pct(a_['sp'])} / {_pct(b_['sp'])}",
                         tt=f"{_pct(a_['tt'])} / {_pct(b_['tt'])}", ll=f"{a_['ll']:.3f} / {b_['ll']:.3f}", vs=f"Apps {vs(a_)} · PY {vs(b_)}",
                         _d=dict(win=a_["win"] - b_["win"], sp=(a_["sp"] or 0) - (b_["sp"] or 0), tt=(a_["tt"] or 0) - (b_["tt"] or 0), ll=b_["ll"] - a_["ll"])))
    good_a, good_b = dict(bg="#dbeafe", fg="#1e3a8a", bold=True), dict(bg="#fef3c7", fg="#92400e", bold=True)

    def st(r, k):
        d = r.get("_d", {}).get(k)
        if d is None or not np.isfinite(d) or abs(d) < 1e-9:
            return None
        return good_a if d > 0 else good_b
    p.table(cols, rows, st)
    p.note("Blue = Apps Script ahead, amber = Python ahead in that window. Spread calls: both models now use half lines (±0.5, ±1.5 …).", h=22)
    # ---------------- by league
    p.section("PROJECTIONS BY LEAGUE · SAME GAMES · ALL TIME")
    lr = []
    for lg in sorted(set(Ac.lg)) if len(Ac) else []:
        a_, b_ = _proj_stats(Ac[Ac.lg == lg]), _proj_stats(Bc[Bc.lg == lg])
        lr.append(dict(w=lg, n=a_["n"], win=f"{_pct(a_['win'])} / {_pct(b_['win'])}", sp=f"{_pct(a_['sp'])} / {_pct(b_['sp'])}",
                       tt=f"{_pct(a_['tt'])} / {_pct(b_['tt'])}", ll=f"{a_['ll']:.3f} / {b_['ll']:.3f}", vs="",
                       _d=dict(win=a_["win"] - b_["win"], sp=(a_["sp"] or 0) - (b_["sp"] or 0), tt=(a_["tt"] or 0) - (b_["tt"] or 0), ll=b_["ll"] - a_["ll"])))
    if lr:
        p.table(cols, lr, st)
    else:
        p.note("No games graded by both models yet: the Python model started logging on 12/5, so this fills in as games finish.")
    # ---------------- picks
    PA, PB = _pick_frames(app_picks, py_picks)
    p.section("PICKS · EACH MODEL'S OWN BETS (1 unit each)")
    pcols = [dict(h="WINDOW", key="w", span=2), dict(h="APPS: BETS", key="an", align="CENTER"), dict(h="APPS: W-L-P", key="ar", align="CENTER"),
             dict(h="APPS: UNITS", key="au", align="CENTER"), dict(h="APPS: ROI", key="aroi", align="CENTER"), dict(h="", key="x"),
             dict(h="PY: BETS", key="bn", align="CENTER"), dict(h="PY: W-L-P", key="br", align="CENTER"), dict(h="PY: UNITS", key="bu", align="CENTER"),
             dict(h="PY: ROI", key="broi", align="CENTER"), dict(h="BEAT CLOSE: APPS / PY", key="clv", align="CENTER", span=2)]
    prow = []
    for lab, days in windows:
        a_, b_ = _pick_stats(cut(PA, days)), _pick_stats(cut(PB, days))
        prow.append(dict(w=lab, an=a_["n"], ar=a_.get("rec", "—"), au=_u(a_.get("u", np.nan)), aroi=_pct(a_.get("roi", np.nan), 1), x="",
                         bn=b_["n"], br=b_.get("rec", "—"), bu=_u(b_.get("u", np.nan)), broi=_pct(b_.get("roi", np.nan), 1),
                         clv=f"{_pct(a_.get('beat', np.nan))} / {_pct(b_.get('beat', np.nan))}", _a=a_.get("u", np.nan), _b=b_.get("u", np.nan)))
    p.table(pcols, prow, lambda r, k: (dict(fg=C["goodT"], bold=True) if np.isfinite(r["_a"]) and r["_a"] > 0 else dict(fg=C["badT"], bold=True) if np.isfinite(r["_a"]) and r["_a"] < 0 else None) if k == "au"
            else (dict(fg=C["goodT"], bold=True) if np.isfinite(r["_b"]) and r["_b"] > 0 else dict(fg=C["badT"], bold=True) if np.isfinite(r["_b"]) and r["_b"] < 0 else None) if k == "bu" else None)
    # ---------------- recent common games side by side
    p.section("RECENT GAMES · BOTH MODELS (newest first)")
    gcols = [dict(h="MATCH", key="m", span=2), dict(h="RESULT", key="r", align="CENTER"), dict(h="APPS WINNER", key="aw", align="CENTER"),
             dict(h="PY WINNER", key="bw", align="CENTER"), dict(h="", key="x"), dict(h="APPS SPREAD", key="as_"), dict(h="", key="asr", align="CENTER"),
             dict(h="PY SPREAD", key="bs"), dict(h="", key="bsr", align="CENTER"), dict(h="TOTALS: APPS / PY", key="tt", align="CENTER", span=2)]
    yes, no = dict(bg=C["good"], fg=C["goodT"], bold=True), dict(bg=C["bad"], fg=C["badT"], bold=True)
    gr = []
    if common:
        m = Ac.merge(Bc, on="id", suffixes=("_a", "_b")).sort_values("t_a", ascending=False).head(60)
        mark = lambda x: "✓" if _res(x) in (1.0, 0.5) else "✗" if _res(x) in (0.0, -0.5) else "push" if str(x).upper() == "PUSH" else ""
        for r in m.itertuples():
            gr.append(dict(m=r.match_a, r={"H": "Home", "D": "Draw", "A": "Away"}.get(r.res_a, r.res_a),
                           aw={"H": "Home", "D": "Draw", "A": "Away"}[r.pick_a] + (" ✓" if r.ok_a else " ✗"),
                           bw={"H": "Home", "D": "Draw", "A": "Away"}[r.pick_b] + (" ✓" if r.ok_b else " ✗"), x="",
                           as_=r.sp_call_a or "—", asr=mark(r.sp_a), bs=r.sp_call_b or "—", bsr=mark(r.sp_b),
                           tt=f"{r.tt_call_a or '—'} {mark(r.tt_a)}  /  {r.tt_call_b or '—'} {mark(r.tt_b)}", _a=r.ok_a, _b=r.ok_b))
    if gr:
        p.table(gcols, gr, lambda r, k: (yes if r["_a"] else no) if k == "aw" else (yes if r["_b"] else no) if k == "bw" else
                (yes if r[k] == "✓" else no if r[k] == "✗" else None) if k in ("asr", "bsr") else None)
    else:
        p.note("Fills in as games both models projected are graded.")
    return p
