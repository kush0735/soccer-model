"""Understat expected goals (xG) for the top 5 leagues, via penaltyblog's scraper.

Every season back to 2014-15 is available. Past seasons are cached for good; the current season is
re-fetched at most every 6 hours. If Understat refuses (it has blocked some cloud servers before), the
pipeline falls back to shot-based xG from football-data and says so on the Settings tab."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from ..config import CACHE, LEAGUES
from ..names import canon

log = logging.getLogger(__name__)
US = CACHE / "understat"


SLUG = {"E0": "EPL", "D1": "Bundesliga", "I1": "Serie_A", "F1": "Ligue_1", "SP1": "La_liga"}


def _direct(slug, season):
    """Understat's own JSON endpoint with a browser-like session (visit the league page first for cookies)."""
    import requests
    from .http import UA
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    s.cookies.set("beget", "begetok", domain="understat.com")
    page = f"https://understat.com/league/{slug}/{season}"
    s.get(page, timeout=30)
    r = s.get(f"https://understat.com/getLeagueData/{slug}/{season}", timeout=30,
              headers={"X-Requested-With": "XMLHttpRequest", "Referer": page, "Accept": "application/json, text/javascript, */*; q=0.01"})
    try:
        js = r.json()
    except ValueError:
        raise RuntimeError(f"HTTP {r.status_code} {r.headers.get('content-type', '')} {r.text[:90]!r}")
    rows = [dict(datetime=e["datetime"], team_home=e["h"]["title"], team_away=e["a"]["title"], goals_home=int(e["goals"]["h"]),
                 goals_away=int(e["goals"]["a"]), xg_home=float(e["xG"]["h"]), xg_away=float(e["xG"]["a"]))
            for e in js.get("dates", []) if e.get("isResult")]
    return pd.DataFrame(rows)


def _season_label(start: int) -> str:
    return f"{start}-{start + 1}"


def fetch(leagues=LEAGUES, starts=(), max_age_h=6.0) -> tuple[pd.DataFrame, list[str]]:
    US.mkdir(parents=True, exist_ok=True)
    probs, parts = [], []
    try:
        from penaltyblog.scrapers import Understat
    except Exception as e:  # pragma: no cover
        return pd.DataFrame(), [f"penaltyblog unavailable: {e}"]
    cur = max(starts) if starts else None
    offline = False
    for lg in leagues:
        for s in starts:
            f = US / f"{lg.fd}_{s}.parquet"
            fresh = f.exists() and (s != cur or time.time() - f.stat().st_mtime < max_age_h * 3600)
            if not fresh and offline:
                probs.append(f"{lg.code} {s}: skipped (site offline)")
            elif not fresh:
                d, err = None, ""
                try:
                    d = Understat(lg.understat, _season_label(s)).get_fixtures().reset_index()
                    d = d[["datetime", "team_home", "team_away", "goals_home", "goals_away", "xg_home", "xg_away"]].copy()
                except Exception as e:
                    err = str(e)[:60]
                    try:
                        d = _direct(SLUG[lg.fd], s)
                    except Exception as e2:
                        msg = str(e2)
                        err += " | direct: " + ("site offline (maintenance page)" if "come back soon" in msg.lower() or "<title>Understat.com</title>" in msg else msg[:140])
                        offline = offline or "maintenance" in err
                if d is not None and len(d):
                    d["lg"] = lg.fd
                    d.to_parquet(f)
                else:
                    probs.append(f"{lg.code} {s}: {err}")
            if f.exists():
                parts.append(pd.read_parquet(f))
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()), probs


SHOT_COEF: dict[str, tuple[float, float]] = {}   # league -> (xG per shot on target, per other shot), filled by merge()


def _fit_shot_coef(m: pd.DataFrame, target_h: pd.Series | None = None, target_a: pd.Series | None = None,
                   default=(0.30, 0.035)) -> dict[str, tuple[float, float]]:
    """Per-league least squares of goals (or Understat xG when we have it) on shots on target and other shots.
    Fitted on every season in the table, so the fallback xG matches each league's own finishing rates."""
    out = {}
    for lg, g in m.groupby("lg"):
        sot = np.r_[g.hst.values, g.ast.values].astype(float)
        off = np.r_[(g.hs - g.hst).values, (g.as_ - g.ast).values].astype(float)
        if target_h is not None and target_a is not None:
            y = np.r_[target_h.loc[g.index].values, target_a.loc[g.index].values].astype(float)
        else:
            y = np.r_[g.hg.values, g.ag.values].astype(float)
        ok = np.isfinite(sot) & np.isfinite(off) & np.isfinite(y) & (off >= 0)
        if ok.sum() < 400:
            out[lg] = default
            continue
        X = np.c_[sot[ok], off[ok]]
        b, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
        out[lg] = (float(np.clip(b[0], 0.18, 0.42)), float(np.clip(b[1], 0.0, 0.08)))
    return out


def merge(m: pd.DataFrame, us: pd.DataFrame) -> pd.DataFrame:
    """Adds xgh / xga (Understat when matched, else fitted shot-based xG) and xg_src (1 = Understat)."""
    m = m.copy()
    # Without Understat, keep the standard shot weights: fitting them to goals (tested 12/9) drops off-target
    # shots to zero and made the ML holdout slightly worse vs the market. They are refitted to real xG below.
    coef = {lg: (0.30, 0.035) for lg in m.lg.unique()}
    SHOT_COEF.clear(); SHOT_COEF.update(coef)
    a_sot = m.lg.map(lambda l: coef.get(l, (0.30, 0.035))[0]).astype(float)
    a_off = m.lg.map(lambda l: coef.get(l, (0.30, 0.035))[1]).astype(float)
    m["xgh"] = a_sot * m.hst + a_off * (m.hs - m.hst)
    m["xga"] = a_sot * m.ast + a_off * (m.as_ - m.ast)
    m["xg_src"] = 0
    if us is None or us.empty:
        return m
    us = us.copy()
    us["date"] = pd.to_datetime(us["datetime"]).dt.tz_localize(None).dt.normalize()
    out = []
    for lg, g in us.groupby("lg"):
        known = sorted(set(m.loc[m.lg == lg, "home"]) | set(m.loc[m.lg == lg, "away"]))
        cmap = {t: canon(t, known) for t in set(g.team_home) | set(g.team_away)}
        g = g.assign(home=g.team_home.map(cmap), away=g.team_away.map(cmap))
        out.append(g)
    us = pd.concat(out)
    key = lambda d, dd: d.lg + "|" + dd.dt.strftime("%Y-%m-%d") + "|" + d.home + "|" + d.away
    xh, xa = {}, {}
    for shift in (0, -1, 1):   # kickoff dates can differ by a day across sources (time zones)
        k = key(us, us.date + pd.Timedelta(days=shift))
        for kk, a, b in zip(k, us.xg_home, us.xg_away):
            xh.setdefault(kk, a); xa.setdefault(kk, b)
    km = key(m, m.date)
    h = km.map(xh); a = km.map(xa)
    ok = h.notna() & a.notna()
    m.loc[ok, "xgh"] = h[ok].astype(float); m.loc[ok, "xga"] = a[ok].astype(float); m.loc[ok, "xg_src"] = 1
    if ok.sum() >= 400:   # games Understat missed: shot model fitted to Understat's xG instead of goals
        mm = m[ok]
        coef = _fit_shot_coef(mm, mm.xgh, mm.xga)
        SHOT_COEF.clear(); SHOT_COEF.update(coef)
        miss = ~ok
        cs = m.loc[miss, "lg"].map(lambda l: coef.get(l, (0.30, 0.035)))
        a_sot = cs.map(lambda c: c[0]).astype(float); a_off = cs.map(lambda c: c[1]).astype(float)
        m.loc[miss, "xgh"] = a_sot * m.loc[miss, "hst"] + a_off * (m.loc[miss, "hs"] - m.loc[miss, "hst"])
        m.loc[miss, "xga"] = a_sot * m.loc[miss, "ast"] + a_off * (m.loc[miss, "as_"] - m.loc[miss, "ast"])
    return m
