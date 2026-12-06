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
    for lg in leagues:
        for s in starts:
            f = US / f"{lg.fd}_{s}.parquet"
            fresh = f.exists() and (s != cur or time.time() - f.stat().st_mtime < max_age_h * 3600)
            if not fresh:
                d, err = None, ""
                try:
                    d = Understat(lg.understat, _season_label(s)).get_fixtures().reset_index()
                    d = d[["datetime", "team_home", "team_away", "goals_home", "goals_away", "xg_home", "xg_away"]].copy()
                except Exception as e:
                    err = str(e)[:60]
                    try:
                        d = _direct(SLUG[lg.fd], s)
                    except Exception as e2:
                        err += f" | direct: {str(e2)[:140]}"
                if d is not None and len(d):
                    d["lg"] = lg.fd
                    d.to_parquet(f)
                else:
                    probs.append(f"{lg.code} {s}: {err}")
            if f.exists():
                parts.append(pd.read_parquet(f))
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()), probs


def merge(m: pd.DataFrame, us: pd.DataFrame, sot_xg=0.30, off_xg=0.035) -> pd.DataFrame:
    """Adds xgh / xga (Understat when matched, else shot-based) and xg_src (1 = Understat)."""
    m = m.copy()
    shot_h = sot_xg * m.hst + off_xg * (m.hs - m.hst)
    shot_a = sot_xg * m.ast + off_xg * (m.as_ - m.ast)
    m["xgh"], m["xga"], m["xg_src"] = shot_h, shot_a, 0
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
    return m
