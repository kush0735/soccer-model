"""Every other match our teams play (European competitions and domestic cups) from ESPN scoreboards.

The model's rest days used to come from league games only, so a Thursday Europa League trip was invisible.
This builds a cached list of (league, team, date) for all other competitions:
  * recent window (21 days back, 7 ahead) refreshed every run,
  * history back-filled a few hundred days per run (newest first) and kept in the cache for training.
"""
from __future__ import annotations

import datetime as dt
import logging
import time

import pandas as pd

from ..config import CACHE, LEAGUES
from .. import names as N
from .http import get

log = logging.getLogger(__name__)
URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{c}/scoreboard"
COMPS = ["uefa.champions", "uefa.europa", "uefa.europa.conf", "eng.fa", "eng.league_cup", "esp.copa_del_rey",
         "ger.dfb_pokal", "ita.coppa_italia", "fra.coupe_de_france", "uefa.super_cup", "esp.super_cup", "ita.super_cup",
         "fra.super_cup", "ger.super_cup", "eng.charity", "fifa.cwc"]
BACKFILL_FROM = dt.date(2022, 7, 1)
F_GAMES, F_DAYS = CACHE / "espn_other_games.parquet", CACHE / "espn_other_days.parquet"


COMP_NAME = {"uefa.champions": "Champions League", "uefa.europa": "Europa League", "uefa.europa.conf": "Conference League",
             "eng.fa": "FA Cup", "eng.league_cup": "League Cup", "esp.copa_del_rey": "Copa del Rey", "ger.dfb_pokal": "DFB-Pokal",
             "ita.coppa_italia": "Coppa Italia", "fra.coupe_de_france": "Coupe de France", "uefa.super_cup": "UEFA Super Cup",
             "esp.super_cup": "Supercopa", "ita.super_cup": "Supercoppa", "fra.super_cup": "Trophée des Champions",
             "ger.super_cup": "DFL-Supercup", "eng.charity": "Community Shield", "fifa.cwc": "Club World Cup"}


def _days_needed(today: dt.date):
    """Back-fill: Tue/Wed/Thu (when cup and European games are played) outside June; plus every recent day."""
    out, d = [], BACKFILL_FROM
    while d <= today + dt.timedelta(days=7):
        recent = d >= today - dt.timedelta(days=21)
        if recent or (d.weekday() in (1, 2, 3) and d.month != 6):
            out.append((d, recent))
        d += dt.timedelta(days=1)
    return out


def _fetch(comp: str, d: dt.date):
    r = get(URL.format(c=comp), params={"dates": f"{d:%Y%m%d}", "limit": 200}, tries=2, timeout=20)
    if r.status_code == 400 or r.status_code == 404:   # competition not on ESPN under this slug / no data that day
        return []
    r.raise_for_status()
    out = []
    for ev in r.json().get("events", []):
        try:
            cs = ev["competitions"][0]["competitors"]
            st = ev.get("status", {}).get("type", {})
            if st.get("name") in ("STATUS_POSTPONED", "STATUS_CANCELED"):
                continue
            for c in cs:
                out.append(dict(comp=comp, date=pd.Timestamp(ev["date"]).tz_convert("UTC").tz_localize(None).normalize(),
                                src=c["team"].get("displayName") or c["team"].get("name")))
        except Exception:
            continue
    return out


def load(known: dict, max_new: int = 450, today: dt.date | None = None) -> tuple[pd.DataFrame, str]:
    """Returns (lg, team, date) of non-league games for teams in our leagues, and a status line."""
    today = today or dt.date.today()
    games = pd.read_parquet(F_GAMES) if F_GAMES.exists() else pd.DataFrame(columns=["comp", "date", "src"])
    done = pd.read_parquet(F_DAYS) if F_DAYS.exists() else pd.DataFrame(columns=["comp", "day", "at"])
    done_keys = {(c, str(d)) for c, d in zip(done.comp, done.day)}
    todo = []
    for d, recent in _days_needed(today):
        for c in COMPS:
            if recent or (c, str(d)) not in done_keys:
                todo.append((d, recent, c))
    todo.sort(key=lambda x: (not x[1], -x[0].toordinal()))   # recent first, then newest history
    fetched, errs, new_rows, new_done = 0, 0, [], []
    t0 = time.time()
    for d, recent, c in todo:
        if not recent and fetched >= max_new:
            break
        if time.time() - t0 > 240:   # never let this hold up a run
            break
        try:
            new_rows += _fetch(c, d)
            new_done.append(dict(comp=c, day=str(d), at=pd.Timestamp.utcnow().isoformat()))
            fetched += 0 if recent else 1
        except Exception as e:
            errs += 1
            if errs > 25:
                log.warning("ESPN other comps: too many errors (%s), stopping", e)
                break
    if new_done:
        nd = pd.DataFrame(new_done)
        refreshed = {(r.comp, r.day) for r in nd.itertuples()}
        keep = ~pd.Series([(c, str(pd.Timestamp(x).date())) in refreshed for c, x in zip(games.comp, games.date)], dtype=bool) if len(games) else []
        games = pd.concat([games[keep] if len(games) else games, pd.DataFrame(new_rows, columns=["comp", "date", "src"])], ignore_index=True)
        done = pd.concat([done[~done.apply(lambda r: (r.comp, str(r.day)) in refreshed, axis=1)] if len(done) else done, nd], ignore_index=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        games.drop_duplicates().to_parquet(F_GAMES, index=False)
        done.to_parquet(F_DAYS, index=False)
    # map ESPN names to our teams: exact name/alias first, fuzzy only inside one league and only when unique
    saved = set(N.UNMATCHED)
    look = {}
    for src in sorted(set(games.src)):
        hits = []
        for lg, kn in known.items():
            m = N.canon(src, kn)
            if m in kn:
                hits.append((lg, m))
        if len(hits) == 1:
            look[src] = hits[0]
    N.UNMATCHED.clear(); N.UNMATCHED.update(saved)
    rows = [(look[s][0], look[s][1], d, c) for s, d, c in zip(games.src, games.date, games.comp) if s in look]
    out = pd.DataFrame(rows, columns=["lg", "team", "date", "comp"]).drop_duplicates(["lg", "team", "date"])
    hist_days = len({(c, d) for c, d in zip(done.comp, done.day)}) if len(done) else 0
    need = len(_days_needed(today)) * len(COMPS)
    msg = (f"{len(out)} cup/European games for our teams · history {min(100, round(100 * hist_days / max(1, need)))}% loaded"
           + (f" · {errs} fetch errors" if errs else ""))
    return out, msg
