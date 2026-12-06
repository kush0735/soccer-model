"""ESPN scoreboard: upcoming fixtures (kickoff times), live / final scores and corner counts.
Free, no key. Used for the slate and for grading right after full time (football-data posts the
detailed file a day or two later)."""
from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from ..config import LEAGUES
from .http import get

log = logging.getLogger(__name__)
URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/scoreboard"


def _stat(c, names):
    for s in c.get("statistics", []) or []:
        if s.get("name") in names:
            try:
                return float(s.get("displayValue"))
            except (TypeError, ValueError):
                return None
    return None


def events(leagues=LEAGUES, start: dt.date | None = None, end: dt.date | None = None) -> tuple[pd.DataFrame, list[str]]:
    start = start or dt.date.today() - dt.timedelta(days=3)
    end = end or dt.date.today() + dt.timedelta(days=4)
    rows, probs = [], []
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    for lg in leagues:
        evs = []
        for d in days:   # one call per day (ESPN rejects date ranges for soccer)
            try:
                r = get(URL.format(lg=lg.espn), params={"dates": f"{d:%Y%m%d}", "limit": 100})
                if r.status_code != 200:
                    probs.append(f"{lg.code} {d:%m/%d}: HTTP {r.status_code}")
                    continue
                evs += r.json().get("events", [])
            except Exception as e:
                probs.append(f"{lg.code} {d:%m/%d}: {e}")
        seen = set()
        for ev in evs:
            if ev.get("id") in seen:
                continue
            seen.add(ev.get("id"))
            try:
                comp = ev["competitions"][0]
                cs = {c["homeAway"]: c for c in comp["competitors"]}
                h, a = cs["home"], cs["away"]
                st = ev.get("status", {}).get("type", {})
                rows.append(dict(
                    espn_id=str(ev["id"]), lg=lg.fd, kickoff=pd.Timestamp(ev["date"]).tz_convert("UTC"),
                    home_src=h["team"].get("displayName") or h["team"].get("name"),
                    away_src=a["team"].get("displayName") or a["team"].get("name"),
                    state=st.get("state"), completed=bool(st.get("completed")), detail=st.get("shortDetail") or st.get("detail"),
                    hg=pd.to_numeric(h.get("score"), errors="coerce"), ag=pd.to_numeric(a.get("score"), errors="coerce"),
                    hc=_stat(h, ("wonCorners", "cornerKicks")), ac=_stat(a, ("wonCorners", "cornerKicks")),
                ))
            except Exception as e:  # skip malformed event
                log.debug("espn parse %s", e)
    return pd.DataFrame(rows), probs
