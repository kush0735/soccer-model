"""SportsGameOdds (sportsgameodds.com): Pinnacle + US books, billed per game (not per market), so one call
per league returns the 1X2, Asian handicap, total, team totals and corners for every upcoming game.

Output rows use the same long format as odds_api.py:
    event_id, lg, kickoff, home_src, away_src, book, market, outcome, point, price (decimal), pulled_at
markets: h2h (home/draw/away), spreads (home/away, point = that side's line), totals (over/under),
team_totals (home_over/home_under/away_over/away_under), corners (over/under), team_corners (home_over/...).

oddIDs are '{statID}-{statEntityID}-{periodID}-{betTypeID}-{sideID}'. Soccer full-time markets use periodID
'reg' (90 minutes) or 'game'; we take 'reg' when both exist. The parser is generic, and every run records
which market types it saw (status line 'SGO markets'), so an unexpected ID shows up on the Settings tab."""
from __future__ import annotations

import collections

import pandas as pd

from .http import get

BASE = "https://api.sportsgameodds.com/v2"
LEAGUE_ID = {"E0": "EPL", "D1": "BUNDESLIGA", "I1": "IT_SERIE_A", "F1": "FR_LIGUE_1", "SP1": "LA_LIGA"}


def _dec(am):
    try:
        a = float(str(am).replace("+", ""))
    except (TypeError, ValueError):
        return None
    if a == 0:
        return None
    return 1 + a / 100 if a > 0 else 1 + 100 / -a


def _num(x):
    try:
        return float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return None


class SGO:
    def __init__(self, key: str):
        self.key = key
        self.problems: list[str] = []
        self.calls = 0
        self.seen = collections.Counter()

    def league_odds(self, fd_code: str, books: list[str], starts_after=None, starts_before=None) -> pd.DataFrame:
        lid = LEAGUE_ID.get(fd_code)
        if not lid:
            return pd.DataFrame()
        now = pd.Timestamp.now(tz="UTC")
        params = {"leagueID": lid, "oddsAvailable": "true", "limit": 50, "includeOpposingOdds": "true",
                  "bookmakerID": ",".join(sorted(set(books) | {"pinnacle"}))}
        if starts_after is not None:
            params["startsAfter"] = pd.Timestamp(starts_after).isoformat()
        if starts_before is not None:
            params["startsBefore"] = pd.Timestamp(starts_before).isoformat()
        rows, cursor = [], None
        for _ in range(6):
            p = dict(params)
            if cursor:
                p["cursor"] = cursor
            r = get(f"{BASE}/events", params=p, headers={"x-api-key": self.key})
            self.calls += 1
            if r.status_code != 200:
                self.problems.append(f"{lid}: HTTP {r.status_code} {r.text[:100]}")
                break
            js = r.json()
            for ev in js.get("data", []):
                rows += self._rows(ev, fd_code, now)
            cursor = js.get("nextCursor")
            if not cursor:
                break
        return pd.DataFrame(rows)

    def _rows(self, ev, lg, now):
        teams = ev.get("teams", {})
        name = lambda t: (t.get("names", {}) or {}).get("long") or (t.get("names", {}) or {}).get("medium") or t.get("teamID", "")
        home, away = name(teams.get("home", {})), name(teams.get("away", {}))
        ko = pd.Timestamp((ev.get("status") or {}).get("startsAt"))
        base = dict(event_id=f"sgo:{ev.get('eventID')}", lg=lg, kickoff=ko, home_src=home, away_src=away, pulled_at=now)
        best_period = {}
        parsed = []
        for oid, o in (ev.get("odds") or {}).items():
            parts = oid.split("-")
            if len(parts) < 5:
                continue
            stat, ent, per, bt, side = parts[0], parts[1], parts[2], parts[3], "-".join(parts[4:])
            if per not in ("reg", "game"):
                continue
            stat_l = stat.lower()
            if stat == "points":
                kind = "goals"
            elif "corner" in stat_l:
                kind = "corners"
            else:
                continue
            if bt in ("ml3way",) and side in ("home", "away", "draw"):
                market, oc = "h2h", side
            elif bt == "sp" and side in ("home", "away"):
                market, oc = "spreads", side
            elif bt == "ou" and side in ("over", "under"):
                if kind == "goals":
                    market, oc = ("totals", side) if ent == "all" else ("team_totals", f"{ent}_{side}") if ent in ("home", "away") else (None, None)
                else:
                    market, oc = ("corners", side) if ent == "all" else ("team_corners", f"{ent}_{side}") if ent in ("home", "away") else (None, None)
                if market is None:
                    continue
            else:
                continue
            if kind == "corners" and market in ("h2h", "spreads"):
                continue
            self.seen[f"{stat}/{per}/{bt}"] += 1
            k = (market, oc)
            if per == "reg" or k not in best_period:
                best_period[k] = per
            parsed.append((k, per, market, oc, o))
        out = []
        for k, per, market, oc, o in parsed:
            if best_period.get(k) != per:
                continue
            for book, b in (o.get("byBookmaker") or {}).items():
                if b.get("available") is False:
                    continue
                price = _dec(b.get("odds"))
                if not price:
                    continue
                pt = None
                if market == "spreads":
                    pt = _num(b.get("spread"))
                elif market != "h2h":
                    pt = _num(b.get("overUnder"))
                if market != "h2h" and pt is None:
                    continue
                out.append({**base, "book": book, "market": market, "outcome": oc, "point": pt, "price": round(price, 4)})
        return out
