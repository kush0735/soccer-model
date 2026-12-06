"""The Odds API: Pinnacle (sharp) + your US books for 1X2, Asian handicap (spreads) and totals,
plus team totals per game. Prices are stored in long form:

    event_id, lg, kickoff, home_src, away_src, book, market, outcome, point, price, pulled_at

market: h2h (outcome home/draw/away), spreads (home/away, point = that side's handicap),
totals (over/under, point), team_totals (home_over/home_under/away_over/away_under, point)."""
from __future__ import annotations

import logging

import pandas as pd

from .http import get

log = logging.getLogger(__name__)
BASE = "https://api.the-odds-api.com/v4/sports"


class OddsApi:
    def __init__(self, key: str, regions="us,eu"):
        self.key, self.regions = key, regions
        self.remaining = None
        self.used = 0
        self.problems: list[str] = []

    def _get(self, path, **params):
        r = get(f"{BASE}/{path}", params={"apiKey": self.key, "oddsFormat": "decimal", **params})
        rem = r.headers.get("x-requests-remaining")
        if rem is not None:
            try:
                self.remaining = int(float(rem))
            except ValueError:
                pass
        try:
            self.used += int(float(r.headers.get("x-requests-last", 0)))
        except ValueError:
            pass
        if r.status_code != 200:
            self.problems.append(f"{path}: HTTP {r.status_code} {r.text[:120]}")
            return None
        return r.json()

    @staticmethod
    def _rows(ev, lg, now, markets=None):
        out = []
        for b in ev.get("bookmakers", []):
            for mk in b.get("markets", []):
                key = mk["key"]
                if markets and key not in markets:
                    continue
                for o in mk.get("outcomes", []):
                    name, pt = o.get("name"), o.get("point")
                    if key == "h2h":
                        oc = "home" if name == ev["home_team"] else "away" if name == ev["away_team"] else "draw"
                    elif key == "spreads":
                        oc = "home" if name == ev["home_team"] else "away"
                    elif key == "totals":
                        oc = name.lower()
                    elif key == "team_totals":
                        side = "home" if o.get("description") == ev["home_team"] else "away"
                        oc = f"{side}_{name.lower()}"
                    else:
                        continue
                    out.append(dict(event_id=ev["id"], lg=lg, kickoff=pd.Timestamp(ev["commence_time"]),
                                    home_src=ev["home_team"], away_src=ev["away_team"], book=b["key"],
                                    market=key, outcome=oc, point=pt, price=o.get("price"), pulled_at=now))
        return out

    def league_odds(self, lg, sport_key, books: list[str]) -> pd.DataFrame:
        """One call per league: 3 markets x regions credits."""
        now = pd.Timestamp.utcnow()
        js = self._get(f"{sport_key}/odds", regions=self.regions, markets="h2h,spreads,totals",
                       bookmakers=",".join(sorted(set(books) | {"pinnacle"})))
        if not js:
            return pd.DataFrame()
        rows = [r for ev in js for r in self._rows(ev, lg, now)]
        return pd.DataFrame(rows)

    def event_team_totals(self, lg, sport_key, event_id, books) -> pd.DataFrame:
        now = pd.Timestamp.utcnow()
        js = self._get(f"{sport_key}/events/{event_id}/odds", regions=self.regions, markets="team_totals",
                       bookmakers=",".join(sorted(set(books) | {"pinnacle"})))
        if not js:
            return pd.DataFrame()
        return pd.DataFrame(self._rows(js, lg, now, markets={"team_totals"}))
