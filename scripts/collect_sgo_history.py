"""Collect finished games with odds from SportsGameOdds (top 5 leagues) into data/collected/sgo_history.parquet.

Per game and market (1X2, Asian handicap, total, team totals, corners, team corners) we keep the consensus
opening and closing book odds/line and the fair (no-vig) closing odds/line. Per-bookmaker prices are not kept:
for finished games SGO shows each book's LAST price, which is often in-play.

    python scripts/collect_sgo_history.py 2024-07-01        (start date; incremental - skips games already saved)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from socmod.live.sheets import Book  # noqa: E402
from socmod.live.sources.http import get  # noqa: E402
from socmod.live.sources.sgo import LEAGUE_ID  # noqa: E402

OUT = Path("data/collected/sgo_history.parquet")
KEEP = ("ml3way", "sp", "ou")


def stat_ok(stat):
    return stat == "points" or "corner" in stat.lower()


def main(start="2024-07-01"):
    key = Book().settings().sgo_key
    have = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=["event_id"])
    seen = set(have.event_id)
    rows, n_ev = [], 0
    end = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3)
    for fd, lid in LEAGUE_ID.items():
        t0 = pd.Timestamp(start, tz="UTC")
        while t0 < end:
            t1 = min(end, t0 + pd.Timedelta(days=14))
            cursor = None
            for _ in range(20):
                p = {"leagueID": lid, "startsAfter": t0.isoformat(), "startsBefore": t1.isoformat(), "limit": 50, "finalized": "true"}
                if cursor:
                    p["cursor"] = cursor
                r = get("https://api.sportsgameodds.com/v2/events", params=p, headers={"x-api-key": key})
                if r.status_code != 200:
                    print("HTTP", r.status_code, r.text[:150]); break
                js = r.json()
                for e in js.get("data", []):
                    eid = e["eventID"]
                    if eid in seen or not (e.get("status") or {}).get("completed"):
                        continue
                    seen.add(eid); n_ev += 1
                    tm = e.get("teams", {})
                    nm = lambda t: (t.get("names") or {}).get("long") or t.get("teamID")
                    res = (e.get("results") or {}).get("reg") or (e.get("results") or {}).get("game") or {}
                    base = dict(event_id=eid, lg=fd, kickoff=e["status"].get("startsAt"), home=nm(tm.get("home", {})), away=nm(tm.get("away", {})),
                                results=json.dumps(res))
                    for oid, o in (e.get("odds") or {}).items():
                        if o.get("periodID") not in ("reg", "game") or o.get("betTypeID") not in KEEP or not stat_ok(o.get("statID", "")):
                            continue
                        rows.append({**base, "odd_id": oid, "stat": o.get("statID"), "entity": o.get("statEntityID"), "period": o.get("periodID"),
                                     "bet": o.get("betTypeID"), "side": o.get("sideID"),
                                     **{k: o.get(k) for k in ("openBookOdds", "openBookOverUnder", "openBookSpread", "closeBookOdds", "closeBookOverUnder",
                                                              "closeBookSpread", "openFairOdds", "openFairOverUnder", "openFairSpread", "closeFairOdds",
                                                              "closeFairOverUnder", "closeFairSpread", "score")}})
                cursor = js.get("nextCursor")
                if not cursor:
                    break
            t0 = t1
        print(fd, "events so far", n_ev, flush=True)
    new = pd.DataFrame(rows).astype(str)
    allr = pd.concat([have.astype(str), new], ignore_index=True) if len(have) else new
    OUT.parent.mkdir(parents=True, exist_ok=True)
    allr.to_parquet(OUT, index=False)
    print("saved", len(allr), "rows,", allr.event_id.nunique(), "games")


if __name__ == "__main__":
    main(*sys.argv[1:])
