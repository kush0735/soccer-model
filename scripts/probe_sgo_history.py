"""Probe: does SportsGameOdds return odds for finished games (for building a value-bet history)?"""
import json, os, sys
import pandas as pd
sys.path.insert(0, "src")
from socmod.live.sheets import Book
from socmod.live.sources.http import get
S = Book().settings()
H = {"x-api-key": S.sgo_key}
now = pd.Timestamp.now(tz="UTC")
for start, end in ((now - pd.Timedelta(days=10), now - pd.Timedelta(days=3)), (pd.Timestamp("2025-09-01", tz="UTC"), pd.Timestamp("2025-09-20", tz="UTC"))):
    r = get("https://api.sportsgameodds.com/v2/events", params={"leagueID": "EPL", "startsAfter": start.isoformat(), "startsBefore": end.isoformat(), "limit": 5}, headers=H)
    print("window", start.date(), end.date(), "HTTP", r.status_code)
    js = r.json()
    ev = js.get("data", [])
    print("events", len(ev), "keys", sorted(ev[0].keys()) if ev else js)
    if ev:
        e = ev[0]
        print("status", json.dumps(e.get("status"))[:400])
        print("results keys", list((e.get("results") or {}).keys())[:10])
        odds = e.get("odds") or {}
        print("n odds", len(odds))
        for k in [k for k in odds if "ou" in k][:3]:
            o = odds[k]
            print(k, {kk: o.get(kk) for kk in o if kk != "byBookmaker"})
            bb = o.get("byBookmaker") or {}
            for b, v in list(bb.items())[:3]:
                print("   ", b, v)
