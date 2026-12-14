"""Mirror every run into Supabase (the xG web app's database).

Writes with the service key (bypasses row-level security). Does nothing unless SUPABASE_URL and
SUPABASE_SERVICE_KEY are set, so the Sheet pipeline keeps working on its own. Every write is an
upsert on the table's primary key, so the full logs are re-sent each run and history fills itself in."""
from __future__ import annotations

import json
import logging
import math
import os

import numpy as np
import pandas as pd
import requests

from .config import TZ

log = logging.getLogger(__name__)
URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
KEY = os.environ.get("SUPABASE_SERVICE_KEY", "")


def enabled() -> bool:
    return bool(URL and KEY)


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if isinstance(v, str) and v.strip() == "":
        return None
    return v


def _upsert(table: str, rows: list[dict], on: str):
    if not rows:
        return 0
    h = {"apikey": KEY, "Content-Type": "application/json", "Prefer": "resolution=merge-duplicates,return=minimal"}
    if not KEY.startswith("sb_"):          # legacy service_role JWT also goes in Authorization; new sb_secret_ keys only in apikey
        h["Authorization"] = f"Bearer {KEY}"
    n = 0
    for i in range(0, len(rows), 500):
        chunk = [{k: _clean(v) for k, v in r.items()} for r in rows[i:i + 500]]
        r = requests.post(f"{URL}/rest/v1/{table}?on_conflict={on}", headers=h, data=json.dumps(chunk, default=str), timeout=60)
        if r.status_code >= 300:
            raise RuntimeError(f"{table}: HTTP {r.status_code} {r.text[:200]}")
        n += len(chunk)
    return n


def _et_ts(s):
    """'2026-12-06 13:11' (ET) -> ISO timestamp with offset."""
    try:
        return pd.Timestamp(s).tz_localize(TZ).isoformat()
    except Exception:
        return None


def _num(x):
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _int(x):
    f = _num(x)
    return None if f is None else int(round(f))


PROJ_MAP = {"pH": "ph", "pD": "pd", "pA": "pa", "mk_pH": "mk_ph", "mk_pD": "mk_pd", "mk_pA": "mk_pa",
            "cl_pH": "cl_ph", "cl_pD": "cl_pd", "cl_pA": "cl_pa"}
PROJ_NUM = {"model_lh", "model_la", "ph", "pd", "pa", "win_p", "ah_line", "ah_p", "tot_line", "tot_p", "fair_ah", "fair_tot",
            "mk_ph", "mk_pd", "mk_pa", "mk_lh", "mk_la", "winner_ok", "model_ll", "market_ll", "cl_ph", "cl_pd", "cl_pa", "cl_lh", "cl_la"}
PROJ_INT = {"win_idx", "hg", "ag"}


def _proj_rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.to_dict("records"):
        o = {}
        for k, v in r.items():
            c = PROJ_MAP.get(k, k)
            if c == "kickoff_iso":
                o["kickoff"] = v; continue
            if c == "logged_at":
                o[c] = _et_ts(v); continue
            o[c] = _num(v) if c in PROJ_NUM else _int(v) if c in PROJ_INT else (None if v in ("", None) else str(v))
        if o.get("game_id") and o.get("kickoff"):
            o.setdefault("status", "OPEN")
            out.append(o)
    return out


PICK_NUM = {"point", "price", "p_model", "p_blend", "p_market", "ev", "score", "units", "p_close", "clv"}


def _pick_rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.to_dict("records"):
        o = {}
        for k, v in r.items():
            if k == "kickoff_iso":
                o["kickoff"] = v; continue
            if k == "logged_at":
                o[k] = _et_ts(v); continue
            o[k] = _num(v) if k in PICK_NUM else _int(v) if k in ("hg", "ag") else (None if v in ("", None) else str(v))
        o["key"] = f"{o.get('game_id')}|{o.get('market')}|{o.get('outcome')}|{o.get('point')}"
        if o.get("game_id"):
            out.append(o)
    return out


VAL_NUM = {"line", "p", "actual", "ev"}


def _val_rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.to_dict("records"):
        o = {}
        for k, v in r.items():
            if k == "kickoff_iso":
                o["kickoff"] = v; continue
            if k == "logged_at":
                o[k] = _et_ts(v); continue
            o[k] = _num(v) if k in VAL_NUM else (None if v in ("", None) else str(v))
        if o.get("key") and o.get("game_id"):
            out.append(o)
    return out


# Settings the web app owns. Seeded from the Sheet's current values the first time; after that the app's value wins.
APP_SETTINGS = {
    "leagues_on": "Leagues the model runs (codes)",
    "my_books": "Books you can bet (lowercase keys, comma separated)",
    "sgo_key": "SportsGameOdds API key (secret)",
    "days_ahead": "Days ahead to load",
    # shown read-only in Model lab
    "w_model": "Weight on model vs sharp market for bets", "strong_win": "STRONG winner at", "lean_win": "LEAN winner at",
    "lean_gap": "LEAN gap to next result", "bet_ev": "BET at EV of at least", "lean_ev": "LEAN at EV of at least",
    "tt_min_ev": "Team totals min EV", "rho": "Dixon-Coles rho ('auto' = fitted at each weekly retrain)",
}


def apply_settings(S) -> str:
    """Overlay the app's settings on S (in place) and seed any that the app does not have yet."""
    if not enabled():
        return "off"
    r = requests.get(f"{URL}/rest/v1/settings", headers=_headers(), params={"select": "key,value"}, timeout=30)
    if r.status_code >= 300:
        raise RuntimeError(f"settings: HTTP {r.status_code} {r.text[:160]}")
    have = {o["key"]: o["value"] for o in r.json()}
    used, seed = [], []
    for k, help_ in APP_SETTINGS.items():
        cur = getattr(S, k)
        if k in have and str(have[k]).strip().lower() == "auto":
            used.append(f"{k}=auto"); setattr(S, f"{k}_auto", True)
            continue
        if k in have and have[k] not in (None, ""):
            v = have[k]
            try:
                v = type(cur)(float(v)) if isinstance(cur, (int, float)) and not isinstance(cur, bool) else v
                if isinstance(cur, int) and not isinstance(cur, bool):
                    v = int(v)
            except (TypeError, ValueError):
                continue
            if v != cur:
                setattr(S, k, v); used.append(k)
        elif k not in have:
            seed.append(dict(key=k, value=None if cur in ("", None) else str(cur), help=help_,
                             updated_at=pd.Timestamp.now(tz="UTC").isoformat()))
    if seed:
        _upsert("settings", seed, "key")
    return f"app settings: {', '.join(k for k in used if k != 'sgo_key') + (' + odds key' if 'sgo_key' in used else '') or 'same as Sheet'}" + (f" · seeded {len(seed)}" if seed else "")


def _targets(new: list[dict], proj_log) -> str:
    """Upsert today's targets (a target locks at kickoff) and grade open ones from final scores."""
    from .target import grade
    now = pd.Timestamp.now(tz="UTC")
    r = requests.get(f"{URL}/rest/v1/targets", headers=_headers(), timeout=30,
                     params={"select": "game_id,kickoff,status,market,side,line,price_dec,logged_at", "or": f"(status.eq.OPEN,kickoff.gte.\"{(now - pd.Timedelta(days=2)).isoformat()}\")", "limit": "5000"})
    if r.status_code >= 300:
        raise RuntimeError(f"targets read: HTTP {r.status_code} {r.text[:160]}")
    have = {o["game_id"]: o for o in r.json()}
    up = []
    for t in new:
        h = have.get(t["game_id"])
        if h and pd.Timestamp(h["kickoff"]) <= now:
            continue   # locked at kickoff
        if pd.Timestamp(t["kickoff"]) <= now:
            continue
        row = {k: _clean(v) for k, v in t.items()}
        row.update(status="OPEN", updated_at=now.isoformat(), logged_at=(h or {}).get("logged_at") or now.isoformat())
        up.append(row)
    n_up = _upsert("targets", up, "game_id") if up else 0
    # grading
    gl = {}
    if len(proj_log):
        g = proj_log[proj_log.status == "GRADED"]
        gl = {r.game_id: (int(float(r.hg)), int(float(r.ag))) for r in g.itertuples() if str(r.hg) not in ("", "nan")}
    gr = []
    for gid, h in have.items():
        if h["status"] == "OPEN" and gid in gl:
            res, units = grade(h, *gl[gid])
            gr.append(dict(game_id=gid, status="GRADED", hg=gl[gid][0], ag=gl[gid][1], result=res, units=units, updated_at=now.isoformat()))
    for row in gr:   # PATCH so other columns stay as they were
        rr = requests.patch(f"{URL}/rest/v1/targets", headers=_headers({"Prefer": "return=minimal"}), params={"game_id": f"eq.{row['game_id']}"},
                            data=json.dumps({k: v for k, v in row.items() if k != "game_id"}), timeout=30)
        if rr.status_code >= 300:
            raise RuntimeError(f"targets grade: HTTP {rr.status_code} {rr.text[:160]}")
    return f"{n_up} set · {len(gr)} graded"


def _headers(extra: dict | None = None) -> dict:
    h = {"apikey": KEY, "Content-Type": "application/json"}
    if not KEY.startswith("sb_"):
        h["Authorization"] = f"Bearer {KEY}"
    return {**h, **(extra or {})}


def _odds_moves(rows: list[dict]) -> int:
    """Insert only prices that changed since the last stored row for the same game/book/market/outcome/line."""
    if not rows:
        return 0
    ids = sorted({r["game_id"] for r in rows})
    last = {}
    for i in range(0, len(ids), 40):
        q = ",".join('"' + g.replace('"', '') + '"' for g in ids[i:i + 40])
        r = requests.get(f"{URL}/rest/v1/odds", headers=_headers(), timeout=60,
                         params={"select": "game_id,book,market,outcome,point,price,pulled_at", "game_id": f"in.({q})", "order": "pulled_at.asc", "limit": "50000"})
        if r.status_code >= 300:
            raise RuntimeError(f"odds read: HTTP {r.status_code} {r.text[:160]}")
        for o in r.json():
            last[(o["game_id"], o["book"], o["market"], o["outcome"], _num(o["point"]))] = float(o["price"])
    new = [r for r in rows if abs(last.get((r["game_id"], r["book"], r["market"], r["outcome"], _num(r["point"])), -1) - r["price"]) > 1e-9]
    for i in range(0, len(new), 500):
        chunk = [{k: _clean(v) for k, v in r.items()} for r in new[i:i + 500]]
        r = requests.post(f"{URL}/rest/v1/odds", headers=_headers({"Prefer": "return=minimal"}), data=json.dumps(chunk, default=str), timeout=60)
        if r.status_code >= 300:
            raise RuntimeError(f"odds: HTTP {r.status_code} {r.text[:200]}")
    return len(new)


def sync(proj_log, pick_log, val_log, status: dict, n_games: int, seconds: float, mi_last: dict | None,
         odds_hist: list[dict] | None = None, rho: float | None = None, reads: list[dict] | None = None, targets: list[dict] | None = None) -> str:
    """Returns a status line for the Settings tab."""
    if not enabled():
        return "not set up (add SUPABASE_URL and SUPABASE_SERVICE_KEY secrets)"
    pr = _proj_rows(proj_log)
    if rho is not None:   # Dixon-Coles score grid (same matrix the model prices with), 0-6 goals each side
        from ..core import score_mat
        for p in pr:
            if p.get("model_lh") and p.get("model_la"):
                Mx = score_mat([p["model_lh"]], [p["model_la"]], rho)[0]
                k = int(round(len(Mx) ** 0.5))
                p["score_grid"] = [[round(float(Mx[h * k + a]), 5) for a in range(min(k, 7))] for h in range(min(k, 7))]
            else:
                p["score_grid"] = None
    ids = {p["game_id"] for p in pr}
    pk = [p for p in _pick_rows(pick_log) if p["game_id"] in ids]
    vb = [v for v in _val_rows(val_log) if v["game_id"] in ids]
    n = {"projections": _upsert("projections", pr, "game_id"),
         "picks": _upsert("picks", pk, "key"),
         "value_bets": _upsert("value_bets", vb, "key")}
    if reads:
        n["match_reads"] = _upsert("match_reads", reads, "game_id")
    try:
        n["targets"] = _targets(targets or [], proj_log)
    except Exception as e:
        n["targets"] = f"failed {str(e)[:80]}"
    try:
        n["odds moves"] = _odds_moves(odds_hist or [])
    except Exception as e:   # price history is nice-to-have; never block the rest of the sync
        n["odds"] = f"failed {str(e)[:80]}"
    if mi_last:
        ins = [dict(game_id=gid, lg=meta["lg"], kickoff=meta["kickoff"], label=meta["label"], data=meta["slots"],
                    updated_at=pd.Timestamp.now(tz="UTC").isoformat()) for gid, meta in mi_last.get("games", {}).items()]
        n["insights"] = _upsert("insights", ins, "game_id")
        n["league_tables"] = _upsert("league_tables", [dict(t, updated_at=pd.Timestamp.now(tz="UTC").isoformat())
                                                       for t in mi_last.get("tables", [])], "lg,team")
        n["team_ratings"] = _upsert("team_ratings", mi_last.get("ratings", []), "lg,team,day")
    _upsert("runs", [dict(started_at=(pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=seconds)).isoformat(),
                          finished_at=pd.Timestamp.now(tz="UTC").isoformat(), status="ok",
                          trigger=os.environ.get("GITHUB_EVENT_NAME", "manual"), n_games=n_games, seconds=round(seconds, 1),
                          messages={k: str(v)[:500] for k, v in status.items()})], "id")
    return " · ".join(f"{k} {v}" for k, v in n.items())
