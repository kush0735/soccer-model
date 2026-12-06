"""Missing players -> goal adjustments.

EPL: the official Fantasy Premier League feed (free). Expected-lineup model: each player's share of
recent minutes (last 5 gameweeks), his attacking output per 90 (xG + 0.5 xA, shrunk to the position
mean) above a replacement-level player, and his chance of playing. Same maths as the Apps Script.

Other leagues: API-Football /injuries (needs a paid plan for the current season) with the player's
season goals + assists from /players. Without a key they get no adjustment.

Output: one row per player with att (goals added to his team's expected goals, <= 0) and def
(goals added to the opponent's expected goals, >= 0)."""
from __future__ import annotations

import logging

import pandas as pd

from ..names import canon
from .http import get, get_json

log = logging.getLogger(__name__)
FPL = "https://fantasy.premierleague.com/api"
STATUS = {"i": "Injured", "s": "Suspended", "u": "Unavailable", "n": "Not in squad", "d": "Doubtful", "a": "Available"}


def fpl(known_epl) -> tuple[pd.DataFrame, str]:
    js = get_json(f"{FPL}/bootstrap-static/")
    team = {t["id"]: canon(t["name"], known_epl) for t in js["teams"]}
    done = [e["id"] for e in js["events"] if e.get("finished")]
    played = max(1, len(done))
    recent, W = done[-5:][::-1], [1, 0.85, 0.7, 0.6, 0.5]
    mins, wsum = {}, 0.0
    for i, gw in enumerate(recent):
        try:
            lj = get_json(f"{FPL}/event/{gw}/live/")
        except Exception:
            continue
        wsum += W[i]
        for e in lj["elements"]:
            mins[e["id"]] = mins.get(e["id"], 0) + W[i] * min(90, float(e["stats"].get("minutes") or 0)) / 90
    if not wsum:
        raise RuntimeError("FPL gameweek feed unavailable")
    P = []
    pos_tot = {}
    for p in js["elements"]:
        m = float(p.get("minutes") or 0)
        c = float(p.get("expected_goals") or 0) + 0.5 * float(p.get("expected_assists") or 0)
        o = dict(p=p, t=team.get(p["team"]), pos=p["element_type"], m=m, c=c, xg=float(p.get("expected_goals") or 0),
                 base=mins.get(p["id"], 0) / wsum)
        if m >= 300:
            q = pos_tot.setdefault(o["pos"], [0.0, 0.0]); q[0] += c; q[1] += m
        P.append(o)
    pos_mean = {k: (v[0] / (v[1] / 90) if v[1] else 0.1) for k, v in pos_tot.items()}
    for o in P:
        o["c90"] = (o["c"] + 3 * pos_mean.get(o["pos"], 0.1)) / (o["m"] / 90 + 3)
    repl = {}
    for k in (1, 2, 3, 4):
        v = sorted(o["c90"] for o in P if o["pos"] == k and o["m"] >= 300)
        repl[k] = v[int(len(v) * 0.25)] if v else 0
    T = {}
    for o in P:
        t = T.setdefault(o["t"], [0.0, 0.0]); t[0] += o["xg"]; t[1] += o["base"] * o["c90"]
    rows = []
    for o in P:
        p, st, ch = o["p"], o["p"]["status"], o["p"].get("chance_of_playing_next_round")
        p_play = (ch / 100) if ch is not None else {"a": 1, "d": 0.5}.get(st, 0)
        if st == "a" and p_play >= 1:
            continue
        lost = o["base"] * (1 - p_play)
        txg, tatt = T.get(o["t"], [1.3 * played, 1])
        alpha = (txg / played) / tatt if tatt > 0 else 1
        att = -alpha * lost * max(0.0, o["c90"] - repl[o["pos"]]) * 0.6
        de = lost * (0.08 if o["pos"] == 1 else 0.03 if o["pos"] == 2 else 0)
        rows.append(dict(lg="E0", team=o["t"], player=p["web_name"], pos=["", "GK", "DEF", "MID", "FWD"][o["pos"]],
                         status=STATUS.get(st, st), chance=round(p_play * 100), news=p.get("news") or "",
                         usual_share=round(o["base"], 2), output90=round(o["c90"], 2), lost=round(lost, 2),
                         att=round(att, 3), defn=round(de, 3), source="FPL expected lineup"))
    df = pd.DataFrame(rows)
    note = f"EPL: FPL expected lineups ({len(recent)} gameweeks), {int((df.lost > 0.05).sum()) if len(df) else 0} regulars at risk"
    return df, note


AF = "https://v3.football.api-sports.io"
AF_LEAGUE = {"D1": 78, "I1": 135, "F1": 61, "SP1": 140, "E0": 39}


def api_football(key, fd_codes, season_start, known_by_lg) -> tuple[pd.DataFrame, list[str]]:
    """Injuries for the given leagues (football-data codes). Impact = player's share of his team's
    goals + 0.5 x assists this season x chance he misses x 0.6 (same damping as the FPL model)."""
    H = {"x-apisports-key": key}
    rows, probs = [], []
    for fd in fd_codes:
        lid = AF_LEAGUE.get(fd)
        if not lid:
            continue
        try:
            inj = get(f"{AF}/injuries", params={"league": lid, "season": season_start}, headers=H).json()
            if inj.get("errors"):
                probs.append(f"{fd}: {inj['errors']}")
                continue
            today = pd.Timestamp.utcnow().normalize()
            items = [x for x in inj.get("response", []) if pd.Timestamp(x["fixture"]["date"]) >= today - pd.Timedelta(days=1)]
            if not items:
                continue
            teams = {x["team"]["id"]: x["team"]["name"] for x in items}
            stats = {}
            for tid in teams:
                page = 1
                while page <= 3:
                    pj = get(f"{AF}/players", params={"team": tid, "season": season_start, "page": page}, headers=H).json()
                    for pl in pj.get("response", []):
                        s = next((st for st in pl["statistics"] if st["league"]["id"] == lid), None)
                        if s:
                            stats[pl["player"]["id"]] = (s["goals"]["total"] or 0, s["goals"]["assists"] or 0, s["games"]["minutes"] or 0)
                    if page >= pj.get("paging", {}).get("total", 1):
                        break
                    page += 1
            seen = set()
            for x in items:
                pid = x["player"]["id"]
                if pid in seen:
                    continue
                seen.add(pid)
                g, a, m = stats.get(pid, (0, 0, 0))
                team = canon(x["team"]["name"], known_by_lg.get(fd, []))
                kind = (x["player"].get("type") or "").lower()
                p_miss = 0.5 if "questionable" in kind or "doubt" in kind else 1.0
                games = max(1.0, m / 90)
                contrib = (g + 0.5 * a) / max(games, 5) * min(1.0, m / (90 * 10))
                rows.append(dict(lg=fd, team=team, player=x["player"]["name"], pos="", status=x["player"].get("type", ""),
                                 chance=round((1 - p_miss) * 100), news=x["player"].get("reason", ""), usual_share=round(min(1.0, m / (90 * 10)), 2),
                                 output90=round((g + 0.5 * a) / games, 2), lost=round(p_miss * min(1.0, m / (90 * 10)), 2),
                                 att=round(-0.6 * p_miss * contrib, 3), defn=0.0, source="API-Football"))
        except Exception as e:
            probs.append(f"{fd}: {str(e)[:80]}")
    return pd.DataFrame(rows), probs


def team_adjustments(inj: pd.DataFrame, scale=1.0, cap_att=-0.4, cap_def=0.2) -> dict:
    """(lg, team) -> (att, def): att added to the team's own expected goals, def to the opponent's."""
    out = {}
    if inj is None or inj.empty:
        return out
    for (lg, team), g in inj.groupby(["lg", "team"]):
        out[(lg, team)] = (max(cap_att, scale * g.att.sum()), min(cap_def, scale * g.defn.sum()))
    return out
