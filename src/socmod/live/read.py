"""Match Read: a short written analysis of each game, built only from numbers the pipeline already has.
Commentary only. It never changes a probability. Sections: form (results vs chances), rest and schedule,
matchup, model vs market, and a trap check on the market favourite."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .sources.espn_other import COMP_NAME

LEAGUE_NAME = {"EPL": "Premier League", "BUN": "Bundesliga", "SA": "Serie A", "L1": "Ligue 1", "LL": "La Liga"}


def _num(s, i=0):
    m = re.findall(r"[-+]?\d+(?:\.\d+)?", s or "")
    return float(m[i]) if len(m) > i else None


def _ord(n):
    n = int(n)
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def schedule(team_dates: dict, other: pd.DataFrame | None, lg_fd: str, lg_code: str, team: str, ko: pd.Timestamp) -> dict:
    """Last match (date, competition, days ago), matches in the 14 days before, and any cup/European match
    within 4 days after this one."""
    d0 = ko.tz_convert("UTC").tz_localize(None).normalize()
    items = [(pd.Timestamp(d), LEAGUE_NAME.get(lg_code, "league")) for d in team_dates.get((lg_fd, team), [])]
    if other is not None and len(other):
        o = other[(other.lg == lg_fd) & (other.team == team)]
        items += [(pd.Timestamp(d), COMP_NAME.get(c, c)) for d, c in zip(o.date, o.comp)]
    before = sorted([x for x in items if x[0] < d0])
    after = sorted([x for x in items if d0 < x[0] <= d0 + pd.Timedelta(days=4) and x[1] != LEAGUE_NAME.get(lg_code)])
    out = {"g14": sum(1 for x in before if x[0] >= d0 - pd.Timedelta(days=14))}
    if before:
        out.update(last_date=before[-1][0], last_comp=before[-1][1], rest=int((d0 - before[-1][0]).days))
    if after:
        out.update(next_comp=after[0][1], next_in=int((after[0][0] - d0).days))
    return out


def build(p: dict, slots: dict, sh: dict, sa: dict) -> dict:
    """p = projection row (home, away, ph, pd, pa, mk_ph.., model_lh/la, tier, winner_call); slots = Match Insights cells;
    sh / sa = schedule() for home / away. Returns {headline, sections: [{title, text}], flags: [...], verdict}."""
    v = lambda k: (slots.get(k) or ["", ""])[0]
    H, A = p["home"], p["away"]
    secs, flags = [], []

    # ---------- form: results vs chances
    def form_text(side, T):
        fm = v(f"gl.2.{side}")                      # "D L D L L · 2 pts"
        pts = _num(fm.split("·")[-1]) if "·" in fm else None
        res = fm.split("·")[0].strip()
        sc = _num(v(f"gl.5.{side}")); cc = _num(v(f"gl.6.{side}"))   # goals vs xG, conceded vs xGA (last 5)
        lvl = v(f"gl.4.{side}")
        opp = _num(lvl); lvl_w = "tough" if "tough" in lvl else "soft" if "soft" in lvl else "average"
        luck = (sc or 0) - (cc or 0)
        if pts is None:
            return None, 0.0, None
        art = "an" if lvl_w == "average" else "a"
        t = f"{T} have {int(pts)} points from their last five ({res}) against {art} {lvl_w} run of opponents"
        t += f" (average table position {_ord(round(opp))})." if opp else "."
        if sc is not None and cc is not None:
            bits = []
            if abs(sc) >= 0.5:
                bits.append(f"scored {abs(sc):.1f} {'more' if sc > 0 else 'fewer'}")
            if abs(cc) >= 0.5:
                bits.append(f"conceded {abs(cc):.1f} {'more' if cc > 0 else 'fewer'}")
            detail = f" (they {' and '.join(bits)} than expected against those opponents)" if bits else ""
            if luck >= 1.5:
                t += f" Those results flatter them{detail}."
            elif luck <= -1.5:
                t += f" They've done better than the results show{detail}."
            else:
                t += " Their goals for and against are close to what was expected against those opponents, so the results are fair."
        return t, luck, pts
    th, luck_h, pts_h = form_text("h", H)
    ta, luck_a, pts_a = form_text("a", A)
    if th or ta:
        secs.append({"title": "Form: results vs chances", "text": " ".join(x for x in (th, ta) if x)})

    # ---------- rest and schedule
    def sched_text(T, s):
        if "rest" not in s:
            return None
        t = f"{T} last played {s['rest']} day{'s' if s['rest'] != 1 else ''} before this ({s['last_comp']})"
        t += f" and have {s['g14']} games in the previous 14 days" if s["g14"] >= 3 else ""
        t += "."
        if "next_comp" in s:
            t += f" {s['next_comp']} follows {s['next_in']} day{'s' if s['next_in'] != 1 else ''} later, so rotation is possible."
        return t
    rh, ra = sched_text(H, sh), sched_text(A, sa)
    if rh or ra:
        txt = " ".join(x for x in (rh, ra) if x)
        if "rest" in sh and "rest" in sa:
            d = sh["rest"] - sa["rest"]
            if abs(d) >= 2 and min(sh["rest"], sa["rest"]) <= 4:
                txt += f" {A if d > 0 else H} have {abs(d)} fewer days' rest."
            elif abs(d) <= 1:
                txt += " Rest is about even."
        secs.append({"title": "Rest and schedule", "text": txt})

    # ---------- matchup
    foot = v("mu.h.foot"), v("mu.a.foot")
    eh = [int(x) for x in re.findall(rf"{re.escape(A)} (\d+)", foot[0])] + [int(x) for x in re.findall(rf"{re.escape(A)} (\d+)", foot[1])]
    ehh = [int(x) for x in re.findall(rf"{re.escape(H)} (\d+)", foot[0])] + [int(x) for x in re.findall(rf"{re.escape(H)} (\d+)", foot[1])]
    if eh and ehh:
        a_e, h_e = sum(eh), sum(ehh)
        lead = H if h_e > a_e else A if a_e > h_e else None
        txt = (f"Across the 12 attack-vs-defence match-ups (chances, shots, finishing, goals, corners), {H} hold {h_e} edges and {A} {a_e}."
               + (f" On the underlying numbers {lead} are the better side here." if lead and abs(h_e - a_e) >= 3 else " Neither side has a clear edge."))
        hp, ap = v("sp.2.hh"), v("sp.2.aa")
        if hp and ap:
            txt += f" {H} average {hp} points a game at home; {A} {ap} away."
        secs.append({"title": "Matchup", "text": txt})

    # ---------- model vs market
    probs = {"home": p.get("ph"), "draw": p.get("pd"), "away": p.get("pa")}
    mk = {"home": p.get("mk_ph"), "draw": p.get("mk_pd"), "away": p.get("mk_pa")}
    nm = {"home": H, "draw": "the draw", "away": A}
    fav = None
    if all(isinstance(x, (int, float)) and np.isfinite(x) for x in mk.values()):
        fav = max(("home", "away"), key=lambda k: mk[k])
        gaps = {k: probs[k] - mk[k] for k in probs}
        big = max(gaps, key=lambda k: abs(gaps[k]))
        txt = f"The market makes {nm[fav]} favourites at {mk[fav]:.0%}; the model says {probs[fav]:.0%}."
        if abs(gaps[big]) >= 0.03:
            txt += f" The biggest disagreement is on {nm[big]}: model {probs[big]:.0%} vs market {mk[big]:.0%}."
        else:
            txt += " Model and market agree within three points on every outcome."
        txt += f" Projected score {p.get('score', '').replace(' - ', '–')} (xG {p.get('model_lh', 0):.2f} – {p.get('model_la', 0):.2f})."
        secs.append({"title": "Model vs market", "text": txt})

    # ---------- trap check on the market favourite
    if fav and mk[fav] >= 0.50:
        F, side = (H, "h") if fav == "home" else (A, "a")
        sf, so = (sh, sa) if fav == "home" else (sa, sh)
        pts_f, luck_f = (pts_h, luck_h) if fav == "home" else (pts_a, luck_a)
        if pts_f is not None and pts_f <= 5:
            flags.append(f"{F} are favourites despite {int(pts_f)} points from their last five.")
        if luck_f >= 1.5:
            flags.append(f"{F}'s recent results are better than their chances: some of that form may not last.")
        # schedule: a normal European week (4 games in 14 days, 3-4 days' rest) is priced in; only flag the extremes
        tired = "rest" in sf and "rest" in so and so["rest"] - sf["rest"] >= 3 and sf["rest"] <= 3
        if tired:
            flags.append(f"{F} have {so['rest'] - sf['rest']} fewer days' rest ({sf['last_comp']} {sf['rest']} days ago).")
        if sf.get("g14", 0) >= 5:
            flags.append(f"{F} are playing their {_ord(sf['g14'] + 1)} game in about two weeks.")
        if "next_comp" in sf and sf["next_in"] <= 3 and sf["next_comp"] in ("Champions League", "Europa League", "Conference League"):
            flags.append(f"{F} have {sf['next_comp']} in {sf['next_in']} days: possible rotation.")
        if probs[fav] <= mk[fav] - 0.04:
            flags.append(f"The model gives {F} {round((mk[fav] - probs[fav]) * 100)} points less than the market does.")
    verdict = "No trap signs" if not flags else "Possible trap" if len(flags) >= 3 else "One caution" if len(flags) == 1 else "Some caution"

    # ---------- headline
    top = max(probs, key=lambda k: probs[k] or 0)
    if fav and len(flags) >= 3:
        head = f"{nm[fav]} are favourites, but {len(flags)} warning signs point to a tighter game than the price says."
    elif str(p.get("tier", "")).startswith("NO"):
        head = f"No clear winner: {p.get('winner_call', '').replace('No clear winner · ', '')} is the safer read."
    else:
        head = f"{nm[top]} are the call ({probs[top]:.0%})" + (f", in line with the market." if fav == top and abs(probs[top] - mk[top]) < 0.03 else ".")
    return {"headline": head, "sections": secs, "flags": flags, "verdict": verdict, "fav": nm.get(fav) if fav else None}
