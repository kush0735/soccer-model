"""Odds snapshot -> per-game market summary.

Main lines (#2): the line every projection call is made at is the SHARP MAIN LINE - Pinnacle's
Asian handicap and total (the line Pinnacle prices closest to even money). If Pinnacle is missing,
the most common line across books. A game is never forced onto 2.5.

For bets, every price at your books for that market is a candidate (US books often hang a different
total, e.g. 2.5 at -150 when Pinnacle is at 2.75 even); each is valued with the model at its own line.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import devig_power, devig_prop, invert

BOOK_NAMES = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars",
              "espnbet": "ESPN BET", "fanatics": "Fanatics", "betrivers": "BetRivers", "ballybet": "Bally Bet",
              "hardrockbet": "Hard Rock", "pinnacle": "Pinnacle"}


def dec_to_am(d):
    d = float(d)
    if not np.isfinite(d) or d <= 1:
        return ""
    return f"+{round((d - 1) * 100)}" if d >= 2 else f"{round(-100 / (d - 1))}"


def am_to_dec(a):
    a = float(a)
    return 1 + a / 100 if a > 0 else 1 + 100 / -a


def _main_line(df: pd.DataFrame, a: str, b: str):
    """Line whose two prices are closest to each other (the main line) and its prices."""
    best = None
    for pt, g in df.groupby("point"):
        pa = g[g.outcome == a].price.max(); pb = g[g.outcome == b].price.max()
        if not (np.isfinite(pa) and np.isfinite(pb)):
            continue
        d = abs(1 / pa - 1 / pb)
        if best is None or d < best[0]:
            best = (d, float(pt), float(pa), float(pb))
    return best


def summarize(odds: pd.DataFrame, rho=-0.08, my_books=()) -> dict:
    """odds: latest rows for ONE event. Returns market dict."""
    out = dict(pH=np.nan, pD=np.nan, pA=np.nan, ah_line=np.nan, p_ah_home=np.nan, tot_line=np.nan, p_over=np.nan,
               mk_lh=np.nan, mk_la=np.nan, sharp="", line_src="")
    pin = odds[odds.book == "pinnacle"]
    src = pin if len(pin) else odds
    out["sharp"] = "Pinnacle" if len(pin) else "consensus"
    h2h = src[src.market == "h2h"]
    if len(h2h):
        q = h2h.groupby("outcome").price.median() if not len(pin) else h2h.groupby("outcome").price.max()
        if {"home", "draw", "away"} <= set(q.index):
            p = devig_power(np.array([[q["home"], q["draw"], q["away"]]]))[0]
            out["pH"], out["pD"], out["pA"] = p
            out["h2h_sharp"] = (q["home"], q["draw"], q["away"])
    for mkt, a, b, lk, pk in (("spreads", "home", "away", "ah_line", "p_ah_home"), ("totals", "over", "under", "tot_line", "p_over")):
        s = src[src.market == mkt]
        if not len(s) and len(pin):
            s = odds[odds.market == mkt]   # Pinnacle missing this market: consensus
        if not len(s):
            continue
        if mkt == "spreads":
            s = s.copy()
            s.loc[s.outcome == "away", "point"] = -s.loc[s.outcome == "away", "point"]   # store as home line
        ml = _main_line(s, a, b)
        if ml:
            out[lk] = ml[1]
            out[pk] = float(devig_prop(np.array([[ml[2], ml[3]]]))[0, 0])
            out[f"{mkt}_sharp"] = (ml[2], ml[3])
    if np.isfinite(out["pH"]):
        r = invert(np.array([out["pH"]]), np.array([out["pA"]]), np.array([out["p_over"]]), np.array([out["tot_line"]]),
                   np.array([out["p_ah_home"]]), np.array([out["ah_line"]]), rho)
        out["mk_lh"], out["mk_la"] = float(r[0][0]), float(r[1][0])
    # ---- prices at your books (decimal), every line
    mine = odds[odds.book.isin(my_books)]
    cand = []
    for _, r in mine.iterrows():
        pt = r.point
        if r.market == "spreads":
            pt = r.point if r.outcome == "home" else -r.point     # home line
        cand.append(dict(book=r.book, market=r.market, outcome=r.outcome, point=pt, price=float(r.price)))
    out["prices"] = cand
    # team totals (all books incl. Pinnacle, for the line)
    tt = odds[odds.market == "team_totals"]
    out["team_totals"] = tt[["book", "outcome", "point", "price"]].to_dict("records") if len(tt) else []
    cc = odds[odds.market.isin(["corners", "team_corners"])]
    out["corners"] = cc[["book", "market", "outcome", "point", "price"]].to_dict("records") if len(cc) else []
    return out
