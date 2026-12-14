"""Target: the one goals pick per game (over/under 1.5, 2.5, 3.5 or both teams to score).

Choice: among markets your books price, the best positive-EV pick (model blended with Pinnacle, like the
other bets). If nothing is priced or nothing has value, the most likely goals market between 55% and 80%
from the model alone. Priced targets record the price, so the Results page can show units won or lost.
Commentary on the side of the model's calls: it never changes a projection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import over_wl, score_mat
from .markets import BOOK_NAMES

LINES = (1.5, 2.5, 3.5)
LOW_TOTAL = 2.3   # in games expected below this, unders hit ~11 points less often than both model and Pinnacle said
                  # (2,029 holdout games, checked 12/14), so the Target never picks an under there


def model_probs(lh: float, la: float, rho: float) -> dict:
    M = score_mat([lh], [la], rho)
    k = int(round(M.shape[1] ** 0.5))
    G = M[0].reshape(k, k)
    out = {}
    for L in LINES:
        w, l = over_wl(M, np.array([L]))
        out[("total", "over", L)] = float(w[0]); out[("total", "under", L)] = float(l[0])
    btts = float(G[1:, 1:].sum())
    out[("btts", "yes", None)] = btts; out[("btts", "no", None)] = 1 - btts
    return out


def _am(dec: float) -> str:
    return f"+{round((dec - 1) * 100)}" if dec >= 2 else f"-{round(100 / (dec - 1))}"


def label(market: str, side: str, line) -> str:
    if market == "btts":
        return "Both teams to score" if side == "yes" else "Both teams to score: no"
    return f"{side.capitalize()} {line:g} goals"


def _p_at(lh, la, rho, side, L):
    w, l = over_wl(score_mat([lh], [la], rho), np.array([float(L)]))
    return float((w if side == "over" else l)[0])


def _ev(lh, la, rho, side, L, p_bl, p_mod, dec):
    """EV per unit. Whole-number lines can push: scale the blended win chance by the model's win/(win+lose) split."""
    if float(L).is_integer():
        w, l = over_wl(score_mat([lh], [la], rho), np.array([L]))
        win, lose = (w[0], l[0]) if side == "over" else (l[0], w[0])
        push = max(0.0, 1 - win - lose)
        return p_bl * dec - (1 - p_bl - push) - p_bl   # p_bl already = win chance; push returns stake
    return p_bl * dec - 1


def choose(lh, la, rho, odds: pd.DataFrame | None, my_books: set, w_model: float, min_ev: float = 0.02,
           mk_lh: float | None = None, mk_la: float | None = None) -> dict | None:
    """odds: latest rows for this game (book, market, outcome, point, price decimal).
    mk_lh / mk_la: Pinnacle-implied goals, used for the sharp view at lines Pinnacle doesn't price directly."""
    if not (np.isfinite(lh) and np.isfinite(la)):
        return None
    pm = model_probs(lh, la, rho)
    no_under = lh + la < LOW_TOTAL
    if no_under:
        pm = {k: v for k, v in pm.items() if not (k[0] == "total" and k[1] == "under") and k != ("btts", "no", None)}
    sharp_ok = mk_lh is not None and mk_la is not None and np.isfinite(mk_lh) and np.isfinite(mk_la)
    cands = []
    if odds is not None and len(odds):
        tot = odds[(odds.market == "totals") & odds.point.notna()]
        pin = tot[tot.book == "pinnacle"]
        mine = tot[tot.book.isin(my_books - {"pinnacle"})]
        for (side, L), g in mine.groupby(["outcome", "point"]):
            if no_under and side == "under":
                continue
            key = ("total", side, float(L))
            p_mod = pm[key] if key in pm else _p_at(lh, la, rho, side, L)
            # sharp: Pinnacle no-vig at the same line
            pp = pin[pin.point == L]
            p_sh = None
            if {"over", "under"} <= set(pp.outcome):
                io, iu = 1 / pp[pp.outcome == "over"].price.iloc[-1], 1 / pp[pp.outcome == "under"].price.iloc[-1]
                p_sh = (io if side == "over" else iu) / (io + iu)
            elif sharp_ok:   # Pinnacle's implied goals at this line (it often only posts quarter lines)
                p_sh = _p_at(mk_lh, mk_la, rho, side, L)
            p_bl = w_model * p_mod + (1 - w_model) * p_sh if p_sh is not None else p_mod
            best = g.loc[g.price.idxmax()]
            dec = float(best.price)
            cands.append(dict(market="total", side=side, line=float(L), p_model=p_mod, p_sharp=p_sh, p_blend=p_bl,
                              book=BOOK_NAMES.get(best.book, best.book), price_dec=dec, price_am=_am(dec), p_book=1 / dec,
                              ev=_ev(lh, la, rho, side, float(L), p_bl, p_mod, dec)))
    val = [c for c in cands if c["ev"] >= min_ev and c["p_blend"] >= 0.5 and c["price_dec"] >= 1.3]
    if val:
        t = max(val, key=lambda c: (c["ev"], c["p_blend"]))
        t["kind"] = "value"
    elif (pri := [c for c in cands if 0.5 <= c["p_blend"] <= 0.80 and c["price_dec"] >= 1.3]):
        t = max(pri, key=lambda c: c["p_blend"])   # no value anywhere: the likeliest priced pick, still tracked in units
        t["kind"] = "likely"
    else:
        pool = [(k, p) for k, p in pm.items() if 0.55 <= p <= 0.80]
        if not pool:
            return None
        (m, s, L), p = max(pool, key=lambda kp: kp[1])
        p_sh = (_p_at(mk_lh, mk_la, rho, s, L) if m == "total" else None) if sharp_ok else None
        t = dict(market=m, side=s, line=L, p_model=p, p_sharp=p_sh, p_blend=p, book=None, price_dec=None, price_am=None, p_book=None, ev=None)
        pr = [c for c in cands if c["market"] == m and c["side"] == s and c["line"] == L]
        if pr:   # priced but no value: show the price anyway
            t.update({k: pr[0][k] for k in ("p_sharp", "p_blend", "book", "price_dec", "price_am", "p_book", "ev")})
        t["kind"] = "likely"
    t["label"] = label(t["market"], t["side"], t["line"])
    for k in ("p_model", "p_sharp", "p_blend", "p_book", "ev"):
        if t.get(k) is not None:
            t[k] = round(float(t[k]), 4)
    return t


def grade(t: dict, hg: int, ag: int) -> tuple[str, float | None]:
    if t["market"] == "btts":
        won = (hg > 0 and ag > 0) == (t["side"] == "yes")
        res = "WIN" if won else "LOSS"
    else:
        tot, L = hg + ag, float(t["line"])
        if tot == L:
            res = "PUSH"
        else:
            res = "WIN" if (tot > L) == (t["side"] == "over") else "LOSS"
    dec = t.get("price_dec")
    units = None if not dec else (dec - 1 if res == "WIN" else -1.0 if res == "LOSS" else 0.0)
    return res, (round(units, 4) if units is not None else None)
