"""From expected goals + market to the calls the sheet shows.

Projection calls (independent model, no odds):
  * Winner + confidence tier (#1): STRONG when the top result is >= 60%; LEAN when >= 47% and at least
    8 points clear of the next; otherwise NO CLEAR WINNER and the safer double chance is shown.
  * Spread call at the half line (±0.5, ±1.5, …) nearest the sharp main line; total call at the sharp main line (#2),
    with the model's own fair lines beside them. Spread bets are only priced on half lines.

Bets (priced): one side bet per game (moneyline OR spread, whichever scores higher, always on the
projected side) and one total bet (projected side). Probabilities for pricing are the model blended
with the sharp no-vig market (w_model); EV is computed at your best book price. BET / LEAN thresholds
are EV-based; an edge bigger than max_edge over the sharp market is treated as missing news (PASS).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import fair_line, home_ah_wl, over_wl, probs1x2, score_mat, share
from .markets import BOOK_NAMES, dec_to_am

AH_GRID = np.arange(-3.5, 3.51, 1.0)   # half lines only (-3.5 … +3.5): the user's books don't offer quarter / whole spreads
HALF = lambda x: np.isfinite(x) and abs(abs(x) % 1 - 0.5) < 1e-9
TOT_GRID = np.arange(0.5, 6.01, 0.25)


def fmt_line(x):
    if not np.isfinite(x):
        return ""
    s = f"{x:+.2f}".rstrip("0").rstrip(".")
    return "PK" if abs(x) < 1e-9 else s


def tier_of(p, S):
    srt = sorted(p, reverse=True)
    if srt[0] >= S.strong_win:
        return "STRONG"
    if srt[0] >= S.lean_win and srt[0] - srt[1] >= S.lean_gap:
        return "LEAN"
    return "NO CLEAR WINNER"


def score_ev(ev):
    """EV -> 0-10: 2% = 5 (LEAN), 3% = 7 (BET), 6%+ = 10."""
    if not np.isfinite(ev) or ev <= 0:
        return 0.0
    if ev < 0.02:
        return round(ev / 0.02 * 5, 1)
    if ev < 0.03:
        return round(5 + (ev - 0.02) / 0.01 * 2, 1)
    return round(min(10.0, 7 + (ev - 0.03) / 0.03 * 3), 1)


def _wl_side(M, market, outcome, point):
    """(win, lose) expected fractions for one bet (point = home line for spreads)."""
    if market == "h2h":
        h, d, a = probs1x2(M)
        p = {"home": h, "draw": d, "away": a}[outcome]
        return p, 1 - p
    if market == "spreads":
        w, l = home_ah_wl(M, np.array([point]))
        return (w, l) if outcome == "home" else (l, w)
    if market == "totals":
        w, l = over_wl(M, np.array([point]))
        return (w, l) if outcome == "over" else (l, w)
    raise ValueError(market)


def game_calls(row: pd.Series, mk: dict, S) -> dict:
    """row: lh, la (model). mk: markets.summarize output."""
    rho = S.rho
    Mm = score_mat([row.lh], [row.la], rho)
    pH, pD, pA = (float(x[0]) for x in probs1x2(Mm))
    names = (row.home, "Draw", row.away)
    probs = (pH, pD, pA)
    top = int(np.argmax(probs))
    tier = tier_of(probs, S)
    o = dict(pH=pH, pD=pD, pA=pA, tier=tier, win_idx=top)
    if tier == "NO CLEAR WINNER":
        dc = [(pH + pD, f"{row.home} or draw"), (pA + pD, f"{row.away} or draw")]
        p, nm = max(dc)
        o["winner_call"] = f"No clear winner · {nm} {p:.0%}"
        o["winner_short"] = "No clear winner"
    else:
        o["winner_call"] = f"{names[top]}" + (" win" if top != 1 else "")
        o["winner_short"] = names[top]
    o["win_p"] = probs[top]
    # most likely score for the called result
    grid = Mm[0].reshape(11, 11)
    I, J = np.indices(grid.shape)
    mask = (I > J) if top == 0 else (I == J) if top == 1 else (I < J)
    k = np.argmax(np.where(mask, grid, -1))
    o["score"] = f"{k // 11} - {k % 11}"
    # fair lines
    fa, _ = fair_line(Mm, "ah", AH_GRID); ft, _ = fair_line(Mm, "over", TOT_GRID)
    o["fair_ah"], o["fair_tot"] = float(fa[0]), float(ft[0])
    # market score matrix (for the half-line spread choice and for bet pricing)
    Mk = score_mat([mk["mk_lh"]], [mk["mk_la"]], rho) if np.isfinite(mk.get("mk_lh", np.nan)) else None
    # calls: spread at the half line nearest the sharp main line (the one the market prices closest to 50/50)
    L, T = mk.get("ah_line", np.nan), mk.get("tot_line", np.nan)
    if np.isfinite(L):
        cands = [h for h in np.arange(-3.5, 3.51, 1.0) if abs(h - L) <= 0.75 + 1e-9]
        ref = Mk if Mk is not None else Mm
        def bal(h):
            w_, l_ = home_ah_wl(ref, np.array([h])); return abs(float(share(w_, l_)[0]) - 0.5)
        L = min(cands, key=bal)
        wk_, lk_ = home_ah_wl(ref, np.array([L])); o["ah_mk_p"] = float(share(wk_, lk_)[0]) if Mk is not None else np.nan
        w, l = home_ah_wl(Mm, np.array([L])); s = float(share(w, l)[0])
        side = "home" if s >= 0.5 else "away"
        o.update(ah_line=L, ah_side=side, ah_p=s if side == "home" else 1 - s,
                 ah_call=f"{row.home if side == 'home' else row.away} {fmt_line(L if side == 'home' else -L)}")
    if np.isfinite(T):
        w, l = over_wl(Mm, np.array([T])); s = float(share(w, l)[0])
        side = "over" if s >= 0.5 else "under"
        o.update(tot_line=T, tot_side=side, tot_p=s if side == "over" else 1 - s,
                 tot_call=f"{'Over' if side == 'over' else 'Under'} {T:g}")
    # ---------------- bets: blend with the sharp market
    if np.isfinite(mk.get("mk_lh", np.nan)):
        w = S.w_model
        bh = float(np.exp(w * np.log(row.lh) + (1 - w) * np.log(mk["mk_lh"])))
        ba = float(np.exp(w * np.log(row.la) + (1 - w) * np.log(mk["mk_la"])))
        Mb = score_mat([bh], [ba], rho)
    else:
        Mb = None
    o["bets"] = []
    if Mb is None or not mk.get("prices"):
        return o
    min_dec = (1 + 100 / -S.min_odds) if S.min_odds < 0 else (1 + S.min_odds / 100)
    side_out = {0: "home", 2: "away"}.get(top)
    for c in mk["prices"]:
        mkt, oc, pt, price = c["market"], c["outcome"], c["point"], c["price"]
        if mkt not in ("h2h", "spreads", "totals"):
            continue
        # projection direction only
        if mkt == "h2h" and (side_out is None or tier == "NO CLEAR WINNER" or oc != side_out):
            continue
        if mkt == "spreads" and ("ah_side" not in o or oc != o["ah_side"] or not HALF(pt)):
            continue
        if mkt == "totals" and ("tot_side" not in o or oc != o["tot_side"]):
            continue
        if price < min_dec:
            continue
        wb, lb = (float(np.ravel(x)[0]) for x in _wl_side(Mb, mkt, oc, pt))
        wk, lk = (float(np.ravel(x)[0]) for x in _wl_side(Mk, mkt, oc, pt))
        ev = wb * (price - 1) - lb
        wm, lm = (float(np.ravel(x)[0]) for x in _wl_side(Mm, mkt, oc, pt))
        gap = share(np.array([wm]), np.array([lm]))[0] - share(np.array([wk]), np.array([lk]))[0]
        sc = score_ev(ev)
        flag = ""
        if gap > S.max_edge:   # model far above the sharp market: usually news the model has not seen
            sc, flag = 0.0, f"model {gap * 100:.0f} pts above Pinnacle - check team news"
        label = "BET" if ev >= S.bet_ev and sc > 0 else "LEAN" if ev >= S.lean_ev and sc > 0 else "PASS"
        if mkt == "h2h":
            pick = f"{row.home if oc == 'home' else row.away} ML"
        elif mkt == "spreads":
            pick = f"{row.home if oc == 'home' else row.away} {fmt_line(pt if oc == 'home' else -pt)}"
        else:
            pick = f"{oc.title()} {pt:g}"
        o["bets"].append(dict(market={"h2h": "ML", "spreads": "Spread", "totals": "Total"}[mkt], outcome=oc, point=pt,
                              pick=pick, book=BOOK_NAMES.get(c["book"], c["book"]), price=price, am=dec_to_am(price),
                              p_model=float(share(*(np.ravel(x) for x in _wl_side(Mm, mkt, oc, pt)))[0]),
                              p_blend=float(share(np.array([wb]), np.array([lb]))[0]), p_market=float(share(np.array([wk]), np.array([lk]))[0]),
                              ev=ev, score=sc, label=label, note=flag))
    # keep the best price per (market) and pick ONE side bet (ML or spread) + one total
    best = {}
    for b in o["bets"]:
        k = "side" if b["market"] in ("ML", "Spread") else "total"
        if k not in best or (b["score"], b["ev"]) > (best[k]["score"], best[k]["ev"]):
            best[k] = b
    o["side_bet"], o["total_bet"] = best.get("side"), best.get("total")
    cands = [b for b in (o["side_bet"], o["total_bet"]) if b]
    o["best_bet"] = max(cands, key=lambda b: (b["score"], b["ev"])) if cands else None
    return o


# ------------------------------------------------------------------ value bets (model only)
def nb_over(m, phi, line):
    """P(X > line) for a negative binomial with mean m and variance phi * m."""
    from scipy.stats import nbinom, poisson
    k = np.floor(line)
    if phi <= 1.0001:
        return float(1 - poisson.cdf(k, m))
    r = m / (phi - 1); q = r / (r + m)
    return float(1 - nbinom.cdf(k, r, q))


def fair_am(p):
    if not (0 < p < 1):
        return ""
    return dec_to_am(1 / p)


def value_bets(row, mk, corners, S):
    """Team totals (goals) and corners where the model is >= value_min_p. Model only; the book price is
    shown when the Odds API has the market, so you can see if it beats the fair odds."""
    out = []
    Mm = score_mat([row.lh], [row.la], S.rho)[0].reshape(11, 11)
    marg = {"home": Mm.sum(1), "away": Mm.sum(0)}
    tts = mk.get("team_totals", []) if mk else []
    for side, team, lam_mk in (("home", row.home, mk.get("mk_lh", np.nan) if mk else np.nan),
                               ("away", row.away, mk.get("mk_la", np.nan) if mk else np.nan)):
        pts = [t["point"] for t in tts if t["outcome"].startswith(side)]
        if pts:
            line = float(pd.Series(pts).mode().iloc[0])
        else:
            ref = lam_mk if np.isfinite(lam_mk) else (row.lh if side == "home" else row.la)
            line = max(0.5, np.floor(ref) + 0.5)
        pmf = marg[side]
        po = float(pmf[np.arange(11) > line].sum())
        oc = "over" if po >= 0.5 else "under"
        p = po if oc == "over" else 1 - po
        if p < S.value_min_p:
            continue
        price = [t for t in tts if t["outcome"] == f"{side}_{oc}" and abs(t["point"] - line) < 1e-9 and t["book"] != "pinnacle"]
        bp = max(price, key=lambda t: t["price"]) if price else None
        out.append(dict(market="Team total", pick=f"{team} {oc.title()} {line:g} goals", subj=side, stat="goals", side=oc.title(),
                        line=line, p=p, proj=f"{(row.lh if side == 'home' else row.la):.2f}", fair=fair_am(p),
                        book=BOOK_NAMES.get(bp["book"], bp["book"]) if bp else "", book_am=dec_to_am(bp["price"]) if bp else "",
                        ev=(p * bp["price"] - 1) if bp else np.nan))
    if corners is not None and np.isfinite(corners.get("h", np.nan)):
        c = corners
        cl = mk.get("corners", []) if mk else []

        def book_line(market, prefix, mean):
            pts = [t["point"] for t in cl if t["market"] == market and t["outcome"].startswith(prefix) and t["point"] is not None]
            return float(pd.Series(pts).mode().iloc[0]) if pts else max(0.5, np.floor(mean) + 0.5)

        def book_price(market, outcome, line):
            ps = [t for t in cl if t["market"] == market and t["outcome"] == outcome and abs(t["point"] - line) < 1e-9 and t["book"] != "pinnacle"]
            return max(ps, key=lambda t: t["price"]) if ps else None

        m = c["lgm"] + 0.65 * (c["h"] + c["a"] - c["lgm"])
        specs = [("Corners", "corners", "", "total", f"", m, c["phiT"])] + \
                [("Team corners", "team_corners", f"{side}_", side, f"{team} ", mm, c["phiTeam"])
                 for side, team, mm in (("home", row.home, c["h"]), ("away", row.away, c["a"]))]
        for label, mkt_key, prefix, subj, who, mean, phi in specs:
            line = book_line(mkt_key, prefix, mean)
            po = nb_over(mean, phi, line); oc = "Over" if po >= 0.5 else "Under"; p = max(po, 1 - po)
            if p < S.value_min_p:
                continue
            bp = book_price(mkt_key, f"{prefix}{oc.lower()}", line)
            out.append(dict(market=label, pick=f"{who}{oc} {line:g} corners", subj=subj, stat="corners", side=oc, line=line, p=p,
                            proj=f"{mean:.1f}", fair=fair_am(p), book=BOOK_NAMES.get(bp["book"], bp["book"]) if bp else "",
                            book_am=dec_to_am(bp["price"]) if bp else "", ev=(p * bp["price"] - 1) if bp else np.nan))
    return out


def corner_model(hist: pd.DataFrame, fixtures: pd.DataFrame, today_day: int) -> dict:
    """Corner ratings per league (backtest-tuned: k=40, half-life 120 days, last 400 days)."""
    from ..core import fit_pr
    res = {}
    for lg, fx in fixtures.groupby("lg"):
        g = hist[(hist.lg == lg) & hist.hc.notna() & hist.ac.notna() & (hist.day >= today_day - 400)]
        if len(g) < 60:
            continue
        teams = pd.Index(sorted(set(g.home) | set(g.away) | set(fx.home) | set(fx.away)))
        hi, ai = teams.get_indexer(g.home), teams.get_indexer(g.away)
        w = 0.5 ** ((today_day - g.day.values) / 120)
        mu, hfa, att, de = fit_pr(hi, ai, g.hc.values.astype(float), g.ac.values.astype(float), w, len(teams), 40.0)
        lgm = float(np.average(g.hc + g.ac, weights=w))
        for i, r in fx.iterrows():
            h, a = teams.get_loc(r.home), teams.get_loc(r.away)
            res[i] = dict(h=float(np.exp(mu + hfa + att[h] - de[a])), a=float(np.exp(mu + att[a] - de[h])),
                          lgm=lgm, phiT=1.15, phiTeam=1.45)
    return res
