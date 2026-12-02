"""Turn projections into priced bets (the sheet's scoreBet_ rules), settle them, measure CLV."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import score_mat, probs1x2, over_wl, home_ah_wl, share, devig_power, devig_prop

SCORING = dict(w_model=0.35, kelly_full=0.05, max_edge=0.08, bet=7, lean=5, min_score=6, min_dec=1 + 100 / 300, full_games=8)


def model_markets(lh, la, ah_line, rho=-0.08):
    """Model probabilities: 1X2, P(over 2.5), AH home win-share and push prob at ``ah_line``."""
    M = score_mat(lh, la, rho)
    pH, pD, pA = probs1x2(M)
    wo, lo = over_wl(M, np.full(len(lh), 2.5))
    line = np.nan_to_num(ah_line, nan=0.0)
    w, l = home_ah_wl(M, line)
    return pd.DataFrame({"mH": pH, "mD": pD, "mA": pA, "mO": wo, "mAH": share(w, l), "pushAH": 1 - w - l})


def score_bet(p_model, p_mkt, dec, push, rel, S=SCORING):
    """Vectorised copy of scoreBet_ (06_project.js)."""
    has = np.isfinite(p_mkt)
    p = np.where(has, S["w_model"] * p_model + (1 - S["w_model"]) * np.nan_to_num(p_mkt), p_model)
    ev = (1 - push) * (p * dec - 1)
    kelly = ev / (dec - 1)
    edge = np.where(has, p_model - np.nan_to_num(p_mkt), p_model - 1 / dec)
    believe = np.where(edge <= S["max_edge"], 1.0, np.maximum(0, 1 - (edge - S["max_edge"]) / S["max_edge"]))
    score = np.where(dec < S["min_dec"], 0, np.clip(10 * kelly / S["kelly_full"], 0, 10) * rel * believe)
    score = np.where(has, score, score * 0.6)
    score = np.round(score, 1)
    return p, ev, edge, score


def settle_ah(line, margin):
    """Units won per 1u stake at decimal odds d -> returns (win_frac, lose_frac) for home side.
    line = home handicap; quarter lines split the stake."""
    lo = np.where(np.abs(line * 2 - np.round(line * 2)) > 1e-9, line - 0.25, line)
    hi = np.where(np.abs(line * 2 - np.round(line * 2)) > 1e-9, line + 0.25, line)
    def one(L):
        x = margin + L
        return (x > 1e-9).astype(float), (x < -1e-9).astype(float)
    w1, l1 = one(lo); w2, l2 = one(hi)
    return 0.5 * (w1 + w2), 0.5 * (l1 + l2)


def build_bets(m: pd.DataFrame, proj: pd.DataFrame, book="b365", rho=-0.08, S=SCORING) -> pd.DataFrame:
    """All 7 candidate bets per game (H/D/A, AH home/away, Over/Under 2.5) priced at ``book``,
    scored with the sheet's rules, settled, and with CLV against Pinnacle's closing no-vig price."""
    d = m.merge(proj, on="mid", how="inner").reset_index(drop=True)
    mm = model_markets(d.lh.values, d.la.values, d.open_ahl.values, rho)
    rel = np.minimum(1, np.minimum(d.gH, d.gA) / max(1, S["full_games"])) * np.where(d.knownH & d.knownA, 1, 0.5)
    # closing fair probabilities for every selection, at the OPENING line
    Mc = score_mat(np.nan_to_num(d.close_lh.values, nan=1.3), np.nan_to_num(d.close_la.values, nan=1.1), rho)
    wc, lc = home_ah_wl(Mc, np.nan_to_num(d.open_ahl.values))
    c_ah_grid = share(wc, lc)
    same_line = (d.close_ahl == d.open_ahl).values
    c_ah = np.where(same_line & d.close_pAH.notna(), d.close_pAH, c_ah_grid)
    margin = (d.hg - d.ag).values.astype(float)
    rows = []
    spec = [
        ("ML", "home", mm.mH, d.open_pH, f"{book}_h", d.close_pH, (d.res == 0).astype(float), 0 * margin),
        ("ML", "draw", mm.mD, d.open_pD, f"{book}_d", d.close_pD, (d.res == 1).astype(float), 0 * margin),
        ("ML", "away", mm.mA, d.open_pA, f"{book}_a", d.close_pA, (d.res == 2).astype(float), 0 * margin),
        ("Total", "over", mm.mO, d.open_pO, f"{book}_o", d.close_pO, (d.tg > 2.5).astype(float), 0 * margin),
        ("Total", "under", 1 - mm.mO, 1 - d.open_pO, f"{book}_u", 1 - d.close_pO, (d.tg < 2.5).astype(float), 0 * margin),
    ]
    for market, side, pm, pk, col, pc, win, _ in spec:
        dec = d[col].values
        p, ev, edge, score = score_bet(pm.values, pk.values, dec, 0.0, rel, S)
        units = np.where(win > 0, dec - 1, -1.0)
        rows.append(pd.DataFrame({"mid": d.mid, "lg": d.lg, "season": d.season, "date": d.date, "market": market, "side": side,
                                  "line": np.nan, "dec": dec, "p_model": pm.values, "p_mkt": pk.values, "p_blend": p, "ev": ev,
                                  "edge": edge, "score": score, "p_close": pc.values, "win_frac": win.values, "units": units}))
    wh, lh_ = settle_ah(d.open_ahl.values, margin)
    for side, pm, pk, col, pc, wf, lf in [
        ("home", mm.mAH, d.open_pAH, f"{book}_ahh", c_ah, wh, lh_),
        ("away", 1 - mm.mAH, 1 - d.open_pAH, f"{book}_aha", 1 - c_ah, lh_, wh),
    ]:
        dec = d[col].values
        p, ev, edge, score = score_bet(pm.values, pk.values, dec, mm.pushAH.values, rel, S)
        units = wf * (dec - 1) - lf
        rows.append(pd.DataFrame({"mid": d.mid, "lg": d.lg, "season": d.season, "date": d.date, "market": "Spread", "side": side,
                                  "line": np.where(side == "home", d.open_ahl, -d.open_ahl), "dec": dec, "p_model": pm.values,
                                  "p_mkt": pk.values, "p_blend": p, "ev": ev, "edge": edge, "score": score, "p_close": np.asarray(pc),
                                  "win_frac": wf, "units": units}))
    b = pd.concat(rows, ignore_index=True)
    b = b[np.isfinite(b.dec) & (b.dec > 1)].copy()
    # CLV: expected value of the price taken, judged by Pinnacle's closing fair probability.
    b["clv"] = b.dec * b.p_close - 1
    b["call"] = np.select([b.score >= S["bet"], b.score >= S["lean"]], ["BET", "LEAN"], "PASS")
    return b


def sheet_logged(b: pd.DataFrame, S=SCORING) -> pd.DataFrame:
    """Bets the sheet would log: games with any bet >= min_score are listed; in listed games the
    best bet of each market with score >= lean is logged (logPicks_)."""
    gmax = b.groupby("mid").score.transform("max")
    x = b[(gmax >= S["min_score"]) & (b.score >= S["lean"])]
    x = x.sort_values(["score", "ev"], ascending=False).drop_duplicates(["mid", "market"])
    return x.sort_values("date")


def summarize(b: pd.DataFrame, n_boot=2000, seed=0) -> dict:
    """ROI with a bootstrap 90% interval (games resampled), CLV, hit rate."""
    if len(b) == 0:
        return dict(n=0)
    u = b.units.values
    rng = np.random.default_rng(seed)
    g = b.groupby("mid").units.sum().values; n_g = b.groupby("mid").size().values
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    boot = g[idx].sum(1) / n_g[idx].sum(1)
    clv = b.clv.values
    return dict(n=len(b), units=float(u.sum()), roi=float(u.mean()), roi_lo=float(np.percentile(boot, 5)), roi_hi=float(np.percentile(boot, 95)),
                p_roi_pos=float((boot > 0).mean()), hit=float((b.win_frac > 0.5).mean()), avg_dec=float(b.dec.mean()),
                clv=float(np.nanmean(clv)), beat_close=float(np.nanmean(clv > 0)),
                clv_t=float(np.nanmean(clv) / (np.nanstd(clv) / np.sqrt(np.isfinite(clv).sum()))) if len(b) > 2 else np.nan)


def candidate_bets(m: pd.DataFrame, probs: pd.DataFrame, book: str, rho=-0.08) -> pd.DataFrame:
    """Generic bet table: ``probs`` has mid + any of pH,pD,pA,pO,pAH (home AH win-share at the
    opening line). Each selection is priced at ``book``; EV = p * odds - 1 (push-adjusted for AH)."""
    d = m.merge(probs, on="mid", how="inner").reset_index(drop=True)
    Mc = score_mat(np.nan_to_num(d.close_lh.values, nan=1.3), np.nan_to_num(d.close_la.values, nan=1.1), rho)
    wc, lc = home_ah_wl(Mc, np.nan_to_num(d.open_ahl.values))
    same_line = (d.close_ahl == d.open_ahl).values
    c_ah = np.where(same_line & d.close_pAH.notna(), d.close_pAH, share(wc, lc))
    push = 1 - wc - lc  # push probability at the opening line (closing-market estimate)
    margin = (d.hg - d.ag).values.astype(float)
    wh, lh_ = settle_ah(d.open_ahl.values, margin)
    sel = [
        ("ML", "home", "pH", f"{book}_h", d.close_pH, (d.res == 0) * 1.0, (d.res != 0) * 1.0, 0),
        ("ML", "draw", "pD", f"{book}_d", d.close_pD, (d.res == 1) * 1.0, (d.res != 1) * 1.0, 0),
        ("ML", "away", "pA", f"{book}_a", d.close_pA, (d.res == 2) * 1.0, (d.res != 2) * 1.0, 0),
        ("Total", "over", "pO", f"{book}_o", d.close_pO, (d.tg > 2.5) * 1.0, (d.tg < 2.5) * 1.0, 0),
        ("Total", "under", "pU", f"{book}_u", 1 - d.close_pO, (d.tg < 2.5) * 1.0, (d.tg > 2.5) * 1.0, 0),
        ("Spread", "home", "pAH", f"{book}_ahh", pd.Series(c_ah), pd.Series(wh), pd.Series(lh_), push),
        ("Spread", "away", "pAHa", f"{book}_aha", pd.Series(1 - c_ah), pd.Series(lh_), pd.Series(wh), push),
    ]
    if "pO" in d:
        d["pU"] = 1 - d.pO
    if "pAH" in d:
        d["pAHa"] = 1 - d.pAH
    rows = []
    for market, side, pcol, ocol, pc, wf, lf, pu in sel:
        if pcol not in d or ocol not in d:
            continue
        dec = d[ocol].values
        p = d[pcol].values
        ev = (1 - pu) * (p * dec - 1) if market == "Spread" else p * dec - 1
        rows.append(pd.DataFrame({"mid": d.mid, "lg": d.lg, "season": d.season, "date": d.date, "market": market, "side": side,
                                  "dec": dec, "p": p, "ev": ev, "p_close": np.asarray(pc), "win_frac": np.asarray(wf),
                                  "units": np.asarray(wf) * (dec - 1) - np.asarray(lf)}))
    b = pd.concat(rows, ignore_index=True)
    b = b[np.isfinite(b.dec) & (b.dec > 1) & np.isfinite(b.p)].copy()
    b["clv"] = b.dec * b.p_close - 1
    return b


def one_per_market(b: pd.DataFrame, min_ev: float) -> pd.DataFrame:
    """Keep the best-EV side per game and market, if it clears ``min_ev``."""
    x = b[b.ev >= min_ev].sort_values("ev", ascending=False).drop_duplicates(["mid", "market"])
    return x.sort_values("date")
