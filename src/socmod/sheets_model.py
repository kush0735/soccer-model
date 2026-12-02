"""Walk-forward replica of the Google Sheets model (Apps Script v1.8).

For every match day the model is refit using only what the sheet would have known:

* history  = games played at least ``lag`` days before kickoff (football-data's
             "opening" prices are collected 1-2 days before the round, so the
             model never sees a result that happened after the price it bets into);
* snapshot = opening prices of the games in the next ``snap_ahead`` days, each
             game left out of its own projection (leave-one-out), exactly like the
             sheet's "Market Snapshots" + ``R.loo``;
* totals self-correction = EWMA of (market total - raw model total) per league.

Output: one row per game with the projected goals and the pieces behind them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import devig_power, devig_prop, fit_mr, fit_pr, invert

PARAMS = dict(
    hl_mr=90, hl_fast=20, mix=4, k_mr=0.1,          # market ratings
    hl_pr=60, k_pr=2, beta=0.15,                     # performance ratings
    alpha=0.7, sot=0.30, off=0.035,                  # goals vs shot-xG signal
    summer=120, prom_att=-0.2, prom_def=-0.2, window=400, rho=-0.08,
    snap_w=1.0, snap_ahead=3, lag=2,
    bias_on=True, bias_hl=10, bias_k=5, bias_cap=0.3,
)


# ------------------------------------------------------------------ implied goals
def market_probs(df: pd.DataFrame, src: str) -> pd.DataFrame:
    """No-vig probabilities for one price source ('open', 'close', 'b365', 'max')."""
    out = pd.DataFrame(index=df.index)
    o = df[[f"{src}_h", f"{src}_d", f"{src}_a"]].values
    ok = np.isfinite(o).all(1) & (o > 1).all(1)
    P = np.full((len(df), 3), np.nan); P[ok] = devig_power(o[ok])
    out["pH"], out["pD"], out["pA"] = P[:, 0], P[:, 1], P[:, 2]
    t = df[[f"{src}_o", f"{src}_u"]].values
    okt = np.isfinite(t).all(1) & (t > 1).all(1)
    po = np.full(len(df), np.nan); po[okt] = devig_prop(t[okt])[:, 0]
    out["pO"] = po
    hcol = f"{src}_ahh" if f"{src}_ahh" in df else None
    if hcol:
        a = df[[f"{src}_ahh", f"{src}_aha"]].values
        line = df["close_ahl" if src == "close" else "open_ahl"].values
        oka = np.isfinite(a).all(1) & (a > 1).all(1) & np.isfinite(line)
        pa = np.full(len(df), np.nan); pa[oka] = devig_prop(a[oka])[:, 0]
        out["pAH"] = pa; out["lineAH"] = np.where(oka, line, np.nan)
    else:
        out["pAH"] = np.nan; out["lineAH"] = np.nan
    return out


def add_implied(df: pd.DataFrame, rho: float = -0.08) -> pd.DataFrame:
    """Implied (lam_h, lam_a) from the opening and the closing Pinnacle markets."""
    df = df.copy()
    for src in ("open", "close"):
        m = market_probs(df, src)
        for c in ("pH", "pD", "pA", "pO", "pAH", "lineAH"):
            df[f"{src}_{c}"] = m[c]
        ok = m.pH.notna().values
        lh = np.full(len(df), np.nan); la = lh.copy(); err = lh.copy()
        lineO = np.where(m.pO.notna(), 2.5, np.nan)
        r = invert(m.pH.values[ok], m.pA.values[ok], m.pO.values[ok], lineO[ok], m.pAH.values[ok], m.lineAH.values[ok], rho)
        lh[ok], la[ok], err[ok] = r
        df[f"{src}_lh"], df[f"{src}_la"], df[f"{src}_ierr"] = lh, la, err
    return df


# ------------------------------------------------------------------ walk-forward
def _weights(age, P):
    return 0.5 ** (age / P["hl_mr"]) + P["mix"] * 0.5 ** (age / P["hl_fast"])


def walk(df: pd.DataFrame, P: dict | None = None, start: str = "2017-07-01", leagues=None, verbose=False) -> pd.DataFrame:
    P = {**PARAMS, **(P or {})}
    out = []
    for lg, g in df.groupby("lg", sort=False):
        if leagues and lg not in leagues:
            continue
        g = g.sort_values("date").reset_index(drop=True)
        teams = pd.Index(sorted(set(g.home) | set(g.away)))
        nT = len(teams)
        H = teams.get_indexer(g.home); A = teams.get_indexer(g.away)
        day = (g.date - pd.Timestamp("2000-01-01")).dt.days.values
        season = g.season.values
        ylh, yla = np.log(g.close_lh.values), np.log(g.close_la.values)
        olh, ola = g.open_lh.values, g.open_la.values
        hg, ag = g.hg.values.astype(float), g.ag.values.astype(float)
        xh = P["sot"] * g.hst.values + P["off"] * (g.hs.values - g.hst.values)
        xa = P["sot"] * g.ast.values + P["off"] * (g.as_.values - g.ast.values)
        sh = P["alpha"] * hg + (1 - P["alpha"]) * np.where(np.isfinite(xh), xh, hg)
        sa = P["alpha"] * ag + (1 - P["alpha"]) * np.where(np.isfinite(xa), xa, ag)
        bias_log = []  # (day, market total - raw total)
        test_days = np.unique(day[g.date.values >= np.datetime64(start)])
        for d in test_days:
            today = d - 1                     # the sheet runs the morning before / of the round
            cut = d - P["lag"]                # results known when the opening price was taken
            cur = season[day == d][0]
            hm = (day <= cut) & (day >= today - P["window"])
            if hm.sum() < 30:
                continue
            seen_prev = np.zeros(nT, bool)
            prev = hm & (season != cur)
            seen_prev[H[prev]] = True; seen_prev[A[prev]] = True
            pa = np.where(seen_prev, 0.0, P["prom_att"]); pdf = np.where(seen_prev, 0.0, P["prom_def"])
            age = today - day[hm] + np.where(season[hm] != cur, P["summer"], 0)
            mi = np.isfinite(ylh[hm]) & np.isfinite(yla[hm])
            hi_, ai_ = H[hm][mi], A[hm][mi]
            yh_, ya_ = ylh[hm][mi], yla[hm][mi]
            w_ = _weights(age[mi], P)
            # snapshots: opening prices of games in [d, today + snap_ahead]
            sm = (day >= d) & (day <= today + P["snap_ahead"]) & np.isfinite(olh)
            sidx = np.where(sm)[0]
            if P["snap_w"] > 0 and len(sidx):
                hi_ = np.r_[hi_, H[sidx]]; ai_ = np.r_[ai_, A[sidx]]
                yh_ = np.r_[yh_, np.log(olh[sidx])]; ya_ = np.r_[ya_, np.log(ola[sidx])]
                w_ = np.r_[w_, np.full(len(sidx), P["snap_w"] * (1 + P["mix"]))]
                n_hist = len(hi_) - len(sidx)
            else:
                n_hist = len(hi_); sidx = np.array([], int)
            mu, hfa, att, de, _ = fit_mr(hi_, ai_, yh_, ya_, w_, nT, P["k_mr"], pa, pdf, 25)
            # performance ratings
            agep = today - day[hm] + np.where(season[hm] != cur, P["summer"], 0)
            wp = 0.5 ** (agep / P["hl_pr"])
            mu2, hfa2, att2, de2 = fit_pr(H[hm], A[hm], sh[hm], sa[hm], wp, nT, P["k_pr"], pa, pdf, 25)
            # games in last 365 days (reliability)
            l365 = hm & (day >= today - 365)
            ng = np.bincount(H[l365], minlength=nT) + np.bincount(A[l365], minlength=nT)
            # bias (totals self-correction) from earlier projections
            c_t = 0.0
            if P["bias_on"] and bias_log:
                past = [r for r in bias_log if r[0] < d][-200:][::-1]
                if past:
                    wts = 0.5 ** (np.arange(len(past)) / P["bias_hl"])
                    c_t = float(np.clip((wts * np.array([r[1] for r in past])).sum() / (wts.sum() + P["bias_k"]), -P["bias_cap"], P["bias_cap"]))
            n0 = len(out)
            for i in np.where(day == d)[0]:
                h, a = H[i], A[i]
                mrh, mra = mu + hfa + att[h] - de[a], mu + att[a] - de[h]
                loo = False
                pos = np.where(sidx == i)[0]
                if len(pos):
                    keep = np.ones(len(hi_), bool); keep[n_hist + pos[0]] = False
                    f = fit_mr(hi_[keep], ai_[keep], yh_[keep], ya_[keep], w_[keep], nT, P["k_mr"], pa, pdf, 10, init=(mu, hfa, att, de))
                    mrh, mra = f[0] + f[1] + f[2][h] - f[3][a], f[0] + f[2][a] - f[3][h]
                    loo = True
                prh, pra = mu2 + hfa2 + att2[h] - de2[a], mu2 + att2[a] - de2[h]
                b = P["beta"]
                lh, la = np.exp((1 - b) * mrh + b * prh), np.exp((1 - b) * mra + b * pra)
                raw_h, raw_a = lh, la
                if c_t:
                    T0, S0 = lh + la, lh - la
                    T1 = max(0.6, T0 + c_t)
                    lh, la = max(0.05, (T1 + S0) / 2), max(0.05, (T1 - S0) / 2)
                out.append(dict(idx=g.index[i], mid=g.mid[i], lh=lh, la=la, raw_lh=raw_h, raw_la=raw_a, bias_t=c_t,
                                mr_lh=np.exp(mrh), mr_la=np.exp(mra), pr_lh=np.exp(prh), pr_la=np.exp(pra),
                                gH=ng[h], gA=ng[a], knownH=ng[h] > 0, knownA=ng[a] > 0, loo=loo))
            # log raw totals vs the market (opening, as the sheet logs the live sharp price)
            for r, i in zip(out[n0:], np.where(day == d)[0]):
                if np.isfinite(olh[i]):
                    bias_log.append((d, (olh[i] + ola[i]) - (r["raw_lh"] + r["raw_la"])))
        if verbose:
            print(lg, "done", flush=True)
    res = pd.DataFrame(out).drop(columns="idx")
    return res
