"""Walk-forward backtest of the live Python model (socmod.live).

* ML layer retrained before every season on all earlier seasons only (expanding window), then used for that
  whole season -> every prediction is out of sample. Component ratings are already walk-forward (weekly refits).
* Accuracy: goals (Poisson deviance) and 1X2 log loss vs Pinnacle opening and closing.
* Winner tiers: hit rate per tier vs the model's own %.
* Calls: spread side at Pinnacle's OPENING Asian handicap line, total side at 2.5 (the only historical total line).
* Betting: decisions at the opening (Pinnacle open = information at bet time), priced at Bet365 opening odds
  (a soft-book stand-in for your US books) and at the best price in the market (max). One side bet per game
  (moneyline OR spread, higher EV) + one total, always on the projected side. CLV vs Pinnacle's closing no-vig.

    PYTHONPATH=src python scripts/backtest_live.py            (uses data/cache, SOCMOD_CACHE to override)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from socmod.core import devig_power, devig_prop, home_ah_wl, over_wl, probs1x2, score_mat, share  # noqa: E402
from socmod.live import model as M  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports"
RHO = -0.08
TIERS = dict(strong=0.60, lean=0.47, gap=0.08)


def walk_forward(d: pd.DataFrame, first_test=2019) -> pd.DataFrame:
    import lightgbm as lgb
    tv = M._team_view(d)
    tv["y"] = np.r_[d.hg.values, d.ag.values].astype(float)
    tv["date"] = np.r_[d.date.values, d.date.values]
    tv["row"] = np.r_[np.arange(len(d)), np.arange(len(d))]
    tv["season_start"] = np.r_[d.date.dt.year.where(d.date.dt.month >= 7, d.date.dt.year - 1).values] .tolist() * 2
    tv = tv.dropna(subset=["mr_own"])
    feats = [c for c in tv.columns if c not in ("side", "y", "date", "row", "season_start")]
    params = dict(objective="poisson", learning_rate=0.01, num_leaves=7, min_data_in_leaf=600, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, verbose=-1, seed=7)
    pred = np.full(len(tv), np.nan)
    iters = {}
    for s in sorted(tv.season_start.unique()):
        if s < first_test:
            continue
        tr, te = tv[tv.season_start < s], tv[tv.season_start == s]
        cut = tr.date.quantile(0.85)
        a, b = tr[tr.date < cut], tr[tr.date >= cut]
        base = lambda z: np.log(z.mr_own.values)
        bst = lgb.train(params, lgb.Dataset(a[feats], a.y, init_score=base(a)), 4000,
                        valid_sets=[lgb.Dataset(b[feats], b.y, init_score=base(b))], callbacks=[lgb.early_stopping(150, verbose=False)])
        n = int((bst.best_iteration or 300) * 1.1)
        full = lgb.train(params, lgb.Dataset(tr[feats], tr.y, init_score=base(tr)), n)
        pred[tv.index.get_indexer(te.index) if False else np.where(tv.season_start.values == s)[0]] = np.exp(
            full.predict(te[feats], raw_score=True) + base(te))
        iters[int(s)] = n
        print(f"season {s}: trained on {len(tr):,} rows, {n} trees", flush=True)
    tv["ml"] = pred
    out = d.copy()
    h = tv[tv.side == "h"].set_index("row")["ml"]; a_ = tv[tv.side == "a"].set_index("row")["ml"]
    out["ml_lh"] = h.reindex(range(len(d))).values
    out["ml_la"] = a_.reindex(range(len(d))).values
    return out, iters


def dev(y, mu):
    mu = np.clip(mu, 1e-6, None)
    return float(2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu)))


def main():
    hist = pd.read_parquet(M.CACHE / "hist.parquet") if (M.CACHE / "hist.parquet").exists() else None
    if hist is None:
        from socmod import data as fdata
        from socmod.live.sources import understat
        hist = M.prepare(understat.merge(fdata.load_all(), None))
    d = M.training_table(hist).sort_values("date").reset_index(drop=True)
    d, iters = walk_forward(d)
    d = d[d.ml_lh.notna()].reset_index(drop=True)
    d["season"] = d.date.dt.year.where(d.date.dt.month >= 7, d.date.dt.year - 1)
    R = {"games": int(len(d)), "seasons": sorted(int(x) for x in d.season.unique()), "trees": iters}

    # ---------------- goals accuracy
    y = np.r_[d.hg, d.ag].astype(float)
    acc = {}
    for nm, (a, b) in {"ML (final model)": ("ml_lh", "ml_la"), "Market ratings": ("mr_lh", "mr_la"), "Dixon-Coles": ("dc_lh", "dc_la"),
                       "xG ratings": ("xg_lh", "xg_la"), "Pinnacle opening": ("open_lh", "open_la"), "Pinnacle closing": ("close_lh", "close_la")}.items():
        mu = np.r_[d[a], d[b]]
        ok = np.isfinite(mu) & np.isfinite(np.r_[d.open_lh, d.open_la]) & np.isfinite(np.r_[d.close_lh, d.close_la]) & np.isfinite(np.r_[d.dc_lh, d.dc_la])
        acc[nm] = round(dev(y[ok], mu[ok]), 5)
    R["goals_deviance"] = acc

    # ---------------- 1X2
    M_ = score_mat(d.ml_lh.values, d.ml_la.values, RHO)
    pH, pD, pA = probs1x2(M_)
    P = np.c_[pH, pD, pA]
    res = d.res.values.astype(int)
    po = d[["open_pH", "open_pD", "open_pA"]].values
    pc = d[["close_pH", "close_pD", "close_pA"]].values
    ok = np.isfinite(po).all(1) & np.isfinite(pc).all(1)
    ll = lambda p: float(-np.mean(np.log(np.clip(p[np.arange(len(p)), res[ok]], 1e-9, 1))))
    R["logloss_1x2"] = {"model": round(ll(P[ok]), 5), "pinnacle_open": round(ll(po[ok]), 5), "pinnacle_close": round(ll(pc[ok]), 5)}
    R["logloss_by_season"] = {}
    for s in sorted(d.season.unique()):
        m = ok & (d.season.values == s)
        f = lambda p: float(-np.mean(np.log(np.clip(p[np.arange(len(p)), res[m]], 1e-9, 1))))
        R["logloss_by_season"][int(s)] = {"model": round(f(P[m]), 4), "open": round(f(po[m]), 4), "close": round(f(pc[m]), 4), "games": int(m.sum())}

    # ---------------- tiers
    top = P.argmax(1); srt = np.sort(P, 1)[:, ::-1]
    tier = np.where(srt[:, 0] >= TIERS["strong"], "STRONG", np.where((srt[:, 0] >= TIERS["lean"]) & (srt[:, 0] - srt[:, 1] >= TIERS["gap"]), "LEAN", "NO CLEAR"))
    hit = top == res
    mk_top = np.nanargmax(np.where(np.isfinite(po), po, -1), 1)
    R["tiers"] = {}
    for t in ("STRONG", "LEAN", "NO CLEAR"):
        m = tier == t
        R["tiers"][t] = {"games": int(m.sum()), "share": round(float(m.mean()), 3), "hit": round(float(hit[m].mean()), 4),
                         "model_said": round(float(srt[m, 0].mean()), 4), "pinnacle_fav_hit_same_games": round(float((mk_top[m] == res[m]).mean()), 4)}
    nc = tier == "NO CLEAR"
    dc_home = (pH + pD) >= (pA + pD)
    dc_hit = np.where(dc_home, res != 2, res != 0)
    R["tiers"]["NO CLEAR"]["double_chance_hit"] = round(float(dc_hit[nc].mean()), 4)
    R["tiers"]["NO CLEAR"]["double_chance_model"] = round(float(np.where(dc_home, pH + pD, pA + pD)[nc].mean()), 4)

    # ---------------- calls at the opening AH line and total 2.5
    L = d.open_ahl.values
    w, l = home_ah_wl(M_, L)
    sh = share(w, l)
    side_home = sh >= 0.5
    mg = d.hg.values - d.ag.values + L
    sm = np.where(side_home, mg, -mg)
    okL = np.isfinite(L)
    def lres(x):
        f = np.round(x * 4) / 4
        frac = np.abs(f * 2 - np.round(f * 2)) > 0.01
        one = lambda z: np.where(z > 0.01, 1, np.where(z < -0.01, -1, 0))
        return np.where(frac, one(f - 0.25) + one(f + 0.25), 2 * one(f))
    sr = lres(sm)
    wins = (sr > 0)[okL]; loss = (sr < 0)[okL]
    R["spread_calls_open_line"] = {"graded": int((wins | loss).sum()), "right": round(float(wins.sum() / max(1, (wins | loss).sum())), 4),
                                   "avg_model_cover": round(float(np.where(side_home, sh, 1 - sh)[okL].mean()), 4)}
    wo, lo = over_wl(M_, np.full(len(d), 2.5)); so = share(wo, lo)
    over = so >= 0.5
    tright = np.where(over, d.tg.values > 2.5, d.tg.values < 2.5)
    R["total_calls_2_5"] = {"graded": int(len(d)), "right": round(float(tright.mean()), 4), "avg_model": round(float(np.where(over, so, 1 - so).mean()), 4)}
    # by confidence bucket
    conf = np.where(over, so, 1 - so)
    R["total_calls_by_conf"] = {f"{a:.2f}-{b:.2f}": {"n": int(((conf >= a) & (conf < b)).sum()), "right": round(float(tright[(conf >= a) & (conf < b)].mean()), 4)}
                                for a, b in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 1.0)) if ((conf >= a) & (conf < b)).sum()}
    sconf = np.where(side_home, sh, 1 - sh)
    R["spread_calls_by_conf"] = {}
    for a, b in ((0.5, 0.53), (0.53, 0.56), (0.56, 0.6), (0.6, 1.0)):
        m = okL & (sconf >= a) & (sconf < b)
        g = (sr[m] != 0)
        if g.sum():
            R["spread_calls_by_conf"][f"{a:.2f}-{b:.2f}"] = {"n": int(g.sum()), "right": round(float((sr[m] > 0)[g].mean()), 4)}

    # ---------------- betting simulation
    R["betting"] = {}
    for wm in (0.0, 0.2, 0.35, 0.5, 0.75, 1.0):
        R["betting"][str(wm)] = simulate(d, wm, M_)
    d_out = d[["mid", "date", "lg", "home", "away", "hg", "ag", "ml_lh", "ml_la", "open_lh", "open_la", "close_lh", "close_la"]]
    d_out.to_parquet(M.CACHE / "backtest_live_preds.parquet")
    OUT.mkdir(exist_ok=True)
    (OUT / "backtest_live.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))


def simulate(d, wm, Mmodel, lean_ev=0.02, max_gap=0.08):
    """Bets at opening prices on the projected side. Returns results for Bet365 and best-market prices."""
    lh = np.exp(wm * np.log(d.ml_lh.values) + (1 - wm) * np.log(d.open_lh.values))
    la = np.exp(wm * np.log(d.ml_la.values) + (1 - wm) * np.log(d.open_la.values))
    ok = np.isfinite(lh) & np.isfinite(la)
    lh = np.where(ok, lh, d.ml_lh.values); la = np.where(ok, la, d.ml_la.values)
    Mb = score_mat(lh, la, RHO)
    Mc = score_mat(np.nan_to_num(d.close_lh.values, nan=1.3), np.nan_to_num(d.close_la.values, nan=1.1), RHO)
    Mo = score_mat(np.nan_to_num(d.open_lh.values, nan=1.3), np.nan_to_num(d.open_la.values, nan=1.1), RHO)
    pm, pb, pcl, pop = (np.column_stack(probs1x2(x)) for x in (Mmodel, Mb, Mc, Mo))
    top = pm.argmax(1); srt = np.sort(pm, 1)[:, ::-1]
    clear = (srt[:, 0] >= TIERS["strong"]) | ((srt[:, 0] >= TIERS["lean"]) & (srt[:, 0] - srt[:, 1] >= TIERS["gap"]))
    res = d.res.values.astype(int)
    L = d.open_ahl.values
    out = {}
    for book, cols in (("bet365", ("b365_h", "b365_a", "b365_ahh", "b365_aha", "b365_o", "b365_u")),
                       ("best price", ("max_h", "max_a", "max_ahh", "max_aha", "max_o", "max_u"))):
        oh, oa, ahh, aha, oo, ou = (d[c].values for c in cols)
        bets = []
        # ---- side: ML on projected winner (not draw, clear tier) vs AH on projected side at open line
        wb, lb = home_ah_wl(Mb, L); wmm, lmm = home_ah_wl(Mmodel, L); wo_, lo_ = home_ah_wl(Mo, L); wc, lc = home_ah_wl(Mc, L)
        s_model = share(wmm, lmm)
        for i in range(len(d)):
            cands = []
            if clear[i] and top[i] in (0, 2):
                k = top[i]; price = oh[i] if k == 0 else oa[i]
                if np.isfinite(price) and price > 1:
                    p = pb[i, k]; ev = p * price - 1
                    gap = pm[i, k] - pop[i, k]
                    win = res[i] == k
                    cands.append(("ML", ev, gap, price, (price - 1) if win else -1.0, pcl[i, k] * price - 1))
            if np.isfinite(L[i]):
                home = s_model[i] >= 0.5
                price = ahh[i] if home else aha[i]
                if np.isfinite(price) and price > 1:
                    W, Ls = (wb[i], lb[i]) if home else (lb[i], wb[i])
                    ev = W * (price - 1) - Ls
                    gm = (s_model[i] if home else 1 - s_model[i]) - (share(wo_[i], lo_[i]) if home else 1 - share(wo_[i], lo_[i]))
                    mg = d.hg.values[i] - d.ag.values[i] + L[i]
                    r = lres1(mg if home else -mg)
                    u = {2: price - 1, 1: (price - 1) / 2, 0: 0.0, -1: -0.5, -2: -1.0}[r]
                    Wc, Lc = (wc[i], lc[i]) if home else (lc[i], wc[i])
                    cands.append(("Spread", ev, gm, price, u, Wc * (price - 1) - Lc))
            if cands:
                c = max(cands, key=lambda t: t[1])
                if c[1] >= lean_ev and c[2] <= max_gap:
                    bets.append((c[0], c[1], c[4], c[5]))
        # ---- totals 2.5
        wbo, lbo = over_wl(Mb, np.full(len(d), 2.5)); wmo, lmo = over_wl(Mmodel, np.full(len(d), 2.5))
        woo, loo = over_wl(Mo, np.full(len(d), 2.5)); wco, lco = over_wl(Mc, np.full(len(d), 2.5))
        smo = share(wmo, lmo); sop = share(woo, loo)
        for i in range(len(d)):
            ov = smo[i] >= 0.5
            price = oo[i] if ov else ou[i]
            if not (np.isfinite(price) and price > 1):
                continue
            p = wbo[i] if ov else lbo[i]
            ev = p * price - 1
            gap = (smo[i] - sop[i]) if ov else (sop[i] - smo[i])
            if ev >= lean_ev and gap <= max_gap:
                win = (d.tg.values[i] > 2.5) == ov
                pc_ = wco[i] if ov else lco[i]
                bets.append(("Total", ev, (price - 1) if win else -1.0, pc_ * price - 1))
        b = pd.DataFrame(bets, columns=["market", "ev", "units", "clv"])
        summ = {}
        for nm, g in [("all", b)] + [(m, b[b.market == m]) for m in ("ML", "Spread", "Total")] + [("BET (EV>=3%)", b[b.ev >= 0.03])]:
            if len(g):
                summ[nm] = {"bets": int(len(g)), "roi": round(float(g.units.mean()), 4), "units": round(float(g.units.sum()), 1),
                            "avg_ev": round(float(g.ev.mean()), 4), "avg_clv": round(float(g.clv.mean()), 4), "beat_close": round(float((g.clv > 0).mean()), 3)}
        out[book] = summ
    return out


def lres1(x):
    f = round(x * 4) / 4
    frac = abs(f * 2 - round(f * 2)) > 0.01
    one = lambda z: 1 if z > 0.01 else -1 if z < -0.01 else 0
    return one(f - 0.25) + one(f + 0.25) if frac else 2 * one(f)


if __name__ == "__main__":
    main()
