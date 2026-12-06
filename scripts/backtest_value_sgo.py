"""Value-bet backtest (team totals + corners) against REAL closing book prices from SportsGameOdds (2024-26).

Model probabilities are out of sample: goals from the walk-forward ML predictions (backtest_live.py),
corners from weekly walk-forward corner ratings (k=40, half-life 120 days, the live settings).
Each market is valued at the consensus closing book line and odds (the price you could roughly get late).

Strategies: (a) live rule: model >= 58% -> bet that side; (b) EV rule: model EV at the book price >= 3%.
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
from socmod.core import fit_pr, score_mat  # noqa: E402
from socmod.live import model as M  # noqa: E402
from socmod.live.names import canon  # noqa: E402
from socmod.live.picks import nb_over  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PX = "open"   # "open" = pre-match opening consensus; SGO "close" values are often in-play for finished games


def am_dec(a):
    try:
        a = float(str(a).replace("+", ""))
    except ValueError:
        return np.nan
    return 1 + a / 100 if a > 0 else (1 + 100 / -a if a < 0 else np.nan)


def corner_walk(hist, targets):
    out = {}
    for lg, tg in targets.groupby("lg"):
        g = hist[(hist.lg == lg) & hist.hc.notna()].sort_values("date")
        teams = pd.Index(sorted(set(g.home) | set(g.away)))
        wk = ((tg.day - 2) // 7).values
        for w in np.unique(wk):
            t = tg[wk == w]; today = int(w * 7 + 2) - 1
            h = g[(g.day < today) & (g.day >= today - 400)]
            if len(h) < 60:
                continue
            hi, ai = teams.get_indexer(h.home), teams.get_indexer(h.away)
            wt = 0.5 ** ((today - h.day.values) / 120)
            mu, hfa, att, de = fit_pr(hi, ai, h.hc.values.astype(float), h.ac.values.astype(float), wt, len(teams), 40.0)
            lgm = float(np.average(h.hc + h.ac, weights=wt))
            for i, r in t.iterrows():
                a, b = teams.get_loc(r.home), teams.get_loc(r.away)
                out[i] = (np.exp(mu + hfa + att[a] - de[b]), np.exp(mu + att[b] - de[a]), lgm)
    return out


def main():
    hist = pd.read_parquet(M.CACHE / "hist.parquet")
    preds = pd.read_parquet(M.CACHE / "backtest_live_preds.parquet")
    sgo = pd.read_parquet(ROOT / "data/collected/sgo_history.parquet").replace({"None": None, "nan": None})
    sgo = sgo[sgo.entity.isin(["home", "away", "all"]) & (sgo.bet == "ou") & sgo[PX + "BookOdds"].notna() & sgo[PX + "BookOverUnder"].notna()]
    sgo["kick"] = pd.to_datetime(sgo.kickoff, utc=True)
    known = {lg: sorted(set(g.home) | set(g.away)) for lg, g in hist.groupby("lg")}
    games = sgo.drop_duplicates("event_id")[["event_id", "lg", "kick", "home", "away"]].copy()
    games["h"] = [canon(n, known.get(lg)) for n, lg in zip(games.home, games.lg)]
    games["a"] = [canon(n, known.get(lg)) for n, lg in zip(games.away, games.lg)]
    games["d"] = games.kick.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    # match to football-data rows (date +-1)
    key = {}
    for r in hist.itertuples():
        key[(r.lg, r.home, r.away)] = key.get((r.lg, r.home, r.away), []) + [(r.date, r.Index)]
    idx = []
    for r in games.itertuples():
        hit = [i for dd, i in key.get((r.lg, r.h, r.a), []) if abs((dd - r.d).days) <= 1]
        idx.append(hit[0] if hit else -1)
    games["hidx"] = idx
    print("matched", (games.hidx >= 0).mean().round(3), "of", len(games), flush=True)
    games = games[games.hidx >= 0]
    hm = hist.loc[games.hidx.values].reset_index()
    hm["event_id"] = games.event_id.values
    hm = hm.merge(preds[["mid", "ml_lh", "ml_la"]], on="mid", how="left")
    cw = corner_walk(hist, hm.set_index(hm.index).assign(day=hm.day))
    rows = []
    phiT, phiTeam = 1.15, 1.45
    for i, r in hm.iterrows():
        if not np.isfinite(r.ml_lh):
            continue
        Mx = score_mat([r.ml_lh], [r.ml_la], -0.08)[0].reshape(11, 11)
        marg = {"home": Mx.sum(1), "away": Mx.sum(0)}
        c = cw.get(i)
        g = sgo[sgo.event_id == r.event_id]
        for (stat, ent), q in g.groupby(["stat", "entity"]):
            line_rows = q.groupby(PX + "BookOverUnder")
            for L, qq in line_rows:
                L = float(L)
                od = {s: am_dec(v) for s, v in zip(qq.side, qq[PX + "BookOdds"])}
                if not ({"over", "under"} <= set(od)) or not all(np.isfinite(list(od.values()))):
                    continue
                if stat == "points":
                    if ent == "all":
                        continue          # game totals are covered by the main backtest
                    po = float(marg[ent][np.arange(11) > L].sum()); actual = r.hg if ent == "home" else r.ag; mkt = "Team total"
                elif "corner" in stat.lower() and c is not None and np.isfinite(r.hc):
                    if ent == "all":
                        m = c[2] + 0.65 * (c[0] + c[1] - c[2]); po = nb_over(m, phiT, L); actual = r.hc + r.ac; mkt = "Corners"
                    else:
                        m = c[0] if ent == "home" else c[1]; po = nb_over(m, phiTeam, L); actual = r.hc if ent == "home" else r.ac; mkt = "Team corners"
                else:
                    continue
                io, iu = 1 / od["over"], 1 / od["under"]
                pk_over = io / (io + iu)
                for side, p, price, pk in (("over", po, od["over"], pk_over), ("under", 1 - po, od["under"], 1 - pk_over)):
                    win = actual > L if side == "over" else actual < L
                    push = actual == L
                    rows.append(dict(market=mkt, lg=r.lg, date=r.date, line=L, side=side, p=p, p_mkt=pk, price=price,
                                     units=0.0 if push else (price - 1 if win else -1.0), win=int(win), push=int(push)))
    b = pd.DataFrame(rows)
    b.to_parquet(M.CACHE / "value_sgo_rows.parquet")
    R = {"games": int(hm.event_id.nunique()), "rows": int(len(b))}
    # keep the main line per game/market/side: the line whose two prices are closest (most balanced)
    def summarize(sel, name):
        x = b[sel]
        out = {}
        for mk, g in x.groupby("market"):
            out[mk] = {"bets": int(len(g)), "hit": round(float(g.win[g.push == 0].mean()), 4), "model_p": round(float(g.p.mean()), 4),
                       "market_p": round(float(g.p_mkt.mean()), 4), "roi": round(float(g.units.mean()), 4), "units": round(float(g.units.sum()), 1)}
        R[name] = out
    summarize(b.p >= 0.58, "live rule: model >= 58% (any line on offer)")
    ev = b.p * b.price - 1
    summarize(ev >= 0.03, "EV rule: model EV >= 3% at book price")
    summarize((ev >= 0.03) & (b.p - b.p_mkt <= 0.08), "EV >= 3% and model within 8 pts of market")
    summarize((ev >= 0.06), "EV >= 6%")
    # calibration: model vs market vs actual, all sides
    cal = {}
    for mk, g in b[b.push == 0].groupby("market"):
        g = g.assign(bucket=pd.cut(g.p, [0, 0.3, 0.45, 0.55, 0.7, 1]))
        cal[mk] = {str(k): {"n": int(len(v)), "model": round(float(v.p.mean()), 3), "market": round(float(v.p_mkt.mean()), 3), "actual": round(float(v.win.mean()), 3)}
                   for k, v in g.groupby("bucket", observed=True)}
        brier_m = float(((g.p - g.win) ** 2).mean()); brier_k = float(((g.p_mkt - g.win) ** 2).mean())
        cal[mk]["brier model vs market"] = [round(brier_m, 4), round(brier_k, 4)]
    R["calibration"] = cal
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / f"reports/backtest_value_sgo_{PX}.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
