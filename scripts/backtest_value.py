"""Walk-forward backtest of the Quick Board VALUE BETS (team totals + corners).

Mirrors apps_script 19_props.js:
  * Team totals: model score grid (walk-forward projections in sheets_proj_live.parquet), line = x.5 nearest
    the market's implied goals for that team (pre-match / opening Pinnacle), pick = side the model favours.
  * Corners: per-league corner ratings refit weekly on the previous 400 days (half-life 60 days, k=3),
    Negative Binomial spread, line = x.5 nearest the projection (total, home, away).
  * Listed = model % >= 0.58 (same filter as the sheet).
No historical odds exist for these markets, so team totals are also compared with the market's own chance
(same line, from the market's implied goals) and corners are judged on calibration only.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import nbinom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from socmod.core import score_mat, fit_pr

P = Path(__file__).resolve().parents[1] / "data" / "processed"
RHO = -0.08
import os
CK = float(os.environ.get("CK", 40)); CHL = float(os.environ.get("CHL", 120)); CSHR = float(os.environ.get("CSHR", 0.65))
PHI_FIX = tuple(float(v) for v in os.environ["PHI_FIX"].split(",")) if os.environ.get("PHI_FIX") else (1.15, 1.45)
m = pd.read_parquet(P / "matches.parquet")
pj = pd.read_parquet(P / "sheets_proj_live.parquet")
df = m.merge(pj[["mid", "lh", "la"]], on="mid", how="inner")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
x5 = lambda v: np.maximum(0.5, np.round(v - 0.5) + 0.5)

# ---------------- team totals ----------------
mk_h = df["open_lh"].fillna(df["close_lh"]); mk_a = df["open_la"].fillna(df["close_la"])
ok = mk_h.notna() & mk_a.notna()
d = df[ok].copy(); mk_h = mk_h[ok].values; mk_a = mk_a[ok].values
Mm = score_mat(d["lh"].values, d["la"].values, RHO)         # model grid
Mk = score_mat(mk_h, mk_a, RHO)                              # market grid (same shape)
G = int(round(np.sqrt(Mm.shape[1]))); idx = np.arange(G); Mm = Mm.reshape(-1, G, G); Mk = Mk.reshape(-1, G, G)
tt = []
for side, mk, goals in (("home", mk_h, d["hg"].values), ("away", mk_a, d["ag"].values)):
    line = x5(mk)
    marg_m = Mm.sum(axis=2) if side == "home" else Mm.sum(axis=1)
    marg_k = Mk.sum(axis=2) if side == "home" else Mk.sum(axis=1)
    over_m = (marg_m * (idx[None, :] > line[:, None])).sum(1)
    over_k = (marg_k * (idx[None, :] > line[:, None])).sum(1)
    pick_over = over_m >= 0.5
    p = np.where(pick_over, over_m, 1 - over_m); pk = np.where(pick_over, over_k, 1 - over_k)
    win = np.where(pick_over, goals > line, goals < line)
    tt.append(pd.DataFrame({"market": "Team total", "lg": d["lg"].values, "date": d["date"].values, "side": np.where(pick_over, "Over", "Under"),
                            "line": line, "p": p, "p_mkt": pk, "win": win.astype(int)}))
tt = pd.concat(tt)

# ---------------- corners ----------------
rows = []
for lg, L in df[df["hc"].notna() & df["ac"].notna()].groupby("lg"):
    L = L.sort_values("date").reset_index(drop=True)
    weeks = pd.date_range(L["date"].min() + pd.Timedelta(days=120), L["date"].max() + pd.Timedelta(days=7), freq="7D")
    for w0 in weeks:
        tgt = L[(L["date"] >= w0) & (L["date"] < w0 + pd.Timedelta(days=7))]
        if tgt.empty: continue
        hist = L[(L["date"] < w0) & (L["date"] >= w0 - pd.Timedelta(days=400))]
        if len(hist) < 60: continue
        teams = pd.Index(pd.unique(pd.concat([hist["home"], hist["away"]])))
        hi = teams.get_indexer(hist["home"]); ai = teams.get_indexer(hist["away"])
        age = (w0 - hist["date"]).dt.days.values; wt = 0.5 ** (age / CHL)
        gh = hist["hc"].values.astype(float); ga = hist["ac"].values.astype(float)
        mu, hfa, att, de = fit_pr(hi, ai, gh, ga, wt, len(teams), CK)
        mt = np.exp(mu + hfa + att[hi] - de[ai]) + np.exp(mu + att[ai] - de[hi]); y = gh + ga
        phi = max(1.05, (wt * (y - mt) ** 2).sum() / (wt * mt).sum())
        if PHI_FIX: phi = None
        th = teams.get_indexer(tgt["home"]); ta = teams.get_indexer(tgt["away"]); known = (th >= 0) & (ta >= 0)
        t = tgt[known]; th = th[known]; ta = ta[known]
        ch = np.exp(mu + hfa + att[th] - de[ta]); ca = np.exp(mu + att[ta] - de[th])
        lgm = np.average(gh + ga, weights=wt)
        for mkt, mean, actual in (("Corners", lgm + CSHR * (ch + ca - lgm), t["hc"].values + t["ac"].values), ("Team corners", ch, t["hc"].values), ("Team corners", ca, t["ac"].values)):
            ph = phi if phi else (PHI_FIX[0] if mkt == "Corners" else PHI_FIX[1])
            line = x5(mean); r = mean / (ph - 1); q = r / (r + mean)
            po = 1 - nbinom.cdf(np.floor(line), r, q)
            over = po >= 0.5
            rows.append(pd.DataFrame({"market": mkt, "lg": lg, "date": t["date"].values, "side": np.where(over, "Over", "Under"), "line": line,
                                      "p": np.where(over, po, 1 - po), "p_mkt": np.nan, "proj": mean, "actual": actual, "phi": ph, "win": np.where(over, actual > line, actual < line).astype(int)}))
cr = pd.concat(rows)

allb = pd.concat([tt, cr], ignore_index=True)
allb.drop(columns=[c for c in ["band"] if c in allb]).to_parquet(P / "value_backtest_all.parquet")
allb["date"] = pd.to_datetime(allb["date"])
allb = allb[allb["date"] >= "2018-07-01"]
listed = allb[allb["p"] >= 0.58].copy()
PRICE = 1 + 100 / 115

def summ(x):
    n = len(x); w = x["win"].sum()
    o = {"bets": n, "hit": w / n if n else np.nan, "model": x["p"].mean() if n else np.nan}
    o["vs_model_pts"] = (o["hit"] - o["model"]) * 100
    o["roi_at_-115"] = (w * (PRICE - 1) - (n - w)) / n if n else np.nan
    o["fair_price_needed"] = 1 / o["hit"] if n else np.nan
    for k in ("market_%", "brier_model", "brier_mkt", "edge3_bets", "edge3_roi_mkt_price"): o[k] = np.nan
    if x["p_mkt"].notna().any():
        y = x.dropna(subset=["p_mkt"])
        o["market_%"] = y["p_mkt"].mean()
        o["brier_model"] = ((y["p"] - y["win"]) ** 2).mean(); o["brier_mkt"] = ((y["p_mkt"] - y["win"]) ** 2).mean()
        # betting at the market's own fair price + 4% margin, when the model is >= 3 pts above the market
        e = y[y["p"] - y["p_mkt"] >= 0.03]
        o["edge3_bets"] = len(e)
        o["edge3_roi_mkt_price"] = ((e["win"] * (0.96 / e["p_mkt"]) - 1).mean()) if len(e) else np.nan
    return pd.Series(o)

out = {}
out["by_market"] = listed.groupby("market").apply(summ)
out["by_market_side"] = listed.groupby(["market", "side"]).apply(summ)
out["by_league"] = listed.groupby(["market", "lg"]).apply(summ)
listed["band"] = pd.cut(listed["p"], [0.58, 0.62, 0.66, 0.70, 0.75, 1.0])
out["calibration"] = listed.groupby(["market", "band"], observed=True).apply(summ)[["bets", "model", "hit", "vs_model_pts"]]
listed["season"] = listed["date"].dt.year.where(listed["date"].dt.month >= 7, listed["date"].dt.year - 1)
out["by_season"] = listed.groupby(["market", "season"]).apply(summ)[["bets", "hit", "model", "vs_model_pts", "roi_at_-115"]]
cc = allb[allb["market"] != "Team total"]
print("== corner projection bias (all games) ==")
print(cc.groupby("market")[["proj", "actual", "phi"]].mean())
print(cc.assign(err=cc["actual"] - cc["proj"]).groupby("market")["err"].agg(["mean", "std"]))
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20); pd.set_option("display.float_format", lambda v: f"{v:.3f}")
for k, v in out.items(): print("\n==", k, "==\n", v)
print("\nall listed:", summ(listed).round(3).to_dict())
listed.drop(columns=["band"]).to_parquet(P / "value_backtest.parquet")
