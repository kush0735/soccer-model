"""Step 4: every number in the README comes from here -> reports/results.json + reports/figures/*.png"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from socmod.bets import build_bets, sheet_logged, candidate_bets, one_per_market, summarize, model_markets
from socmod.evaluate import logloss3, logloss2, encompassing, encompassing2, ols_slope, bootstrap_diff

P = ROOT / "data" / "processed"; R = ROOT / "reports"; F = R / "figures"; F.mkdir(parents=True, exist_ok=True)
m = pd.read_parquet(P / "matches.parquet")
proj = pd.read_parquet(P / "sheets_proj.parquet")
proj_t = pd.read_parquet(P / "sheets_proj_tuned.parquet") if (P / "sheets_proj_tuned.parquet").exists() else None
pred = pd.read_parquet(P / "ml_pred.parquet")
TUNE, TEST = [2021, 2022, 2023], [2024, 2025]
EV = 0.02
out = {"periods": {"tune": "2021-22 to 2023-24", "test": "2024-25 and 2025-26"}, "ev_threshold": EV}
rnd = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

# ------------------------------------------------------------ 1. projection quality
d = m.merge(proj, on="mid").merge(pred, on="mid", how="left")
d = d[d.open_pH.notna() & d.close_pH.notna() & d.open_pO.notna()].reset_index(drop=True)
mm = model_markets(d.lh.values, d.la.values, d.open_ahl.values)
acc = {}
for per, ss in [("tune", TUNE), ("test", TEST)]:
    k = d.season.isin(ss).values; x = d[k]; r = x.res.values; y = (x.tg.values > 2.5) * 1.0
    Pm = mm[["mH", "mD", "mA"]].values[k]; Po = x[["open_pH", "open_pD", "open_pA"]].values; Pc = x[["close_pH", "close_pD", "close_pA"]].values
    Pb = 0.35 * Pm + 0.65 * Po; Pml = x[["ml_pH", "ml_pD", "ml_pA"]].values; Ppc = x[["pc_pH", "pc_pD", "pc_pA"]].values
    a = {"games": int(k.sum())}
    for nm, PP in [("sheets", Pm), ("sheets_blend_0.35", Pb), ("ml_outcome", Pml), ("ml_pred_close", Ppc), ("pinnacle_open", Po), ("pinnacle_close", Pc)]:
        a[f"ll_1x2_{nm}"] = float(logloss3(PP, r).mean())
    for nm, pp in [("sheets", mm.mO.values[k]), ("ml_outcome", x.ml_pO.values), ("ml_pred_close", x.pc_pO.values), ("pinnacle_open", x.open_pO.values), ("pinnacle_close", x.close_pO.values)]:
        a[f"ll_ou25_{nm}"] = float(logloss2(pp, y).mean())
    a["sheets_vs_open_1x2"] = bootstrap_diff(logloss3(Pm, r), logloss3(Po, r))
    a["blend_vs_open_1x2"] = bootstrap_diff(logloss3(Pb, r), logloss3(Po, r))
    a["ml_vs_open_1x2"] = bootstrap_diff(logloss3(Pml, r), logloss3(Po, r))
    a["enc_sheets_vs_open"] = encompassing(Po, Pm, r)
    a["enc_ml_vs_open"] = encompassing(Po, Pml, r)
    a["enc_sheets_ou_vs_open"] = encompassing2(x.open_pO.values, mm.mO.values[k], y)
    sup = (x.lh - x.la) - (x.close_lh - x.close_la); tot = (x.lh + x.la) - (x.close_lh + x.close_la)
    osup = (x.open_lh - x.open_la) - (x.close_lh - x.close_la); otot = (x.open_lh + x.open_la) - (x.close_lh + x.close_la)
    a["sheets_mae_sup_vs_close"] = float(sup.abs().mean()); a["sheets_mae_tot_vs_close"] = float(tot.abs().mean())
    a["open_mae_sup_vs_close"] = float(osup.abs().mean()); a["open_mae_tot_vs_close"] = float(otot.abs().mean())
    if proj_t is not None:
        xt = x[["mid", "close_lh", "close_la"]].merge(proj_t, on="mid")
        a["sheets_tuned_mae_sup_vs_close"] = float(((xt.lh - xt.la) - (xt.close_lh - xt.close_la)).abs().mean())
        a["sheets_tuned_mae_tot_vs_close"] = float(((xt.lh + xt.la) - (xt.close_lh + xt.close_la)).abs().mean())
    # line-move prediction
    ymt = (x.close_lh + x.close_la) - (x.open_lh + x.open_la); yms = (x.close_lh - x.close_la) - (x.open_lh - x.open_la)
    a["move_tot_sheets_gap"] = ols_slope((x.lh + x.la) - (x.open_lh + x.open_la), ymt)
    a["move_sup_sheets_gap"] = ols_slope((x.lh - x.la) - (x.open_lh - x.open_la), yms)
    a["move_tot_ml"] = ols_slope(x.pred_mv_tot, ymt)
    a["move_sup_ml"] = ols_slope(x.pred_mv_sup, yms)
    acc[per] = a
out["accuracy"] = acc

# ------------------------------------------------------------ 2. betting
bets = {}
curves = {}
def strat(name, frame):
    s = {}
    for per, ss in [("tune", TUNE), ("test", TEST)]:
        s[per] = rnd(summarize(frame[frame.season.isin(ss)]))
    s["test_by_market"] = {k: rnd(summarize(g)) for k, g in frame[frame.season.isin(TEST)].groupby("market")}
    s["test_by_league"] = {k: rnd(summarize(g)) for k, g in frame[frame.season.isin(TEST)].groupby("lg")}
    s["test_by_season"] = {str(k): rnd(summarize(g)) for k, g in frame[frame.season.isin(TEST)].groupby("season")}
    bets[name] = s
    curves[name] = frame[frame.season.isin(TEST)].sort_values("date")[["date", "units", "clv"]]

pin = m[["mid"]].assign(pH=m.open_pH, pD=m.open_pD, pA=m.open_pA, pO=m.open_pO, pAH=m.open_pAH)
pin = pin[pin.mid.isin(pred.mid)]
pc = pred[["mid"]].assign(pH=pred.pc_pH, pD=pred.pc_pD, pA=pred.pc_pA, pO=pred.pc_pO, pAH=pred.pc_pAH)
mlo = pred[["mid"]].assign(pH=pred.ml_pH, pD=pred.ml_pD, pA=pred.ml_pA, pO=pred.ml_pO)
for book in ["b365", "max"]:
    sb = build_bets(m, proj, book=book)
    strat(f"sheets_as_is@{book}", sheet_logged(sb))
    if proj_t is not None:
        strat(f"sheets_tuned@{book}", sheet_logged(build_bets(m, proj_t, book=book)))
    strat(f"pinnacle_fair@{book}", one_per_market(candidate_bets(m, pin, book), EV))
    strat(f"ml_pred_close@{book}", one_per_market(candidate_bets(m, pc, book), EV))
    strat(f"ml_outcome@{book}", one_per_market(candidate_bets(m, mlo, book), EV))
out["betting"] = bets
# threshold scan for the ML predicted-close strategy (tune only decides)
scan = {}
for book in ["b365", "max"]:
    cb = candidate_bets(m, pc, book)
    scan[book] = {str(t): {per: rnd(summarize(one_per_market(cb[cb.season.isin(ss)], t))) for per, ss in [("tune", TUNE), ("test", TEST)]} for t in [0.0, 0.01, 0.02, 0.03, 0.05]}
out["ml_threshold_scan"] = scan
imp = pd.read_csv(P / "ml_importance.csv", index_col=0)
out["ml_top_features"] = {k: (lambda s: (s / s.sum()).sort_values(ascending=False).head(10).round(3).to_dict())(imp[[c for c in imp.columns if c.startswith(k + "_")]].mean(axis=1)) for k in ["mv_tot", "mv_sup", "res", "ou"]}
if (P / "tune_sheets.json").exists():
    t = json.load(open(P / "tune_sheets.json")); out["sheets_tuning"] = {k: t[k] for k in ["best", "tune_obj", "test_default", "test_tuned"]}
json.dump(out, open(R / "results.json", "w"), indent=1, default=float)

# ------------------------------------------------------------ 3. figures
C = {"ink": "#191919", "muted": "#666666", "grid": "#e6e6e6", "s1": "#257de0", "s2": "#f47230", "s3": "#00b894", "s4": "#f2a600"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": C["grid"], "axes.labelcolor": C["muted"], "xtick.color": C["muted"], "ytick.color": C["muted"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, book, title in [(axes[0], "b365", "Bet365 prices (retail-book stand-in)"), (axes[1], "max", "Best price across books")]:
    for (nm, lab), col in zip([("sheets_as_is", "Sheets model (as is)"), ("pinnacle_fair", "No model: Pinnacle fair price"), ("ml_pred_close", "ML: predicted closing line")], [C["s2"], C["s4"], C["s1"]]):
        c = curves[f"{nm}@{book}"]
        ax.plot(np.arange(1, len(c) + 1), c.units.cumsum().values, color=col, lw=2, label=f"{lab} ({len(c)} bets)")
    ax.axhline(0, color=C["muted"], lw=1)
    ax.set_title(title, color=C["ink"], loc="left", fontsize=11); ax.set_xlabel("bets (2024-25 + 2025-26, in date order)"); ax.set_ylabel("profit (units, 1u flat)")
    ax.legend(frameon=False, fontsize=9)
fig.suptitle("Test seasons: cumulative profit", x=0.01, ha="left", color=C["ink"], fontsize=13)
fig.tight_layout(); fig.savefig(F / "profit_test.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
names = [("sheets_as_is", "Sheets model\n(as is)"), ("pinnacle_fair", "No model:\nPinnacle fair"), ("ml_outcome", "ML outcome\nmodel"), ("ml_pred_close", "ML predicted\nclosing line")]
xs = np.arange(len(names)); w = 0.36
for j, (book, col, lab) in enumerate([("b365", C["s1"], "Bet365"), ("max", C["s2"], "Best price")]):
    v = [bets[f"{n}@{book}"]["test"].get("clv", np.nan) * 100 for n, _ in names]
    ax.bar(xs + (j - 0.5) * w, v, w * 0.92, color=col, label=lab)
    for xx, vv in zip(xs + (j - 0.5) * w, v):
        ax.text(xx, vv + (0.12 if vv >= 0 else -0.32), f"{vv:+.1f}%", ha="center", fontsize=8.5, color=C["ink"])
ax.axhline(0, color=C["muted"], lw=1); ax.set_xticks(xs, [n for _, n in names]); ax.set_ylabel("avg CLV vs Pinnacle close (%)")
ax.set_title("Test seasons: do the bets beat the closing line?", loc="left", color=C["ink"]); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(F / "clv_test.png", dpi=150); plt.close(fig)

x = d[d.season.isin(TEST)].copy()
x["ymt"] = (x.close_lh + x.close_la) - (x.open_lh + x.open_la)
x["sg"] = (x.lh + x.la) - (x.open_lh + x.open_la)
fig, ax = plt.subplots(figsize=(6.5, 4.4))
for col_pred, col, lab in [("pred_mv_tot", C["s1"], "ML predicted move"), ("sg", C["s2"], "Sheets model minus market")]:
    q = pd.qcut(x[col_pred], 10, duplicates="drop")
    g = x.groupby(q, observed=True).agg(p=(col_pred, "mean"), y=("ymt", "mean"))
    ax.plot(g.p, g.y, "o-", color=col, lw=2, ms=6, label=lab)
lim = 0.12
ax.plot([-lim, lim], [-lim, lim], color=C["muted"], lw=1, ls="--", label="perfect")
ax.set_xlim(-0.25, 0.25); ax.set_ylim(-lim, lim)
ax.set_xlabel("signal at the opening price (goals, deciles)"); ax.set_ylabel("actual move open -> close (total goals)")
ax.set_title("Test seasons: who sees the totals move coming?", loc="left", color=C["ink"]); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(F / "move_calibration.png", dpi=150); plt.close(fig)
print(json.dumps({k: v["test"] for k, v in bets.items()}, indent=1))
