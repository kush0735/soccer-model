"""Step 5: v2.0 sheet layer - walk-forward check, final training, JSON export for Apps Script."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from socmod.sheets_model import walk as sheets_walk
from socmod import v2

P = ROOT / "data" / "processed"; M = ROOT / "models"; M.mkdir(exist_ok=True)
m = pd.read_parquet(P / "matches.parquet")
best = json.load(open(P / "tune_sheets.json"))["best"]
live = {**best, "snap_w": 1.0}          # the sheet keeps its live snapshot feed on
f = P / "sheets_proj_live.parquet"
if not f.exists():
    sheets_walk(m, live, start="2017-07-01").to_parquet(f)
proj = pd.read_parquet(f)
X, y = v2.features(m, proj)
wf = v2.walk(X, y, [2021, 2022, 2023, 2024, 2025])
wf.to_parquet(P / "v2_pred.parquet")
d = y.merge(wf, on="mid")
for S, g in d.groupby("season"):
    print(S, "corr tot %.3f sup %.3f" % (np.corrcoef(g.pred_mv_tot, g.mv_tot)[0, 1], np.corrcoef(g.pred_mv_sup, g.mv_sup)[0, 1]),
          "iters", int(g.iters_mv_tot.iloc[0]), int(g.iters_mv_sup.iloc[0]))
last = d[d.season == 2025]
rounds = {t: max(50, int(1.1 * last[f"iters_{t}"].iloc[0])) for t in ("mv_tot", "mv_sup")}
models = v2.train_final(X, y, rounds)
exp = {t: v2.export_trees(b) for t, b in models.items()}
exp["meta"] = {"features": v2.FEATURES, "rounds": rounds, "trained_on": "2017-18..2025-26", "lg_code": v2.LG_CODE}
json.dump(exp, open(M / "v2_model.json", "w"), separators=(",", ":"))
# parity: exported evaluator == LightGBM
sample = X.sample(2000, random_state=1)
for t, b in models.items():
    diff = np.abs(v2.predict_exported(exp[t], sample) - b.predict(sample)).max()
    print(t, "parity max diff", diff)
print("model json KB", round((M / "v2_model.json").stat().st_size / 1024))
sample.assign(pred_mv_tot=models["mv_tot"].predict(sample), pred_mv_sup=models["mv_sup"].predict(sample)).head(300).to_json(M / "v2_parity_sample.json", orient="records", double_precision=15)
