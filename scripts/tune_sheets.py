"""Coordinate search of the Sheets-model settings on the TUNE seasons (2021-22..2023-24) only.
Objective: closeness to Pinnacle's CLOSING line (supremacy MAE + total MAE), i.e. the sheet's goal
"project like the market". The best settings are then checked once on the TEST seasons."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from socmod.sheets_model import walk, PARAMS

P = Path(__file__).resolve().parents[1] / "data" / "processed"
m = pd.read_parquet(P / "matches.parquet")

def score(params, seasons, start):
    pr = walk(m, params, start=start)
    d = m.merge(pr, on="mid"); d = d[d.season.isin(seasons) & d.close_lh.notna()]
    sup = ((d.lh - d.la) - (d.close_lh - d.close_la)).abs().mean()
    tot = ((d.lh + d.la) - (d.close_lh + d.close_la)).abs().mean()
    return sup + tot, sup, tot

grid = {
    "snap_w": [0, 0.5, 1, 2, 4], "hl_mr": [45, 60, 90, 150], "hl_fast": [10, 20, 40], "mix": [1, 2, 4, 8],
    "k_mr": [0.03, 0.1, 0.5, 2], "beta": [0, 0.05, 0.15, 0.3], "hl_pr": [30, 60, 120], "summer": [45, 90, 120, 200],
    "alpha": [0.4, 0.7, 1.0], "prom_att": [-0.1, -0.2, -0.3],
}
best = {}
cur = score(best, [2021, 2022, 2023], "2021-07-01")
print("start", cur, flush=True)
log = []
for rnd in range(2):
    for k, vals in grid.items():
        res = []
        for v in vals:
            prm = {**best, k: v}
            if k == "prom_att":
                prm["prom_def"] = v
            s = score(prm, [2021, 2022, 2023], "2021-07-01")
            res.append((s[0], v, s)); log.append(dict(param=k, value=v, obj=s[0], sup=s[1], tot=s[2]))
        o, v, s = min(res)
        if o < cur[0] - 1e-4:
            best[k] = v
            if k == "prom_att":
                best["prom_def"] = v
            cur = s
        print(rnd, k, "->", best.get(k, PARAMS[k]), "obj %.4f sup %.4f tot %.4f" % cur, flush=True)
test_default = score({}, [2024, 2025], "2024-07-01")
test_best = score(best, [2024, 2025], "2024-07-01")
print("TEST default", test_default, "TEST tuned", test_best)
json.dump(dict(best=best, tune_obj=cur, test_default=test_default, test_tuned=test_best, log=log), open(P / "tune_sheets.json", "w"), indent=1)
