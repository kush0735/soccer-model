"""Step 2: build features and run the walk-forward ML models (test seasons 2021-22 .. 2025-26)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from socmod.features import build_features
from socmod.ml import walk_ml, predicted_close_probs

P = Path(__file__).resolve().parents[1] / "data" / "processed"
m = pd.read_parquet(P / "matches.parquet"); proj = pd.read_parquet(P / "sheets_proj.parquet")
X, meta = build_features(m, proj)
print("features", X.shape, flush=True)
pred, imp = walk_ml(X, meta, test_seasons=[2021, 2022, 2023, 2024, 2025], first_train=2017)
pc = predicted_close_probs(meta, pred)
pred = pred.merge(pc, on="mid")
pred.to_parquet(P / "ml_pred.parquet"); imp.to_csv(P / "ml_importance.csv")
X.assign(mid=meta.mid).to_parquet(P / "features.parquet"); meta.to_parquet(P / "meta.parquet")
print("done", pred.shape)
