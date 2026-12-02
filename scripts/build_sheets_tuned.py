"""Step 3b: rerun the Sheets-model walk-forward with the settings found on the tune seasons."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from socmod.sheets_model import walk
P = Path(__file__).resolve().parents[1] / "data" / "processed"
best = json.load(open(P / "tune_sheets.json"))["best"]
print("tuned settings", best)
walk(pd.read_parquet(P / "matches.parquet"), best, start="2017-07-01").to_parquet(P / "sheets_proj_tuned.parquet")
