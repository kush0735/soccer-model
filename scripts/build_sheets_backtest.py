"""Step 1: load data, compute market-implied goals, run the Sheets-model walk-forward."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from socmod.data import load_all
from socmod.sheets_model import add_implied, walk, PARAMS

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
t = time.time()
df = add_implied(load_all(), PARAMS["rho"])
df.to_parquet(OUT / "matches.parquet")
print("matches", df.shape, f"{time.time()-t:.0f}s", flush=True)
proj = walk(df, start="2017-07-01", verbose=True)
proj.to_parquet(OUT / "sheets_proj.parquet")
print("projections", proj.shape, f"{time.time()-t:.0f}s")
