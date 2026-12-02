"""Run the whole pipeline in order."""
import subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
for step in ["build_sheets_backtest.py", "tune_sheets.py", "build_sheets_tuned.py", "run_ml.py", "make_report.py", "build_v2.py"]:
    print(f"\n=== {step}", flush=True)
    subprocess.run([sys.executable, str(here / step)], check=True)
