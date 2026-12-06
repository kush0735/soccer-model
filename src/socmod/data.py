"""Load football-data.co.uk season files into one tidy match table.

Odds naming used everywhere in this package
-------------------------------------------
Three prices are kept for every market:

* ``open``  : Pinnacle price collected by football-data before the round
              (Friday afternoon for weekend games, Tuesday for midweek games).
              This is roughly when the Google Sheet model runs and bets get placed.
* ``close`` : Pinnacle closing price (last price before kickoff). The sharpest
              number available and the benchmark for "beating the market".
* ``b365`` : Bet365 at the same time as ``open`` - a stand-in for the US retail
              books (DraftKings / FanDuel / BetMGM) the sheet bets into.
* ``max``  : best price across all books at ``open`` time (line shopping).

Markets: 1X2 (h/d/a), Over/Under 2.5 (o/u) and the main Asian handicap (line + h/a).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
LEAGUES = {"E0": "Premier League", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1", "SP1": "La Liga"}
SEASONS = ["1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526"]


def _pick(df: pd.DataFrame, *cols: str, odds: bool = True) -> pd.Series:
    """First non-missing value across candidate columns (row-wise). Odds must be > 1."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            out = out.fillna(v.where(v > 1.0) if odds else v)
    return out


def _stat(df, c):
    return _pick(df, c, odds=False)


def _season_int(code: str) -> int:
    return 2000 + int(code[:2])


def load_season(lg: str, season: str, folder: Path | None = None) -> pd.DataFrame:
    f = (folder or RAW) / f"{lg}_{season}.csv"
    try:
        d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        d = pd.read_csv(f, encoding="latin-1", low_memory=False)
    d = d.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    date = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce", format="mixed")
    o = pd.DataFrame({
        "lg": lg, "season": _season_int(season), "date": date,
        "time": d.get("Time", pd.Series("", index=d.index)).fillna(""),
        "home": d["HomeTeam"].str.strip(), "away": d["AwayTeam"].str.strip(),
        "hg": d["FTHG"].astype(int), "ag": d["FTAG"].astype(int),
        "hs": _stat(d, "HS"), "as_": _stat(d, "AS"), "hst": _stat(d, "HST"), "ast": _stat(d, "AST"),
        "hc": _stat(d, "HC"), "ac": _stat(d, "AC"), "hy": _stat(d, "HY"), "ay": _stat(d, "AY"),
        "hr": _stat(d, "HR"), "ar": _stat(d, "AR"),
    })
    # ---- 1X2
    o["open_h"], o["open_d"], o["open_a"] = _pick(d, "PSH", "AvgH"), _pick(d, "PSD", "AvgD"), _pick(d, "PSA", "AvgA")
    o["close_h"], o["close_d"], o["close_a"] = _pick(d, "PSCH", "AvgCH", "PSH"), _pick(d, "PSCD", "AvgCD", "PSD"), _pick(d, "PSCA", "AvgCA", "PSA")
    o["b365_h"], o["b365_d"], o["b365_a"] = _pick(d, "B365H"), _pick(d, "B365D"), _pick(d, "B365A")
    o["max_h"], o["max_d"], o["max_a"] = _pick(d, "MaxH", "BbMxH"), _pick(d, "MaxD", "BbMxD"), _pick(d, "MaxA", "BbMxA")
    # ---- totals 2.5
    o["open_o"], o["open_u"] = _pick(d, "P>2.5", "Avg>2.5", "BbAv>2.5"), _pick(d, "P<2.5", "Avg<2.5", "BbAv<2.5")
    o["close_o"], o["close_u"] = _pick(d, "PC>2.5", "AvgC>2.5", "P>2.5", "BbAv>2.5"), _pick(d, "PC<2.5", "AvgC<2.5", "P<2.5", "BbAv<2.5")
    o["b365_o"], o["b365_u"] = _pick(d, "B365>2.5"), _pick(d, "B365<2.5")
    o["max_o"], o["max_u"] = _pick(d, "Max>2.5", "BbMx>2.5"), _pick(d, "Max<2.5", "BbMx<2.5")
    # ---- Asian handicap (home line)
    q = lambda s: (pd.to_numeric(s, errors="coerce") * 4).round() / 4
    ahh = d["AHh"] if "AHh" in d else d.get("BbAHh")
    o["open_ahl"] = q(ahh)
    o["open_ahh"], o["open_aha"] = _pick(d, "PAHH", "AvgAHH", "BbAvAHH"), _pick(d, "PAHA", "AvgAHA", "BbAvAHA")
    o["close_ahl"] = q(d["AHCh"]) if "AHCh" in d else o["open_ahl"]
    o["close_ahh"], o["close_aha"] = _pick(d, "PCAHH", "AvgCAHH", "PAHH", "AvgAHH", "BbAvAHH"), _pick(d, "PCAHA", "AvgCAHA", "PAHA", "AvgAHA", "BbAvAHA")
    o["b365_ahh"], o["b365_aha"] = _pick(d, "B365AHH"), _pick(d, "B365AHA")
    o["max_ahh"], o["max_aha"] = _pick(d, "MaxAHH", "BbMxAHH"), _pick(d, "MaxAHA", "BbMxAHA")
    # "Max" mixes 40+ books (and exchanges from 2024-25); a best price more than 10% above
    # Pinnacle is almost always a stale or wrong quote, so it is dropped.
    for x in ("h", "d", "a", "o", "u", "ahh", "aha"):
        bad = o[f"max_{x}"] > 1.10 * o[f"open_{x}"]
        o.loc[bad, f"max_{x}"] = np.nan
    return o


def load_all(leagues=LEAGUES, seasons=SEASONS) -> pd.DataFrame:
    df = pd.concat([load_season(lg, s) for lg in leagues for s in seasons if (RAW / f"{lg}_{s}.csv").exists()],
                   ignore_index=True)
    df = df.dropna(subset=["date"]).sort_values(["date", "lg", "home"]).reset_index(drop=True)
    df["mid"] = df["lg"] + "|" + df["date"].dt.strftime("%Y-%m-%d") + "|" + df["home"] + "|" + df["away"]
    df["res"] = np.select([df.hg > df.ag, df.hg == df.ag], [0, 1], 2)  # 0 home, 1 draw, 2 away
    df["tg"] = df.hg + df.ag
    return df
