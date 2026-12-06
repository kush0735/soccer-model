"""football-data.co.uk season files: results, shots, corners, cards and Pinnacle opening/closing odds.

Season files are cached; the current and previous season are re-downloaded when older than 6 hours
(football-data updates twice a week)."""
from __future__ import annotations

import datetime as dt
import logging
import time

import pandas as pd

from ... import data as fdata
from ..config import CACHE, LEAGUES
from .http import get

log = logging.getLogger(__name__)
FD = CACHE / "fd"
URL = "https://www.football-data.co.uk/mmz4281/{s}/{d}.csv"


def season_code(year_start: int) -> str:
    return f"{year_start % 100:02d}{(year_start + 1) % 100:02d}"


def current_season_start(today: dt.date | None = None) -> int:
    t = today or dt.date.today()
    return t.year if t.month >= 7 else t.year - 1


def seasons(n: int, today=None) -> list[str]:
    s0 = current_season_start(today)
    return [season_code(y) for y in range(s0 - n + 1, s0 + 1)]


def refresh(leagues=LEAGUES, n_seasons=4, max_age_h=6.0, seed_dir=None) -> list[str]:
    """Download missing / stale season files. Returns a list of problems (empty = all good)."""
    FD.mkdir(parents=True, exist_ok=True)
    probs, ss = [], seasons(n_seasons)
    for lg in leagues:
        for i, s in enumerate(ss):
            f = FD / f"{lg.fd}_{s}.csv"
            if not f.exists() and seed_dir is not None and (seed_dir / f.name).exists():
                f.write_bytes((seed_dir / f.name).read_bytes())
            recent = i >= len(ss) - 2
            if f.exists() and (not recent or time.time() - f.stat().st_mtime < max_age_h * 3600):
                continue
            try:
                r = get(URL.format(s=s, d=lg.fd))
                if r.status_code == 200 and r.content[:4] in (b"Div,", b"\xef\xbb\xbfD"):
                    f.write_bytes(r.content)
                elif not f.exists():
                    probs.append(f"{lg.fd} {s}: HTTP {r.status_code}")
            except Exception as e:  # keep the stale copy
                probs.append(f"{lg.fd} {s}: {e}")
    return probs


def load(leagues=LEAGUES, n_seasons=4) -> pd.DataFrame:
    parts = []
    for lg in leagues:
        for s in seasons(n_seasons):
            f = FD / f"{lg.fd}_{s}.csv"
            if f.exists():
                try:
                    parts.append(fdata.load_season(lg.fd, s, FD))
                except Exception as e:
                    log.warning("football-data %s %s unreadable: %s", lg.fd, s, e)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).dropna(subset=["date"])
    df = df.sort_values(["date", "lg", "home"]).reset_index(drop=True)
    df["mid"] = df["lg"] + "|" + df["date"].dt.strftime("%Y-%m-%d") + "|" + df["home"] + "|" + df["away"]
    df["res"] = (df.hg < df.ag) * 2 + (df.hg == df.ag) * 1
    df["tg"] = df.hg + df.ag
    return df
