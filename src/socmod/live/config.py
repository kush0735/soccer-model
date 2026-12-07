"""Live pipeline configuration.

Everything a run needs that is not a secret lives here. Secrets (Google service account,
API keys) come from environment variables (GitHub Actions secrets); API keys can also be
typed into the Sheet's Settings tab, which the run reads first.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
CACHE = Path(os.environ.get("SOCMOD_CACHE", ROOT / "data" / "cache"))
ARTIFACTS = ROOT / "models" / "live"
TZ = ZoneInfo("America/New_York")
SHEET_ID = os.environ.get("SHEET_ID") or "1x587aw6rQB5DHXPDpBYeAyx9LBBJSOGpyh0d71Gx_Rw"


@dataclass(frozen=True)
class League:
    code: str          # sheet code
    name: str
    fd: str            # football-data.co.uk division
    espn: str          # ESPN league slug
    understat: str     # penaltyblog Understat competition name
    odds_api: str      # The Odds API sport key


LEAGUES = [
    League("EPL", "Premier League", "E0", "eng.1", "ENG Premier League", "soccer_epl"),
    League("BUN", "Bundesliga", "D1", "ger.1", "DEU Bundesliga 1", "soccer_germany_bundesliga"),
    League("SA", "Serie A", "I1", "ita.1", "ITA Serie A", "soccer_italy_serie_a"),
    League("L1", "Ligue 1", "F1", "fra.1", "FRA Ligue 1", "soccer_france_ligue_one"),
    League("LL", "La Liga", "SP1", "esp.1", "ESP La Liga", "soccer_spain_la_liga"),
]
BY_CODE = {l.code: l for l in LEAGUES}
BY_FD = {l.fd: l for l in LEAGUES}

# Sheet tabs written by the Python pipeline. During the side-by-side run they carry a prefix
# so the Apps Script tabs keep working. At cutover set the repository variable TAB_PREFIX to "none".
# (An empty / unset variable keeps the safe "PY " prefix, so nothing of the Apps Script is ever overwritten by accident.)
_tp = (os.environ.get("TAB_PREFIX") or "PY ").strip()
TAB_PREFIX = "" if _tp.lower() == "none" else _tp.rstrip() + " "


def tab(name: str) -> str:
    return (("_" + TAB_PREFIX + name[1:]) if name.startswith("_") else TAB_PREFIX + name).replace("  ", " ")


@dataclass
class Settings:
    """Defaults; the Sheet's Settings tab (same labels as the Apps Script) overrides them."""
    days_ahead: int = 3
    leagues_on: str = "EPL,BUN,SA,L1,LL"
    history_seasons: int = 4                 # seasons of history used for live fits
    rho: float = -0.08                       # Dixon-Coles low-score correlation
    # --- confidence tiers for the winner call (#1)
    strong_win: float = 0.60                 # top outcome >= this -> STRONG
    lean_win: float = 0.47                   # top >= this and gap to 2nd >= lean_gap -> LEAN
    lean_gap: float = 0.08
    # --- market blend used for bets (model share; the rest is the sharp no-vig market)
    w_model: float = 0.20   # backtest 2024-26: best price + 0.2 model weight = +3.6% ROI, beat the close 67%
    # --- bet grading
    lean_ev: float = 0.02
    bet_ev: float = 0.03
    max_edge: float = 0.08                   # model > market by more than this = suspicious (missing news)
    min_odds: int = -300
    my_books: str = "draftkings,fanduel,betmgm"
    # --- value bets (team totals, corners): model only
    value_min_p: float = 0.58   # (old rule, no longer used)
    tt_min_ev: float = 0.03     # team totals listed when model EV at your book's price is at least this
    # --- Odds API
    odds_api_key: str = ""
    odds_regions: str = "us,eu"
    odds_props: bool = True                  # team totals (event endpoint, extra credits)
    sgo_key: str = ""                        # SportsGameOdds (preferred when set; The Odds API is the fallback)
    api_football_key: str = ""
    injury_on: bool = True
    injury_scale: float = 1.0
    extra: dict = field(default_factory=dict)

    @property
    def leagues(self):
        on = {c.strip().upper() for c in self.leagues_on.replace(";", ",").split(",")}
        return [l for l in LEAGUES if l.code in on]


# Settings tab label -> attribute (labels match the Apps Script Settings tab)
SETTINGS_LABELS = {
    "Days ahead to load": "days_ahead", "Leagues on (codes)": "leagues_on", "Dixon-Coles rho": "rho",
    "Books you can bet": "my_books", "The Odds API key (recommended)": "odds_api_key",
    "API-Football key (free, for non-EPL injuries)": "api_football_key", "Use injury report (Y/N)": "injury_on",
    "Injury effect size": "injury_scale", "Ignore prices shorter than (American)": "min_odds",
    "v2: LEAN at EV of at least": "lean_ev", "v2: BET at EV of at least": "bet_ev",
    "Max believable edge (win %)": "max_edge",
    # new (Python) settings - added to the Settings tab automatically
    "PY: weight on model vs market (bets)": "w_model", "PY: STRONG winner at": "strong_win",
    "PY: LEAN winner at": "lean_win", "PY: LEAN winner gap": "lean_gap", "PY: team totals min EV": "tt_min_ev",
    "PY: Odds API team totals (Y/N)": "odds_props",
    "PY: SportsGameOdds key": "sgo_key",
}
