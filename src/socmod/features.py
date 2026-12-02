"""Feature table for the machine-learning layer.

Everything here is known when the opening price is posted (results up to the previous
game of each team, the opening market, and the Sheets model's projection)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

from .bets import model_markets


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def team_form(m: pd.DataFrame) -> pd.DataFrame:
    """Rolling pre-match form per team (shifted so a game never sees itself)."""
    xg = lambda s, t: 0.30 * t + 0.035 * (s - t)
    home = pd.DataFrame({"mid": m.mid, "lg": m.lg, "season": m.season, "date": m.date, "team": m.home, "venue": 1,
                         "gf": m.hg, "ga": m.ag, "sf": m.hs, "sa": m.as_, "tf": m.hst, "ta": m.ast,
                         "xgf": xg(m.hs, m.hst), "xga": xg(m.as_, m.ast), "cf": m.hc, "ca": m.ac,
                         "pts": np.select([m.res == 0, m.res == 1], [3, 1], 0),
                         "imp_f": m.close_lh, "imp_a": m.close_la,
                         "mv_sup": (m.close_lh - m.close_la) - (m.open_lh - m.open_la),
                         "mv_tot": (m.close_lh + m.close_la) - (m.open_lh + m.open_la)})
    away = pd.DataFrame({"mid": m.mid, "lg": m.lg, "season": m.season, "date": m.date, "team": m.away, "venue": 0,
                         "gf": m.ag, "ga": m.hg, "sf": m.as_, "sa": m.hs, "tf": m.ast, "ta": m.hst,
                         "xgf": xg(m.as_, m.ast), "xga": xg(m.hs, m.hst), "cf": m.ac, "ca": m.hc,
                         "pts": np.select([m.res == 2, m.res == 1], [3, 1], 0),
                         "imp_f": m.close_la, "imp_a": m.close_lh,
                         "mv_sup": -((m.close_lh - m.close_la) - (m.open_lh - m.open_la)),
                         "mv_tot": (m.close_lh + m.close_la) - (m.open_lh + m.open_la)})
    t = pd.concat([home, away]).sort_values(["team", "lg", "date"]).reset_index(drop=True)
    g = t.groupby(["lg", "team"], sort=False)
    out = t[["mid", "venue"]].copy()
    # over-/under-performance vs what the market expected = luck or real change
    t["g_minus_imp"] = t.gf - t.imp_f
    t["ga_minus_imp"] = t.ga - t.imp_a
    t["xg_minus_imp"] = t.xgf - t.imp_f
    t["xga_minus_imp"] = t.xga - t.imp_a
    for col in ["gf", "ga", "xgf", "xga", "tf", "ta", "pts", "g_minus_imp", "ga_minus_imp", "xg_minus_imp", "xga_minus_imp", "mv_sup", "mv_tot", "cf", "ca"]:
        sh = g[col].shift(1)
        for n in (5, 10):
            out[f"{col}_r{n}"] = sh.groupby([t.lg, t.team]).transform(lambda s: s.rolling(n, min_periods=2).mean())
    out["rest"] = (t.date - g.date.shift(1)).dt.days.clip(upper=21)
    out["imp_f_now"] = g.imp_f.shift(1); out["imp_a_now"] = g.imp_a.shift(1)
    # market rating drift: implied goals of the last game vs 5 games before
    out["imp_drift"] = (g.imp_f.shift(1) - g.imp_a.shift(1)) - (g.imp_f.shift(6) - g.imp_a.shift(6))
    out["n_season"] = t.groupby(["lg", "team", "season"]).cumcount()
    return out


def build_features(m: pd.DataFrame, proj: pd.DataFrame, rho=-0.08) -> pd.DataFrame:
    d = m.merge(proj, on="mid", how="inner").reset_index(drop=True)
    tf = team_form(m)
    hf = tf[tf.venue == 1].drop(columns="venue").add_prefix("h_").rename(columns={"h_mid": "mid"})
    af = tf[tf.venue == 0].drop(columns="venue").add_prefix("a_").rename(columns={"a_mid": "mid"})
    d = d.merge(hf, on="mid", how="left").merge(af, on="mid", how="left")
    mm = model_markets(d.lh.values, d.la.values, d.open_ahl.values, rho)
    X = pd.DataFrame(index=d.index)
    # opening market
    X["o_pH"], X["o_pD"], X["o_pA"], X["o_pO"] = d.open_pH, d.open_pD, d.open_pA, d.open_pO
    X["o_sup"], X["o_tot"] = d.open_lh - d.open_la, d.open_lh + d.open_la
    X["o_ierr"] = d.open_ierr                       # 1X2 / O-U / AH disagreement inside the market
    X["o_ahl"] = d.open_ahl
    X["o_pAH"] = d.open_pAH
    # retail vs sharp: where Bet365 disagrees with Pinnacle
    for s, c in [("h", "pH"), ("d", "pD"), ("a", "pA")]:
        X[f"b365_gap_{s}"] = (1 / d[f"b365_{s}"]) / (1 / d.b365_h + 1 / d.b365_d + 1 / d.b365_a) - d[f"open_{c}"]
    X["b365_gap_o"] = (1 / d.b365_o) / (1 / d.b365_o + 1 / d.b365_u) - d.open_pO
    X["b365_over"] = 1 / d.b365_h + 1 / d.b365_d + 1 / d.b365_a - 1
    X["pin_over"] = 1 / d.open_h + 1 / d.open_d + 1 / d.open_a - 1
    X["max_gap_h"] = d.max_h / d.open_h - 1; X["max_gap_a"] = d.max_a / d.open_a - 1
    X["max_gap_o"] = d.max_o / d.open_o - 1; X["max_gap_u"] = d.max_u / d.open_u - 1
    # Sheets model
    X["s_sup"], X["s_tot"] = d.lh - d.la, d.lh + d.la
    X["s_gap_sup"], X["s_gap_tot"] = X.s_sup - X.o_sup, X.s_tot - X.o_tot
    X["s_mr_gap_sup"] = (d.mr_lh - d.mr_la) - X.o_sup
    X["s_mr_gap_tot"] = (d.mr_lh + d.mr_la) - X.o_tot
    X["s_pr_gap_sup"] = (d.pr_lh - d.pr_la) - X.o_sup
    X["s_pr_gap_tot"] = (d.pr_lh + d.pr_la) - X.o_tot
    X["s_gap_pH"] = mm.mH - d.open_pH; X["s_gap_pA"] = mm.mA - d.open_pA; X["s_gap_pO"] = mm.mO - d.open_pO
    X["s_bias"] = d.bias_t
    X["rel"] = np.minimum(d.gH, d.gA)
    # form (home, away and differences)
    keep = [c for c in tf.columns if c not in ("mid", "venue")]
    for c in keep:
        X[f"h_{c}"] = d[f"h_{c}"]; X[f"a_{c}"] = d[f"a_{c}"]
    for c in ["xgf_r10", "xga_r10", "pts_r10", "g_minus_imp_r10", "xg_minus_imp_r10", "mv_sup_r5", "imp_drift", "rest"]:
        X[f"d_{c}"] = d[f"h_{c}"] - d[f"a_{c}"]
    # context
    X["lg"] = d.lg.astype("category").cat.codes
    X["month"] = d.date.dt.month
    X["dow"] = d.date.dt.dayofweek
    meta = d[["mid", "lg", "season", "date", "home", "away", "hg", "ag", "res", "tg",
              "open_pH", "open_pD", "open_pA", "open_pO", "close_pH", "close_pD", "close_pA", "close_pO",
              "open_lh", "open_la", "close_lh", "close_la", "open_ahl", "close_ahl", "open_pAH", "close_pAH", "lh", "la"]].copy()
    meta["y_mv_tot"] = (d.close_lh + d.close_la) - (d.open_lh + d.open_la)
    meta["y_mv_sup"] = (d.close_lh - d.close_la) - (d.open_lh - d.open_la)
    return X, meta
