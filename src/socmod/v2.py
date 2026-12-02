"""v2.0 "predicted closing line" layer - the version that ships inside the Google Sheet.

Only features the sheet can compute itself are used (Pinnacle + Bet365 prices from
football-data's fixtures.csv, the sheet's own projection, and each team's past
open->close line moves from the football-data history files). Two compact LightGBM
models predict how far the implied total goals and goal supremacy move before kickoff;
they are exported as JSON trees that a small Apps Script evaluator walks.
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

LG_CODE = {"D1": 0, "E0": 1, "F1": 2, "I1": 3, "SP1": 4}   # sheet codes BUN, EPL, L1, SA, LL map to these
FEATURES = ["o_pH", "o_pD", "o_pA", "o_pO", "o_sup", "o_tot", "o_ierr",
            "b365_gap_h", "b365_gap_d", "b365_gap_a", "b365_gap_o", "b365_over", "pin_over",
            "s_gap_sup", "s_gap_tot",
            "h_mv_tot_r5", "a_mv_tot_r5", "h_mv_tot_r10", "a_mv_tot_r10",
            "h_mv_sup_r5", "a_mv_sup_r5", "h_mv_sup_r10", "a_mv_sup_r10",
            "h_n_season", "a_n_season", "lg", "month"]
PARAMS = dict(learning_rate=0.03, num_leaves=7, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=10.0, objective="huber", alpha=0.3, verbose=-1, seed=7, num_threads=2)


def team_moves(m: pd.DataFrame) -> pd.DataFrame:
    """Per game: each team's average open->close move over its previous 5 / 10 league games."""
    mt = (m.close_lh + m.close_la) - (m.open_lh + m.open_la)
    ms = (m.close_lh - m.close_la) - (m.open_lh - m.open_la)
    t = pd.concat([
        pd.DataFrame({"mid": m.mid, "lg": m.lg, "season": m.season, "date": m.date, "team": m.home, "venue": 1, "mv_tot": mt, "mv_sup": ms}),
        pd.DataFrame({"mid": m.mid, "lg": m.lg, "season": m.season, "date": m.date, "team": m.away, "venue": 0, "mv_tot": mt, "mv_sup": -ms}),
    ]).sort_values(["lg", "team", "date"]).reset_index(drop=True)
    g = t.groupby(["lg", "team"], sort=False)
    out = t[["mid", "venue"]].copy()
    for c in ("mv_tot", "mv_sup"):
        sh = g[c].shift(1)
        for n in (5, 10):
            out[f"{c}_r{n}"] = sh.groupby([t.lg, t.team]).transform(lambda s: s.rolling(n, min_periods=2).mean())
    out["n_season"] = t.groupby(["lg", "team", "season"]).cumcount()
    return out


def features(m: pd.DataFrame, proj: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = m.merge(proj, on="mid", how="inner").reset_index(drop=True)
    tm = team_moves(m)
    for v, p in ((1, "h_"), (0, "a_")):
        x = tm[tm.venue == v].drop(columns="venue")
        d = d.merge(x.rename(columns={c: p + c for c in x.columns if c != "mid"}), on="mid", how="left")
    X = pd.DataFrame(index=d.index)
    X["o_pH"], X["o_pD"], X["o_pA"], X["o_pO"] = d.open_pH, d.open_pD, d.open_pA, d.open_pO
    X["o_sup"], X["o_tot"], X["o_ierr"] = d.open_lh - d.open_la, d.open_lh + d.open_la, d.open_ierr
    s = 1 / d.b365_h + 1 / d.b365_d + 1 / d.b365_a
    X["b365_gap_h"] = (1 / d.b365_h) / s - d.open_pH
    X["b365_gap_d"] = (1 / d.b365_d) / s - d.open_pD
    X["b365_gap_a"] = (1 / d.b365_a) / s - d.open_pA
    X["b365_gap_o"] = (1 / d.b365_o) / (1 / d.b365_o + 1 / d.b365_u) - d.open_pO
    X["b365_over"] = s - 1
    X["pin_over"] = 1 / d.open_h + 1 / d.open_d + 1 / d.open_a - 1
    X["s_gap_sup"] = (d.lh - d.la) - X.o_sup
    X["s_gap_tot"] = (d.lh + d.la) - X.o_tot
    for c in ["mv_tot_r5", "mv_tot_r10", "mv_sup_r5", "mv_sup_r10", "n_season"]:
        X["h_" + c] = d["h_" + c]; X["a_" + c] = d["a_" + c]
    X["lg"] = d.lg.map(LG_CODE).astype(float)
    X["month"] = d.date.dt.month.astype(float)
    X = X[FEATURES]
    y = pd.DataFrame({"mid": d.mid, "season": d.season,
                      "mv_tot": (d.close_lh + d.close_la) - (d.open_lh + d.open_la),
                      "mv_sup": (d.close_lh - d.close_la) - (d.open_lh - d.open_la)})
    return X, y


def walk(X, y, test_seasons, first=2017):
    out = []
    for S in test_seasons:
        ok = y.mv_tot.notna() & y.mv_sup.notna() & X.o_tot.notna()
        tr = ok & (y.season >= first) & (y.season < S - 1); va = ok & (y.season == S - 1); te = ok & (y.season == S)
        r = pd.DataFrame({"mid": y.mid[te].values})
        for t in ("mv_tot", "mv_sup"):
            dtr = lgb.Dataset(X[tr], y[t][tr]); dva = lgb.Dataset(X[va], y[t][va], reference=dtr)
            b = lgb.train(PARAMS, dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
            r[f"pred_{t}"] = b.predict(X[te], num_iteration=b.best_iteration)
            r[f"iters_{t}"] = b.best_iteration
        out.append(r)
    return pd.concat(out, ignore_index=True)


def train_final(X, y, rounds: dict, first=2017):
    ok = y.mv_tot.notna() & y.mv_sup.notna() & X.o_tot.notna() & (y.season >= first)
    models = {}
    for t in ("mv_tot", "mv_sup"):
        models[t] = lgb.train(PARAMS, lgb.Dataset(X[ok], y[t][ok]), int(rounds[t]))
    return models


def export_trees(booster: lgb.Booster) -> dict:
    """Compact JSON: every node is [feature, threshold, default_left, missing(0 none,1 zero,2 nan), left, right];
    a child that is a number wrapped as [value] is a leaf."""
    dm = booster.dump_model()
    names = dm["feature_names"]

    def node(n):
        if "leaf_value" in n:
            return [round(n["leaf_value"], 7)]
        miss = {"None": 0, "Zero": 1, "NaN": 2}[n.get("missing_type", "None")]
        assert n["decision_type"] == "<="
        return [n["split_feature"], float(n["threshold"]), 1 if n["default_left"] else 0, miss, node(n["left_child"]), node(n["right_child"])]

    return {"features": names, "trees": [node(t["tree_structure"]) for t in dm["tree_info"]]}


def predict_exported(model: dict, X: pd.DataFrame) -> np.ndarray:
    """Pure-Python evaluator with the same logic as the Apps Script one (used for the parity test)."""
    A = X[model["features"]].values.astype(float)

    def walk_tree(n, row):
        while len(n) > 1:
            f, thr, dl, miss, L, R = n
            v = row[f]
            if np.isnan(v):
                if miss == 2:
                    n = L if dl else R; continue
                v = 0.0
            if miss == 1 and v == 0.0:
                n = L if dl else R; continue
            n = L if v <= thr else R
        return n[0]

    return np.array([sum(walk_tree(t, r) for t in model["trees"]) for r in A])
