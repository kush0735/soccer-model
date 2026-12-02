"""Walk-forward machine learning on top of the opening market and the Sheets model.

Four LightGBM models are refit before every test season on all earlier seasons
(the last training season is held out for early stopping):

* ``mv_tot`` / ``mv_sup`` - regression: how far the market's implied total goals /
  goal supremacy will move between the opening and the closing price. Predicting the
  close is the most direct route to positive CLV.
* ``res``  - 3-class outcome model that starts from the opening market (log-odds as
  ``init_score``) and only learns corrections to it.
* ``ou``   - same for Over 2.5.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .core import score_mat, probs1x2, over_wl, home_ah_wl, share

BASE = dict(learning_rate=0.02, num_leaves=15, min_data_in_leaf=150, feature_fraction=0.7, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7, num_threads=2)


def _fit(params, Xtr, ytr, Xva, yva, init_tr=None, init_va=None, rounds=2000):
    dtr = lgb.Dataset(Xtr, ytr, init_score=init_tr, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, init_score=init_va, reference=dtr, free_raw_data=False)
    return lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def walk_ml(X: pd.DataFrame, meta: pd.DataFrame, test_seasons, first_train=2017):
    out = []
    imps = []
    lo = np.log(np.clip(meta[["open_pH", "open_pD", "open_pA"]].values, 1e-6, 1))
    lgo = np.log(np.clip(meta.open_pO.values, 1e-6, 1 - 1e-6) / (1 - np.clip(meta.open_pO.values, 1e-6, 1 - 1e-6)))
    ok = np.isfinite(lo).all(1) & np.isfinite(lgo) & meta.y_mv_tot.notna().values & meta.y_mv_sup.notna().values
    for S in test_seasons:
        tr = ok & (meta.season.values >= first_train) & (meta.season.values < S - 1)
        va = ok & (meta.season.values == S - 1)
        te = ok & (meta.season.values == S)
        res = pd.DataFrame({"mid": meta.mid[te].values})
        for name, y in [("mv_tot", meta.y_mv_tot.values), ("mv_sup", meta.y_mv_sup.values)]:
            mdl = _fit({**BASE, "objective": "huber", "alpha": 0.3}, X[tr], y[tr], X[va], y[va])
            res[f"pred_{name}"] = mdl.predict(X[te], num_iteration=mdl.best_iteration)
            imps.append(pd.Series(mdl.feature_importance("gain"), index=X.columns, name=f"{name}_{S}"))
        # outcome (residual over the opening market)
        mdl = _fit({**BASE, "objective": "multiclass", "num_class": 3}, X[tr], meta.res.values[tr], X[va], meta.res.values[va],
                   lo[tr].ravel(order="F"), lo[va].ravel(order="F"))
        raw = mdl.predict(X[te], num_iteration=mdl.best_iteration, raw_score=True) + lo[te]
        P = np.exp(raw - raw.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        res["ml_pH"], res["ml_pD"], res["ml_pA"] = P[:, 0], P[:, 1], P[:, 2]
        res["res_iters"] = mdl.best_iteration
        imps.append(pd.Series(mdl.feature_importance("gain"), index=X.columns, name=f"res_{S}"))
        y = (meta.tg.values > 2.5).astype(float)
        mdl = _fit({**BASE, "objective": "binary"}, X[tr], y[tr], X[va], y[va], lgo[tr], lgo[va])
        z = mdl.predict(X[te], num_iteration=mdl.best_iteration, raw_score=True) + lgo[te]
        res["ml_pO"] = 1 / (1 + np.exp(-z))
        res["ou_iters"] = mdl.best_iteration
        imps.append(pd.Series(mdl.feature_importance("gain"), index=X.columns, name=f"ou_{S}"))
        out.append(res)
        print("ML season", S, "train", int(tr.sum()), "test", int(te.sum()), flush=True)
    return pd.concat(out, ignore_index=True), pd.concat(imps, axis=1)


def predicted_close_probs(meta: pd.DataFrame, pred: pd.DataFrame, rho=-0.08, shrink=1.0):
    """Probabilities of the *predicted closing line*: the opening no-vig prices moved by the
    change a Dixon-Coles grid shows when the implied goals shift by the predicted moves."""
    d = meta.merge(pred, on="mid")

    def grid(lh, la):
        M = score_mat(np.clip(lh, 0.05, None), np.clip(la, 0.05, None), rho)
        pH, pD, pA = probs1x2(M)
        wo, _ = over_wl(M, np.full(len(lh), 2.5))
        w, l = home_ah_wl(M, np.nan_to_num(d.open_ahl.values))
        return np.stack([pH, pD, pA, wo, share(w, l)], 1)

    T0, S0 = (d.open_lh + d.open_la).values, (d.open_lh - d.open_la).values
    T1, S1 = T0 + shrink * d.pred_mv_tot.values, S0 + shrink * d.pred_mv_sup.values
    g0 = grid((T0 + S0) / 2, (T0 - S0) / 2)
    g1 = grid((T1 + S1) / 2, (T1 - S1) / 2)
    base = np.stack([d.open_pH, d.open_pD, d.open_pA, d.open_pO, d.open_pAH], 1)
    P = np.clip(base + (g1 - g0), 0.005, 0.995)
    P[:, :3] /= P[:, :3].sum(1, keepdims=True)
    return pd.DataFrame({"mid": d.mid, "pc_pH": P[:, 0], "pc_pD": P[:, 1], "pc_pA": P[:, 2], "pc_pO": P[:, 3], "pc_pAH": P[:, 4]})
