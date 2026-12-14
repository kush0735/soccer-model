"""The projection model.

Four independent views of each team, then a machine-learning layer that learns how to combine them
(plus form, rest and ratings) into expected goals for the home and the away team:

1. Market ratings (MR)   - team strength as the sharp market has priced it in past games (implied goals
                           from Pinnacle's closing 1X2 + total + Asian handicap), ridge-fitted with time decay.
2. Dixon-Coles (DC)      - the classic goals model (penaltyblog), time-weighted, with the low-score correction.
3. xG ratings (XG)       - Poisson ratings fitted on expected goals (Understat; shot-based fallback).
4. Elo + pi-ratings      - sequential rating systems (goal-difference Elo; penaltyblog pi-ratings).
5. ML (LightGBM)         - Poisson gradient boosting on the components + rolling form (goals, xG, shots on
                           target, corners, points), rest days and league. Trained on every top-5 game since
                           2017 with walk-forward features (each game only sees data from before it).

Output per game: model expected goals (lam_h, lam_a) and every component, so the Projections tab can show
where a number comes from. The sharp market is NOT an input to the ML layer's current-game features (only
past games' prices, through the market ratings), so the projection is an independent opinion; the market
blend for betting happens later in picks.py.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import fit_mr, fit_pr
from ..sheets_model import add_implied
from .config import ARTIFACTS, CACHE

log = logging.getLogger(__name__)
EPOCH = pd.Timestamp("2000-01-01")

P = dict(hl_mr=90, hl_fast=20, mix=4, k_mr=0.1, hl_xg=60, k_xg=2.0, summer=120, window=400,
         prom_att=-0.2, prom_def=-0.2, dc_xi=0.0018, dc_window=730, lag=1)


# ------------------------------------------------------------------ history
def prepare(m: pd.DataFrame, rho=-0.08) -> pd.DataFrame:
    """Adds market-implied goals (open/close) to the match table (needs xgh/xga already merged)."""
    m = add_implied(m, rho)
    m["day"] = (m.date - EPOCH).dt.days
    return m


# ------------------------------------------------------------------ component ratings
def _fit_components(g: pd.DataFrame, today: int, cur_season: int, teams: pd.Index):
    """Fit MR, XG and DC on league history `g` (games up to `today`)."""
    nT = len(teams)
    hm = (g.day.values <= today - P["lag"] + 1) & (g.day.values >= today - P["window"])
    h = g[hm]
    if len(h) < 30:
        return None
    H, A = teams.get_indexer(h.home), teams.get_indexer(h.away)
    prev = h.season.values != cur_season
    seen = np.zeros(nT, bool)
    seen[H[prev]] = True; seen[A[prev]] = True
    if not prev.any():
        seen[:] = True
    pa = np.where(seen, 0.0, P["prom_att"]); pdf = np.where(seen, 0.0, P["prom_def"])
    age = today - h.day.values + np.where(prev, P["summer"], 0)
    # 1. market ratings on closing implied goals
    ok = np.isfinite(h.close_lh.values) & np.isfinite(h.close_la.values)
    w = 0.5 ** (age / P["hl_mr"]) + P["mix"] * 0.5 ** (age / P["hl_fast"])
    mr = fit_mr(H[ok], A[ok], np.log(h.close_lh.values[ok]), np.log(h.close_la.values[ok]), w[ok], nT, P["k_mr"], pa, pdf, 25)
    # 2. xG ratings
    wx = 0.5 ** (age / P["hl_xg"])
    xh = np.where(np.isfinite(h.xgh.values), h.xgh.values, h.hg.values)
    xa = np.where(np.isfinite(h.xga.values), h.xga.values, h.ag.values)
    xg = fit_pr(H, A, xh, xa, wx, nT, P["k_xg"], pa, pdf, 25)
    # 3. Dixon-Coles (penaltyblog), last dc_window days
    dc = None
    try:
        import penaltyblog as pb
        dm = h.day.values >= today - P["dc_window"]
        d = h[dm]
        if len(d) >= 60:
            wd = np.exp(-P["dc_xi"] * (today - d.day.values))
            mod = pb.models.DixonColesGoalModel(d.hg.values, d.ag.values, d.home.values, d.away.values, wd)
            mod.fit()
            prm = mod.get_params()
            dc = dict(att={t: prm.get(f"attack_{t}") for t in teams}, de={t: prm.get(f"defence_{t}") for t in teams},
                      hfa=prm.get("home_advantage", 0.25), rho=prm.get("rho", -0.08))
    except Exception as e:  # keep going without DC
        log.debug("DC fit failed: %s", e)
    # games in the last 365 days (reliability)
    l365 = h.day.values >= today - 365
    ng = np.bincount(H[l365], minlength=nT) + np.bincount(A[l365], minlength=nT)
    return mr, xg, dc, ng


def _predict_components(fit, teams: pd.Index, home, away) -> pd.DataFrame:
    mr, xg, dc, ng = fit
    hi, ai = teams.get_indexer(home), teams.get_indexer(away)
    out = {}
    mu, hfa, att, de = mr[:4]
    for nm, (m_, f_, a_, d_) in (("mr", (mu, hfa, att, de)), ("xg", xg)):
        aa = np.where(hi >= 0, a_[np.maximum(hi, 0)], 0.0); dd = np.where(ai >= 0, d_[np.maximum(ai, 0)], 0.0)
        ab = np.where(ai >= 0, a_[np.maximum(ai, 0)], 0.0); db = np.where(hi >= 0, d_[np.maximum(hi, 0)], 0.0)
        out[f"{nm}_lh"] = np.exp(m_ + f_ + aa - dd)
        out[f"{nm}_la"] = np.exp(m_ + ab - db)
    if dc is not None:
        def g(dct, t):
            v = dct.get(t)
            return np.nan if v is None else v
        ah = np.array([g(dc["att"], t) for t in home]); aw = np.array([g(dc["att"], t) for t in away])
        dh = np.array([g(dc["de"], t) for t in home]); dw = np.array([g(dc["de"], t) for t in away])
        out["dc_lh"] = np.exp(ah + dw + dc["hfa"])
        out["dc_la"] = np.exp(aw + dh)
    else:
        out["dc_lh"] = np.full(len(home), np.nan); out["dc_la"] = np.full(len(home), np.nan)
    out["gamesH"] = np.where(hi >= 0, ng[np.maximum(hi, 0)], 0)
    out["gamesA"] = np.where(ai >= 0, ng[np.maximum(ai, 0)], 0)
    return pd.DataFrame(out)


def components_now(hist: pd.DataFrame, fixtures: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Component expected goals for upcoming fixtures (columns lg, home, away)."""
    day = (today.normalize().tz_localize(None) - EPOCH).days if today.tzinfo else (today.normalize() - EPOCH).days
    out = []
    for lg, fx in fixtures.groupby("lg"):
        g = hist[hist.lg == lg]
        if g.empty:
            continue
        teams = pd.Index(sorted(set(g.home) | set(g.away) | set(fx.home) | set(fx.away)))
        fit = _fit_components(g, day, int(g.season.max()), teams)
        if fit is None:
            continue
        c = _predict_components(fit, teams, fx.home.values, fx.away.values)
        c.index = fx.index
        out.append(c)
    return pd.concat(out) if out else pd.DataFrame()


# ------------------------------------------------------------------ walk-forward component table (training)
def walk_components(hist: pd.DataFrame, start="2017-07-01") -> pd.DataFrame:
    """Weekly refits per league; each game gets components fitted on games before it. Cached by week."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / "walk_components.parquet"
    done = pd.read_parquet(cf) if cf.exists() else pd.DataFrame(columns=["mid"])
    have = set(done.mid)
    todo = hist[(hist.date >= start) & ~hist.mid.isin(have)]
    if todo.empty:
        return done
    rows, t0 = [], time.time()
    for lg, gl in todo.groupby("lg"):
        g = hist[hist.lg == lg].sort_values("date")
        teams = pd.Index(sorted(set(g.home) | set(g.away)))
        wk = ((gl.day - 2) // 7).values   # weeks starting Tuesday
        for w in np.unique(wk):
            tg = gl[wk == w]
            today = int(w * 7 + 2) - 1     # fit on the day before the week starts
            seasons = tg.season.values
            fit = _fit_components(g, today, int(seasons.max()), teams)
            if fit is None:
                continue
            c = _predict_components(fit, teams, tg.home.values, tg.away.values)
            c["mid"] = tg.mid.values
            rows.append(c)
        log.info("walk %s done (%.0fs)", lg, time.time() - t0)
    new = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    allc = pd.concat([done, new], ignore_index=True).drop_duplicates("mid", keep="last")
    allc.to_parquet(cf)
    return allc


# ------------------------------------------------------------------ sequential ratings + form
def elo_pi(hist: pd.DataFrame, fixtures: pd.DataFrame | None = None):
    """Pre-match goal-difference Elo and pi-rating expected goal difference for every past game, and the
    same for upcoming fixtures (ratings as of now)."""
    try:
        import penaltyblog as pb
        PI = pb.ratings.PiRatingSystem
    except Exception:
        PI = None
    pre = {}
    out_fx = {}
    for lg, g in hist.sort_values(["date"]).groupby("lg"):
        elo = {}
        pi = PI() if PI else None
        for mid, h, a, hg, ag in zip(g.mid, g.home, g.away, g.hg, g.ag):
            eh, ea = elo.get(h, 1500.0), elo.get(a, 1500.0)
            pre_pi = pi.expected_goal_difference(h, a) if pi else np.nan
            pre[mid] = (eh - ea, pre_pi)
            dr = eh + 60 - ea
            exp_h = 1 / (1 + 10 ** (-dr / 400))
            res = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
            gd = abs(hg - ag)
            k = 20 * (1 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8)
            elo[h] = eh + k * (res - exp_h); elo[a] = ea - k * (res - exp_h)
            if pi:
                pi.update_ratings(h, a, int(hg - ag))
        if fixtures is not None:
            for i, r in fixtures[fixtures.lg == lg].iterrows():
                out_fx[i] = (elo.get(r.home, 1450.0) - elo.get(r.away, 1450.0),
                             pi.expected_goal_difference(r.home, r.away) if pi else np.nan)
    past = pd.DataFrame.from_dict(pre, orient="index", columns=["elo_diff", "pi_gd"])
    past.index.name = "mid"
    fx = pd.DataFrame.from_dict(out_fx, orient="index", columns=["elo_diff", "pi_gd"]) if fixtures is not None else None
    return past.reset_index(), fx


FORM_COLS = ["gf", "ga", "xgf", "xga", "sotf", "sota", "cf", "ca", "pts"]


def _team_rows(hist: pd.DataFrame) -> pd.DataFrame:
    H = pd.DataFrame({"mid": hist.mid, "lg": hist.lg, "date": hist.date, "team": hist.home, "venue": 1,
                      "gf": hist.hg, "ga": hist.ag, "xgf": hist.xgh, "xga": hist.xga, "sotf": hist.hst, "sota": hist.ast,
                      "cf": hist.hc, "ca": hist.ac, "pts": np.select([hist.hg > hist.ag, hist.hg == hist.ag], [3, 1], 0)})
    A = pd.DataFrame({"mid": hist.mid, "lg": hist.lg, "date": hist.date, "team": hist.away, "venue": 0,
                      "gf": hist.ag, "ga": hist.hg, "xgf": hist.xga, "xga": hist.xgh, "sotf": hist.ast, "sota": hist.hst,
                      "cf": hist.ac, "ca": hist.hc, "pts": np.select([hist.ag > hist.hg, hist.hg == hist.ag], [3, 1], 0)})
    return pd.concat([H, A]).sort_values(["lg", "team", "date"]).reset_index(drop=True)


LAST_TEAM_DATES: dict = {}
OTHER_GAMES: pd.DataFrame | None = None   # (lg, team, date) of cup / European games, set by run.py


def _all_dates(t: pd.DataFrame) -> dict:
    """team -> sorted array of every match date we know (league + other competitions)."""
    parts = [t[["lg", "team", "date"]]]
    if OTHER_GAMES is not None and len(OTHER_GAMES):
        parts.append(OTHER_GAMES[["lg", "team", "date"]])
    a = pd.concat(parts, ignore_index=True)
    a["date"] = pd.to_datetime(a.date, utc=True).dt.tz_localize(None).dt.normalize()
    return {k: np.unique(g.date.values.astype("datetime64[D]")) for k, g in a.groupby(["lg", "team"])}


def _rest_g14(lgs, teams, dates, allx, fallback):
    """Days since the previous match in any competition (cap 21) and matches in the previous 14 days."""
    rest, g14 = np.array(fallback, float).copy(), np.full(len(dates), np.nan)
    for i, (lg, tm, d) in enumerate(zip(lgs, teams, np.asarray(dates).astype("datetime64[D]"))):
        arr = allx.get((lg, tm))
        if arr is None or not len(arr):
            continue
        j = np.searchsorted(arr, d, side="left")   # matches strictly before this date
        if j > 0:
            rest[i] = min(21, int((d - arr[j - 1]).astype(int)))
        g14[i] = j - np.searchsorted(arr, d - np.timedelta64(14, "D"), side="left")
    return rest, g14


def form(hist: pd.DataFrame, fixtures: pd.DataFrame | None = None):
    """Rolling means over the last 6 and 12 games (before the game) and rest days."""
    t = _team_rows(hist)
    g = t.groupby(["lg", "team"], sort=False)
    out = t[["mid", "venue"]].copy()
    for c in FORM_COLS:
        sh = g[c].shift(1)
        grp = sh.groupby([t.lg, t.team])
        for n in (6, 12):
            out[f"{c}_r{n}"] = grp.transform(lambda s: s.rolling(n, min_periods=2).mean()).values
    out["rest"] = (t.date - g.date.shift(1)).dt.days.clip(upper=21).values
    # all competitions (league + cups + Europe): true rest days and games in the 14 days before
    allx = _all_dates(t)
    global LAST_TEAM_DATES
    LAST_TEAM_DATES = {k: g.date.values for k, g in t.groupby(["lg", "team"])}
    out["rest"], out["g14"] = _rest_g14(t.lg.values, t.team.values, t.date.values, allx, out["rest"].values)
    past = out
    fx = None
    if fixtures is not None and len(fixtures):
        last = {}
        for (lg, team), s in t.groupby(["lg", "team"], sort=False):
            r = {}
            for c in FORM_COLS:
                for n in (6, 12):
                    v = s[c].tail(n)
                    r[f"{c}_r{n}"] = v.mean() if v.notna().sum() >= 2 else np.nan
            r["last_date"] = s.date.max()
            last[(lg, team)] = r
        recs = []
        for i, f in fixtures.iterrows():
            rec = {"idx": i}
            for side, team in (("h", f.home), ("a", f.away)):
                r = last.get((f.lg, team), {})
                for k, v in r.items():
                    if k != "last_date":
                        rec[f"{side}_{k}"] = v
                ko = pd.Timestamp(f.kickoff).tz_convert(None) if pd.Timestamp(f.kickoff).tzinfo else pd.Timestamp(f.kickoff)
                rec[f"{side}_rest"] = min(21, (ko.normalize() - r["last_date"]).days) if "last_date" in r else np.nan
                ko_d = np.datetime64(ko.normalize())
                rs, g14 = _rest_g14(np.array([f.lg]), np.array([team]), np.array([ko_d]), allx, np.array([rec[f"{side}_rest"]], float))
                rec[f"{side}_rest"], rec[f"{side}_g14"] = float(rs[0]), float(g14[0])
            recs.append(rec)
        fx = pd.DataFrame(recs).set_index("idx")
    return past, fx


# ------------------------------------------------------------------ ML layer
LG_CODE = {"E0": 0, "D1": 1, "I1": 2, "F1": 3, "SP1": 4}
COMP = ["mr", "xg", "dc"]


def _team_view(df: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game: the team attacking (home row, away row). Needs h_/a_ prefixed form,
    components *_lh / *_la, elo_diff, pi_gd, gamesH/A, lg."""
    rows = []
    for side, opp, sgn in (("h", "a", 1), ("a", "h", -1)):
        r = pd.DataFrame(index=df.index)
        r["is_home"] = 1 if side == "h" else 0
        for c in COMP:
            r[f"{c}_own"] = df[f"{c}_l{side}"]; r[f"{c}_opp"] = df[f"{c}_l{opp}"]
            r[f"{c}_tot"] = df[f"{c}_lh"] + df[f"{c}_la"]
        r["elo"] = sgn * df["elo_diff"]; r["pi"] = sgn * df["pi_gd"]
        r["games_own"] = df["gamesH" if side == "h" else "gamesA"]; r["games_opp"] = df["gamesA" if side == "h" else "gamesH"]
        for c in FORM_COLS:
            for n in (6, 12):
                r[f"own_{c}{n}"] = df.get(f"{side}_{c}_r{n}"); r[f"opp_{c}{n}"] = df.get(f"{opp}_{c}_r{n}")
        r["rest_own"] = df.get(f"{side}_rest"); r["rest_opp"] = df.get(f"{opp}_rest")
        r["g14_own"] = df.get(f"{side}_g14"); r["g14_opp"] = df.get(f"{opp}_g14")
        r["lg"] = df["lg"].map(LG_CODE).astype(float)
        r["month"] = pd.to_datetime(df["date"]).dt.month.astype(float) if "date" in df else np.nan
        r["side"] = side
        rows.append(r)
    return pd.concat(rows)


def training_table(hist: pd.DataFrame) -> pd.DataFrame:
    comp = walk_components(hist)
    ep, _ = elo_pi(hist)
    fm, _ = form(hist)
    fh = fm[fm.venue == 1].drop(columns="venue").set_index("mid").add_prefix("h_")
    fa = fm[fm.venue == 0].drop(columns="venue").set_index("mid").add_prefix("a_")
    d = hist.merge(comp, on="mid").merge(ep, on="mid").set_index("mid").join(fh).join(fa).reset_index()
    return d


FEATS = None


def _feature_cols(tv: pd.DataFrame):
    return [c for c in tv.columns if c not in ("side", "y")]


def _poisson_ab(lm, y, iters=30):
    """Poisson regression y ~ exp(a + b*log(mu)) (IRLS). b < 1 = predictions too spread out."""
    a, b = 0.0, 1.0
    X = np.c_[np.ones_like(lm), lm]
    for _ in range(iters):
        eta = a + b * lm
        m = np.exp(eta)
        z = eta + (y - m) / m
        XtW = X.T * m
        a, b = np.linalg.solve(XtW @ X, XtW @ z)
    return float(a), float(b)


EDGES = [(0, 2.3), (2.3, 2.6), (2.6, 2.9), (2.9, 3.2), (3.2, 99)]
PRIOR = 40   # games of shrinkage toward no correction in each range


def range_adjust(lh, la, gc: dict | None):
    """Apply the per-range goals factor fitted at training (both teams scaled, so the match total moves)."""
    if not gc or not gc.get("range_use"):
        return lh, la
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    t = lh + la
    f = np.ones_like(t)
    for (lo, hi), fv in zip(gc["range_edges"], gc["range_factors"]):
        f = np.where((t >= lo) & (t < hi), fv, f)
    return lh * f, la * f


def goal_calibration(mu, y, dates, mids, sides, dev, rho=-0.06) -> dict:
    """Checks the holdout for goal bias and fits a correction (log mu' = a + b log mu). The correction is used only if
    it improves Poisson deviance out of sample: fit on the first half of the holdout, test on the second, and back."""
    mu, y = np.asarray(mu, float), np.asarray(y, float)
    lm = np.log(np.clip(mu, 1e-6, None))
    order = np.argsort(np.asarray(dates))
    h = len(order) // 2
    gain = 0.0
    for fi, te in ((order[:h], order[h:]), (order[h:], order[:h])):
        a_, b_ = _poisson_ab(lm[fi], y[fi])
        gain += dev(y[te], mu[te]) - dev(y[te], np.exp(a_ + b_ * lm[te]))
    a, b = _poisson_ab(lm, y)
    # match level: predicted total goals and over 2.5 vs what happened, by how many goals the model expected
    pv = pd.DataFrame({"mid": mids, "side": sides, "mu": mu, "y": y}).pivot_table(index="mid", columns="side", values=["mu", "y"], aggfunc="first").dropna()
    lh, la = pv[("mu", "h")].values, pv[("mu", "a")].values
    tot_p, tot_y = lh + la, pv[("y", "h")].values + pv[("y", "a")].values
    from ..core import over_wl, score_mat
    po = over_wl(score_mat(lh, la, rho), np.full(len(lh), 2.5))[0]
    buckets = []
    for lo, hi in ((0, 2.3), (2.3, 2.6), (2.6, 2.9), (2.9, 3.2), (3.2, 99)):
        m = (tot_p >= lo) & (tot_p < hi)
        if m.sum() >= 30:
            buckets.append({"range": f"{lo:g}-{hi:g}" if hi < 99 else f"{lo:g}+", "games": int(m.sum()), "pred_goals": round(float(tot_p[m].mean()), 3),
                            "actual_goals": round(float(tot_y[m].mean()), 3), "pred_over25": round(float(po[m].mean()), 3),
                            "actual_over25": round(float((tot_y[m] > 2.5).mean()), 3)})
    # range correction: one goals factor per expected-total range, shrunk toward 1, tested out of sample the same way
    yh, ya = pv[("y", "h")].values, pv[("y", "a")].values
    def fit_f(idx):
        out = []
        for lo, hi in EDGES:
            m = idx & (tot_p >= lo) & (tot_p < hi)
            k = PRIOR
            out.append(float((tot_y[m].sum() + k * 2.7) / (tot_p[m].sum() + k * 2.7)) if m.any() else 1.0)
        return out
    def apply_f(fs, lhx, lax):
        t = lhx + lax
        f_ = np.ones_like(t)
        for (lo, hi), fv in zip(EDGES, fs):
            f_ = np.where((t >= lo) & (t < hi), fv, f_)
        return lhx * f_, lax * f_
    pdates = pd.Series(dict(zip(mids, dates))).reindex(pv.index).values
    o2 = np.argsort(pdates)
    half = np.zeros(len(pv), bool); half[o2[: len(o2) // 2]] = True
    rgain = 0.0
    for fit_m in (half, ~half):
        fs = fit_f(fit_m)
        te = ~fit_m
        nh, na = apply_f(fs, lh[te], la[te])
        rgain += dev(np.r_[yh[te], ya[te]], np.r_[lh[te], la[te]]) - dev(np.r_[yh[te], ya[te]], np.r_[nh, na])
    factors = fit_f(np.ones(len(pv), bool))
    # use whichever correction helps more out of sample (or neither)
    use_lin = gain > 0 and gain >= rgain
    use_rng = rgain > 0 and rgain > gain
    return {"a": a, "b": b, "cv_gain": float(gain / 2), "use": bool(use_lin), "games": int(len(pv)),
            "range_factors": factors, "range_edges": EDGES, "range_cv_gain": float(rgain / 2), "range_use": bool(use_rng),
            "pred_goals": round(float(tot_p.mean()), 3), "actual_goals": round(float(tot_y.mean()), 3),
            "pred_over25": round(float(po.mean()), 3), "actual_over25": round(float((tot_y > 2.5).mean()), 3), "buckets": buckets}


def fit_rho(lh, la, hg, ag, grid=np.round(np.arange(-0.25, 0.1001, 0.005), 3)) -> tuple[float, dict]:
    """Maximum-likelihood Dixon-Coles rho for given expected goals and actual scores. The DC factor keeps each
    game's probabilities summing to one, so only the low-score correction term depends on rho."""
    lh, la, hg, ag = (np.asarray(v, float) for v in (lh, la, hg, ag))
    def ll(r):
        t = np.ones_like(lh)
        t = np.where((hg == 0) & (ag == 0), 1 - lh * la * r, t)
        t = np.where((hg == 0) & (ag == 1), 1 + lh * r, t)
        t = np.where((hg == 1) & (ag == 0), 1 + la * r, t)
        t = np.where((hg == 1) & (ag == 1), 1 - r, t)
        return float(np.sum(np.log(np.clip(t, 1e-9, None))))
    vals = [ll(r) for r in grid]
    rho = float(grid[int(np.argmax(vals))])
    from ..core import score_mat
    def draw_p(r):
        M = score_mat(lh, la, r); k = int(round(M.shape[1] ** 0.5))
        return float(M[:, [i * k + i for i in range(k)]].sum(1).mean())
    return rho, {"rho_fit": rho, "rho_games": int(len(lh)), "draw_actual": float(np.mean(hg == ag)),
                 "draw_pred_fit": draw_p(rho), "draw_pred_default": draw_p(-0.08), "rho_ll_gain": vals[int(np.argmax(vals))] - ll(-0.08)}


def train(hist: pd.DataFrame, out_dir: Path = ARTIFACTS) -> dict:
    import lightgbm as lgb
    d = training_table(hist).sort_values("date").reset_index(drop=True)
    tv = _team_view(d)
    tv["y"] = np.r_[d.hg.values, d.ag.values].astype(float)
    tv["date"] = np.r_[d.date.values, d.date.values]
    tv = tv.dropna(subset=["mr_own"]).sort_values("date")
    feats = [c for c in tv.columns if c not in ("side", "y", "date")]
    cut = tv.date.quantile(0.88)
    tr, va = tv[tv.date < cut], tv[tv.date >= cut]
    # boosting starts from the market-ratings projection (init_score) and learns corrections from the
    # other views and form; this beat a from-scratch model and a linear stack on the holdout
    params = dict(objective="poisson", learning_rate=0.01, num_leaves=7, min_data_in_leaf=600, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, verbose=-1, seed=7)
    base = lambda z: np.log(z.mr_own.values)
    b = lgb.train(params, lgb.Dataset(tr[feats], tr.y, init_score=base(tr)), 4000,
                  valid_sets=[lgb.Dataset(va[feats], va.y, init_score=base(va))],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    best = b.best_iteration or 300
    # holdout report: Poisson deviance of each view on goals
    def dev(y, mu):
        mu = np.clip(mu, 1e-6, None)
        return float(2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu)))
    rep = {"rows_train": int(len(tr)), "rows_valid": int(len(va)), "best_iter": int(best),
           "valid_from": str(pd.Timestamp(cut).date()),
           "dev_ml": dev(va.y.values, np.exp(b.predict(va[feats], num_iteration=best, raw_score=True) + base(va)))}
    for c in COMP:
        m = va[f"{c}_own"].notna()
        rep[f"dev_{c}"] = dev(va.y.values[m], va[f"{c}_own"].values[m])
    # market (closing implied goals) as the yardstick
    vd = d[d.date >= cut]
    mk = np.r_[vd.close_lh.values, vd.close_la.values]; yy = np.r_[vd.hg.values, vd.ag.values].astype(float)
    ok = np.isfinite(mk)
    rep["dev_market_close"] = dev(yy[ok], mk[ok])
    mo = np.r_[vd.open_lh.values, vd.open_la.values]; ok2 = np.isfinite(mo)
    rep["dev_market_open"] = dev(yy[ok2], mo[ok2])
    # Fatigue test: how much worse the holdout gets when rest / games-in-14-days are shuffled across rows
    # (permutation importance). Near zero = the model gets nothing from fatigue beyond what it already knows.
    try:
        fat = [c for c in ("rest_own", "rest_opp", "g14_own", "g14_opp") if c in feats]
        if fat:
            rng = np.random.default_rng(7)
            vp = va[feats].copy()
            base_dev = rep["dev_ml"]
            perm = []
            for _ in range(3):
                for c in fat:
                    vp[c] = rng.permutation(va[c].values)
                perm.append(dev(va.y.values, np.exp(b.predict(vp, num_iteration=best, raw_score=True) + base(va))) - base_dev)
                vp = va[feats].copy()
            gain = dict(zip(feats, b.feature_importance("gain", iteration=best)))
            tot = sum(gain.values()) or 1.0
            g14 = va.get("g14_own")
            euro = (g14 >= 4) if g14 is not None else None
            mu_all = np.exp(b.predict(va[feats], num_iteration=best, raw_score=True) + base(va))
            vp2 = va[feats].copy()
            if euro is not None and euro.any():   # same rows with "fresh legs" (7 days' rest, 2 games in 14): how much would goals change?
                vp2.loc[euro.values, [c for c in ("rest_own",) if c in feats]] = 7
                vp2.loc[euro.values, [c for c in ("g14_own",) if c in feats]] = 2
                mu_fresh = np.exp(b.predict(vp2, num_iteration=best, raw_score=True) + base(va))
                fresh_eff = float(np.mean(mu_all[euro.values] / mu_fresh[euro.values]) - 1)
            else:
                fresh_eff = None
            rep["fatigue"] = {"dev_worse_when_shuffled": float(np.mean(perm)), "gain_share": float(sum(gain.get(c, 0) for c in fat) / tot),
                              "busy_rows": int(euro.sum()) if euro is not None else 0, "busy_goal_effect": fresh_eff,
                              "g14_coverage": float(va["g14_own"].notna().mean()) if "g14_own" in va else 0.0}
    except Exception as e:   # a report only; never block training
        rep["fatigue_error"] = str(e)[:200]
    # Dixon-Coles rho fitted on the holdout: how much to correct 0-0 / 1-0 / 0-1 / 1-1 given the model's own goals
    mu_va = np.exp(b.predict(va[feats], num_iteration=best, raw_score=True) + base(va))
    # ---- goals calibration: is the model too high (or low) on goals, overall or in high/low-scoring games?
    try:
        rep["goal_calib"] = goal_calibration(mu_va, va.y.values, va.date.values, va.index.values, va.side.values, dev)
        vm = d[d.date >= cut]
        okm = np.isfinite(vm.close_lh.values) & np.isfinite(vm.close_la.values)
        if okm.sum() >= 300:
            from ..core import over_wl, score_mat
            mt = (vm.close_lh + vm.close_la).values[okm]; yt = (vm.hg + vm.ag).values[okm].astype(float)
            pom = over_wl(score_mat(vm.close_lh.values[okm], vm.close_la.values[okm], -0.06), np.full(okm.sum(), 2.5))[0]
            mb = []
            for lo, hi in EDGES:
                m = (mt >= lo) & (mt < hi)
                if m.sum() >= 30:
                    mb.append({"range": f"{lo:g}-{hi:g}" if hi < 99 else f"{lo:g}+", "games": int(m.sum()), "pred_goals": round(float(mt[m].mean()), 3),
                               "actual_goals": round(float(yt[m].mean()), 3), "pred_over25": round(float(pom[m].mean()), 3), "actual_over25": round(float((yt[m] > 2.5).mean()), 3)})
            rep["goal_calib"]["market_buckets"] = mb
    except Exception as e:
        rep["goal_calib_error"] = str(e)[:200]
    if rep.get("goal_calib", {}).get("use"):
        gc = rep["goal_calib"]
        mu_va = np.exp(gc["a"] + gc["b"] * np.log(mu_va))   # rho is then fitted on calibrated goals
    elif rep.get("goal_calib", {}).get("range_use"):
        gc = rep["goal_calib"]
        pvx = pd.DataFrame({"mid": va.index, "side": va.side.values, "mu": mu_va})
        tot = pvx.groupby("mid").mu.transform("sum").values
        fct = np.ones_like(tot)
        for (lo, hi), fv in zip(gc["range_edges"], gc["range_factors"]):
            fct = np.where((tot >= lo) & (tot < hi), fv, fct)
        mu_va = mu_va * fct
    pv = pd.DataFrame({"mid": va.index, "side": va.side.values, "mu": mu_va, "y": va.y.values})
    pv = pv.pivot_table(index="mid", columns="side", values=["mu", "y"], aggfunc="first").dropna()
    if len(pv) >= 300:
        rho, info = fit_rho(pv[("mu", "h")].values, pv[("mu", "a")].values, pv[("y", "h")].values, pv[("y", "a")].values)
        rep.update(info)
    else:
        rho = None
    # final model on everything
    full = lgb.train(params, lgb.Dataset(tv[feats], tv.y, init_score=base(tv)), int(best * 1.1))
    out_dir.mkdir(parents=True, exist_ok=True)
    full.save_model(str(out_dir / "goals_lgb.txt"))
    imp = dict(zip(feats, full.feature_importance("gain").round(1).tolist()))
    meta = {"trained": pd.Timestamp.utcnow().isoformat(), "features": feats, "report": rep, "rho": rho,
            "goal_calib": {k: rep["goal_calib"][k] for k in ("a", "b", "use", "range_factors", "range_edges", "range_use")} if rep.get("goal_calib") else None,
            "importance": dict(sorted(imp.items(), key=lambda kv: -kv[1])[:25])}
    (out_dir / "goals_lgb.json").write_text(json.dumps(meta, indent=1))
    return meta


def load_ml(out_dir: Path = ARTIFACTS):
    try:
        import lightgbm as lgb
        meta = json.loads((out_dir / "goals_lgb.json").read_text())
        return lgb.Booster(model_file=str(out_dir / "goals_lgb.txt")), meta
    except Exception:
        return None, None


def project(hist: pd.DataFrame, fixtures: pd.DataFrame, now: pd.Timestamp, booster=None, meta=None) -> pd.DataFrame:
    """Expected goals for upcoming fixtures. fixtures: lg, home, away, kickoff (index kept)."""
    fx = fixtures.copy()
    comp = components_now(hist, fx, now)
    fx = fx.join(comp)
    _, ep = elo_pi(hist, fx)
    fx = fx.join(ep)
    _, fm = form(hist, fx)
    fx = fx.join(fm)
    fx["date"] = pd.to_datetime(fx.kickoff).dt.tz_convert(None)
    for c in COMP:
        for s in ("lh", "la"):
            if f"{c}_{s}" not in fx:
                fx[f"{c}_{s}"] = np.nan
    # fallback blend of the components (log-average of what exists)
    logs_h = np.log(fx[[f"{c}_lh" for c in COMP]].astype(float))
    logs_a = np.log(fx[[f"{c}_la" for c in COMP]].astype(float))
    fx["blend_lh"] = np.exp(logs_h.mean(1)); fx["blend_la"] = np.exp(logs_a.mean(1))
    fx["ml_lh"] = np.nan; fx["ml_la"] = np.nan
    if booster is not None and meta is not None:
        tv = _team_view(fx)
        X = tv.reindex(columns=meta["features"]).astype(float)
        pred = np.exp(booster.predict(X, raw_score=True) + np.log(X["mr_own"].values))
        gc = meta.get("goal_calib") or {}
        if gc.get("use"):   # fitted at training: corrects any lean too high / too low on goals
            pred = np.exp(gc["a"] + gc["b"] * np.log(pred))
        n = len(fx)
        lh_, la_ = range_adjust(pred[:n], pred[n:], gc)
        fx["ml_lh"] = lh_; fx["ml_la"] = la_
    use_ml = fx.ml_lh.notna() & fx.mr_lh.notna()
    fx["lh"] = np.where(use_ml, fx.ml_lh, fx.blend_lh)
    fx["la"] = np.where(use_ml, fx.ml_la, fx.blend_la)
    fx["model_src"] = np.where(use_ml, "ML", "components")
    return fx
