"""One run of the live pipeline (GitHub Actions calls this every 20 minutes).

    python -m socmod.live.run            # normal run: grade, odds (if due), project, write the Sheet
    python -m socmod.live.run --train    # retrain the ML layer first (also automatic once a week)
    python -m socmod.live.run --dry      # no Sheet: writes the tables to data/cache/dry/*.csv

Order: settings -> history (+xG) -> fixtures -> odds (only if due) -> projections -> calls/bets ->
logs -> grading -> results tabs -> status lines on the Settings tab.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import logging
import time
import traceback

import numpy as np
import pandas as pd

from ..core import home_ah_wl, over_wl, probs1x2, score_mat, share
from . import model as M
from . import picks as PK
from . import report as R
from .config import ARTIFACTS, BY_FD, CACHE, LEAGUES, ROOT, TZ, Settings, tab
from .markets import summarize
from .names import UNMATCHED, canon
from .sources import espn, football_data as fd, injuries as INJ, understat
from .sources.http import scrub
from .sources.odds_api import OddsApi
from .sources.sgo import SGO

log = logging.getLogger("socmod.live")

PROJ_HDR = ["game_id", "lg", "kickoff_et", "kickoff_iso", "home", "away", "model_lh", "model_la", "pH", "pD", "pA", "tier",
            "winner_call", "winner_short", "win_idx", "win_p", "score", "ah_line", "ah_side", "ah_p", "ah_call", "tot_line", "tot_side",
            "tot_p", "tot_call", "fair_ah", "fair_tot", "mk_pH", "mk_pD", "mk_pA", "mk_lh", "mk_la", "sharp", "model_src",
            "logged_at", "status", "hg", "ag", "result", "winner_ok", "ah_result", "tot_result", "model_ll", "market_ll",
            "cl_pH", "cl_pD", "cl_pA", "cl_lh", "cl_la"]
PICK_HDR = ["logged_at", "game_id", "lg", "kickoff_et", "kickoff_iso", "home", "away", "market", "outcome", "point", "pick", "book",
            "am", "price", "p_model", "p_blend", "p_market", "ev", "score", "label", "status", "hg", "ag", "result", "units", "p_close", "clv"]
VAL_HDR = ["logged_at", "key", "game_id", "lg", "kickoff_et", "kickoff_iso", "home", "away", "market", "pick", "subj", "stat", "side",
           "line", "p", "fair", "proj", "book", "book_am", "status", "actual", "result"]
ODDS_HDR = ["event_id", "lg", "kickoff", "home_src", "away_src", "book", "market", "outcome", "point", "price", "pulled_at", "kind"]


def et(ts) -> str:
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert(TZ).strftime("%a %-m/%-d %-I:%M %p")


def now_et():
    return pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %-I:%M %p ET")


# ------------------------------------------------------------------ data
def load_history(S: Settings, status: dict, train=False) -> pd.DataFrame:
    n = 11 if train else max(3, S.history_seasons)
    probs = fd.refresh(LEAGUES, n_seasons=n, seed_dir=ROOT / "data" / "raw")
    if probs:
        status["football-data"] = "; ".join(probs[:4])
    m = fd.load(LEAGUES, n_seasons=n)
    starts = sorted({fd.current_season_start() - i for i in range(n)})
    us, uprobs = understat.fetch(LEAGUES, starts)
    m = understat.merge(m, us)
    share_us = float((m[m.season >= starts[-1]].xg_src == 1).mean()) if len(m) else 0
    coef = "; ".join(f"{k} {a:.2f}/{b:.3f}" for k, (a, b) in sorted(understat.SHOT_COEF.items()))
    status["xG source"] = (f"Understat ({share_us:.0%} of this season's games)" if share_us > 0.5
                           else f"shot-based xG ({coef.split(';')[0].split(' ', 1)[-1] if coef else '0.30/0.035'} per shot on target / other shot) · "
                                f"Understat: {uprobs[0] if uprobs else 'no match'}")
    return M.prepare(m, S.rho)


def fixtures(S: Settings, hist: pd.DataFrame, now: pd.Timestamp, status: dict):
    ev, probs = espn.events([l for l in S.leagues], (now - pd.Timedelta(days=4)).date(), (now + pd.Timedelta(days=S.days_ahead + 1)).date())
    if probs:
        status["ESPN"] = "; ".join(probs[:3])
    known = {lg: sorted(set(g.home) | set(g.away)) for lg, g in hist.groupby("lg")}
    if len(ev):
        ev["home"] = [canon(n, known.get(lg)) for n, lg in zip(ev.home_src, ev.lg)]
        ev["away"] = [canon(n, known.get(lg)) for n, lg in zip(ev.away_src, ev.lg)]
        ev["lg_code"] = ev.lg.map(lambda x: BY_FD[x].code)
        ev["date_et"] = ev.kickoff.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")
        ev["game_id"] = ev.lg_code + "|" + ev.date_et + "|" + ev.home + "|" + ev.away
    return ev, known


# ------------------------------------------------------------------ injuries (shared with the Apps Script model)
def shared_injuries(book, known):
    """Reads the Apps Script "Injuries" tab so both models use the same absences and the same effect sizes
    (fair comparison, one injuries tab). None when the tab is missing or empty -> the Python feeds are used."""
    try:
        if "Injuries" not in book._ws:
            return None
        vals = book._ws["Injuries"].get_values()
    except Exception as e:
        log.warning("Injuries tab unreadable: %s", e)
        return None
    hi = next((i for i, r in enumerate(vals[:10]) if r and r[0] == "League" and "Own goals effect" in r), None)
    if hi is None:
        return None
    hdr = vals[hi]; ix = {h: k for k, h in enumerate(hdr)}
    code2fd = {l.code: l.fd for l in LEAGUES}
    num = lambda x: float(str(x).replace("+", "")) if str(x).strip() not in ("", "-") else 0.0
    rows = []
    for r in vals[hi + 1:]:
        if len(r) <= ix["Opponent goals effect"] or r[0] not in code2fd:
            continue
        lg = code2fd[r[0]]
        try:
            att, de = num(r[ix["Own goals effect"]]), num(r[ix["Opponent goals effect"]])
        except ValueError:
            continue
        rows.append(dict(lg=lg, team=canon(r[ix["Team"]], known.get(lg)), player=r[ix["Player"]], pos=r[ix["Pos"]], status=r[ix["Status"]],
                         chance=r[ix["Chance to play"]], news=r[ix["News"]], att=att, defn=de, source="Injuries tab"))
    return pd.DataFrame(rows) if rows else None


# ------------------------------------------------------------------ odds
def odds_step(book, S: Settings, fx: pd.DataFrame, now: pd.Timestamp, status: dict, force=False) -> pd.DataFrame:
    store = book.read_table(tab("_Odds")) if book else _dry_read("odds")
    if len(store):
        store["kickoff"] = pd.to_datetime(store.kickoff, utc=True)
        store["pulled_at"] = pd.to_datetime(store.pulled_at, utc=True)
        for c in ("point", "price"):
            store[c] = pd.to_numeric(store[c], errors="coerce")
        store = store[store.kickoff > now - pd.Timedelta(days=3)]
    state = _state(book)
    if not S.odds_api_key and not S.sgo_key:
        status["Odds"] = "no odds key (Settings: PY: SportsGameOdds key, or The Odds API key)"
        return store
    api = OddsApi(S.odds_api_key, S.odds_regions) if S.odds_api_key else None
    sgo = SGO(S.sgo_key) if S.sgo_key else None
    books = [b.strip() for b in S.my_books.split(",") if b.strip()]
    new, used = [], collections.Counter()
    for lg in S.leagues:
        up = fx[(fx.lg == lg.fd)] if len(fx) else fx
        if not len(up):
            continue
        mins = (up.kickoff.min() - now).total_seconds() / 60
        last = pd.Timestamp(state.get(f"pull_{lg.code}", "2000-01-01T00:00:00Z"))
        age = (now - last).total_seconds() / 60
        due = force or (mins <= 48 * 60 and (age >= 120 or (mins <= 180 and age >= 18)))
        if not due:
            continue
        d = pd.DataFrame()
        if sgo is not None:   # one call per league: every market incl. team totals and corners
            try:
                d = sgo.league_odds(lg.fd, books, now - pd.Timedelta(hours=1), now + pd.Timedelta(days=S.days_ahead + 1))
            except Exception as e:
                sgo.problems.append(f"{lg.code}: {str(e)[:80]}")
            if len(d):
                used["SportsGameOdds"] += 1
        has_sharp = len(d) and ((d.book == "pinnacle") & (d.market == "h2h")).any()
        if not has_sharp and api is not None:   # backup: The Odds API when SGO has no Pinnacle 1X2
            d2 = api.league_odds(lg.fd, lg.odds_api, books)
            if len(d2):
                d = pd.concat([d, d2], ignore_index=True) if len(d) else d2
                used["The Odds API"] += 1
                if S.odds_props:
                    for eid, g in d2.groupby("event_id"):
                        ko = g.kickoff.iloc[0]
                        m2 = (ko - now).total_seconds() / 60
                        lt = pd.Timestamp(state.get(f"tt_{eid}", "2000-01-01T00:00:00Z"))
                        if 0 < m2 <= 30 * 60 and ((now - lt).total_seconds() / 60 >= 180 or (m2 <= 120 and (now - lt).total_seconds() / 60 >= 18)):
                            t = api.event_team_totals(lg.fd, lg.odds_api, eid, books)
                            if len(t):
                                new.append(t)
                            state[f"tt_{eid}"] = now.isoformat()
        if len(d):
            new.append(d)
            state[f"pull_{lg.code}"] = now.isoformat()
    if new:
        nd = pd.concat(new, ignore_index=True)
        nd["kickoff"] = pd.to_datetime(nd.kickoff, utc=True)
        nd["pulled_at"] = pd.to_datetime(nd.pulled_at, utc=True)
        key = ["event_id", "book", "market", "outcome", "point"]
        old_open = store[store.kind == "open"] if len(store) else pd.DataFrame(columns=ODDS_HDR)
        seen = set(map(tuple, old_open[key].astype(str).values)) if len(old_open) else set()
        opens = nd[[tuple(r) not in seen for r in nd[key].astype(str).values]].assign(kind="open")
        # latest: replace rows of the same (event, book, market)
        latest_old = store[store.kind == "latest"] if len(store) else pd.DataFrame(columns=ODDS_HDR)
        repl = set(map(tuple, nd[["event_id", "book", "market"]].astype(str).values))
        keep = latest_old[[tuple(r) not in repl for r in latest_old[["event_id", "book", "market"]].astype(str).values]] if len(latest_old) else latest_old
        store = pd.concat([x for x in (old_open, opens, keep, nd.assign(kind="latest")) if len(x)], ignore_index=True)
        store["kickoff"] = pd.to_datetime(store.kickoff, utc=True)
        store["pulled_at"] = pd.to_datetime(store.pulled_at, utc=True)
        for c in ("point", "price"):
            store[c] = pd.to_numeric(store[c], errors="coerce")
    parts = [f"{k} x{v}" for k, v in used.items()] or ["no pull due"]
    if api is not None and api.remaining is not None:
        parts.append(f"Odds API credits left {api.remaining}")
        state["odds_remaining"] = api.remaining
    probs = (sgo.problems if sgo else []) + (api.problems if api else [])
    if probs:
        parts.append("problem: " + probs[0])
    status["Odds"] = " · ".join(parts)
    if sgo is not None and sgo.seen:
        status["SGO markets"] = ", ".join(f"{k} {v}" for k, v in sgo.seen.most_common(8))
    _save_state(book, state)
    if book:
        book.write_table(tab("_Odds"), store[ODDS_HDR] if len(store) else pd.DataFrame(columns=ODDS_HDR))
    else:
        _dry_write("odds", store)
    return store


def match_odds(fx: pd.DataFrame, store: pd.DataFrame, known) -> dict:
    """game index -> latest odds rows of the matching Odds API event."""
    out = {}
    if not len(store) or not len(fx):
        return out
    lat = store[store.kind == "latest"].copy()
    lat["home"] = [canon(n, known.get(lg)) for n, lg in zip(lat.home_src, lat.lg)]
    lat["away"] = [canon(n, known.get(lg)) for n, lg in zip(lat.away_src, lat.lg)]
    for i, f in fx.iterrows():
        c = lat[(lat.lg == f.lg) & (lat.home == f.home) & (lat.away == f.away) & ((lat.kickoff - f.kickoff).abs() < pd.Timedelta(hours=30))]
        if len(c):
            out[i] = c
    return out


# ------------------------------------------------------------------ state
_STATE = None


def _state(book):
    global _STATE
    if _STATE is None:
        df = book.read_table(tab("_State")) if book else _dry_read("state")
        _STATE = dict(zip(df.key, df.value)) if len(df) else {}
    return _STATE


def _save_state(book, st):
    df = pd.DataFrame({"key": list(st.keys()), "value": [str(v) for v in st.values()]})
    if book:
        book.write_table(tab("_State"), df)
    else:
        _dry_write("state", df)


def _dry_read(name):
    f = CACHE / "dry" / f"{name}.csv"
    return pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else pd.DataFrame()


def _dry_write(name, df):
    (CACHE / "dry").mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE / "dry" / f"{name}.csv", index=False)


# ------------------------------------------------------------------ logs
def _read_log(book, name, hdr):
    df = book.read_table(tab(name)) if book else _dry_read(name.strip("_").replace(" ", "_"))
    if not len(df):
        return pd.DataFrame(columns=hdr)
    df = df.astype(object).where(df.notna(), "")
    for c in hdr:
        if c not in df:
            df[c] = ""
    return df[hdr]


def _write_log(book, name, df):
    if book:
        book.write_table(tab(name), df)
    else:
        _dry_write(name.strip("_").replace(" ", "_"), df)


def upsert(log_df: pd.DataFrame, rows: list[dict], key, now: pd.Timestamp, hdr, freeze_after_kickoff=True) -> pd.DataFrame:
    """Insert new rows; update OPEN rows until kickoff; never touch graded rows."""
    if not rows:
        return log_df
    idx = {k: i for i, k in enumerate(log_df[key].astype(str))} if len(log_df) else {}
    recs = log_df.to_dict("records")
    for r in rows:
        k = str(r[key])
        if k in idx:
            old = recs[idx[k]]
            if old.get("status") not in ("OPEN", "", None):
                continue
            if freeze_after_kickoff and pd.Timestamp(old["kickoff_iso"]) <= now:
                continue
            r = {**old, **r, "logged_at": old.get("logged_at") or r.get("logged_at")}
            recs[idx[k]] = r
        else:
            idx[k] = len(recs)
            recs.append(r)
    return pd.DataFrame(recs).reindex(columns=hdr).astype(object).where(lambda d: d.notna(), "")


# ------------------------------------------------------------------ grading
def line_result(m):
    f = round(m * 4) / 4
    frac = abs(f * 2 - round(f * 2)) > 0.01
    one = lambda x: 1 if x > 0.01 else -1 if x < -0.01 else 0
    s = one(f - 0.25) + one(f + 0.25) if frac else 2 * one(f)
    return {2: "WIN", 1: "HALF WIN", 0: "PUSH", -1: "HALF LOSS", -2: "LOSS"}[s]


def finals_lookup(hist: pd.DataFrame, ev: pd.DataFrame):
    """(lg_code, home, away, date_et) -> dict(hg, ag, hc, ac, src)."""
    F = {}
    if len(ev):
        for r in ev[ev.completed].itertuples():
            F[(r.lg_code, r.home, r.away, r.date_et)] = dict(hg=r.hg, ag=r.ag, hc=r.hc, ac=r.ac, src="ESPN")
    rec = hist[hist.date >= hist.date.max() - pd.Timedelta(days=40)]
    fdm = {}
    for r in rec.itertuples():
        fdm[(BY_FD[r.lg].code, r.home, r.away)] = fdm.get((BY_FD[r.lg].code, r.home, r.away), []) + [(r.date, r)]

    def get(lg, home, away, date_et):
        d0 = pd.Timestamp(date_et)
        for (dd, r) in fdm.get((lg, home, away), []):
            if abs((dd - d0).days) <= 1:
                return dict(hg=r.hg, ag=r.ag, hc=r.hc, ac=r.ac, src="football-data")
        return F.get((lg, home, away, date_et))
    return get


def grade(proj: pd.DataFrame, pk: pd.DataFrame, val: pd.DataFrame, get, now: pd.Timestamp, rho):
    n = 0
    num = lambda x: pd.to_numeric(x, errors="coerce")
    for df, kind in ((proj, "proj"), (pk, "pick"), (val, "val")):
        for i, r in df.iterrows():
            if r["status"] != "OPEN":
                continue
            ko = pd.Timestamp(r["kickoff_iso"])
            if now < ko + pd.Timedelta(minutes=115):
                continue
            gid = r["game_id"].split("|")
            f = get(gid[0], r["home"], r["away"], gid[1])
            if f is None:
                if now - ko > pd.Timedelta(days=21):
                    df.at[i, "status"] = "VOID"
                continue
            hg, ag = int(f["hg"]), int(f["ag"])
            if kind == "proj":
                res = "H" if hg > ag else "D" if hg == ag else "A"
                df.at[i, "hg"], df.at[i, "ag"], df.at[i, "result"] = hg, ag, res
                df.at[i, "winner_ok"] = winner_ok(r, res)
                if r["ah_side"]:
                    mg = hg - ag + float(r["ah_line"])
                    df.at[i, "ah_result"] = line_result(mg if r["ah_side"] == "home" else -mg)
                if r["tot_side"]:
                    tg = hg + ag - float(r["tot_line"])
                    df.at[i, "tot_result"] = line_result(tg if r["tot_side"] == "over" else -tg)
                k = "HDA".index(res)
                pm = [num(r["pH"]), num(r["pD"]), num(r["pA"])][k]
                pmk = [num(r["mk_pH"]), num(r["mk_pD"]), num(r["mk_pA"])][k]
                df.at[i, "model_ll"] = round(-np.log(max(pm, 1e-6)), 4)
                df.at[i, "market_ll"] = round(-np.log(max(pmk, 1e-6)), 4) if np.isfinite(pmk) else ""
            elif kind == "pick":
                mk, oc, pt, price = r["market"], r["outcome"], num(r["point"]), num(r["price"])
                if mk == "ML":
                    win = (oc == "home" and hg > ag) or (oc == "away" and ag > hg)
                    res = "WIN" if win else "LOSS"
                elif mk == "Spread":
                    mg = hg - ag + pt
                    res = line_result(mg if oc == "home" else -mg)
                else:
                    tg = hg + ag - pt
                    res = line_result(tg if oc == "over" else -tg)
                units = {"WIN": price - 1, "HALF WIN": (price - 1) / 2, "PUSH": 0, "HALF LOSS": -0.5, "LOSS": -1}[res]
                df.at[i, "hg"], df.at[i, "ag"], df.at[i, "result"], df.at[i, "units"] = hg, ag, res, round(units, 3)
            else:
                if r["stat"] == "goals":
                    x = hg if r["subj"] == "home" else ag if r["subj"] == "away" else hg + ag
                else:
                    hc, ac = num(f.get("hc")), num(f.get("ac"))
                    if not (np.isfinite(hc) and np.isfinite(ac)):
                        if now - ko > pd.Timedelta(days=21):
                            df.at[i, "status"] = "VOID"
                        continue
                    x = hc if r["subj"] == "home" else ac if r["subj"] == "away" else hc + ac
                line = float(r["line"])
                df.at[i, "actual"] = int(x)
                df.at[i, "result"] = "PUSH" if x == line else ("WIN" if (x > line) == (r["side"] == "Over") else "LOSS")
            df.at[i, "status"] = "GRADED"
            n += 1
    return n


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--force-odds", action="store_true")
    ap.add_argument("--preview-layouts", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    now = pd.Timestamp.now(tz="UTC")
    status = {}
    book = None
    if not a.dry:
        from .sheets import Book
        book = Book()
        book.ensure_settings(R.SETTING_ROWS)
        S = book.settings()
    else:
        S = Settings()
    try:   # leagues, books and the odds key are edited in the xG app (Settings page)
        from . import supabase_sync as SB0
        status["App settings"] = SB0.apply_settings(S)
    except Exception as e:
        status["App settings"] = f"failed: {str(e)[:120]}"
    # ---- model (weekly retrain)
    booster, meta = M.load_ml()
    age_days = (now - pd.Timestamp(meta["trained"])).days if meta else 999
    need_train = a.train or meta is None or age_days >= 7
    hist = load_history(S, status, train=need_train)
    # cup and European games, so rest days and fixture congestion count every competition
    try:
        from .sources import espn_other
        known0 = {lg: sorted(set(g.home) | set(g.away)) for lg, g in hist.groupby("lg")}
        M.OTHER_GAMES, status["Cups and Europe"] = espn_other.load(known0, max_new=1500 if need_train else 450)
    except Exception as e:
        M.OTHER_GAMES = None
        status["Cups and Europe"] = f"failed: {str(e)[:120]}"
    if need_train:
        try:
            meta = M.train(hist)
            booster, meta = M.load_ml()
            status["ML retrained"] = now_et()
        except Exception as e:
            status["ML retrain failed"] = str(e)[:120]
            log.error(scrub(traceback.format_exc()))
    if meta and meta.get("report", {}).get("goal_calib"):
        gc = meta["report"]["goal_calib"]
        status["Goals check"] = (f"{gc['games']} holdout games: model {gc['pred_goals']:.2f} goals/game vs actual {gc['actual_goals']:.2f}; "
                                 f"over 2.5 predicted {gc['pred_over25']:.1%} vs actual {gc['actual_over25']:.1%} · correction "
                                 + (f"ON (log goals x{gc['b']:.3f} {gc['a']:+.3f})" if gc["use"] else
                                    f"by range ON (x{', x'.join(f'{v:.3f}' for v in gc['range_factors'])})" if gc.get("range_use") else "off (did not improve out of sample)")
                                 + " · by expected goals: " + "; ".join(f"{x['range']}: {x['pred_goals']:.2f} vs {x['actual_goals']:.2f}, o2.5 {x['pred_over25']:.0%} vs {x['actual_over25']:.0%} ({x['games']})" for x in gc["buckets"])
                                 + (" · Pinnacle close: " + "; ".join(f"{x['range']}: {x['pred_goals']:.2f} vs {x['actual_goals']:.2f}, o2.5 {x['pred_over25']:.0%} vs {x['actual_over25']:.0%} ({x['games']})" for x in gc.get("market_buckets", [])) if gc.get("market_buckets") else ""))
    if meta and meta.get("report", {}).get("fatigue"):
        ft = meta["report"]["fatigue"]
        eff = ft.get("busy_goal_effect")
        status["Fatigue test"] = (f"shuffling rest + games-in-14-days worsens holdout deviance by {ft['dev_worse_when_shuffled']:+.5f} · "
                                  f"{ft['gain_share']:.1%} of the model's gain"
                                  + (f" · teams with 4+ games in 14 days score {eff:+.1%} vs fresh legs ({ft['busy_rows']} rows)" if eff is not None else "")
                                  + f" · cup/Europe coverage {ft.get('g14_coverage', 0):.0%} of holdout rows")
    if meta and getattr(S, "rho_auto", False) and meta.get("rho") is not None:
        S.rho = float(meta["rho"])
        rp_ = meta["report"]
        status["Draw tuning"] = (f"rho {S.rho:+.3f} fitted on {rp_.get('rho_games', 0)} holdout games · draws: actual {rp_.get('draw_actual', 0):.1%}, "
                                 f"model {rp_.get('draw_pred_fit', 0):.1%} (was {rp_.get('draw_pred_default', 0):.1%} at -0.08)")
    if meta:
        rp = meta["report"]
        status["ML model"] = (f"trained {meta['trained'][:10]} · holdout deviance ML {rp['dev_ml']:.4f} vs market ratings "
                              f"{rp['dev_mr']:.4f} vs Pinnacle open {rp.get('dev_market_open', float('nan')):.4f} / close {rp['dev_market_close']:.4f} (lower = better)")
    # ---- fixtures
    ev, known = fixtures(S, hist, now, status)
    up = ev[(ev.state == "pre") & (ev.kickoff > now) & (ev.kickoff <= now + pd.Timedelta(days=S.days_ahead))].copy() if len(ev) else pd.DataFrame()
    up = up.sort_values("kickoff").reset_index(drop=True) if len(up) else up
    # ---- odds
    store = odds_step(book, S, up, now, status, force=a.force_odds)
    om = match_odds(up, store, known) if len(up) else {}
    # ---- projections
    rows_out = []
    if len(up):
        fxp = M.project(hist, up[["lg", "home", "away", "kickoff"]], now, booster, meta)
        # injuries
        inj = pd.DataFrame()
        shared = shared_injuries(book, known) if (book and S.injury_on) else None
        if shared is not None:
            inj = shared
            status["Injuries"] = f"shared Injuries tab (same list the Apps Script model uses): {int((inj.att.abs() > 0.004).sum() + (inj.defn > 0.004).sum())} counted absences"
        elif S.injury_on:
            try:
                fpl_df, note = INJ.fpl(known.get("E0", []))
                inj = fpl_df; status["Injuries"] = note
            except Exception as e:
                status["Injuries"] = f"FPL feed failed: {str(e)[:80]}"
            if S.api_football_key:
                af, pr = INJ.api_football(S.api_football_key, [l.fd for l in S.leagues if l.fd != "E0"], fd.current_season_start(), known)
                if len(af):
                    inj = pd.concat([inj, af], ignore_index=True)
                if pr:
                    status["Injuries"] = status.get("Injuries", "") + f" · API-Football: {pr[0]}"
        adj = INJ.team_adjustments(inj, S.injury_scale)
        day = (now.tz_convert(None).normalize() - M.EPOCH).days
        corners = PK.corner_model(hist, up, day)
        for i, f in up.iterrows():
            p = fxp.loc[i]
            ah_, dh_ = adj.get((f.lg, f.home), (0, 0)); aa_, da_ = adj.get((f.lg, f.away), (0, 0))
            lh = max(0.15, p.lh + ah_ + da_); la = max(0.15, p.la + aa_ + dh_)
            mk = summarize(om[i], S.rho, [b.strip() for b in S.my_books.split(",")]) if i in om else {}
            row = pd.Series(dict(home=f.home, away=f.away, lh=lh, la=la))
            calls = PK.game_calls(row, mk, S)
            vb = PK.value_bets(row, mk, corners.get(i), S)
            rows_out.append(dict(i=i, f=f, p=p, lh=lh, la=la, inj=(ah_ + da_, aa_ + dh_), mk=mk, calls=calls, value=vb))
    # ---- logs
    proj_log = _read_log(book, "_Projections Log", PROJ_HDR)
    pick_log = _read_log(book, "_Picks Log", PICK_HDR)
    val_log = _read_log(book, "_Value Log", VAL_HDR)
    stamp = now.tz_convert(TZ).strftime("%Y-%m-%d %H:%M")
    pr, pkr, vr = [], [], []
    for g in rows_out:
        f, c, mk = g["f"], g["calls"], g["mk"]
        base = dict(game_id=f.game_id, lg=BY_FD[f.lg].code, kickoff_et=et(f.kickoff), kickoff_iso=f.kickoff.isoformat(), home=f.home, away=f.away)
        pr.append({**base, "model_lh": round(g["lh"], 3), "model_la": round(g["la"], 3), **{k: (round(c[k], 4) if isinstance(c.get(k), float) else c.get(k, ""))
                   for k in ("pH", "pD", "pA", "tier", "winner_call", "winner_short", "win_idx", "win_p", "score", "ah_line", "ah_side", "ah_p", "ah_call",
                             "tot_line", "tot_side", "tot_p", "tot_call", "fair_ah", "fair_tot")},
                   "mk_pH": mk.get("pH", ""), "mk_pD": mk.get("pD", ""), "mk_pA": mk.get("pA", ""), "mk_lh": mk.get("mk_lh", ""), "mk_la": mk.get("mk_la", ""),
                   "sharp": mk.get("sharp", ""), "model_src": g["p"].model_src, "logged_at": stamp, "status": "OPEN"})
        for b in (c.get("side_bet"), c.get("total_bet")):
            if b and b["label"] in ("BET", "LEAN"):
                pkr.append({**base, "logged_at": stamp, "market": b["market"], "outcome": b["outcome"], "point": b["point"], "pick": b["pick"],
                            "book": b["book"], "am": b["am"], "price": round(b["price"], 3), "p_model": round(b["p_model"], 4), "p_blend": round(b["p_blend"], 4),
                            "p_market": round(b["p_market"], 4), "ev": round(b["ev"], 4), "score": b["score"], "label": b["label"], "status": "OPEN",
                            "_key": f"{f.game_id}|{'side' if b['market'] in ('ML', 'Spread') else 'total'}"})
        for v in g["value"]:
            vr.append({**base, "logged_at": stamp, "key": f"{f.game_id}|{v['market']}|{v['subj']}", "market": v["market"], "pick": v["pick"],
                       "subj": v["subj"], "stat": v["stat"], "side": v["side"], "line": v["line"], "p": round(v["p"], 4), "fair": v["fair"],
                       "proj": v["proj"], "book": v["book"], "book_am": v["book_am"], "status": "OPEN"})
    proj_log = upsert(proj_log, pr, "game_id", now, PROJ_HDR)
    # for the web app: price history rows (sharp book + your books)
    my_books = {b.strip() for b in S.my_books.split(",") if b.strip()} | {"pinnacle"}
    odds_hist, targets = [], []
    from . import target as TG
    for g in rows_out:
        f = g["f"]
        try:   # the one goals pick per game (Target card)
            t = TG.choose(float(g["lh"]), float(g["la"]), S.rho, om.get(g["i"]), my_books, S.w_model,
                          mk_lh=g["mk"].get("mk_lh"), mk_la=g["mk"].get("mk_la"))
            if t:
                targets.append(dict(game_id=f.game_id, lg=BY_FD[f.lg].code, kickoff=f.kickoff.isoformat(), home=f.home, away=f.away, **t))
        except Exception as e:
            log.warning("target %s: %s", f.game_id, e)
        if g["i"] in om:
            o = om[g["i"]]
            o = o[o.market.isin(["h2h", "spreads", "totals"]) & o.book.isin(my_books)]
            for r in o.itertuples():
                odds_hist.append(dict(game_id=f.game_id, event_id=r.event_id, lg=BY_FD[f.lg].code, kickoff=f.kickoff.isoformat(), book=r.book,
                                      market=r.market, outcome=r.outcome, point=None if pd.isna(r.point) else float(r.point),
                                      price=float(r.price), pulled_at=pd.Timestamp(r.pulled_at).isoformat()))
    # picks: log once per game and bet slot (side / total); later runs update the price until kickoff
    if len(pick_log):
        pick_log["_key"] = pick_log.game_id + "|" + np.where(pick_log.market.isin(["ML", "Spread"]), "side", "total")
    else:
        pick_log["_key"] = []
    pick_log = upsert(pick_log, pkr, "_key", now, PICK_HDR + ["_key"])
    val_log = upsert(val_log, vr, "key", now, VAL_HDR)
    # ---- grading + closing-line value
    get = finals_lookup(hist, ev if len(ev) else pd.DataFrame(columns=["completed"]))
    n_graded = grade(proj_log, pick_log, val_log, get, now, S.rho)
    _clv(pick_log, store, known, S.rho, now)
    _close_proj(proj_log, store, known, S.rho, now)
    fixed = _regrade_winners(proj_log)
    if fixed:
        status["Re-graded winner calls"] = f"{fixed} (double chance now counts the draw)"
    status["Graded this run"] = n_graded
    pick_log = pick_log.drop(columns=["_key"])
    _write_log(book, "_Projections Log", proj_log)
    _write_log(book, "_Picks Log", pick_log)
    _write_log(book, "_Value Log", val_log)
    # ---- tabs
    tabs = R.build_tabs(rows_out, proj_log, pick_log, val_log, S, now_et(), meta, status, pd.DataFrame())
    if a.preview_layouts and rows_out:
        from . import insights as INS
        FS = [INS.game_facts(hist, g) for g in rows_out]
        tabs = {"Layout A": (INS.layout_a(FS[0]), 0, "#f59e0b"), "Layout B": (INS.layout_b(FS[0]), 0, "#f59e0b"),
                "Layout C": (INS.layout_c(FS[0]), 0, "#f59e0b"), "Layout D": (INS.layout_d(FS), 1, "#f59e0b")}
    if book:
        for name, (painter, freeze, color) in tabs.items():
            book.paint(tab(name), painter, freeze, color)
        try:
            from . import compare as CMP
            cp = CMP.comparison_tab(CMP.read_apps_log(book, "_Projections Log"), CMP.read_apps_log(book, "_Picks Log"), proj_log, pick_log, now_et(), now)
            book.paint("Model Comparison", cp, 0, "#a855f7")
            status["Model Comparison"] = "updated"
        except Exception as e:
            status["Model Comparison"] = f"failed: {str(e)[:120]}"
            log.error(scrub(traceback.format_exc()))
        if rows_out:
            try:
                from . import mi as MI
                status["Match Insights"] = MI.publish(book, hist, rows_out, now, now_et(), ev)
            except Exception as e:
                status["Match Insights"] = f"failed: {str(e)[:120]}"
                log.error(scrub(traceback.format_exc()))
        status["Unmatched team names"] = ", ".join(sorted(UNMATCHED)[:8]) or "none"
        try:
            from . import supabase_sync as SB
            from . import mi as MI_
            reads = _match_reads(proj_log, MI_.LAST, rows_out)
            status["Match Read"] = f"{len(reads)} games"
            status["Supabase"] = SB.sync(proj_log, pick_log, val_log, status, len(up), time.time() - t0, MI_.LAST,
                                         odds_hist=odds_hist, rho=S.rho, reads=reads, targets=targets)
        except Exception as e:
            status["Supabase"] = f"failed: {str(e)[:160]}"
            log.error(scrub(traceback.format_exc()))
        status["Last run"] = f"{now_et()} · {len(up)} games · {time.time() - t0:.0f}s"
        book.set_outputs({k: scrub(v) for k, v in status.items()})
    else:
        for name, (painter, freeze, color) in tabs.items():
            _dry_write("tab_" + name.replace(" ", "_"), _grid(painter))
        if rows_out:
            from . import mi as MI
            day = (now.tz_convert(None).normalize() - M.EPOCH).days
            tpl, _ = MI.build_template()
            lgs = {}
            hist, _ = MI.with_recent_results(hist, ev)
            gs = [MI.game_slots(lgs.setdefault(g["f"].lg, MI.League(hist, g["f"].lg, day)), g, now_et()) for g in rows_out]
            _dry_write("mi_data", MI.data_frame(tpl, gs))
        _dry_write("status", pd.DataFrame(list(status.items()), columns=["key", "value"]))
    log.info("done in %.0fs: %s", time.time() - t0, scrub(json.dumps(status, default=str))[:600])


def _grid(p):
    if not p.cells:
        return pd.DataFrame()
    nr = max(r for r, _ in p.cells) + 1; nc = max(c for _, c in p.cells) + 1
    g = [[""] * nc for _ in range(nr)]
    for (r, c), v in p.cells.items():
        g[r][c] = v
    return pd.DataFrame(g)


def _clv(pick_log, store, known, rho, now):
    """EV of the price taken, judged by the last sharp market before kickoff (set once the game starts)."""
    if not len(pick_log) or not len(store):
        return
    for i, r in pick_log.iterrows():
        if r.get("clv") not in ("", None) or pd.isna(r.get("kickoff_iso")):
            continue
        ko = pd.Timestamp(r["kickoff_iso"])
        if now < ko:
            continue
        lg = [l for l in LEAGUES if l.code == r["lg"]][0].fd
        lat = store[(store.kind == "latest") & (store.lg == lg)]
        if not len(lat):
            continue
        h = [canon(n, known.get(lg)) for n in lat.home_src]; a = [canon(n, known.get(lg)) for n in lat.away_src]
        sel = lat[(np.array(h) == r["home"]) & (np.array(a) == r["away"])]
        sel = sel[sel.pulled_at <= ko]
        if not len(sel):
            continue
        mk = summarize(sel, rho, [])
        if not np.isfinite(mk.get("mk_lh", np.nan)):
            continue
        Mk = score_mat([mk["mk_lh"]], [mk["mk_la"]], rho)
        price, pt, oc = float(r["price"]), float(r["point"] or 0), r["outcome"]
        wl = PK._wl_side(Mk, {"ML": "h2h", "Spread": "spreads", "Total": "totals"}[r["market"]], oc, pt)
        w, l = (float(np.ravel(x)[0]) for x in wl)
        pick_log.at[i, "p_close"] = round(float(share(np.array([w]), np.array([l]))[0]), 4)
        pick_log.at[i, "clv"] = round(w * (price - 1) - l, 4)


def _match_reads(proj_log, mi_last, rows_out) -> list[dict]:
    """Written read for every game on the board (commentary from the model's own numbers)."""
    from . import read as RD
    games = (mi_last or {}).get("games", {})
    pl = proj_log.set_index("game_id") if len(proj_log) else None
    out = []
    for g in rows_out:
        f = g["f"]
        gid = f.game_id
        if gid not in games or pl is None or gid not in pl.index:
            continue
        r = pl.loc[gid]
        num = lambda c: pd.to_numeric(r.get(c), errors="coerce")
        p = dict(home=f.home, away=f.away, ph=num("pH"), pd=num("pD"), pa=num("pA"), mk_ph=num("mk_pH"), mk_pd=num("mk_pD"), mk_pa=num("mk_pA"),
                 model_lh=num("model_lh"), model_la=num("model_la"), score=str(r.get("score", "")), tier=str(r.get("tier", "")),
                 winner_call=str(r.get("winner_call", "")))
        ko = pd.Timestamp(f.kickoff)
        code = BY_FD[f.lg].code
        try:
            sh = RD.schedule(M.LAST_TEAM_DATES, M.OTHER_GAMES, f.lg, code, f.home, ko)
            sa = RD.schedule(M.LAST_TEAM_DATES, M.OTHER_GAMES, f.lg, code, f.away, ko)
            rd = RD.build(p, games[gid]["slots"], sh, sa)
            out.append(dict(game_id=gid, lg=code, kickoff=ko.isoformat(), read=rd, updated_at=pd.Timestamp.utcnow().isoformat()))
        except Exception as e:
            log.warning("match read %s: %s", gid, e)
    return out


def winner_ok(r, res: str) -> int:
    """Was the winner call right? STRONG / LEAN: the named result. No clear winner: the double chance
    ("Napoli or draw"), so a draw or that side winning both count."""
    if str(r.get("tier", "")).startswith("NO CLEAR"):
        side = "H" if f"{r['home']} or draw" in str(r.get("winner_call", "")) else "A"
        return int(res in (side, "D"))
    return int("HDA"[int(float(r["win_idx"]))] == res)


def _regrade_winners(proj_log) -> int:
    """Re-apply winner_ok to every graded game (fixes games graded before the double-chance rule)."""
    n = 0
    for i, r in proj_log.iterrows():
        if r.get("status") == "GRADED" and r.get("result") in ("H", "D", "A"):
            ok = winner_ok(r, r["result"])
            if str(r.get("winner_ok")) not in (str(ok), f"{ok}.0"):
                proj_log.at[i, "winner_ok"] = ok
                n += 1
    return n


def _close_proj(proj_log, store, known, rho, now):
    """Closing sharp market (last price before kickoff) for every projection, set once the game starts.
    Lets the app show whether the market moved toward the model's call after it was logged."""
    if not len(proj_log) or not len(store):
        return
    lat_all = store[store.kind == "latest"]
    for i, r in proj_log.iterrows():
        if r.get("cl_pH") not in ("", None) or r.get("kickoff_iso") in ("", None):
            continue
        ko = pd.Timestamp(r["kickoff_iso"])
        if now < ko:
            continue
        lgs = [l for l in LEAGUES if l.code == r["lg"]]
        if not lgs:
            continue
        lg = lgs[0].fd
        lat = lat_all[lat_all.lg == lg]
        if not len(lat):
            continue
        h = [canon(n, known.get(lg)) for n in lat.home_src]; a = [canon(n, known.get(lg)) for n in lat.away_src]
        sel = lat[(np.array(h) == r["home"]) & (np.array(a) == r["away"]) & ((lat.kickoff - ko).abs() < pd.Timedelta(hours=30))]
        sel = sel[sel.pulled_at <= ko]
        if not len(sel):
            continue
        mk = summarize(sel, rho, [])
        if not np.isfinite(mk.get("pH", np.nan)):
            continue
        for k, c in (("pH", "cl_pH"), ("pD", "cl_pD"), ("pA", "cl_pA"), ("mk_lh", "cl_lh"), ("mk_la", "cl_la")):
            v = mk.get(k, np.nan)
            proj_log.at[i, c] = round(float(v), 4) if np.isfinite(v) else ""


if __name__ == "__main__":
    import sys
    try:
        main()
    except Exception:
        print(scrub(traceback.format_exc()), file=sys.stderr)
        sys.exit(1)
