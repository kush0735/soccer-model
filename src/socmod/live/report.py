"""Sheet tabs built from the run: Quick Board, Projections, Picks, Injuries and the three results tabs
(Projections Results graded by confidence tier, Picks Results, Value Bets Results)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BY_CODE, BY_FD, TZ
from .markets import dec_to_am
from .picks import fmt_line
from .sheets import C, Painter

SETTING_ROWS = {
    "PY: weight on model vs market (bets)": (0.20, "Share of the model in the probabilities used to price bets; the rest is Pinnacle's no-vig market. 0 = market only."),
    "PY: STRONG winner at": (0.60, "Winner call is STRONG when the top result is at least this likely."),
    "PY: LEAN winner at": (0.47, "LEAN when the top result is at least this likely and clear of the next by the gap below."),
    "PY: LEAN winner gap": (0.08, "Below these the board says No clear winner and shows the double chance."),
    "PY: team totals min EV": (0.03, "Team totals listed when the model's EV at your book's price is at least this (backtest: +11% ROI at 3%). Corners are hidden: the market beats the model there."),
    "PY: Odds API team totals (Y/N)": ("Y", "Y = pull team-total prices per game (extra credits, games within 30 h)."),
    "PY: SportsGameOdds key": ("", "Paste your SportsGameOdds key here (update it here when it changes). Used first; The Odds API is the backup."),
}
TIER_STYLE = {"STRONG": (C["strongBg"], C["strong"]), "LEAN": (C["leanBg"], C["lean"]), "NO CLEAR WINNER": (C["noneBg"], C["none"])}
num = lambda x: pd.to_numeric(x, errors="coerce")


def pct(x, d=0):
    x = num(x)
    return "" if not np.isfinite(x) else f"{x * 100:.{d}f}%"


def lg_name(code):
    return BY_CODE[code].name if code in BY_CODE else code


# ------------------------------------------------------------------ Quick Board
def quick_board(rows, S, stamp, status):
    p = Painter(-1, 14)
    p.widths([200, 46, 118, 170, 104, 58, 66, 150, 62, 104, 62, 200, 54, 14])
    p.title("⚡ QUICK BOARD", f"Updated {stamp} · Winner tiers: STRONG ≥ {S.strong_win:.0%}, LEAN ≥ {S.lean_win:.0%} and {S.lean_gap:.0%} clear, otherwise No clear winner "
                            f"(double chance shown) · Spread call = projection only (half line near Pinnacle's main line; at the opening line it hit ~51% in the backtest, so it is not a bet by itself) · Total call at the half line (0.5, 1.5, 2.5 …) nearest Pinnacle's main line · Best bet = BET/LEAN at your books (score 0-10) · * = Pinnacle-only price")
    cols = [dict(h="GAME", key="game"), dict(h="LG", key="lg", align="CENTER"), dict(h="KICKOFF (ET)", key="ko"),
            dict(h="WINNER CALL", key="winner"), dict(h="CONFIDENCE", key="tier", align="CENTER"), dict(h="WIN %", key="winp", align="CENTER"),
            dict(h="PROJ SCORE", key="score", align="CENTER"), dict(h="SPREAD CALL (PROJECTION ONLY)", key="ah"), dict(h="COVER %", key="ahp", align="CENTER"),
            dict(h="TOTAL (HALF LINE)", key="tot"), dict(h="O/U %", key="totp", align="CENTER"), dict(h="BEST BET", key="best"),
            dict(h="SCORE", key="sc", align="CENTER")]
    days = {}
    for g in rows:
        days.setdefault(pd.Timestamp(g["f"].kickoff).tz_convert(TZ).strftime("%A, %b %-d").upper(), []).append(g)
    if not rows:
        p.note("No games in the next few days (or the fixture feed failed - see Settings, PY: lines).")
    for d, gs in days.items():
        p.section(d)
        trs = []
        for g in gs:
            f, c = g["f"], g["calls"]
            bb = c.get("best_bet")
            star = "*" if bb and bb["book"] == "Pinnacle" else ""
            trs.append(dict(game=f"{f.home}  vs  {f.away}", lg=BY_FD[f.lg].code, ko=_ko(f.kickoff),
                            winner=c["winner_call"], tier=c["tier"].replace("NO CLEAR WINNER", "NO CLEAR"), _tier=c["tier"],
                            winp=pct(c["win_p"]) if c["tier"] != "NO CLEAR WINNER" else "", score=c["score"],
                            ah=c.get("ah_call", "—"), ahp=pct(c.get("ah_p")), tot=c.get("tot_call", "—"), totp=pct(c.get("tot_p")),
                            best=(f"{bb['label']}: {bb['pick']} ({bb['am']}{star} {bb['book'] if bb['book'] != 'Pinnacle' else ''})".replace(" )", ")")
                                  if bb and bb["label"] != "PASS" else "No play"),
                            sc=(bb["score"] if bb and bb["label"] != "PASS" else ""), _label=bb["label"] if bb else ""))

        def st(r, k):
            if k == "tier":
                bg, fg = TIER_STYLE[r["_tier"]]
                return dict(bg=bg, fg=fg, bold=True, size=9)
            if k == "winner":
                return dict(bold=r["_tier"] != "NO CLEAR WINNER", fg=C["ink"] if r["_tier"] != "NO CLEAR WINNER" else C["muted"])
            if k == "best" and r["_label"] in ("BET", "LEAN"):
                return dict(bg=C["good"] if r["_label"] == "BET" else C["amber"], fg=C["goodT"] if r["_label"] == "BET" else C["amberT"], bold=True)
            if k == "best":
                return dict(fg=C["muted"])
            if k in ("ah", "tot"):
                return dict(bold=True)
        p.table(cols, trs, st)
    # value bets
    vb = [(g, v) for g in rows for v in g["value"]]
    p.section(f"💎 VALUE BETS — team totals with EV ≥ {S.tt_min_ev:.0%} at your books (model chance × best book price). Corners hidden: the market beats the model there.", C["purple"])
    vcols = [dict(h="GAME", key="game"), dict(h="LG", key="lg", align="CENTER"), dict(h="KICKOFF (ET)", key="ko"), dict(h="MARKET", key="mkt"),
             dict(h="PICK", key="pick", span=2), dict(h="MODEL %", key="p", align="CENTER"), dict(h="PROJECTION", key="proj", align="CENTER"),
             dict(h="FAIR ODDS", key="fair", align="CENTER"), dict(h="BOOK PRICE", key="bp", span=2, align="CENTER"), dict(h="EV", key="ok", span=2, align="CENTER")]
    vrows = []
    for g, v in sorted(vb, key=lambda t: -t[1]["ev"])[:30]:
        ok = True
        vrows.append(dict(game=f"{g['f'].home} vs {g['f'].away}", lg=BY_FD[g["f"].lg].code, ko=_ko(g["f"].kickoff), mkt=v["market"],
                          pick=v["pick"], p=pct(v["p"]), proj=v["proj"], fair=v["fair"],
                          bp=f"{v['book_am']} {v['book']}".strip() or "—", ok=f"{v['ev'] * 100:+.1f}%", _ok=ok))
    if vrows:
        p.table(vcols, vrows, lambda r, k: dict(bg=C["good"] if r["_ok"] else C["bad"], bold=True) if k == "ok" and r["_ok"] is not None else
                (dict(bold=True) if k == "pick" else None))
    else:
        p.note("No team total at your books with enough EV right now (team-total prices come from SportsGameOdds).")
    return p


def _ko(ts):
    return pd.Timestamp(ts).tz_convert(TZ).strftime("%a %-m/%-d %-I:%M %p")


# ------------------------------------------------------------------ Projections (detail)
def projections(rows, stamp, meta):
    p = Painter(-1, 20)
    p.widths([190, 40, 112, 74, 74, 120, 120, 74, 74, 74, 74, 70, 86, 86, 86, 86, 70, 70, 60, 14])
    p.title("📐 PROJECTIONS — where every number comes from",
            f"Updated {stamp} · Expected goals (home – away) from each view and the final model. MR = market ratings (past sharp prices), "
            "DC = Dixon-Coles on goals, XG = ratings on expected goals, ML = LightGBM combining them with form. "
            "Market = Pinnacle now. Injuries = goals added by missing players.")
    cols = [dict(h="GAME", key="game"), dict(h="LG", key="lg", align="CENTER"), dict(h="KICKOFF (ET)", key="ko"),
            dict(h="MODEL xG H", key="lh", align="CENTER"), dict(h="MODEL xG A", key="la", align="CENTER"),
            dict(h="MODEL H / D / A", key="hda", align="CENTER"), dict(h="PINNACLE H / D / A", key="mhda", align="CENTER"),
            dict(h="MARKET xG", key="mk", align="CENTER"), dict(h="MR xG", key="mr", align="CENTER"), dict(h="DC xG", key="dc", align="CENTER"),
            dict(h="XG-RATING", key="xg", align="CENTER"), dict(h="SOURCE", key="src", align="CENTER"),
            dict(h="SPREAD: MODEL FAIR", key="fah", align="CENTER"), dict(h="SPREAD: PINNACLE (HALF LINE)", key="pah", align="CENTER"),
            dict(h="TOTAL: MODEL FAIR", key="ftot", align="CENTER"), dict(h="TOTAL: PINNACLE", key="ptot", align="CENTER"),
            dict(h="INJURY ADJ", key="inj", align="CENTER"), dict(h="GAMES (H/A)", key="gp", align="CENTER"), dict(h="TIER", key="tier", align="CENTER")]
    trs = []
    f2 = lambda a, b: f"{a:.2f} – {b:.2f}" if np.isfinite(a) and np.isfinite(b) else "—"
    for g in rows:
        f, c, pp, mk = g["f"], g["calls"], g["p"], g["mk"]
        trs.append(dict(game=f"{f.home} vs {f.away}", lg=BY_FD[f.lg].code, ko=_ko(f.kickoff), lh=round(g["lh"], 2), la=round(g["la"], 2),
                        hda=f"{c['pH']:.0%} / {c['pD']:.0%} / {c['pA']:.0%}",
                        mhda=(f"{mk['pH']:.0%} / {mk['pD']:.0%} / {mk['pA']:.0%}" if np.isfinite(mk.get("pH", np.nan)) else "—"),
                        mk=f2(mk.get("mk_lh", np.nan), mk.get("mk_la", np.nan)), mr=f2(pp.mr_lh, pp.mr_la), dc=f2(pp.dc_lh, pp.dc_la),
                        xg=f2(pp.xg_lh, pp.xg_la), src=pp.model_src, fah=f"{f.home[:12]} {fmt_line(c['fair_ah'])}",
                        pah=(f"{f.home[:12]} {fmt_line(c['ah_line'])} ({c['ah_mk_p']:.0%})" if np.isfinite(c.get("ah_mk_p", np.nan)) else "—"),
                        ftot=f"{c['fair_tot']:g}", ptot=(f"{mk['tot_line']:g} (O {mk['p_over']:.0%})" if np.isfinite(mk.get("tot_line", np.nan)) else "—"),
                        inj=(f"{g['inj'][0]:+.2f} / {g['inj'][1]:+.2f}" if any(abs(x) > 0.005 for x in g["inj"]) else ""),
                        gp=f"{int(pp.gamesH)}/{int(pp.gamesA)}", tier=c["tier"].replace("NO CLEAR WINNER", "NO CLEAR"), _tier=c["tier"]))
    p.table(cols, trs, lambda r, k: (dict(bg=TIER_STYLE[r["_tier"]][0], fg=TIER_STYLE[r["_tier"]][1], bold=True, size=9) if k == "tier" else
                                     dict(bold=True) if k in ("lh", "la") else None))
    if meta:
        rp = meta["report"]
        p.section("ML MODEL — last training")
        p.note(f"Trained {meta['trained'][:16]} on {rp['rows_train']:,} team-games; checked on games from {rp['valid_from']} "
               f"(Poisson deviance, lower = better): ML {rp['dev_ml']:.4f} · market ratings {rp['dev_mr']:.4f} · xG ratings {rp['dev_xg']:.4f} · "
               f"Dixon-Coles {rp['dev_dc']:.4f} · Pinnacle opening {rp.get('dev_market_open', float('nan')):.4f} · Pinnacle closing {rp['dev_market_close']:.4f}. "
               f"Top inputs: {', '.join(list(meta['importance'])[:8])}.", h=48)
    return p


# ------------------------------------------------------------------ Picks
def picks_tab(rows, S, stamp):
    p = Painter(-1, 13)
    p.widths([118, 200, 40, 70, 190, 92, 64, 64, 64, 64, 60, 54, 60])
    p.title("🎯 PICKS", f"Updated {stamp} · One side bet (moneyline OR spread, whichever scores higher) and one total per game, always on the "
                       f"projected side · Priced with {S.w_model:.0%} model + {1 - S.w_model:.0%} Pinnacle no-vig · BET at EV ≥ {S.bet_ev:.0%}, LEAN ≥ {S.lean_ev:.0%}")
    cols = [dict(h="KICKOFF (ET)", key="ko"), dict(h="GAME", key="game"), dict(h="LG", key="lg", align="CENTER"), dict(h="MARKET", key="mkt", align="CENTER"),
            dict(h="PICK", key="pick"), dict(h="BOOK", key="book"), dict(h="PRICE", key="am", align="CENTER"), dict(h="MODEL %", key="pm", align="CENTER"),
            dict(h="PRICED %", key="pb", align="CENTER"), dict(h="PINNACLE %", key="pk", align="CENTER"), dict(h="EV", key="ev", align="CENTER"),
            dict(h="SCORE", key="sc", align="CENTER"), dict(h="CALL", key="lab", align="CENTER")]
    allb = []
    for g in rows:
        for b in (g["calls"].get("side_bet"), g["calls"].get("total_bet")):
            if b:
                allb.append((g, b))
    live = [(g, b) for g, b in allb if b["label"] in ("BET", "LEAN")]
    near = sorted([(g, b) for g, b in allb if b["label"] == "PASS"], key=lambda t: -t[1]["ev"])[:15]
    mk = lambda g, b: dict(ko=_ko(g["f"].kickoff), game=f"{g['f'].home} vs {g['f'].away}", lg=BY_FD[g["f"].lg].code, mkt=b["market"], pick=b["pick"],
                           book=b["book"], am=b["am"], pm=pct(b["p_model"]), pb=pct(b["p_blend"]), pk=pct(b["p_market"]), ev=f"{b['ev'] * 100:+.1f}%",
                           sc=b["score"], lab=b["label"] + (" ⚠ news?" if b["note"] else ""), _lab=b["label"], _note=b["note"])
    st = lambda r, k: (dict(bg=C["good"] if r["_lab"] == "BET" else C["amber"] if r["_lab"] == "LEAN" else C["gray"],
                            fg=C["goodT"] if r["_lab"] == "BET" else C["amberT"] if r["_lab"] == "LEAN" else C["muted"], bold=True) if k == "lab"
                       else dict(bold=True) if k == "pick" else None)
    p.section(f"BET / LEAN  ·  {len(live)}")
    if live:
        p.table(cols, [mk(g, b) for g, b in sorted(live, key=lambda t: -t[1]["score"])], st)
    else:
        p.note("Nothing reaches LEAN right now: your books' prices are not better than the sharp market on the projected side. That is normal - edges are rare.")
    p.section("CLOSEST TO A PLAY (PASS)", C["gray"])
    if near:
        p.table(cols, [mk(g, b) for g, b in near], st)
    return p


def injuries_tab(inj, stamp):
    p = Painter(-1, 11)
    p.widths([46, 130, 150, 50, 90, 64, 260, 70, 70, 70, 120])
    p.title("🚑 INJURIES & EXPECTED LINEUPS", f"Updated {stamp} · ATT = goals taken off the team's projection, DEF = goals added to the opponent's.")
    if inj is None or not len(inj):
        p.note("No injury data (EPL uses the free FPL feed; other leagues need an API-Football key on a paid plan).")
        return p
    cols = [dict(h="LG", key="lg"), dict(h="TEAM", key="team"), dict(h="PLAYER", key="player"), dict(h="POS", key="pos", align="CENTER"),
            dict(h="STATUS", key="status"), dict(h="CHANCE", key="chance", align="CENTER"), dict(h="NEWS", key="news"),
            dict(h="USUAL SHARE", key="usual_share", align="CENTER"), dict(h="ATT", key="att", align="CENTER"), dict(h="DEF", key="defn", align="CENTER"),
            dict(h="SOURCE", key="source")]
    d = inj.copy()
    d["lg"] = d.lg.map(lambda x: BY_FD[x].code if x in BY_FD else x)
    d = d[(d.att.abs() > 0.004) | (d.defn > 0.004)].sort_values("att")
    p.table(cols, d.assign(chance=d.chance.astype(str) + "%").to_dict("records"),
            lambda r, k: dict(fg=C["badT"], bold=True) if k == "att" and r["att"] < -0.05 else None)
    return p


# ------------------------------------------------------------------ results
def _ok(res):
    res = str(res or "")
    return True if "WIN" in res else False if "LOSS" in res else None


def proj_results(log, stamp):
    p = Painter(-1, 14)
    p.widths([118, 46, 200, 210, 104, 70, 80, 150, 90, 120, 90, 70, 70, 14])
    g = log[log.status == "GRADED"].copy()
    op = log[log.status == "OPEN"]
    g["ok"] = num(g.winner_ok)
    p.title("🎯 MODEL REPORT CARD (Python)", f"Updated {stamp} · The winner call is judged by confidence tier: a 36/34/30 game is a NO CLEAR call and does not count as a miss. "
                                            "Spread and total calls use half lines from 12/7 (older quarter lines: half wins count as right, pushes skipped).")
    tiers = {}
    for t in ("STRONG", "LEAN", "NO CLEAR WINNER"):
        x = g[g.tier == t]
        tiers[t] = (len(x), x.ok.sum(), num(x.win_p).mean())
    sp = g.ah_result.map(_ok).dropna(); tt = g.tot_result.map(_ok).dropna()
    ll_m, ll_k = num(g.model_ll), num(g.market_ll)
    both = ll_m.notna() & ll_k.notna()
    vs = (ll_k[both] - ll_m[both]).mean() if both.any() else np.nan
    t_s, t_l = tiers["STRONG"], tiers["LEAN"]
    p.tiles([
        dict(label="GAMES GRADED", value=str(len(g)), sub=f"{len(op)} still to play", tone="dark"),
        dict(label="STRONG WINNER CALLS", value=pct(t_s[1] / t_s[0]) if t_s[0] else "—", sub=f"{int(t_s[1])} of {t_s[0]} · model said {pct(t_s[2])}"),
        dict(label="LEAN WINNER CALLS", value=pct(t_l[1] / t_l[0]) if t_l[0] else "—", sub=f"{int(t_l[1])} of {t_l[0]} · model said {pct(t_l[2])}"),
        dict(label="SPREAD RIGHT", value=pct(sp.mean()) if len(sp) else "—", sub=f"{int(sp.sum())} of {len(sp)}"),
        dict(label="TOTAL RIGHT", value=pct(tt.mean()) if len(tt) else "—", sub=f"{int(tt.sum())} of {len(tt)}"),
        dict(label="VS PINNACLE", value=("Model better" if vs > 0.01 else "Pinnacle better" if vs < -0.01 else "About even") if np.isfinite(vs) else "—",
             sub="chance given to the real result", tone=("good" if vs > 0.01 else "bad" if vs < -0.01 else None) if np.isfinite(vs) else None),
    ])
    p.section("BY CONFIDENCE TIER")
    cols = [dict(h="TIER", key="t", span=2), dict(h="GAMES", key="n", align="CENTER"), dict(h="RIGHT", key="w", align="CENTER"),
            dict(h="HIT RATE", key="hit", align="CENTER"), dict(h="MODEL SAID", key="ms", align="CENTER"), dict(h="WHAT IT MEANS", key="m", span=4)]
    tr = []
    for t, (n, w, ms) in tiers.items():
        if t == "NO CLEAR WINNER":
            x = g[g.tier == t]
            dc = x.apply(lambda r: (r.result in ("D", "H")) if "or draw" in str(r.winner_call) and r.winner_call.split(" · ")[-1].startswith(r.home) else (r.result in ("D", "A")), axis=1) if n else pd.Series(dtype=bool)
            tr.append(dict(t="NO CLEAR", n=n, w=int(dc.sum()) if n else 0, hit=pct(dc.mean()) if n else "—", ms="", m="Coin-flip games: the double chance shown won this often.", _t=t))
        else:
            tr.append(dict(t=t, n=n, w=int(w), hit=pct(w / n) if n else "—", ms=pct(ms), m="Should land close to 'model said' over 50+ games.", _t=t))
    p.table(cols, tr, lambda r, k: dict(bg=TIER_STYLE[r["_t"]][0], fg=TIER_STYLE[r["_t"]][1], bold=True) if k == "t" else None)
    p.section("BY LEAGUE")
    lcols = [dict(h="LEAGUE", key="lg", span=2), dict(h="GAMES", key="n", align="CENTER"), dict(h="STRONG + LEAN RIGHT", key="w", align="CENTER", span=2),
             dict(h="SPREAD", key="sp", align="CENTER"), dict(h="TOTAL", key="tt", align="CENTER"), dict(h="VS PINNACLE", key="vs", align="CENTER", span=2)]
    lr = []
    for lg, x in g.groupby("lg"):
        c = x[x.tier != "NO CLEAR WINNER"]
        s = x.ah_result.map(_ok).dropna(); t = x.tot_result.map(_ok).dropna()
        b = num(x.model_ll).notna() & num(x.market_ll).notna()
        v = (num(x.market_ll)[b] - num(x.model_ll)[b]).mean() if b.any() else np.nan
        lr.append(dict(lg=lg_name(lg), n=len(x), w=f"{int(num(c.winner_ok).sum())} of {len(c)}", sp=pct(s.mean()) if len(s) else "—",
                       tt=pct(t.mean()) if len(t) else "—", vs=("Model" if v > 0.01 else "Pinnacle" if v < -0.01 else "Even") if np.isfinite(v) else "—"))
    if lr:
        p.table(lcols, lr)
    p.section(f"FINISHED GAMES · {len(g)} (newest first)")
    gcols = [dict(h="KICKOFF (ET)", key="ko"), dict(h="LG", key="lg", align="CENTER"), dict(h="MATCH", key="m"), dict(h="WINNER CALL", key="wc"),
             dict(h="CONFIDENCE", key="t", align="CENTER"), dict(h="FINAL", key="fs", align="CENTER"), dict(h="RIGHT?", key="ok", align="CENTER"),
             dict(h="SPREAD CALL", key="ah"), dict(h="SPREAD", key="ahr", align="CENTER"), dict(h="TOTAL CALL", key="tc"), dict(h="TOTAL", key="tr", align="CENTER"),
             dict(h="MODEL GAVE", key="mg", align="CENTER"), dict(h="PINNACLE GAVE", key="kg", align="CENTER")]
    rows = []
    for _, r in g.sort_values("kickoff_iso", ascending=False).head(150).iterrows():
        ok = int(num(r.winner_ok)) == 1 if r.tier != "NO CLEAR WINNER" else None
        rows.append(dict(ko=r.kickoff_et, lg=r.lg, m=f"{r.home} vs {r.away}", wc=r.winner_call, t=str(r.tier).replace("NO CLEAR WINNER", "NO CLEAR"), _t=r.tier,
                         fs=f"{r.hg} – {r.ag}", ok="✅" if ok else ("❌" if ok is False else "—"), _ok=ok,
                         ah=r.ah_call or "—", ahr=_res_txt(r.ah_result), _ahr=_ok(r.ah_result), tc=r.tot_call or "—", tr=_res_txt(r.tot_result), _tr=_ok(r.tot_result),
                         mg=pct(np.exp(-num(r.model_ll))), kg=pct(np.exp(-num(r.market_ll))) if str(r.market_ll) != "" else "—"))
    yes, no = dict(bg=C["good"], fg=C["goodT"], bold=True), dict(bg=C["bad"], fg=C["badT"], bold=True)
    if rows:
        p.table(gcols, rows, lambda r, k: (dict(bg=TIER_STYLE[r["_t"]][0], fg=TIER_STYLE[r["_t"]][1], bold=True, size=9) if k == "t" else
                                           (yes if r["_ok"] else no) if k == "ok" and r["_ok"] is not None else
                                           (yes if r["_ahr"] else no) if k == "ahr" and r["_ahr"] is not None else
                                           (yes if r["_tr"] else no) if k == "tr" and r["_tr"] is not None else None))
    else:
        p.note("Games are graded about 2 hours after kickoff.")
    return p


def _res_txt(x):
    x = str(x or "")
    return x.title() if x else ""


def picks_results(log, stamp):
    p = Painter(-1, 13)
    p.widths([118, 200, 46, 70, 190, 92, 60, 70, 74, 70, 74, 70, 14])
    g = log[log.status == "GRADED"].copy()
    op = log[log.status == "OPEN"]
    g["u"] = num(g.units); g["clv_"] = num(g.clv)
    n = len(g); w = g.result.str.contains("WIN").sum(); l = g.result.str.contains("LOSS").sum(); pu = (g.result == "PUSH").sum()
    u = g.u.sum(); roi = u / n if n else np.nan
    clv = g.clv_.mean(); beat = (g.clv_ > 0).mean() if g.clv_.notna().any() else np.nan
    p.title("💰 PICKS RESULTS (Python)", f"Updated {stamp} · Flat 1 unit at the logged price. CLV = value of the price you got, judged by Pinnacle's last line before kickoff "
                                       "(the earliest proof of a real edge; profit needs hundreds of bets to mean anything).")
    p.tiles([dict(label="BETS SETTLED", value=str(n), sub=f"{len(op)} open", tone="dark"),
             dict(label="WON – LOST – PUSH", value=f"{w}–{l}–{pu}"),
             dict(label="PROFIT", value=f"{u:+.2f}u" if n else "—", sub=f"ROI {roi * 100:+.1f}%" if n else "", tone="good" if u > 0 else "bad" if u < 0 else None),
             dict(label="AVG CLV", value=f"{clv * 100:+.1f}%" if np.isfinite(clv) else "—", sub="positive = beat the close", tone="good" if clv > 0 else "bad" if clv < 0 else None),
             dict(label="BEAT THE CLOSE", value=pct(beat) if np.isfinite(beat) else "—", sub="share of bets"),
             dict(label="BET vs LEAN", value=f"{(g.label == 'BET').sum()} / {(g.label == 'LEAN').sum()}", sub="settled")])
    p.section("BY MARKET AND CALL")
    cols = [dict(h="GROUP", key="g", span=2), dict(h="BETS", key="n", align="CENTER"), dict(h="W–L–P", key="wl", align="CENTER", span=2),
            dict(h="PROFIT", key="u", align="CENTER"), dict(h="ROI", key="roi", align="CENTER"), dict(h="AVG CLV", key="clv", align="CENTER"),
            dict(h="BEAT CLOSE", key="bc", align="CENTER", span=2)]
    rows = []
    for name, sel in [("All", g.index == g.index)] + [(m, g.market == m) for m in ("ML", "Spread", "Total")] + [(f"{x} only", g.label == x) for x in ("BET", "LEAN")]:
        x = g[sel]
        if not len(x):
            continue
        rows.append(dict(g=name, n=len(x), wl=f"{x.result.str.contains('WIN').sum()}–{x.result.str.contains('LOSS').sum()}–{(x.result == 'PUSH').sum()}",
                         u=f"{x.u.sum():+.2f}u", roi=f"{x.u.sum() / len(x) * 100:+.1f}%", clv=f"{x.clv_.mean() * 100:+.1f}%" if x.clv_.notna().any() else "—",
                         bc=pct((x.clv_ > 0).mean()) if x.clv_.notna().any() else "—", _u=x.u.sum()))
    if rows:
        p.table(cols, rows, lambda r, k: dict(fg=C["goodT"] if r["_u"] > 0 else C["badT"], bold=True) if k == "u" else None)
    lc = [dict(h="KICKOFF (ET)", key="ko"), dict(h="GAME", key="gm"), dict(h="LG", key="lg", align="CENTER"), dict(h="MARKET", key="mk", align="CENTER"),
          dict(h="PICK", key="pick"), dict(h="BOOK", key="book"), dict(h="PRICE", key="am", align="CENTER"), dict(h="CALL", key="lab", align="CENTER"),
          dict(h="FINAL", key="fs", align="CENTER"), dict(h="RESULT", key="res", align="CENTER"), dict(h="UNITS", key="u", align="CENTER"),
          dict(h="CLV", key="clv", align="CENTER")]
    mk = lambda r: dict(ko=r.kickoff_et, gm=f"{r.home} vs {r.away}", lg=r.lg, mk=r.market, pick=r.pick, book=r.book, am=r.am, lab=r.label,
                        fs=f"{r.hg} – {r.ag}" if str(r.hg) != "" else "", res=r.result or "OPEN", _ok=_ok(r.result),
                        u=f"{num(r.units):+.2f}" if str(r.units) != "" else "", clv=f"{num(r.clv) * 100:+.1f}%" if str(r.clv) != "" else "")
    st = lambda r, k: (dict(bg=C["good"], fg=C["goodT"], bold=True) if r["_ok"] else dict(bg=C["bad"], fg=C["badT"], bold=True) if r["_ok"] is False else dict(bg=C["blue"], fg=C["blueT"], bold=True)) if k == "res" else None
    p.section(f"OPEN · {len(op)}")
    if len(op):
        p.table(lc, [mk(r) for _, r in op.sort_values("kickoff_iso").iterrows()], st)
    p.section(f"SETTLED · {n} (newest first)")
    if n:
        p.table(lc, [mk(r) for _, r in g.sort_values("kickoff_iso", ascending=False).head(200).iterrows()], st)
    return p


def value_results(log, stamp):
    p = Painter(-1, 12)
    p.widths([118, 46, 200, 110, 220, 70, 70, 80, 70, 90, 70, 14])
    g = log[(log.status == "GRADED") & (log.result != "VOID")].copy()
    op = log[log.status == "OPEN"]
    w = (g.result == "WIN").sum(); l = (g.result == "LOSS").sum()
    exp = num(g[g.result != "PUSH"].p).mean()
    hit = w / (w + l) if w + l else np.nan
    p.title("💎 VALUE BETS — TRACKER (Python)", f"Updated {stamp} · Team totals from the Quick Board (EV rule since 12/7; corners before 12/7 "
                                              "were model-only and are kept for the record). The honest test is profit at the logged book price.")
    p.tiles([dict(label="SETTLED", value=str(len(g)), sub=f"{len(op)} still to play", tone="dark"),
             dict(label="WON – LOST", value=f"{w} – {l}", sub=pct(hit) + " hit" if np.isfinite(hit) else ""),
             dict(label="MODEL EXPECTED", value=pct(exp) if np.isfinite(exp) else "—", sub="average model %"),
             dict(label="HIT VS MODEL", value=f"{(hit - exp) * 100:+.0f} pts" if np.isfinite(hit) and np.isfinite(exp) else "—",
                  tone=("good" if hit >= exp else "bad") if np.isfinite(hit) and np.isfinite(exp) else None, sub="positive = beating its own %"),
             dict(label="WITH A BOOK PRICE", value=str((g.book != "").sum()), sub="bets logged with a book price")])
    p.section("BY MARKET")
    cols = [dict(h="MARKET", key="m", span=2), dict(h="SETTLED", key="n", align="CENTER"), dict(h="WON – LOST", key="wl", align="CENTER"),
            dict(h="HIT RATE", key="h", align="CENTER"), dict(h="MODEL %", key="e", align="CENTER"), dict(h="VS MODEL", key="d", align="CENTER"), dict(h="OPEN", key="o", align="CENTER")]
    rows = []
    for m in ("Team total", "Corners", "Team corners"):
        x = g[g.market == m]; ww = (x.result == "WIN").sum(); ll = (x.result == "LOSS").sum()
        hh = ww / (ww + ll) if ww + ll else np.nan; ee = num(x[x.result != "PUSH"].p).mean()
        rows.append(dict(m=m, n=len(x), wl=f"{ww} – {ll}", h=pct(hh) if np.isfinite(hh) else "—", e=pct(ee) if np.isfinite(ee) else "—",
                         d=f"{(hh - ee) * 100:+.0f} pts" if np.isfinite(hh) and np.isfinite(ee) else "—", o=(op.market == m).sum()))
    p.table(cols, rows)
    lc = [dict(h="KICKOFF (ET)", key="ko"), dict(h="LG", key="lg", align="CENTER"), dict(h="MATCH", key="gm"), dict(h="MARKET", key="mk"),
          dict(h="PICK", key="pick"), dict(h="MODEL %", key="p", align="CENTER"), dict(h="FAIR", key="fair", align="CENTER"),
          dict(h="PROJECTION", key="proj", align="CENTER"), dict(h="ACTUAL", key="act", align="CENTER"), dict(h="RESULT", key="res", align="CENTER"),
          dict(h="BOOK", key="bk", align="CENTER")]
    mk = lambda r: dict(ko=r.kickoff_et, lg=r.lg, gm=f"{r.home} vs {r.away}", mk=r.market, pick=r.pick, p=pct(r.p), fair=r.fair, proj=r.proj,
                        act=r.actual, res=r.result or "NOT PLAYED", _r=r.result, bk=f"{r.book_am} {r.book}".strip())
    st = lambda r, k: (dict(bg=C["good"], fg=C["goodT"], bold=True) if r["_r"] == "WIN" else dict(bg=C["bad"], fg=C["badT"], bold=True) if r["_r"] == "LOSS"
                       else dict(bg=C["blue"], fg=C["blueT"], bold=True)) if k == "res" else None
    p.section(f"WAITING · {len(op)}")
    if len(op):
        p.table(lc, [mk(r) for _, r in op.sort_values("kickoff_iso").iterrows()], st)
    p.section(f"SETTLED · {len(g)} (newest first)")
    if len(g):
        p.table(lc, [mk(r) for _, r in g.sort_values("kickoff_iso", ascending=False).head(200).iterrows()], st)
    return p


def build_tabs(rows, proj_log, pick_log, val_log, S, stamp, meta, status, inj):
    return {
        "Quick Board": (quick_board(rows, S, stamp, status), 0, "#2563eb"),
        "Picks": (picks_tab(rows, S, stamp), 0, "#16a34a"),
        "Projections": (projections(rows, stamp, meta), 0, "#7c3aed"),
        "Projections Results": (proj_results(proj_log, stamp), 0, "#0f766e"),
        "Picks Results": (picks_results(pick_log, stamp), 0, "#0f766e"),
        "Value Bets Results": (value_results(val_log, stamp), 0, "#0f766e"),
    }
