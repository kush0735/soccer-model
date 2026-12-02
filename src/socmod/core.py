"""Math core: Dixon-Coles score grid, de-vig, market inversion, rating fits.

This is a line-by-line twin of the Google Sheets Apps Script (01_core.js) so the
backtest measures the model that actually runs in the sheet.

Model
-----
1. Market-implied goals: every past match's no-vig 1X2 + O/U + Asian handicap prices are
   inverted (Dixon-Coles score grid) into the expected goals the market priced: lam_h, lam_a.
2. Market ratings (MR): weighted ridge regression on log(lam):
       log lam_h = mu + hfa + att[h] - def[a]      log lam_a = mu + att[a] - def[h]
   with exponential time decay. These ratings reproduce how the market prices each team.
3. Performance ratings (PR): weighted Poisson regression on a goal signal
       g = alpha * goals + (1 - alpha) * shot-xG   (shot-xG from shots / shots on target,
       or real xG when available), shorter half-life. Captures what the market has not
       priced yet (latest results / underlying performance).
4. Projection: log lam = (1 - beta) * MR + beta * PR, then a Dixon-Coles score grid gives
   1X2, totals, Asian handicaps, BTTS and fair lines.
"""
import numpy as np

G = 11
_k = np.arange(G)
_fact = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800], dtype=float)
_I, _J = np.meshgrid(_k, _k, indexing='ij')
TOT = (_I + _J).ravel().astype(float)
MAR = (_I - _J).ravel().astype(float)
HOME = (MAR > 0).astype(float)
DRAW = (MAR == 0).astype(float)
AWAY = (MAR < 0).astype(float)
BTTS = ((_I > 0) & (_J > 0)).ravel().astype(float)


def pmf(lam):
    lam = np.asarray(lam, float)[:, None]
    return np.exp(-lam) * lam ** _k / _fact


def score_mat(lh, la, rho):
    lh = np.asarray(lh, float); la = np.asarray(la, float)
    rho = np.broadcast_to(np.asarray(rho, float), lh.shape)
    M = pmf(lh)[:, :, None] * pmf(la)[:, None, :]
    M[:, 0, 0] *= np.maximum(1 - lh * la * rho, 1e-9)
    M[:, 0, 1] *= np.maximum(1 + lh * rho, 1e-9)
    M[:, 1, 0] *= np.maximum(1 + la * rho, 1e-9)
    M[:, 1, 1] *= np.maximum(1 - rho, 1e-9)
    M = M.reshape(len(lh), -1)
    return M / M.sum(1, keepdims=True)


def _halves(line):
    line = np.asarray(line, float)
    q = np.abs(line * 4 - np.round(line * 4)) < 1e-9
    quarter = q & (np.abs(line * 2 - np.round(line * 2)) > 1e-9)
    line = np.round(line * 4) / 4
    quarter = np.abs(line * 2 - np.round(line * 2)) > 1e-9
    lo = np.where(quarter, line - 0.25, line)
    hi = np.where(quarter, line + 0.25, line)
    return lo, hi


def settle(M, x, thr):
    """P(x > thr), P(x < thr) per row; thr shape (N,)"""
    thr = np.asarray(thr, float)[:, None]
    return (M * (x[None, :] > thr + 1e-9)).sum(1), (M * (x[None, :] < thr - 1e-9)).sum(1)


def win_lose(M, x, thr_line_fn, line):
    lo, hi = _halves(line)
    w1, l1 = settle(M, x, thr_line_fn(lo))
    w2, l2 = settle(M, x, thr_line_fn(hi))
    return 0.5 * (w1 + w2), 0.5 * (l1 + l2)


def over_wl(M, line):          # over wins if total > line
    return win_lose(M, TOT, lambda L: L, line)


def home_ah_wl(M, line):       # home with handicap `line` wins if margin + line > 0
    return win_lose(M, MAR, lambda L: -L, line)


def share(w, l):
    return w / np.maximum(w + l, 1e-12)


def probs1x2(M):
    return (M * HOME).sum(1), (M * DRAW).sum(1), (M * AWAY).sum(1)


# ------------------------------------------------------------------ devig
def devig_power(odds):
    """odds (N,k) decimal -> no-vig probs using the power method."""
    o = np.asarray(odds, float)
    p = 1 / o
    k = np.ones(len(o))
    for _ in range(30):
        s = (p ** k[:, None]).sum(1)
        ds = (np.log(p) * p ** k[:, None]).sum(1)
        k = k - (s - 1) / ds
    q = p ** k[:, None]
    return q / q.sum(1, keepdims=True)


def devig_prop(odds):
    p = 1 / np.asarray(odds, float)
    return p / p.sum(1, keepdims=True)


# ------------------------------------------------------------------ inversion
def invert(pH, pA, pO, lineO, pAH, lineAH, rho, iters=10):
    """Market no-vig probs -> implied (lam_h, lam_a). NaN targets are ignored."""
    n = len(pH)
    tH = np.nan_to_num(pH); tA = np.nan_to_num(pA)
    tO = np.nan_to_num(pO, nan=0.5); tAH = np.nan_to_num(pAH, nan=0.5)
    wO = np.isfinite(pO) & np.isfinite(lineO)
    wAH = np.isfinite(pAH) & np.isfinite(lineAH)
    LO = np.where(wO, np.nan_to_num(lineO, nan=2.5), 2.5)
    LAH = np.where(wAH, np.nan_to_num(lineAH, nan=0.0), 0.0)
    W = np.stack([np.ones(n), np.ones(n), wO * 1.0, wAH * 0.7], 1)
    th = np.stack([np.log(np.full(n, 1.45)), np.log(np.full(n, 1.15))], 1)
    # warm start from 1X2 + total
    tot0 = np.where(wO, 2.6 + (tO - 0.5) * 2.4 + (LO - 2.5) * 0.9, 2.65)
    sup0 = (tH - tA) * 2.2
    th[:, 0] = np.log(np.clip((tot0 + sup0) / 2, 0.15, 6))
    th[:, 1] = np.log(np.clip((tot0 - sup0) / 2, 0.15, 6))

    def f(t):
        M = score_mat(np.exp(t[:, 0]), np.exp(t[:, 1]), rho)
        h, d, a = probs1x2(M)
        o = share(*over_wl(M, LO))
        ah = share(*home_ah_wl(M, LAH))
        return np.stack([h - tH, a - tA, o - tO, ah - tAH], 1)

    eps = 1e-4
    for _ in range(iters):
        r = f(th)
        J0 = (f(th + [eps, 0]) - r) / eps
        J1 = (f(th + [0, eps]) - r) / eps
        a11 = (W * J0 * J0).sum(1) + 1e-6; a12 = (W * J0 * J1).sum(1); a22 = (W * J1 * J1).sum(1) + 1e-6
        b1 = (W * J0 * r).sum(1); b2 = (W * J1 * r).sum(1)
        det = a11 * a22 - a12 * a12
        d0 = (a22 * b1 - a12 * b2) / det; d1 = (a11 * b2 - a12 * b1) / det
        step = np.clip(np.stack([d0, d1], 1), -0.7, 0.7)
        th = np.clip(th - step, np.log(0.08), np.log(7))
    res = f(th)
    err = np.sqrt((W * res ** 2).sum(1) / W.sum(1))
    return np.exp(th[:, 0]), np.exp(th[:, 1]), err


# ------------------------------------------------------------------ rating fits
def fit_mr(hi, ai, yh, ya, w, nT, k, prior_att=None, prior_def=None, sweeps=25, init=None):
    """Weighted ridge least squares on log implied goals (block coordinate descent).
    init = (mu, hfa, att, def) warm start, as in fitMarketRatings_ of the sheet."""
    pa = np.zeros(nT) if prior_att is None else prior_att
    pd = np.zeros(nT) if prior_def is None else prior_def
    if init is None:
        att = pa.copy(); de = pd.copy()
        mu = np.average(np.r_[ya], weights=w); hfa = np.average(yh, weights=w) - mu
    else:
        mu, hfa, att, de = init[0], init[1], init[2].copy(), init[3].copy()
    for _ in range(sweeps):
        # mu / hfa
        rh = yh - (mu + hfa + att[hi] - de[ai]); ra = ya - (mu + att[ai] - de[hi])
        mu += (w @ ra) / w.sum(); hfa += (w @ (rh)) / w.sum() - (w @ ra) / w.sum()
        # attack block
        th = yh - (mu + hfa - de[ai]); ta = ya - (mu - de[hi])
        num = np.bincount(hi, w * th, nT) + np.bincount(ai, w * ta, nT) + k * pa
        den = np.bincount(hi, w, nT) + np.bincount(ai, w, nT) + k
        att = num / den
        # defence block (def enters negatively)
        th = (mu + hfa + att[hi]) - yh; ta = (mu + att[ai]) - ya
        num = np.bincount(ai, w * th, nT) + np.bincount(hi, w * ta, nT) + k * pd
        de = num / den  # same exposure counts
    return mu, hfa, att, de, den - k


def fit_pr(hi, ai, gh, ga, w, nT, k, prior_att=None, prior_def=None, sweeps=25):
    """Weighted Poisson (quasi-likelihood) regression on a goal signal."""
    pa = np.zeros(nT) if prior_att is None else prior_att
    pd = np.zeros(nT) if prior_def is None else prior_def
    att = pa.copy(); de = pd.copy()
    mu = np.log(max(np.average(ga, weights=w), 0.2)); hfa = np.log(max(np.average(gh, weights=w), 0.2)) - mu
    for _ in range(sweeps):
        lh = np.exp(mu + hfa + att[hi] - de[ai]); la = np.exp(mu + att[ai] - de[hi])
        g = w @ (gh - lh) + w @ (ga - la); H = w @ lh + w @ la
        mu += g / H
        lh = np.exp(mu + hfa + att[hi] - de[ai])
        hfa += (w @ (gh - lh)) / (w @ lh)
        lh = np.exp(mu + hfa + att[hi] - de[ai]); la = np.exp(mu + att[ai] - de[hi])
        grad = np.bincount(hi, w * (gh - lh), nT) + np.bincount(ai, w * (ga - la), nT) - k * (att - pa)
        hess = np.bincount(hi, w * lh, nT) + np.bincount(ai, w * la, nT) + k
        att = att + grad / hess
        lh = np.exp(mu + hfa + att[hi] - de[ai]); la = np.exp(mu + att[ai] - de[hi])
        grad = -np.bincount(ai, w * (gh - lh), nT) - np.bincount(hi, w * (ga - la), nT) - k * (de - pd)
        hess = np.bincount(ai, w * lh, nT) + np.bincount(hi, w * la, nT) + k
        de = de + grad / hess
    return mu, hfa, att, de


def fair_line(M, kind, grid):
    """Line on the quarter grid whose fair price is closest to even money."""
    best = None
    out_line = np.zeros(len(M)); out_p = np.zeros(len(M))
    bestd = np.full(len(M), 9.0)
    for L in grid:
        Ls = np.full(len(M), L)
        w, l = over_wl(M, Ls) if kind == 'over' else home_ah_wl(M, Ls)
        s = share(w, l)
        d = np.abs(s - 0.5)
        m = d < bestd
        bestd[m] = d[m]; out_line[m] = L; out_p[m] = s[m]
    return out_line, out_p
