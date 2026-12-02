"""Statistical tests: is the model better than / does it add information to the market?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 1e-12


def logloss3(P, res):
    P = np.clip(np.asarray(P, float), EPS, 1)
    return -np.log(P[np.arange(len(P)), np.asarray(res, int)])


def logloss2(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier3(P, res):
    Y = np.eye(3)[np.asarray(res, int)]
    return ((np.asarray(P) - Y) ** 2).sum(1)


def encompassing(p_base, p_model, res):
    """Fit p ∝ p_base^a * (p_model / p_base)^b by maximum likelihood (3-way).
    b > 0 (and significant) means the model holds information the base market does not.
    Returns a, b, se(b), z(b), and the optimal model weight w = b / (a) on the log scale."""
    lb, lr = np.log(np.clip(p_base, EPS, 1)), np.log(np.clip(p_model, EPS, 1)) - np.log(np.clip(p_base, EPS, 1))
    res = np.asarray(res, int); n = len(res)

    def nll(t):
        z = t[0] * lb + t[1] * lr
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(n), res].sum()

    r = minimize(nll, np.array([1.0, 0.0]), method="BFGS")
    # numerical Hessian for standard errors
    h = 1e-4; H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            e_i = np.eye(2)[i] * h; e_j = np.eye(2)[j] * h
            H[i, j] = (nll(r.x + e_i + e_j) - nll(r.x + e_i - e_j) - nll(r.x - e_i + e_j) + nll(r.x - e_i - e_j)) / (4 * h * h)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    return dict(a=float(r.x[0]), b=float(r.x[1]), se_b=float(se[1]), z_b=float(r.x[1] / se[1]), n=n)


def encompassing2(p_base, p_model, y):
    """Binary version (e.g. over 2.5): logit p = a*logit(base) + b*(logit(model) - logit(base))."""
    lg = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    x1, x2 = lg(p_base), lg(p_model) - lg(p_base)
    y = np.asarray(y, float)

    def nll(t):
        z = t[0] * x1 + t[1] * x2
        return np.sum(np.logaddexp(0, z) - y * z)

    r = minimize(nll, np.array([1.0, 0.0]), method="BFGS")
    p = 1 / (1 + np.exp(-(r.x[0] * x1 + r.x[1] * x2)))
    W = p * (1 - p)
    X = np.stack([x1, x2], 1)
    cov = np.linalg.inv(X.T @ (X * W[:, None]))
    se = np.sqrt(np.diag(cov))
    return dict(a=float(r.x[0]), b=float(r.x[1]), se_b=float(se[1]), z_b=float(r.x[1] / se[1]), n=len(y))


def ols_slope(x, y):
    """Slope of y on x (with intercept) and its t-stat (HC0 robust)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    X = np.stack([np.ones_like(x), x], 1)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    XtX = np.linalg.inv(X.T @ X)
    V = XtX @ (X.T * e ** 2) @ X @ XtX
    return dict(slope=float(beta[1]), t=float(beta[1] / np.sqrt(V[1, 1])), corr=float(np.corrcoef(x, y)[0, 1]), n=int(ok.sum()))


def bootstrap_diff(a, b, n_boot=2000, seed=0):
    """Mean of (a - b) with a 90% bootstrap interval (paired)."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 5)), hi=float(np.percentile(bs, 95)), p_better=float((bs < 0).mean()))
