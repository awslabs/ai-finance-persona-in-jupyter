"""Independent reference values for the FinTyche reliability study.

Everything here is plain NumPy/SciPy (no QuantLib, no PyPortfolioOpt), so it
is an independent check on the numbers FinTyche's generated code produces.
Formulas follow Haug, *The Complete Guide to Option Pricing Formulas* (2nd ed.).

Notation: S spot, K strike, T years, r risk-free rate, q dividend yield,
sigma volatility, b = r - q cost of carry. All rates continuously compounded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

N = norm.cdf


# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------


def bs_european(S, K, T, r, q, sigma, call=True):
    """Black-Scholes-Merton European option."""
    b = r - q
    d1 = (np.log(S / K) + (b + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if call:
        return S * np.exp((b - r) * T) * N(d1) - K * np.exp(-r * T) * N(d2)
    return K * np.exp(-r * T) * N(-d2) - S * np.exp((b - r) * T) * N(-d1)


def crr_american(S, K, T, r, q, sigma, call=False, steps=5000):
    """Cox-Ross-Rubinstein binomial tree for an American option.

    Steps=5000 puts the discretization error well below 1e-3 for the inputs
    used in the study; `american_reference` averages two step counts to
    damp the tree's odd/even oscillation.
    """
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    ST = S * u ** (steps - j) * d**j
    V = np.maximum(ST - K, 0) if call else np.maximum(K - ST, 0)
    for n in range(steps - 1, -1, -1):
        ST = ST[: n + 1] / u  # node prices one step earlier
        V = disc * (p * V[: n + 1] + (1 - p) * V[1 : n + 2])
        V = np.maximum(V, ST - K if call else K - ST)
    return float(V[0])


def american_reference(S, K, T, r, q, sigma, call=False):
    """Average of two adjacent step counts (removes most of the oscillation)."""
    return 0.5 * (
        crr_american(S, K, T, r, q, sigma, call, steps=5000)
        + crr_american(S, K, T, r, q, sigma, call, steps=5001)
    )


def down_and_out_call(S, K, H, T, r, q, sigma, rebate=0.0):
    """Continuously monitored down-and-out call (Reiner-Rubinstein), S > H.

    Haug (2007) section 4.17.1, phi = eta = 1. For K >= H the price is A - C + F;
    for K < H it is B - D + F.
    """
    b = r - q
    sT = sigma * np.sqrt(T)
    mu = (b - sigma**2 / 2) / sigma**2
    lam = np.sqrt(mu**2 + 2 * r / sigma**2)
    x1 = np.log(S / K) / sT + (1 + mu) * sT
    x2 = np.log(S / H) / sT + (1 + mu) * sT
    y1 = np.log(H**2 / (S * K)) / sT + (1 + mu) * sT
    y2 = np.log(H / S) / sT + (1 + mu) * sT
    z = np.log(H / S) / sT + lam * sT
    fwd = S * np.exp((b - r) * T)
    dK = K * np.exp(-r * T)
    A = fwd * N(x1) - dK * N(x1 - sT)
    B = fwd * N(x2) - dK * N(x2 - sT)
    C = fwd * (H / S) ** (2 * (mu + 1)) * N(y1) - dK * (H / S) ** (2 * mu) * N(y1 - sT)
    D = fwd * (H / S) ** (2 * (mu + 1)) * N(y2) - dK * (H / S) ** (2 * mu) * N(y2 - sT)
    F = rebate * ((H / S) ** (mu + lam) * N(z) + (H / S) ** (mu - lam) * N(z - 2 * lam * sT))
    return float((A - C + F) if K >= H else (B - D + F))


def discrete_geometric_asian(S, K, fixing_times, T, r, q, sigma, call=True):
    """Average-price option on the discrete geometric average of S at `fixing_times`.

    ln G = mean_i ln S(t_i) is normal under the risk-neutral measure with
      mean  m = ln S + (b - sigma^2/2) * mean(t_i)
      var   v = sigma^2 / n^2 * sum_i sum_j min(t_i, t_j)
    so the price is Black's formula on G, discounted from T.
    """
    t = np.asarray(fixing_times, dtype=float)
    n = len(t)
    b = r - q
    m = np.log(S) + (b - sigma**2 / 2) * t.mean()
    v = sigma**2 * np.minimum.outer(t, t).sum() / n**2
    sd = np.sqrt(v)
    d2 = (m - np.log(K)) / sd
    d1 = d2 + sd
    fwd_G = np.exp(m + v / 2)
    if call:
        return float(np.exp(-r * T) * (fwd_G * N(d1) - K * N(d2)))
    return float(np.exp(-r * T) * (K * N(-d2) - fwd_G * N(-d1)))


def fixed_strike_lookback_call(S, K, T, r, q, sigma, S_max=None):
    """Continuous fixed-strike lookback call (Conze-Viswanathan 1991).

    Haug (2007) section 4.15.2. Payoff max(M_T - K, 0), M_T the running maximum.
    At inception S_max = S. Written for b != 0.
    """
    M = S if S_max is None else S_max
    b = r - q
    sT = sigma * np.sqrt(T)
    a = sigma**2 / (2 * b)
    if K > M:
        d1 = (np.log(S / K) + (b + sigma**2 / 2) * T) / sT
        d2 = d1 - sT
        return float(
            S * np.exp((b - r) * T) * N(d1)
            - K * np.exp(-r * T) * N(d2)
            + S * np.exp(-r * T) * a
            * (-((S / K) ** (-2 * b / sigma**2)) * N(d1 - 2 * b * np.sqrt(T) / sigma)
               + np.exp(b * T) * N(d1))
        )
    e1 = (np.log(S / M) + (b + sigma**2 / 2) * T) / sT
    e2 = e1 - sT
    return float(
        np.exp(-r * T) * (M - K)
        + S * np.exp((b - r) * T) * N(e1)
        - M * np.exp(-r * T) * N(e2)
        + S * np.exp(-r * T) * a
        * (-((S / M) ** (-2 * b / sigma**2)) * N(e1 - 2 * b * np.sqrt(T) / sigma)
           + np.exp(b * T) * N(e1))
    )


def mc_fixed_strike_lookback_call(S, K, T, r, q, sigma, paths=200_000, steps=2000, seed=0):
    """Monte Carlo check of the lookback formula with a Brownian-bridge maximum.

    Sampling the maximum of each step's bridge removes the discrete-monitoring
    bias, so the estimate converges to the continuous price.
    Returns (price, standard_error).
    """
    rng = np.random.default_rng(seed)
    dt = T / steps
    nu = (r - q - sigma**2 / 2) * dt
    sd = sigma * np.sqrt(dt)
    logS = np.full(paths, np.log(S))
    logM = logS.copy()
    for _ in range(steps):
        z = rng.standard_normal(paths)
        nxt = logS + nu + sd * z
        u = rng.random(paths)
        # max of a Brownian bridge between logS and nxt over one step
        bridge_max = 0.5 * (logS + nxt + np.sqrt((nxt - logS) ** 2 - 2 * sd**2 * np.log(u)))
        logM = np.maximum(logM, bridge_max)
        logS = nxt
    payoff = np.exp(-r * T) * np.maximum(np.exp(logM) - K, 0)
    return float(payoff.mean()), float(payoff.std(ddof=1) / np.sqrt(paths))


# --------------------------------------------------------------------------
# Black-Litterman (port of tests/black_litterman_replication/BL_check.ipynb)
# --------------------------------------------------------------------------


def ledoit_wolf_constant_variance(prices: pd.DataFrame, frequency=252) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage towards a scaled identity, as PyPortfolioOpt's default."""
    X = prices.pct_change().dropna().values
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    mu = np.trace(S) / p
    d2 = np.sum(S**2)
    X2 = Xc**2
    b2 = np.sum(X2.T @ X2) / n**2 - d2 / n
    delta = (d2 - 2 * mu * np.trace(S) + p * mu**2) / p
    beta = min(b2 / p, delta)
    kappa = beta / delta
    shrunk = (1 - kappa) * S + kappa * mu * np.eye(p)
    return pd.DataFrame(shrunk * frequency, index=prices.columns, columns=prices.columns)


def sample_cov(prices: pd.DataFrame, frequency=252) -> pd.DataFrame:
    return prices.pct_change().dropna().cov() * frequency


def black_litterman(
    prices: pd.DataFrame,
    spy: pd.Series,
    market_caps: dict,
    rf: float,
    views: dict,
    tau: float = 0.05,
    cov: str = "ledoit_wolf",
):
    """Black-Litterman posterior and long-only max-Sharpe weights, in plain NumPy.

    Same steps as BL_check.ipynb: covariance; delta = (R_m - R_f) / sigma_m^2
    from SPY; Pi = delta * Sigma * w_mkt + R_f; Omega = diag(tau P Sigma P');
    master formula; posterior covariance Sigma + M; max Sharpe by SLSQP,
    cleaned like PyPortfolioOpt's clean_weights().
    """
    tickers = list(prices.columns)
    Sigma = (ledoit_wolf_constant_variance if cov == "ledoit_wolf" else sample_cov)(prices)
    spy_rets = spy.pct_change().dropna()
    delta = (spy_rets.mean() * 252 - rf) / (spy_rets.var() * 252)
    caps = pd.Series(market_caps)[tickers]
    w_mkt = caps / caps.sum()
    Sig = Sigma.values
    pi = delta * Sig @ w_mkt.values + rf

    K = len(views)
    P = np.zeros((K, len(tickers)))
    for i, t in enumerate(views):
        P[i, tickers.index(t)] = 1.0
    Q = np.array(list(views.values()))
    Omega = np.diag(np.diag(tau * P @ Sig @ P.T))

    inv_tS = np.linalg.inv(tau * Sig)
    M = np.linalg.inv(inv_tS + P.T @ np.linalg.inv(Omega) @ P)
    post = M @ (inv_tS @ pi + P.T @ np.linalg.inv(Omega) @ Q)
    post_cov = Sig + M

    def neg_sharpe(w):
        return -(w @ post - rf) / np.sqrt(w @ post_cov @ w)

    n = len(tickers)
    res = minimize(
        neg_sharpe,
        np.ones(n) / n,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w = pd.Series(res.x, index=tickers)
    w = w.where(w.abs() >= 1e-4, 0.0).round(4)
    ret = float(w.values @ post)
    vol = float(np.sqrt(w.values @ post_cov @ w.values))
    return {
        "delta": float(delta),
        "prior_returns": dict(zip(tickers, pi)),
        "posterior_returns": dict(zip(tickers, post)),
        "weights": w.to_dict(),
        "expected_return": ret,
        "volatility": vol,
        "sharpe": (ret - rf) / vol,
    }
