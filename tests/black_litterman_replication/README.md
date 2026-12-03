# Black-Litterman replication

This folder checks that the Black-Litterman results produced by
[PyPortfolioOpt](https://pyportfolioopt.readthedocs.io/en/latest/BlackLitterman.html)
can be reproduced with plain NumPy/pandas code.

The run was undertaken on December 3, 2026. Data downloaded is saved
in the `data` folder. 

## Contents

| File | Purpose |
|---|---|
| `BlackLitterman.ipynb` | Reference run using the PyPortfolioOpt library. Downloads data from yfinance (AAPL, MSFT, GOOG, META, NVDA, plus SPY and `^IRX`), builds the Ledoit-Wolf covariance, market-implied prior returns, applies the views (NVDA 15%, AAPL 8%, MSFT 3%, τ = 0.05), and computes posterior returns/covariance and the max-Sharpe portfolio. The last cells save the downloaded data to `data/` and pretty-print the `result` dictionary. |
| `BL_check.ipynb` | Step-by-step re-implementation of the same calculation without the library's Black-Litterman code. After each step it displays the intermediate variables and checks them against PyPortfolioOpt with `np.allclose`. |
| `data/` | Data saved by `BlackLitterman.ipynb` (`prices.csv`, `market_prices.csv`, `yfinance_meta.json`) so `BL_check.ipynb` runs on exactly the same inputs without calling yfinance. |

## Steps replicated in `BL_check.ipynb`

1. Ledoit-Wolf shrunk covariance Σ (annualised)
2. Market-implied risk aversion δ = (R_m − R_f) / σ_m²
3. Market weights and prior returns Π = δΣw_mkt + R_f
4. View vector Q and picking matrix P
5. View uncertainty Ω = diag(τPΣPᵀ)
6. Posterior returns, E(R) = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹Π + PᵀΩ⁻¹Q] (plus the equivalent linear-solve form the library uses)
7. Posterior covariance, Σ + [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹
8. Summary table and assertions
9. Max-Sharpe long-only weights (SciPy SLSQP), with portfolio return, volatility and Sharpe ratio

Steps 1-7 match PyPortfolioOpt to numerical precision. The optimal weights and performance in
step 9 match to within 1e-3, because the library solves a convex reformulation of the problem
while the notebook minimises the negative Sharpe ratio directly.

## Running

1. Run `BlackLitterman.ipynb` first (needs network access). It writes `data/`.
   If a yfinance call fails, the notebook falls back to simulated prices or equal market caps and
   records this in `data_source`. Check that field before trusting the numbers.
2. Run `BL_check.ipynb`. It reads `data/` and should end with
   `All checks passed` and a final comparison of weights and performance.

Requires `numpy`, `pandas`, `scipy`, `yfinance` and `PyPortfolioOpt`.
