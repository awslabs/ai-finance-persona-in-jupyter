"""The tasks in the reliability study and their canonical specifications.

T1 and T6 are the paper's two examples, with the prompts copied word for word.
T1p is T1 with the dates and day count stated, which tells us whether
variation in T1 comes from the ambiguity of "6 months" or from the model.
T2-T5 add four standard QuantLib problems that coggit.com can also price.
T2-T5 use a one-year maturity: under Actual/365 Fixed it is exactly T = 1.0
from a December 2026 start, which is also what coggit's "Term (years)" field
takes.

`canonical` holds the inputs and conventions the reference uses by default.
The scorer recomputes the reference with the conventions a run actually chose
(evaluation date, maturity, day count, fixing dates) to tell a convention
difference apart from an error.
"""

LOOKBACK = dict(S=100.0, K=102.0, r=0.05, q=0.0, sigma=0.30, tenor="6M", day_count="Actual/365 (Fixed)")

TASKS = {
    "T1_lookback": dict(
        kind="lookback",
        prompt=(
            "/quantlib-run ContinuousFixedLookbackOption price a lookback call option with a maturity "
            "of 6 months, with a current stock price of 100, strike of 102, risk free rate 0.05, "
            "volatility 0.30, no dividends"
        ),
        canonical=LOOKBACK,
        rel_tol=1e-4,
    ),
    "T1p_lookback_pinned": dict(
        kind="lookback",
        prompt=(
            "/quantlib-run ContinuousFixedLookbackOption price a lookback call option. Evaluation date "
            "3 December 2026, maturity date 3 June 2027, Actual/365 Fixed day count for all curves, "
            "current stock price 100, strike 102, risk free rate 0.05, volatility 0.30, no dividends"
        ),
        canonical=dict(LOOKBACK, eval_date="2026-12-03", maturity="2027-06-03"),
        rel_tol=1e-4,
    ),
    "T2_european": dict(
        kind="european",
        prompt=(
            "/quantlib-run VanillaOption price a European call option with a maturity of 1 year, "
            "stock price 100, strike 105, risk free rate 5%, dividend yield 2%, volatility 25%"
        ),
        canonical=dict(S=100.0, K=105.0, r=0.05, q=0.02, sigma=0.25, tenor="1Y", call=True),
        rel_tol=1e-4,
        coggit="european_option_pricing.html",
    ),
    "T3_american": dict(
        kind="american",
        prompt=(
            "/quantlib-run VanillaOption price an American put option with a maturity of 1 year, "
            "stock price 100, strike 105, risk free rate 5%, no dividends, volatility 25%"
        ),
        canonical=dict(S=100.0, K=105.0, r=0.05, q=0.0, sigma=0.25, tenor="1Y", call=False),
        # Lattice and finite-difference engines converge to the same value; the
        # analytic approximations (Barone-Adesi-Whaley, Bjerksund-Stensland)
        # differ by up to ~1.3% and are scored as a method (convention) choice.
        rel_tol=1e-3,
        coggit="american_option_pricing.html",
    ),
    "T4_barrier": dict(
        kind="barrier",
        prompt=(
            "/quantlib-run BarrierOption price a down-and-out barrier call option with a maturity of 1 year, "
            "stock price 100, strike 100, barrier 90, no rebate, risk free rate 5%, no dividends, "
            "volatility 25%, continuously monitored barrier"
        ),
        canonical=dict(S=100.0, K=100.0, H=90.0, r=0.05, q=0.0, sigma=0.25, tenor="1Y"),
        rel_tol=1e-4,
        coggit="barrier_option_pricing.html",
    ),
    "T5_asian": dict(
        kind="asian",
        prompt=(
            "/quantlib-run DiscreteAveragingAsianOption price a geometric average price Asian call option "
            "with a maturity of 1 year and 12 monthly averaging dates, the first one month from today and "
            "the last at maturity, stock price 100, strike 100, risk free rate 5%, no dividends, volatility 25%"
        ),
        canonical=dict(S=100.0, K=100.0, r=0.05, q=0.0, sigma=0.25, tenor="1Y", fixings=12),
        rel_tol=1e-4,
        coggit="geometric_asian_option_prices.html",
    ),
    "T6_black_litterman": dict(
        kind="black_litterman",
        prompt=(
            "Give me the best risk adjusted mix of AAPL, MSFT, GOOG, META, and NVDA. I think NVDA will "
            "return 15% this year, AAPL 8%, and MSFT only 3%. Factor my views in against what the "
            "market's already pricing."
        ),
        canonical=dict(
            tickers=["AAPL", "MSFT", "GOOG", "META", "NVDA"],
            views={"NVDA": 0.15, "AAPL": 0.08, "MSFT": 0.03},
            tau=0.05,
            cov="ledoit_wolf",
            price_period="2y",
            spy_period="10y",
        ),
        weight_atol=1e-3,
    ),
}

MODELS = {
    "sonnet-5.5": "bedrock/us.anthropic.claude-sonnet-5-5",
    "haiku-5.5": "bedrock/us.anthropic.claude-haiku-5-5",
    "gpt-oss-120b": "bedrock/openai.gpt-oss-120b-1:0",
    "gpt-oss-20b": "bedrock/openai.gpt-oss-20b-1:0",
}
