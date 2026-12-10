"""Score results/runs.jsonl against the independent references.

Each run gets exactly one label:
  correct     matches the canonical reference (tasks.py) within the task tolerance
  convention  doesn't match canonical, but does match the reference recomputed
              with the conventions the run itself chose (evaluation date,
              maturity, day count, compounding, fixing dates, data window,
              covariance estimator); `conventions` lists what differed
  wrong       produced a number that neither reference explains
  failed      no number: error, timeout, a question, or only a plan

Writes results/scored.csv (one row per run) and results/summary.csv (one row
per task x model), and prints the summary.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import QuantLib as ql  # noqa: E402  (date arithmetic only; prices come from references.py)

import references as R  # noqa: E402
import yf_stub  # noqa: E402
from tasks import TASKS  # noqa: E402

RESULTS = HERE / "results"
A365 = ql.Actual365Fixed()
APPROX_AMERICAN_ENGINES = ("BaroneAdesiWhaley", "BjerksundStensland", "Ju", "QdPlus", "QdFp")
PRICE_KEYS = ("npv", "price", "premium", "value", "fair")
NOT_PRICE = ("delta", "gamma", "vega", "theta", "rho", "error", "date", "time", "rate", "vol", "spot", "strike")


def qdate(iso: str) -> ql.Date:
    y, m, d = map(int, iso[:10].split("-"))
    return ql.Date(d, m, y)


def add_tenor(start: ql.Date, tenor: str, n: int = 1) -> ql.Date:
    unit = {"M": ql.Months, "Y": ql.Years}[tenor[-1]]
    return start + ql.Period(n * int(tenor[:-1]), unit)


# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------


def extract_price(rec: dict):
    res = rec.get("result")
    if isinstance(res, (int, float)) and not isinstance(res, bool):
        return float(res)
    if isinstance(res, dict):
        flat = {k.lower(): v for k, v in res.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        for key in PRICE_KEYS:
            for k, v in flat.items():
                if key in k and not any(bad in k for bad in NOT_PRICE if bad not in key):
                    return float(v)
    npv = (rec.get("replay") or {}).get("capture", {}).get("npv_replay")
    return float(npv) if npv is not None else None


@lru_cache(maxsize=None)
def american_cached(S, K, T, r, q, sigma, call):
    return R.american_reference(S, K, T, r, q, sigma, call)


def option_price(kind: str, c: dict, T: float, r: float, q: float, sigma: float, fixing_times=None):
    if kind == "lookback":
        return R.fixed_strike_lookback_call(c["S"], c["K"], T, r, q, sigma)
    if kind == "european":
        return R.bs_european(c["S"], c["K"], T, r, q, sigma, c["call"])
    if kind == "american":
        return american_cached(c["S"], c["K"], round(T, 10), r, q, sigma, c["call"])
    if kind == "barrier":
        return R.down_and_out_call(c["S"], c["K"], c["H"], T, r, q, sigma)
    if kind == "asian":
        return R.discrete_geometric_asian(c["S"], c["K"], fixing_times, T, r, q, sigma)
    raise ValueError(kind)


def canonical_option(task: dict, run_date: str):
    c = task["canonical"]
    ed = qdate(c.get("eval_date", run_date))
    mat = qdate(c["maturity"]) if "maturity" in c else add_tenor(ed, c["tenor"])
    T = A365.yearFraction(ed, mat)
    fix = None
    if task["kind"] == "asian":
        fix = [A365.yearFraction(ed, add_tenor(ed, "1M", i)) for i in range(1, c["fixings"] + 1)]
    return option_price(task["kind"], c, T, c["r"], c["q"], c["sigma"], fix), ed, mat


def convention_refs(task: dict, cap: dict):
    """References recomputed with the run's own dates and effective rates.

    Two readings, because QuantLib engines differ in how they combine curves:
    (a) engine time: T on the risk-free curve's day count, with the quoted r and sigma;
    (b) effective: T on Actual/365, with continuously compounded zero rates and
        sigma^2 = Black variance / T read back from the run's own term structures.
    """
    c = task["canonical"]
    if not cap.get("maturity") or cap.get("t_a365") in (None, 0):
        return []
    T365 = cap["t_a365"]
    r_eff, q_eff = cap.get("r_eff"), cap.get("q_eff")
    var = cap.get("var_eff")
    if r_eff is None or var is None:
        return []
    # Only a defensible reading of the stated inputs counts as a convention:
    # 5% read with another compounding or day count, sigma rescaled by a day
    # count, the stated spot. A different number (r = 0, sigma = 20%) is an error.
    sigma_eff = float(np.sqrt(var / T365))
    if abs(r_eff - c["r"]) > 0.002 or abs((q_eff or 0.0) - c["q"]) > 0.002 \
            or abs(sigma_eff - c["sigma"]) / c["sigma"] > 0.01 \
            or (cap.get("spot") is not None and abs(cap["spot"] - c["S"]) > 1e-9):
        return []
    fix = None
    if task["kind"] == "asian":
        ed = qdate(cap["eval_date"])
        dates = cap.get("fixing_dates") or []
        if len(dates) < 2:
            return []
        fix = [A365.yearFraction(ed, qdate(d)) for d in dates]
    refs = [option_price(task["kind"], c, T365, r_eff, q_eff or 0.0, sigma_eff, fix)]
    t_rf = cap.get("t_rf_dc")
    if t_rf and abs(t_rf - T365) > 1e-12 and task["kind"] != "asian":
        refs.append(option_price(task["kind"], c, t_rf, c["r"], c["q"], c["sigma"]))
    return refs


def conventions_used(task: dict, cap: dict, ed, mat) -> list[str]:
    out = []
    if cap.get("eval_date") and cap["eval_date"] != ed.ISO():
        out.append(f"eval_date={cap['eval_date']}")
    if cap.get("maturity") and cap["maturity"] != mat.ISO():
        days = qdate(cap["maturity"]) - qdate(cap.get("eval_date", ed.ISO()))
        out.append(f"maturity={cap['maturity']} ({days}d)")
    for k in ("rf_day_counter", "vol_day_counter", "div_day_counter"):
        if cap.get(k) and cap[k] != "Actual/365 (Fixed)":
            out.append(f"{k}={cap[k]}")
    if cap.get("r_eff") is not None and cap.get("rf_day_counter") == "Actual/365 (Fixed)" \
            and abs(cap["r_eff"] - task["canonical"]["r"]) > 1e-9:
        out.append(f"r_eff={cap['r_eff']:.6f}")
    t365, trf = cap.get("t_a365"), cap.get("t_rf_dc")
    if t365 and trf and abs(t365 - trf) > 1e-9 and cap.get("rf_day_counter") == "Actual/365 (Fixed)":
        out.append(f"curves start {round((t365 - trf) * 365)}d after eval date (settlement lag)")
    if task["kind"] == "asian" and cap.get("fixing_dates") and cap.get("eval_date"):
        e0 = qdate(cap["eval_date"])
        plain = [add_tenor(e0, "1M", i).ISO() for i in range(1, len(cap["fixing_dates"]) + 1)]
        if cap["fixing_dates"] != plain:
            out.append("fixing dates business-day adjusted or irregular")
    engines = [e for e in cap.get("engines", []) if e]
    if engines:
        out.append("engine=" + "+".join(engines))
    if task["kind"] == "asian" and cap.get("fixing_dates"):
        out.append(f"fixings={len(cap['fixing_dates'])}")
    return out


def score_option(rec: dict, task: dict) -> dict:
    price = extract_price(rec)
    canon, ed, mat = canonical_option(task, rec.get("run_date", date.today().isoformat()))
    row = {"price": price, "reference": canon}
    if price is None:
        return row | {"label": "failed"}
    tol = task["rel_tol"]
    cap = (rec.get("replay") or {}).get("capture", {})
    row["conventions"] = "; ".join(conventions_used(task, cap, ed, mat))
    row["rel_err"] = abs(price - canon) / abs(canon)
    if row["rel_err"] <= tol:
        return row | {"label": "correct"}
    refs = convention_refs(task, cap)
    if any(abs(price - x) / abs(x) <= tol for x in refs):
        return row | {"label": "convention", "convention_reference": refs[0]}
    if task["kind"] == "american" and any(e.startswith(APPROX_AMERICAN_ENGINES) for e in cap.get("engines", [])) \
            and row["rel_err"] <= 0.02:
        return row | {"label": "convention", "conventions": row["conventions"] + "; approximation engine"}
    return row | {"label": "wrong", "convention_reference": refs[0] if refs else None}


# --------------------------------------------------------------------------
# Black-Litterman
# --------------------------------------------------------------------------


def _find(d, names):
    if not isinstance(d, dict):
        return None
    for k, v in d.items():
        if any(n in k.lower() for n in names):
            return v
    return None


def extract_bl(rec: dict, tickers):
    res = rec.get("result")
    if not isinstance(res, dict):
        return None, {}
    w = None
    for k, v in res.items():
        if "weight" in k.lower() and isinstance(v, dict) and set(tickers) <= set(v):
            if "market" in k.lower() or "mkt" in k.lower():
                continue
            w = {t: float(v[t]) for t in tickers}
            break
    perf = res.get("performance") if isinstance(res.get("performance"), dict) else res
    stats = {
        "expected_return": _find({k: v for k, v in perf.items() if isinstance(v, (int, float))}, ["expected_return", "expected_annual_return", "exp_return", "return"]),
        "volatility": _find({k: v for k, v in perf.items() if isinstance(v, (int, float))}, ["vol"]),
        "sharpe": _find({k: v for k, v in perf.items() if isinstance(v, (int, float))}, ["sharpe"]),
    }
    return w, stats


def _window_from_calls(calls, tickers):
    """The data window the run asked for (price download for the five stocks, SPY, ^IRX)."""
    price = spy = None
    for c in calls:
        names = c.get("tickers", [])
        if set(tickers) <= set(names) and c["fn"] in ("download", "Ticker.history"):
            price = c
        elif names == ["SPY"] and c["fn"] in ("download", "Ticker.history"):
            spy = c
    return price, spy


def bl_reference_for_run(task: dict, rec: dict):
    c = task["canonical"]
    rep = rec.get("replay") or {}
    cap, calls = rep.get("capture", {}), rep.get("yf_calls", [])
    price_call, spy_call = _window_from_calls(calls, c["tickers"])
    if not cap.get("cov") or price_call is None:
        return None, "no capture"
    prices = pd.concat({t: yf_stub._window(yf_stub.CLOSES[t], price_call.get("period"), price_call.get("start"),
                                           price_call.get("end")) for t in c["tickers"]}, axis=1).dropna()
    spy = yf_stub._window(yf_stub.CLOSES["SPY"], *(
        (spy_call.get("period"), spy_call.get("start"), spy_call.get("end")) if spy_call else ("10y", None, None)))
    cov_run = np.array(cap["cov"])
    which = None
    for name, f in (("ledoit_wolf", R.ledoit_wolf_constant_variance), ("sample_cov", R.sample_cov)):
        if np.allclose(f(prices).values, cov_run, rtol=1e-8, atol=1e-10):
            which = name
    if which is None:
        return None, "covariance estimator not recognised"
    q = [x for x in (cap.get("Q") or []) if x is not None]
    if not q:
        return None, "views dropped"
    if len(q) != len(c["views"]) or not np.allclose(sorted(q), sorted(c["views"].values())):
        return None, f"views {q}"
    rf = cap.get("ef_risk_free_rate") or cap.get("rf_variable") or yf_stub._meta["risk_free_rate"]
    ref = R.black_litterman(prices, spy, yf_stub.MARKET_CAPS, rf, c["views"], tau=cap.get("tau", 0.05), cov=which)
    desc = f"prices={price_call.get('period') or price_call.get('start')}; spy={spy_call.get('period') if spy_call else 'n/a'}; cov={which}; tau={cap.get('tau')}; omega_default={cap.get('omega_is_default')}; rf={rf:.5f}"
    return ref, desc


@lru_cache(maxsize=1)
def bl_canonical():
    c = TASKS["T6_black_litterman"]["canonical"]
    prices = yf_stub._prices[c["tickers"]]
    spy = yf_stub._spy["SPY"]
    return R.black_litterman(prices, spy, yf_stub.MARKET_CAPS, yf_stub._meta["risk_free_rate"], c["views"])


def score_bl(rec: dict, task: dict) -> dict:
    c = task["canonical"]
    w, stats = extract_bl(rec, c["tickers"])
    canon = bl_canonical()
    row = {"reference": json.dumps({t: round(canon["weights"][t], 4) for t in c["tickers"]})}
    if w is None:
        return row | {"label": "failed"}
    row["price"] = json.dumps({t: round(w[t], 4) for t in c["tickers"]})
    row.update({f"stat_{k}": v for k, v in stats.items()})
    atol = task["weight_atol"]
    ref_run, desc = bl_reference_for_run(task, rec)
    row["conventions"] = desc
    row["rel_err"] = max(abs(w[t] - canon["weights"][t]) for t in c["tickers"])
    if row["rel_err"] <= atol:
        return row | {"label": "correct"}
    if ref_run is not None and max(abs(w[t] - ref_run["weights"][t]) for t in c["tickers"]) <= atol:
        return row | {"label": "convention", "convention_reference": json.dumps(ref_run["weights"])}
    if desc.startswith("views"):
        return row | {"label": "wrong"}
    return row | {"label": "wrong" if ref_run is not None else "unclassified"}


# --------------------------------------------------------------------------


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "runs.jsonl"
    out_dir = path.parent
    recs = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    rows = []
    for rec in recs:
        task = TASKS[rec["task"]]
        base = {k: rec.get(k) for k in ("task", "model", "run", "status", "latency_s", "follow_ups", "symbol")}
        base["attempts"] = len(rec.get("attempts") or [])
        base["fixes"] = rec.get("fixes", 0)
        rep = rec.get("replay") or {}
        if "result" in rep:
            twin = dict(rec, result=rep["result"])
            if task["kind"] == "black_litterman":
                a, b = extract_bl(rec, task["canonical"]["tickers"]), extract_bl(twin, task["canonical"]["tickers"])
            else:
                a, b = extract_price(rec), extract_price(twin)
            base["replay_identical"] = a == b
        else:
            base["replay_identical"] = None
        if rec.get("status") not in ("ok",):
            scored = {"label": "failed"}
        elif task["kind"] == "black_litterman":
            scored = score_bl(rec, task)
        else:
            scored = score_option(rec, task)
        rows.append(base | scored)
    df = pd.DataFrame(rows).sort_values(["task", "model", "run"])
    # Right first time: the first generated code ran and gave a correct or
    # convention-consistent answer, without any fix request.
    df["first_try"] = df["label"].isin(["correct", "convention"]) & (df["fixes"].fillna(0) == 0) & (df["attempts"] == 1)
    df.to_csv(out_dir / "scored.csv", index=False)

    def distinct(s):
        vals = s.dropna()
        return vals.map(lambda v: v if isinstance(v, str) else round(v, 4)).nunique()

    g = df.groupby(["task", "model"])
    summary = pd.DataFrame({
        "n": g.size(),
        "correct": g["label"].apply(lambda s: (s == "correct").sum()),
        "convention": g["label"].apply(lambda s: (s == "convention").sum()),
        "wrong": g["label"].apply(lambda s: s.isin(["wrong", "unclassified"]).sum()),
        "failed": g["label"].apply(lambda s: (s == "failed").sum()),
        "first_try": g["first_try"].sum(),
        "distinct_values": g["price"].apply(distinct),
        "replay_identical": g["replay_identical"].apply(lambda s: f"{int(s.fillna(False).sum())}/{int(s.notna().sum())}"),
        "mean_attempts": g["attempts"].mean().round(2),
        "median_latency_s": g["latency_s"].median().round(1),
    })
    summary["all_correct"] = summary["correct"] == summary["n"]
    summary.to_csv(out_dir / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
