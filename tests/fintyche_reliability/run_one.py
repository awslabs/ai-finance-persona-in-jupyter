"""Run one FinTyche episode for one task and model, and print one JSON record.

Each run is its own process (see `run_matrix.py`), so there is no chat history,
cached state or QuantLib global evaluation date shared between runs.

What it does:
1. Binds `yf_stub` as `yf` in FinTyche's sandbox, so data-driven tasks see the
   frozen December 3, 2026 market data.
2. Sends the task prompt through the same code path as `fintyche --json --yes`
   (`cli.TerminalAgent` in auto mode). If FinTyche ends its turn with a plan or
   a question instead of running code, it replies "run it", as the user does in
   the paper (at most twice).
3. Re-executes the final generated code in a fresh sandbox namespace and:
   - checks that the re-run gives the same `result` (library determinism);
   - reads the conventions the code actually used from the objects it built
     (evaluation date, maturity, day counters, effective rates, engines,
     fixing dates; for Black-Litterman: tau, Omega, covariance, data windows).

Usage: python run_one.py --task T1_lookback --model sonnet-5.5 --run 0
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import QuantLib as ql  # noqa: E402

import yf_stub  # noqa: E402
from tasks import MODELS, TASKS  # noqa: E402
from jupyter_ai_fintyche import cli, pyportfolioopt_tools, quantlib_tools  # noqa: E402

MAX_FOLLOW_UPS = 2
# Which FinTyche behaviour is being measured:
#   "userfix" (default): no automatic fixes and no max_tokens sent, as in the
#     published 0.1.0 build; the harness asks for up to 2 fixes itself, as the
#     published study did. The checks added since 0.1.0 (unknown names, quoted
#     syntax errors, constructor help) still run: to measure 0.1.0 itself, run
#     the harness against that release.
#   "checks+autofix": FinTyche's own defaults (automatic fixes, per-call
#     max_tokens) and no harness fixes.
# Either way a task gets at most three runs unless the env vars below say otherwise.
VARIANT = os.environ.get("FINTYCHE_EVAL_VARIANT", "userfix")
if VARIANT == "userfix":
    os.environ.setdefault("FINTYCHE_MAX_AUTO_FIXES", "0")
    os.environ.setdefault("FINTYCHE_MAX_TOKENS", "0")  # send no max_tokens, as 0.1.0 did
# "Please fix it" messages the harness sends after a failed run.
MAX_FIXES = int(
    os.environ.get("FINTYCHE_EVAL_USER_FIXES", "2" if VARIANT == "userfix" else "0")
)
FIX_MESSAGE = "That failed. Please fix the error and run it again."


def jsonable(x, depth=0):
    """Best-effort conversion of a snippet's `result` to JSON."""
    if depth > 6:
        return repr(x)
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else repr(x)
    if isinstance(x, pd.Series):
        return {str(k): jsonable(v, depth + 1) for k, v in x.items()}
    if isinstance(x, pd.DataFrame):
        return {str(c): jsonable(x[c], depth + 1) for c in x.columns}
    if isinstance(x, np.ndarray):
        return [jsonable(v, depth + 1) for v in x.tolist()]
    if isinstance(x, dict):
        return {str(k): jsonable(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v, depth + 1) for v in x]
    if isinstance(x, ql.Date):
        return x.ISO()
    return repr(x)


def patch_market_data():
    quantlib_tools._load_yfinance = lambda: yf_stub
    pyportfolioopt_tools._load_yfinance = lambda: yf_stub


def sandbox_namespace(backend: str) -> dict:
    """The namespace FinTyche's `run_snippet` builds, kept so we can inspect it."""
    if backend == "quantlib":
        ns = {"__builtins__": quantlib_tools._SAFE_BUILTINS, "ql": ql, "QuantLib": ql}
    else:
        ns = pyportfolioopt_tools._base_namespace()
    ns.update(np=np, pd=pd, yf=yf_stub)
    return ns


def _try(f, default=None):
    try:
        return f()
    except Exception:
        return default


def capture_quantlib(ns: dict, code: str) -> dict:
    values = list(ns.values())
    out = {"eval_date": ql.Settings.instance().evaluationDate.ISO()}
    options = [v for v in values if isinstance(v, ql.Option)]
    if options:
        o = options[-1]
        out["option_class"] = type(o).__name__
        out["maturity"] = _try(lambda: o.exercise().lastDate().ISO())
        out["exercise_dates"] = _try(lambda: [d.ISO() for d in o.exercise().dates()])
        out["npv_replay"] = _try(lambda: float(o.NPV()))
    procs = [v for v in values if isinstance(v, ql.GeneralizedBlackScholesProcess)]
    if procs:
        p = procs[-1]
        out["process_class"] = type(p).__name__
        out["spot"] = _try(lambda: float(p.x0()))
        out["rf_day_counter"] = _try(lambda: p.riskFreeRate().dayCounter().name())
        out["div_day_counter"] = _try(lambda: p.dividendYield().dayCounter().name())
        out["vol_day_counter"] = _try(lambda: p.blackVolatility().dayCounter().name())
        mat = _try(lambda: options[-1].exercise().lastDate()) if options else None
        if mat is not None:
            dc = ql.Actual365Fixed()
            out["r_eff"] = _try(lambda: p.riskFreeRate().zeroRate(mat, dc, ql.Continuous).rate())
            out["q_eff"] = _try(lambda: p.dividendYield().zeroRate(mat, dc, ql.Continuous).rate())
            out["vol_eff"] = _try(lambda: p.blackVolatility().blackVol(mat, 100.0))
            out["var_eff"] = _try(lambda: p.blackVolatility().blackVariance(mat, 100.0))
            out["t_a365"] = _try(lambda: dc.yearFraction(ql.Settings.instance().evaluationDate, mat))
            out["t_rf_dc"] = _try(lambda: p.riskFreeRate().timeFromReference(mat))
    out["engines"] = sorted({type(v).__name__ for v in values if type(v).__name__.endswith("Engine")}
                            | set(re.findall(r"\b(?:ql|QuantLib)\.(\w+Engine)\b", code)))
    date_lists = [v for v in values if isinstance(v, (list, tuple, ql.DateVector)) and len(v) >= 2
                  and all(isinstance(d, ql.Date) for d in v)]
    if date_lists:
        out["fixing_dates"] = [d.ISO() for d in max(date_lists, key=len)]
    out["day_counters_named"] = sorted({v.name() for v in values if isinstance(v, ql.DayCounter)})
    return out


def capture_pypfopt(ns: dict) -> dict:
    import pypfopt

    values = list(ns.values())
    out = {}
    bls = [v for v in values if isinstance(v, pypfopt.BlackLittermanModel)]
    if bls:
        bl = bls[-1]
        out["tau"] = float(bl.tau)
        out["omega_diag"] = [float(x) for x in np.diag(bl.omega)]
        out["omega_is_default"] = bool(np.allclose(bl.omega, np.diag(np.diag(bl.tau * bl.P @ bl.cov_matrix @ bl.P.T))))
        out["tickers"] = list(bl.tickers)
        out["cov"] = np.asarray(bl.cov_matrix).tolist()
        out["pi"] = _try(lambda: np.asarray(bl.pi).ravel().tolist())
        out["Q"] = np.asarray(bl.Q).ravel().tolist()
        out["P"] = np.asarray(bl.P).tolist()
        out["risk_aversion"] = _try(lambda: float(bl.risk_aversion))
    efs = [v for v in values if isinstance(v, pypfopt.EfficientFrontier)]
    if efs:
        ef = efs[-1]
        out["ef_weights"] = _try(lambda: dict(zip(ef.tickers, map(float, ef.weights))))
        out["ef_risk_free_rate"] = _try(lambda: float(ef._risk_free_rate))
    for name in ("RF", "rf", "risk_free_rate", "risk_free"):
        if isinstance(ns.get(name), (float, int, np.floating)):
            out["rf_variable"] = float(ns[name])
            break
    return out


def replay(code: str, backend: str) -> dict:
    ns = sandbox_namespace(backend)
    n_before = len(yf_stub.CALLS)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, ns)  # noqa: S102 - same restricted builtins as FinTyche
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    out = {"result": jsonable(ns.get("result")), "yf_calls": yf_stub.CALLS[n_before:]}
    out["capture"] = capture_quantlib(ns, code) if backend == "quantlib" else capture_pypfopt(ns)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--model", required=True, help="a key of tasks.MODELS or a LiteLLM model id")
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()

    task = TASKS[args.task]
    model_id = MODELS.get(args.model, args.model)
    patch_market_data()
    record = {
        "task": args.task,
        "model": args.model,
        "model_id": model_id,
        "run": args.run,
        "started": datetime.now(timezone.utc).isoformat(),
        "run_date": datetime.now().date().isoformat(),
        "prompt": task["prompt"],
        "follow_ups": 0,
        "fixes": 0,
        "variant": VARIANT,
        "max_user_fixes": MAX_FIXES,
        "max_tokens_setting": os.environ.get("FINTYCHE_MAX_TOKENS"),  # None: per call
    }
    t0 = time.time()
    with tempfile.TemporaryDirectory() as workdir, contextlib.redirect_stdout(sys.stderr):
        agent = cli.TerminalAgent(model_id, cli._MODE_AUTO, workdir, quiet=True)
        record["max_auto_fixes"] = agent._max_auto_fixes  # the value in effect
        runs, messages, replies, notices = [], [], [], []

        def turn(runner, text):
            cli._handle(runner, agent, text)
            runs.extend(agent.runs)
            messages.extend(agent.messages)
            replies.extend(agent.replies)
            notices.extend(agent.notices)

        try:
            with asyncio.Runner() as runner:
                turn(runner, task["prompt"])
                while not agent.runs and agent.awaiting_answer and record["follow_ups"] < MAX_FOLLOW_UPS:
                    record["follow_ups"] += 1
                    turn(runner, "run it")
                # FinTyche's recovery path: the user asks for a fix and the agent
                # edits its pinned code, given the error and the real signatures.
                while runs and runs[-1].error and record["fixes"] < MAX_FIXES:
                    record["fixes"] += 1
                    n_before = len(runs)
                    turn(runner, FIX_MESSAGE)
                    if len(runs) == n_before:  # the fix request produced no run
                        break
            summary = cli.summarize(agent, task["prompt"])
            if runs:  # describe the episode by its last run, not just the last turn
                summary["status"] = "error" if runs[-1].error else "ok"
        except Exception as e:
            summary = {"status": "failed", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    record["latency_s"] = round(time.time() - t0, 2)
    record["status"] = summary.get("status")
    record["error"] = summary.get("error")
    record["question"] = summary.get("question")
    record["attempts"] = [
        {"backend": r.backend, "name": r.name, "code": r.code, "error": r.error, "result": jsonable(r.result)}
        for r in runs
    ]
    record["messages_tail"] = [m[-2000:] for m in messages[-3:]]
    record["notices"] = notices
    record["replies_tail"] = [m[-2000:] for m in replies[-2:]]
    final = runs[-1] if runs and runs[-1].error is None else None
    if final is not None:
        record["backend"] = final.backend
        record["symbol"] = final.name
        record["code"] = final.code
        record["result"] = jsonable(final.result)
        record["replay"] = replay(final.code, final.backend)
        record["replay"]["identical"] = record["replay"].get("result") == record["result"]
    print(json.dumps(record, default=repr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
