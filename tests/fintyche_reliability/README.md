# FinTyche reliability and model-independence study

This folder answers two questions from the JPM editor:

1. **Reliability.** If the paper's examples are run again with identical inputs, does FinTyche produce correct code and correct numbers every time, as judged by independently verified calculations?
2. **Model independence.** QuantLib and PyPortfolioOpt are deterministic. Is the whole agentic workflow also deterministic, across runs and across LLMs?

The run was done on December 6, 2026 with `jupyter_ai_fintyche` 0.1.0, as published in this repository.

## Design

| | |
|---|---|
| **Tasks** | `tasks.py`. T1 and T6 are the paper's two examples, with the prompts copied word for word. T1p is T1 with the evaluation date, maturity date and day count stated. T2–T5 are four further QuantLib problems that the [coggit.com](https://www.coggit.com/freetools) calculators can also price: a European call, an American put, a down-and-out barrier call and a discrete geometric Asian call. |
| **Models** | Claude Sonnet 5.5 and Claude Haiku 5.5, plus the open-weights `gpt-oss-120b` and `gpt-oss-20b`. All are served by Amazon Bedrock at the provider's default temperature, since FinTyche doesn't set one. |
| **Runs** | 10 per task and model, 280 in total. Each run is a fresh process (`run_one.py`) going through the same code path as `fintyche --json --yes`, so no chat history is shared. If FinTyche replies with a plan, the harness answers "run it", as the user does in the paper. If the code raises an error, the harness sends up to two "please fix the error" messages. That is FinTyche's designed recovery path: the agent edits its own code using the error and the real function signatures. |
| **Market data** | T6 fetches live data. The harness binds `yf_stub.py` as `yf` in the sandbox, so every run sees the same frozen December 3, 2026 data that `../black_litterman_replication/` uses. |
| **References** | `references.py` (NumPy/SciPy only) gives closed forms for the lookback, European, barrier and Asian options, a 5000-step CRR tree for the American put, and a port of `BL_check.ipynb` for Black–Litterman. `references.ipynb` checks each against QuantLib (agreement to about 1e-14), against Monte Carlo (lookback) and against coggit. |
| **What a run chose** | After each run, the final generated code is executed again in a fresh sandbox. That shows whether the library gives an identical result, and the objects the code built record its evaluation date, maturity, day counters, effective rates, engine and fixing dates. For T6 it records τ, Ω, the covariance estimator and the data windows requested. |

### Scoring (`score.py`)

Each run gets exactly one label:

- **correct**: matches the canonical reference to 1e-4 relative. The tolerances are 1e-3 for the American put (lattice vs. finite difference) and 1e-3 per weight for Black–Litterman.
- **convention**: doesn't match the canonical reference, but does match the reference recomputed with the run's own conventions. A different evaluation date, how "6 months" became a date, Actual/360, annual compounding of "5%", a settlement lag, business-day-adjusted fixing dates, an analytic approximation engine for the American option, or a sample instead of a Ledoit–Wolf covariance all count. Effective inputs must still be a defensible reading of the prompt. A rate of 0, for example, is scored as **wrong**.
- **wrong**: a number that neither reference explains.
- **failed**: no number came back, even after two fix requests.

## Results

Each cell is correct + convention out of 10 runs. The figure in brackets is how many were right first time, with no fix request; it is shown only where that differs.

| Task | Sonnet 5.5 | Haiku 5.5 | gpt-oss-120b | gpt-oss-20b |
|---|---|---|---|---|
| T1 lookback (paper prompt) | 4+6 | 2+8 | 7+1 (2) | 4+0 (0) |
| T1p lookback, dates pinned | 10+0 | 10+0 | 9+1 (5) | 3+1 (2) |
| T2 European call | 9+1 | 10+0 | 5+3 (0) | 4+5 (5) |
| T3 American put | 10+0 | 10+0 | 3+1 (0) | 1+2 (0) |
| T4 down-and-out call | 7+3 | 9+1 | 7+2 (1) | 4+3 (1) |
| T5 geometric Asian call | 10+0 | 0+10 | 2+2 (1) | 0+0 |
| T6 Black–Litterman (paper prompt) | 7+3 | 4+1 | 4+0 (2) | 0+0 |
| **Total (of 70)** | **57+13, 0 wrong, 0 failed** | **45+20, 0 wrong, 5 failed** | **37+10, 1 wrong, 22 failed** | **16+11, 3 wrong, 40 failed** |

`results/summary.csv` also reports distinct values, mean attempts and latency per cell. `results/scored.csv` has one row per run, including the conventions it used.

### Findings

1. **The library is deterministic.** In all 213 runs that produced code, running that code again gave an identical number.
2. **The workflow is not.** Even the most reliable model gave three different lookback prices for the paper's own prompt: 17.1657, 17.2238 and 17.2818. The cause isn't a pricing error. FinTyche's prompt asks the model to set an evaluation date but doesn't tell it today's date, so the Claude models often *made one up* (e.g. 15 January 2025), and "6 months" from that date is 181 to 186 days. With the dates stated (T1p), both Claude models gave 17.2238 in 20 of 20 runs. Further convention choices seen: Actual/360, annual compounding of 5%, a one- or two-day settlement lag, business-day-adjusted Asian fixings, the Barone-Adesi–Whaley approximation, and a sample instead of a shrunk covariance in Black–Litterman (weights move by up to 1.1 percentage points). Each moves the answer by roughly 0.1–1.3%. All of them are visible in the generated code.
3. **Frontier vs. open-weights models.** Sonnet 5.5 was correct or convention-consistent in 70 of 70 runs, and every run was right first time. `gpt-oss-120b` managed 47 of 70 and `gpt-oss-20b` 27 of 70, most of them only after one or two fix requests. Their failures were mostly calls to QuantLib names that don't exist (`ql.Target`, `ql.TimeUnit.Years`, `BaroneAdesiWhaleyEngine`, `ContinuousFixedLookbackPayoff`) and wrong constructor signatures. Grounding the model in the real docstring makes these errors fail loudly instead of producing a number, but it doesn't prevent them. Out of 280 runs, 4 produced a wrong number with no error, all from gpt-oss. One example: a Black–Litterman portfolio that was 100% NVDA.
4. **Requests can get lost.** In one `gpt-oss-20b` T6 run, the command the model generated from the chat request dropped the user's three views, and the portfolio came out as AAPL and GOOG only. In 5 more runs the model replied in chat and never ran any code.
5. **A FinTyche configuration issue.** All 5 Haiku failures, and 8 of the gpt-oss ones, are model responses cut off at 4,096 output tokens (`finish_reason: length`). The published FinTyche sent no `max_tokens`, so Bedrock's own default applied (LiteLLM adds none). Reasoning tokens count toward that limit. FinTyche now sets `max_tokens` for each call and retries a cut-off reply once at the model's limit; see the re-run below.

### Caveats

- `gpt-oss-20b` was served on Bedrock. It wasn't run locally through Ollama on a MacBook, so this tests the model weights, not that particular deployment.
- References are computed for the run date (December 6, 2026), except for T1p, whose dates are fixed.
- The coggit prices come from `coggit/fetch_coggit.py`, which submits the study's inputs to each coggit calculator and saves what it returns in `coggit/coggit_values.json` (fetched December 9, 2026). Under coggit's own conventions they agree with our calculations to about 1e-13: the European call, the down-and-out call, and the geometric Asian call with equal 1/12-year fixing steps. Coggit's American put (10.6193) is the Barone-Adesi–Whaley approximation, about 0.2% below the 5000-step lattice reference (10.6416). Coggit has no lookback calculator.

## Re-run with the improved FinTyche

The failures above led to four changes on branch `feat/snippet-checks-autofix`:

- When generated code fails because it uses a library name that doesn't exist, the error lists every unknown library name in the code at once, with the closest real names (`snippet_checks.py`).
- When a constructor call fails, the fix request includes every overload of the constructor and how to build its argument types (`quantlib_tools.signature_help`).
- Each kind of call sets `max_tokens` (16,384 for code and chat, 4,096 for short calls, capped at the model's limit), and a reply cut off anyway is retried once at the model's limit.
- In auto mode, failed code is fixed and re-run up to two times without waiting for the user (`FINTYCHE_MAX_AUTO_FIXES`).

On December 9, 2026 we repeated the study for the three models that had failures, with `FINTYCHE_EVAL_VARIANT=checks+autofix`: FinTyche's own defaults and its automatic fixes, and no fix requests from the harness. The fix budget is the same as before (two), but FinTyche now spends it itself. Results are in `results_v3/`.

| Task | Haiku 5.5 | gpt-oss-120b | gpt-oss-20b |
|---|---|---|---|
| T1 lookback (paper prompt) | 2+8 | 9+0 (4) | 3+2 (1) |
| T1p lookback, dates pinned | 10+0 | 7+0 (5) | 5+1 (1) |
| T2 European call | 9+1 | 8+0 (1) | 5+4 (7) |
| T3 American put | 9+1 | 6+4 (0) | 0+2 (0) |
| T4 down-and-out call | 8+2 | 9+1 (3) | 3+4 (3) |
| T5 geometric Asian call | 2+8 | 4+3 (0) | 0+1 (0) |
| T6 Black–Litterman (paper prompt) | 8+2 | 4+1 (3) | 1+0 (0) |
| **Total (of 70)** | **48+22, 0 wrong, 0 failed** | **47+9, 0 wrong, 14 failed** | **17+14, 2 wrong, 37 failed** |

Before and after, of 70 runs:

| | Haiku 5.5 | gpt-oss-120b | gpt-oss-20b |
|---|---|---|---|
| Correct or convention-consistent | 65 → 70 | 47 → 56 | 27 → 31 |
| Wrong number | 0 → 0 | 1 → 0 | 3 → 2 |
| Failed | 5 → 0 | 22 → 14 | 40 → 37 |
| Right first time | 65 → 70 | 11 → 16 | 8 → 12 |

- Haiku now matches Sonnet: 70 of 70, all right first time. Its five earlier failures were all cut-off replies.
- The gpt-oss models fail less often, but `gpt-oss-20b` still fails in more than half of its runs, mostly on the American put, the Asian call and Black–Litterman. Two of its Black–Litterman runs returned a wrong number.
- All 159 runs that produced code gave an identical number when the code was run again.

## Running

```bash
pip install -e ".[test]" scipy nbconvert ipykernel   # from the repository root
export AWS_REGION_NAME=us-west-2                       # Bedrock credentials in the environment
cd tests/fintyche_reliability
python run_matrix.py --runs 10 --workers 6             # writes results/runs.jsonl; resumable
FINTYCHE_EVAL_VARIANT=checks+autofix python run_matrix.py --runs 10 \
    --models haiku-5.5 gpt-oss-120b gpt-oss-20b --out results_v3/runs.jsonl   # the re-run
python score.py                                        # writes results/scored.csv and results/summary.csv
python score.py results_v3/runs.jsonl                  # the same for the re-run
jupyter nbconvert --to notebook --execute references.ipynb
```

`python run_one.py --task T1_lookback --model sonnet-5.5` runs a single episode and prints its JSON record.
