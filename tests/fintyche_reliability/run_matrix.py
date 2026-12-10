"""Run every task x model x repetition, one fresh process per run.

Results are appended to results/runs.jsonl, one JSON record per line. The run
can be resumed: (task, model, run) cells already in the file are skipped.

    python run_matrix.py --runs 10                     # full study
    python run_matrix.py --runs 2 --tasks T1_lookback  # pilot
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tasks import MODELS, TASKS  # noqa: E402

OUT = HERE / "results" / "runs.jsonl"
TIMEOUT_S = 900


def done_cells(path: Path) -> set:
    if not path.exists():
        return set()
    cells = set()
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
            cells.add((r["task"], r["model"], r["run"]))
        except (json.JSONDecodeError, KeyError):
            continue
    return cells


def run_cell(task: str, model: str, run: int) -> dict:
    cmd = [sys.executable, "-I", str(HERE / "run_one.py"), "--task", task, "--model", model, "--run", str(run)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, cwd=HERE)
    except subprocess.TimeoutExpired:
        return {"task": task, "model": model, "run": run, "status": "timeout", "error": f"> {TIMEOUT_S}s"}
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        return {"task": task, "model": model, "run": run, "status": "harness_error",
                "error": (p.stderr or "")[-3000:]}
    return json.loads(lines[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--tasks", nargs="*", default=sorted(TASKS))
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = done_cells(args.out)
    todo = [(t, m, i) for m in args.models for t in args.tasks for i in range(args.runs) if (t, m, i) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already in {args.out.name})", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as pool, args.out.open("a") as f:
        futures = {pool.submit(run_cell, *cell): cell for cell in todo}
        for n, fut in enumerate(cf.as_completed(futures), 1):
            rec = fut.result()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{n}/{len(todo)}] {rec['task']:<22} {rec['model']:<13} run {rec['run']}: "
                  f"{rec.get('status')} {str(rec.get('result'))[:60]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
