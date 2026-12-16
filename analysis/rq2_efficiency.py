"""RQ2: accuracy under turn and token budgets, per checkpoint.

Usage: python rq2_efficiency.py NAME=<eval_output_dir> [NAME=<eval_output_dir> ...]
Each row needs reward_score, turns and api_usage.prompt_tokens (as written by
code/scripts/eval_dab_api_model.py). A task counts as solved within budget B
only if it is correct AND used no more than B.
"""
import json, sys
from pathlib import Path

def load(path):
    rows = [json.loads(f.read_text()) for f in sorted(Path(path, "results").glob("*.json"))]
    return [r for r in rows if r.get("scorable", True) is not False]

def ok(r): return float(r.get("official_value", r.get("reward_score", 0))) >= 1

if len(sys.argv) < 2: sys.exit(__doc__)
runs = {a.split("=", 1)[0]: load(a.split("=", 1)[1]) for a in sys.argv[1:]}
for label, get, budgets in (
    ("turns", lambda r: r["turns"], [2, 4, 6, 8, 10, 15, 20, 30]),
    ("prompt tokens", lambda r: r["api_usage"]["prompt_tokens"], [10_000, 25_000, 50_000, 100_000, 200_000, 500_000]),
):
    for level in ("hard", "easy"):
        print(f"\nPass@1 (%) within a {label} budget, {level}")
        print("run".ljust(16) + "".join(str(b).rjust(9) for b in budgets) + "     all   mean")
        for name, rows in runs.items():
            x = [r for r in rows if r.get("level") == level]
            if not x: continue
            pct = lambda b: 100 * sum(ok(r) and get(r) <= b for r in x) / len(x)
            print(name.ljust(16) + "".join(f"{pct(b):9.1f}" for b in budgets) + f"{pct(float('inf')):8.1f}{sum(map(get, x))/len(x):9.0f}")
