"""The DABstep OFFICIAL metric, defined once.

Upstream's leaderboard (`dabstep_benchmark/leaderboard.py:258-305`) reports
**no overall accuracy**. It reports exactly two numbers:

    Easy Level Accuracy (%)   unweighted mean over ALL 72 easy ground-truth tasks
    Hard Level Accuracy (%)   unweighted mean over ALL 378 hard ground-truth tasks

and a submission missing any task is rejected outright (`utils.py:41-42` raises
`KeyError`). So the denominator is the TASK SET, never "the tasks that happened
to finish": a mean over completed tasks silently drops every errored one and
flatters the score exactly when the harness is misbehaving.

Two consumers share this module so the two can never drift:

  * `scripts/eval_dab_api_model.py`        -- our agent loop's summary
  * `scripts/dabstep/score_upstream_answers.py` -- the PRISTINE upstream
    baseline's `answers.jsonl`, which is the number we report as primary.

Each `row` needs: `level`, `scorable`, `official_value`, optional `strict_value`
and `error` (a truthy `error` counts as 0 but still occupies a denominator slot).
"""
from __future__ import annotations

from typing import Any

LEVELS = ("easy", "hard")


def accuracy(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    """Unweighted mean of `field` over `rows`; an errored row counts 0."""
    total = len(rows)
    passed = sum(float(r.get(field) or 0.0) for r in rows if not r.get("error"))
    return {
        "mean": (passed / total) if total else 0.0,
        "sum": passed,
        "count": total,
        "errors_counted_zero": sum(1 for r in rows if r.get("error")),
    }


def level_split_official(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Easy/Hard/overall accuracy over ALL SCORABLE tasks (errors count 0).

    Scorable = a usable gold exists. The 25 `{card_scheme}:{fee}` tasks whose
    gold is unrecoverable are excluded from every denominator and listed, rather
    than silently scoring 0 and dragging the number down."""
    scorable = [r for r in results if r.get("scorable", True)]
    excluded = [r for r in results if not r.get("scorable", True)]
    out: dict[str, Any] = {}
    for label, field in (("accuracy", "official_value"), ("strict_accuracy", "strict_value")):
        out[f"{label}_all"] = accuracy(scorable, field)
        for level in LEVELS:
            out[f"{label}_{level}"] = accuracy(
                [r for r in scorable if str(r.get("level") or "") == level], field
            )
    out["excluded_unscorable"] = {
        "count": len(excluded),
        "task_ids": sorted(str(r.get("task_id") or r.get("key") or "") for r in excluded),
        "reason": "no usable gold in the answer key (see answer_key/reconstruction_report.json)",
    }
    out["definition"] = (
        "Upstream reports only Easy Level Accuracy and Hard Level Accuracy, each an "
        "unweighted mean over ALL ground-truth tasks at that level. `*_all` is the mean "
        "over all scorable tasks. Errored tasks count as 0 in every `*_all`/`*_easy`/"
        "`*_hard` figure; `accuracy` (elsewhere in the summary) remains the mean over "
        "COMPLETED tasks only. `strict_accuracy_*` is the same measurement with "
        "upstream's one-word-subset hole closed "
        "(sandbox_server/reward_dabstep.py::strict_accept)."
    )
    return out
