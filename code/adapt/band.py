"""Difficulty banding for an RL task set, and parity against the real environment.

A synthetic task set is only useful for training if the frozen policy struggles
with it in roughly the way it struggles with real work. v0's practice set failed
that test badly: the policy passed 65 % of it in 6.35 mean steps, against ~21 %
and 7.9 steps on the real tasks. Training on that teaches a model to do things it
can already do.

So each verified task is sampled `band_samples` times at `band_temperature`
through the *evaluation* interface (same step budget, same decode cap), and the
number of correct samples places it in a band:

    0 of k          unsolvable-or-broken  — no learning signal, and a
                                            suspiciously large group means the
                                            verification gates let bad tasks in
    1..k-1 of k     MIXED                 — the core of an RL set: the policy
                                            sometimes succeeds, so the gradient
                                            is informative
    k of k          saturated             — no gradient

The parity report compares the frozen policy's *profile* on the synthetic set
against its profile on real work, using only interface-level statistics — pass
rate, steps used, step-cap rate, refusal rate, observation-truncation rate. None
of these requires knowing a single real question, which is what makes the
comparison legal under the protocol.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from adapt.config import RunConfig
from adapt.envs.base import EnvAdapter
from adapt.llm import ChatModel
from adapt.practice import run_split
from adapt.synth import PracticeTask, load_tasks

#: answers that decline to answer. Generic shapes only.
REFUSAL = re.compile(
    r"^\s*(not applicable|n/?a|none|unknown|cannot be determined|undetermined|"
    r"insufficient (data|information)|no (data|answer))\s*[.!]?\s*$",
    re.I,
)


#: Shapes of an infrastructure refusal that a session trial quota produces.
#: A quota silently converts overload into refusals, and a refused episode looks
#: exactly like a failed one in every accuracy number: 448 of 704 episodes died
#: this way in one round and the resulting band was noise. Every rollout batch is
#: checked for these before its numbers are believed.
CAPACITY = re.compile(
    r"capacity|max_live_trials|max live trials|too many|quota|exhaust|429|"
    r"no capacity|trial limit",
    re.I,
)


def rollout_health(episodes: list) -> dict[str, Any]:
    """Infrastructure health of one rollout batch. Checked, never assumed."""
    reasons = [str(getattr(e, "terminate_reason", "") or "") for e in episodes]
    infra = [r for r in reasons if r.startswith("infra")]
    return {
        "episodes": len(episodes),
        "infra": len(infra),
        "capacity_refused": sum(1 for r in infra if CAPACITY.search(r)),
        "generation_errors": sum(1 for r in reasons if r.startswith("generation_error")),
        "parse_errors": sum(1 for r in reasons if r == "parse_error"),
        "infra_examples": sorted({r[:160] for r in infra})[:5],
    }


class CapacityRefusal(RuntimeError):
    """A rollout batch was throttled, so its pass rates measure the quota."""


def band_of(n_correct: int, k: int) -> str:
    if n_correct == 0:
        return "unsolved"
    if n_correct == k:
        return "saturated"
    return "mixed"


async def run_banding(
    adapter: EnvAdapter,
    policy: ChatModel,
    cfg: RunConfig,
    *,
    tasks_path: str = "",
    out_path: str = "",
) -> dict[str, Any]:
    cfg.ensure_dirs()
    tasks: list[PracticeTask] = load_tasks(tasks_path or (cfg.artifacts_dir / "practice_tasks.jsonl"))
    # One run may band the same tasks twice — once at the gate's own sampling and
    # once at the RL set's — so every output is named after this band rather than
    # overwriting the other one's.
    out = Path(out_path or (cfg.artifacts_dir / "banded_tasks.jsonl"))
    stem = out.stem
    k = cfg.band_samples
    ep_log = cfg.logs_dir / f"band_episodes_{stem}.jsonl"
    print(
        f"[band] {len(tasks)} tasks x ({cfg.band_greedy} greedy + {k} at "
        f"T={cfg.band_temperature})", flush=True,
    )

    per_task: dict[str, list] = {t.id: [] for t in tasks}
    per_temp: dict[float, list] = {}
    health: list[dict[str, Any]] = []
    # Optional greedy samples first. Banding for a GATE must use the gate's own
    # sampling: a band measured at T=1.0 selects tasks the policy knows but
    # fumbles when sampled hot, which at a lower temperature come back almost
    # fully solved. Banding for an RL set keeps T=1.0 and no greedy sample.
    schedule = [0.0] * cfg.band_greedy + [cfg.band_temperature] * k
    for j, temp in enumerate(schedule):
        eps = await run_split(
            adapter, policy, cfg, tasks,
            card="", skills=[], arm=f"band-s{j}", log_path=ep_log,
            temperature=temp,
        )
        for e in eps:
            per_task[e.task_id].append(e)
        per_temp.setdefault(temp, []).extend(eps)
        done = sum(len(v) for v in per_task.values())
        # Check the infrastructure on EVERY batch, before any number from it is
        # used. A session trial quota turns overload into refusals that are
        # indistinguishable from failures in the pass rate.
        h = {"sample": j, "temperature": temp, **rollout_health(eps)}
        health.append(h)
        print(
            f"[band] sample {j + 1}/{len(schedule)} done ({done} episodes); "
            f"infra={h['infra']} capacity_refused={h['capacity_refused']}",
            flush=True,
        )
        if h["capacity_refused"]:
            (cfg.logs_dir / f"band_health_{stem}.json").write_text(
                json.dumps(health, indent=2), encoding="utf-8"
            )
            raise CapacityRefusal(
                f"sample {j}: {h['capacity_refused']} of {len(eps)} episodes were "
                f"capacity-refused; the band would measure the trial quota, not "
                f"difficulty. Raise the session/profile caps or lower concurrency. "
                f"examples={h['infra_examples']}"
            )

    rows = []
    hist: Counter = Counter()
    bands: Counter = Counter()
    for t in tasks:
        eps = per_task[t.id]
        n_ok = sum(1 for e in eps if e.passed)
        b = band_of(n_ok, len(eps) or 1)
        hist[n_ok] += 1
        bands[b] += 1
        rows.append(
            {
                "id": t.id,
                "question": t.question,
                "answer": t.answer,
                "answer_kind": t.answer_kind,
                "features": t.features,
                "n_correct": n_ok,
                "n_samples": len(eps),
                "band": b,
                "mean_steps": round(sum(e.steps_used for e in eps) / max(1, len(eps)), 2),
            }
        )

    all_eps = [e for v in per_task.values() for e in v]
    profile = interface_profile(all_eps)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "tasks": len(tasks),
        "samples_per_task": k + cfg.band_greedy,
        "greedy_samples": cfg.band_greedy,
        "temperature": cfg.band_temperature,
        # the denominator is every sample taken, greedy ones included
        "pass_rate_histogram": {
            str(i): hist.get(i, 0) for i in range(k + cfg.band_greedy + 1)
        },
        "bands": dict(bands),
        "mixed_fraction": round(bands["mixed"] / max(1, len(tasks)), 4),
        # "hard" = the frozen policy fails it at least half the time. This is the
        # band a GATE wants: tasks where an artifact has room to change the
        # outcome. `mixed` is the band an RL set wants.
        "hard_count": sum(1 for r in rows if r["n_correct"] * 2 <= r["n_samples"]),
        "interface_profile": profile,
        # The parity targets are stated per sampling regime: a greedy pass rate
        # and a temperature one are different statistics and must not be pooled.
        "profile_by_temperature": {
            f"{t:g}": interface_profile(v) for t, v in sorted(per_temp.items())
        },
        "health": health,
        "capacity_refused_total": sum(h["capacity_refused"] for h in health),
        "infra_total": sum(h["infra"] for h in health),
        "out": str(out),
    }
    (cfg.logs_dir / f"band_health_{stem}.json").write_text(
        json.dumps(health, indent=2), encoding="utf-8"
    )
    (cfg.logs_dir / f"band_summary_{stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def interface_profile(episodes: list) -> dict[str, Any]:
    """The frozen policy's behavioural profile, in interface terms only.

    Every statistic here is observable without knowing any real question, which
    is what makes it usable for a parity claim under this protocol.
    """
    n = len(episodes) or 1
    return {
        "episodes": len(episodes),
        "pass_rate": round(sum(1 for e in episodes if e.passed) / n, 4),
        "mean_steps": round(sum(e.steps_used for e in episodes) / n, 3),
        "cap_hit_rate": round(sum(1 for e in episodes if e.terminate_reason == "max_steps") / n, 4),
        "refusal_rate": round(sum(1 for e in episodes if REFUSAL.match(e.answered or "")) / n, 4),
        "answered_rate": round(sum(1 for e in episodes if e.answered) / n, 4),
        "obs_truncation_rate": round(
            sum(
                1
                for e in episodes
                if any("not shown" in (s.get("observation") or "") or
                       "truncated" in (s.get("observation") or "").lower()
                       for s in e.trajectory)
            )
            / n,
            4,
        ),
    }


def parity_table(synthetic: dict, real: dict) -> str:
    """A side-by-side of the two profiles, for the report."""
    keys = ["pass_rate", "mean_steps", "cap_hit_rate", "refusal_rate"]
    lines = ["| statistic | synthetic | real | gap |", "|---|---|---|---|"]
    for key in keys:
        s, r = synthetic.get(key), real.get(key)
        gap = round(s - r, 4) if isinstance(s, (int, float)) and isinstance(r, (int, float)) else ""
        lines.append(f"| {key} | {s} | {r} | {gap:+} |" if gap != "" else f"| {key} | {s} | {r} | |")
    return "\n".join(lines)
