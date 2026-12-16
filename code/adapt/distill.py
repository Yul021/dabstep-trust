"""Stage C — reflect on failures, then accept or reject each proposal ON ITS OWN.

What changed in v0.1, and why:

* **The held-out set is independent of the card.** It comes from a second,
  separately-seeded exploration and authoring run that never saw the card being
  improved. In v0 the practice questions were generated *from* the card, so the
  card could only look good on them; the 65 % → 90 % it scored there was inflated
  by construction and told us nothing we could trust.
* **k rollouts per task.** One greedy rollout per task turned out not to be one
  measurement: two byte-identical official runs disagreed on 40 of 424 tasks.
  A gate reading a single rollout is reading noise.
* **Items are accepted one at a time.** v0 proposed two lessons and a skill
  together and evaluated the bundle, so a rejection could not say which part
  hurt — and one bundle halved held-out accuracy without the log being able to
  attribute it.
* **The rule is fixed before the run**, below, rather than being "strictly
  better", which at a 90 % incumbent on 20 tasks meant 19/20 and was unreachable.

THE ACCEPTANCE RULE (stated before any v0.1 run; see `accept_item`):

    An item is accepted iff, over the independent held-out set with k rollouts
    per task, paired against the current incumbent:

      (i)  SIGNIFICANT GAIN — the paired accuracy difference is positive and the
           exact McNemar p <= 0.05; or
      (ii) NON-INFERIOR AND CHEAPER — the paired accuracy difference is >= -0.02
           (two points) AND mean steps falls by at least 0.25.

    Otherwise it is rejected. Items are tried in the order proposed, each against
    the incumbent as it stands after the previous decision (greedy forward
    selection). At most `rounds` rounds.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from adapt import artifacts as art
from adapt import prompts
from adapt.config import RunConfig
from adapt.envs.base import EnvAdapter
from adapt.llm import ChatModel, extract_json
from adapt.practice import Episode, run_split, summarise
from adapt.stats import paired
from adapt.synth import load_tasks

SECTIONS = (
    "Files and schemas",
    "Documented definitions and rules",
    "Measured facts",
    "Pitfalls",
)

#: the rule's two constants, named so they appear in the log and the doc
NON_INFERIORITY_MARGIN = 0.02
STEP_SAVING_REQUIRED = 0.25
SIGNIFICANCE = 0.05


def render_failures(episodes: list[Episode], limit: int) -> str:
    blocks = []
    for ep in episodes[:limit]:
        last = ep.trajectory[-1] if ep.trajectory else {}
        first = ep.trajectory[0] if ep.trajectory else {}
        blocks.append(
            "### trajectory {tid}\nquestion: {q}\ncorrect answer: {ref}\n"
            "the model answered: {ans!r} (ended: {why}, steps: {steps})\n"
            "first code it ran:\n```\n{c0}\n```\nlast code it ran:\n```\n{c1}\n```\n"
            "last output it saw:\n```\n{o1}\n```".format(
                tid=ep.trace_id, q=ep.question, ref=ep.reference, ans=ep.answered,
                why=ep.terminate_reason, steps=ep.steps_used,
                c0=(first.get("code") or "")[:700], c1=(last.get("code") or "")[:700],
                o1=(last.get("observation") or "")[:700],
            )
        )
    return "\n\n".join(blocks)


async def reflect(
    author: ChatModel, cfg: RunConfig, card: str, episodes: list[Episode], skills: list[art.Skill]
) -> dict[str, Any]:
    failures = [e for e in episodes if not e.passed]
    if not failures:
        return {"diagnosis": "no failures", "lessons": [], "skills": []}
    skills_note = (
        prompts.REFLECT_SKILLS_NOTE.format(existing="\n".join(f"- {s.signature}" for s in skills))
        if skills
        else ""
    )
    raw = await author.complete(
        [
            {"role": "system", "content": prompts.REFLECT_SYSTEM},
            {
                "role": "user",
                "content": prompts.REFLECT_USER.format(
                    card=card,
                    n_failures=len(failures),
                    n_total=len(episodes),
                    failures=render_failures(failures, cfg.reflect_failures),
                    skills_note=skills_note,
                ),
            },
        ],
        stage="C.reflect",
        temperature=0.4,
        max_tokens=6000,
        seed=cfg.seed,
    )
    try:
        parsed = extract_json(raw)
    except ValueError:
        return {"diagnosis": "unparsable", "lessons": [], "skills": []}
    return parsed if isinstance(parsed, dict) else {"diagnosis": "unparsable", "lessons": [], "skills": []}


async def validate_skill(adapter: EnvAdapter, code: str, name: str) -> tuple[bool, str]:
    """A candidate is only considered if its own self-test passes in a fresh trial."""
    code = art.clean_code(code)
    if not code.strip():
        return False, "empty"
    if f"def {name}" not in code:
        return False, f"source does not define {name}"
    probe = code + f"\n\n_r = _selftest()\nprint('SELFTEST_OK', {name!r})\n"
    trial = await adapter.open_trial(tag="skill-check")
    try:
        obs = await trial.run_code(probe)
    finally:
        await trial.close()
    if not obs.ok:
        return False, (obs.text or "")[:300]
    if "SELFTEST_OK" not in (obs.text or ""):
        return False, "self-test did not complete: " + (obs.text or "")[:300]
    return True, "ok"


def apply_lesson(card: str, lesson: dict) -> str:
    """Append ONE lesson to its section (Pitfalls if it names none)."""
    text = str(lesson.get("text") or "").strip()
    if not text:
        return card
    section = str(lesson.get("section") or "Pitfalls")
    if section not in SECTIONS:
        section = "Pitfalls"
    lines = card.splitlines()
    idx = next((i for i, l in enumerate(lines) if l.strip().lstrip("#").strip() == section), None)
    bullet = f"- {text}"
    if idx is None:
        return "\n".join(lines + ["", f"## {section}", bullet]).rstrip() + "\n"
    end = len(lines)
    for j in range(idx + 1, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break
    while end > idx + 1 and not lines[end - 1].strip():
        end -= 1
    lines.insert(end, bullet)
    return "\n".join(lines).rstrip() + "\n"


def accept_item(cand: list[Episode], inc: list[Episode]) -> tuple[bool, dict]:
    """THE acceptance rule (see the module docstring). Returns (accept, log)."""
    cmp = paired([e.passed for e in inc], [e.passed for e in cand])
    inc_steps = summarise(inc)["mean_steps"]
    cand_steps = summarise(cand)["mean_steps"]
    step_saving = inc_steps - cand_steps
    significant_gain = cmp.delta > 0 and cmp.p_value <= SIGNIFICANCE
    non_inferior_cheaper = (
        cmp.delta >= -NON_INFERIORITY_MARGIN and step_saving >= STEP_SAVING_REQUIRED
    )
    accept = bool(significant_gain or non_inferior_cheaper)
    reason = (
        "significant gain" if significant_gain
        else "non-inferior and cheaper" if non_inferior_cheaper
        else ("worse" if cmp.delta < -NON_INFERIORITY_MARGIN else "no significant gain, no step saving")
    )
    return accept, {
        **cmp.as_dict(),
        "mean_steps_incumbent": inc_steps,
        "mean_steps_candidate": cand_steps,
        "step_saving": round(step_saving, 3),
        "rule_branch": reason,
        "accepted": accept,
    }


async def _evaluate(
    adapter, policy, cfg, tasks, *, card, skills, arm, log_path
) -> list[Episode]:
    """k rollouts per task, flattened; rollout j of a task pairs with rollout j."""
    out: list[Episode] = []
    for j in range(cfg.holdout_rollouts):
        out.extend(
            await run_split(
                adapter, policy, cfg, tasks,
                card=card, skills=skills, arm=f"{arm}-k{j}", log_path=log_path,
                temperature=cfg.holdout_temperature,
            )
        )
    return out


async def run_stage_c(
    adapter: EnvAdapter, author: ChatModel, policy: ChatModel, cfg: RunConfig
) -> dict[str, Any]:
    cfg.ensure_dirs()
    card = (cfg.artifacts_dir / "workspace_card.md").read_text(encoding="utf-8")
    practice_tasks = load_tasks(
        cfg.practice_tasks_path or (cfg.artifacts_dir / "practice_tasks.jsonl")
    )
    holdout_tasks = load_tasks(
        cfg.holdout_tasks_path or (cfg.artifacts_dir / "holdout_tasks.jsonl")
    )
    ep_log = cfg.logs_dir / "practice_episodes.jsonl"
    history: list[dict[str, Any]] = []
    print(
        f"[C] practice={len(practice_tasks)} holdout={len(holdout_tasks)} "
        f"k={cfg.holdout_rollouts} rule: gain p<={SIGNIFICANCE}, or delta>=-"
        f"{NON_INFERIORITY_MARGIN} with step saving>={STEP_SAVING_REQUIRED}",
        flush=True,
    )

    # reference points, on the INDEPENDENT held-out set
    none_eps = await _evaluate(adapter, policy, cfg, holdout_tasks, card="", skills=[], arm="r0-none", log_path=ep_log)
    inc_eps = await _evaluate(adapter, policy, cfg, holdout_tasks, card=card, skills=[], arm="r0-card", log_path=ep_log)
    base_cmp = paired([e.passed for e in none_eps], [e.passed for e in inc_eps])
    history.append(
        {
            "round": 0,
            "holdout_no_artifacts": summarise(none_eps),
            "holdout_card": summarise(inc_eps),
            "card_vs_none": base_cmp.as_dict(),
        }
    )
    print(json.dumps(history[-1], indent=2), flush=True)

    skills: list[art.Skill] = []
    for rnd in range(1, cfg.rounds + 1):
        prac = await run_split(
            adapter, policy, cfg, practice_tasks,
            card=card, skills=skills, arm=f"r{rnd}-practice", log_path=ep_log,
        )
        proposal = await reflect(author, cfg, card, prac, skills)
        items: list[dict] = []
        for lesson in proposal.get("lessons") or []:
            if isinstance(lesson, dict) and str(lesson.get("text") or "").strip():
                items.append({"type": "lesson", "payload": lesson})
        for cand in proposal.get("skills") or []:
            if isinstance(cand, dict) and str(cand.get("name") or "").strip():
                items.append({"type": "skill", "payload": cand})

        decisions = []
        for item in items[: cfg.max_items_per_round]:
            payload = item["payload"]
            if item["type"] == "lesson":
                cand_card, cand_skills = apply_lesson(card, payload), skills
                label = "lesson: " + str(payload.get("text"))[:90]
            else:
                name = str(payload["name"])
                ok, why = await validate_skill(adapter, str(payload.get("code") or ""), name)
                if not ok:
                    decisions.append(
                        {"item": f"skill: {name}", "accepted": False, "rule_branch": "self-test failed", "detail": why[:200]}
                    )
                    print(f"[C] r{rnd} skill {name}: self-test failed -> rejected", flush=True)
                    continue
                cand_card = card
                cand_skills = skills + [
                    art.Skill(
                        name=name,
                        purpose=str(payload.get("purpose") or ""),
                        code=art.clean_code(str(payload.get("code") or "")),
                        evidence=[str(e) for e in (payload.get("evidence") or [])],
                    )
                ]
                label = f"skill: {name}"

            cand_eps = await _evaluate(
                adapter, policy, cfg, holdout_tasks,
                card=cand_card, skills=cand_skills, arm=f"r{rnd}-{item['type']}", log_path=ep_log,
            )
            accept, log = accept_item(cand_eps, inc_eps)
            decisions.append({"item": label, **log})
            print(f"[C] r{rnd} {label} -> {'ACCEPT' if accept else 'reject'} ({log['rule_branch']})", flush=True)
            if accept:
                card, skills, inc_eps = cand_card, cand_skills, cand_eps

        history.append(
            {
                "round": rnd,
                "practice": summarise(prac),
                "diagnosis": str(proposal.get("diagnosis") or "")[:600],
                "decisions": decisions,
                "incumbent": summarise(inc_eps),
                "skills_now": [s.name for s in skills],
            }
        )
        print(json.dumps(history[-1], indent=2)[:2000], flush=True)
        if not items:
            break

    card_file = cfg.artifacts_dir / "workspace_card.md"
    skills_file = cfg.artifacts_dir / "skills.py"
    card_file.write_text(card, encoding="utf-8")
    skills_file.write_text(art.render_skills_file(skills), encoding="utf-8")
    frozen = {
        "workspace_card.md": art.sha256_file(card_file),
        "skills.py": art.sha256_file(skills_file),
        "n_skills": len(skills),
        "skill_names": [s.name for s in skills],
        "card_tokens_est": max(1, round(len(card) / 3.6)),
        "acceptance_rule": {
            "significance": SIGNIFICANCE,
            "non_inferiority_margin": NON_INFERIORITY_MARGIN,
            "step_saving_required": STEP_SAVING_REQUIRED,
            "holdout_rollouts": cfg.holdout_rollouts,
            "holdout_independent_of_card": True,
        },
    }
    (cfg.artifacts_dir / "FROZEN.json").write_text(json.dumps(frozen, indent=2, sort_keys=True), encoding="utf-8")
    (cfg.logs_dir / "stage_c_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"history": history, "frozen": frozen, "holdout_no_artifacts": summarise(none_eps)}
