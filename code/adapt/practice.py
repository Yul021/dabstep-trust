"""Stage C, part 1 — run the policy on practice tasks under evaluation conditions.

The episode here is a faithful copy of the one the policy will face at
evaluation: the same system prompt, the same task-message shape, the same step
budget, the same decode cap, the same greedy sampling, and artifacts installed
the same way the evaluation harness installs them (card appended to the task
message, skills exec'd into the interpreter before the episode starts).

If practice were easier than evaluation — more steps, a friendlier prompt — every
lesson learned here would be a lesson about the wrong environment.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from adapt import artifacts as art
from adapt import checkers
from adapt.config import RunConfig
from adapt.envs.base import EnvAdapter
from adapt.llm import ChatModel, extract_code
from adapt.synth import PracticeTask, last_line


@dataclass
class Episode:
    task_id: str
    question: str
    reference: str
    answer_kind: str
    answered: str = ""
    passed: bool = False
    steps_used: int = 0
    terminate_reason: str = ""
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    arm: str = ""

    @property
    def trace_id(self) -> str:
        return f"{self.arm}:{self.task_id}"


def _parse_code(reply: str) -> str:
    """The harness's own convention: a fenced code block in the reply."""
    return extract_code(reply)


async def run_episode(
    adapter: EnvAdapter,
    policy: ChatModel,
    cfg: RunConfig,
    task: PracticeTask,
    *,
    card: str = "",
    skills: list[art.Skill] | None = None,
    preload: str = "",
    arm: str = "",
    temperature: float | None = None,
    card_mode: str = art.cardmode.DEFAULT_MODE,
) -> Episode:
    base = adapter.build_task_message(task.question)  # type: ignore[attr-defined]
    task_message = art.compose_task_message(
        base, card=card, skills=skills or [], card_mode=card_mode
    )
    messages = [
        {"role": "system", "content": adapter.episode_system_prompt.strip()},  # type: ignore[attr-defined]
        {"role": "user", "content": "New task:\n" + task_message},
    ]
    # The evaluation harness stops generation at the environment's own stop
    # sequences. Without them the policy runs straight past its code block and
    # HALLUCINATES its own observation, then keeps "reasoning" against fiction —
    # which is what v0 and v0.1's Stage C were silently measuring.
    stop = list(getattr(adapter, "stop_sequences", []) or []) or None
    ep = Episode(
        task_id=task.id,
        question=task.question,
        reference=task.answer,
        answer_kind=task.answer_kind,
        arm=arm,
    )
    trial = await adapter.open_trial(preload=preload or None, tag=f"practice-{arm}")
    try:
        for step in range(adapter.eval_step_budget):
            try:
                reply = await policy.complete(
                    messages,
                    stage=f"C.practice.{arm}",
                    temperature=cfg.policy_temperature if temperature is None else temperature,
                    max_tokens=cfg.policy_max_tokens,
                    stop=stop,
                )
            except Exception as exc:  # noqa: BLE001
                ep.terminate_reason = f"generation_error:{type(exc).__name__}"
                break
            code = _parse_code(reply)
            if not code.strip():
                ep.terminate_reason = "parse_error"
                ep.trajectory.append({"step": step, "reply": reply[:1500], "code": "", "observation": ""})
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": "Your reply contained no code block."})
                continue
            obs = await trial.run_code(code)
            ep.steps_used = step + 1
            ep.trajectory.append(
                {
                    "step": step,
                    "reply": reply[:1500],
                    "code": code[:2000],
                    "observation": (obs.text or "")[:2000],
                    "ok": obs.ok,
                }
            )
            if obs.is_final and obs.final_answer is not None:
                ep.answered = obs.final_answer
                ep.terminate_reason = "final_answer"
                break
            messages.append({"role": "assistant", "content": reply})
            # No harness-side truncation: the environment already truncates its
            # own output, and the evaluation path adds nothing on top of that.
            messages.append({"role": "user", "content": "Observation:\n" + (obs.text or "")})
        else:
            ep.terminate_reason = ep.terminate_reason or "max_steps"
    finally:
        await trial.close()

    if not ep.answered and ep.terminate_reason == "max_steps":
        # The evaluation harness fires one extra request after a clean max-steps
        # exit, asking for an answer from the work so far. Mirror it, so the
        # practice accuracies are comparable with the evaluated ones. (The
        # wording here is the pipeline's own generic version, not the harness's
        # string — noted as a known approximation in the design doc.)
        messages.append(
            {
                "role": "user",
                "content": (
                    "You have run out of steps. Based on the work above, state "
                    "the answer to the question now. Reply with the answer only "
                    "and nothing else."
                ),
            }
        )
        try:
            guess = await policy.complete(
                messages,
                stage=f"C.practice.{arm}",
                temperature=cfg.policy_temperature,
                max_tokens=cfg.policy_max_tokens,
                stop=None,  # the harness's fallback request also sends stop=None
            )
            ep.answered = last_line(guess)
        except Exception:  # noqa: BLE001
            ep.answered = ""
    if ep.answered:
        ep.passed = checkers.check(ep.answered, task.answer, task.answer_kind).passed
    return ep


async def run_split(
    adapter: EnvAdapter,
    policy: ChatModel,
    cfg: RunConfig,
    tasks: list[PracticeTask],
    *,
    card: str = "",
    skills: list[art.Skill] | None = None,
    arm: str = "",
    log_path: Any = None,
    temperature: float | None = None,
    card_mode: str = art.cardmode.DEFAULT_MODE,
) -> list[Episode]:
    # Skills are installed the way the harness installs them, self-tests and
    # all: the file ships its tests and the load is refused if one fails.
    # A consultable card presentation is installed through the same channel and
    # in the same order, so practice and evaluation preload the same source.
    parts = []
    notes = art.card_preload(card, card_mode)
    if notes:
        parts.append(notes)
    if skills:
        parts.append(art.selftest_probe(art.render_skills_file(skills)))
    preload = "\n\n".join(parts)
    sem = asyncio.Semaphore(cfg.practice_concurrency)

    async def one(t: PracticeTask) -> Episode:
        async with sem:
            try:
                return await run_episode(
                    adapter, policy, cfg, t, card=card, skills=skills,
                    preload=preload, arm=arm, temperature=temperature,
                    card_mode=card_mode,
                )
            except Exception as exc:  # noqa: BLE001
                return Episode(
                    task_id=t.id,
                    question=t.question,
                    reference=t.answer,
                    answer_kind=t.answer_kind,
                    terminate_reason=f"infra:{type(exc).__name__}:{exc}"[:200],
                    arm=arm,
                )

    episodes = await asyncio.gather(*[one(t) for t in tasks])
    if log_path is not None:
        with open(log_path, "a", encoding="utf-8") as fh:
            for ep in episodes:
                fh.write(json.dumps(asdict(ep), ensure_ascii=False) + "\n")
    return list(episodes)


def accuracy(episodes: list[Episode]) -> float:
    return (sum(1 for e in episodes if e.passed) / len(episodes)) if episodes else 0.0


def mean_steps(episodes: list[Episode]) -> float:
    return (sum(e.steps_used for e in episodes) / len(episodes)) if episodes else 0.0


def summarise(episodes: list[Episode]) -> dict[str, Any]:
    return {
        "n": len(episodes),
        "accuracy": round(accuracy(episodes), 4),
        "mean_steps": round(mean_steps(episodes), 3),
        "answered": sum(1 for e in episodes if e.answered),
        "max_steps_hits": sum(1 for e in episodes if e.terminate_reason == "max_steps"),
        "parse_errors": sum(1 for e in episodes if e.terminate_reason == "parse_error"),
        "infra": sum(1 for e in episodes if e.terminate_reason.startswith("infra")),
    }
