"""Stage B — synthesise practice tasks and verify them.

A practice task is only worth practising on if its answer is actually right. The
author model is not trusted for that, so every candidate passes three
independent gates before it is kept:

1. **It runs.** The reference code executes in a fresh trial and prints an
   answer on its last line.
2. **It is deterministic.** The same code, executed again in a *different* fresh
   trial, prints the same answer. This catches dict/set iteration order, an
   unsorted `groupby().head()`, a tie broken arbitrarily — the question would
   otherwise have two correct answers and the practice signal would be noise.
3. **It is reproducible from the question alone.** A second, independent author
   sample is given ONLY the question (never the reference code, never the card)
   and has to solve it from scratch in its own trial. If its answer disagrees
   with the reference, either the question is ambiguous or one of the two
   derivations is wrong; in both cases the task is discarded.

Gate 3 is the expensive one and the one that matters: it is the only thing
standing between "80 practice tasks" and "80 confidently wrong labels".

Diversity is controlled by structural features the author declares (which files
the answer touches, which operations it uses), never by similarity to anything
outside the workspace.
"""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from adapt import checkers, prompts
from adapt.config import RunConfig
from adapt.envs.base import EnvAdapter
from adapt.llm import ChatModel, extract_code, extract_json

#: at most this many tasks may share one (files, ops) signature
MAX_PER_SIGNATURE = 6


@dataclass
class PracticeTask:
    id: str
    question: str
    answer_kind: str
    answer: str  # canonical
    reference_code: str
    features: dict[str, Any] = field(default_factory=dict)
    #: what the verification saw, for the provenance record
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def signature(self) -> tuple:
        f = self.features or {}
        return (
            tuple(sorted(str(x) for x in f.get("files", []))),
            tuple(sorted(str(x) for x in f.get("ops", []))),
        )


#: an answer shorter than this can coincide with the question by chance
MIN_LEAK_LEN = 4


def answer_is_in_question(question: str, answer: str) -> bool:
    """Does the question already contain its own answer, verbatim?

    A fourth gate, and a cheap one. The three execution gates cannot catch this
    class at all: a question that quotes a constant which turns out to BE the
    answer is deterministic, runs fine, and is reproduced by an independent
    derivation — because both derivations make the same degenerate computation.

    The real example that motivated it: a question supplied a constant, asked for
    a filtered total, and named a category that does not exist in the data. The
    filter matched nothing, the total was zero, and the answer came out equal to
    the constant printed in the question. Every gate passed. It is worthless as a
    practice task and actively harmful as a training row.

    Generic by construction: it compares a question against its own answer and
    knows nothing about either.
    """
    a = str(answer).strip()
    if len(a) < MIN_LEAK_LEN:
        return False
    return a in str(question)


def last_line(text: str) -> str:
    """The answer a reference/derivation prints, by the convention we impose."""
    lines = [l for l in (text or "").splitlines() if l.strip()]
    if not lines:
        return ""
    # The environment wraps output; take the last non-empty line that is not
    # one of the wrapper's own trailer lines.
    for line in reversed(lines):
        s = line.strip()
        if s.lower().startswith("last output from code snippet"):
            continue
        if s in ("None", "Execution logs:"):
            continue
        return s
    return lines[-1].strip()


async def propose(
    author: ChatModel, cfg: RunConfig, card: str, n: int, existing: list[str], seed: int
) -> list[dict]:
    avoid = ""
    if existing:
        sample = existing[-40:]
        avoid = prompts.SYNTH_AVOID.format(existing="\n".join(f"- {q}" for q in sample))
    raw = await author.complete(
        [
            {
                "role": "system",
                "content": prompts.SYNTH_SYSTEM.format(
                    n=n, difficulty=_difficulty(cfg)
                ),
            },
            {
                "role": "user",
                "content": prompts.SYNTH_USER.format(
                    workspace_root=_root(cfg), card=card, avoid=avoid, n=n
                ),
            },
        ],
        stage="B.propose",
        temperature=0.9,
        max_tokens=8000,
        seed=seed,
    )
    try:
        items = extract_json(raw)
    except ValueError:
        return []
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


def _difficulty(cfg: RunConfig) -> str:
    """The difficulty profile this run asks the author for."""
    return (
        prompts.DIFFICULTY_COMPOSED
        if cfg.synth_difficulty == "composed"
        else prompts.DIFFICULTY_MIXED
    )


def _root(cfg: RunConfig) -> str:
    return cfg.extra.get("workspace_root", "the workspace directory")


async def _execute_reference(adapter: EnvAdapter, code: str) -> tuple[bool, str, str]:
    """Run reference code in a fresh trial; return (ok, answer, raw output)."""
    trial = await adapter.open_trial(tag="synth-ref")
    try:
        obs = await trial.run_code(code)
        if not obs.ok:
            return False, "", obs.text
        return True, last_line(obs.text), obs.text
    finally:
        await trial.close()


async def _derive_independently(
    adapter: EnvAdapter, author: ChatModel, cfg: RunConfig, question: str, seed: int
) -> tuple[str, int]:
    """Solve the question from scratch, seeing only the question."""
    system = prompts.SOLVE_REF_SYSTEM.format(interface=adapter.interface_description)
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": prompts.SOLVE_REF_USER.format(
                workspace_root=_root(cfg), question=question
            ),
        },
    ]
    stop = list(getattr(adapter, "stop_sequences", []) or []) or None
    trial = await adapter.open_trial(tag="synth-derive")
    answer = ""
    used = 0
    try:
        for i in range(cfg.solve_ref_steps):
            reply = await author.complete(
                messages, stage="B.derive", temperature=0.4, seed=seed + i,
                max_tokens=2500, stop=stop,
            )
            code = extract_code(reply)
            if not code.strip():
                break
            obs = await trial.run_code(code)
            used = i + 1
            if obs.is_final and obs.final_answer is not None:
                answer = obs.final_answer
                break
            text = obs.text or ""
            candidate = last_line(text)
            if obs.ok and candidate:
                answer = candidate
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": prompts.SOLVE_REF_STEP.format(
                        observation=text[:2500], remaining=cfg.solve_ref_steps - i - 1
                    ),
                }
            )
            if len(messages) > 2 + 2 * 8:
                del messages[2:4]
    finally:
        await trial.close()
    return answer, used


async def verify_one(
    adapter: EnvAdapter,
    author: ChatModel,
    cfg: RunConfig,
    item: dict,
    idx: int,
) -> PracticeTask | None:
    question = str(item.get("question") or "").strip()
    code = str(item.get("code") or "").strip()
    kind = str(item.get("answer_kind") or "exact").strip()
    if kind not in checkers.KINDS:
        kind = "exact"
    if not question or not code:
        return None

    ok1, a1, out1 = await _execute_reference(adapter, code)
    if not ok1 or not a1:
        return None
    # gate 2: determinism across fresh trials
    answers = [a1]
    for r in range(cfg.determinism_repeats - 1):
        ok, a, _ = await _execute_reference(adapter, code)
        if not ok or not a:
            return None
        answers.append(a)
    if not all(checkers.agree(a, answers[0], kind) for a in answers[1:]):
        return None

    # gate 3: the question must not already contain its own answer. Checked
    # before the expensive derivation, since it is free.
    if answer_is_in_question(question, answers[0]):
        return None

    # gate 4: independent derivation from the question alone
    derived, steps = await _derive_independently(
        adapter, author, cfg, question, seed=cfg.seed + 7919 * idx
    )
    if not derived or not checkers.agree(derived, answers[0], kind):
        return None

    return PracticeTask(
        id=f"t{idx:04d}",
        question=question,
        answer_kind=kind,
        answer=checkers.canonical(answers[0], kind),
        reference_code=code,
        features=item.get("features") if isinstance(item.get("features"), dict) else {},
        evidence={
            "reference_answers": answers,
            "independent_answer": derived,
            "independent_steps": steps,
            "reference_output_tail": out1[-400:],
        },
    )


def diversify(tasks: list[PracticeTask]) -> list[PracticeTask]:
    """Cap how many tasks may share a structural signature."""
    seen: Counter = Counter()
    kept: list[PracticeTask] = []
    for t in tasks:
        sig = t.signature
        if seen[sig] >= MAX_PER_SIGNATURE:
            continue
        seen[sig] += 1
        kept.append(t)
    return kept


def split(tasks: list[PracticeTask], holdout: int, seed: int) -> tuple[list, list]:
    """Deterministic split, stratified by structural signature.

    Round-robin over signatures so the held-out split is not all one shape.
    """
    import random

    rng = random.Random(seed)
    buckets: dict[tuple, list[PracticeTask]] = {}
    for t in tasks:
        buckets.setdefault(t.signature, []).append(t)
    for b in buckets.values():
        rng.shuffle(b)
    order = sorted(buckets)
    held: list[PracticeTask] = []
    i = 0
    while len(held) < min(holdout, len(tasks)):
        progressed = False
        for sig in order:
            if buckets[sig]:
                held.append(buckets[sig].pop())
                progressed = True
                if len(held) >= holdout:
                    break
        if not progressed:
            break
        i += 1
    held_ids = {t.id for t in held}
    practice = [t for t in tasks if t.id not in held_ids]
    return practice, held


async def run_stage_b(
    adapter: EnvAdapter,
    author: ChatModel,
    policy: ChatModel,  # unused here; kept so every stage has one signature
    cfg: RunConfig,
    card: str,
) -> list[PracticeTask]:
    cfg.ensure_dirs()
    cfg.extra.setdefault("workspace_root", adapter.workspace_root)
    verified: list[PracticeTask] = []
    asked: list[str] = []
    idx = 0
    batch_no = 0
    log = open(cfg.logs_dir / "synth.jsonl", "a", encoding="utf-8")
    try:
        while len(verified) < cfg.synth_target and batch_no < cfg.synth_max_batches:
            batch_no += 1
            proposed = await propose(
                author, cfg, card, cfg.synth_batch, asked, seed=cfg.seed + 101 * batch_no
            )
            if not proposed:
                continue
            asked.extend(str(p.get("question") or "") for p in proposed)
            results = await asyncio.gather(
                *[
                    verify_one(adapter, author, cfg, item, idx + k)
                    for k, item in enumerate(proposed)
                ],
                return_exceptions=True,
            )
            idx += len(proposed)
            for item, res in zip(proposed, results):
                if isinstance(res, PracticeTask):
                    verified.append(res)
                    log.write(json.dumps({"kept": True, **asdict(res)}, ensure_ascii=False) + "\n")
                else:
                    log.write(
                        json.dumps(
                            {
                                "kept": False,
                                "question": item.get("question"),
                                "reason": str(res)[:300] if isinstance(res, BaseException) else "gate",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            log.flush()
            print(
                f"[B] batch {batch_no}: proposed {len(proposed)}, verified total {len(verified)}",
                flush=True,
            )
    finally:
        log.close()

    verified = diversify(verified)
    practice, held = split(verified, cfg.synth_holdout, cfg.seed)
    for name, rows in (("practice_tasks.jsonl", practice), ("holdout_tasks.jsonl", held)):
        with open(cfg.artifacts_dir / name, "w", encoding="utf-8") as fh:
            for t in rows:
                fh.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")
    print(f"[B] kept {len(verified)} ({len(practice)} practice / {len(held)} held out)", flush=True)
    return verified


def load_tasks(path) -> list[PracticeTask]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(PracticeTask(**json.loads(line)))
    return out
