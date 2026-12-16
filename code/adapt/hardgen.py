"""Stage B2 — a generator that aims at hard tasks instead of finding them by luck.

Every synthetic set this pipeline has built is 75–93 % solvable by the frozen
policy, while the real work it is meant to prepare for sits far lower. A set the
policy already passes teaches nothing and cannot gate anything, so the binding
constraint is not throughput but YIELD: a generator that produces hard tasks on
purpose.

Two ideas do the work here, and neither looks at anything outside the workspace.

**Parameterised rule application.** Stage A extracts the rules and definitions
the workspace's own documentation states and — since the rule probes — executes
checks on the conventions that decide how each one applies. Those are the seed.
The author designs a *template*: a question with placeholders, code that reads
the placeholders' legal values out of the data, and reference code that consumes
one draw. The pipeline samples the draw, so no parameter is ever invented, and
it can re-run the same template on a DIFFERENT draw, which is what makes the
non-degeneracy checks possible at all.

**An execution contract, checked mechanically.** The reference code receives
`PARAMS`, and must bind `SUPPORTS` (each condition mapped to the number of
records it selects, every count computed from the data) and `ANSWER`. The
pipeline appends the printing. Nothing about a task's non-degeneracy rests on
the author's word: `adapt/structure.py` parses the program, and the counts and
answers come back from real executions.

The gates, in the order they run (cheapest first, so the expensive derivation is
only ever spent on a candidate that has already survived everything free):

1. **structural** — `ast`: contract obeyed, ≥2 distinct files named, def-use
   chain ≥3, ≥1 term from Stage A's documented-rule list. Declared features are
   never consulted.
2. **support draw** — the support code runs and yields ≥`min_draws` distinct
   parameter draws that occur in the data.
3. **executable** — the rendered program runs and produces an answer.
4. **deterministic** — the identical program in a second *fresh* trial agrees.
5. **non-degenerate** — four executed checks (§18.1 plus the perturbation guard):
   every support ≥ N records; the answer is not quoted in the question; the
   template yields ≥2 distinct answers across draws, so guessing fails AND a
   changed parameter demonstrably changes the answer; and the answer is not the
   modal (or a trivial) outcome unless the draws prove that outcome informative.
6. **agreed** — an independent derivation from the question alone matches.

Gate 5 is the one the last round did not have. A degenerate task passed all
three of its gates because both derivations made the same empty computation;
determinism and agreement cannot see that, because they compare an answer with
itself. A perturbation can: if changing a sampled parameter does not change the
answer, the parameter was never load-bearing and neither was the question.
"""
from __future__ import annotations

import asyncio
import json
import ast
import random
import re
import time
import string as _string
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from adapt import checkers, prompts, structure
from adapt.config import RunConfig
from adapt.envs.base import EnvAdapter
from adapt.llm import ChatModel, extract_json
from adapt.synth import PracticeTask, _derive_independently, answer_is_in_question, last_line

#: The epilogue the pipeline appends to every reference program. The author is
#: forbidden to print, so the "answer alone on the last line" convention is
#: mechanical: an author that forgets it cannot silently produce a task whose
#: answer is a label or a table.
EPILOGUE = """
for _adapt_k in sorted(SUPPORTS):
    print("SUPPORT:" + str(_adapt_k) + "=" + str(SUPPORTS[_adapt_k]))
print(ANSWER)
"""

_SUPPORT_LINE = re.compile(r"^SUPPORT:([^=]+)=(.*)$")

#: answers that are the absence of an answer. Compared after canonicalisation,
#: so "0.0", "0" and " 0 " are one thing. Generic shapes only.
TRIVIAL_ANSWERS = frozenset(
    {"", "0", "none", "nan", "null", "[]", "{}", "set()", "false", "empty", "n/a", "na"}
)


def render_program(reference_code: str, params: dict[str, Any]) -> str:
    """Prelude (the sampled draw) + the author's body + the fixed epilogue.

    The prelude is a PYTHON literal, not JSON. The draws arrive as JSON, whose
    `false`/`true`/`null` are not python names: emitting them verbatim made the
    reference die with `The variable 'false' is not defined`, which the funnel
    scored as an unrunnable candidate rather than as the pipeline's own bug.
    """
    return (
        f"{structure.PARAMS_NAME} = {params!r}\n"
        f"{reference_code.strip()}\n"
        f"{EPILOGUE}"
    )


def parse_execution(text: str) -> tuple[dict[str, int], str]:
    """Pull the support counts and the answer out of one execution's output."""
    supports: dict[str, int] = {}
    for line in (text or "").splitlines():
        m = _SUPPORT_LINE.match(line.strip())
        if not m:
            continue
        try:
            supports[m.group(1).strip()] = int(float(m.group(2).strip()))
        except (TypeError, ValueError):
            supports[m.group(1).strip()] = -1
    body = "\n".join(
        l for l in (text or "").splitlines() if not _SUPPORT_LINE.match(l.strip())
    )
    return supports, last_line(body)


def placeholders(template: str) -> list[str]:
    """The placeholder names a question template declares."""
    out: list[str] = []
    for _, name, _, _ in _string.Formatter().parse(template or ""):
        if name and name not in out:
            out.append(name)
    return out


def render_question(template: str, params: dict[str, Any]) -> str:
    try:
        return template.format(**params)
    except (KeyError, IndexError, ValueError):
        return ""


def is_trivial(answer: str, kind: str) -> bool:
    return checkers.canonical(answer, kind).strip().casefold() in TRIVIAL_ANSWERS


@dataclass
class Degeneracy:
    """What the four executed non-degeneracy checks saw."""

    supports: dict[str, int] = field(default_factory=dict)
    draw_answers: list[str] = field(default_factory=list)
    distinct_answers: int = 0
    answer_share: float = 1.0
    perturbation_changed: bool = False
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def judge_degeneracy(
    question: str,
    answer: str,
    kind: str,
    supports: dict[str, int],
    other_answers: list[str],
    *,
    min_support: int,
    trivial_max_share: float = 0.25,
) -> Degeneracy:
    """The four non-degeneracy checks, over already-executed evidence.

    Pure and side-effect free, so the adversarial cases in the unit tests can
    exercise it without a sandbox.

    1. **Non-empty support.** Every condition the solution applies must select at
       least `min_support` records. A composition that filtered on a category
       absent from the data is exactly how the degenerate task got through last
       round: the filter matched nothing, the total was zero, and every gate
       passed.
    2. **The answer is not quoted in the question.**
    3. **Guessing must fail, and the parameter must matter.** Re-running the same
       template on other draws must produce at least two distinct answers. This
       is one check doing two jobs: it proves the support holds more than one
       candidate answer, and it *is* the perturbation test — if a changed
       parameter left the answer alone, the parameter was decoration and both
       derivations could agree on the same empty computation without either
       being about the question.
    4. **The answer is not the modal outcome.** A policy that ignored the
       question and returned this family's most common answer must not score, so
       the chosen answer may not hold a majority of the draws. A *trivial*
       answer (zero, empty, none) has to clear a stricter bar — the draws must
       show it is a genuinely exceptional outcome, not the default one — which
       is what "unless the support proves it informative" means here.
    """
    d = Degeneracy(supports=dict(supports))
    if not supports:
        d.failures.append("no support counts reported")
    # An EMPTY condition is the degeneracy §18.1 is about: a composition that
    # filtered on a category absent from the data, whose answer is then the same
    # nothing however the parameters are drawn.
    for name, count in supports.items():
        if count <= 0:
            d.failures.append(f"condition {name!r} selects {count} records: it matches nothing")
    # ... and the task must range over a real population rather than one
    # hand-picked record. A single-row LOOKUP is a legitimate step inside a
    # composition, so the threshold is applied to the widest condition rather
    # than to every one of them: applied literally to each, it rejected tasks
    # whose only fault was resolving one record on the way to an answer.
    if supports and max(supports.values()) < min_support:
        d.failures.append(
            f"widest condition selects {max(supports.values())} records, needs >= "
            f"{min_support}: the task does not range over a population"
        )

    if answer_is_in_question(question, answer):
        d.failures.append("the question quotes its own answer")

    all_answers = [answer, *other_answers]
    canon = [checkers.canonical(a, kind) for a in all_answers]
    d.draw_answers = canon
    counts = Counter(canon)
    d.distinct_answers = len(counts)
    d.answer_share = counts[canon[0]] / max(1, len(canon))
    d.perturbation_changed = any(not checkers.agree(a, answer, kind) for a in other_answers)

    if d.distinct_answers < 2:
        d.failures.append(
            f"every draw gives the same answer ({canon[0]!r}); the parameter does nothing "
            "and guessing it would always score"
        )
    elif not d.perturbation_changed:
        d.failures.append("changing the sampled parameter did not change the answer")

    if d.answer_share > 0.5:
        d.failures.append(
            f"the answer is the modal outcome of its own family ({d.answer_share:.0%} of draws)"
        )
    if is_trivial(answer, kind) and d.answer_share > trivial_max_share:
        d.failures.append(
            f"trivial answer {canon[0]!r} at {d.answer_share:.0%} of draws; the support does "
            "not show it is informative"
        )
    return d


# ---------------------------------------------------------------------------
# proposal
# ---------------------------------------------------------------------------


def rule_seed(rule_evidence: list[dict], *, limit: int = 20, max_output: int = 700) -> str:
    """Render Stage A's executed rule probes as the generator's seed.

    Only probes whose check actually ran are shown: an errored probe established
    nothing, and a rule family built on it would be built on nothing.
    """
    usable = [e for e in rule_evidence if e.get("ok")][:limit]
    blocks = []
    for e in usable:
        blocks.append(
            f"- rule: {e.get('rule', '')}\n"
            f"  what had to be settled: {e.get('question', '')}\n"
            f"  what running code showed:\n```\n{str(e.get('output', ''))[:max_output]}\n```"
        )
    return "\n".join(blocks)


async def propose(
    author: ChatModel,
    cfg: RunConfig,
    card: str,
    rules: str,
    n: int,
    existing: list[str],
    seed: int,
    interface: str = "",
) -> list[dict]:
    avoid = ""
    if existing:
        avoid = prompts.SYNTH_AVOID.format(
            existing="\n".join(f"- {q}" for q in existing[-30:])
        )
    messages = [
        {
            "role": "system",
            "content": prompts.HARDGEN_SYSTEM.format(
                    n=n,
                    min_draws=cfg.hardgen_min_draws,
                    min_support=cfg.hardgen_min_support,
                    workspace_root=cfg.extra.get("workspace_root", "the workspace"),
                    # The author writes code this pipeline executes, so it needs
                    # the interpreter's properties -- but NOT the turn protocol:
                    # "each reply contains exactly one python code block" makes it
                    # answer with an exploration script instead of a task.
                interface=interface,
            ),
        },
        {
            "role": "user",
            "content": prompts.HARDGEN_USER.format(
                workspace_root=cfg.extra.get("workspace_root", "the workspace directory"),
                card=card,
                rules=rules,
                avoid=avoid,
                n=n,
            ),
        },
    ]
    raw = await author.complete(
        messages, stage="B2.propose", temperature=0.95, max_tokens=13000, seed=seed
    )
    items = _as_items(raw)
    if items is None:
        # The author answered with an exploration script rather than a task
        # definition. One repair round-trip is far cheaper than discarding the
        # 5,000-token preamble this batch already paid for.
        raw = await author.complete(
            messages
            + [
                {"role": "assistant", "content": raw[:1500]},
                {"role": "user", "content": prompts.HARDGEN_REPAIR.format(n=n)},
            ],
            stage="B2.repair",
            temperature=0.6,
            max_tokens=13000,
            seed=seed + 1,
        )
        items = _as_items(raw)
    return items or []


def _as_items(raw: str) -> list[dict] | None:
    try:
        items = extract_json(raw)
    except ValueError:
        return None
    if not isinstance(items, list):
        return None
    return [i for i in items if isinstance(i, dict)]


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------


async def _run_fresh(adapter: EnvAdapter, code: str, tag: str) -> tuple[bool, str]:
    trial = await adapter.open_trial(tag=tag)
    try:
        obs = await trial.run_code(code)
        return obs.ok, obs.text or ""
    finally:
        await trial.close()


def _literal_array(line: str) -> list | None:
    """Parse one printed line as an array, JSON or python.

    `print(some_list_of_dicts)` yields a PYTHON repr — single quotes, `True`,
    `None` — which `json.loads` rejects. Insisting on JSON meant the pipeline
    threw away draws it had successfully computed, and the author had to
    remember to import `json` purely to satisfy a parser. Both spellings are
    accepted; neither is evidence of anything, so nothing is lost by being
    liberal here.
    """
    for parse in (json.loads, ast.literal_eval):
        try:
            value = parse(line)
        except (ValueError, SyntaxError, TypeError):
            continue
        if isinstance(value, list):
            return value
    return None


def parse_draws(output: str, keys: list[str], *, want: int) -> list[dict]:
    """The support code's last printed line is a JSON array of parameter draws."""
    # The array is meant to be the last printed line, but the interpreter may
    # append a line of its own, so scan back for the last line that parses.
    raw = None
    lines = [l.strip() for l in (output or "").splitlines() if l.strip()]
    for line in reversed(lines[-12:]):
        if not line.startswith("["):
            continue
        parsed = _literal_array(line)
        if parsed is not None:
            raw = parsed
            break
    if raw is None:
        return []
    seen: set[str] = set()
    draws: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        # The placeholders must all be present; extra keys are kept, because the
        # reference code may legitimately read a parameter the question does not
        # mention. Requiring exact equality discarded draws that were fine.
        if not set(keys) <= set(item):
            continue
        # values must be scalars: a draw is something that can be printed into a
        # question, not a nested structure.
        if any(isinstance(v, (dict, list)) for v in item.values()):
            continue
        stamp = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if stamp in seen:
            continue
        seen.add(stamp)
        draws.append(item)
    return draws if len(draws) >= want else draws


@dataclass
class Outcome:
    """One candidate's trip through the funnel, kept whether it survives or not."""

    stage: str = "proposed"
    detail: str = ""
    task: PracticeTask | None = None
    #: a candidate that passed every gate EXCEPT the independent derivation.
    #: Kept deliberately: see the note where it is set.
    near_miss: PracticeTask | None = None
    record: dict[str, Any] = field(default_factory=dict)


def task_id(cfg: RunConfig, idx: int, prefix: str = "h") -> str:
    """A task id that cannot collide with one from another run.

    The counter restarts at zero every time generation is restarted, and
    generation appends to the same file, so a plain `h{idx}` silently gave two
    DIFFERENT questions the same id. Downstream that is not cosmetic: the answer
    key is keyed by id, so one question's gold overwrites the other's and half
    the affected rows are then scored against the wrong answer. Five ids
    collided this way before it was caught.
    """
    return f"{prefix}{cfg.extra.get('run_token', '0')}{idx:05d}"


async def verify_one(
    adapter: EnvAdapter,
    author: ChatModel,
    cfg: RunConfig,
    item: dict,
    idx: int,
    terms: list[str],
) -> Outcome:
    out = Outcome()
    template = str(item.get("question_template") or "").strip()
    ref = str(item.get("reference_code") or "").strip()
    support_code = str(item.get("support_code") or "").strip()
    kind = str(item.get("answer_kind") or "exact").strip()
    if kind not in checkers.KINDS:
        kind = "exact"
    keys = placeholders(template)
    out.record = {"idx": idx, "rule": str(item.get("rule") or ""), "template": template}

    if not template or not ref or not support_code or not keys:
        out.detail = "malformed proposal"
        return out
    out.stage = "parsed"

    # -- gate 1: structure, before anything is executed (it is free) ----------
    rep = structure.inspect(
        ref,
        terms,
        min_files=cfg.hardgen_min_files,
        min_chain=cfg.hardgen_min_chain,
        min_answer_files=cfg.hardgen_min_answer_files,
    )
    out.record["structure"] = rep.as_dict()
    if not rep.ok:
        out.stage = "parsed"
        out.detail = "; ".join(rep.failures)
        return out
    out.stage = "structural"

    # -- gate 2: the parameter draws come out of the data ---------------------
    ok, text = await _run_fresh(adapter, support_code, "hg-support")
    draws = parse_draws(text, keys, want=cfg.hardgen_min_draws) if ok else []
    out.record["n_draws"] = len(draws)
    out.record["support_ok"] = ok
    if len(draws) < cfg.hardgen_min_draws:
        # Record what the support code actually printed. "0 usable draws" on its
        # own cannot distinguish code that crashed, code that printed prose, and
        # code that printed draws whose keys do not match the template.
        out.record["support_tail"] = (text or "")[-400:]
        out.detail = (
            f"support code yielded {len(draws)} usable draws "
            f"(ran={ok}, keys={keys})"
        )
        return out
    out.stage = "drawn"

    rng = random.Random(cfg.seed + 7919 * idx)
    rng.shuffle(draws)
    chosen, others = draws[0], draws[1 : cfg.hardgen_draws_per_task]
    question = render_question(template, chosen)
    if not question:
        out.detail = "question template did not render"
        return out

    # -- gate 3: it runs ------------------------------------------------------
    program = render_program(ref, chosen)
    ok, text = await _run_fresh(adapter, program, "hg-ref")
    if not ok:
        out.detail = f"reference did not run: {text[:200]}"
        return out
    supports, answer = parse_execution(text)
    if not answer:
        out.detail = "reference produced no answer"
        return out
    out.stage = "executable"

    # -- gate 4: determinism across FRESH trials ------------------------------
    ok2, text2 = await _run_fresh(adapter, program, "hg-det")
    _, answer2 = parse_execution(text2)
    if not ok2 or not answer2 or not checkers.agree(answer, answer2, kind):
        out.detail = f"non-deterministic: {answer!r} vs {answer2!r}"
        return out
    out.stage = "deterministic"

    # -- gate 5: non-degeneracy, from executed evidence -----------------------
    # The other draws share one trial: they are different programs, so this is
    # not a determinism claim and does not need isolation.
    other_answers: list[str] = []
    if others:
        trial = await adapter.open_trial(tag="hg-perturb")
        try:
            for draw in others:
                obs = await trial.run_code(render_program(ref, draw))
                if obs.ok:
                    _, a = parse_execution(obs.text or "")
                    if a:
                        other_answers.append(a)
        finally:
            await trial.close()
    deg = judge_degeneracy(
        question, answer, kind, supports, other_answers, min_support=cfg.hardgen_min_support
    )
    out.record["degeneracy"] = asdict(deg)
    if not deg.ok:
        out.detail = "; ".join(deg.failures)
        return out
    out.stage = "non_degenerate"

    # -- gate 6: an independent derivation from the question alone ------------
    derived, steps = await _derive_independently(
        adapter, author, cfg, question, seed=cfg.seed + 104729 * idx
    )
    out.record["independent"] = {"answer": derived, "steps": steps}
    if not derived or not checkers.agree(derived, answer, kind):
        out.detail = f"independent derivation disagreed: {derived!r} vs {answer!r}"
        # Keep the whole candidate, not just the verdict. A task that is
        # executed, deterministic and non-degenerate, and on which a competent
        # second derivation got a DIFFERENT answer, is the strongest hardness
        # signal this pipeline produces -- and this gate throws it away because
        # it was designed when reliability, not difficulty, was the binding
        # constraint. Recording it costs nothing and makes the population
        # available to a later round that wants to band it rather than trust it.
        out.near_miss = PracticeTask(
            id=task_id(cfg, idx, prefix="d"),
            question=question,
            answer_kind=kind,
            answer=checkers.canonical(answer, kind),
            reference_code=ref,
            features={
                "files": rep.files,
                "answer_files": rep.answer_files,
                "ops": ["rule-application", *rep.rule_terms[:3]],
                "chain_depth": rep.chain_depth,
                "rule": str(item.get("rule") or ""),
            },
            evidence={
                "params": chosen,
                "supports": supports,
                "draw_answers": deg.draw_answers,
                "determinism_answers": [answer, answer2],
                "independent_answer": derived,
                "independent_steps": steps,
                "disagreement": True,
            },
        )
        return out
    out.stage = "verified"

    out.task = PracticeTask(
        id=f"h{idx:05d}",
        question=question,
        answer_kind=kind,
        answer=checkers.canonical(answer, kind),
        reference_code=ref,
        features={
            "files": rep.files,
            "answer_files": rep.answer_files,
            # `ops` is what the diversity cap buckets on. Using the documented-rule
            # terms the program actually mentions (not the author's declaration)
            # keeps the cap honest.
            "ops": ["rule-application", *rep.rule_terms[:3]],
            "chain_depth": rep.chain_depth,
            "rule": str(item.get("rule") or ""),
        },
        evidence={
            "params": chosen,
            "supports": supports,
            "draw_answers": deg.draw_answers,
            "answer_share": deg.answer_share,
            "perturbation_changed": deg.perturbation_changed,
            "determinism_answers": [answer, answer2],
            "independent_answer": derived,
            "independent_steps": steps,
            "structure": rep.as_dict(),
            "question_template": template,
        },
    )
    return out


FUNNEL_STAGES = (
    "proposed",
    "parsed",
    "structural",
    "drawn",
    "executable",
    "deterministic",
    "non_degenerate",
    "verified",
)


async def run_hardgen(
    adapter: EnvAdapter,
    author: ChatModel,
    cfg: RunConfig,
    card: str,
    rule_evidence: list[dict],
) -> tuple[list[PracticeTask], dict[str, Any]]:
    """Propose, verify and persist. Returns (tasks, funnel)."""
    cfg.ensure_dirs()
    cfg.extra.setdefault("workspace_root", adapter.workspace_root)
    # Distinct per run, so restarting generation into the same directory cannot
    # reissue ids that are already in the file it appends to.
    cfg.extra.setdefault("run_token", f"{int(time.time()) % 100000:05d}")
    terms = structure.rule_terms(
        [e.get("rule", "") for e in rule_evidence]
        + [e.get("question", "") for e in rule_evidence]
    )
    (cfg.logs_dir / "rule_terms.json").write_text(
        json.dumps({"terms": terms}, indent=2), encoding="utf-8"
    )
    rules = rule_seed(rule_evidence)

    funnel: Counter = Counter()
    verified: list[PracticeTask] = []
    asked: list[str] = []
    state = {"idx": 0, "batches": 0}
    sem = asyncio.Semaphore(cfg.hardgen_concurrency)
    lock = asyncio.Lock()
    tasks_path = cfg.artifacts_dir / "hard_tasks.jsonl"
    near_path = cfg.artifacts_dir / "hard_tasks_disagreed.jsonl"
    log = open(cfg.logs_dir / "hardgen.jsonl", "a", encoding="utf-8")
    sink = open(tasks_path, "a", encoding="utf-8")
    near_sink = open(near_path, "a", encoding="utf-8")

    async def guarded(item: dict, i: int) -> Outcome:
        async with sem:
            try:
                return await verify_one(adapter, author, cfg, item, i, terms)
            except Exception as exc:  # noqa: BLE001
                return Outcome(stage="error", detail=f"{type(exc).__name__}: {exc}"[:300])

    async def worker(w: int) -> None:
        """Propose-and-verify in a loop. Several run at once, because a batch
        spends most of its wall clock waiting on trials and on the author."""
        while True:
            async with lock:
                if len(verified) >= cfg.hardgen_target or state["batches"] >= cfg.hardgen_max_batches:
                    return
                state["batches"] += 1
                batch_no = state["batches"]
                base = state["idx"]
                state["idx"] += cfg.hardgen_batch
                avoid = list(asked)
            proposed = await propose(
                author, cfg, card, rules, cfg.hardgen_batch, avoid,
                seed=cfg.seed + 1013 * batch_no + 7 * w,
                interface=getattr(adapter, "code_execution_notes", "")
                or adapter.interface_description,
            )
            if not proposed:
                async with lock:
                    funnel["empty_batch"] += 1
                continue
            async with lock:
                funnel["proposed"] += len(proposed)
                asked.extend(str(p.get("question_template") or "") for p in proposed)
            results = await asyncio.gather(
                *[guarded(item, base + k) for k, item in enumerate(proposed)]
            )
            async with lock:
                for res in results:
                    reached = FUNNEL_STAGES.index(res.stage) if res.stage in FUNNEL_STAGES else -1
                    for s in FUNNEL_STAGES[1 : reached + 1]:
                        funnel[s] += 1
                    if res.stage == "error":
                        funnel["error"] += 1
                    log.write(
                        json.dumps(
                            {"stage": res.stage, "detail": res.detail, **res.record},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    if res.task is not None:
                        verified.append(res.task)
                        sink.write(json.dumps(asdict(res.task), ensure_ascii=False) + "\n")
                    if res.near_miss is not None:
                        near_sink.write(
                            json.dumps(asdict(res.near_miss), ensure_ascii=False) + "\n"
                        )
                log.flush()
                sink.flush()
                near_sink.flush()
                # Spend is dumped every batch, not once at the end. A long
                # generation is routinely stopped early -- when the target is
                # reached, when a diagnosis says to change the prompt -- and a
                # SIGTERM does not run a `finally`, so an end-of-run dump loses
                # the entire accounting for exactly the runs that cost most.
                try:
                    author.spend.dump(str(Path(cfg.out_dir) / "spend_hardgen.json"))
                    author.spend.dump(str(Path(cfg.out_dir) / "spend.json"))
                    (cfg.logs_dir / "hardgen_funnel.json").write_text(
                        json.dumps(
                            {
                                "funnel": {st: funnel[st] for st in FUNNEL_STAGES},
                                "errors": funnel["error"],
                                "empty_batches": funnel["empty_batch"],
                                "batches": state["batches"],
                                "verified": len(verified),
                                "yield_per_proposal": round(
                                    len(verified) / max(1, funnel["proposed"]), 4
                                ),
                                "partial": True,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
                print(
                    f"[B2] batch {batch_no} (w{w}): proposed {len(proposed)}, "
                    f"verified {len(verified)}/{cfg.hardgen_target} "
                    f"(funnel {{{', '.join(f'{s}:{funnel[s]}' for s in FUNNEL_STAGES)}}})",
                    flush=True,
                )

    try:
        await asyncio.gather(*[worker(w) for w in range(cfg.hardgen_workers)])
    finally:
        log.close()
        sink.close()
        near_sink.close()

    summary = {
        "funnel": {s: funnel[s] for s in FUNNEL_STAGES},
        "errors": funnel["error"],
        "empty_batches": funnel["empty_batch"],
        "batches": state["batches"],
        "verified": len(verified),
        "yield_per_proposal": round(len(verified) / max(1, funnel["proposed"]), 4),
        "out": str(tasks_path),
        "disagreements_kept": str(near_path),
    }
    (cfg.logs_dir / "hardgen_funnel.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return verified, summary
