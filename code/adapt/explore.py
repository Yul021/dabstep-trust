"""Stage A — explore the workspace, then write a workspace card and a fact log.

Three phases, all environment-agnostic:

1. an exploration episode in one trial with a generous step budget, driven by
   the author model and the adapter's interface description;
2. a card written *from the transcript only* — the writer sees the code that was
   run and the output it produced, never the explorer's claims about them;
3. fact extraction and verification: each claim in the card is turned into a
   check, the check is EXECUTED in a fresh trial, and a judge decides whether
   the observed output supports the claim. Unsupported claims are marked, and
   refuted ones are struck from the card.

Phase 3 is the part that makes the card worth trusting: a model that has read a
truncated print will happily assert what it half-saw, and the only cure is to run
the check and look.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from adapt import prompts
from adapt.config import RunConfig
from adapt.envs.base import EnvAdapter
from adapt.llm import ChatModel, extract_code, extract_json

#: outputs longer than this are trimmed before they go into a *prompt* (the
#: environment does its own truncation before we ever see them; this second cut
#: only keeps the transcript affordable).
OBS_PROMPT_CHARS = 2500


@dataclass
class ExploreStep:
    step: int
    reply: str
    code: str
    observation: str
    ok: bool


@dataclass
class Fact:
    claim: str
    kind: str
    check: str
    output: str
    status: str  # supported | refuted | inconclusive | error
    note: str = ""
    #: the card line this claim was taken from, copied verbatim by the author.
    #: Pruning matches on this exactly, so a claim can only ever strike the line
    #: it actually came from (v0 matched by word overlap and struck the wrong
    #: lines).
    line: str = ""


@dataclass
class StageAResult:
    card: str
    facts: list[Fact] = field(default_factory=list)
    steps: list[ExploreStep] = field(default_factory=list)
    card_tokens_est: int = 0
    rule_evidence: list[dict] = field(default_factory=list)


def _clip(text: str, limit: int = OBS_PROMPT_CHARS) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2 :]
    return f"{head}\n... [{len(text) - limit} characters not shown] ...\n{tail}"


def estimate_tokens(text: str) -> int:
    """Cheap, tokenizer-free estimate; only used to enforce the card's size cap."""
    return max(1, round(len(text) / 3.6))


async def explore(
    adapter: EnvAdapter,
    author: ChatModel,
    cfg: RunConfig,
    *,
    log_path: Path | None = None,
) -> list[ExploreStep]:
    """Phase 1: one long episode of author-driven exploration."""
    system = prompts.EXPLORE_SYSTEM.format(
        interface=adapter.interface_description, budget=cfg.explore_steps
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": prompts.EXPLORE_FIRST_USER.format(workspace_root=adapter.workspace_root),
        },
    ]
    steps: list[ExploreStep] = []
    stop = list(getattr(adapter, "stop_sequences", []) or []) or None
    trial = await adapter.open_trial(tag="explore")
    try:
        for i in range(cfg.explore_steps):
            reply = await author.complete(
                messages, stage="A.explore", temperature=cfg.author_temperature,
                seed=cfg.seed + i, stop=stop,
            )
            code = extract_code(reply)
            if not code.strip():
                obs_text, ok = "No code block was found in your reply. Reply with one fenced code block.", False
            else:
                obs = await trial.run_code(code)
                obs_text, ok = obs.text, obs.ok
                if obs.is_final:
                    # `final_answer` ends the episode in this environment; the
                    # explorer is not supposed to call it, so tell it so and stop.
                    obs_text = "You ended the session. Exploration is over."
                    steps.append(ExploreStep(i, reply, code, obs_text, ok))
                    break
            steps.append(ExploreStep(i, reply, code, obs_text, ok))
            if log_path is not None:
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(steps[-1]), ensure_ascii=False) + "\n")
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": prompts.EXPLORE_STEP_USER.format(
                        observation=_clip(obs_text),
                        remaining=cfg.explore_steps - i - 1,
                        nudge=prompts.EXPLORE_NUDGES[i % len(prompts.EXPLORE_NUDGES)],
                    ),
                }
            )
            # keep the context bounded: drop the oldest exchange once it is long
            if len(messages) > 2 + 2 * 14:
                del messages[2:4]
    finally:
        await trial.close()
    return steps


def transcript(steps: list[ExploreStep], *, per_step_chars: int = 1800) -> str:
    """The evidence the card writer sees: code + real output, never the prose."""
    blocks = []
    for s in steps:
        blocks.append(
            f"### step {s.step}\ncode:\n```\n{s.code.strip()}\n```\noutput:\n```\n{_clip(s.observation, per_step_chars)}\n```"
        )
    return "\n\n".join(blocks)


async def write_card(author: ChatModel, cfg: RunConfig, steps: list[ExploreStep]) -> str:
    """Phase 2: the card, written from the executed record only."""
    text = await author.complete(
        [
            {
                "role": "system",
                "content": prompts.EXPLORE_CARD_SYSTEM.format(max_tokens=cfg.card_max_tokens),
            },
            {
                "role": "user",
                "content": prompts.EXPLORE_CARD_USER.format(transcript=transcript(steps)),
            },
        ],
        stage="A.card",
        temperature=0.2,
        max_tokens=int(cfg.card_max_tokens * 2.2),
        seed=cfg.seed,
    )
    return text.strip()


async def verify_facts(
    adapter: EnvAdapter,
    author: ChatModel,
    cfg: RunConfig,
    card: str,
) -> list[Fact]:
    """Phase 3: turn the card into checks, run them, judge the output."""
    raw = await author.complete(
        [
            {"role": "system", "content": prompts.FACTS_SYSTEM},
            {
                "role": "user",
                "content": prompts.FACTS_USER.format(
                    workspace_root=adapter.workspace_root, card=card
                ),
            },
        ],
        stage="A.facts",
        temperature=0.2,
        max_tokens=6000,
        seed=cfg.seed,
    )
    try:
        proposed = extract_json(raw)
    except ValueError:
        return []
    if not isinstance(proposed, list):
        return []

    facts: list[Fact] = []
    trial = await adapter.open_trial(tag="facts")
    try:
        for item in proposed:
            if not isinstance(item, dict):
                continue
            claim = str(item.get("claim") or "").strip()
            check = str(item.get("check") or "").strip()
            kind = str(item.get("kind") or "measurement")
            line = str(item.get("line") or "").strip()
            if not claim or not check:
                continue
            obs = await trial.run_code(check)
            output = _clip(obs.text, 1200)
            if not obs.ok:
                facts.append(
                    Fact(claim, kind, check, output, "error", "check did not run", line)
                )
                continue
            verdict = await author.complete(
                [
                    {"role": "system", "content": prompts.FACTS_JUDGE_SYSTEM},
                    {
                        "role": "user",
                        "content": prompts.FACTS_JUDGE_USER.format(
                            claim=claim, code=check, output=output
                        ),
                    },
                ],
                stage="A.judge",
                temperature=0.0,
                max_tokens=400,
            )
            try:
                parsed = extract_json(verdict)
                status = str(parsed.get("status") or "inconclusive")
                note = str(parsed.get("note") or "")
            except (ValueError, AttributeError):
                status, note = "inconclusive", "unparsable verdict"
            if status not in ("supported", "refuted", "inconclusive"):
                status = "inconclusive"
            facts.append(Fact(claim, kind, check, output, status, note, line))
    finally:
        await trial.close()
    return facts


async def probe_rule_application(
    adapter: EnvAdapter, author: ChatModel, cfg: RunConfig, card: str
) -> tuple[str, list[dict]]:
    """Establish, by execution, how each documented rule applies to the data.

    A rule quoted out of documentation is not usable until you know the
    conventions of the fields it ranges over: what an absent value means for it,
    whether a field it matches on holds a collection, whether something that
    looks numeric is a range encoded as text, whether the files it spans
    reconcile. v0's card carried the rules but not these conventions, and the
    policy's failures were full of exactly this.

    Returns (bullets, evidence) — the bullets go into the card under the
    documented-rules section, the evidence into the run log.
    """
    raw = await author.complete(
        [
            {"role": "system", "content": prompts.RULES_SYSTEM},
            {
                "role": "user",
                "content": prompts.RULES_USER.format(
                    workspace_root=adapter.workspace_root, card=card
                ),
            },
        ],
        stage="A.rules",
        temperature=0.3,
        max_tokens=6000,
        seed=cfg.seed,
    )
    try:
        proposed = extract_json(raw)
    except ValueError:
        return "", []
    if not isinstance(proposed, list):
        return "", []

    evidence: list[dict] = []
    trial = await adapter.open_trial(tag="rules")
    try:
        for item in proposed[:40]:
            if not isinstance(item, dict):
                continue
            check = str(item.get("check") or "").strip()
            if not check:
                continue
            obs = await trial.run_code(check)
            evidence.append(
                {
                    "rule": str(item.get("rule") or ""),
                    "question": str(item.get("question") or ""),
                    "check": check,
                    "output": _clip(obs.text, 900),
                    "ok": obs.ok,
                }
            )
    finally:
        await trial.close()

    usable = [e for e in evidence if e["ok"]]
    if not usable:
        return "", evidence
    rendered = "\n\n".join(
        f"rule: {e['rule']}\nquestion: {e['question']}\ncode:\n```\n{e['check']}\n```\n"
        f"output:\n```\n{e['output']}\n```"
        for e in usable
    )
    bullets = await author.complete(
        [
            {
                "role": "system",
                "content": prompts.RULES_SUMMARY_SYSTEM.format(max_tokens=500),
            },
            {"role": "user", "content": prompts.RULES_SUMMARY_USER.format(evidence=rendered)},
        ],
        stage="A.rules_summary",
        temperature=0.2,
        max_tokens=1600,
        seed=cfg.seed,
    )
    return bullets.strip(), evidence


_HEADING = re.compile(r"^##\s", re.M)


def prune_card(card: str, facts: list[Fact]) -> tuple[str, list[Fact]]:
    """Strike ONLY refuted claims, and only from the exact line they came from.

    Two deliberate changes from v0, both of which cost it real content:

    * A line is struck only when its check **refuted** it. An inconclusive or
      errored check is not evidence of anything; v0 let those flow into the card
      as "open questions", which is noise, and its fuzzy matcher sometimes struck
      a line on the strength of one.
    * Matching is exact. The author copies the card line the claim came from into
      `Fact.line`, and only that line can be struck. v0 matched by content-word
      overlap and demonstrably removed a true line while leaving a refuted one in
      place.

    Returns the pruned card and the facts that could not be resolved, which the
    caller writes to a separate file rather than into the card.
    """
    lines = card.splitlines()
    struck: set[int] = set()
    for fact in facts:
        if fact.status != "refuted" or not fact.line:
            continue
        target = fact.line.strip()
        for i, line in enumerate(lines):
            if i in struck or line.startswith("#"):
                continue
            if line.strip() == target:
                struck.add(i)
                break
    out = "\n".join(l for i, l in enumerate(lines) if i not in struck).rstrip()
    unresolved = [f for f in facts if f.status in ("inconclusive", "error")]
    return out + "\n", unresolved


def add_rule_notes(card: str, bullets: str) -> str:
    """Append the executed rule-application notes to the documented-rules section."""
    if not bullets.strip():
        return card
    lines = card.splitlines()
    heading = "Documented definitions and rules"
    idx = next((i for i, l in enumerate(lines) if l.strip().lstrip("#").strip() == heading), None)
    block = ["", "How these rules apply to the data (each checked by running code):"] + [
        b if b.strip().startswith("-") else f"- {b.strip()}"
        for b in bullets.splitlines()
        if b.strip()
    ]
    if idx is None:
        return "\n".join(lines + ["", f"## {heading}"] + block).rstrip() + "\n"
    end = len(lines)
    for j in range(idx + 1, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break
    while end > idx + 1 and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[:end] + block + lines[end:]).rstrip() + "\n"


def enforce_cap(card: str, max_tokens: int) -> str:
    """Trim the card to the budget WITHOUT emptying any section.

    v0 trimmed from the end, which is fine while the card is short and
    catastrophic once it is not: on the v0.1 card it deleted every line of
    *Measured facts* and *Pitfalls* — the two sections the practice-task author
    draws its concrete values from — while leaving the earlier sections whole.

    Instead, repeatedly drop the longest line from whichever section currently
    has the most content lines. The cut lands on the section that can best
    afford it, and a section is never reduced below one line.
    """
    if estimate_tokens(card) <= max_tokens:
        return card
    budget = int(max_tokens * 3.6)

    lines = card.splitlines()
    # section index -> list of line indices that are droppable content
    sections: dict[int, list[int]] = {}
    current = -1
    for i, line in enumerate(lines):
        if line.startswith("## "):
            current = i
            sections[current] = []
        elif line.strip() and current in sections:
            sections[current].append(i)

    dropped: set[int] = set()
    while len("\n".join(l for i, l in enumerate(lines) if i not in dropped)) > budget:
        # the fullest section, by remaining content lines
        candidates = {
            s: [i for i in idxs if i not in dropped]
            for s, idxs in sections.items()
        }
        fullest = max(candidates.items(), key=lambda kv: len(kv[1]), default=(None, []))
        if fullest[0] is None or len(fullest[1]) <= 1:
            break  # every section is down to its last line; stop rather than gut one
        victim = max(fullest[1], key=lambda i: len(lines[i]))
        dropped.add(victim)

    kept = [l for i, l in enumerate(lines) if i not in dropped]
    return "\n".join(kept).rstrip() + "\n"


def load_steps(path: Path) -> list[ExploreStep]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(ExploreStep(**json.loads(line)))
    return rows


async def run_stage_a(
    adapter: EnvAdapter, author: ChatModel, cfg: RunConfig
) -> StageAResult:
    """Explore, write the card, verify it. Each phase's output is persisted as
    soon as it exists, so a later phase's failure never discards an earlier
    phase's model spend."""
    cfg.ensure_dirs()
    log_path = cfg.logs_dir / "explore_steps.jsonl"
    if log_path.exists() and len(load_steps(log_path)) >= cfg.explore_steps:
        steps = load_steps(log_path)
        print(f"[A] reusing {len(steps)} logged exploration steps", flush=True)
    else:
        steps = await explore(adapter, author, cfg, log_path=log_path)

    raw_card_path = cfg.logs_dir / "card_raw.md"
    if raw_card_path.exists():
        card = raw_card_path.read_text(encoding="utf-8")
        print("[A] reusing the card draft", flush=True)
    else:
        card = await write_card(author, cfg, steps)
        raw_card_path.write_text(card, encoding="utf-8")

    facts_path = cfg.logs_dir / "facts_raw.jsonl"
    if facts_path.exists():
        facts = [Fact(**json.loads(l)) for l in facts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[A] reusing {len(facts)} verified facts", flush=True)
    else:
        facts = await verify_facts(adapter, author, cfg, card)
        with open(facts_path, "w", encoding="utf-8") as fh:
            for f in facts:
                fh.write(json.dumps(asdict(f), ensure_ascii=False) + "\n")

    card, unresolved = prune_card(card, facts)

    # How the documented rules actually apply to the data, established by
    # execution. Runs against the pruned card so it does not chase a struck line.
    rules_path = cfg.logs_dir / "rule_probes.json"
    if rules_path.exists():
        saved = json.loads(rules_path.read_text(encoding="utf-8"))
        rule_bullets, rule_evidence = saved["bullets"], saved["evidence"]
        print(f"[A] reusing {len(rule_evidence)} rule probes", flush=True)
    else:
        rule_bullets, rule_evidence = await probe_rule_application(adapter, author, cfg, card)
        rules_path.write_text(
            json.dumps({"bullets": rule_bullets, "evidence": rule_evidence}, indent=2),
            encoding="utf-8",
        )
    card = enforce_cap(add_rule_notes(card, rule_bullets), cfg.card_max_tokens)

    (cfg.artifacts_dir / "workspace_card.md").write_text(card, encoding="utf-8")
    with open(cfg.artifacts_dir / "facts.jsonl", "w", encoding="utf-8") as fh:
        for f in facts:
            fh.write(json.dumps(asdict(f), ensure_ascii=False) + "\n")
    # Unresolved claims are kept OUT of the card and recorded beside it: an
    # unverified statement in the card is worse than no statement.
    with open(cfg.artifacts_dir / "facts_unverified.jsonl", "w", encoding="utf-8") as fh:
        for f in unresolved:
            fh.write(json.dumps({**asdict(f), "flag": "unverified"}, ensure_ascii=False) + "\n")
    return StageAResult(
        card=card,
        facts=facts,
        steps=steps,
        card_tokens_est=estimate_tokens(card),
        rule_evidence=rule_evidence,
    )
