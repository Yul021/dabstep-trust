"""Stage B3, part 3 — writing the question, and checking it by STRUCTURE.

The previous round's reliability gate asked a second model to derive the answer
from the question alone and kept the task only if the two answers matched. It
worked, and it discarded exactly what it was built to find: 45 % of its
disagreements were two competent derivations producing two different numbers,
which is what a hard question looks like from the outside.

So the answer is not re-derived here at all — it does not need to be, because a
graph of verified operations computes it. What still needs checking is that the
QUESTION describes the graph: a faithful verbalisation, not a correct answer.
That check can be made structurally.

Two independent calls:

1. **verbalise** — the author sees the graph in prose (operation names, their
   one-line descriptions, the drawn parameters, the wiring) and writes a natural
   question. It may not use an operation's name and may not write code.
2. **back-translate** — a second call sees ONLY the question and the catalogue of
   verified operations, and returns the graph it thinks the question describes:
   which operations, with which parameters, in which order.

The question is accepted iff the two specifications agree structurally: the same
multiset of operations, the same parameters, and an order consistent with the
graph's dependencies. Nothing about the ANSWER enters this comparison, so a
question can be accepted while being genuinely hard to answer — which is the
whole point.

Mismatches are classified rather than merely counted: a back-translation that
names the wrong operations is a different failure from one that gets the
operations right and the parameters wrong, and only the first says the question
is unfaithful.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from adapt import checkers, prompts
from adapt.graphs import TaskGraph
from adapt.llm import ChatModel, extract_json
from adapt.ops import Operation, library_catalogue

#: mismatch classes, in the order they are decided
MISMATCH_KINDS = ("unparseable", "op_multiset", "params", "order")


@dataclass
class Faithfulness:
    ok: bool = False
    mismatch: str = ""
    detail: str = ""
    spec: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "mismatch": self.mismatch, "detail": self.detail[:300],
                "spec": self.spec[:12]}


def _canon_param(value: Any) -> str:
    """Compare parameters the way a reader would: by value, not by spelling."""
    if value is None:
        return ""
    n = checkers.as_number(value)
    if n is not None:
        return checkers.canonical(n, "numeric")
    return checkers.normalise_scalar(value).casefold()


def _order_consistent(back: list[dict[str, Any]], graph: TaskGraph) -> bool:
    """Is the back-translated sequence a topological order of the graph?

    Greedy: walk the back-translated operations in order and, for each, consume a
    graph node with that operation name all of whose inputs have already been
    consumed. If none is available the order contradicts the dependencies.
    """
    pending = {n.id: set(n.args) for n in graph.nodes}
    names = {n.id: n.op for n in graph.nodes}
    emitted: set[str] = set()
    for item in back:
        want = str(item.get("op") or "")
        ready = [
            nid for nid, deps in pending.items()
            if nid not in emitted and names[nid] == want and deps <= emitted
        ]
        if not ready:
            return False
        emitted.add(ready[0])
    return True


def compare(graph: TaskGraph, back: Any) -> Faithfulness:
    """Structural comparison of a back-translation against the real graph."""
    if not isinstance(back, list) or not back or not all(isinstance(i, dict) for i in back):
        return Faithfulness(mismatch="unparseable", detail=str(back)[:200])
    got_ops = Counter(str(i.get("op") or "") for i in back)
    want_ops = Counter(n.op for n in graph.nodes)
    spec = [{"op": str(i.get("op") or ""), "param": i.get("param")} for i in back]
    if got_ops != want_ops:
        missing = sorted((want_ops - got_ops).elements())
        extra = sorted((got_ops - want_ops).elements())
        return Faithfulness(
            mismatch="op_multiset",
            detail=f"missing={missing} extra={extra}",
            spec=spec,
        )
    got_params = Counter(
        (str(i.get("op") or ""), _canon_param(i.get("param"))) for i in back
    )
    want_params = Counter((n.op, _canon_param(n.param)) for n in graph.nodes)
    if got_params != want_params:
        return Faithfulness(
            mismatch="params",
            detail=f"got={sorted(got_params.elements())[:6]} want={sorted(want_params.elements())[:6]}",
            spec=spec,
        )
    if not _order_consistent(back, graph):
        return Faithfulness(
            mismatch="order",
            detail="the described order contradicts the graph's dependencies",
            spec=spec,
        )
    return Faithfulness(ok=True, spec=spec)


# ---------------------------------------------------------------------------
# the two calls
# ---------------------------------------------------------------------------


async def write_question(
    author: ChatModel,
    graph: TaskGraph,
    ops: dict[str, Operation],
    *,
    description: str,
    workspace_root: str,
    seed: int,
) -> str:
    reply = await author.complete(
        [
            {"role": "system", "content": prompts.VERBALISE_SYSTEM},
            {
                "role": "user",
                "content": prompts.VERBALISE_USER.format(
                    workspace_root=workspace_root,
                    steps=description,
                    names=", ".join(sorted({n.op for n in graph.nodes})),
                ),
            },
        ],
        stage="B3.verbalise",
        temperature=0.7,
        max_tokens=900,
        seed=seed,
    )
    text = (reply or "").strip()
    # a model asked for one paragraph occasionally returns it fenced or labelled
    for marker in ("Question:", "QUESTION:"):
        if text.startswith(marker):
            text = text[len(marker):].strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("text"):
            text = text[4:].strip()
    return text


async def back_translate(
    author: ChatModel,
    question: str,
    catalogue: str,
    *,
    seed: int,
) -> Any:
    reply = await author.complete(
        [
            {"role": "system", "content": prompts.BACKTRANSLATE_SYSTEM},
            {
                "role": "user",
                "content": prompts.BACKTRANSLATE_USER.format(
                    catalogue=catalogue, question=question
                ),
            },
        ],
        stage="B3.backtranslate",
        temperature=0.2,
        max_tokens=1200,
        seed=seed,
    )
    try:
        return extract_json(reply)
    except ValueError:
        return None


def catalogue_for(ops: list[Operation]) -> str:
    """What the back-translator is allowed to see: names, prose, parameters."""
    return library_catalogue(ops, with_types=False)


#: The node identifiers the composer uses. A question that mentions one is
#: describing the pipeline's own plumbing, not the workspace.
_NODE_ID = re.compile(r"\bn\d{1,3}\b")

#: A verbalisation that is a REFUSAL rather than a question. Found by reading the
#: shipped examples: one "question" began "I'm afraid I can't answer that
#: question as it contains a logical contradiction. Step n2 filters ..." and was
#: accepted, because the refusal recites the steps in order and the
#: back-translation therefore recovered them perfectly. The faithfulness check
#: compares structure, so a faithful description of the graph passes it whether
#: or not the description is a question.
_REFUSAL = re.compile(
    r"\b(i (?:am|'m) (?:afraid|sorry)|i cannot|i can't|as an ai|"
    r"there is no (?:valid|sensible) question|this (?:question|task) is "
    r"(?:impossible|contradictory))\b",
    re.I,
)


def uses_operation_name(question: str, ops: dict[str, Operation]) -> list[str]:
    """Internal vocabulary leaking into the question text.

    A question that names one of the pipeline's operations, or one of the
    composer's node identifiers, is not a question a user of this workspace
    would ask — and naming an operation would make the back-translation trivial.
    """
    text = question or ""
    low = text.casefold()
    found = [name for name in ops if name.casefold() in low]
    found += sorted(set(_NODE_ID.findall(text)))
    return sorted(set(found))


def is_refusal(question: str) -> bool:
    """Did the verbaliser decline instead of writing a question?"""
    return bool(_REFUSAL.search(question or ""))


def dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
