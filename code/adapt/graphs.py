"""Stage B3, part 2 — task graphs whose answers are correct by construction.

A task here is a typed DAG of verified operations. The pipeline composes it, the
pipeline draws every parameter from the data's own support, and the gold answer
is **what executing the graph prints**. Nothing is asked of a model about
whether the answer is right: given operations that have each passed their own
battery, the composition's output is right because it is the composition's
output.

Three things are load-bearing and all three are done by this module rather than
by an author:

* **wiring.** Operations declare opaque type tags; the composer matches an
  output tag to an input tag by string equality and knows nothing else about
  them. Two operations compose iff their tags agree.
* **parameters.** Every free parameter is drawn from the list the operation's
  own support code read out of the workspace. A value the author wrote down is
  never used, so the same graph can be re-run on a *different* draw — which is
  what makes the non-degeneracy checks possible at all.
* **difficulty.** Depth, the number of files the answer depends on, the number
  of documented rules that interact, and whether an intermediate vocabulary has
  to be mapped are graph properties, measured off the graph, not adjectives in a
  prompt.

The degeneracy checks are the ones the hard-task generator already established
(`adapt.hardgen.judge_degeneracy`): no condition may select nothing, the widest
must range over a population, the question must not quote its answer, the draws
must produce more than one answer, and the answer must not be its own family's
modal or trivial outcome. They are reused rather than rewritten, because they
are about an answer distribution and nothing about where the distribution came
from.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from adapt import checkers, structure
from adapt.ops import TERMINAL_PREFIXES, Operation

#: Bound to every graph program before the operations are defined. `_cf_support`
#: is the support-count helper: it reports how many RECORDS an intermediate
#: holds, and deliberately reports 1 for a scalar — a string's length is not a
#: support size, and counting it as one made a one-character answer look like a
#: condition that selects one record.
GRAPH_PRELUDE = '''
def _cf_support(x):
    # One type at a time: the interpreter this runs in does not define `bytes`,
    # and an isinstance tuple naming it fails with "the variable is not defined".
    #
    # And the count is ASSIGNED inside the `try`, never returned from inside it:
    # this interpreter implements `return` by raising, so `except Exception`
    # swallows it. Written the other way, every support count in every graph came
    # back as 1, the min-support check failed all 63 tasks of a run for "the task
    # does not range over a population", and nothing anywhere said why.
    if x is None or isinstance(x, str) or isinstance(x, int) or isinstance(x, float) or isinstance(x, bool):
        return 1
    n = 1
    try:
        n = int(len(x))
    except Exception:
        n = 1
    return n
'''


@dataclass
class Node:
    """One application of one operation."""

    id: str
    op: str
    args: list[str] = field(default_factory=list)
    #: the drawn value of the operation's free parameter, if it has one
    param: Any = None
    out_type: str = ""


@dataclass
class TaskGraph:
    nodes: list[Node]
    answer: str
    level: int = 0
    #: measured off the graph, never declared
    depth: int = 0
    width: int = 0
    files: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    maps: int = 0

    def node(self, node_id: str) -> Node:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    @property
    def params(self) -> dict[str, Any]:
        return {n.id: n.param for n in self.nodes if n.param is not None}

    @property
    def op_names(self) -> list[str]:
        return [n.op for n in self.nodes]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def signature(self) -> tuple:
        """What the diversity cap buckets on: the SHAPE, not the draw."""
        return (tuple(sorted(self.op_names)), self.depth, tuple(sorted(self.files)))


@dataclass
class LevelSpec:
    """A difficulty level, expressed only in graph properties."""

    min_depth: int
    max_depth: int
    min_files: int
    min_rules: int
    require_map: bool

    def satisfied_by(self, g: TaskGraph) -> list[str]:
        missing = []
        if not (self.min_depth <= g.depth <= self.max_depth):
            missing.append(f"depth {g.depth} outside [{self.min_depth}, {self.max_depth}]")
        if len(g.files) < self.min_files:
            missing.append(f"{len(g.files)} file(s), needs {self.min_files}")
        if len(g.rules) < self.min_rules:
            missing.append(f"{len(g.rules)} documented rule(s), needs {self.min_rules}")
        if self.require_map and g.maps < 1:
            missing.append("no intermediate vocabulary is mapped")
        return missing


#: The four difficulty knobs the design names, crossed into four levels. Every
#: threshold is a property of the composed graph and is measured by executing or
#: parsing, never taken from a description.
LEVELS: dict[int, LevelSpec] = {
    1: LevelSpec(min_depth=2, max_depth=3, min_files=1, min_rules=0, require_map=False),
    2: LevelSpec(min_depth=3, max_depth=5, min_files=2, min_rules=1, require_map=False),
    3: LevelSpec(min_depth=4, max_depth=7, min_files=2, min_rules=1, require_map=True),
    4: LevelSpec(min_depth=5, max_depth=9, min_files=3, min_rules=2, require_map=True),
}


def is_terminal(op: Operation) -> bool:
    return any(op.out_type.startswith(p) for p in TERMINAL_PREFIXES)


#: `op_files` parses an operation's source, and the composer calls it for every
#: node of every candidate graph. Composition is a randomised search with
#: rejection, so that is hundreds of thousands of parses of a few dozen fixed
#: strings; measured, it was most of the composition phase's wall clock.
_FILES_CACHE: dict[str, list[str]] = {}


def op_files(op: Operation) -> list[str]:
    """Files an operation's own code names, by parsing it. Cached by name+source."""
    key = f"{op.name}:{len(op.code)}:{hash(op.code)}"
    hit = _FILES_CACHE.get(key)
    if hit is None:
        hit = sorted(structure.named_files(op.code))
        _FILES_CACHE[key] = hit
    return list(hit)


# ---------------------------------------------------------------------------
# composition
# ---------------------------------------------------------------------------


def compose(
    ops: list[Operation],
    level: int,
    rng: random.Random,
    *,
    attempts: int = 400,
) -> TaskGraph | None:
    """Build one graph meeting a level's requirements, or give up.

    Randomised search with rejection. It is cheap — no model call, no trial — so
    giving up and trying again is the right shape, and the acceptance rate is
    itself a measurement of how composable the library is.
    """
    spec = LEVELS[level]
    by_name = {o.name: o for o in ops}
    sources = [o for o in ops if o.arity == 0]
    if not sources:
        return None
    for _ in range(attempts):
        g = _grow(ops, by_name, spec, rng)
        if g is None:
            continue
        if not spec.satisfied_by(g):
            return g
    return None


def _grow(
    ops: list[Operation],
    by_name: dict[str, Operation],
    spec: LevelSpec,
    rng: random.Random,
) -> TaskGraph | None:
    nodes: list[Node] = []
    depth: dict[str, int] = {}
    by_type: dict[str, list[str]] = {}
    counter = 0

    # What the LEVEL still wants, tracked as the graph grows. Without this the
    # loop stops the moment it has a writable answer, and since a number is both
    # the commonest output and a terminal one, a graph essentially never routes
    # through a mapping: levels that require one composed 0 times in 4,000
    # attempts against a library that contained a perfectly reachable mapping.
    have_files: set[str] = set()
    have_rules: set[str] = set()
    have_maps = 0

    def add(op: Operation, args: list[str]) -> str:
        nonlocal counter, have_maps
        counter += 1
        nid = f"n{counter}"
        param = rng.choice(op.support) if op.has_param and op.support else None
        nodes.append(Node(id=nid, op=op.name, args=list(args), param=param, out_type=op.out_type))
        depth[nid] = 1 + max([depth[a] for a in args] or [0])
        by_type.setdefault(op.out_type, []).append(nid)
        have_files.update(op_files(op))
        if op.is_rule_bearing:
            have_rules.add(op.name)
        if op.kind == "map":
            have_maps += 1
        return nid

    def wanting() -> tuple[bool, bool, bool]:
        """(more files, more documented rules, a mapping) still needed."""
        return (
            len(have_files) < spec.min_files,
            len(have_rules) < spec.min_rules,
            spec.require_map and have_maps < 1,
        )

    def advances(op: Operation) -> bool:
        need_files, need_rules, need_map = wanting()
        if need_map and op.kind == "map":
            return True
        if need_rules and op.is_rule_bearing:
            return True
        if need_files and not set(op_files(op)) <= have_files:
            return True
        return False

    sources = [o for o in ops if o.arity == 0]
    # one or two independent roots: a second root is what lets a two-input
    # operation combine two lineages rather than folding one into itself
    n_roots = 1 if rng.random() < 0.45 else 2
    for _ in range(min(n_roots, len(sources))):
        add(rng.choice(sources), [])

    target_depth = rng.randint(spec.min_depth, spec.max_depth)
    last = nodes[-1].id
    for _ in range(spec.max_depth * 4):
        if (
            depth[last] >= target_depth
            and is_terminal(by_name[nodes[-1].op])
            and not any(wanting())
        ):
            break
        # prefer an operation that consumes the newest node, so the chain
        # deepens instead of spreading into independent lookups
        choices = []
        for op in ops:
            if op.arity == 0:
                continue
            if not all(t in by_type and by_type[t] for t in op.in_types):
                continue
            consumes_last = by_name[nodes[-1].op].out_type in op.in_types
            weight = 3 if consumes_last else 1
            if depth[last] >= target_depth and not is_terminal(op):
                weight = 1
            # an operation that supplies something the level still wants is worth
            # far more than one that merely continues the chain
            if advances(op):
                weight += 8
            choices.extend([op] * weight)
        if not choices:
            break
        op = rng.choice(choices)
        args: list[str] = []
        used: set[str] = set()
        for t in op.in_types:
            pool = [n for n in by_type.get(t, []) if n not in used] or by_type.get(t, [])
            if not pool:
                args = []
                break
            # bias towards the deepest available node of that type
            pool = sorted(pool, key=lambda n: depth[n])
            pick = pool[-1] if rng.random() < 0.7 else rng.choice(pool)
            args.append(pick)
            used.add(pick)
        if not args:
            continue
        last = add(op, args)
        if depth[last] >= target_depth and is_terminal(op) and not any(wanting()):
            break

    if not is_terminal(by_name[nodes[-1].op]):
        return None
    answer = nodes[-1].id
    kept = _prune(nodes, answer)
    if len(kept) < 2:
        return None
    # A graph with no drawn parameter is not a question about anything: there is
    # only one of it, nothing to perturb it against, and the non-degeneracy
    # checks all compare an answer against the answers other draws produce. It
    # would also generate a program that never reads `PARAMS`, which the
    # execution contract refuses — correctly.
    if not any(n.param is not None for n in kept):
        return None
    g = TaskGraph(nodes=kept, answer=answer, level=0)
    _measure(g, by_name, depth)
    return g


def _prune(nodes: list[Node], answer: str) -> list[Node]:
    """Drop every node the answer does not depend on.

    A node the answer ignores is a step the question would describe and nobody
    would need to take — and it would inflate every difficulty measurement.
    """
    index = {n.id: n for n in nodes}
    seen: set[str] = set()
    stack = [answer]
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        stack.extend(index[nid].args)
    return [n for n in nodes if n.id in seen]


def _measure(g: TaskGraph, by_name: dict[str, Operation], depth: dict[str, int]) -> None:
    g.depth = depth.get(g.answer, 0)
    g.width = sum(1 for n in g.nodes if not n.args)
    files: set[str] = set()
    rules: list[str] = []
    maps = 0
    for n in g.nodes:
        op = by_name[n.op]
        files.update(op_files(op))
        if op.is_rule_bearing:
            rules.append(op.name)
        if op.kind == "map":
            maps += 1
    g.files = sorted(files)
    g.rules = sorted(set(rules))
    g.maps = maps


def redraw(g: TaskGraph, ops: dict[str, Operation], rng: random.Random) -> TaskGraph:
    """The same graph on a different draw of its parameters.

    Without this there is nothing to perturb against, and the non-degeneracy
    checks are not merely hard but impossible: every one of them compares an
    answer against the answers other draws produce.
    """
    nodes = []
    for n in g.nodes:
        op = ops[n.op]
        param = n.param
        if op.has_param and len(op.support) > 1:
            alts = [v for v in op.support if json.dumps(v, sort_keys=True, default=str)
                    != json.dumps(n.param, sort_keys=True, default=str)]
            param = rng.choice(alts) if alts else n.param
        nodes.append(Node(id=n.id, op=n.op, args=list(n.args), param=param, out_type=n.out_type))
    out = TaskGraph(nodes=nodes, answer=g.answer, level=g.level, depth=g.depth,
                    width=g.width, files=list(g.files), rules=list(g.rules), maps=g.maps)
    return out


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def render_program(g: TaskGraph, ops: dict[str, Operation]) -> str:
    """The graph as a program obeying the generator's execution contract.

    The PIPELINE writes this, which is why the contract holds by construction:
    `PARAMS` is read for every drawn value, every `SUPPORTS` entry is a computed
    count of the records an intermediate holds, `ANSWER` is bound and nothing is
    printed. `adapt.structure.contract_report` is still run over it — a contract
    that is only true by inspection of the generator is not checked at all.
    """
    params = {n.id: n.param for n in g.nodes if n.param is not None}
    body = [f"{structure.PARAMS_NAME} = {params!r}", GRAPH_PRELUDE.strip(), ""]
    for name in sorted({n.op for n in g.nodes}):
        body.append(ops[name].code.strip())
        body.append("")
    order = _topological(g)
    for nid in order:
        n = g.node(nid)
        args = list(n.args)
        if n.param is not None:
            args.append(f'{structure.PARAMS_NAME}[{n.id!r}]')
        body.append(f"{nid} = {n.op}({', '.join(args)})")
    # ONE dict display, after every node is bound, rather than an empty dict
    # filled in by item assignments: the contract check reads the display, and a
    # display that is empty where it is written says nothing is computed.
    entries = ", ".join(f"{nid!r}: _cf_support({nid})" for nid in order)
    body.append(f"{structure.SUPPORTS_NAME} = {{{entries}}}")
    body.append(f"{structure.ANSWER_NAME} = {g.answer}")
    return "\n".join(body)


def _topological(g: TaskGraph) -> list[str]:
    done: list[str] = []
    seen: set[str] = set()

    def visit(nid: str) -> None:
        if nid in seen:
            return
        seen.add(nid)
        for a in g.node(nid).args:
            visit(a)
        done.append(nid)

    visit(g.answer)
    return done


def answer_files(g: TaskGraph, ops: dict[str, Operation]) -> list[str]:
    """Files the ANSWER transitively depends on, walked over the GRAPH.

    `adapt.structure.answer_dependency_files` walks a program's def-use graph,
    which cannot see through a function call into the file the function opens.
    Here the dependency structure is the graph itself, so the walk is exact
    rather than a parse-level approximation — and the file names still come from
    parsing each operation's own source.
    """
    seen: set[str] = set()
    stack = [g.answer]
    files: set[str] = set()
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        n = g.node(nid)
        files.update(op_files(ops[n.op]))
        stack.extend(n.args)
    return sorted(files)


# ---------------------------------------------------------------------------
# the answer, and how it must be expressed
# ---------------------------------------------------------------------------

#: What the pipeline appends to every question so the requested FORM of the
#: answer is never in doubt. Generic: about the shape of an answer, never about
#: any subject matter. The gold is canonicalised the same way, so a solver that
#: follows the instruction and a solver that is right agree.
FORMAT_CLAUSES = {
    "integer": "Give the answer as a whole number, and nothing else.",
    "decimal": "Give the answer as a number rounded to 4 decimal places, and nothing else.",
    "set": "Give the members separated by commas, and nothing else. Their order does not matter.",
    "exact": "Give the value exactly as it appears in the data, and nothing else.",
}

ROUNDING = 4


def infer_answer_kind(raw: str) -> tuple[str, str]:
    """(checker kind, format clause key), from the executed answer alone.

    The author is not asked what kind of answer its task has; the executed value
    says. A declared kind that disagreed with the value is one more thing that
    could be wrong for no benefit.
    """
    text = (raw or "").strip()
    if text.startswith(("[", "(")) and text.endswith(("]", ")")):
        return "set", "set"
    if checkers.as_number(text) is not None:
        n = checkers.as_number(text)
        return "numeric", ("integer" if n is not None and float(n).is_integer() else "decimal")
    if "," in text and len(checkers.split_set(text)) > 1:
        return "set", "set"
    return "exact", "exact"


def canonical_answer(raw: str, kind: str, clause: str) -> str:
    """The gold, rounded exactly the way the question asks for it."""
    if kind == "numeric":
        n = checkers.as_number(raw)
        if n is None:
            return checkers.canonical(raw, kind)
        return checkers.canonical(round(n) if clause == "integer" else round(n, ROUNDING), kind)
    return checkers.canonical(raw, kind)


def with_format_clause(question: str, clause: str) -> str:
    text = (question or "").strip()
    instruction = FORMAT_CLAUSES[clause]
    if instruction.lower() in text.lower():
        return text
    return f"{text}\n\n{instruction}"


# ---------------------------------------------------------------------------
# what the author is shown when it verbalises a graph
# ---------------------------------------------------------------------------


def describe(g: TaskGraph, ops: dict[str, Operation]) -> str:
    """The graph in prose the author can verbalise, with no code in it.

    Operation NAMES are included: the verbalisation prompt then forbids them in
    the question, and the back-translation is given the same catalogue, so the
    two halves are talking about the same vocabulary. What is never included is
    the operations' code, or the answer.
    """
    lines = []
    for nid in _topological(g):
        n = g.node(nid)
        op = ops[n.op]
        src = ", ".join(n.args) if n.args else "the workspace"
        line = f"{nid}. {op.name} ({op.doc}) applied to {src}"
        if n.param is not None:
            line += f", with {op.param.get('name', 'its parameter')} = {n.param!r}"  # type: ignore[union-attr]
        lines.append(line)
    lines.append(f"The answer is the result of {g.answer}.")
    return "\n".join(lines)


def spec_of(g: TaskGraph) -> list[dict[str, Any]]:
    """The structural specification a back-translation is compared against."""
    out = []
    for nid in _topological(g):
        n = g.node(nid)
        out.append({"op": n.op, "param": n.param, "inputs": list(n.args)})
    return out
