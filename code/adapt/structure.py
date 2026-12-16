"""Static structural verification of a task's reference code.

Part V §18.3 of the design doc: the author is *asked* for compositions of at
least three dependent computations across at least two files, and spot-checking
the last round showed it is only partly obeyed — several accepted "composed"
tasks were single-file lookups. Nothing checked, so nothing held.

This module checks, by parsing the reference code with `ast`. It never trusts
the author's declared `features`; a declaration is a claim, and a claim is not
evidence. Everything here inspects the SHAPE of a program:

* how many distinct files the program names,
* how long its longest def-use chain is (a later statement consuming a name an
  earlier statement bound),
* whether it mentions a term from the workspace's own documented-rule list,
* whether it obeys the executable contract the generator imposes on it
  (reads its parameters from `PARAMS`, binds `SUPPORTS` and `ANSWER`, and
  computes every support count rather than asserting one).

It is generic by construction: it knows about python syntax and about a contract
this pipeline invented, and about no subject matter whatsoever. The rule terms
are supplied by the caller from Stage A's output at runtime — they are never
written down here.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Iterable

#: the names the generator's execution contract reserves
PARAMS_NAME = "PARAMS"
SUPPORTS_NAME = "SUPPORTS"
ANSWER_NAME = "ANSWER"

#: a string constant that looks like it names a file: a basename with a short
#: extension, optionally behind directory components. Deliberately syntactic.
_FILEISH = re.compile(r"^(?:[\w.\-]+/)*(?P<base>[\w\-][\w.\-]*\.[A-Za-z][A-Za-z0-9]{0,5})$")

#: words that carry no discriminating content, so they cannot be evidence that a
#: program applies a documented rule. Ordinary English + the vocabulary this
#: pipeline's own prompts use to talk about workspaces. No domain words.
_STOPWORDS = frozenset(
    """a an the and or of for to in on at by is are was were be been being with from as
    that this these those it its their there here what which who whom whose when where
    how why all any both each few more most other some such no nor not only own same so
    than too very can will just should now if then else while do does did done has have
    had having into over under again further once about against between through during
    before after above below up down out off per via use used using value values row rows
    record records field fields file files data set sets list lists column columns table
    tables name names number numbers count counts total totals sum amount amounts rule
    rules definition definitions documented documentation note notes must may should
    applies apply applied application given must based type types group groups key keys
    entry entries item items line lines text string strings null empty missing present
    absent same different each every one two three first second last next new old
    """.split()
    # Structural and code vocabulary. Without this a program that merely reads a
    # `.json` file "mentions a documented-rule term", which is no evidence that
    # it applies any rule. Observed on the first generated batch, where the terms
    # matched were `json`, `contains` and `exists`.
    + """json csv tsv parquet xlsx yaml yml xml html sqlite parse parsed encode decode
    true false null nan code python pandas numpy frame read load save open close print
    return import index merge join concat filter where select group groupby sort order
    rank head tail unique distinct nunique astype apply lambda round mean median size
    shape length avg average contains exists match matching matches within without
    greater less equal equals string integer float boolean date datetime year month day
    upper lower strip split replace format
    """.split()
)

#: a rule term has to be long enough to mean something
MIN_TERM_LEN = 4


def rule_terms(rule_texts: Iterable[str], *, limit: int = 400) -> list[str]:
    """Content words drawn from the workspace's own documented-rule list.

    The list comes from Stage A at runtime (the rules it extracted from the
    workspace's documentation and probed by execution). Nothing in this module
    knows what any of them say.
    """
    seen: dict[str, None] = {}
    for text in rule_texts:
        for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(text or "")):
            w = word.lower()
            if len(w) < MIN_TERM_LEN or w in _STOPWORDS:
                continue
            seen.setdefault(w, None)
            if len(seen) >= limit:
                return list(seen)
    return list(seen)


def _string_constants(tree: ast.AST) -> list[str]:
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def named_files(code: str) -> set[str]:
    """Distinct file basenames the program names as string constants.

    `os.path.join(root, "x.csv")` and `"sub/x.csv"` both count once, as `x.csv`:
    the question is how many distinct files the program touches, not how it
    spells the path to them.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    out: set[str] = set()
    for text in _string_constants(tree):
        m = _FILEISH.match(text.strip())
        if m:
            out.add(m.group("base").lower())
    return out


def _loaded_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _bound_names(target: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def def_use_depth(code: str) -> tuple[int, list[str]]:
    """Length of the longest chain of assignments that each consume the previous.

    A "dependent computation" is an assignment whose value reads a name an
    earlier assignment bound. `df = read(f)` has depth 1 (it depends on nothing
    the program computed); `sub = df[...]` has depth 2; `top = sub.groupby(...)`
    has depth 3. Two independent lookups both have depth 1, however many of them
    there are, which is exactly the distinction the design doc asks for:
    "Count A, and also count B" must not qualify.

    Returns the maximum depth and the chain of names that achieves it.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0, []
    depth: dict[str, int] = {}
    parent: dict[str, str] = {}
    best = 0
    best_name = ""

    def note(targets: list[ast.AST], value: ast.AST | None) -> None:
        nonlocal best, best_name
        sources = _loaded_names(value) if value is not None else set()
        known = [(n, depth[n]) for n in sources if n in depth]
        if known:
            src, d = max(known, key=lambda kv: kv[1])
            new, via = d + 1, src
        else:
            new, via = 1, ""
        for t in targets:
            for name in _bound_names(t):
                # a rebinding only ever deepens the chain it participates in
                if depth.get(name, 0) < new:
                    depth[name] = new
                    parent[name] = via
                if depth[name] > best:
                    best, best_name = depth[name], name

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            note(list(node.targets), node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            note([node.target], node.value)
        elif isinstance(node, ast.AugAssign):
            note([node.target], node.value)
        elif isinstance(node, ast.For):
            note([node.target], node.iter)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            note([node.optional_vars], node.context_expr)

    chain: list[str] = []
    cur = best_name
    while cur:
        chain.append(cur)
        cur = parent.get(cur, "")
        if len(chain) > 64:
            break
    return best, list(reversed(chain))


def answer_dependency_files(code: str) -> set[str]:
    """Files the value bound to `ANSWER` actually depends on.

    `named_files` counts every file the program mentions, which is gameable and
    was in fact gamed: a generated task read a second file, bound a `SUPPORTS`
    count from it, and computed its answer entirely out of the first. It passed
    a check that exists to make the answer depend on two files.

    So this walks the def-use graph BACKWARDS from `ANSWER` and returns only the
    files reached. A file read into a name nothing downstream of `ANSWER` uses
    does not count, however prominently it is named.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()

    # name -> (names it reads, files named in the expression that bound it)
    deps: dict[str, set[str]] = {}
    files: dict[str, set[str]] = {}

    def note(targets: list[ast.AST], value: ast.AST | None) -> None:
        if value is None:
            return
        reads = _loaded_names(value)
        named = set()
        for text in _string_constants(value):
            m = _FILEISH.match(text.strip())
            if m:
                named.add(m.group("base").lower())
        for t in targets:
            for name in _bound_names(t):
                deps.setdefault(name, set()).update(reads)
                files.setdefault(name, set()).update(named)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            note(list(node.targets), node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            note([node.target], node.value)
        elif isinstance(node, ast.AugAssign):
            note([node.target], node.value)
        elif isinstance(node, ast.For):
            note([node.target], node.iter)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            note([node.optional_vars], node.context_expr)

    seen: set[str] = set()
    stack = [ANSWER_NAME]
    out: set[str] = set()
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        out |= files.get(name, set())
        stack.extend(deps.get(name, set()) - seen)
    return out


def mentioned_rule_terms(code: str, terms: Iterable[str]) -> list[str]:
    """Which documented-rule terms the program actually mentions.

    Matched over the program's *identifiers and string constants*, so a term
    that only appears in a comment does not count: a comment is not a
    computation.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    words: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            words.update(re.findall(r"[a-z0-9]+", node.id.lower()))
        elif isinstance(node, ast.Attribute):
            words.update(re.findall(r"[a-z0-9]+", node.attr.lower()))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            words.update(re.findall(r"[a-z0-9]+", node.value.lower()))
    return sorted({t for t in terms if t in words})


@dataclass
class ContractReport:
    """Whether the program obeys the generator's executable contract."""

    uses_params: bool = False
    binds_supports: bool = False
    binds_answer: bool = False
    supports_computed: bool = False
    prints_nothing: bool = True
    literal_supports: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def ok(self) -> bool:
        return (
            self.uses_params
            and self.binds_supports
            and self.binds_answer
            and self.supports_computed
            and self.prints_nothing
        )


def contract_report(code: str) -> ContractReport:
    """Check the execution contract statically, before anything is run.

    The contract exists so that nothing about a task's non-degeneracy rests on
    the author's word:

    * parameters are read from `PARAMS`, which the pipeline injects, so a task
      cannot quietly hard-code the value it claims to sample;
    * `SUPPORTS` maps each filter to the number of records it selects, and every
      one of those numbers must be a COMPUTED expression — a literal `{"x": 42}`
      is the author asserting its own support size, which is precisely what the
      degenerate task that passed three gates last round did;
    * `ANSWER` holds the answer and the pipeline does the printing, so the
      "answer alone on the last line" convention is mechanical rather than a
      request the author may forget.
    """
    rep = ContractReport()
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        rep.reason = f"syntax error: {exc}"
        return rep

    rep.uses_params = any(
        isinstance(n, ast.Name) and n.id == PARAMS_NAME and isinstance(n.ctx, ast.Load)
        for n in ast.walk(tree)
    )
    rep.prints_nothing = not any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
        for n in ast.walk(tree)
    )

    supports_values: list[ast.AST] | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names = set()
        for t in node.targets:
            names |= _bound_names(t)
        if ANSWER_NAME in names:
            rep.binds_answer = True
        if SUPPORTS_NAME in names:
            rep.binds_supports = True
            if isinstance(node.value, ast.Dict):
                supports_values = list(node.value.values)
        # SUPPORTS["x"] = ... also counts as binding a support entry
        for t in node.targets:
            if (
                isinstance(t, ast.Subscript)
                and isinstance(t.value, ast.Name)
                and t.value.id == SUPPORTS_NAME
            ):
                rep.binds_supports = True
                if isinstance(node.value, ast.Constant):
                    rep.literal_supports.append(ast.unparse(node.value))
                supports_values = (supports_values or []) + [node.value]

    if not rep.binds_supports:
        rep.reason = f"does not bind {SUPPORTS_NAME}"
        return rep
    if not rep.binds_answer:
        rep.reason = f"does not bind {ANSWER_NAME}"
        return rep
    if not rep.uses_params:
        rep.reason = f"never reads {PARAMS_NAME}"
        return rep
    if not rep.prints_nothing:
        rep.reason = "prints; the pipeline appends the printing"
        return rep

    if supports_values is None:
        rep.reason = f"{SUPPORTS_NAME} is not a dict display or item assignment"
        return rep
    literals = [ast.unparse(v) for v in supports_values if isinstance(v, ast.Constant)]
    rep.literal_supports = literals
    rep.supports_computed = bool(supports_values) and not literals
    if not rep.supports_computed:
        rep.reason = (
            f"{SUPPORTS_NAME} holds literal counts {literals[:4]}; "
            "every support size must be computed from the data"
        )
    return rep


@dataclass
class StructureReport:
    files: list[str] = field(default_factory=list)
    answer_files: list[str] = field(default_factory=list)
    chain_depth: int = 0
    chain: list[str] = field(default_factory=list)
    rule_terms: list[str] = field(default_factory=list)
    contract: ContractReport = field(default_factory=ContractReport)
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def as_dict(self) -> dict:
        return {
            "files": self.files,
            "answer_files": self.answer_files,
            "chain_depth": self.chain_depth,
            "chain": self.chain,
            "rule_terms": self.rule_terms,
            "contract_ok": self.contract.ok,
            "contract_reason": self.contract.reason,
            "failures": self.failures,
        }


def inspect(
    code: str,
    terms: Iterable[str],
    *,
    min_files: int = 2,
    min_chain: int = 3,
    min_rule_terms: int = 1,
    require_contract: bool = True,
    min_answer_files: int = 0,
) -> StructureReport:
    """The whole static gate, in one call."""
    terms = list(terms)
    rep = StructureReport()
    rep.contract = contract_report(code)
    if require_contract and not rep.contract.ok:
        rep.failures.append(f"contract: {rep.contract.reason}")
    rep.files = sorted(named_files(code))
    if len(rep.files) < min_files:
        rep.failures.append(f"names {len(rep.files)} file(s), needs >= {min_files}")
    rep.answer_files = sorted(answer_dependency_files(code))
    if min_answer_files and len(rep.answer_files) < min_answer_files:
        rep.failures.append(
            f"the answer depends on {len(rep.answer_files)} file(s) "
            f"({rep.answer_files}), needs >= {min_answer_files}: naming a file is "
            f"not the same as the answer depending on it"
        )
    rep.chain_depth, rep.chain = def_use_depth(code)
    if rep.chain_depth < min_chain:
        rep.failures.append(f"def-use chain {rep.chain_depth}, needs >= {min_chain}")
    rep.rule_terms = mentioned_rule_terms(code, terms)
    if len(rep.rule_terms) < min_rule_terms:
        rep.failures.append(
            f"mentions {len(rep.rule_terms)} documented-rule term(s), needs >= {min_rule_terms}"
        )
    return rep
