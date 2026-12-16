"""Stage B3, part 1 — an operation library discovered from the workspace.

The previous round generated whole tasks and then asked whether they were
*reliable*, by having a second model derive the answer from the question alone
and requiring the two to agree. That gate discarded exactly the hard tasks: 45 %
of its disagreements were two competent derivations producing two different
numbers, which is what a hard question looks like. Reliability-by-agreement and
difficulty are in direct tension, and agreement won.

This module takes the other road. Instead of verifying an ANSWER, it verifies
the small OPERATIONS an answer is computed from, and then composes them. If each
operation is right, the composition's output is right *by construction*, and no
second opinion is needed at any point.

An operation earns its place only by executed evidence:

* a **battery of property and metamorphic checks**, written by this module and
  keyed on the operation's declared kind — a filter returns a subset of its
  input and is idempotent, and tightening it never grows the result; an
  aggregate decomposes over a partition of its input and does not care about row
  order; a ranking is a member of its own input and is stable under a shuffle; a
  mapping's outputs lie inside the target vocabulary read out of the data; a
  join's matched and unmatched rows reconcile with its input's size; a formula is
  affine where it says it is and reproduces a case computed by hand from tiny
  constructed inputs;
* an **absent-value convention**, when the operation declares one, tested on the
  records that actually have absent values — not asserted;
* a **documentation quote**, when the operation claims one, located by searching
  the workspace's own text files for it;
* **determinism**: the whole battery is run twice, in two fresh trials, and the
  verdicts and a digest of the operation's output must agree.

The battery is written HERE, not by the author. That is the point: an author
that writes its own tests writes tests it passes. The author supplies the
operation, a fixture that builds its inputs out of the workspace, and the
declarations the battery needs (which combiner an aggregate uses, which
multiplicity a join claims, which argument a formula is affine in). Everything
else is this module's code, and it knows about python and about a contract this
pipeline invented, and about no subject matter whatsoever.

Operations that fail are dropped, with the failing check and its output logged.
The library is meant to be small and high-precision: a wrong operation is worse
than a missing one, because every task composed from it is confidently wrong.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

#: The kinds of atomic operation the battery knows how to check. They are shapes
#: of computation, not subject matter: reading a collection of records, keeping
#: the ones a condition selects, translating a value from one vocabulary into
#: another, reducing a collection to one number, ordering a collection and
#: taking from the top, combining two collections on a shared key, and applying a
#: documented arithmetic rule.
KINDS = ("load", "filter", "map", "aggregate", "rank", "join", "rule")

#: Output types the composer may terminate a graph on: a graph's answer has to be
#: something a person can write down.
TERMINAL_PREFIXES = ("number", "value", "values")

#: Combiners an aggregate may declare, with the algebra the decomposition check
#: uses. `mean` recombines by weighting each part by its size.
COMBINERS = ("sum", "count", "mean", "max", "min")

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,39}$")
#: a parameter is an argument name, so one letter is perfectly ordinary
_ARG_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
_TYPE_TAG = re.compile(r"^[a-z][a-z0-9_]{1,31}$")


class OpError(ValueError):
    """A proposal that cannot be turned into an operation at all."""


@dataclass
class Check:
    """One executed property check."""

    name: str
    passed: bool = False
    detail: str = ""


@dataclass
class Operation:
    """One atomic operation over the workspace, and the evidence for it."""

    name: str
    kind: str
    doc: str
    code: str
    in_types: list[str] = field(default_factory=list)
    out_type: str = ""
    #: the single free parameter this operation takes, if any. The PIPELINE draws
    #: its value: `param_support_code` prints the legal values, read out of the
    #: data, and nothing the author writes down is ever used as a parameter.
    param: dict[str, Any] | None = None
    param_support_code: str = ""
    #: code binding `X` (and `Y` for a two-input operation) to real inputs, so
    #: the operation can be checked in isolation against the actual workspace
    fixture_code: str = ""
    declarations: dict[str, Any] = field(default_factory=dict)
    #: filled in by verification
    checks: list[Check] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    support: list[Any] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    digest: str = ""

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def arity(self) -> int:
        return len(self.in_types)

    @property
    def has_param(self) -> bool:
        return bool(self.param)

    @property
    def doc_quote(self) -> str:
        return str(self.declarations.get("doc_quote") or "").strip()

    @property
    def is_rule_bearing(self) -> bool:
        """Does applying this operation mean applying a documented rule?

        Any operation may carry a documentation quote; `kind == "rule"` is only
        the shape "pure arithmetic over scalars". Counting rule-bearing
        operations is how a composed task's "number of interacting documented
        rules" is measured, so it has to be the quote that decides, not the kind.
        """
        return bool(self.doc_quote)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ok"] = self.ok
        return d


# ---------------------------------------------------------------------------
# parsing a proposal
# ---------------------------------------------------------------------------


def _defined_functions(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise OpError(f"syntax error: {exc}") from exc
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]


def _prints(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
        for n in ast.walk(tree)
    )


def parse_operation(item: dict) -> Operation:
    """Turn one author proposal into an `Operation`, or refuse it.

    Everything checked here is free and structural: a name that is an
    identifier, a kind the battery knows, type tags that are tags, a body that
    actually defines the function it is named after, and the pieces each kind's
    battery cannot run without. Nothing here is evidence that the operation is
    CORRECT — that is what the battery is for.
    """
    name = str(item.get("name") or "").strip()
    if not _IDENT.match(name):
        raise OpError(f"name {name!r} is not a plain identifier of 3-40 characters")
    kind = str(item.get("kind") or "").strip()
    if kind not in KINDS:
        raise OpError(f"unknown kind {kind!r} (expected one of {list(KINDS)})")
    code = str(item.get("code") or "").strip()
    if not code:
        raise OpError("no code")
    if _prints(code):
        raise OpError("the operation prints; the pipeline does the printing")
    defined = _defined_functions(code)
    if name not in defined:
        raise OpError(f"code defines {defined or 'nothing'}, not {name!r}")

    in_types = [str(t).strip() for t in (item.get("in_types") or [])]
    out_type = str(item.get("out_type") or "").strip()
    for tag in [*in_types, out_type]:
        if not _TYPE_TAG.match(tag):
            raise OpError(f"type tag {tag!r} is not a short lowercase tag")
    if len(in_types) > 2:
        raise OpError("an atomic operation takes at most two inputs")

    param = item.get("param") if isinstance(item.get("param"), dict) else None
    support = str(item.get("param_support_code") or "").strip()
    if param and not support:
        raise OpError("a parameterised operation must supply param_support_code")
    if param and not _ARG_NAME.match(str(param.get("name") or "")):
        raise OpError("the parameter needs a plain identifier name")
    fixture = str(item.get("fixture_code") or "").strip()
    if in_types and not fixture:
        raise OpError("an operation with inputs must supply fixture_code")

    decl = item.get("declarations") if isinstance(item.get("declarations"), dict) else {}
    op = Operation(
        name=name,
        kind=kind,
        doc=str(item.get("doc") or "").strip(),
        code=code,
        in_types=in_types,
        out_type=out_type,
        param=param,
        param_support_code=support,
        fixture_code=fixture,
        declarations=dict(decl),
    )
    _require_declarations(op)
    return op


def _require_declarations(op: Operation) -> None:
    """Each kind's battery needs a little from the author. Refuse early if absent."""
    d = op.declarations
    if op.kind == "aggregate":
        if str(d.get("combiner") or "") not in COMBINERS:
            raise OpError(f"aggregate must declare combiner in {list(COMBINERS)}")
    if op.kind == "join":
        if str(d.get("multiplicity") or "") not in ("one_to_one", "many_to_one", "many_to_many"):
            raise OpError("join must declare multiplicity")
        if not str(d.get("unmatched_code") or "").strip():
            raise OpError(
                "join must declare unmatched_code: an expression over X and Y "
                "giving the number of X records with no partner, so the "
                "cardinalities can be reconciled"
            )
    if op.kind == "map":
        for key in ("source_support_code", "target_support_code"):
            if not str(d.get(key) or "").strip():
                raise OpError(f"map must declare {key}")
    if op.kind == "rule":
        if not str(d.get("doc_quote") or "").strip():
            raise OpError("a rule operation must quote the documentation it applies")
        examples = d.get("worked_examples")
        if not isinstance(examples, list) or len(examples) < 2:
            raise OpError("a rule operation must supply at least two worked examples")
        for ex in examples:
            if not isinstance(ex, dict) or not isinstance(ex.get("inputs"), dict):
                raise OpError("each worked example needs an `inputs` object")
            if "expected" not in ex:
                raise OpError("each worked example needs an `expected` value")
            for key in (ex.get("inputs") or {}):
                if not _ARG_NAME.match(str(key)):
                    raise OpError(f"worked-example argument {key!r} is not an argument name")
    if op.kind == "load" and op.in_types:
        raise OpError("a load operation takes no inputs")
    if op.kind != "load" and not op.in_types:
        raise OpError(f"a {op.kind} operation must take at least one input")


# ---------------------------------------------------------------------------
# the battery
# ---------------------------------------------------------------------------

#: Helpers the battery runs against arbitrary author code. Deliberately
#: duck-typed and defensive: they must not raise on a value shape this pipeline
#: did not anticipate, because a helper that raises would report the AUTHOR's
#: operation as broken.
PRELUDE = '''
# NOTHING BELOW MAY `return` FROM INSIDE A `try`. This interpreter implements
# `return` by raising an internal exception, so an `except Exception` around it
# SWALLOWS THE RETURN and the function falls through to its fallback -- silently,
# with no error anywhere. Every helper here was written that way at first, and
# the result was that len() of a 400-record table reported 1, splitting a table
# in half produced two copies of the whole, and every aggregate in the library
# was failed for not decomposing. The shape used throughout is: assign inside
# the `try`, return after it.
#
# The same interpreter does not define `bytes`, `frozenset`, `repr`, `id`,
# `hash`, `format` or `slice`. Nothing below uses them.

def _cf_scalar(x):
    """A value that is NOT a collection of records, whatever it can be len()ed to."""
    if x is None:
        return True
    return isinstance(x, str) or isinstance(x, int) or isinstance(x, float) or isinstance(x, bool)

def _cf_size(x):
    n = 1
    try:
        n = int(len(x))
    except Exception:
        n = 1
    return n

def _cf_is_table(x):
    return hasattr(x, "__len__") and not _cf_scalar(x)

def _cf_rowset(x):
    """An order-free fingerprint of a collection's members."""
    out = set()
    done = False
    try:
        idx = getattr(x, "index", None)
        if idx is not None and not isinstance(x, dict):
            out = set(str(v) for v in list(idx))
            done = True
    except Exception:
        done = False
    if not done:
        try:
            out = set(str(v) for v in list(x))
        except Exception:
            out = set()
    return out

def _cf_shuffled(x):
    """A row-permuted copy, or the value itself if it cannot be permuted."""
    import random as _r
    out = x
    done = False
    try:
        if hasattr(x, "sample") and hasattr(x, "index"):
            out = x.sample(frac=1.0, random_state=1234)
            done = True
    except Exception:
        done = False
    if not done:
        try:
            items = list(x)
            _r.Random(1234).shuffle(items)
            out = items
        except Exception:
            out = x
    return out

def _cf_halves(x):
    """Two disjoint parts covering the whole collection."""
    n = _cf_size(x)
    cut = n // 2
    a = x
    b = x
    done = False
    try:
        if hasattr(x, "iloc"):
            a = x.iloc[0:cut]
            b = x.iloc[cut:n]
            done = True
    except Exception:
        done = False
    if not done:
        try:
            items = list(x)
            a = items[0:cut]
            b = items[cut:n]
        except Exception:
            a = x
            b = x
    return a, b

def _cf_num(v):
    f = None
    try:
        f = float(v)
    except Exception:
        f = None
    if f is None:
        return None
    if f != f or f == float("inf") or f == float("-inf"):
        return None
    return f

def _cf_close(a, b, tol=1e-6):
    fa = _cf_num(a)
    fb = _cf_num(b)
    if fa is None or fb is None:
        return str(a) == str(b)
    return abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))

def _cf_iter_rows(t):
    """Every record of a collection, as a list of dicts."""
    rows = []
    done = False
    try:
        if hasattr(t, "to_dict"):
            rows = [dict(r) for r in t.to_dict("records")]
            done = True
    except Exception:
        done = False
    if not done:
        try:
            rows = [dict(r) if isinstance(r, dict) else {"value": r} for r in list(t)]
        except Exception:
            rows = []
    return rows

def _cf_members(x):
    """Every scalar a collection holds, as strings."""
    out = []
    done = False
    try:
        cols = getattr(x, "columns", None)
        if cols is not None:
            for c in list(cols):
                try:
                    out.extend(str(v) for v in list(x[c]))
                except Exception:
                    out = out
            done = True
    except Exception:
        done = False
    if not done:
        try:
            for v in list(x):
                if isinstance(v, dict):
                    out.extend(str(u) for u in v.values())
                else:
                    out.append(str(v))
        except Exception:
            out = out
    return out

def _cf_digest(v):
    out = "?"
    try:
        if _cf_is_table(v):
            out = "n=" + str(_cf_size(v)) + ";" + str(sorted(_cf_rowset(v))[0:6])
        else:
            out = str(v)[0:120]
    except Exception:
        out = "?"
    return out

_CF_RESULTS = []

def _cf_check(name, fn, required=True):
    try:
        ok, detail = fn()
    except Exception as exc:
        ok, detail = False, type(exc).__name__ + ": " + str(exc)[:160]
    _CF_RESULTS.append((name, bool(ok), str(detail)[:200]))
    print("CHECK:" + name + "=" + ("PASS" if ok else "FAIL") + ":" + str(detail)[:200]
          + ("" if required else " (advisory)"))
    return bool(ok)
'''

#: Where documentation is looked for when an operation quotes it. Extensions
#: only — the pipeline does not know which file is the manual, and finding out is
#: what the search is for.
DOC_EXTENSIONS = (".md", ".txt", ".rst", ".markdown")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _doc_search_code(workspace_root: str, quote: str) -> str:
    """Code that looks for a quoted sentence in the workspace's own text files.

    Whitespace is normalised on both sides, because a manual wraps its lines and
    a model does not reproduce the wrapping. Nothing here knows which file the
    documentation is in, or what it says.
    """
    return f"""
def _cf_doc_quote_found():
    import os
    import re
    want = re.sub(r"\\s+", " ", {_json(quote)}).strip().lower()
    if len(want) < 12:
        return False, "the quote is too short to be evidence"
    exts = {DOC_EXTENSIONS!r}
    seen = 0
    for base, _dirs, names in os.walk({_json(workspace_root)}):
        for nm in names:
            if not nm.lower().endswith(exts):
                continue
            seen += 1
            try:
                with open(os.path.join(base, nm), "r", errors="ignore") as fh:
                    body = re.sub(r"\\s+", " ", fh.read()).lower()
            except Exception:
                continue
            if want in body:
                return True, "found in " + nm
    return False, "not found in any of " + str(seen) + " documentation files"
_cf_check("doc_quote", _cf_doc_quote_found)
"""


def _call(op: Operation, args: list[str], param: str = "") -> str:
    """How the battery calls the operation, given argument expressions."""
    parts = list(args)
    if op.has_param:
        parts.append(param or "_cf_p0")
    return f"{op.name}({', '.join(parts)})"


def _draw_setup(op: Operation) -> str:
    """Bind `_cf_p0` / `_cf_p1` to two distinct draws of the free parameter."""
    if not op.has_param:
        return ""
    return """
_cf_draws = list(_CF_SUPPORT)
_cf_p0 = _cf_draws[0]
_cf_p1 = _cf_draws[1] if len(_cf_draws) > 1 else _cf_draws[0]
"""


def battery_for(op: Operation, workspace_root: str, support: list[Any]) -> str:
    """The property/metamorphic battery for one operation, as a program.

    Every check is executed against the real workspace. The checks are keyed on
    the operation's KIND and written here; the author supplies only the fixture
    and the declarations a check cannot be written without.
    """
    lines: list[str] = [PRELUDE, op.code.strip(), ""]
    lines.append(f"_CF_SUPPORT = {support!r}")
    if op.in_types:
        lines.append(op.fixture_code.strip())
    lines.append(_draw_setup(op))

    if op.doc_quote:
        lines.append(_doc_search_code(workspace_root, op.doc_quote))

    builder = {
        "load": _battery_load,
        "filter": _battery_filter,
        "map": _battery_map,
        "aggregate": _battery_aggregate,
        "rank": _battery_rank,
        "join": _battery_join,
        "rule": _battery_rule,
    }[op.kind]
    lines.append(builder(op))
    # the digest is what the determinism comparison is made on: two fresh trials
    # must agree on the operation's OUTPUT, not merely on its verdicts.
    lines.append(_digest_code(op))
    lines.append('print("CHECKS_DONE:" + str(len(_CF_RESULTS)))')
    return "\n".join(lines)


def _digest_code(op: Operation) -> str:
    if op.kind == "rule":
        examples = [e for e in (op.declarations.get("worked_examples") or []) if isinstance(e, dict)]
        inputs = {str(k): v for k, v in ((examples[0].get("inputs") if examples else {}) or {}).items()}
        return f'print("DIGEST:" + _cf_digest({op.name}({_kwargs(inputs)})))'
    if op.arity == 0:
        return f'print("DIGEST:" + _cf_digest({_call(op, [])}))'
    if op.arity == 1:
        return f'print("DIGEST:" + _cf_digest({_call(op, ["X"])}))'
    return f'print("DIGEST:" + _cf_digest({_call(op, ["X", "Y"])}))'


def _battery_load(op: Operation) -> str:
    call = _call(op, [])
    return f"""
_cf_loaded = {call}
_cf_check("non_empty", lambda: (_cf_size(_cf_loaded) > 0,
    "loaded " + str(_cf_size(_cf_loaded)) + " records"))
_cf_check("pure", lambda: (_cf_size({call}) == _cf_size(_cf_loaded),
    "two calls agree on size"))
_cf_check("is_collection", lambda: (_cf_is_table(_cf_loaded),
    "returns a collection, not a scalar"))
"""


def _battery_filter(op: Operation) -> str:
    """A filter keeps some of what it was given and invents nothing.

    `subset` and `idempotent` are the definition. `tightening` is the
    metamorphic one the design asks for: applying a second condition on top of
    the first can only ever shrink the result, and an operation that grows it is
    not a filter however it is described. `discriminating` is what stops a
    filter that ignores its parameter — the parameter would then be decoration,
    and every task built on it would have the same answer for every draw.
    """
    f0 = _call(op, ["X"], "_cf_p0")
    f1 = _call(op, ["X"], "_cf_p1")
    absent = op.declarations.get("absent_convention") or {}
    extra = ""
    if isinstance(absent, dict) and absent.get("absent_values") is not None:
        # The documented "this applies to everything" convention for an absent or
        # empty value, tested on the records that actually HAVE one. The author
        # supplies a predicate that says which records those are; the check that
        # the convention is honoured is written here.
        pred = str(absent.get("predicate_code") or "").strip()
        if pred:
            # Counted rather than matched by identity: a collection this
            # pipeline did not create has no row identity it can rely on, and an
            # identity scheme that worked for one shape of collection and not
            # another reported a HONOURED convention as broken.
            extra = f"""
{pred}
def _cf_count_absent(t):
    return sum(1 for r in _cf_iter_rows(t) if _cf_absent_record(r))

def _cf_absent_honoured():
    total = _cf_count_absent(X)
    if total == 0:
        return False, "no record in the fixture has an absent value: untestable"
    dropped = []
    for _cf_d in _cf_draws[:4]:
        kept = _cf_count_absent({_call(op, ["X"], "_cf_d")})
        if kept != total:
            dropped.append((_cf_d, kept))
    return (not dropped,
            str(total) + " records carry an absent value; draws that dropped some: "
            + str(dropped[:3]))
_cf_check("absent_convention", _cf_absent_honoured)
"""
    return f"""
def _cf_iter_rows(t):
    try:
        if hasattr(t, "to_dict"):
            for r in t.to_dict("records"):
                yield dict(r)
            return
    except Exception:
        pass
    try:
        for r in list(t):
            yield dict(r) if isinstance(r, dict) else {{"value": r}}
    except Exception:
        return

_cf_f0 = {f0}
_cf_f1 = {f1}
_cf_check("subset", lambda: (
    _cf_size(_cf_f0) <= _cf_size(X) and _cf_rowset(_cf_f0) <= _cf_rowset(X),
    str(_cf_size(_cf_f0)) + " of " + str(_cf_size(X)) + " records kept"))
_cf_check("idempotent", lambda: (
    _cf_rowset({_call(op, ["_cf_f0"], "_cf_p0")}) == _cf_rowset(_cf_f0),
    "applying it twice changes nothing"))
_cf_check("tightening_never_grows", lambda: (
    _cf_size({_call(op, ["_cf_f0"], "_cf_p1")}) <= min(_cf_size(_cf_f0), _cf_size(_cf_f1)),
    "a second condition on top of the first cannot enlarge the result"))

# Both draw checks report the SIZES they saw, not a sentence about what they
# mean: a static detail string tells a reader nothing about why the check
# failed, and the first round lost a day to five filters that all reported the
# same unhelpful line.
_cf_sizes = []
for _cf_d in _cf_draws[:6]:
    _cf_sizes.append(_cf_size({_call(op, ["X"], "_cf_d")}))
_cf_keysets = []
for _cf_d in _cf_draws[:4]:
    _cf_keysets.append(tuple(sorted(_cf_rowset({_call(op, ["X"], "_cf_d")}))))

# `xs or [0]` would be a BOOLEAN here: this interpreter's `or` returns True or
# False rather than the operand that decided it, so `max(xs or [0])` becomes
# `max(True)` and every draw check died with "'bool' object is not iterable".
_cf_maxsize = 0
for _cf_s in _cf_sizes:
    if _cf_s > _cf_maxsize:
        _cf_maxsize = _cf_s

_cf_check("non_empty_for_some_draw", lambda: (
    _cf_maxsize > 0,
    "sizes per draw: " + str(_cf_sizes) + " of " + str(_cf_size(X))))
_cf_check("discriminating", lambda: (
    len(set(_cf_sizes)) > 1 or len(set(_cf_keysets)) > 1,
    "sizes per draw: " + str(_cf_sizes) + "; distinct record sets: "
    + str(len(set(_cf_keysets)))))
{extra}
"""


def _battery_map(op: Operation) -> str:
    """A mapping between two vocabularies is a function INTO the target's.

    The range check is the one with teeth: the target vocabulary is read out of
    the data at check time, so a mapping that invents a value nothing else uses
    fails, however plausible the value looks.
    """
    src = op.declarations.get("_source_values") or []
    tgt = op.declarations.get("_target_values") or []
    call = _call(op, ["_cf_v"])
    return f"""
_CF_SRC = {src!r}
_CF_TGT = set(str(v) for v in {tgt!r})
def _cf_map_outputs():
    out = []
    for _cf_v in _CF_SRC[:60]:
        try:
            out.append((_cf_v, {call}))
        except Exception as exc:
            out.append((_cf_v, "__CF_RAISED__:" + type(exc).__name__))
    return out
_CF_PAIRS = _cf_map_outputs()
_cf_check("functional", lambda: (
    all(str({call}) == str(_cf_o) for _cf_v, _cf_o in _CF_PAIRS[:20]
        if not str(_cf_o).startswith("__CF_RAISED__")),
    "the same input always gives the same output"))
_cf_check("into_target_vocabulary", lambda: (
    all(str(_cf_o) in _CF_TGT for _cf_v, _cf_o in _CF_PAIRS
        if _cf_o is not None and not str(_cf_o).startswith("__CF_RAISED__")),
    "mapped values: " + str(sorted(set(str(o) for _, o in _CF_PAIRS))[:6])
    + " target vocabulary has " + str(len(_CF_TGT)) + " members"))
_cf_check("mostly_total", lambda: (
    sum(1 for _, _cf_o in _CF_PAIRS
        if _cf_o is not None and not str(_cf_o).startswith("__CF_RAISED__"))
    >= max(1, int(0.5 * len(_CF_PAIRS))),
    "at least half of the source vocabulary maps to something"))
_cf_check("non_constant", lambda: (
    len(set(str(_cf_o) for _, _cf_o in _CF_PAIRS)) > 1,
    "a constant map is not a mapping"))
"""


def _battery_aggregate(op: Operation) -> str:
    """An aggregate is checked by the algebra it declares, not by its value.

    Decomposition is the metamorphic check: split the input in two, aggregate
    each part, recombine per the declared combiner, and it must equal the
    aggregate of the whole. It catches a "sum" that silently drops rows, a
    "count" that counts something else, and a "mean" that is not weighted.
    """
    combiner = str(op.declarations.get("combiner"))
    recombine = {
        "sum": "_cf_a + _cf_b",
        "count": "_cf_a + _cf_b",
        "max": "max(_cf_a, _cf_b)",
        "min": "min(_cf_a, _cf_b)",
        "mean": "(_cf_a * _cf_na + _cf_b * _cf_nb) / max(1, _cf_na + _cf_nb)",
    }[combiner]
    call = _call(op, ["X"])
    return f"""
_cf_whole = {call}
_cf_h1, _cf_h2 = _cf_halves(X)
_cf_na, _cf_nb = _cf_size(_cf_h1), _cf_size(_cf_h2)
def _cf_decomposes():
    if _cf_na == 0 or _cf_nb == 0 or _cf_na + _cf_nb != _cf_size(X):
        return False, ("the parts do not cover the whole: " + str(_cf_na) + " + "
                       + str(_cf_nb) + " vs " + str(_cf_size(X)))
    _cf_a = _cf_num({_call(op, ["_cf_h1"])})
    _cf_b = _cf_num({_call(op, ["_cf_h2"])})
    if _cf_a is None or _cf_b is None:
        return False, "a part did not aggregate to a number"
    return (_cf_close({recombine}, _cf_whole, 1e-6),
            "parts (" + str(_cf_na) + " and " + str(_cf_nb) + " records) "
            + str(_cf_a) + " + " + str(_cf_b) + " vs whole " + str(_cf_whole))
_cf_check("is_a_number", lambda: (_cf_num(_cf_whole) is not None, str(_cf_whole)[:60]))
_cf_check("decomposes_over_a_partition", _cf_decomposes)
_cf_check("order_invariant", lambda: (
    _cf_close({_call(op, ["_cf_shuffled(X)"])}, _cf_whole, 1e-9),
    "shuffling the records does not change the result"))
"""


def _battery_rank(op: Operation) -> str:
    """A ranking returns members of its own input, in a stable order.

    The shuffle check is what kills an unstable tie-break — the failure that
    makes a task have two correct answers, which no amount of determinism
    testing in one trial would find, because one trial reads the file in one
    order.
    """
    call = _call(op, ["X"])
    return f"""
_cf_top = {call}
_cf_members_x = set(_cf_members(X))
_cf_check("returns_members", lambda: (
    all(str(v) in _cf_members_x for v in list(_cf_top)),
    "returned " + str(list(_cf_top))[:80]))
_cf_check("non_empty", lambda: (_cf_size(_cf_top) > 0, str(_cf_size(_cf_top)) + " returned"))
_cf_check("stable_under_shuffle", lambda: (
    [str(v) for v in list({_call(op, ["_cf_shuffled(X)"])})] == [str(v) for v in list(_cf_top)],
    "the order does not depend on how the records happened to be read"))
_cf_check("distinct", lambda: (
    len(set(str(v) for v in list(_cf_top))) == _cf_size(_cf_top),
    "no member is returned twice"))
"""


def _battery_join(op: Operation) -> str:
    """Two collections combine only if their cardinalities reconcile."""
    mult = str(op.declarations.get("multiplicity"))
    unmatched = str(op.declarations.get("unmatched_code")).strip()
    call = _call(op, ["X", "Y"])
    bound = "<=" if mult in ("one_to_one", "many_to_one") else ">="
    return f"""
_cf_joined = {call}
_cf_unmatched = ({unmatched})
_cf_check("non_empty", lambda: (_cf_size(_cf_joined) > 0,
    str(_cf_size(_cf_joined)) + " combined records"))
_cf_check("cardinality_{mult}", lambda: (
    _cf_size(_cf_joined) {bound} _cf_size(X) if "{mult}" != "many_to_many" else True,
    str(_cf_size(_cf_joined)) + " vs " + str(_cf_size(X)) + " on the left"))
_cf_check("reconciles", lambda: (
    _cf_size(_cf_joined) + int(_cf_unmatched) == _cf_size(X)
    if "{mult}" in ("one_to_one", "many_to_one") else
    _cf_size(_cf_joined) >= _cf_size(X) - int(_cf_unmatched),
    "matched " + str(_cf_size(_cf_joined)) + " + unmatched " + str(int(_cf_unmatched))
    + " vs " + str(_cf_size(X)) + " on the left"))
_cf_check("brings_something_in", lambda: (
    len(getattr(_cf_joined, "columns", [])) > len(getattr(X, "columns", []))
    or not hasattr(X, "columns"),
    "the combination carries fields the left side did not have"))
"""


def _kwargs(inputs: dict[str, Any], override: tuple[str, str] | None = None) -> str:
    """Explicit keyword arguments for one call.

    `f(**mapping)` is refused by this interpreter with "keywords must be
    strings", however ordinary the mapping is, so the pipeline spells the call
    out. `override` replaces one argument's literal with an EXPRESSION, which is
    how the affinity check sweeps one argument while holding the rest fixed.
    """
    parts = []
    for key in sorted(inputs):
        if override is not None and key == override[0]:
            parts.append(f"{key}={override[1]}")
        else:
            parts.append(f"{key}={inputs[key]!r}")
    return ", ".join(parts)


def _battery_rule(op: Operation) -> str:
    """A documented formula: hand-computable cases, and the shape it claims.

    The worked examples are tiny constructed inputs, so the expected value can
    be read straight off the documented formula. The affinity check is what
    catches a scale error — a constant applied at the wrong magnitude changes
    the slope and not the shape, and a formula that is affine in an argument has
    a second difference of exactly zero in it.
    """
    examples = [e for e in (op.declarations.get("worked_examples") or []) if isinstance(e, dict)]
    affine = str(op.declarations.get("affine_in") or "")
    calls = []
    expected = []
    for ex in examples:
        inputs = {str(k): v for k, v in (ex.get("inputs") or {}).items()}
        calls.append(f"{op.name}({_kwargs(inputs)})")
        expected.append(ex.get("expected"))
    parts = [f"_CF_EXPECTED = {expected!r}", "_CF_GOT = []"]
    for call in calls:
        parts.append(f"_CF_GOT.append({call})")
    parts.append(f"""
def _cf_worked():
    bad = []
    for _cf_i in range(len(_CF_EXPECTED)):
        if not _cf_close(_CF_GOT[_cf_i], _CF_EXPECTED[_cf_i], 1e-6):
            bad.append((_cf_i, _CF_EXPECTED[_cf_i], _CF_GOT[_cf_i]))
    if bad:
        return False, "mismatches (index, hand-computed, got): " + str(bad[:3])
    return True, str(len(_CF_EXPECTED)) + " hand-computed cases reproduced"
_cf_check("worked_examples", _cf_worked)
""")
    if calls:
        parts.append(f"""
_CF_AGAIN = [{", ".join(calls)}]
_cf_check("pure", lambda: (
    all(_cf_close(_CF_AGAIN[_cf_i], _CF_GOT[_cf_i], 0.0) for _cf_i in range(len(_CF_GOT))),
    "the same inputs always give the same output"))
""")
    if affine and examples:
        base = {str(k): v for k, v in (examples[0].get("inputs") or {}).items()}
        if affine in base:
            sweep = _call_sweep(op, base, affine)
            parts.append(sweep)
    return "\n".join(parts)


def _call_sweep(op: Operation, base: dict[str, Any], affine: str) -> str:
    """Three evaluations along one argument, for the affinity check."""
    call = f"{op.name}({_kwargs(base, override=(affine, '_cf_x0 + _cf_i * _cf_step'))})"
    return f"""
_cf_x0 = _cf_num({base[affine]!r})
_cf_step = 1.0
if _cf_x0 is not None:
    if abs(_cf_x0) > 1e-9:
        _cf_step = abs(_cf_x0)
_CF_SWEEP = []
for _cf_i in range(3):
    _CF_SWEEP.append(_cf_num({call}))

def _cf_affine():
    if _cf_x0 is None:
        return False, "the argument it claims to be affine in is not a number"
    for _cf_y in _CF_SWEEP:
        if _cf_y is None:
            return False, "the formula did not return a number"
    second = (_CF_SWEEP[2] - _CF_SWEEP[1]) - (_CF_SWEEP[1] - _CF_SWEEP[0])
    slope = _CF_SWEEP[1] - _CF_SWEEP[0]
    ok = abs(second) <= 1e-6 * max(1.0, abs(_CF_SWEEP[2])) and abs(slope) > 1e-12
    return ok, "second difference " + str(second) + ", slope " + str(slope)
_cf_check("affine_in_declared_argument", _cf_affine)
"""


# ---------------------------------------------------------------------------
# reading the battery's output
# ---------------------------------------------------------------------------

_CHECK_LINE = re.compile(r"^CHECK:([A-Za-z0-9_]+)=(PASS|FAIL):(.*)$")
_DIGEST_LINE = re.compile(r"^DIGEST:(.*)$")

#: Checks whose failure is recorded but does not drop the operation. Kept empty
#: deliberately: an advisory check is a check nobody acts on. The field exists so
#: that adding one later is a visible decision rather than a quiet default.
ADVISORY: frozenset[str] = frozenset()


def parse_battery(text: str) -> tuple[list[Check], str, bool]:
    """(checks, digest, the battery ran to completion)."""
    checks: list[Check] = []
    digest = ""
    done = False
    for raw in (text or "").splitlines():
        line = raw.strip()
        m = _CHECK_LINE.match(line)
        if m:
            checks.append(Check(name=m.group(1), passed=m.group(2) == "PASS", detail=m.group(3)))
            continue
        m = _DIGEST_LINE.match(line)
        if m:
            digest = m.group(1).strip()
            continue
        if line.startswith("CHECKS_DONE:"):
            done = True
    return checks, digest, done


def verdict(op: Operation, checks: list[Check], done: bool) -> list[str]:
    """Why this operation is not verified, if it is not."""
    failures: list[str] = []
    if not done:
        failures.append("the battery did not run to completion")
    if not checks:
        failures.append("the battery produced no checks")
    for c in checks:
        if not c.passed and c.name not in ADVISORY:
            failures.append(f"{c.name}: {c.detail}")
    return failures


def library_catalogue(ops: Iterable[Operation], *, with_types: bool = True) -> str:
    """The verified library, rendered for a prompt. Names and prose, never code."""
    lines = []
    for op in ops:
        sig = ""
        if with_types:
            sig = f" [{', '.join(op.in_types) or 'nothing'} -> {op.out_type}]"
            if op.has_param:
                sig += f" (parameter: {op.param.get('name')})"  # type: ignore[union-attr]
        lines.append(f"- {op.name}{sig}: {op.doc}")
    return "\n".join(lines)

def library_gaps(ops: list[Operation]) -> dict[str, list[str]]:
    """Where the library fails to CHAIN, computed from its type tags alone.

    Composition wires an output tag to an input tag by string equality, so an
    operation whose output tag nothing consumes is a dead end, and one whose
    input tag nothing produces can never be reached. Both are invisible to the
    author, which is why the pipeline computes them and says so: the first
    library had two mapping operations, both stranded — nothing produced the key
    they consumed and nothing consumed the key they produced — so no graph could
    contain one, and every difficulty level that requires a mapping was
    uncomposable while looking perfectly well populated.

    Generic: it compares opaque strings and knows nothing about what any of them
    name.
    """
    produced = {o.out_type for o in ops if o.out_type}
    consumed = {t for o in ops for t in o.in_types}
    terminal = {t for t in produced if any(t.startswith(p) for p in TERMINAL_PREFIXES)}
    return {
        "dead_end_outputs": sorted(produced - consumed - terminal),
        "unreachable_inputs": sorted(consumed - produced),
        "produced": sorted(produced),
        "consumed": sorted(consumed),
    }
