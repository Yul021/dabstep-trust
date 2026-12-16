"""Generic answer normalisation and equality checkers for practice tasks.

These decide whether the policy's `final_answer` for a *self-generated* practice
task matches the reference answer the pipeline derived. They are deliberately
domain-free: three answer kinds (numeric / exact / set), plus a light
normalisation that only removes formatting noise a text interface introduces
(surrounding whitespace and quotes, thousands separators, a trailing period).

They are NOT the benchmark's scorer and are never used to score the official
evaluation.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

#: answer kinds a synthesised task may declare
KINDS = ("numeric", "exact", "set")

_THOUSANDS = re.compile(r"(?<=\d),(?=\d\d\d(?:\D|$))")
_NUMERIC = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def normalise_scalar(value: Any) -> str:
    """Strip the formatting noise a text interface adds, nothing else."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        # avoid 0.30000000000000004 in canonical answers
        text = repr(round(value, 12))
    else:
        text = str(value)
    text = text.strip()
    # surrounding quotes / brackets a model likes to add
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1].strip()
    if text.endswith(".") and not _NUMERIC.match(text):
        text = text[:-1].strip()
    text = _THOUSANDS.sub("", text)
    return text


def as_number(value: Any) -> float | None:
    text = normalise_scalar(value)
    if text.endswith("%"):
        text = text[:-1].strip()
    text = text.replace(" ", "")
    if text.startswith("$") or text.startswith("€") or text.startswith("£"):
        text = text[1:]
    if not _NUMERIC.match(text):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def split_set(value: Any) -> list[str]:
    """Split a delimited answer into members, preserving nothing but content."""
    if isinstance(value, (list, tuple, set)):
        members = [normalise_scalar(v) for v in value]
    else:
        text = normalise_scalar(value)
        text = text.strip("[](){}")
        if not text:
            return []
        parts = re.split(r"\s*[,;]\s*", text) if re.search(r"[,;]", text) else [text]
        members = [normalise_scalar(p) for p in parts]
    return [m for m in members if m != ""]


def canonical(value: Any, kind: str) -> str:
    """The stored canonical form of a reference answer.

    It fixes the things that are *not* part of the answer — member order for a
    set, float formatting for a number, surrounding quotes — while preserving
    the case the workspace itself uses, because a name's case is content.

    It is therefore NOT a comparison key: two derivations that differ only in
    case have different canonical forms. Comparison always goes through
    `check()` / `agree()`, which apply the kind's own equality.
    """
    if kind == "numeric":
        n = as_number(value)
        if n is None:
            return normalise_scalar(value)
        # 6 significant decimals is well inside every tolerance we use
        return f"{n:.6f}".rstrip("0").rstrip(".") if math.isfinite(n) else str(n)
    if kind == "set":
        return ", ".join(sorted(split_set(value), key=str.casefold))
    return normalise_scalar(value)


@dataclass
class CheckResult:
    passed: bool
    detail: str = ""


def check(
    predicted: Any,
    reference: Any,
    kind: str,
    *,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-6,
    case_sensitive: bool = False,
) -> CheckResult:
    """Kind-specific equality. `rel_tol` only applies to `numeric`."""
    if kind not in KINDS:
        raise ValueError(f"unknown answer kind {kind!r} (expected one of {KINDS})")
    if kind == "numeric":
        p, r = as_number(predicted), as_number(reference)
        if p is None or r is None:
            return CheckResult(False, f"not numeric: predicted={predicted!r} reference={reference!r}")
        if math.isnan(p) or math.isnan(r):
            return CheckResult(math.isnan(p) and math.isnan(r), "nan")
        ok = math.isclose(p, r, rel_tol=rel_tol, abs_tol=abs_tol)
        return CheckResult(ok, f"{p} vs {r}")
    if kind == "set":
        p, r = split_set(predicted), split_set(reference)
        if not case_sensitive:
            ps, rs = {x.casefold() for x in p}, {x.casefold() for x in r}
        else:
            ps, rs = set(p), set(r)
        return CheckResult(ps == rs, f"{sorted(ps)} vs {sorted(rs)}")
    p, r = normalise_scalar(predicted), normalise_scalar(reference)
    if not case_sensitive:
        ok = p.casefold() == r.casefold()
    else:
        ok = p == r
    if not ok:
        # a scalar that happens to be numeric on both sides is compared as one:
        # "12.0" and "12" are the same answer under any reading.
        pn, rn = as_number(p), as_number(r)
        if pn is not None and rn is not None:
            ok = math.isclose(pn, rn, rel_tol=rel_tol, abs_tol=abs_tol)
    return CheckResult(ok, f"{p!r} vs {r!r}")


def agree(a: Any, b: Any, kind: str, **kw: Any) -> bool:
    """Do two independent derivations agree? (symmetric use of `check`)"""
    return check(a, b, kind, **kw).passed
