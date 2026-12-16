"""The two artifacts the pipeline produces, and how they are loaded.

* **The card** — a text note appended to the task message under a neutral
  header. It is prose, so it needs no loading machinery beyond a hash.
* **The skills file** — a python source file of small reusable functions. It is
  installed by executing its source in the episode's interpreter *before* the
  episode starts, which costs the policy no steps, and by listing the resulting
  signatures and docstrings in the task message so the policy knows they exist.

Both are content-addressed: `sha256()` of the exact bytes the harness will load
is recorded before any official evaluation, so a reader can prove the evaluated
artifact is the one the pipeline froze.

The header and the skills preamble are defined once, here, and asserted to match
the strings the evaluation harness uses (`tests/adapt/test_artifacts.py`), so the
text the policy sees while practising is the text it sees while being evaluated.
"""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from adapt import cardmode

#: Neutral header for the card. It says where the notes came from and nothing
#: about what they contain, so it carries no information about the workspace.
CARD_HEADER = cardmode.CARD_HEADER

#: Preamble for the skills listing in the task message.
SKILLS_HEADER = (
    "The following helper functions have already been defined in the python "
    "interpreter for this session. You can call them directly; you do not need "
    "to define them."
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Skill:
    name: str
    purpose: str
    code: str
    evidence: list[str] = field(default_factory=list)

    @property
    def signature(self) -> str:
        return describe_function(self.code, self.name) or f"{self.name}(...)"


def describe_function(source: str, name: str) -> str:
    """`name(args) -> short docstring first line`, parsed from the source."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            args = [a.arg for a in node.args.args]
            defaults = len(node.args.defaults)
            if defaults:
                args = args[: len(args) - defaults] + [f"{a}=..." for a in args[len(args) - defaults :]]
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            summary = doc[0] if doc else ""
            return f"{name}({', '.join(args)})" + (f" — {summary}" if summary else "")
    return ""


#: the sentinel the load-time self-test runner prints on success
SELFTEST_OK = "ADAPT_SKILLS_SELFTEST_OK"
#: the name of the runner the skills file exposes
SELFTEST_RUNNER = "_adapt_run_selftests"


def rename_selftest(source: str, skill: str) -> str:
    """Give a skill's `_selftest` a unique name so several can coexist.

    The reflector is asked for a function called `_selftest`; a skills file holds
    several skills, so they would collide.
    """
    return re.sub(r"(?<![A-Za-z0-9_])_selftest(?![A-Za-z0-9_])", f"_selftest_{skill}", source)


def strip_bare_selftest_calls(source: str) -> str:
    """Drop a module-level `_selftest()` call; the runner calls them instead."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    lines = source.splitlines()
    keep: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fname = getattr(node.value.func, "id", "") or getattr(node.value.func, "attr", "")
            if fname.lstrip("_").startswith("selftest"):
                continue
        end = getattr(node, "end_lineno", node.lineno)
        keep.append("\n".join(lines[node.lineno - 1 : end]))
    return "\n\n".join(keep).strip() + "\n"


def parse_skills_file(source: str) -> list[Skill]:
    """Recover the skill list from a skills file (top-level functions)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[Skill] = []
    lines = source.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):  # noqa: E501
            end = getattr(node, "end_lineno", node.lineno)
            code = "\n".join(lines[node.lineno - 1 : end])
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            out.append(Skill(node.name, doc[0] if doc else "", code))
    return out


def render_skills_file(skills: list[Skill]) -> str:
    """The exact bytes the harness will load and exec.

    The self-tests SHIP with the file and are run at load time, in the episode's
    own fresh trial, before the policy takes a step. A skill that passed its test
    during distillation but fails against the live workspace at evaluation time
    must not be silently offered to the policy — so the runner raises and the
    harness refuses the load.
    """
    if not skills:
        return ""
    parts = []
    for s in skills:
        parts.append(strip_bare_selftest_calls(rename_selftest(s.code, s.name)).strip())
    calls = "\n".join(f"    _selftest_{s.name}()" for s in skills)
    runner = (
        f"def {SELFTEST_RUNNER}():\n"
        '    """Run every skill\'s self-test against this workspace."""\n'
        f"{calls}\n"
        f'    return "{SELFTEST_OK}"\n'
    )
    return (
        "# Helper functions derived from this workspace by the adaptation\n"
        "# pipeline. Loaded into the interpreter before the session starts; the\n"
        "# self-tests below run at load time and the load is refused if any fails.\n\n"
        + "\n\n\n".join(parts)
        + "\n\n\n"
        + runner
    )


def selftest_probe(source: str) -> str:
    """The code the harness executes to install and verify the skills."""
    return f"{source}\n\nprint({SELFTEST_RUNNER}())\n"


def render_skills_listing(skills: list[Skill]) -> str:
    if not skills:
        return ""
    bullets = "\n".join(f"- {s.signature}" for s in skills)
    return f"{SKILLS_HEADER}\n{bullets}"


def render_card_block(card: str, mode: str = cardmode.DEFAULT_MODE) -> str:
    """What the card contributes to the task message, under this presentation."""
    return cardmode.render_block(card, mode)


def card_preload(card: str, mode: str = cardmode.DEFAULT_MODE) -> str:
    """Source a consultable presentation needs in the interpreter, if any."""
    return cardmode.render_preload(card, mode)


def compose_task_message(
    base: str,
    card: str = "",
    skills: list[Skill] | None = None,
    card_mode: str = cardmode.DEFAULT_MODE,
) -> str:
    """Append the artifacts to a task message, in a fixed order.

    Skills come last so their signatures sit closest to the model's turn.
    `card_mode` selects how the card is presented (`adapt.cardmode`); the
    default reproduces v0/v0.1 byte for byte.
    """
    parts = [base.rstrip()]
    block = render_card_block(card, card_mode)
    if block:
        parts.append(block)
    listing = render_skills_listing(skills or [])
    if listing:
        parts.append(listing)
    return "\n\n".join(parts)


_FENCE = re.compile(r"^```[a-zA-Z]*\s*$|^```$", re.M)


def clean_code(text: str) -> str:
    """Strip a stray markdown fence a model wrapped around its function."""
    return _FENCE.sub("", text or "").strip()
