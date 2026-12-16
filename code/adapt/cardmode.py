"""How the workspace card is PRESENTED to the policy — a generic, default-OFF knob.

The card buys accuracy on the work a policy cannot already do and costs accuracy
on the work it can: measured on real held-out questions, the v0.1 card was worth
several points overall and on the hard split, and *lost* several points on the
easy split. A note that is always in the prompt is read whether or not the
question needs it, and a policy that reads it starts doing the documented thing
to a question that needed no documentation.

So the card's CONTENT is one artifact and its PRESENTATION is another. This
module is the second one. Every mode below is stated over the card's own
structure — its section headings and their text — and names no subject matter:

``prompt``    the whole card in the task message (v0/v0.1 behaviour, the default)
``index``     section headings plus one line of each section in the task message;
              the full text of a section is fetched on demand
``consult``   nothing in the task message but one sentence saying the notes exist
              and how to print them; the whole card is fetched on demand
``gated``     the whole card in the task message, preceded by an instruction to
              first decide whether this question depends on documented rules
``two_tier``  the section headings only in the task message, as an always-on
              interface hint; each section's text is fetched on demand

The "on demand" channel is the one the harness already has for skills: source
executed in the episode's interpreter BEFORE step 0, which costs the policy no
step. Reading a section then costs exactly one step — the same price as any
other action — so a mode that never reads anything is strictly cheaper than
``prompt`` and a mode that reads everything is one step dearer.

The rendering is defined ONCE, here, and the evaluation harness imports the same
functions, so the text the policy practises under is the text it is evaluated
under (`tests/adapt/test_cardmode.py`).
"""
from __future__ import annotations

import re

#: Neutral header for the card. Says where the notes came from and nothing about
#: what is in them. Must equal `artifacts.CARD_HEADER`; asserted by a test.
CARD_HEADER = "Notes prepared earlier from exploring this workspace:"

#: The name the consultable notes are bound to inside the interpreter.
NOTES_FUNCTION = "workspace_notes"

#: Modes, in the order they are reported. `prompt` is the incumbent.
MODES = ("prompt", "index", "consult", "gated", "two_tier")
DEFAULT_MODE = "prompt"

#: How much of a section's first line an index entry keeps.
INDEX_LINE_CHARS = 160

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
#: markup a heading line carries that its plain name does not
_MARKUP = re.compile(r"[*_`]")


def split_sections(card: str) -> list[tuple[str, str]]:
    """The card as ``(heading, body)`` pairs, in order.

    A card with no headings at all is one unnamed section, so every mode still
    works on a card this pipeline did not write.
    """
    text = (card or "").strip()
    if not text:
        return []
    sections: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            sections.append((_MARKUP.sub("", match.group(1)).strip(), []))
        elif sections:
            sections[-1][1].append(line)
        else:
            sections.append(("", [line]))
    out: list[tuple[str, str]] = []
    for heading, body in sections:
        out.append((heading, "\n".join(body).strip()))
    return out


def section_names(card: str) -> list[str]:
    """The card's section headings, in order, skipping unnamed ones."""
    return [h for h, _ in split_sections(card) if h]


def _first_line(body: str, limit: int = INDEX_LINE_CHARS) -> str:
    """The first line of a section, as a one-line fact.

    List markers and emphasis are dropped so the entry reads as a sentence
    rather than as half a bullet.
    """
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)
        line = _MARKUP.sub("", line).strip()
        if not line:
            continue
        if len(line) > limit:
            line = line[: limit - 1].rstrip() + "…"
        return line
    return ""


def _pointer(names: list[str], *, listing: bool) -> str:
    """The sentence that tells the policy the notes are callable.

    `listing` adds the section names. It is on only where nothing else in the
    block already names them; repeating a list the policy can already see costs
    prompt tokens, which is the whole quantity these modes exist to reduce.
    """
    if not names:
        return f"Call {NOTES_FUNCTION}() in a python step to print these notes in full."
    call = (
        f"Call {NOTES_FUNCTION}(section) in a python step to print one section, "
        f"or {NOTES_FUNCTION}() for all of them."
    )
    if not listing:
        return call
    listed = ", ".join(f'"{n}"' for n in names)
    return f"{call} Sections: {listed}."


#: Prefix for the modes that put an index or a pointer in the task message
#: instead of the notes themselves. Same provenance claim as `CARD_HEADER`,
#: same silence about the contents.
AVAILABLE_HEADER = "Notes prepared earlier from exploring this workspace are available."

#: The instruction `gated` puts in front of the notes. It asks for a decision,
#: not for an answer, and it names no subject matter.
GATE_INSTRUCTION = (
    "Before reading the notes below, decide whether this question depends on a "
    "documented rule, a convention or a definition of this workspace. If it does "
    "not, answer it directly from the data and ignore the notes."
)


def render_block(card: str, mode: str = DEFAULT_MODE) -> str:
    """What this mode puts in the task message. ``""`` for an empty card."""
    card = (card or "").strip()
    if not card:
        return ""
    mode = (mode or DEFAULT_MODE).strip().lower()
    if mode not in MODES:
        raise ValueError(f"unknown card mode {mode!r}; known: {', '.join(MODES)}")
    if mode == "prompt":
        return f"{CARD_HEADER}\n{card}"
    if mode == "gated":
        return f"{GATE_INSTRUCTION}\n\n{CARD_HEADER}\n{card}"

    sections = split_sections(card)
    names = [h for h, _ in sections if h]
    if mode == "consult":
        # Nothing else here names a section, so the pointer must.
        return f"{AVAILABLE_HEADER} {_pointer(names, listing=True)}"
    pointer = _pointer(names, listing=False)
    if mode == "two_tier":
        if not names:
            return f"{AVAILABLE_HEADER} {_pointer(names, listing=True)}"
        listed = "; ".join(names)
        return f"{AVAILABLE_HEADER} They cover: {listed}.\n{pointer}"
    # index
    lines = [f"{AVAILABLE_HEADER} An index of them:"]
    for heading, body in sections:
        first = _first_line(body)
        label = heading or "(unnamed)"
        lines.append(f"- {label}: {first}" if first else f"- {label}")
    lines.append(pointer)
    return "\n".join(lines)


def needs_preload(mode: str = DEFAULT_MODE) -> bool:
    """Whether this mode fetches anything on demand."""
    return (mode or DEFAULT_MODE).strip().lower() in ("index", "consult", "two_tier")


def render_preload(card: str, mode: str = DEFAULT_MODE) -> str:
    """Source that binds the consultable notes inside the episode's interpreter.

    Executed before step 0 as a harness action, exactly as the skills artifact
    is: not in the memory, not visible to the model, not a step. It prints
    nothing, so it cannot be confused with an observation.

    The source is deliberately plain. This interpreter is restricted in ways
    that are invisible until something fails silently: a ``return`` inside a
    ``try`` is implemented by raising and is swallowed by the ``except``,
    ``x or y`` evaluates to a bool rather than to one of its operands, a call
    cannot unpack a mapping, and several builtins simply are not defined. None
    of those constructs appears below, and a test asserts their absence.
    """
    card = (card or "").strip()
    if not card or not needs_preload(mode):
        return ""
    sections = split_sections(card)
    named = [(h, b) for h, b in sections if h]
    items = named if named else [("notes", card)]

    entries = ",\n".join(f"    {h!r}: {b!r}" for h, b in items)
    order = ", ".join(repr(h) for h, _ in items)
    body = "\n\n".join(
        (f"## {h}\n{b}" if h else b) for h, b in sections
    )
    return (
        "# Notes prepared earlier from exploring this workspace, bound here so\n"
        "# the policy can print them on demand instead of being handed them.\n"
        "_ws_notes_sections = {\n"
        f"{entries}\n"
        "}\n"
        f"_ws_notes_order = [{order}]\n"
        f"_ws_notes_full = {body!r}\n"
        "\n"
        f"def {NOTES_FUNCTION}(section=None):\n"
        '    """Print notes prepared earlier from exploring this workspace."""\n'
        "    if section is None:\n"
        "        print(_ws_notes_full)\n"
        "        return None\n"
        "    key = str(section).strip().lower()\n"
        "    hits = []\n"
        "    for name in _ws_notes_order:\n"
        "        if name.lower() == key:\n"
        "            hits.append(_ws_notes_sections[name])\n"
        "    if len(hits) == 0:\n"
        "        for name in _ws_notes_order:\n"
        "            if key in name.lower() or name.lower() in key:\n"
        "                hits.append(_ws_notes_sections[name])\n"
        "    if len(hits) == 0:\n"
        "        print('No section matched. Sections: ' + ', '.join(_ws_notes_order))\n"
        "        return None\n"
        "    print('\\n\\n'.join(hits))\n"
        "    return None\n"
    )
