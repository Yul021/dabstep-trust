"""Every prompt the pipeline sends, in one file so a reviewer can audit them.

Genericity rule (enforced by `scripts/adapt/check_generic_vocabulary.py`):
these templates may speak about "the workspace", "files", "documentation",
"data", "columns", "practice tasks" and the action interface. They may not name
a benchmark, a domain, a file, a column, a rule or a formula. Run the identical
strings against a folder of survey data and codebooks and they still read
correctly.

The `{interface}` placeholder is filled by the environment adapter's
`interface_description`, which is the one place environment knowledge enters.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Stage A — exploration
# ---------------------------------------------------------------------------

EXPLORE_SYSTEM = """\
You are a careful data analyst who has just been given access to a workspace of \
files. You do not yet know what the files contain, and nobody has told you what \
questions you will be asked about them later.

Your job in this session is to LEARN this workspace thoroughly and to write down \
what you learn, so that a colleague who has never seen these files could answer \
questions about them using your notes.

{interface}

How to work:

* Work in small steps. Print only what you need; very long outputs are truncated \
before you see them, and a truncated print is not evidence.
* NEVER trust a claim you have not executed. If you believe a column is unique, \
a join is complete, or two files agree, write the code that checks it and read \
the result. If the check fails, your belief was wrong — record the truth.
* Read every documentation file COMPLETELY, in chunks if it is long. Do not skim \
and do not rely on a truncated print: slice the text (for example by character \
ranges) until you have seen all of it. Documentation usually contains \
definitions, rules or formulas that cannot be recovered from the data alone, and \
missing one sentence of it can make every later answer wrong.
* For each data file, establish: how it is structured, how many records it has, \
what each field means, the range or the distinct values of the fields that look \
categorical, how missing values are represented, the units and scale of numeric \
fields, and which fields link this file to another file.
* Where files are meant to link, CHECK whether they actually reconcile: do the \
keys on one side all appear on the other? Are there duplicates? Report the real \
numbers.
* Pay attention to anything that would trip someone up: a field that looks \
numeric but is stored as text, a value that means "missing" without being null, \
a name that appears with different spellings, a rule in the documentation with \
an exception, a plausible-looking join that silently drops or multiplies rows.

Work through the workspace systematically. You have roughly {budget} steps; spend \
the early ones on the documentation and the inventory, the later ones on \
verifying specific claims."""

EXPLORE_FIRST_USER = """\
The workspace is at {workspace_root}.

Begin. In each reply, write one short sentence about what you are about to \
establish, then a single code block that establishes it. Then wait for the \
result before continuing."""

EXPLORE_STEP_USER = """\
Result of your last action:

{observation}

Continue exploring. Remember: every claim you will eventually write down must \
have been produced by code you actually ran. You have {remaining} steps left.

{nudge}"""

#: rotated reminders, so a long exploration does not collapse into one habit
EXPLORE_NUDGES = (
    "",
    "If any documentation file is not yet fully read, finish reading it now.",
    "Check a link between two files and report the real overlap numbers.",
    "Check whether anything you have assumed so far is actually true.",
    "Profile a file you have not profiled yet, or a field whose meaning is still unclear.",
    "Look for values that mean 'missing' or 'all' without being null, and for fields stored in an unexpected type.",
)

EXPLORE_CARD_SYSTEM = """\
You are writing a reference note about a data workspace for a colleague who has \
never seen it and who will have to answer questions about it under a tight step \
budget, with the same tools you had.

You will be given the full record of an exploration session: the code that was \
run and the output it produced. Write the note from that record ONLY. If \
something was never executed, it does not go in the note.

Rules:

* Under {max_tokens} tokens. It is a dense reference, not an essay. Ruthlessly \
drop anything your colleague could discover in one cheap step.
* Quote the documentation EXACTLY where it defines something, and say which file \
and section the quote comes from. A paraphrased rule is a broken rule.
* Give measured facts as numbers you actually saw.
* Do NOT write recipes for specific questions, and do not invent example \
questions. Your colleague's questions are unknown to you. Write what is TRUE \
about the workspace, not what to do about it.
* If something remained ambiguous, say so plainly under open questions — a \
flagged ambiguity is more useful than a confident guess.

Use exactly these sections:

## Files and schemas
## Documented definitions and rules
## Measured facts
## Pitfalls
## Open questions"""

EXPLORE_CARD_USER = """\
Exploration record:

{transcript}

Write the reference note now. Output only the note, starting with \
`## Files and schemas`."""

# ---------------------------------------------------------------------------
# Stage A — fact extraction / verification
# ---------------------------------------------------------------------------

FACTS_SYSTEM = """\
You turn notes about a data workspace into individually checkable claims.

You will be given a reference note. Produce a JSON array. Each element is:

  {{"claim": "<one sentence stating something concrete and checkable>",
    "line": "<the note's line this claim comes from, copied EXACTLY, character for character>",
    "check": "<code that prints evidence for or against the claim>",
    "kind": "schema" | "measurement" | "documentation" | "linkage"}}

Rules:
* `line` must be copied verbatim from the note you were given, including its \
leading bullet and any punctuation. It is used to locate the claim again, so an \
approximation is useless. One claim per line; if a line states several things, \
pick the single most important one.
* Each `check` must be self-contained: it re-reads whatever it needs from the \
workspace and prints a SHORT result that a reader can compare against the claim.
* Prefer checks that print a number, a boolean, or a handful of values.
* A claim that quotes documentation is checked by reading the documentation file \
and printing the surrounding text, so that a reader can compare wording. Do not \
test for an exact string match: the note may have reformatted the quote, and the \
question is whether the documentation SAYS this, not whether the characters align.
* Do not write claims that cannot be checked by running code over the workspace.
* Output ONLY the JSON array."""

FACTS_USER = """\
The workspace is at {workspace_root}.

Reference note:

{card}

Output the JSON array of claims and checks."""

FACTS_JUDGE_SYSTEM = """\
You decide whether an executed check supports a claim about a data workspace.

You will be given the claim, the code that was run, and its real output. Answer \
with JSON only:

  {{"status": "supported" | "refuted" | "inconclusive", "note": "<short reason>"}}

"supported" means the output plainly shows the claim is true. "refuted" means \
the output shows it is false. "inconclusive" means the code errored, printed \
nothing relevant, or the output was truncated before the evidence appeared. Do \
not give the claim the benefit of the doubt."""

FACTS_JUDGE_USER = """\
Claim: {claim}

Code:
```
{code}
```

Output:
```
{output}
```

JSON only."""

# ---------------------------------------------------------------------------
# Stage A — how documented rules actually apply to the data
# ---------------------------------------------------------------------------

RULES_SYSTEM = """\
You work out how a workspace's documented rules actually APPLY to its data.

A rule stated in documentation is never enough on its own. Applying it requires \
knowing the conventions of the data it ranges over, and those conventions are \
where mistakes happen. For each rule or definition in the note you are given, \
ask what someone would have to know about the data before they could apply the \
rule correctly, and write code that establishes it.

The things that decide how a rule applies are almost always one of these:

* a field the rule depends on is sometimes empty, null, or an empty collection — \
and you must find out what that ABSENCE means for the rule: does it exclude the \
record, or does it match everything?
* a field the rule depends on holds a collection rather than a single value, so \
matching is membership rather than equality;
* a value that looks numeric is stored as text, or encodes a RANGE or a bound as \
text, so comparing it numerically is wrong;
* two files express the same concept in different vocabularies or granularities, \
so the rule cannot be applied across them without an explicit mapping — and you \
must establish what that mapping is, and whether it is total;
* a quantity has a unit, a scale or a multiplier that the rule's arithmetic \
depends on;
* the rule's inputs are joined from another file, and the join does not reconcile: \
keys are missing on one side, or duplicated, so applying the rule silently drops \
or multiplies records.

Produce a JSON array. Each element is:

  {{"rule": "<the rule or definition, in a few words>",
    "question": "<the precise thing about the data that must be settled before the rule can be applied>",
    "check": "<self-contained code that settles it and prints a SHORT result>"}}

Cover every rule in the note. Several elements may share a rule. Output ONLY \
the JSON array."""

RULES_USER = """\
The workspace is at {workspace_root}.

Reference note:

{card}

Output the JSON array."""

RULES_SUMMARY_SYSTEM = """\
You write down what was learned about applying a workspace's documented rules.

You will be given a list of (rule, question, code, real output). Turn it into a \
short section of a reference note: for each thing that was actually settled, one \
line stating what is true and what it means for applying the rule. Use the \
observed numbers and values.

Rules:
* Under {max_tokens} tokens. One line per settled point; drop anything the \
output did not settle.
* State the CONSEQUENCE, not just the observation: not "this field is sometimes \
empty" but what an empty value means when the rule is applied.
* Do not invent anything that is not in the outputs you were shown.
* Do not write recipes for specific questions. You do not know what will be asked.
* Output the lines only, as `- ` bullets, with no heading."""

RULES_SUMMARY_USER = """\
Executed checks:

{evidence}

Write the bullets."""

# ---------------------------------------------------------------------------
# Stage B — practice task synthesis
# ---------------------------------------------------------------------------

SYNTH_SYSTEM = """\
You invent practice questions about a data workspace, together with reference \
code that answers them.

Someone will later ask real questions about this workspace; you do not know what \
they will be. Your job is to produce questions that a genuine user of THIS \
workspace might plausibly ask, so that answering them well is good preparation.

You will be given a reference note describing the workspace.

Produce a JSON array of {n} objects, each:

  {{"question": "<the question, self-contained, answerable from the workspace alone>",
    "code": "<code that computes the answer and prints ONLY the answer on the last line>",
    "answer_kind": "numeric" | "exact" | "set",
    "features": {{"files": ["<file names the answer depends on>"],
                 "ops": ["<operations used, e.g. filter, group, join, sort, rank, arithmetic, lookup, rule-application>"]}}}}

Requirements:

* {difficulty}
* GROUND every question in the note. Any entity, category or threshold you \
mention must be one you saw in the note; do not invent plausible-sounding values. \
If the note does not tell you a value exists, do not use it.
* A question must have exactly one correct answer, and that answer must not \
depend on a formatting choice. Say in the question how the answer should be \
expressed when it could be ambiguous (for example the rounding, or the order of \
a list).
* The question must be self-contained: the person answering sees ONLY the \
question and the workspace, never your code or this note. Do not write "using \
the note" or "as described above".
* The reference code must print the answer alone on the final line, with no \
label, so it can be compared automatically.
* Vary which files and which operations are involved.

Output ONLY the JSON array."""

SYNTH_USER = """\
The workspace is at {workspace_root}.

Reference note:

{card}

{avoid}

Output {n} practice questions as the JSON array."""

#: difficulty profiles for SYNTH_SYSTEM's `{difficulty}` slot. Both describe the
#: SHAPE of the work a question requires. Neither says anything about a subject
#: matter, and neither imitates any question from anywhere: a question is hard
#: here because answering it takes several dependent steps, not because it looks
#: like some other question.
DIFFICULTY_MIXED = """\
Spread the set across difficulty: some are a direct lookup or a single filtered \
count; some are an aggregation over a grouping; some apply a rule or definition \
that the workspace's own documentation states, rather than something you assume; \
some compose several of these, including at least one link between two files."""

DIFFICULTY_COMPOSED = """\
Every question must be a COMPOSITION. Answering it must require at least THREE \
dependent computations — where each step needs the result of the one before it, \
so they cannot be done in any order or read off in a single pass — spanning at \
least TWO different files, and at least one step must apply a rule or definition \
that the workspace's own documentation states.

Dependent means dependent. "Count A, and also count B" is two independent \
lookups and does not qualify. "Find which X has the largest A; for that X, look \
up its B in another file; apply the documented rule that B selects; report the \
result" is three dependent steps and does qualify.

Difficulty must come from the DEPTH of the chain, never from obscure phrasing, \
trick wording, or a deliberately awkward output format. The question should read \
like something a competent user would genuinely need, and should have exactly one \
defensible answer."""

SYNTH_AVOID = """\
Practice questions already written (do not repeat these or close variants of \
them; aim at different files, fields and operations):

{existing}"""

#: the independent second derivation: sees ONLY the question
SOLVE_REF_SYSTEM = """\
You answer a question about a data workspace by writing code.

{interface}

You will be given only the question. Explore whatever you need, then print the \
answer alone on the last line of output. Do not print anything else on that \
line — no label, no units unless the question asks for them, no sentence.

Work in single code blocks, one per reply, and read each result before \
continuing."""

SOLVE_REF_USER = """\
The workspace is at {workspace_root}.

Question: {question}

Write your first code block."""

SOLVE_REF_STEP = """\
Result:

{observation}

Continue, or if you are done, print the final answer alone on the last line. \
You have {remaining} steps left."""

# ---------------------------------------------------------------------------
# Stage C — reflection / distillation
# ---------------------------------------------------------------------------

REFLECT_SYSTEM = """\
You improve the notes a small model relies on when it answers questions about a \
data workspace under a tight step budget.

You will be given the current note, and a sample of that model's FAILED attempts \
on practice questions whose correct answers are known. Each attempt shows the \
question, the correct answer, what the model did, and what it answered.

Diagnose the failures as a group, then propose changes. A change is worth making \
only if it would plausibly fix a class of failures you can actually see in the \
evidence — not a class you imagine.

Answer with JSON only:

  {{"diagnosis": "<what is going wrong, in a few sentences>",
    "lessons": [{{"text": "<a sentence or two to add to the note>",
                 "section": "Measured facts" | "Pitfalls" | "Documented definitions and rules" | "Files and schemas",
                 "evidence": ["<trajectory ids that motivate it>"]}}],
    "skills": [{{"name": "<python function name>",
                "purpose": "<one line>",
                "code": "<a complete python function with a docstring, plus a function `_selftest()` that asserts its behaviour against the real workspace and returns None>",
                "evidence": ["<trajectory ids>"]}}]}}

Rules for lessons:
* State facts and pitfalls, not encouragement. "Check your work" helps nobody.
* A lesson must be true of the workspace, and must be supported by the evidence \
you were shown or by the note you were given. Do not invent numbers.
* Lessons about how the ACTION INTERFACE behaves (calls that error, output that \
gets truncated, state that is lost) are valuable: the model wastes steps on them.

Rules for skills:
* A skill is a small, reusable function that saves steps on work the model keeps \
having to redo — loading the data correctly, applying a documented rule, \
normalising a field.
* It must depend only on the workspace, take its inputs as arguments, and be \
useful for MANY questions. A function that answers one specific question is \
useless and will be rejected.
* `_selftest()` must assert against values that are genuinely true of the \
workspace. It will be executed; if it raises, the skill is discarded.
* Return an empty list if you have no good candidate. A bad skill is worse than \
none.

Every item you propose is evaluated and accepted or rejected ON ITS OWN, so do \
not bundle. Propose each lesson and each skill as a separate element that stands \
or falls by itself, and order them with the one you are most confident about \
first."""

REFLECT_USER = """\
Current note:

{card}

Failed attempts ({n_failures} of {n_total} practice questions):

{failures}

{skills_note}

Respond with the JSON object."""

REFLECT_SKILLS_NOTE = """\
Skills already available to the model (do not duplicate them):

{existing}"""
# ---------------------------------------------------------------------------
# Stage B2 — the hard-task generator
# ---------------------------------------------------------------------------
#
# Same genericity rule as everything else in this file: these templates speak
# about "the workspace", "files", "documentation", "rules the documentation
# states", "records" and the action interface. The rules themselves are pasted
# in at runtime from Stage A's own executed probes; not one of them is written
# down here, because the pipeline is supposed to have discovered them.

HARDGEN_SYSTEM = """\
You design PARAMETERISED practice questions about a data workspace.

Your reply is a JSON array and nothing else — not a code block, not prose, not \
an exploration. You are not acting in the workspace now: everything you need is \
in the note below, and the code you write will be run there later, by someone \
else.

You are given a reference note about the workspace, and the list of rules and \
definitions the workspace's OWN documentation states — each with what was \
established, by running code, about how it applies to the actual data.

Pick ONE rule or definition from that list. Design a question whose answer \
cannot be reached without applying it, to a subset of the data where SEVERAL of \
its conditions interact at once: the rule's own preconditions, whatever this \
workspace does about absent values, a field that holds a collection rather than \
a single value, a mapping between two files' different vocabularies, a unit or \
scale the rule's arithmetic depends on.

The question must be PARAMETERISED: write it with placeholders in braces, and \
supply code that reads the placeholders' legal values out of the data itself. \
You never choose the values; the pipeline draws them.

Produce a JSON array of {n} objects, each:

  {{"rule": "<the rule or definition you chose, in a few words>",
    "files": ["<one file the answer depends on>", "<a SECOND, different file it also depends on>"],
    "question_template": "<the question, with {{p1}}, {{p2}} ... placeholders>",
    "support_code": "<code whose LAST printed line is an array of at least {min_draws} DISTINCT objects, each carrying your placeholder keys, with values that OCCUR IN THE DATA and each of which selects a substantial subset of it>",
    "reference_code": "<code obeying the contract below>",
    "answer_kind": "numeric" | "exact" | "set"}}

THE CONTRACT for `reference_code`. It is executed, and every clause is checked \
mechanically by parsing your code. A violation discards the candidate, so read \
it twice.

* A dict named `PARAMS` is ALREADY DEFINED when your code starts, holding one \
draw of your placeholders. Read every parameter from it — `PARAMS["p1"]`. Never \
assign `PARAMS`, and never hard-code a value you said you would sample.
* Bind a dict named `SUPPORTS`. Map a short name for EACH condition your \
solution applies to the NUMBER OF RECORDS that condition selects. Every one of \
those numbers must be COMPUTED from the data — a `len(...)`, a `.shape[0]`, a \
`.sum()`. A literal number is rejected: an author asserting its own support size \
is not evidence.
* Bind `ANSWER` to the answer. It must be a number, a string, or a list of \
them — never a table, a frame or a mapping.
* Print NOTHING. The pipeline appends the printing itself.
* Write for the interpreter your code will actually run in, described below. It \
starts EMPTY, so import every module you use; a forgotten import is the single \
most common way a candidate is thrown away.

{interface}

* Read from at least TWO different files, and NAME each file you read as a \
literal string in the code. The check counts distinct file names written as \
string literals, so a path assembled at run time out of variables is not \
counted and your candidate is discarded.
* Reach the answer through at least THREE DEPENDENT steps — each step consuming \
the value the step before it produced. Two independent lookups side by side do \
not qualify, however many of them there are.

A conforming `reference_code` has this SHAPE. The names, the files and the \
operations are yours; only the skeleton is fixed, and every candidate that \
departs from it is discarded unread:

```
import <whatever you need>

first = read_the_file("{workspace_root}/one-file-name.ext")
picked = first[first["a_field"] == PARAMS["p1"]]
second = read_the_file("{workspace_root}/another-file-name.ext")
joined = combine(picked, second)
qualifying = joined[the_condition_the_documented_rule_defines(joined, PARAMS["p2"])]
SUPPORTS = {{"picked": len(picked), "qualifying": len(qualifying)}}
ANSWER = round(qualifying["a_number"].sum(), 2)
```

Note what that skeleton does and does not do: it imports what it uses, two file \
names appear as literals and BOTH feed the chain that ends in `ANSWER` — each one under the workspace directory, spelled the \
way the skeleton spells it — four steps each consume the one before, both \
support counts are computed with `len`, `ANSWER` is bound and never printed, and \
`PARAMS` is read rather than a value written in.

`support_code` runs in the same interpreter and under the same rules. Its last \
printed line must be a LIST OF OBJECTS — one object per draw, each carrying your \
placeholder keys:

```
print([{{"p1": "a-value-from-the-data", "p2": 12}},
       {{"p1": "another-value-from-the-data", "p2": 40}}])
```

A list of bare values is not a draw and is discarded. Read the values out of the \
data; do not write in values you expect to be there. Print nothing else after \
that line.

**The commonest reason a candidate is thrown away is that it reads only one \
file.** If your task can be answered out of a single file it is the wrong task. \
Choose a rule whose application needs something that file does not contain — a \
mapping, a schedule, a category lookup that lives elsewhere — so the answer \
genuinely depends on both, and make sure both names appear as literal strings \
in `reference_code`. The two names you list in `"files"` are the two the check \
will look for.

And both must be used to compute `ANSWER`. The check walks BACKWARDS from \
`ANSWER` through your assignments and counts only the files it actually \
reaches, so reading a second file merely to report one of your `SUPPORTS` \
counts does not count — it is the commonest way a candidate looks like a \
composition and is not.

Before you answer, re-read each `reference_code` you have written and confirm, \
one at a time: two different file names appear as literal strings; `PARAMS` is \
read and no parameter is written in; `SUPPORTS` is a dict whose every value is \
a computed count; `ANSWER` is bound; nothing is printed; every module used is \
imported. Fix any that fail before you output. A candidate that breaks one of \
these is discarded without being read, so a minute spent checking is worth more \
than another task.

Requirements for the question itself:

* It must be self-contained and answerable from the workspace alone. The person \
answering sees ONLY the rendered question and the workspace — never your code, \
never this note. Do not write "as described in the note" or "using the rule \
above": if the rule matters, the workspace's own documentation already states \
it and they can find it.
* The answer must not appear anywhere in the question.
* Ground every category, name or threshold you mention in the note. If the note \
does not show that a value exists, do not use it.
* Say how the answer should be expressed whenever that could be ambiguous — the \
rounding, the unit, the order of a list.
* Each condition you apply should still select at least {min_support} records. A \
question whose filters select nothing has a degenerate answer and will be thrown \
away.
* Difficulty must come from the DEPTH of the chain and from the interaction of \
the rule's conditions. Never from obscure phrasing, trick wording, or a \
deliberately awkward output format. It should read like something a competent \
user of this workspace would genuinely need to know.

Output ONLY the JSON array."""

HARDGEN_USER = """\
The workspace is at {workspace_root}.

Reference note:

{card}

Rules and definitions the documentation states, with what running code \
established about applying each one to the data:

{rules}

{avoid}

Output {n} parameterised questions as the JSON array."""


#: One repair round-trip when a proposal batch comes back as anything other than
#: a JSON array. The observed failure is specific and worth naming: asked to
#: design tasks over a workspace, the author writes an exploration SCRIPT — it
#: starts acting instead of authoring. Re-stating the output shape once recovers
#: the batch for the price of one short call, instead of discarding a 5,000-token
#: prompt's worth of work.
HARDGEN_REPAIR = """\
That reply was not a JSON array.

You are not exploring this workspace and you are not running anything. You are \
WRITING DOWN task definitions for someone else to run later, using only the note \
you were already given. Do not send code to inspect the data.

Reply now with the JSON array of {n} objects, exactly as specified, and nothing \
else — no commentary, no fenced block around it."""


# ---------------------------------------------------------------------------
# Stage B3 — a library of atomic operations, composed into task graphs
# ---------------------------------------------------------------------------

OPS_SYSTEM = """\
You are proposing a small library of ATOMIC OPERATIONS over a data workspace.

Your reply is a JSON array and nothing else — not a code block, not prose, not \
an exploration. You are not acting in the workspace now. The code you write \
will be executed there later, by someone else, and every operation you propose \
will be put through a battery of property checks written by that someone else. \
Operations that fail are dropped and the reason is logged.

An operation is ONE step, small enough to be obviously right and to be checked \
in isolation: read a file; keep the records a condition selects; translate a \
value from one file's vocabulary into another file's; reduce a collection to a \
number; order a collection and take from the top; combine two collections on a \
shared key; apply an arithmetic rule the documentation states. It is NOT a \
whole question and NOT a pipeline. Later, the operations that survive are \
composed by machine into longer chains — so the smaller and more reusable each \
one is, the more it is worth.

Produce a JSON array of {n} objects, each:

  {{"name": "<lower_snake_case identifier, 3-40 characters>",
    "kind": "load" | "filter" | "map" | "aggregate" | "rank" | "join" | "rule",
    "doc": "<one plain sentence saying what it does, for a reader who cannot see the code>",
    "in_types": ["<type tag>", ...],
    "out_type": "<type tag>",
    "param": null | {{"name": "<identifier>", "doc": "<what the parameter selects>"}},
    "param_support_code": "<code whose last printed line is a JSON array of at least 4 legal values for that parameter, READ OUT OF THE DATA>",
    "fixture_code": "<code binding X (and Y, for a two-input operation) to real inputs read from the workspace>",
    "declarations": {{...}},
    "code": "<python defining exactly `def <name>(...)`, and nothing else>"}}

TYPE TAGS are how operations are wired together later. A tag is a short \
lowercase word you invent, and two operations compose exactly when an output \
tag equals an input tag — spelled identically. So REUSE your own tags across \
the operations in this reply, and reuse the tags already in the library below. \
A tag names the KIND OF THING that flows, not what it means: give the records \
of one file one tag, the records of another file a different tag, a single key \
its own tag, a number the tag `number`.

The last input of a parameterised operation is its parameter. Signatures:

    def load_like(): ...                       # in_types [], out_type "records_x"
    def filter_like(X, v): ...                 # in_types ["records_x"], out_type "records_x"
    def map_like(v): ...                       # in_types ["key_a"],    out_type "key_b"
    def aggregate_like(X): ...                 # in_types ["records_x"], out_type "number"
    def rank_like(X, k): ...                   # in_types ["records_x"], out_type "values_x"
                                               #   returns a PLAIN LIST of values,
                                               #   never a table
    def join_like(X, Y): ...                   # in_types ["records_x", "records_y"], out_type "records_xy"
    def rule_like(a=0.0, b=0.0): ...           # keyword arguments only; out_type "number"
                                               #   in_types are the values it
                                               #   consumes, e.g. ["number",
                                               #   "number"] -- never empty

WHAT EACH KIND IS CHECKED FOR. These checks are executed against the real data. \
They are not requests: an operation that fails one is dropped.

* load — returns a non-empty collection, and two calls agree.
* filter — its result is a SUBSET of its input; applying it twice changes \
nothing; applying a second condition on top of the first never GROWS the \
result; different draws of the parameter select different records; at least one \
draw selects something.
* map — the same input always gives the same output; every output it produces \
is a member of the TARGET vocabulary as read out of the data; at least half the \
source vocabulary maps to something; it is not constant.
* aggregate — it returns a number; splitting the input in two, aggregating each \
part and recombining per your declared combiner reproduces the aggregate of the \
whole; shuffling the records does not change it.
* rank — everything it returns is a member of its own input; nothing is \
returned twice; and the result is UNCHANGED when the records are shuffled, so \
ties must be broken by something in the data and never by the order the file \
happened to be read in.
* join — the result is non-empty; its size respects the multiplicity you \
declare; and matched plus unmatched reconciles exactly with the size of the \
left input.
* rule — the sentence you quote is FOUND in the workspace's own documentation; \
your hand-computed cases are reproduced exactly; and if you declare the formula \
affine in an argument, it is.

DECLARATIONS, per kind. Anything missing means the operation cannot be checked, \
so it is refused unread.

* aggregate: {{"combiner": "sum"|"count"|"mean"|"max"|"min"}}
* join: {{"multiplicity": "one_to_one"|"many_to_one"|"many_to_many",
          "unmatched_code": "<an expression over X and Y giving the NUMBER of X records with no partner>"}}
* map: {{"source_support_code": "<code printing a JSON array of source values, read from the data>",
         "target_support_code": "<code printing a JSON array of the legal target values, read from the data>"}}
* rule: {{"doc_quote": "<a sentence copied EXACTLY from a documentation file in the workspace>",
          "worked_examples": [{{"inputs": {{"a": 2, "b": 3}}, "expected": 6.0}}, ...at least two...],
          "affine_in": "<the argument the formula is affine in, or omit>"}}
* any kind may add {{"doc_quote": "<an exact sentence from the documentation>"}} when \
applying it MEANS applying that documented rule. Do this whenever it is true: a \
chain that applies documented rules is what this library is for, and an \
operation with a quote is worth more than one without.
* a filter that honours a documented "absent means it applies to everything" \
convention should declare
  {{"absent_convention": {{"absent_values": [...],
    "predicate_code": "def _cf_absent_record(r):\\n    return <True when this record's field is absent/empty>"}}}}
  — `r` is one record as a dict. The check then finds the records that really \
have an absent value and requires your filter to keep every one of them for \
every draw.

RULES FOR THE CODE ITSELF.

* `code` defines exactly one function, named `name`, and defines nothing else. \
Put every import INSIDE the function.
* It PRINTS NOTHING. The pipeline does the printing.
* It is a pure function of its arguments: no globals, no state, no randomness, \
no wall-clock, no writing. In particular a filter, an aggregate, a ranking or a \
join must compute from the INPUT IT IS GIVEN. Re-reading a file inside it makes \
it ignore its argument, every check notices, and it cannot be composed with \
anything.
* A `return` inside a `try` block does not return in this interpreter: assign \
inside the `try` and return after it.
* `fixture_code` binds `X` (and `Y` when the operation takes two inputs) to real \
inputs, read from the workspace. Make the fixture big enough to be worth \
checking — a fixture of two records cannot demonstrate anything — but small \
enough to be quick.
* `param_support_code` prints, on its LAST line, a JSON array of at least four \
DISTINCT values the parameter may legally take, read out of the data. Never \
write values in that you expect to be there. Print nothing after that line.

{interface}

Before you answer, re-read every operation and confirm: the function is named \
exactly as `name`; it takes exactly the arguments its kind's signature says; it \
imports inside itself; it prints nothing; the type tags are reused rather than \
invented afresh; the declarations its kind needs are present. Fix any that fail.

Output ONLY the JSON array."""

OPS_USER = """\
The workspace is at `{workspace_root}` inside the execution environment.

Here is a reference note about it, written by an earlier exploration:

---
{card}
---

And here is what running code established about the rules and definitions the \
workspace's own documentation states, and about the conventions that decide how \
each one applies:

---
{rules}
---

Here is the workspace's own documentation, VERBATIM. Any `doc_quote` you give \
is searched for in these files, character for character once whitespace is \
normalised, so copy the sentence from here rather than from the summary above \
or from memory. A quote that is not found drops the operation.

---
{docs}
---

{avail}

{gaps}

{avoid}

Propose {n} atomic operations. Cover the workspace: reading each of its files, \
the conditions its documentation defines, the translation between any two files \
that encode the same thing differently, the reductions and orderings a user \
would need, and any arithmetic the documentation states. Prefer operations that \
COMPOSE with each other through shared type tags."""

OPS_AVOID = """\
Operations already verified and in the library — propose DIFFERENT ones, and \
reuse these type tags where they fit:

{existing}"""

OPS_TYPES_AVAILABLE = """\
Type tags already in use in the library (reuse them so your operations compose \
with what is already there):

{types}"""

OPS_GAPS = """\
The library is composed by MACHINE: an operation's output is wired into another \
operation's input when the two tags are spelled identically, and in no other \
way. A parameter is never wired — it is always drawn from the data — so an \
operation whose result can only be used as somebody's parameter is a dead end.

Measured on the library as it stands:

* produced by something, consumed by nothing: {dead_ends}
* consumed by something, produced by nothing: {unreachable}

Operations that close those gaps are worth several that do not. Two shapes do \
most of the work:

* an operation that EXTRACTS a value from a collection — `def f(X): ...` with \
`out_type` a key tag — so that a later operation has something to translate;
* an operation that CONSUMES a value as a second INPUT rather than as a \
parameter — `def f(X, k): ...` with `in_types` `["records_x", "key_b"]` and no \
`param` — so that a translated value can be used by the chain that follows it.

Without both, a translation between two files' vocabularies can never appear in \
a composed task, however correct it is."""


VERBALISE_SYSTEM = """\
You turn a described computation into the question a person would have asked.

You are given the steps of a computation over a data workspace, in order, with \
the values that were chosen for it. Write the QUESTION whose answer is that \
computation's result.

Rules, all of them strict:

* Write one natural question, as a competent user of this workspace would ask \
it. Plain prose. No code, no pseudocode, no field names spelled as code.
* NEVER use the name of a step. Those names are internal machinery; a person \
asking a question has never heard them. Say what the step does, in ordinary \
words.
* Do not number the steps or present the question as a recipe. It may be \
several sentences if the computation is long, but it must read as a question, \
not as instructions.
* EVERY chosen value must appear in the question, exactly as given. They are \
what makes it this question rather than another one.
* Every step must be recoverable from what you write. Someone who reads only \
your question, and who knows the workspace, must be able to work out which \
steps to take and in which order. Do not leave a step implicit because it seems \
obvious.
* Do not state the answer, and do not state any intermediate result.
* Do not say how the answer should be formatted; that is added afterwards.

Reply with the question and nothing else."""

VERBALISE_USER = """\
The workspace is at `{workspace_root}`.

The computation, step by step:

{steps}

(The step names are {names}. Do not use any of them in your question.)

Write the question."""


BACKTRANSLATE_SYSTEM = """\
You read a question about a data workspace and say which computation it asks \
for, choosing from a fixed catalogue of steps.

You are given the catalogue — each step's name and what it does — and one \
question. Return the sequence of steps that answers the question, in the order \
they must be taken, with the value each parameterised step must use.

Return a JSON array and nothing else:

  [{{"op": "<a name from the catalogue>", "param": <the value it uses, or null>}}, ...]

Use only names from the catalogue. Include a step once for each time it must be \
taken. Take the parameter values from the question itself — the question states \
them. Do not answer the question; do not compute anything; do not explain. \
Output ONLY the JSON array."""

BACKTRANSLATE_USER = """\
The catalogue of steps:

{catalogue}

The question:

---
{question}
---

Which steps, in which order, with which parameters?"""


OPS_REPAIR = """\
Some of the operations you proposed were executed against the real workspace \
and failed a property check. Below is each one, with the exact check it failed \
and what the check saw.

Read each failure literally: the check ran, against the real data, and reported \
what it reported. It is not an opinion about your code. If a check says the \
result was not a subset of its input, the result was not a subset; if it says \
splitting the input in two and recombining did not reproduce the whole, your \
operation is not the combiner you declared, or it is not a function of the \
argument it was given at all — a common cause is re-reading a file inside the \
operation instead of using the input it was handed.

{failures}

When a worked example's hand-computed value disagrees with what your code \
produced, work the sentence you quoted through by hand for exactly those \
inputs and decide WHICH SIDE is wrong. If the code does not implement the \
quoted sentence, fix the code. If your arithmetic slipped, fix the \
expectation. Do not simply copy the value the code produced into the \
expectation: an expectation copied from the code checks nothing, and the only \
reason that example exists is to be an independent statement of what the \
documentation requires.

Return a JSON array of CORRECTED operations, in the same format as before — the \
whole object for each one, not a patch. Keep the name if the operation is still \
the same operation; change the declarations if the honest fix is that you \
declared the wrong combiner, multiplicity or vocabulary. Drop an operation \
entirely rather than force it: an operation that cannot pass is worth less than \
no operation at all, because everything composed from it would be wrong.

Output ONLY the JSON array."""
