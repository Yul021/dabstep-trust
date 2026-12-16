"""Stage B3 — a CONSTRUCTION-FIRST task generator.

Everything before this round verified a task's ANSWER: by determinism, and by
having a second model derive it from the question alone and agree. The second
gate is what made the last set laborious rather than hard — a task on which a
competent solver gets a different number is exactly what a hard task is, and the
gate could not tell that from an ambiguous question, so it threw both away.

Here nothing verifies an answer. The pipeline verifies the OPERATIONS
(`adapt.ops`), composes them into typed graphs (`adapt.graphs`), and takes the
executed output of the graph as gold. Given operations that have each passed a
battery of executed property and metamorphic checks, the composition is right
because it is the composition. The only thing a model is then asked for is the
QUESTION, and the question is checked structurally — by back-translating it into
a graph specification and comparing the specifications (`adapt.verbalise`) —
never by comparing answers.

The stages, cheapest first:

    propose operations -> parse -> draw their supports -> battery, twice, in
    fresh trials -> a verified library

    compose graphs per difficulty level -> execute -> determinism across fresh
    trials -> non-degeneracy over a distribution of draws -> verbalise ->
    back-translate -> structural match -> a task

Difficulty is a property of the graph — its depth, how many files the answer
depends on, how many documented rules interact in it, whether an intermediate
vocabulary has to be mapped — and is measured, not declared.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from adapt import checkers, graphs, ops as opsmod, prompts, structure, verbalise
from adapt.config import RunConfig
from adapt.envs.base import EnvAdapter
from adapt.hardgen import EPILOGUE, judge_degeneracy, parse_execution, rule_seed, _literal_array
from adapt.llm import ChatModel, extract_json
from adapt.ops import Operation
from adapt.synth import PracticeTask, answer_is_in_question

OPS_FUNNEL = (
    "proposed",
    "parsed",
    "drawn",
    "battery_ran",
    "deterministic",
    "verified",
)

TASK_FUNNEL = (
    "composed",
    "executed",
    "deterministic",
    "non_degenerate",
    "verbalised",
    "faithful",
    "kept",
)


def task_id(cfg: RunConfig, idx: int, prefix: str = "c") -> str:
    """An id that cannot collide with one from another run of this generator."""
    return f"{prefix}{cfg.extra.get('run_token', '0')}{idx:05d}"


# ---------------------------------------------------------------------------
# helpers over trial output
# ---------------------------------------------------------------------------


async def _run_fresh(adapter: EnvAdapter, code: str, tag: str) -> tuple[bool, str]:
    trial = await adapter.open_trial(tag=tag)
    try:
        obs = await trial.run_code(code)
        return obs.ok, obs.text or ""
    finally:
        await trial.close()


def parse_value_list(output: str, *, limit: int = 400) -> list[Any]:
    """The last printed line that parses as an array of scalars.

    JSON or a python repr: `print(list_of_values)` produces the latter, and a
    parser that insisted on JSON threw away values the workspace had already
    yielded (the hard-task generator lost a round to exactly that).
    """
    lines = [l.strip() for l in (output or "").splitlines() if l.strip()]
    for line in reversed(lines[-12:]):
        if not line.startswith("["):
            continue
        parsed = _literal_array(line)
        if parsed is None:
            continue
        out: list[Any] = []
        seen: set[str] = set()
        for v in parsed:
            if isinstance(v, (dict, list, set, tuple)):
                continue
            stamp = json.dumps(v, sort_keys=True, default=str)
            if stamp in seen:
                continue
            seen.add(stamp)
            out.append(v)
            if len(out) >= limit:
                break
        return out
    return []


# ---------------------------------------------------------------------------
# the operation library
# ---------------------------------------------------------------------------


#: How much of the workspace's own documentation the operation author is shown.
#: The whole point of a documented-rule operation is that it applies what the
#: DOCUMENTATION says, and the check for that is a verbatim search of the
#: workspace's text files. Asking a model to reproduce a sentence it has only
#: seen paraphrased in a summary is asking it to guess: of the first round's
#: rule-bearing proposals, every single one was dropped for a quote that is not
#: in any documentation file, and the library came out with no documented rule
#: in it at all -- which makes every difficulty level above the first
#: uncomposable. So the pipeline reads the documentation and hands it over.
#:
#: Generic: it knows that documentation tends to be text, and nothing else. It
#: does not know which file is documentation, what any of it says, or that any
#: of it matters.
DOC_EXTENSIONS = (".md", ".txt", ".rst", ".markdown")


def _doc_index_code(root: str) -> str:
    """List the workspace's text files and their sizes."""
    return f"""
import json
import os

_rows = []
for _base, _dirs, _files in os.walk({root!r}):
    for _n in _files:
        if _n.lower().endswith({DOC_EXTENSIONS!r}):
            _p = os.path.join(_base, _n)
            _sz = 0
            try:
                _sz = os.path.getsize(_p)
            except Exception:
                _sz = 0
            _rows.append([_p, _sz])
print(json.dumps(sorted(_rows)))
"""


def _doc_slice_code(path: str, offset: int, length: int) -> str:
    return f"""
_fh = open({path!r}, "r", errors="ignore")
_body = _fh.read()
_fh.close()
print(_body[{offset}:{offset + length}])
"""


#: One observation is truncated well before a documentation file ends -- reading
#: the whole thing in one action returned 10.8 KB of a 22 KB manual, silently.
#: So it is read in slices comfortably under that.
DOC_SLICE = 5000


async def read_documentation(
    adapter: EnvAdapter, root: str, *, per_file: int = 40000, total: int = 60000
) -> str:
    """The workspace's own text files, read through a trial and handed over verbatim.

    Generic: it knows that documentation tends to be text, and nothing else. It
    does not know which file is documentation, what any of it says, or that any
    of it matters.
    """
    trial = await adapter.open_trial(tag="cf-docs")
    out: list[str] = []
    try:
        obs = await trial.run_code(_doc_index_code(root))
        rows = _literal_array(_last_json_line(obs.text or "")) or []
        budget = total
        for row in rows:
            if budget <= 0 or not isinstance(row, list) or len(row) != 2:
                continue
            path, size = str(row[0]), int(row[1] or 0)
            out.append(f"=== {path.rsplit('/', 1)[-1]} ===")
            taken = 0
            while taken < min(size, per_file) and budget > 0:
                chunk = await trial.run_code(_doc_slice_code(path, taken, DOC_SLICE))
                if not chunk.ok:
                    break
                body = _strip_wrapper(chunk.text or "")
                if not body:
                    break
                out.append(body)
                taken += DOC_SLICE
                budget -= len(body)
    finally:
        await trial.close()
    return "\n".join(out).strip()


def _last_json_line(text: str) -> str:
    for line in reversed([l.strip() for l in (text or "").splitlines() if l.strip()]):
        if line.startswith("["):
            return line
    return ""


def _strip_wrapper(text: str) -> str:
    """The environment's own framing around a printed value."""
    body = text or ""
    marker = "Execution logs:"
    if marker in body:
        body = body.split(marker, 1)[1]
    tail = "Last output from code snippet:"
    if tail in body:
        body = body.split(tail, 1)[0]
    return body.strip("\n")


async def propose_operations(
    author: ChatModel,
    cfg: RunConfig,
    card: str,
    rules: str,
    n: int,
    library: list[Operation],
    seed: int,
    interface: str,
    docs: str = "",
) -> list[dict]:
    avail = ""
    gaps = ""
    types = sorted({t for op in library for t in [*op.in_types, op.out_type] if t})
    if types:
        avail = prompts.OPS_TYPES_AVAILABLE.format(types=", ".join(types))
        holes = opsmod.library_gaps(library)
        gaps = prompts.OPS_GAPS.format(
            dead_ends=", ".join(holes["dead_end_outputs"]) or "(none)",
            unreachable=", ".join(holes["unreachable_inputs"]) or "(none)",
        )
    avoid = ""
    if library:
        avoid = prompts.OPS_AVOID.format(
            existing=opsmod.library_catalogue(library[-40:])
        )
    raw = await author.complete(
        [
            {
                "role": "system",
                "content": prompts.OPS_SYSTEM.format(n=n, interface=interface),
            },
            {
                "role": "user",
                "content": prompts.OPS_USER.format(
                    workspace_root=cfg.extra.get("workspace_root", "the workspace"),
                    card=card,
                    rules=rules,
                    docs=docs,
                    avail=avail,
                    gaps=gaps,
                    avoid=avoid,
                    n=n,
                ),
            },
        ],
        stage="B3.ops.propose",
        temperature=0.9,
        max_tokens=14000,
        seed=seed,
    )
    try:
        items = extract_json(raw)
    except ValueError:
        return []
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


async def repair_operations(
    author: ChatModel,
    cfg: RunConfig,
    broken: list[tuple[dict, list[str]]],
    *,
    seed: int,
    limit: int = 8,
) -> list[dict]:
    """Hand the executed failures back and ask for corrected operations."""
    blocks = []
    for item, why in broken[:limit]:
        blocks.append(
            json.dumps(item, ensure_ascii=False, default=str)[:3000]
            + "\n  FAILED:\n"
            + "\n".join(f"    - {w[:300]}" for w in why[:6])
        )
    raw = await author.complete(
        [
            {"role": "system", "content": prompts.OPS_REPAIR.format(failures="\n\n".join(blocks))},
            {"role": "user", "content": "Return the corrected JSON array."},
        ],
        stage="B3.ops.repair",
        temperature=0.4,
        max_tokens=12000,
        seed=seed,
    )
    try:
        items = extract_json(raw)
    except ValueError:
        return []
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


async def verify_operation(
    adapter: EnvAdapter, cfg: RunConfig, op: Operation
) -> dict[str, Any]:
    """Draw the operation's support, then run its battery twice in fresh trials.

    Two fresh trials rather than two calls: a battery that passes twice in one
    interpreter has only shown that the operation is consistent with whatever
    that interpreter had already loaded. Determinism is a claim about the
    workspace, so it needs a second one.
    """
    record: dict[str, Any] = {"name": op.name, "kind": op.kind, "stage": "parsed"}
    root = cfg.extra.get("workspace_root", ".")

    record["code"] = op.code[:1500]
    record["fixture"] = op.fixture_code[:800]
    record["declarations"] = {k: str(v)[:300] for k, v in op.declarations.items()}
    if op.has_param:
        ok, text = await _run_fresh(adapter, op.param_support_code, "cf-support")
        values = parse_value_list(text) if ok else []
        record["support_values"] = len(values)
        if len(values) < cfg.cfgen_min_op_values:
            record["support_tail"] = (text or "")[-400:]
            op.failures.append(
                f"support code yielded {len(values)} distinct values, needs "
                f">= {cfg.cfgen_min_op_values} (ran={ok}); it printed: "
                f"{(text or '')[-200:]!r}"
            )
            record["failures"] = op.failures
            return record
        op.support = values
        record["draws"] = values[:8]
    record["stage"] = "drawn"

    if op.kind == "map":
        for key, store, limit in (
            ("source_support_code", "_source_values", 60),
            ("target_support_code", "_target_values", 600),
        ):
            ok, text = await _run_fresh(adapter, str(op.declarations[key]), f"cf-{key}")
            values = parse_value_list(text, limit=limit) if ok else []
            if not values:
                record[f"{key}_tail"] = (text or "")[-300:]
                op.failures.append(
                    f"{key} yielded no values (ran={ok}); it printed: {(text or '')[-200:]!r}"
                )
                record["failures"] = op.failures
                return record
            op.declarations[store] = values

    program = opsmod.battery_for(op, root, op.support[: cfg.cfgen_min_draws + 2])
    record["battery_bytes"] = len(program)
    ok1, out1 = await _run_fresh(adapter, program, "cf-battery-1")
    checks1, digest1, done1 = opsmod.parse_battery(out1)
    record["stage"] = "battery_ran" if done1 else "parsed"
    record["checks"] = [asdict(c) for c in checks1]
    record["digest"] = digest1
    if not ok1 and not checks1:
        op.failures.append(f"the battery did not run: {out1[-400:]}")
        record["failures"] = op.failures
        return record

    ok2, out2 = await _run_fresh(adapter, program, "cf-battery-2")
    checks2, digest2, done2 = opsmod.parse_battery(out2)
    verdicts1 = {c.name: c.passed for c in checks1}
    verdicts2 = {c.name: c.passed for c in checks2}
    if verdicts1 != verdicts2:
        op.failures.append(
            f"the battery disagreed with itself across two fresh trials: "
            f"{sorted(set(verdicts1.items()) ^ set(verdicts2.items()))[:4]}"
        )
    if digest1 != digest2:
        op.failures.append(
            f"the operation's output differs between fresh trials: "
            f"{digest1[:60]!r} vs {digest2[:60]!r}"
        )
    if not op.failures:
        record["stage"] = "deterministic"

    op.checks = checks1
    op.digest = digest1
    op.failures.extend(opsmod.verdict(op, checks1, done1))
    op.files = graphs.op_files(op)
    record["files"] = op.files
    record["failures"] = op.failures
    if op.ok:
        record["stage"] = "verified"
    return record


async def build_library(
    adapter: EnvAdapter,
    author: ChatModel,
    cfg: RunConfig,
    card: str,
    rules: str,
    interface: str,
    docs: str = "",
    seed_library: list[Operation] | None = None,
) -> tuple[list[Operation], dict[str, Any]]:
    funnel: Counter = Counter()
    library: list[Operation] = list(seed_library or [])
    log = open(cfg.logs_dir / "cfgen_ops.jsonl", "a", encoding="utf-8")
    sem = asyncio.Semaphore(cfg.cfgen_ops_concurrency)
    seen_names: set[str] = {o.name for o in library}

    async def one(item: dict, *, repair: bool = False) -> tuple[Operation | None, dict, dict]:
        async with sem:
            try:
                op = opsmod.parse_operation(item)
            except opsmod.OpError as exc:
                return None, {"stage": "proposed", "name": item.get("name"),
                              "repair": repair, "refused": str(exc)}, item
            except Exception as exc:  # noqa: BLE001
                return None, {"stage": "proposed", "name": item.get("name"), "repair": repair,
                              "refused": f"{type(exc).__name__}: {exc}"[:200]}, item
            if op.name in seen_names and not repair:
                return None, {"stage": "proposed", "name": op.name,
                              "refused": "duplicate name"}, item
            seen_names.add(op.name)
            try:
                rec = await verify_operation(adapter, cfg, op)
            except Exception as exc:  # noqa: BLE001
                return None, {"stage": "error", "name": op.name, "repair": repair,
                              "refused": f"{type(exc).__name__}: {exc}"[:200]}, item
            rec["repair"] = repair
            return (op if op.ok else None), rec, item

    def absorb(results, *, count_proposed: bool) -> list[tuple[dict, list[str]]]:
        """Bank what passed; return what failed, with why, for one repair round."""
        broken: list[tuple[dict, list[str]]] = []
        for op, rec, item in results:
            stage = str(rec.get("stage") or "proposed")
            if count_proposed:
                reached = OPS_FUNNEL.index(stage) if stage in OPS_FUNNEL else 0
                for s in OPS_FUNNEL[1 : reached + 1]:
                    funnel[s] += 1
            log.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            if op is not None:
                library.append(op)
                continue
            why = list(rec.get("failures") or [])
            if rec.get("refused"):
                why.append(str(rec["refused"]))
            if why:
                broken.append((item, why))
                # the name is freed again: a repair keeps it
                seen_names.discard(str(item.get("name") or ""))
        return broken

    for batch in range(cfg.cfgen_ops_max_batches):
        if len(library) >= cfg.cfgen_ops_target:
            break
        proposed = await propose_operations(
            author, cfg, card, rules, cfg.cfgen_ops_batch, library,
            seed=cfg.seed + 7717 * (batch + 1), interface=interface, docs=docs,
        )
        funnel["proposed"] += len(proposed)
        if not proposed:
            funnel["empty_batch"] += 1
            continue
        broken = absorb(
            await asyncio.gather(*[one(i) for i in proposed]), count_proposed=True
        )
        # One repair round, with the EXECUTED failure handed back. The checks are
        # specific and mechanical, so most of what they catch is a fixable
        # mistake rather than a wrong idea -- and an operation costs so little to
        # re-check that the alternative is throwing away most of the batch.
        for _ in range(cfg.cfgen_ops_repair_rounds):
            if not broken or len(library) >= cfg.cfgen_ops_target:
                break
            fixed = await repair_operations(author, cfg, broken, seed=cfg.seed + 977 * (batch + 1))
            funnel["repair_proposed"] += len(fixed)
            if not fixed:
                break
            broken = absorb(
                await asyncio.gather(*[one(i, repair=True) for i in fixed]),
                count_proposed=False,
            )
        log.flush()
        author.spend.dump(str(Path(cfg.out_dir) / "spend_cfgen.json"))
        print(
            f"[B3.ops] batch {batch + 1}: proposed {len(proposed)}, "
            f"verified {len(library)}/{cfg.cfgen_ops_target}",
            flush=True,
        )
    log.close()

    with open(cfg.artifacts_dir / "operations.jsonl", "w", encoding="utf-8") as fh:
        for op in library:
            fh.write(json.dumps(op.as_dict(), ensure_ascii=False, default=str) + "\n")
    summary = {
        "funnel": {s: funnel[s] for s in OPS_FUNNEL},
        "empty_batches": funnel["empty_batch"],
        "verified": len(library),
        "seeded_with": len(seed_library or []),
        "by_kind": dict(Counter(o.kind for o in library)),
        "rule_bearing": sum(1 for o in library if o.is_rule_bearing),
        "type_tags": sorted({t for o in library for t in [*o.in_types, o.out_type] if t}),
        "gaps": opsmod.library_gaps(library),
    }
    (cfg.logs_dir / "cfgen_ops_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return library, summary


# ---------------------------------------------------------------------------
# graphs -> tasks
# ---------------------------------------------------------------------------


async def execute_graph(
    adapter: EnvAdapter, g: graphs.TaskGraph, index: dict[str, Operation], tag: str
) -> tuple[bool, dict[str, int], str, str]:
    program = graphs.render_program(g, index) + EPILOGUE
    ok, text = await _run_fresh(adapter, program, tag)
    supports, answer = parse_execution(text)
    return ok, supports, answer, text


async def make_task(
    adapter: EnvAdapter,
    author: ChatModel,
    cfg: RunConfig,
    g: graphs.TaskGraph,
    index: dict[str, Operation],
    catalogue: str,
    idx: int,
) -> tuple[PracticeTask | None, dict[str, Any]]:
    rng = random.Random(cfg.seed + 104729 * idx)
    rec: dict[str, Any] = {
        "idx": idx,
        "stage": "composed",
        "level": g.level,
        "depth": g.depth,
        "width": g.width,
        "files": g.files,
        "rules": g.rules,
        "maps": g.maps,
        "ops": g.op_names,
    }
    program = graphs.render_program(g, index)
    contract = structure.contract_report(program)
    rec["contract_ok"] = contract.ok
    if not contract.ok:
        # The pipeline wrote this program, so a violation is the pipeline's bug
        # and not a candidate's fault. Recorded loudly rather than skipped.
        rec["detail"] = f"generated program breaks the contract: {contract.reason}"
        return None, rec

    ok, supports, answer, text = await execute_graph(adapter, g, index, "cf-graph")
    rec["supports"] = supports
    if not ok or not answer:
        rec["detail"] = f"did not produce an answer: {text[-240:]}"
        return None, rec
    rec["stage"] = "executed"

    ok2, _s2, answer2, _t2 = await execute_graph(adapter, g, index, "cf-det")
    kind, clause = graphs.infer_answer_kind(answer)
    if not ok2 or not answer2 or not checkers.agree(answer, answer2, kind):
        rec["detail"] = f"non-deterministic across fresh trials: {answer!r} vs {answer2!r}"
        return None, rec
    rec["stage"] = "deterministic"
    rec["answer_kind"] = kind

    # -- the answer distribution the non-degeneracy checks need ---------------
    others: list[str] = []
    trial = await adapter.open_trial(tag="cf-perturb")
    try:
        for _ in range(cfg.cfgen_draws_per_task - 1):
            alt = graphs.redraw(g, index, rng)
            obs = await trial.run_code(graphs.render_program(alt, index) + EPILOGUE)
            if obs.ok:
                _sup, a = parse_execution(obs.text or "")
                if a:
                    others.append(a)
    finally:
        await trial.close()
    rec["draw_answers"] = others

    deg = judge_degeneracy(
        # the question does not exist yet, so the "question quotes its answer"
        # half of the check is applied separately below, once it does
        "", answer, kind, supports, others, min_support=cfg.cfgen_min_support,
    )
    rec["degeneracy"] = asdict(deg)
    if not deg.ok:
        rec["detail"] = "; ".join(deg.failures)
        return None, rec
    rec["stage"] = "non_degenerate"

    # -- the question, written from the graph and checked against it ----------
    question = await verbalise.write_question(
        author, g, index,
        description=graphs.describe(g, index),
        workspace_root=cfg.extra.get("workspace_root", "the workspace"),
        seed=cfg.seed + 31337 * idx,
    )
    rec["question"] = question
    if not question or len(question) < 40:
        rec["detail"] = "the verbalisation produced nothing usable"
        return None, rec
    named = verbalise.uses_operation_name(question, index)
    if named:
        rec["detail"] = f"the question names internal machinery: {named[:3]}"
        rec["mismatch"] = "named_an_operation"
        return None, rec
    if verbalise.is_refusal(question):
        # A refusal recites the steps in order, so the back-translation recovers
        # them perfectly and the faithfulness check passes: it compares
        # structure, and a faithful description of the graph is faithful whether
        # or not it is a question.
        rec["detail"] = "the verbalisation declined instead of writing a question"
        rec["mismatch"] = "refusal"
        return None, rec
    gold = graphs.canonical_answer(answer, kind, clause)
    if answer_is_in_question(question, gold):
        rec["detail"] = "the question quotes its own answer"
        rec["mismatch"] = "answer_in_question"
        return None, rec
    rec["stage"] = "verbalised"

    back = await verbalise.back_translate(
        author, question, catalogue, seed=cfg.seed + 65537 * idx
    )
    faith = verbalise.compare(g, back)
    rec["faithfulness"] = faith.as_dict()
    if not faith.ok:
        rec["mismatch"] = faith.mismatch
        rec["detail"] = faith.detail
        return None, rec
    rec["stage"] = "faithful"

    task = PracticeTask(
        id=task_id(cfg, idx),
        question=graphs.with_format_clause(question, clause),
        answer_kind=kind,
        answer=gold,
        reference_code=program,
        features={
            "level": g.level,
            "depth": g.depth,
            "width": g.width,
            "files": g.files,
            "answer_files": graphs.answer_files(g, index),
            "rules": g.rules,
            "maps": g.maps,
            "ops": g.op_names,
            "answer_format": clause,
        },
        evidence={
            "graph": g.as_dict(),
            "params": g.params,
            "supports": supports,
            "draw_answers": deg.draw_answers,
            "answer_share": deg.answer_share,
            "perturbation_changed": deg.perturbation_changed,
            "determinism_answers": [answer, answer2],
            "raw_answer": answer,
            "backtranslation": faith.spec,
            "contract_ok": contract.ok,
        },
    )
    rec["stage"] = "kept"
    return task, rec


def _plan(cfg: RunConfig) -> list[int]:
    """How many graphs to attempt at each difficulty level."""
    levels = [int(x) for x in str(cfg.cfgen_levels).split(",") if x.strip()]
    per = max(1, cfg.cfgen_target // max(1, len(levels)))
    out: list[int] = []
    for lv in levels:
        out.extend([lv] * per)
    return out


async def run_cfgen(
    adapter: EnvAdapter,
    author: ChatModel,
    cfg: RunConfig,
    card: str,
    rule_evidence: list[dict],
    *,
    library_path: str = "",
) -> tuple[list[PracticeTask], dict[str, Any]]:
    cfg.ensure_dirs()
    cfg.extra.setdefault("workspace_root", adapter.workspace_root)
    cfg.extra.setdefault("run_token", f"{int(time.time()) % 100000:05d}")
    interface = getattr(adapter, "code_execution_notes", "") or adapter.interface_description
    rules = rule_seed(rule_evidence)

    if library_path:
        library = load_operations(library_path)
        if len(library) < cfg.cfgen_ops_target:
            # Reusing a library is not the same as freezing it: a library that
            # cannot chain composes nothing, and the gap report is what tells the
            # author where it cannot chain.
            docs = await read_documentation(adapter, cfg.extra["workspace_root"])
            library, ops_summary = await build_library(
                adapter, author, cfg, card, rules, interface, docs=docs,
                seed_library=library,
            )
            ops_summary["extended_from"] = library_path
        else:
            # the library's own discovery summary travels with it, so a run that
            # reuses a library unchanged still reports the funnel that produced it
            saved = Path(library_path).resolve().parent.parent / "logs" / "cfgen_ops_summary.json"
            ops_summary = {"loaded_from": library_path, "verified": len(library)}
            if saved.is_file():
                try:
                    ops_summary = {**json.loads(saved.read_text(encoding="utf-8")),
                                   "loaded_from": library_path}
                except (OSError, json.JSONDecodeError):
                    pass
        print(f"[B3.ops] library of {len(library)} verified operations", flush=True)
    else:
        docs = await read_documentation(adapter, cfg.extra["workspace_root"])
        (cfg.artifacts_dir / "documentation_excerpt.txt").write_text(docs, encoding="utf-8")
        print(f"[B3.ops] read {len(docs)} characters of workspace documentation", flush=True)
        library, ops_summary = await build_library(
            adapter, author, cfg, card, rules, interface, docs=docs
        )
    if not library:
        return [], {"operations": ops_summary, "tasks": {}, "error": "no verified operations"}

    index = {op.name: op for op in library}
    catalogue = verbalise.catalogue_for(library)
    (cfg.artifacts_dir / "operation_catalogue.txt").write_text(catalogue, encoding="utf-8")

    # -- compose, cheaply and offline ----------------------------------------
    rng = random.Random(cfg.seed)
    wanted = _plan(cfg)
    built: list[graphs.TaskGraph] = []
    seen_sig: Counter = Counter()
    seen_exact: set[str] = set()
    attempts = 0
    # A level the library cannot express fails EVERY attempt, so it is abandoned
    # after a few slots rather than retried for the rest of the plan: the inner
    # search is already a retry loop, and nesting one retry budget inside another
    # turned an uncomposable level into 200 x 400 rejected graphs per slot.
    give_up = 6
    barren: dict[int, int] = {}
    for level in wanted:
        if barren.get(level, 0) >= give_up:
            continue
        made = False
        for _ in range(cfg.cfgen_compose_attempts):
            attempts += 1
            g = graphs.compose(library, level, rng, attempts=1)
            if g is None:
                continue
            g.level = level
            stamp = json.dumps(graphs.spec_of(g), sort_keys=True, default=str)
            if stamp in seen_exact:
                continue
            if seen_sig[g.signature] >= cfg.cfgen_max_per_signature:
                continue
            seen_exact.add(stamp)
            seen_sig[g.signature] += 1
            built.append(g)
            made = True
            break
        if not made:
            barren[level] = barren.get(level, 0) + 1
    unexpressible = sorted(lv for lv, n in barren.items() if n >= give_up)
    print(
        f"[B3] composed {len(built)} graphs from {attempts} attempts "
        f"({dict(Counter(g.level for g in built))}); "
        f"levels the library cannot express: {unexpressible}",
        flush=True,
    )

    funnel: Counter = Counter()
    mismatches: Counter = Counter()
    kept: list[PracticeTask] = []
    sem = asyncio.Semaphore(cfg.cfgen_concurrency)
    lock = asyncio.Lock()
    log = open(cfg.logs_dir / "cfgen_tasks.jsonl", "a", encoding="utf-8")
    sink = open(cfg.artifacts_dir / "cfgen_tasks.jsonl", "a", encoding="utf-8")

    async def one(g: graphs.TaskGraph, i: int) -> None:
        async with sem:
            try:
                task, rec = await make_task(adapter, author, cfg, g, index, catalogue, i)
            except Exception as exc:  # noqa: BLE001
                task, rec = None, {"idx": i, "stage": "error",
                                   "detail": f"{type(exc).__name__}: {exc}"[:300]}
        async with lock:
            stage = str(rec.get("stage") or "composed")
            reached = TASK_FUNNEL.index(stage) if stage in TASK_FUNNEL else -1
            for s in TASK_FUNNEL[: reached + 1]:
                funnel[s] += 1
            if stage == "error":
                funnel["error"] += 1
            if rec.get("mismatch"):
                mismatches[str(rec["mismatch"])] += 1
            log.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            if task is not None:
                kept.append(task)
                sink.write(json.dumps(asdict(task), ensure_ascii=False, default=str) + "\n")
            if len(kept) % 10 == 0 or stage == "kept":
                log.flush()
                sink.flush()
                author.spend.dump(str(Path(cfg.out_dir) / "spend_cfgen.json"))
                author.spend.dump(str(Path(cfg.out_dir) / "spend.json"))

    step = max(1, cfg.cfgen_concurrency * 4)
    for start in range(0, len(built), step):
        chunk = built[start : start + step]
        await asyncio.gather(*[one(g, start + k) for k, g in enumerate(chunk)])
        print(
            f"[B3] {start + len(chunk)}/{len(built)} graphs: kept {len(kept)} "
            f"(funnel {{{', '.join(f'{s}:{funnel[s]}' for s in TASK_FUNNEL)}}})",
            flush=True,
        )
        _dump_funnel(cfg, ops_summary, funnel, mismatches, built, kept, attempts,
                     partial=True, barren=barren)
        if author.spend.total_usd > cfg.budget_usd:
            print(f"[B3] budget ${cfg.budget_usd} reached; stopping", flush=True)
            break

    log.close()
    sink.close()
    summary = _dump_funnel(
        cfg, ops_summary, funnel, mismatches, built, kept, attempts,
        partial=False, barren=barren,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return kept, summary


def _dump_funnel(
    cfg: RunConfig,
    ops_summary: dict[str, Any],
    funnel: Counter,
    mismatches: Counter,
    built: list[graphs.TaskGraph],
    kept: list[PracticeTask],
    attempts: int,
    *,
    partial: bool,
    barren: dict[int, int] | None = None,
) -> dict[str, Any]:
    summary = {
        "operations": ops_summary,
        "compose": {
            "attempts": attempts,
            "graphs": len(built),
            "by_level": {str(k): v for k, v in sorted(Counter(g.level for g in built).items())},
            "levels_not_expressible": sorted(
                lv for lv, n in (barren or {}).items() if n >= 6
            ),
        },
        "tasks": {s: funnel[s] for s in TASK_FUNNEL},
        "errors": funnel["error"],
        "mismatches": dict(mismatches),
        "kept_by_level": {
            str(k): v
            for k, v in sorted(Counter(t.features.get("level") for t in kept).items(),
                               key=lambda kv: str(kv[0]))
        },
        "partial": partial,
    }
    (cfg.logs_dir / "cfgen_funnel.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_operations(path: str | Path) -> list[Operation]:
    """Re-read a verified library, so composition can be re-run without it."""
    out: list[Operation] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row.pop("ok", None)
        checks = [opsmod.Check(**c) for c in row.pop("checks", [])]
        op = Operation(**row)
        op.checks = checks
        out.append(op)
    return out
