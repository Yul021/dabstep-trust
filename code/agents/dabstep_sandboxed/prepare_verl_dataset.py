"""Prepare DABstep parquet/jsonl files for VERL agent-loop training + eval.

Rows come from <asset_root>/tasks/{all,dev}.jsonl (staged by
scripts/dabstep/stage_assets.py). NO ANSWERS are written into the rows: the
gold answer key lives only under <asset_root>/answer_key/ and is read
server-side by DabstepReward.

`--split dev|default|both` selects WHICH upstream split to draw tasks from:

  dev      the 10 tasks with OFFICIAL answers   -> the only fully official set
  default  the 450 leaderboard tasks            -> scored with the RECONSTRUCTED
           key (scripts/dabstep/build_answer_key.py); tasks with no key entry
           still run and still export an answer, they just score 0/unscored.
  both     dev tasks first, then the default split

`--split-mode` decides the TRAIN/VAL/TEST partition of whatever was selected:

  auto        (default) stratified when the full 450-task `default` split was
              selected with no narrowing filters, `none` otherwise -- so
              data/dabstep_full is held out and the small eval sets are not.
  stratified  force a held-out split, stratified by level (easy/hard) so both
              folds keep the population's 72/378 mix, seed --split-seed.
  none        train == test == the selected set. This is the EXPLICIT
              RL-on-test overfit probe: nothing is held out, so any accuracy
              measured on test.parquet after training on train.parquet is a
              train-on-test number and must be labelled as one.

THE OFFICIAL EVALUATION SET IS THE FULL 450. The split exists so that an
RL-on-test probe is a deliberate choice rather than the silent default; it is
NOT how DABstep is reported. Our RL does not train on official DABstep tasks at
all -- training data comes from synthetic tasks -- so in normal use the 450 are
evaluation-only and the partition simply never matters.

NO ANSWERS are written into the rows in any mode (`reward_model.ground_truth`
is always ""). `extra_info.scorable` records whether the task has a usable gold
in the key: the 25 `{card_scheme}:{fee}` tasks stay in the task set with
`scorable=false` and never enter a denominator (see build_answer_key.py).

    python -m agents.dabstep_sandboxed.prepare_verl_dataset \
        --asset-root $HOME/work/benchmarks/dabstep \
        --output-dir data/dabstep_full --split default --limit 0
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from agents.bench_common.exclusions import load_excluded_ids
from agents.dabstep_sandboxed.prompts import build_task_prompt
from agents.dataset_splits import add_split_args, resolve_splits

DEFAULT_ASSET_ROOT = os.path.expanduser("~/work/benchmarks/dabstep")
DEFAULT_SANDBOX_URL = "http://127.0.0.1:8090"
DATA_SOURCE = "dabstep"
# Fixed so the partition is reproducible from the summary alone.
DEFAULT_SPLIT_SEED = 20260921
DEFAULT_VAL_FRACTION = 0.10
DEFAULT_TEST_FRACTION = 0.20


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _select_tasks(asset_root: Path, split: str) -> list[dict[str, Any]]:
    dev = _read_jsonl(asset_root / "tasks" / "dev.jsonl")
    allt = _read_jsonl(asset_root / "tasks" / "all.jsonl")
    if split == "dev":
        chosen = dev
    elif split == "default":
        chosen = allt
    else:
        seen, chosen = set(), []
        for row in dev + allt:
            tid = str(row["task_id"])
            if tid not in seen:
                seen.add(tid)
                chosen.append(row)
    out = []
    for row in chosen:
        out.append({
            "task_id": str(row["task_id"]),
            "question": str(row.get("question", "")),
            "guidelines": str(row.get("guidelines", "")),
            "level": str(row.get("level", "")),
        })
    return out


def _row(task: dict[str, Any], index: int, split_name: str, args: argparse.Namespace,
         scorable: bool = True) -> dict[str, Any]:
    # The loop renders the upstream chat task prompt itself (it must be
    # byte-identical); `prompt` here is only what VERL uses for prompt-length
    # filtering and what a human sees in the parquet.
    rendered = build_task_prompt(task["question"], task["guidelines"])
    return {
        "level": task["level"],
        "type": "dabstep",
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": rendered}],
        "ability": DATA_SOURCE,
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": {
            "split": split_name,
            "index": index,
            "task_id": task["task_id"],
            "question": task["question"],
            "guidelines": task["guidelines"],
            "level": task["level"],
            "prompt": rendered,
            # False = deliberately excluded from the scored key (unrecoverable
            # gold). The task still runs and still exports an answer; the eval
            # summary must keep it out of every denominator.
            "scorable": bool(scorable),
            "sandbox_url": args.sandbox_url,
            "need_tools_kwargs": False,
        },
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    path.with_suffix(".jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--output-dir", default="data/dabstep_smoke")
    parser.add_argument("--sandbox-url", default=DEFAULT_SANDBOX_URL)
    parser.add_argument("--split", choices=["dev", "default", "both"], default="default",
                        help="WHICH upstream split to draw tasks from (not the train/test partition)")
    parser.add_argument("--split-mode", choices=["auto", "stratified", "none"], default="auto",
                        help="train/val/test partition of the selected tasks. auto = stratified for "
                             "the full 450-task default split, none otherwise. none = the explicit "
                             "RL-on-test overfit probe (train == test).")
    parser.add_argument("--limit", type=int, default=0, help="tasks to keep (0 = all)")
    parser.add_argument("--task-ids", nargs="*", default=None, help="keep only these task ids")
    parser.add_argument("--level", choices=["easy", "hard"], default=None)
    parser.add_argument(
        "--require-answer-key",
        action="store_true",
        help="keep only tasks that have a gold entry (official dev or reconstructed). "
             "OFF by default: every task is kept and unscorable ones report scored=0.",
    )
    parser.add_argument(
        "--apply-exclusions",
        action="store_true",
        help="apply the curated configs/bench_exclusions/dabstep.json list. OFF by default.",
    )
    add_split_args(parser)
    args = parser.parse_args()

    asset_root = Path(args.asset_root).resolve()
    tasks = _select_tasks(asset_root, args.split)
    if args.level:
        tasks = [t for t in tasks if t["level"] == args.level]
    if args.task_ids:
        wanted = {str(t) for t in args.task_ids}
        tasks = [t for t in tasks if t["task_id"] in wanted]
    if args.apply_exclusions:
        bad = load_excluded_ids(DATA_SOURCE)
        before = len(tasks)
        tasks = [t for t in tasks if t["task_id"] not in bad]
        if before != len(tasks):
            print(f"[prep] --apply-exclusions dropped {before - len(tasks)} tasks")
    # SCORABLE = a usable gold exists. An entry with `scorable: false` (or a
    # null answer) is present in the key ON PURPOSE to record that the gold is
    # unrecoverable; it must not count as coverage.
    key_ids: set[str] = set()
    for name in ("reconstructed.json", "dev.json"):
        path = asset_root / "answer_key" / name
        if not path.is_file():
            continue
        for task_id, entry in json.loads(path.read_text(encoding="utf-8")).items():
            usable = not (isinstance(entry, dict)
                          and (entry.get("scorable") is False or entry.get("answer") is None))
            if usable:
                key_ids.add(str(task_id))
            else:
                key_ids.discard(str(task_id))
    if args.require_answer_key:
        before = len(tasks)
        tasks = [t for t in tasks if t["task_id"] in key_ids]
        print(f"[prep] --require-answer-key dropped {before - len(tasks)} tasks without gold")
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise ValueError(f"No DABstep tasks selected under {asset_root}")

    # ---- train/val/test partition -----------------------------------------
    explicit_flags = any(getattr(args, f) is not None for f in
                         ("train_ids", "val_ids", "test_ids", "val_fraction",
                          "test_fraction", "split_seed"))
    narrowed = bool(args.limit or args.task_ids or args.level
                    or args.require_answer_key or args.apply_exclusions)
    mode = args.split_mode
    if mode == "auto":
        if explicit_flags:
            mode = "explicit"
        elif args.split == "default" and not narrowed:
            # the full 450: hold out by default so an RL-on-test number can
            # only be produced deliberately
            mode = "stratified"
        else:
            mode = "none"
    if mode == "stratified":
        if args.val_fraction is None:
            args.val_fraction = DEFAULT_VAL_FRACTION
        if args.test_fraction is None:
            args.test_fraction = DEFAULT_TEST_FRACTION
        if args.split_seed is None:
            args.split_seed = DEFAULT_SPLIT_SEED
    elif mode == "none":
        for flag in ("train_ids", "val_ids", "test_ids", "val_fraction",
                     "test_fraction", "split_seed"):
            setattr(args, flag, None)

    strata = {t["task_id"]: t["level"] for t in tasks} if mode == "stratified" else None
    split = resolve_splits([t["task_id"] for t in tasks], args, strata=strata)
    if split.mode == "none":
        print("[prep] WARNING: split mode 'none' -- train == test == the selected set. "
              "This is the RL-on-test OVERFIT PROBE; any accuracy measured on test.parquet "
              "after training on train.parquet is a train-on-test number.")
    by_id = {t["task_id"]: t for t in tasks}
    out = Path(args.output_dir)

    def rows_for(ids: list[str], split_name: str) -> list[dict[str, Any]]:
        return [_row(by_id[tid], i, split_name, args, scorable=tid in key_ids)
                for i, tid in enumerate(ids)]

    _write(out / "train.parquet", rows_for(split.train_ids, "train"))
    _write(out / "test.parquet", rows_for(split.test_ids, "test"))
    if split.has_val:
        _write(out / "val.parquet", rows_for(split.val_ids, "val"))

    scorable = sum(1 for t in tasks if t["task_id"] in key_ids)
    summary = {
        "total": len(tasks),
        "upstream_split": args.split,
        "split_mode_requested": args.split_mode,
        "scorable": scorable,
        "unscorable": len(tasks) - scorable,
        "unscorable_task_ids": sorted(t["task_id"] for t in tasks if t["task_id"] not in key_ids),
        "with_gold_answer": scorable,
        "without_gold_answer": len(tasks) - scorable,
        "levels": {
            lvl: sum(1 for t in tasks if t["level"] == lvl) for lvl in ("easy", "hard")
        },
        "levels_by_fold": {
            fold: {lvl: sum(1 for tid in ids if by_id[tid]["level"] == lvl)
                   for lvl in ("easy", "hard")}
            for fold, ids in (("train", split.train_ids), ("val", split.val_ids),
                              ("test", split.test_ids)) if ids
        },
        "official_evaluation_set": "the FULL 450-task `default` split; this partition exists "
                                   "only so an RL-on-test probe is deliberate. Our RL trains on "
                                   "synthetic tasks, not on these.",
        "train": str(out / "train.parquet"),
        "test": str(out / "test.parquet"),
        "data_source": DATA_SOURCE,
        "split": split.summary(),
        "note": "Rows carry NO answers. Default-split tasks are scored against a "
                "RECONSTRUCTED key; official numbers need a leaderboard submission "
                "(scripts/dabstep/export_answers.py).",
    }
    if split.has_val:
        summary["val"] = str(out / "val.parquet")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(split.train_ids)} train / {len(split.test_ids)} test"
          f"{f' / {len(split.val_ids)} val' if split.has_val else ''} DABstep tasks to {out}")
    print(json.dumps({k: v for k, v in summary.items() if k != "split"}, indent=1))


if __name__ == "__main__":
    main()
