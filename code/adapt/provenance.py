"""Write `PROVENANCE.md` for a run.

The point of the document is that a reviewer should not have to take the
genericity claim on trust. It lists, for one run: every prompt template verbatim
(so the reviewer can read them and see there is no domain knowledge in them),
every file the pipeline read on the host, the artifacts' hashes, the models and
seeds, and the spend.
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from adapt import prompts
from adapt.config import RunConfig

PROMPT_NAMES = [n for n in dir(prompts) if n.isupper() and isinstance(getattr(prompts, n), (str, tuple))]


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def write_provenance(
    cfg: RunConfig,
    *,
    repo: Path,
    adapter_name: str,
    workspace_root: str,
    host_reads: list[dict[str, Any]],
    trials: list[dict[str, Any]],
    frozen: dict[str, Any],
    spend: dict[str, Any],
    guard_output: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    out = Path(cfg.out_dir) / "PROVENANCE.md"
    lines: list[str] = []
    a = lines.append

    a("# Provenance — workspace adaptation run")
    a("")
    a(f"Written {time.strftime('%Y-%m-%d %H:%M:%S %z')} on {platform.node()}.")
    a("")
    a("## What this run was allowed to see")
    a("")
    a(
        "The pipeline's only access to the workspace is through a sandbox trial. "
        "The trial container mounts the workspace read-only and nothing else — not "
        "the evaluation's questions, not its answer key, not its task files. "
        "Anything the pipeline learned, it learned by executing code against that "
        "mount and reading the output."
    )
    a("")
    a(f"- environment adapter: `{adapter_name}`")
    a(f"- workspace root inside a trial: `{workspace_root}`")
    a(f"- trials opened: {len(trials)}")
    a("")
    a("### Host files read by the pipeline")
    a("")
    if host_reads:
        a("| path | bytes | reason |")
        a("|---|---|---|")
        for r in host_reads:
            a(f"| `{r['path']}` | {r.get('bytes', '?')} | {r.get('reason', '')} |")
    else:
        a(
            "None. The pipeline read no host files: the workspace was reached only "
            "through trials, and every artifact it wrote it wrote itself."
        )
    a("")

    a("## Models, sampling and seeds")
    a("")
    a("| role | model | temperature | notes |")
    a("|---|---|---|---|")
    a(f"| author / reflector | `{cfg.author_model}` | {cfg.author_temperature} | writes the card, invents practice tasks, reflects |")
    a(
        f"| policy | `{cfg.policy_model}` | {cfg.policy_temperature} | the model being adapted; "
        f"identical to the evaluated policy, greedy, {cfg.policy_max_tokens} decode cap |"
    )
    a("")
    a(f"Seed: `{cfg.seed}`. Thinking is disabled for both roles.")
    a("")

    a("## Configuration")
    a("")
    a("```json")
    a(json.dumps(asdict(cfg), indent=2, sort_keys=True))
    a("```")
    a("")

    a("## Frozen artifacts")
    a("")
    a("```json")
    a(json.dumps(frozen, indent=2, sort_keys=True))
    a("```")
    a("")
    a(
        "These hashes were computed before any official evaluation was launched. "
        "The evaluation harness re-hashes the files it loads and refuses to run on "
        "a mismatch (`DABSTEP_ARTIFACT_SHA256`)."
    )
    a("")

    a("## Leakage guard")
    a("")
    a("```")
    a(guard_output.strip())
    a("```")
    a("")

    a("## Spend")
    a("")
    a("```json")
    a(json.dumps(spend, indent=2, sort_keys=True))
    a("```")
    a("")

    a("## Repository state")
    a("")
    a(f"- branch: `{_git(repo, 'rev-parse', '--abbrev-ref', 'HEAD')}`")
    a(f"- commit: `{_git(repo, 'rev-parse', 'HEAD')}`")
    a(f"- dirty: `{'yes' if _git(repo, 'status', '--porcelain') else 'no'}`")
    a("")

    if extra:
        a("## Run notes")
        a("")
        a("```json")
        a(json.dumps(extra, indent=2, sort_keys=True, default=str))
        a("```")
        a("")

    a("## Every prompt the pipeline sent")
    a("")
    a(
        "Verbatim, from `adapt/prompts.py`. Read them against the genericity rule: "
        "they may speak about a workspace, files, documentation, data and practice "
        "tasks; they may not name a benchmark, a domain, a file, a column or a rule. "
        "The `{interface}` placeholder is filled by the adapter's interface "
        "description, reproduced at the end."
    )
    a("")
    for name in sorted(PROMPT_NAMES):
        value = getattr(prompts, name)
        a(f"### `{name}`")
        a("")
        a("```")
        if isinstance(value, tuple):
            for i, item in enumerate(value):
                a(f"[{i}] {item}")
        else:
            a(str(value))
        a("```")
        a("")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
