"""`python -m adapt.cli <stage> --out-dir ...` — the pipeline's entry point.

Stages are separately runnable and each one writes its artifacts before the next
one starts, so a run can be resumed or inspected between stages.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from adapt.config import RunConfig
from adapt.envs import make_adapter
from adapt.llm import ChatModel, Spend


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adapt", description=__doc__)
    p.add_argument(
        "stage",
        choices=["explore", "synth", "hardgen", "cfgen", "practice", "band", "provenance", "all"],
    )
    p.add_argument("--out-dir", required=True)
    # no default: naming an environment here would couple the generic CLI to one
    p.add_argument("--env", required=True, help="an adapter registered in adapt.envs.REGISTRY")
    p.add_argument("--author-model", default="qwen/qwen3.8-27b")
    p.add_argument("--policy-model", default="qwen/qwen3.5-9b")
    p.add_argument("--explore-steps", type=int, default=40)
    p.add_argument("--card-max-tokens", type=int, default=1800)
    p.add_argument("--synth-target", type=int, default=80)
    p.add_argument("--synth-holdout", type=int, default=20)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--practice-concurrency", type=int, default=8)
    p.add_argument("--budget-usd", type=float, default=40.0)
    p.add_argument("--seed", type=int, default=20260921)
    p.add_argument("--sandbox-url", default=None)
    p.add_argument(
        "--policy-backend", choices=["hosted", "local"], default="hosted",
        help="where the POLICY is served; the author/reflector stays hosted",
    )
    p.add_argument("--synth-batch", type=int, default=12)
    p.add_argument("--synth-max-batches", type=int, default=14)
    p.add_argument(
        "--synth-difficulty", choices=["mixed", "composed"], default="mixed",
        help="the SHAPE of work a question requires; never a subject matter",
    )
    p.add_argument("--holdout-rollouts", type=int, default=2)
    p.add_argument("--holdout-temperature", type=float, default=0.7)
    p.add_argument("--max-items-per-round", type=int, default=4)
    p.add_argument(
        "--practice-tasks", default="",
        help="task file for the practice split (default: this run's own)",
    )
    p.add_argument(
        "--holdout-tasks", default="",
        help="task file for the held-out split; point it at a DIFFERENT run so "
             "the held-out set is not derived from the card being improved",
    )
    # -- Stage B2: the hard-task generator --------------------------------
    p.add_argument("--hardgen-target", type=int, default=400)
    p.add_argument("--hardgen-batch", type=int, default=6)
    p.add_argument("--hardgen-max-batches", type=int, default=300)
    p.add_argument("--hardgen-concurrency", type=int, default=8)
    p.add_argument("--hardgen-workers", type=int, default=4)
    p.add_argument("--hardgen-min-support", type=int, default=20)
    p.add_argument("--hardgen-min-draws", type=int, default=4)
    p.add_argument("--hardgen-draws-per-task", type=int, default=4)
    p.add_argument("--hardgen-min-files", type=int, default=2)
    p.add_argument("--hardgen-min-chain", type=int, default=3)
    p.add_argument("--hardgen-min-answer-files", type=int, default=2)
    p.add_argument(
        "--card-file", default="",
        help="Stage A card to seed from (default: this run's own artifacts)",
    )
    p.add_argument(
        "--rule-probes", default="",
        help="Stage A rule_probes.json to seed the rule-application family from",
    )
    # -- Stage B3: the construction-first generator ------------------------
    p.add_argument("--cfgen-ops-target", type=int, default=45)
    p.add_argument("--cfgen-ops-batch", type=int, default=8)
    p.add_argument("--cfgen-ops-max-batches", type=int, default=14)
    p.add_argument("--cfgen-ops-concurrency", type=int, default=8)
    p.add_argument("--cfgen-target", type=int, default=600)
    p.add_argument(
        "--cfgen-levels", default="1,2,3,4",
        help="difficulty levels to compose; each is a specification over GRAPH "
             "properties (depth, files, documented rules, vocabulary mapping)",
    )
    p.add_argument("--cfgen-concurrency", type=int, default=12)
    p.add_argument("--cfgen-draws-per-task", type=int, default=4)
    p.add_argument("--cfgen-min-draws", type=int, default=4)
    p.add_argument("--cfgen-min-op-values", type=int, default=2)
    p.add_argument("--cfgen-ops-repair-rounds", type=int, default=3)
    p.add_argument("--cfgen-min-support", type=int, default=20)
    p.add_argument("--cfgen-compose-attempts", type=int, default=80)
    p.add_argument("--cfgen-max-per-signature", type=int, default=10)
    p.add_argument(
        "--operations", default="",
        help="a verified operation library to reuse instead of discovering one",
    )
    p.add_argument("--band-samples", type=int, default=8)
    p.add_argument("--band-temperature", type=float, default=1.0)
    p.add_argument("--band-greedy", type=int, default=0)
    p.add_argument("--band-tasks", default="")
    p.add_argument("--band-out", default="")
    return p


def config_from_args(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        out_dir=args.out_dir,
        env=args.env,
        author_model=args.author_model,
        policy_model=args.policy_model,
        explore_steps=args.explore_steps,
        card_max_tokens=args.card_max_tokens,
        synth_target=args.synth_target,
        synth_holdout=args.synth_holdout,
        rounds=args.rounds,
        practice_concurrency=args.practice_concurrency,
        budget_usd=args.budget_usd,
        seed=args.seed,
        synth_batch=args.synth_batch,
        synth_max_batches=args.synth_max_batches,
        synth_difficulty=args.synth_difficulty,
        holdout_rollouts=args.holdout_rollouts,
        holdout_temperature=args.holdout_temperature,
        max_items_per_round=args.max_items_per_round,
        practice_tasks_path=args.practice_tasks,
        holdout_tasks_path=args.holdout_tasks,
        band_samples=args.band_samples,
        band_temperature=args.band_temperature,
        band_greedy=args.band_greedy,
        policy_backend=args.policy_backend,
        hardgen_target=args.hardgen_target,
        hardgen_batch=args.hardgen_batch,
        hardgen_max_batches=args.hardgen_max_batches,
        hardgen_concurrency=args.hardgen_concurrency,
        hardgen_workers=args.hardgen_workers,
        hardgen_min_support=args.hardgen_min_support,
        hardgen_min_draws=args.hardgen_min_draws,
        hardgen_draws_per_task=args.hardgen_draws_per_task,
        hardgen_min_files=args.hardgen_min_files,
        hardgen_min_chain=args.hardgen_min_chain,
        hardgen_min_answer_files=args.hardgen_min_answer_files,
        cfgen_ops_target=args.cfgen_ops_target,
        cfgen_ops_batch=args.cfgen_ops_batch,
        cfgen_ops_max_batches=args.cfgen_ops_max_batches,
        cfgen_ops_concurrency=args.cfgen_ops_concurrency,
        cfgen_target=args.cfgen_target,
        cfgen_levels=args.cfgen_levels,
        cfgen_concurrency=args.cfgen_concurrency,
        cfgen_draws_per_task=args.cfgen_draws_per_task,
        cfgen_min_draws=args.cfgen_min_draws,
        cfgen_min_op_values=args.cfgen_min_op_values,
        cfgen_ops_repair_rounds=args.cfgen_ops_repair_rounds,
        cfgen_min_support=args.cfgen_min_support,
        cfgen_compose_attempts=args.cfgen_compose_attempts,
        cfgen_max_per_signature=args.cfgen_max_per_signature,
    )


async def _run(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    cfg.ensure_dirs()
    cfg.dump()
    spend = Spend()
    author = ChatModel(cfg.author_model, spend=spend, temperature=cfg.author_temperature, max_tokens=4000)
    policy = ChatModel(
        cfg.policy_model,
        spend=spend,
        temperature=cfg.policy_temperature,
        top_p=cfg.policy_top_p,
        max_tokens=cfg.policy_max_tokens,
        backend=cfg.policy_backend,
    )
    if cfg.policy_backend == "local":
        # A silent thinking-on policy is a different policy. Check, don't assume.
        probe = await policy.verify_thinking_off()
        print(json.dumps({"thinking_probe": probe}, indent=2), flush=True)
        if not probe["ok"]:
            raise RuntimeError(
                "local policy returned thinking markers; refusing to run "
                f"({probe['thinking_markers']}/{probe['samples']} samples)"
            )
    adapter = make_adapter(cfg.env, sandbox_url=args.sandbox_url)
    try:
        if args.stage in ("explore", "all"):
            from adapt.explore import run_stage_a

            result = await run_stage_a(adapter, author, cfg)
            print(
                json.dumps(
                    {
                        "stage": "A",
                        "card_tokens_est": result.card_tokens_est,
                        "facts": len(result.facts),
                        "supported": sum(1 for f in result.facts if f.status == "supported"),
                        "refuted": sum(1 for f in result.facts if f.status == "refuted"),
                        "explore_steps": len(result.steps),
                        "spend": spend.as_dict(),
                    },
                    indent=2,
                ),
                flush=True,
            )
        if args.stage in ("synth", "all"):
            from adapt.synth import run_stage_b

            card = (cfg.artifacts_dir / "workspace_card.md").read_text(encoding="utf-8")
            tasks = await run_stage_b(adapter, author, policy, cfg, card)
            print(
                json.dumps(
                    {"stage": "B", "verified_tasks": len(tasks), "spend": spend.as_dict()}, indent=2
                ),
                flush=True,
            )
        if args.stage == "hardgen":
            from adapt.hardgen import run_hardgen

            card_path = Path(args.card_file or (cfg.artifacts_dir / "workspace_card.md"))
            probes_path = Path(args.rule_probes or (cfg.logs_dir / "rule_probes.json"))
            # Both are Stage A outputs: written by an exploration of the
            # workspace and nothing else. The generator reads them as data.
            card = card_path.read_text(encoding="utf-8")
            rule_evidence = json.loads(probes_path.read_text(encoding="utf-8"))["evidence"]
            cfg.extra["card_file"] = str(card_path)
            cfg.extra["rule_probes_file"] = str(probes_path)
            cfg.dump()
            tasks, funnel = await run_hardgen(adapter, author, cfg, card, rule_evidence)
            print(
                json.dumps(
                    {"stage": "B2", "verified_tasks": len(tasks), "funnel": funnel,
                     "spend": spend.as_dict()},
                    indent=2,
                ),
                flush=True,
            )
        if args.stage == "cfgen":
            from adapt.cfgen import run_cfgen

            card_path = Path(args.card_file or (cfg.artifacts_dir / "workspace_card.md"))
            probes_path = Path(args.rule_probes or (cfg.logs_dir / "rule_probes.json"))
            # Both are Stage A outputs: written by an exploration of the
            # workspace and nothing else. The generator reads them as data.
            card = card_path.read_text(encoding="utf-8")
            rule_evidence = json.loads(probes_path.read_text(encoding="utf-8"))["evidence"]
            cfg.extra["card_file"] = str(card_path)
            cfg.extra["rule_probes_file"] = str(probes_path)
            cfg.dump()
            tasks, summary = await run_cfgen(
                adapter, author, cfg, card, rule_evidence,
                library_path=args.operations,
            )
            print(
                json.dumps(
                    {"stage": "B3", "tasks": len(tasks), "summary": summary,
                     "spend": spend.as_dict()},
                    indent=2,
                ),
                flush=True,
            )
        if args.stage in ("practice", "all"):
            from adapt.distill import run_stage_c

            summary = await run_stage_c(adapter, author, policy, cfg)
            print(json.dumps({"stage": "C", **summary, "spend": spend.as_dict()}, indent=2), flush=True)
        if args.stage == "band":
            from adapt.band import run_banding

            summary = await run_banding(
                adapter, policy, cfg,
                tasks_path=args.band_tasks, out_path=args.band_out,
            )
            print(json.dumps({"stage": "band", **summary, "spend": spend.as_dict()}, indent=2), flush=True)
        if args.stage in ("provenance", "all"):
            import subprocess
            import sys as _sys

            from adapt.provenance import write_provenance

            repo = Path(__file__).resolve().parents[1]
            guard = subprocess.run(
                [_sys.executable, str(repo / "scripts" / "adapt" / "check_generic_vocabulary.py")],
                capture_output=True,
                text=True,
            )
            frozen_path = cfg.artifacts_dir / "FROZEN.json"
            frozen = json.loads(frozen_path.read_text(encoding="utf-8")) if frozen_path.exists() else {}
            history_path = cfg.logs_dir / "stage_c_history.json"
            spend_path = Path(cfg.out_dir) / "spend.json"
            out = write_provenance(
                cfg,
                repo=repo,
                adapter_name=cfg.env,
                workspace_root=adapter.workspace_root,
                # The pipeline reads no host files: the workspace is reached
                # only through trials. Recorded explicitly rather than omitted.
                host_reads=[],
                trials=getattr(adapter, "trials", []),
                frozen=frozen,
                spend=json.loads(spend_path.read_text(encoding="utf-8")) if spend_path.exists() else {},
                guard_output=guard.stdout + guard.stderr,
                extra={
                    "stage_c_history": json.loads(history_path.read_text(encoding="utf-8"))
                    if history_path.exists()
                    else [],
                    "guard_exit_code": guard.returncode,
                },
            )
            print(f"[adapt] wrote {out}", flush=True)
    finally:
        # Per STAGE, not per run directory. Stages share an --out-dir, so a
        # single `spend.json` means the next stage silently erases the previous
        # one's accounting: this round lost a measured generation cost to a
        # banding run that spends nothing, and could only recover it from a
        # progress log. The combined file is still written, for continuity.
        spend.dump(str(Path(cfg.out_dir) / f"spend_{args.stage}.json"))
        spend.dump(str(Path(cfg.out_dir) / "spend.json"))
        await adapter.close()
    print(f"[adapt] total spend ${spend.total_usd:.4f}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
