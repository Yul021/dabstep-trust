"""Run configuration for the workspace-adaptation pipeline."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RunConfig:
    """Everything a run is parameterised by. Serialised into PROVENANCE.md."""

    #: where artifacts and logs go
    out_dir: str

    #: which `adapt.envs` adapter to use. Deliberately has NO default: the
    #: generic layers must not know that any particular environment exists
    #: (`scripts/adapt/check_generic_vocabulary.py` enforces this).
    env: str

    #: the model that writes cards, invents practice tasks and reflects
    author_model: str = "qwen/qwen3.8-27b"
    #: the model that is being adapted; identical to the evaluated policy
    policy_model: str = "qwen/qwen3.5-9b"

    author_temperature: float = 0.7
    #: the policy is evaluated greedily, so it practises greedily
    policy_temperature: float = 0.0
    #: where the POLICY is served: "hosted" or "local". Never mixed inside
    #: one comparison. The author/reflector always stays hosted.
    policy_backend: str = "hosted"
    policy_top_p: float = 1.0
    #: the evaluation's per-call decode cap; practice must match it
    policy_max_tokens: int = 3000

    seed: int = 20260921

    # -- Stage A ----------------------------------------------------------
    explore_steps: int = 40
    card_max_tokens: int = 1800

    # -- Stage B ----------------------------------------------------------
    synth_target: int = 80
    synth_batch: int = 12
    synth_holdout: int = 20
    synth_max_batches: int = 14
    #: a task survives only if the reference code is deterministic across this
    #: many fresh trials AND an independent derivation agrees
    determinism_repeats: int = 2
    solve_ref_steps: int = 12

    #: which difficulty profile the author writes to ("mixed" or "composed")
    synth_difficulty: str = "mixed"

    # -- Stage C ----------------------------------------------------------
    rounds: int = 3
    practice_concurrency: int = 8
    reflect_failures: int = 14
    #: rollouts per held-out task when judging a candidate. One is not a
    #: measurement: two byte-identical official runs disagreed on ~9 % of tasks.
    holdout_rollouts: int = 2
    #: >0 samples the held-out rollouts, so k rollouts are not k copies
    holdout_temperature: float = 0.7
    #: at most this many proposals are evaluated per round (each costs k*N rollouts)
    max_items_per_round: int = 4
    #: explicit task-file paths, so the practice and held-out splits can come
    #: from DIFFERENT pipeline runs (the held-out set must not be card-derived)
    practice_tasks_path: str = ""
    holdout_tasks_path: str = ""

    # -- Stage B2: the hard-task generator ---------------------------------
    #: how many verified hard-family tasks to aim for
    hardgen_target: int = 400
    #: templates asked for per author call (each one is long, so the batch is small)
    hardgen_batch: int = 6
    hardgen_max_batches: int = 300
    hardgen_concurrency: int = 8
    #: propose-and-verify loops running at once; a batch is mostly waiting
    hardgen_workers: int = 4
    #: a condition selecting fewer records than this has a degenerate answer.
    #: §18.1's first constraint; the suggested value in the design doc is 20.
    hardgen_min_support: int = 20
    #: distinct parameter draws the support code must yield before a template is
    #: usable at all: without spares there is nothing to perturb against
    hardgen_min_draws: int = 4
    #: draws actually executed per task — one chosen, the rest as perturbations
    hardgen_draws_per_task: int = 4
    #: enforced by `ast` over the reference code, never by the author's claim
    hardgen_min_files: int = 2
    hardgen_min_chain: int = 3
    #: files the ANSWER must transitively depend on. Distinct from
    #: `hardgen_min_files`, which counts files the program merely NAMES: a task
    #: read a second file only to report a support count and computed its answer
    #: entirely out of the first.
    hardgen_min_answer_files: int = 2

    # -- Stage B3: the construction-first generator ------------------------
    #: how many VERIFIED atomic operations to aim for. Small and high-precision
    #: beats large: a wrong operation is worse than a missing one, because every
    #: task composed from it is confidently wrong.
    cfgen_ops_target: int = 45
    cfgen_ops_batch: int = 8
    cfgen_ops_max_batches: int = 14
    cfgen_ops_concurrency: int = 8
    #: how many task graphs to attempt, spread over the difficulty levels
    cfgen_target: int = 600
    #: which difficulty levels to compose, as graph-property specifications
    #: (`adapt.graphs.LEVELS`). Never an adjective.
    cfgen_levels: str = "1,2,3,4"
    cfgen_concurrency: int = 12
    #: distinct parameter draws executed per task: one is the task, the rest are
    #: the perturbations the non-degeneracy checks compare it against
    cfgen_draws_per_task: int = 4
    #: distinct values an operation's support code must yield before the
    #: operation is usable at all — without spares there is nothing to perturb
    cfgen_min_draws: int = 4
    #: distinct values ONE operation's parameter support must yield. Lower than
    #: the per-task figure on purpose: a condition over a two-valued field is a
    #: perfectly good operation, and the first round refused three of them for
    #: having exactly the number of values the workspace has.
    cfgen_min_op_values: int = 2
    #: one round of repair, with the EXECUTED failure handed back to the author
    cfgen_ops_repair_rounds: int = 3
    cfgen_min_support: int = 20
    #: randomised composition is free (no model, no trial), so it retries
    cfgen_compose_attempts: int = 80
    #: at most this many graphs may share one structural signature
    cfgen_max_per_signature: int = 10

    # -- difficulty banding (RL task set) ----------------------------------
    band_samples: int = 8
    band_temperature: float = 1.0
    #: greedy samples taken before the temperature ones. A gate's band
    #: must be measured the way the gate samples; an RL set's must not.
    band_greedy: int = 0

    #: total spend ceiling; the pipeline aborts a stage that would exceed it
    budget_usd: float = 40.0

    notes: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def artifacts_dir(self) -> Path:
        return Path(self.out_dir) / "artifacts"

    @property
    def logs_dir(self) -> Path:
        return Path(self.out_dir) / "logs"

    def ensure_dirs(self) -> None:
        for d in (Path(self.out_dir), self.artifacts_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def dump(self) -> None:
        (Path(self.out_dir) / "run_config.json").write_text(
            json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> "RunConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
