#!/usr/bin/env bash
# REAL DABstep GRPO training run — the per-bench env overlay that
# scripts/baselines/launch_rl.sh execs for BENCH=dabstep.
#
# Thin env overlay on scripts/launch_bench_grpo_smoke.sh (same image, preflight,
# container plumbing) with real training values, mirroring
# run_ade_bench_grpo.sh / run_data_eng_bench_grpo.sh. Every export
# below is itself overridable from the caller's environment.
#
# ---------------------------------------------------------------------------
# WHICH FILES
#
#   TRAIN  data/dabstep_full/train.jsonl       315 held-out-split tasks
#   TEST   data/dabstep_full/test.jsonl         90 tasks — IN-TRAINING validation
#   FINAL  data/dabstep_full/official450.jsonl  450 tasks (train+val+test) — the
#                                               number you report, run separately
#
# `test.jsonl` is the in-training validation set ON PURPOSE: TEST_FREQ fires it
# every few steps and 450 tasks x N rollouts is an hour of sandbox time we do
# not want in the inner loop. The OFFICIAL evaluation set is the full 450 —
# point TEST_FILE at official450.jsonl for a final number, or run the API eval
# driver against it (scripts/run_bench_eval_api.sh). The splits are disjoint
# (315/45/90, stratified by level, seed 20260921); see
# agents/dabstep_sandboxed/prepare_verl_dataset.py and data/dabstep_full/summary.json.
#
# verl reads .jsonl directly (verl/utils/dataset/rl_dataset.py:174-176), so no
# parquet is required; `prepare_verl_dataset.py` writes both.
#
# ---------------------------------------------------------------------------
# RESPONSE BUDGET — the reason this overlay exists (audit B1/F6)
#
# Re-tokenized from the real 30-task trajectories WITH the 8000-char observation
# cap, over upstream's 10-step eval cap:
#     mean 12,663 | p95 25,206 | max 29,532 tokens
#     21/30 exceed 8192 | 8/30 exceed 16384 | 0/30 exceed 32768
# Training runs 20 steps (DABSTEP_TRAIN_MAX_STEPS), worst case ~104k, so 65536
# is a well-covered default, NOT a proof. Episodes that do overflow report
# `dabstep/context_full=1` and `dabstep/fallback_skipped=1`.
#
# ---------------------------------------------------------------------------
# SERVER-SIDE configuration (DABSTEP_ASSET_ROOT, DABSTEP_ASSET_ROOT_HOST,
# DABSTEP_TRIAL_IMAGE, DABSTEP_MAX_LIVE_TRIALS, DABSTEP_TRIAL_MEM_LIMIT, ...) is
# read by the sandbox WORKER, not by the trainer: set it in the stack's compose
# env (docker/sandbox-bench/docker-compose.yml), not here. See
# docs/PARALLEL_EXPERIMENTS.md. DABSTEP_ASSET_ROOT_HOST is exported below
# anyway because the OFFLINE tooling in this repo reads it
# (scripts/dabstep/*.py, agents/dabstep_sandboxed/prepare_verl_dataset.py);
# exporting it does not configure the sandbox.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DABSTEP_DATA_DIR=${DABSTEP_DATA_DIR:-${SCRIPT_DIR}/data/dabstep_full}

export BENCH_NAME=dabstep
export TRAIN_FILE=${TRAIN_FILE:-${DABSTEP_DATA_DIR}/train.jsonl}
export TEST_FILE=${TEST_FILE:-${DABSTEP_DATA_DIR}/test.jsonl}
export GPUS=${GPUS:-0,1,2,3,4,5,6,7}

export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-100}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
export ROLLOUT_N=${ROLLOUT_N:-8}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-4}
# The whole upstream chat prompt is ~2.5k tokens; 8192 is generous headroom.
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-65536}
export ROLLOUT_MAX_MODEL_LEN=${ROLLOUT_MAX_MODEL_LEN:-73728}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-73728}
export AGENT_LOOP_WORKERS=${AGENT_LOOP_WORKERS:-32}
# Every rollout holds one trial container for its whole episode. Cap in-flight
# rollouts at the full batch (16 x 8 = 128) and keep that under the stack's
# DABSTEP_MAX_LIVE_TRIALS (256); measured steady state is ~182 MiB per trial.
export AGENT_MAX_CONCURRENT_ROLLOUTS=${AGENT_MAX_CONCURRENT_ROLLOUTS:-128}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-32}
export VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-True}
export TEST_FREQ=${TEST_FREQ:-10}
export SAVE_FREQ=${SAVE_FREQ:-10}

# --- agent-side knobs: the loop's own code defaults -------------------------
# (agents/dabstep_sandboxed/agent.py:105,106,123,124,133,138,141,144,145,146)
export DABSTEP_EVAL_MAX_STEPS=${DABSTEP_EVAL_MAX_STEPS:-10}   # upstream's cap: do not change
export DABSTEP_TRAIN_MAX_STEPS=${DABSTEP_TRAIN_MAX_STEPS:-20}
export DABSTEP_MAX_TOKENS=${DABSTEP_MAX_TOKENS:-3000}
export DABSTEP_TRAIN_MAX_OBS_CHARS=${DABSTEP_TRAIN_MAX_OBS_CHARS:-8000}
export DABSTEP_TRAIN_FINAL_ANSWER_FALLBACK=${DABSTEP_TRAIN_FINAL_ANSWER_FALLBACK:-1}
# OFF by default, like every other bench: the pure strict binary reward is the
# baseline. The train reward is ALWAYS the strict one (reward_dabstep.py);
# shaping is only the turn/context ramp on top.
export DABSTEP_SHAPING_ENABLED=${DABSTEP_SHAPING_ENABLED:-false}
export DABSTEP_REPL_UNAVAILABLE_FATAL_AFTER=${DABSTEP_REPL_UNAVAILABLE_FATAL_AFTER:-2}

# Offline tooling only (see the header): NOT the sandbox's configuration.
export DABSTEP_ASSET_ROOT_HOST=${DABSTEP_ASSET_ROOT_HOST:-$HOME/work/benchmarks/dabstep}

# Per-rollout trajectory traces land under VERL_OUTPUT_DIR (the smoke launcher
# derives the default); naming it here keeps the dabstep trace separate when a
# caller overrides BENCH_TRAJECTORY_TRACE_PATH for another bench.
export DABSTEP_TRAJECTORY_TRACE_PATH=${DABSTEP_TRAJECTORY_TRACE_PATH:-${BENCH_TRAJECTORY_TRACE_PATH:-}}
[ -n "${DABSTEP_TRAJECTORY_TRACE_PATH}" ] || unset DABSTEP_TRAJECTORY_TRACE_PATH

# Same-machine fast path: when THIS experiment's sandbox stack exposes a unix
# socket and the caller did not point at a specific manager, talk over the UDS.
# EXP_ID-derived (exp_env.sh), never a hardcoded socket.
DEFAULT_UDS=${SANDBOX_UDS_SOCK:-/run/sandbox-${EXP_ID:-default}/sandbox.sock}
if [ -z "${SANDBOX_MANAGER_URL:-}" ] && [ -S "${DEFAULT_UDS}" ]; then
  export SANDBOX_MANAGER_URL="unix://${DEFAULT_UDS}"
fi

exec bash "${SCRIPT_DIR}/scripts/launch_bench_grpo_smoke.sh" "$@"
