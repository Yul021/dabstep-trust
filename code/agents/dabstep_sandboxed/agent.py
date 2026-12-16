"""DABstep agent loop: a 1:1 port of the upstream baseline's CHAT-model branch.

Upstream = adyen/DABstep-space @ d4431c2 (`baseline/run.py`), which for a
non-reasoning model builds

    CodeAgent(system_prompt=CODE_SYSTEM_PROMPT, tools=[],
              model=LiteLLMModelWithBackOff(max_tokens=3000),
              additional_authorized_imports=["numpy","pandas","json","csv",
                                             "glob","markdown","os"],
              max_steps=10, verbosity_level=3)
    agent.python_executor.static_tools.update({"open": read_only_open})
    answer = agent.run(chat_llm_task_prompt.format(ctx_path="data/context",
                                                   question=..., guidelines=...))

and scores `str(answer)` with `dabstep_benchmark.evaluation.scorer.question_scorer`.

Everything the model sees comes from code, not prose:

  * system prompt  = third_party/dabstep/chat_system_prompt.txt, rendered once
                     from the real smolagents 1.3.0 CodeAgent (zero tools, the
                     final_answer description, the authorized-imports list).
  * task prompt    = third_party/dabstep/chat_task_prompt.txt formatted with
                     ctx_path/question/guidelines; wrapped as "New task:\\n…".
  * messages       = smolagents `write_inner_memory_from_logs` then
                     `get_clean_message_list` (both VERBATIM upstream source in
                     third_party/dabstep/smolagents_1_3_0_extract.py), i.e. the
                     exact list LiteLLMModel hands to the provider, including
                     the "\\n=======\\n" merge of consecutive same-role turns.
  * parsing        = `parse_code_blobs` + `fix_final_answer_code`, verbatim; the
                     parse-failure text is upstream's, and — like upstream — a
                     parse failure produces NO feedback message in memory (see
                     `write_inner_memory_from_logs`: the error branch for
                     `tool_calls is None` builds a message and never appends it).
  * execution      = the REAL smolagents 1.3.0 `LocalPythonInterpreter`, one
                     persistent instance per trial, inside the trial container
                     (docker/sandbox-bench/dabstep/repl_server.py). Observation
                     and error strings are produced there by the upstream
                     `CodeAgent.step` code.
  * step accounting= `direct_run`: 10 steps max (run.py --max-steps default);
                     a step that returns a non-None value from `final_answer`
                     ends the run; at the cap upstream makes one extra
                     `provide_final_answer` call (different system message, the
                     memory minus its system turn, one user request).
  * decoding       = max_tokens 3000, stop ["<end_code>", "Observation:"].
                     Upstream sets NO temperature (LiteLLM/provider default);
                     our eval driver supplies temperature/top_p.

Two modes share this file (the Spider2 pattern):

  eval  (`context.api_eval_mode` / `is_train=False`): bit-exact. The message
        list is rebuilt from memory before every call and handed to the driver
        through `tokenize_chat` + `create_completion`, so teacher forcing and
        the API path see exactly upstream's request.
  train (verl): the SAMPLED response must stay in context verbatim for
        on-policy GRPO, so the growing chat keeps the raw assistant text and
        drops upstream's `.strip()` and its extra assistant turn echoing the
        tool call; the observation turn is unchanged. Step cap, shaping and the
        max-step fallback are env-tunable (DABSTEP_TRAIN_*). Everything else —
        prompts, executor, observations, scoring — is identical to eval.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
from pathlib import Path
from typing import Any

from agents.bench_common.infra import (
    is_capacity_terminate_reason,
    is_infra_fault,
    terminate_reason_for,
)
from agents.bench_common.penalties import combined_penalty, remaining_response_tokens
from agents.bench_common.trace import write_trajectory_trace
from agents.core.agent import Agent
from agents.data_agent_bench_sandboxed.sandbox_client import (
    SandboxClient,
    SandboxSession,
    SandboxTrial,
)
from agents.dabstep_sandboxed.prompts import (
    CHAT_SYSTEM_PROMPT,
    CHAT_TASK_PROMPT,
    CTX_PATH,
    build_task_prompt,
)
from agents.dabstep_sandboxed.upstream_vendor import load_upstream
from agents.bench_common.sandbox_url import resolve_sandbox_url

_UP = load_upstream()
_SA = _UP.smolagents
ActionStep = _SA.ActionStep
SystemPromptStep = _SA.SystemPromptStep
TaskStep = _SA.TaskStep
ToolCall = _SA.ToolCall
get_clean_message_list = _SA.get_clean_message_list
tool_role_conversions = _SA.tool_role_conversions
parse_code_blobs = _SA.parse_code_blobs
fix_final_answer_code = _SA.fix_final_answer_code

DABSTEP_PROFILE = "dabstep"

# ---------------------------------------------------------------------------
# Workspace-adaptation hooks (additive, default OFF).
#
# Two optional artifacts produced by the `adapt/` pipeline from the workspace
# alone (see docs/WORKSPACE_ADAPTATION_V0.md):
#
#   DABSTEP_WORKSPACE_CARD_FILE  a text note appended to the task message under
#                                a neutral header.
#   DABSTEP_SKILLS_FILE          a python source file whose functions are exec'd
#                                into the trial interpreter before step 0 and
#                                whose signatures are listed in the task message.
#   DABSTEP_ARTIFACT_SHA256      optional "card=<hex>,skills=<hex>" assertion;
#                                a mismatch raises, so an evaluation cannot
#                                silently run a different artifact than the one
#                                that was frozen.
#
# With neither variable set, every byte the model sees is unchanged and no extra
# action is executed -- `scripts/dabstep/verify_prompt_parity.py` is the gate.
# The variables are read per call, never at import, so two loops in one process
# can differ (the M9 rationale in this module's docstring).

#: Neutral header. Says where the notes came from and nothing about what is in
#: them. Mirrored in `adapt/artifacts.py::CARD_HEADER`; tests/adapt asserts they
#: are the same string.
ADAPT_CARD_HEADER = "Notes prepared earlier from exploring this workspace:"
#: How the card is PRESENTED. The default puts the whole card in the task
#: message, which is v0/v0.1 behaviour byte for byte; the other modes
#: (`adapt/cardmode.py`) make some or all of it consultable on demand instead,
#: because an always-on note is read whether or not the question needs it.
ADAPT_CARD_MODE_DEFAULT = "prompt"
#: A skills artifact ships its own self-tests and runs them at LOAD time, in
#: this episode's fresh trial, before the policy takes a step. A skill that
#: passed during distillation but fails against the live workspace must not be
#: silently offered to the policy, so a failed load aborts the episode loudly
#: rather than degrading it into a worse baseline.
ADAPT_SKILLS_SELFTEST_OK = "ADAPT_SKILLS_SELFTEST_OK"
ADAPT_SKILLS_SELFTEST_RUNNER = "_adapt_run_selftests"

ADAPT_SKILLS_HEADER = (
    "The following helper functions have already been defined in the python "
    "interpreter for this session. You can call them directly; you do not need "
    "to define them."
)


def _adapt_describe_functions(source: str) -> list[str]:
    """`name(args) - first docstring line` for each public top-level function."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        args = [a.arg for a in node.args.args]
        n_def = len(node.args.defaults)
        if n_def:
            args = args[: len(args) - n_def] + [f"{a}=..." for a in args[len(args) - n_def :]]
        doc = (ast.get_docstring(node) or "").strip().splitlines()
        line = f"{node.name}({', '.join(args)})"
        if doc:
            line += f" - {doc[0]}"
        out.append(line)
    return out


def _adaptation_artifacts(agent_options: dict) -> dict[str, Any]:
    """Resolve the (optional) card and skills artifacts for this episode."""
    import hashlib

    def _opt(key: str, env: str) -> str:
        value = agent_options.get(key)
        if value is None:
            value = os.getenv(env, "")
        return str(value or "").strip()

    card_path = _opt("workspace_card_file", "DABSTEP_WORKSPACE_CARD_FILE")
    skills_path = _opt("skills_file", "DABSTEP_SKILLS_FILE")
    card_mode = _opt("card_mode", "DABSTEP_CARD_MODE") or ADAPT_CARD_MODE_DEFAULT
    out: dict[str, Any] = {
        "card": "", "skills_source": "", "skills_listing": "",
        "card_sha256": "", "skills_sha256": "", "n_skills": 0.0, "card_tokens": 0.0,
        "card_mode": card_mode, "card_block": "", "card_preload": "",
    }
    if card_path:
        # Hash the FILE BYTES, so a reviewer's `sha256sum` reproduces the value
        # recorded in FROZEN.json; strip only for what the model is shown.
        raw = Path(card_path).read_bytes()
        out["card"] = raw.decode("utf-8").strip()
        out["card_sha256"] = hashlib.sha256(raw).hexdigest()
        # HOW the card is presented is a separate artifact from WHAT it says,
        # and the rendering lives in exactly one place so practice and
        # evaluation cannot drift (`adapt/cardmode.py`). The import is lazy and
        # is NOT attempted for the default presentation, so a tree without the
        # pipeline still runs the v0.1 arm — and a non-default mode that cannot
        # be rendered fails loudly rather than silently falling back.
        if card_mode == ADAPT_CARD_MODE_DEFAULT:
            out["card_block"] = ADAPT_CARD_HEADER + "\n" + out["card"]
        else:
            from adapt import cardmode as _cardmode  # noqa: PLC0415

            out["card_block"] = _cardmode.render_block(out["card"], card_mode)
            out["card_preload"] = _cardmode.render_preload(out["card"], card_mode)
        # tokenizer-free estimate of what the model is actually SHOWN, which is
        # the quantity a presentation mode is trying to move.
        out["card_tokens"] = float(max(1, round(len(out["card_block"]) / 3.6)))
    if skills_path:
        raw = Path(skills_path).read_bytes()
        source = raw.decode("utf-8")
        names = _adapt_describe_functions(source)
        out["skills_source"] = source
        out["skills_sha256"] = hashlib.sha256(raw).hexdigest()
        out["n_skills"] = float(len(names))
        if names:
            out["skills_listing"] = ADAPT_SKILLS_HEADER + "\n" + "\n".join(f"- {n}" for n in names)
    expected = _opt("artifact_sha256", "DABSTEP_ARTIFACT_SHA256")
    if expected:
        want = dict(
            part.split("=", 1) for part in expected.split(",") if "=" in part
        )
        for key, got in (("card", out["card_sha256"]), ("skills", out["skills_sha256"])):
            if key in want and want[key].strip() != got:
                raise RuntimeError(
                    f"dabstep adaptation artifact {key} sha256 mismatch: "
                    f"expected {want[key].strip()}, loaded {got or '<none>'}"
                )
    return out


def _adapt_compose_task_prompt(task_prompt: str, artifacts: dict[str, Any]) -> str:
    """Append the artifacts to the task message. Order is fixed and tested."""
    parts = [task_prompt.rstrip()]
    if artifacts.get("card_block"):
        parts.append(str(artifacts["card_block"]))
    if artifacts.get("skills_listing"):
        parts.append(str(artifacts["skills_listing"]))
    return "\n\n".join(parts)

# M9: resolved PER CALL, not frozen at import. A rollout worker imports every
# agent module once and then serves whatever samples it is given; with the
# value baked in at import, two benchmarks in one process could not be pointed
# at two different sandbox stacks, and an env change after import was silently
# ignored. Precedence and defaults are unchanged.
def _default_sandbox_url() -> str:
    return (
        os.getenv("DABSTEP_SANDBOX_URL")
    or os.getenv("SANDBOX_MANAGER_URL")
    or "http://127.0.0.1:8090"
)

# ---- upstream constants (CTX_PATH / the prompts live in prompts.py) ---------
EVAL_MAX_STEPS = int(os.getenv("DABSTEP_EVAL_MAX_STEPS") or os.getenv("DABSTEP_MAX_STEPS") or "10")
EVAL_MAX_TOKENS = int(os.getenv("DABSTEP_MAX_TOKENS", "3000"))
STOP_SEQUENCES = ["<end_code>", "Observation:"]
# agents.py::MultiStepAgent.provide_final_answer, verbatim strings.
FINAL_ANSWER_SYSTEM = (
    "An agent tried to answer a user query but it got stuck and failed to do so. "
    "You are tasked with providing an answer instead. Here is the agent's memory:"
)
FINAL_ANSWER_USER = "Based on the above, please provide an answer to the following user request:\n{task}"
# agents.py: the error feedback appended for an EXECUTION error.
RETRY_SUFFIX = (
    "\nNow let's retry: take care not to repeat previous errors! "
    "If you have retried several times, try a completely different approach.\n"
)
PARSE_ERROR_TEMPLATE = "Error in code parsing:\n{err}\nMake sure to provide correct code blobs."
GENERATION_ERROR_TEMPLATE = "Error in generating model output:\n{err}"

# ---- train-only knobs (documented defaults; eval never reads these) ---------
TRAIN_MAX_STEPS = int(os.getenv("DABSTEP_TRAIN_MAX_STEPS", "20"))
TRAIN_MAX_TOKENS = int(os.getenv("DABSTEP_TRAIN_MAX_TOKENS", str(EVAL_MAX_TOKENS)))
# TRAIN ONLY. Upstream truncates an observation at 20,000 chars (`truncate_content`
# inside the trial) and never truncates again; that is what EVAL sees, always.
# In training the whole episode has to fit in MAX_RESPONSE_LENGTH, and measured
# on a real 30-task run the per-episode assistant+observation total is p95 47.5k
# tokens with single observations up to 20,240 -- so with the smoke launcher's
# 8,192-token budget 26/30 episodes died at ~3 steps with reward 0 and no signal.
# The documented fix is MAX_RESPONSE_LENGTH >= 65536 (see docs 3 / 6); this knob
# is the second line of defence for smaller budgets. 0 disables it.
TRAIN_MAX_OBS_CHARS = int(os.getenv("DABSTEP_TRAIN_MAX_OBS_CHARS", "8000"))
TRAIN_OBS_TRUNCATION_NOTE = (
    "\n[Observation truncated by the training harness at {n} characters; "
    "print less, or aggregate before printing.]"
)
TRAIN_FINAL_ANSWER_FALLBACK = os.getenv("DABSTEP_TRAIN_FINAL_ANSWER_FALLBACK", "1").strip().lower() not in {
    "0", "false", "no", "off"
}
SHAPING_ENABLED = os.getenv("DABSTEP_SHAPING_ENABLED", "false").strip().lower() not in {
    "0", "false", "no", "off"
}
PENALTY_MAX = float(os.getenv("DABSTEP_PENALTY_MAX", "0.2"))
TURN_PENALTY_BUFFER = int(os.getenv("DABSTEP_TURN_PENALTY_BUFFER", "3"))
#: the TURN ramp's own ceiling. Defaults to PENALTY_MAX, so unset = unchanged
#: behaviour; set it to scale the turn penalty without touching the context one.
TURN_PENALTY_MAX = float(os.getenv("DABSTEP_TURN_PENALTY_MAX") or PENALTY_MAX)
CONTEXT_PENALTY_BUFFER_TOKENS = int(os.getenv("DABSTEP_CONTEXT_PENALTY_BUFFER_TOKENS", "4096"))

# ---- infra knobs ------------------------------------------------------------
# OURS, not upstream: a per-step wall-clock budget so one infinite loop cannot
# wedge a trial. Upstream relies only on the interpreter's operation caps
# (MAX_OPERATIONS=10_000_000, while-loops capped at 1000 iterations), which we
# keep untouched.
EXEC_BUDGET_SECONDS = float(os.getenv("DABSTEP_EXEC_BUDGET_SECONDS", "300"))
EXEC_HARD_TIMEOUT_SECONDS = float(os.getenv("DABSTEP_EXEC_HARD_TIMEOUT_SECONDS", str(EXEC_BUDGET_SECONDS + 60)))
REWARD_TIMEOUT_SECONDS = float(os.getenv("DABSTEP_REWARD_TIMEOUT_SECONDS", "300"))
LEASE_SECONDS = float(os.getenv("DABSTEP_LEASE_SECONDS", "1800"))
HEARTBEAT_INTERVAL_SECONDS = 60.0
CONTEXT_OVERFLOW_PATTERNS = (
    "context length", "context_length", "maximum context", "too many tokens", "prompt is too long",
)


class _NoneContent(str):
    """Sentinel for a completion whose `content` was null (see generate())."""


_NONE = _NoneContent()


class AgentError(Exception):
    """smolagents AgentError: `str(e)` is the message that reaches memory."""


class AgentParsingError(AgentError):
    pass


class AgentExecutionError(AgentError):
    pass


class AgentGenerationError(AgentError):
    pass


class _Memory:
    """The smolagents `self.logs` list plus its verbatim renderer."""

    write_inner_memory_from_logs = _SA.write_inner_memory_from_logs

    def __init__(self, system_prompt: str, task: str) -> None:
        self.logs: list[Any] = [SystemPromptStep(system_prompt=system_prompt), TaskStep(task=task)]

    def messages(self) -> list[dict[str, str]]:
        """Exactly what LiteLLMModel.__call__ sends (roles already converted)."""
        return _as_plain(get_clean_message_list(
            self.write_inner_memory_from_logs(), role_conversions=tool_role_conversions
        ))

    def final_answer_messages(self, task: str) -> list[dict[str, str]]:
        """agents.py::provide_final_answer, verbatim construction."""
        msgs = [{"role": _SA.MessageRole.SYSTEM, "content": FINAL_ANSWER_SYSTEM}]
        msgs += self.write_inner_memory_from_logs()[1:]
        msgs += [{"role": _SA.MessageRole.USER, "content": FINAL_ANSWER_USER.format(task=task)}]
        return _as_plain(get_clean_message_list(msgs, role_conversions=tool_role_conversions))


def _as_plain(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """MessageRole is a str Enum; json/chat templates want plain strings."""
    return [{"role": str(m["role"].value if hasattr(m["role"], "value") else m["role"]),
             "content": m["content"]} for m in messages]


def _is_context_overflow(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(p in text for p in CONTEXT_OVERFLOW_PATTERNS)


async def agent_loop(data: dict[str, Any], context: Any):
    extra_info = data.get("extra_info") if isinstance(data.get("extra_info"), dict) else {}
    agent_options = dict(getattr(context, "agent_options", {}) or {})
    task_id = str(extra_info.get("task_id") or "")
    if not task_id:
        raise KeyError("dabstep agent requires extra_info.task_id")
    question = str(extra_info.get("question") or "")
    guidelines = str(extra_info.get("guidelines") or "")
    level = str(extra_info.get("level") or "")
    if not question:
        # fall back to the fully rendered prompt when a row carries only that
        task_prompt = str(extra_info.get("prompt") or data.get("prompt") or "")
    else:
        task_prompt = build_task_prompt(question, guidelines)
    # Workspace-adaptation hooks: no-ops unless a card/skills file is configured.
    adapt_artifacts = _adaptation_artifacts(agent_options)
    if adapt_artifacts["card"] or adapt_artifacts["skills_listing"]:
        task_prompt = _adapt_compose_task_prompt(task_prompt, adapt_artifacts)
    sandbox_url = resolve_sandbox_url(
        env_var="DABSTEP_SANDBOX_URL",
        agent_options=agent_options,
        data=data,
        extra_info=extra_info,
    )

    is_train = bool(getattr(context, "is_train", True))
    # exact_mode = the bit-exact upstream message path. The API eval driver
    # (scripts/eval_dab_api_model.py) sets api_eval_mode; verl's in-training
    # validation keeps the growing-chat path so the trainer's token bookkeeping
    # stays intact (same choice as the Spider2 loop) while still using the
    # upstream step cap via is_train=False.
    exact_mode = bool(getattr(context, "api_eval_mode", False))
    max_steps = TRAIN_MAX_STEPS if is_train else EVAL_MAX_STEPS
    max_tokens = TRAIN_MAX_TOKENS if is_train else EVAL_MAX_TOKENS

    memory = _Memory(CHAT_SYSTEM_PROMPT, task_prompt)

    # Training/VAL path: one growing chat = [system, "New task:\n<task>"] + turns.
    chat = [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT.strip()},
        {"role": "user", "content": "New task:\n" + task_prompt},
    ]
    agent = Agent(context, chat, prompt_turn=len(chat))

    client = SandboxClient(sandbox_url, timeout=float(os.getenv("SANDBOX_CLIENT_TIMEOUT_SECONDS", "1800")))
    session: SandboxSession | None = None
    trial: SandboxTrial | None = None
    heartbeat: asyncio.Task | None = None
    state: dict[str, Any] = {
        "steps": 0,
        "code_executions": 0,
        "parse_errors": 0,
        "exec_errors": 0,
        "generation_errors": 0,
        "empty_model_outputs": 0,
        "repl_restarts": 0,
        "terminate_reason": "max_steps",
        "final_answer_called": False,
        "max_steps_fallback": False,
        # TRAIN: the free final guess was WANTED but could not run, because the
        # response budget was already spent (agents/core/agent.py::step returns
        # None when remaining_response_tokens <= 0). Without this the episode
        # reported `max_steps_fallback=1` with an empty answer, which reads as
        # "the policy got its free guess and blew it" instead of "it ran out of
        # context" (audit B1).
        "fallback_skipped": False,
        "context_overflow_drops": 0,
        "obs_truncated": 0,
        # INFRA faults, kept apart from the agent's own mistakes: a dead or
        # removed trial container must not look like a bad pandas call.
        "infra_errors": 0,
        "infra_fault": False,
        "infra_error_detail": "",
        "repl_unavailable": 0,
        "repl_unavailable_streak": 0,
        # how many adaptation skills were preloaded (0.0 with the hook off)
        "skills_loaded": 0.0,
    }
    trajectory: list[dict[str, Any]] = []
    final_answer: str | None = None
    reward_score = 0.0
    reward_details: dict[str, Any] = {}

    async def generate(messages: list[dict[str, str]], *, n_tokens: int, stop: list[str] | None) -> str | None:
        """One model call. Returns None when the response budget is exhausted."""
        sampling: dict[str, Any] = {}
        if stop:
            sampling["stop"] = list(stop)
        if exact_mode:
            await context.tokenize_chat(messages, add_generation_prompt=True)
            completion = await context.llm_client.create_completion(
                [],
                uid=agent.context_uid,
                sampling_params=sampling or None,
                max_new_tokens=n_tokens,
            )
            if completion is None:
                return None
            # A provider can return content=None (seen with qwen3.5-9b through the
            # OpenRouter proxy). Upstream does not survive that: CodeAgent.step
            # hands the None straight to rich's Syntax() and the whole run dies
            # with AttributeError, losing the task. We end the EPISODE instead --
            # same scoring outcome (no answer), no crashed run. Sentinel _NONE.
            return _NONE if completion.content is None else completion.content
        raw = await agent.step(max_new_tokens=n_tokens, sampling_params=sampling or None)
        return raw

    try:
        session = await client.open_session(DABSTEP_PROFILE)
        trial = await session.create_trial(task_id=task_id, lease_seconds=LEASE_SECONDS)
        heartbeat = _start_heartbeat(trial, HEARTBEAT_INTERVAL_SECONDS)

        # A consultable card presentation binds its notes in the same
        # interpreter, through the same pre-step-0 channel and BEFORE the
        # skills, so practice and evaluation execute the same source in the
        # same order. It prints nothing. Default presentation -> empty -> this
        # block does nothing at all.
        if adapt_artifacts.get("card_preload"):
            note_load = await _execute_code(trial, adapt_artifacts["card_preload"])
            if note_load.get("status") != "ok":
                raise RuntimeError(
                    "dabstep workspace-card notes failed to load: "
                    + str(note_load.get("error") or note_load.get("status"))[:300]
                )

        # Install the skills artifact into the persistent interpreter BEFORE
        # step 0. This is a harness action, not an agent action: it is not
        # appended to the memory, the model never sees it, and it does not
        # consume a step. Unset artifact -> this block does nothing at all.
        if adapt_artifacts["skills_source"]:
            probe = (
                adapt_artifacts["skills_source"]
                + f"\n\nprint({ADAPT_SKILLS_SELFTEST_RUNNER}())\n"
            )
            preload = await _execute_code(trial, probe)
            if preload.get("status") != "ok":
                raise RuntimeError(
                    "dabstep skills artifact failed to load: "
                    + str(preload.get("error") or preload.get("status"))[:300]
                )
            if ADAPT_SKILLS_SELFTEST_OK not in str(preload.get("observation") or ""):
                raise RuntimeError(
                    "dabstep skills artifact self-test did not pass in this trial: "
                    + str(preload.get("observation") or "")[-300:]
                )
            state["skills_loaded"] = adapt_artifacts["n_skills"]

        # ---- agents.py::MultiStepAgent.direct_run, verbatim control flow ----
        step_number = 0
        while final_answer is None and step_number < max_steps:
            log_entry = ActionStep(step=step_number)
            record: dict[str, Any] = {"step": step_number}
            try:
                # --- CodeAgent.step ---
                try:
                    # exact: rebuild the whole message list from memory, as
                    # upstream does before every call. train: agent.step uses
                    # the growing chat (observation turns appended below).
                    llm_output = await generate(
                        memory.messages() if exact_mode else [],
                        n_tokens=max_tokens,
                        stop=STOP_SEQUENCES,
                    )
                except Exception as exc:  # noqa: BLE001
                    if _is_context_overflow(exc):
                        state["terminate_reason"] = "context_full"
                        state["context_overflow_drops"] += 1
                        break
                    state["generation_errors"] += 1
                    raise AgentGenerationError(GENERATION_ERROR_TEMPLATE.format(err=exc)) from exc
                if llm_output is None:
                    state["terminate_reason"] = "context_full"
                    break
                if llm_output is _NONE:
                    state["terminate_reason"] = "empty_model_output"
                    state["empty_model_outputs"] += 1
                    break
                log_entry.llm_output = llm_output
                record["llm_output"] = llm_output

                try:
                    code_action = fix_final_answer_code(parse_code_blobs(llm_output))
                except Exception as exc:  # noqa: BLE001
                    state["parse_errors"] += 1
                    raise AgentParsingError(PARSE_ERROR_TEMPLATE.format(err=exc)) from exc

                log_entry.tool_calls = [
                    ToolCall(
                        name="python_interpreter",
                        arguments=code_action,
                        id=f"call_{len(memory.logs)}",
                    )
                ]
                record["code"] = code_action

                resp = await _execute_code(trial, code_action)
                state["code_executions"] += 1
                if resp.get("restarted"):
                    state["repl_restarts"] += 1
                status = resp.get("status")
                if status == "repl_unavailable":
                    state["repl_unavailable"] += 1
                    state["repl_unavailable_streak"] += 1
                else:
                    state["repl_unavailable_streak"] = 0
                if status != "ok":
                    if status in _INFRA_STATUSES:
                        # NOT the policy's fault. Counted separately so a dead
                        # container is visible in W&B instead of being averaged
                        # into `exec_errors` next to a bad pandas call.
                        state["infra_errors"] += 1
                        fatal = status in _FATAL_INFRA_STATUSES or (
                            state["repl_unavailable_streak"] >= REPL_UNAVAILABLE_FATAL_AFTER
                        )
                        if fatal:
                            state["infra_fault"] = True
                            state["infra_error_detail"] = str(resp.get("error") or "")[:200]
                    else:
                        state["exec_errors"] += 1
                    raise AgentExecutionError(str(resp.get("error") or "unknown execution error"))

                observation = resp["observation"]
                if is_train and TRAIN_MAX_OBS_CHARS > 0 and len(observation) > TRAIN_MAX_OBS_CHARS:
                    state["obs_truncated"] += 1
                    observation = observation[:TRAIN_MAX_OBS_CHARS] + \
                        TRAIN_OBS_TRUNCATION_NOTE.format(n=TRAIN_MAX_OBS_CHARS)
                log_entry.observations = observation
                record["observation"] = observation
                if resp.get("is_final_answer") and not resp.get("output_is_none"):
                    final_answer = str(resp.get("final_answer"))
                    state["final_answer_called"] = True
                    state["terminate_reason"] = "final_answer"
            except AgentError as exc:
                log_entry.error = str(exc)
                record["error"] = str(exc)
            finally:
                memory.logs.append(log_entry)
                trajectory.append(record)
                step_number += 1
                state["steps"] = step_number
                if not exact_mode and final_answer is None:
                    # Mirror write_inner_memory_from_logs for the growing chat:
                    # observation turn after a successful step, error turn after
                    # an EXECUTION error, and NOTHING after a parse/generation
                    # error (upstream appends no feedback in that case).
                    if log_entry.error is None and log_entry.observations is not None:
                        await _append_train_observation(agent, log_entry)
                    elif log_entry.error is not None and log_entry.tool_calls is not None:
                        await _append_train_error(agent, log_entry)
            if state["infra_fault"]:
                # The trial is gone; every later step would fail the same way.
                # End the episode HERE with a reason verl's fatal guard
                # recognises, rather than burning the remaining steps and
                # scoring 0 as if the policy had answered badly. The reward is
                # NOT computed either (see below): the scorer lives on the
                # server and would happily grade the empty answer, reporting
                # `scored=1` for an episode that never had a sandbox.
                state["terminate_reason"] = (
                    f"fatal_error:sandbox_unavailable:{state['infra_error_detail']}"
                )
                break

        # ---- the max-steps fallback (agents.py::direct_run tail) ------------
        # EVAL keeps upstream's OBSERVABLE behaviour, which is not the same as
        # upstream's source. `agents.py:632` gates only on
        # `step_number == max_steps`, but our `empty_model_output` and
        # `context_full` breaks are places where upstream does not reach that
        # line at all: a `content=None` completion kills upstream's run inside
        # rich (documented in "Upstream bugs reproduced"), so it makes NO 11th
        # call. Firing the fallback there would be better than upstream and
        # WRONG for parity -- verify_live_parity caught exactly that on dev task
        # 2697 (11 calls vs upstream's 10). So eval fires it only after a clean
        # max-steps exit.
        #
        # TRAIN has no reason to copy a crash: an episode that runs out of
        # context or gets a null completion still gets its free guess if the
        # response budget allows, instead of silently scoring 0.
        _fallback_wanted = final_answer is None and not state["infra_fault"] and (
            (step_number == max_steps and state["terminate_reason"] == "max_steps")
            or (is_train and (step_number == max_steps
                              or state["terminate_reason"] in ("context_full", "empty_model_output")))
        )
        if _fallback_wanted:
            if exact_mode:
                state["max_steps_fallback"] = True
                try:
                    fallback = await generate(
                        memory.final_answer_messages(task_prompt), n_tokens=max_tokens, stop=None
                    )
                    final_answer = "" if fallback is None else fallback
                except Exception as exc:  # noqa: BLE001
                    # provide_final_answer swallows its own errors this way.
                    final_answer = f"Error in generating final LLM output:\n{exc}"
            elif TRAIN_FINAL_ANSWER_FALLBACK:
                # The free guess needs response budget it may no longer have:
                # `Agent.step` returns None when remaining_response_tokens <= 0
                # (agents/core/agent.py:315-317), which used to be reported as a
                # fired fallback that produced "". Say what actually happened.
                left = remaining_response_tokens(agent)
                if left is not None and left <= 0:
                    state["fallback_skipped"] = True
                    state["terminate_reason"] = "context_full"
                else:
                    state["max_steps_fallback"] = True
                    with contextlib.suppress(Exception):
                        await agent.append_async(
                            {"role": "user", "content": FINAL_ANSWER_USER.format(task=task_prompt)}
                        )
                        fallback = await agent.step(max_new_tokens=max_tokens)
                        if fallback is None:
                            # The budget ran out inside step() (the generation
                            # prompt itself did not fit).
                            state["max_steps_fallback"] = False
                            state["fallback_skipped"] = True
                            state["terminate_reason"] = "context_full"
                        else:
                            final_answer = fallback

        answer_text = "" if final_answer is None else str(final_answer)
        if state["infra_fault"]:
            # NOT scored. The reward function is server-side and does not need
            # the trial, so it would cheerfully grade the empty answer of an
            # episode whose container was removed at step 2 and report
            # `scored=1, scorable=1` -- the exact signature the re-audit found
            # (B2). An infra fault has no task outcome at all.
            reward_score, reward_details = 0.0, {
                "passed": False,
                "details": {
                    "task_id": task_id,
                    "scored": False,
                    "scorable": False,
                    "strict_passed": False,
                    "reason": f"infra_fault:{state['infra_error_detail']}"[:300],
                },
            }
        else:
            reward_score, reward_details = await _compute_reward(trial, answer_text)
    except Exception as exc:  # noqa: BLE001
        # Never propagate: verl gathers rollouts without return_exceptions. A
        # sandbox capacity refusal is an INFRA FAULT, so it also flips the
        # loop's own infra_fault flag -- otherwise dabstep/infra_fault would
        # stay 0 for a rollout the environment never let start (audit B1).
        state["terminate_reason"] = terminate_reason_for(exc)
        if is_infra_fault(state["terminate_reason"]):
            state["infra_fault"] = True
            state["infra_error_detail"] = state["infra_error_detail"] or str(exc)
    finally:
        await _stop_heartbeat(heartbeat)
        if trial is not None:
            with contextlib.suppress(Exception):
                await trial.destroy()
        if session is not None:
            with contextlib.suppress(Exception):
                await session.close()

    answer_text = "" if final_answer is None else str(final_answer)
    if exact_mode:
        agent.chat = memory.messages()
    if not exact_mode and not agent.response_ids:
        # verl needs at least one response turn. In `exact_mode` the driver
        # never fills `response_ids` at all (the message list is rebuilt from
        # memory for every call), so this used to fire on EVERY eval trace --
        # including successful ones -- and append a false
        # "Agent terminated before producing a model response: final_answer".
        with contextlib.suppress(Exception):
            agent.append({
                "role": "user",
                "content": f"Agent terminated before producing a model response: {state['terminate_reason']}",
            })

    details = reward_details.get("details", {}) or {}
    official_passed = bool(reward_details.get("passed"))
    # `strict_passed` = upstream's verdict AND the strict acceptance test
    # (sandbox_server/reward_dabstep.py::strict_accept). It is computed and
    # reported in BOTH modes so eval accuracy can be quoted with and without
    # upstream's one-word-subset hole.
    strict_passed = bool(details.get("strict_passed", False))

    # ---- the TRAIN reward -------------------------------------------------
    # ALWAYS strict in train mode -- no env switch, nothing to forget to set.
    # A fixed, question-independent bag of tokens scores 22.9 % under the
    # upstream scorer (Hard 20.1 %, above every published baseline); a GRPO
    # policy finds that in a few hundred steps. EVAL is untouched: it keeps the
    # upstream verdict, hole included, or the number is not comparable.
    base_reward = float(reward_score)
    strict_blocked = False
    if is_train:
        strict_blocked = official_passed and not strict_passed
        base_reward = 1.0 if strict_passed else 0.0
    applied_penalty = context_pen = turn_pen = 0.0
    if SHAPING_ENABLED and is_train:
        applied_penalty, context_pen, turn_pen = combined_penalty(
            base_reward=base_reward,
            remaining_tokens=remaining_response_tokens(agent),
            context_buffer_tokens=CONTEXT_PENALTY_BUFFER_TOKENS,
            context_full=state["terminate_reason"] == "context_full",
            turns_used=state["steps"],
            # the cap the episode actually ran under, so steps 10-20 in train
            # mode keep a gradient instead of all taking the same flat penalty
            turn_cap=max_steps,
            turn_buffer=TURN_PENALTY_BUFFER,
            max_penalty=PENALTY_MAX,
            turn_max_penalty=TURN_PENALTY_MAX,
        )
    training_reward = base_reward + applied_penalty

    write_trajectory_trace(
        "DABSTEP_TRAJECTORY_TRACE_PATH",
        {
            "benchmark": "dabstep",
            "adapt_card_sha256": adapt_artifacts["card_sha256"],
            "adapt_card_mode": adapt_artifacts.get("card_mode", ADAPT_CARD_MODE_DEFAULT),
            "adapt_skills_sha256": adapt_artifacts["skills_sha256"],
            "adapt_skills_loaded": state["skills_loaded"],

            "task_id": task_id,
            "level": level,
            "is_train": is_train,
            "exact_mode": exact_mode,
            "max_steps": max_steps,
            "reward_score": reward_score,
            "passed": official_passed,
            "strict_passed": strict_passed,
            "scored": bool(details.get("scored", False)),
            "gold_source": details.get("gold_source", ""),
            "infra_errors": state["infra_errors"],
            "infra_fault": bool(state["infra_fault"]),
            "repl_unavailable": state["repl_unavailable"],
            "obs_truncated": state["obs_truncated"],
            "agent_answer": answer_text,
            # the FULL free-form reason; the metric below is the enum (N5)
            "terminate_reason": state["terminate_reason"],
            "terminate_reason_enum": terminate_reason_enum(state["terminate_reason"]),
            "steps": state["steps"],
            "turns": state["steps"],
            "tool_calls": state["code_executions"],
            "parse_errors": state["parse_errors"],
            "exec_errors": state["exec_errors"],
            "empty_model_outputs": state["empty_model_outputs"],
            "repl_restarts": state["repl_restarts"],
            "final_answer_called": state["final_answer_called"],
            "max_steps_fallback": state["max_steps_fallback"],
            "fallback_skipped": state["fallback_skipped"],
            "reward_details": reward_details.get("details", {}),
            "trajectory": trajectory,
            "sandbox_url": sandbox_url,
            "messages": agent.chat,
        },
    )

    extra = {
        "dabstep/score": float(reward_score),
        "dabstep/base_reward": base_reward,
        "dabstep/training_reward": training_reward,
        "dabstep/passed": float(official_passed),
        # The same accuracy WITHOUT upstream's one-word-subset hole. Emitted in
        # both modes; in train mode it IS the reward.
        "dabstep/strict_passed": float(strict_passed),
        "dabstep/strict_blocked": float(strict_blocked),
        "dabstep/scored": float(bool(details.get("scored", False))),
        "dabstep/scorable": float(bool(details.get("scorable", details.get("scored", False)))),
        # ---- health / budget (F6, F7, F19): all numeric, all always present --
        "dabstep/context_full": float(state["terminate_reason"] == "context_full"),
        "dabstep/obs_truncated": float(state["obs_truncated"]),
        "dabstep/steps_used": float(state["steps"]),
        # ---- workspace-adaptation artifacts (0.0 when the hooks are off) --
        "dabstep/card_tokens": float(adapt_artifacts["card_tokens"]),
        "dabstep/skills_loaded": float(state.get("skills_loaded", 0.0)),

        "dabstep/steps_remaining": float(max(0, max_steps - state["steps"])),
        "dabstep/infra_errors": float(state["infra_errors"]),
        "dabstep/repl_unavailable": float(state["repl_unavailable"]),
        "dabstep/infra_fault": float(state["infra_fault"]),
        "dabstep/fatal_error": float(state["terminate_reason"].startswith("fatal_error")),
        "dabstep/capacity_refused": float(
            is_capacity_terminate_reason(state["terminate_reason"])
        ),
        "dabstep/turn_penalty": turn_pen,
        "dabstep/context_penalty": context_pen,
        "dabstep/applied_penalty": applied_penalty,
        "dabstep/max_turns_cap": float(max_steps),
        "dabstep/turns": float(state["steps"]),
        "dabstep/steps": float(state["steps"]),
        "dabstep/tool_calls": float(state["code_executions"]),
        "dabstep/tool_errors": float(state["exec_errors"]),
        "dabstep/exec_errors": float(state["exec_errors"]),
        "dabstep/parse_errors": float(state["parse_errors"]),
        "dabstep/generation_errors": float(state["generation_errors"]),
        "dabstep/empty_model_outputs": float(state["empty_model_outputs"]),
        "dabstep/repl_restarts": float(state["repl_restarts"]),
        "dabstep/answered": float(bool(answer_text)),
        "dabstep/finished_via_final_answer": float(state["final_answer_called"]),
        "dabstep/max_steps_fallback": float(state["max_steps_fallback"]),
        # B1: the fallback was wanted but the response budget was already gone.
        # `max_steps_fallback` stays 0 in that case, so the two are disjoint and
        # `context_full` is the metric that fires.
        "dabstep/fallback_skipped": float(state["fallback_skipped"]),
        "dabstep/easy": float(level == "easy"),
        "dabstep/hard": float(level == "hard"),
        "dabstep/easy_passed": float(level == "easy" and official_passed),
        "dabstep/hard_passed": float(level == "hard" and official_passed),
        # N5: a CLOSED enum, not the free-form string (which carried a
        # per-episode UUID and could never be grouped). The full text is in the
        # trajectory trace.
        "dabstep/terminate_reason": terminate_reason_enum(state["terminate_reason"]),
        "dabstep/level": level,
        # N5: `task_id` is a NUMERIC string, so verl's metric aggregation
        # (verl/trainer/ppo/metric_utils.py:297-312 floats whatever it can)
        # logged `aa/dabstep/task_id` = the MEAN OF TASK IDS -- a number that
        # moves with the sampler and means nothing. The `id:` prefix makes the
        # float() cast fail, so verl drops it, which is the intent; the task id
        # is still in the trajectory trace and in `agent_answer` exports.
        "dabstep/task_id": f"id:{task_id}",
        # NOTE: metric values must be scalars/strings (verl averages them, and
        # SILENTLY DROPS anything float() rejects -- which is how a string is
        # kept out of the numeric panel).
    }
    if not is_train:
        # eval only: lets scripts/dabstep/export_answers.py rebuild upstream's
        # answers.jsonl for an official leaderboard submission.
        extra["dabstep/agent_answer"] = answer_text
    return await agent.get_agent_output(training_reward, extra_info=extra)


# ---- train-mode context assembly -------------------------------------------

async def _append_train_observation(agent: Agent, log_entry: Any) -> None:
    """Train mode: the assistant turn is the raw sampled text (already in the
    chat via agent.step), so only the observation turn is appended. Upstream's
    extra assistant turn echoing `str([tool_call])` is dropped — it was never
    generated by the policy and cannot be trained on. The observation text
    itself is upstream's, including the "Call id: …" prefix."""
    call_id = log_entry.tool_calls[0].id if log_entry.tool_calls else "call_0"
    await agent.append_async({
        "role": "user",
        "content": f"Call id: {call_id}\nObservation:\n{log_entry.observations}",
    })


async def _append_train_error(agent: Agent, log_entry: Any) -> None:
    call_id = log_entry.tool_calls[0].id if log_entry.tool_calls else "call_0"
    await agent.append_async({
        "role": "user",
        "content": f"Call id: {call_id}\nError:\n{log_entry.error}{RETRY_SUFFIX}",
    })


# ---- sandbox plumbing --------------------------------------------------------

# Statuses that are OUR infrastructure failing, not the agent's code failing.
# "timeout" and "error" are excluded on purpose: both are things the policy did.
_INFRA_STATUSES = frozenset({"sandbox_error", "ctl_error", "repl_unavailable"})
# ...of which these mean the trial itself is unreachable/gone on the FIRST
# occurrence.
_FATAL_INFRA_STATUSES = frozenset({"sandbox_error", "ctl_error"})
# `repl_unavailable` is recoverable BY DESIGN -- ctl.py restarts a crashed REPL
# and the next step works -- so ONE of them must not end the episode. But it is
# also exactly what a REMOVED CONTAINER produces, and then it repeats forever:
# the re-audit's end-to-end probe (`docker rm -f` at LLM call 2) burned all 20
# steps and reported `infra_errors=19, infra_fault=0, scored=1, reward 0` -- a
# dead container entering the GRPO batch as a confident zero, indistinguishable
# from a policy that answered badly. N CONSECUTIVE occurrences mean the restart
# path itself is not working, which no policy can cause and no later step can
# recover from, so the episode ends as an infra fault instead. The streak is
# reset by ANY other outcome, so a genuine one-off REPL crash still costs one
# step and nothing else (audit B2).
REPL_UNAVAILABLE_FATAL_AFTER = max(
    1, int(os.getenv("DABSTEP_REPL_UNAVAILABLE_FATAL_AFTER", "2"))
)

# N5: `terminate_reason` reaches verl as a metric and used to interpolate an
# exception's `str()` -- up to 300 chars, including a per-episode trial UUID --
# so it could never be counted or grouped. The METRIC is now a closed enum; the
# full free-form string is kept in `state["terminate_reason"]` (the other loops'
# `is_infra_fault`/`is_capacity_terminate_reason` predicates parse it) and goes
# to the trajectory trace verbatim.
# `fatal_error` is kept as the value for every crash-shaped reason because the
# existing gates test for exactly that prefix (scripts/verify/fatal_guard_test.py,
# scripts/dabstep/verify_train_mode.py:177, verify_verl_runtime.py:193); the
# capacity refusal keeps its own bucket, matching `dabstep/capacity_refused`.
TERMINATE_REASON_ENUM = (
    "final_answer", "max_steps", "context_full", "empty_model_output",
    "fatal_error", "infra_fault", "reward_error",
)
_PLAIN_REASONS = frozenset({
    "final_answer", "max_steps", "context_full", "empty_model_output", "reward_error",
})


def terminate_reason_enum(reason: object) -> str:
    """Map the free-form terminate reason onto TERMINATE_REASON_ENUM.

    The infra bucket tests the `infra_fault` prefix itself, not
    `is_capacity_terminate_reason`, so that EVERY `infra_fault:*` reason lands
    in the infra bucket -- a future one that is not `capacity_exhausted` would
    otherwise be silently counted as a crash."""
    text = str(reason or "")
    if text in _PLAIN_REASONS:
        return text
    if text.startswith("infra_fault"):
        return "infra_fault"
    return "fatal_error"

# The sandbox reports a tool timeout as a SandboxError carrying the manager's
# text, e.g. "TimeoutError: tool dabstep_python timed out after 360s". That is a
# TRANSPORT detail: it names an internal tool and has no upstream counterpart,
# and letting it reach the model both leaks infrastructure into the RL
# observation and makes `_hard_timeout_message()` unreachable.
_TIMEOUT_SIGNATURES = ("timed out after", "timeouterror")


async def _execute_code(trial: SandboxTrial, code_action: str) -> dict[str, Any]:
    payload = {"code": code_action, "budget": EXEC_BUDGET_SECONDS}
    try:
        result = await trial.execute(
            "dabstep_python", payload, timeout=EXEC_HARD_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        return {"status": "timeout", "error": _hard_timeout_message()}
    except Exception as exc:  # noqa: BLE001 - SandboxError etc.
        text = f"{type(exc).__name__}: {exc}"
        if any(sig in text.lower() for sig in _TIMEOUT_SIGNATURES):
            # Map EVERY layer's timeout onto the one documented, model-visible
            # string (docs/DABSTEP_ENVIRONMENT.md 3, "per-step wall-clock
            # budget"): the in-trial SIGALRM budget, the tool's own reap path,
            # and the dispatcher's outer guard all read identically to the model.
            return {"status": "timeout", "error": _hard_timeout_message(), "restarted": True}
        return {"status": "sandbox_error", "error": text}
    if not isinstance(result, dict):
        return {"status": "sandbox_error", "error": f"unexpected sandbox result: {result!r}"}
    return result


def _hard_timeout_message() -> str:
    return (
        "Code execution was interrupted by the sandbox after "
        f"{EXEC_HARD_TIMEOUT_SECONDS:g}s and the python interpreter was reset; "
        "all variables are lost. Avoid long-running or unbounded computations."
    )


async def _compute_reward(trial: SandboxTrial | None, answer: str) -> tuple[float, dict[str, Any]]:
    if trial is None:
        return 0.0, {"passed": False, "details": {"reason": "no_trial"}}
    try:
        result = await trial.reward(answer=answer, timeout=REWARD_TIMEOUT_SECONDS)
        return float(result.get("reward", 0.0)), {
            "passed": bool(result.get("passed", False)),
            "details": result.get("details", {}) or {},
        }
    except Exception as exc:  # noqa: BLE001
        return 0.0, {
            "passed": False,
            "details": {"reason": f"reward_error:{type(exc).__name__}:{exc}"},
        }


def _start_heartbeat(trial: SandboxTrial | None, interval: float) -> asyncio.Task | None:
    if trial is None or interval <= 0:
        return None

    async def _loop() -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                await trial.heartbeat()
            except Exception:  # noqa: BLE001
                pass

    return asyncio.create_task(_loop())


async def _stop_heartbeat(task: asyncio.Task | None) -> None:
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
