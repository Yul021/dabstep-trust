#!/usr/bin/env python3
"""Evaluate an API model with the training DAB agent loop.

This script intentionally delegates the complete trajectory to
``agents.data_agent_bench_sandboxed.agent_altimate.agent_loop``.  The only
substitution is the generation backend: ``ApiLLMClient`` implements the same
``create_completion`` interface as the verl rollout client.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import random
import re
import sys
import time
import types
import uuid
from pathlib import Path
from typing import Any


CODEX_CREDIT_RATES = {
    "gpt-5.6-sol": {"input": 125.0, "cached_input": 12.5, "output": 750.0},
    "gpt-5.6-terra": {"input": 62.5, "cached_input": 6.25, "output": 375.0},
    "gpt-5.6-luna": {"input": 25.0, "cached_input": 2.5, "output": 150.0},
}

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _normalize_token_ids(value: Any) -> list[int]:
    if isinstance(value, dict):
        value = value.get("input_ids", [])
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(token_id) for token_id in value]


def _secret_from_env(value_name: str, file_name: str) -> str:
    value = os.environ.get(value_name, "").strip()
    if value:
        return value
    path = os.environ.get(file_name, "").strip()
    if not path:
        return ""
    return Path(path).read_text(encoding="utf-8").strip()


class LightweightTokenizer:
    """Character-count fallback used only by ``--lightweight-runtime``.

    The API receives structured messages directly, so token ids are needed only
    for local response-budget accounting and trajectory shape bookkeeping.
    This fallback is deliberately dependency-free, but one Unicode character is
    one local token and therefore substantially over-counts ordinary English.
    """

    eos_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in str(text)]

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **_kwargs: Any,
    ) -> list[int] | str:
        rendered = "\n".join(
            f"{item.get('role', '')}: {item.get('content', '')}" for item in messages
        )
        if add_generation_prompt:
            rendered += "\nassistant:"
        return self.encode(rendered) if tokenize else rendered


class JsonBPETokenizer(LightweightTokenizer):
    """Dependency-light BPE accounting backed by a local ``tokenizer.json``."""

    def __init__(self, tokenizer_path: str | Path):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - depends on optional runtime.
            raise RuntimeError(
                "json_bpe accounting requires the optional `tokenizers` package"
            ) from exc
        path = Path(tokenizer_path)
        tokenizer_file = path / "tokenizer.json" if path.is_dir() else path
        if not tokenizer_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {tokenizer_file}")
        self._tokenizer = Tokenizer.from_file(str(tokenizer_file))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tokenizer.encode(str(text), add_special_tokens=add_special_tokens).ids)


def _resolve_base_url(provider: str, base_url: str | None) -> str:
    if base_url:
        return base_url
    if provider == "openai":
        return "https://api.openai.com/v1"
    if provider == "anthropic":
        return "https://api.anthropic.com"
    if provider == "codex":
        return "codex-cli://local"
    if provider == "openrouter":
        # OPENROUTER_BASE_URL (or HUB_BASE_URL) wins over the public endpoint.
        return (
            os.environ.get("OPENROUTER_BASE_URL", "").strip()
            or os.environ.get("HUB_BASE_URL", "").strip()
            or "https://openrouter.ai/api/v1"
        )
    return "https://open.bigmodel.cn/api/paas/v4/"


def _anthropic_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, str]]]:
    """Move the initial system prompt to the Messages API's top-level field."""
    system_parts: list[str] = []
    api_messages: list[dict[str, str]] = []
    for message in messages:
        role = str(message.get("role") or "")
        content = message.get("content", "")
        if isinstance(content, str):
            text = content
        else:
            text = json.dumps(content, ensure_ascii=False)
        if role == "system" and not api_messages:
            system_parts.append(text)
            continue
        if role not in {"user", "assistant"}:
            raise ValueError(f"unsupported Anthropic message role: {role!r}")
        api_messages.append({"role": role, "content": text})
    return "\n\n".join(system_parts), api_messages


def _make_lightweight_tokenizer(args: argparse.Namespace) -> Any:
    requested = str(getattr(args, "lightweight_tokenizer_backend", "auto"))
    if requested not in {"auto", "character", "json_bpe"}:
        raise ValueError(f"unsupported lightweight tokenizer backend: {requested}")
    if requested in {"auto", "json_bpe"}:
        try:
            tokenizer = JsonBPETokenizer(args.tokenizer_path)
            args.resolved_tokenizer_backend = "json_bpe"
            return tokenizer
        except (FileNotFoundError, RuntimeError) as exc:
            if requested == "json_bpe":
                raise
            print(
                json.dumps(
                    {
                        "dab_tokenizer_warning": (
                            "falling back to character accounting; context_full "
                            "comparisons with real-tokenizer runs are not valid"
                        ),
                        "reason": f"{type(exc).__name__}: {exc}",
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    args.resolved_tokenizer_backend = "character"
    return LightweightTokenizer()


def _codex_backend_prompt(messages: list[dict[str, Any]]) -> str:
    """Render one model-only turn for the Ultimate Agent loop.

    Codex's own tools are disabled by the caller. Database access remains
    exclusively mediated by the outer DAB agent loop, which returns tool
    observations in the next transcript passed here.
    """

    transcript = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return (
        "You are the language-model backend inside the DataAgentBench Ultimate "
        "Agent loop. Generate exactly the next assistant message for the "
        "transcript below. Follow the transcript's system message and tool "
        "protocol. Do not describe this wrapper, do not simulate observations, "
        "and do not emit user/system roles. Return only the raw assistant "
        "content, normally one XML function call or the response required by "
        "the transcript. Codex-native tools are intentionally unavailable; use "
        "only the tools described in the transcript by emitting their required "
        "XML syntax.\n\n<messages_json>\n"
        + transcript
        + "\n</messages_json>"
    )


def _usage_from_codex_events(payload: str) -> dict[str, int]:
    totals = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
    }
    for line in payload.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "turn.completed":
            continue
        usage = event.get("usage") or {}
        for key in totals:
            totals[key] += int(usage.get(key) or 0)
    return totals


class CodexExecResponsesClient:
    """Minimal Responses-like client backed by ChatGPT-authenticated Codex."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.responses = self
        self.trace_root = Path(args.output_dir) / "codex_calls"
        self.workspace = Path(args.output_dir) / "codex_model_workspace"
        self.trace_root.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    async def create(self, **request: Any) -> Any:
        messages = request.get("input")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Codex backend requires a non-empty message list")
        prompt = _codex_backend_prompt(messages)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        call_id = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}_{digest}"
        trajectory = self.trace_root / f"{call_id}.jsonl"
        stderr_path = self.trace_root / f"{call_id}.stderr"
        final_path = self.trace_root / f"{call_id}.txt"
        effort = str((request.get("reasoning") or {}).get("effort") or "medium")
        command = [
            str(self.args.codex_bin),
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--disable",
            "shell_tool",
            "--disable",
            "unified_exec",
            "--disable",
            "apps",
            "--disable",
            "browser_use",
            "--disable",
            "multi_agent",
            "--model",
            str(request.get("model") or self.args.model),
            "-c",
            f'model_reasoning_effort="{effort}"',
            "--output-last-message",
            str(final_path.resolve()),
            "-",
        ]
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=self.workspace,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(prompt.encode("utf-8")),
                timeout=float(self.args.api_timeout),
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise TimeoutError(
                f"Codex exec exceeded {self.args.api_timeout}s"
            )
        trajectory.write_bytes(stdout)
        stderr_path.write_bytes(stderr)
        if process.returncode != 0:
            detail = stderr.decode("utf-8", errors="replace")[-4000:]
            raise RuntimeError(
                f"Codex exec failed with code {process.returncode}: {detail}"
            )
        if not final_path.is_file():
            raise RuntimeError("Codex exec did not write its final assistant message")
        content = final_path.read_text(encoding="utf-8")
        usage = _usage_from_codex_events(
            stdout.decode("utf-8", errors="replace")
        )
        cached = usage["cached_input_tokens"]
        output = usage["output_tokens"]
        prompt_tokens = usage["input_tokens"]
        return types.SimpleNamespace(
            output_text=content,
            usage=types.SimpleNamespace(
                input_tokens=prompt_tokens,
                output_tokens=output,
                total_tokens=prompt_tokens + output,
                input_tokens_details=types.SimpleNamespace(
                    cached_tokens=cached,
                    cache_write_tokens=0,
                ),
                output_tokens_details=types.SimpleNamespace(
                    reasoning_tokens=usage["reasoning_output_tokens"]
                ),
            ),
            codex_trace_path=str(trajectory),
        )

    async def close(self) -> None:
        return None


def _enable_lightweight_agent_runtime() -> None:
    import agents.core as core_package
    from agents.core import lightweight_agent
    from agents.core.lightweight_agent import Agent

    compatibility = types.ModuleType("agents.utils")
    compatibility.Agent = Agent
    sys.modules["agents.utils"] = compatibility

    # The ade_bench/dacomp/spider2_dbt loops import ``agents.core.agent``
    # directly, which pulls in the VERL training runtime.  Alias that module to
    # the lightweight recorder BEFORE any loop is imported so those loops run
    # without VERL/Ray/Torch installed.
    core_agent = types.ModuleType("agents.core.agent")
    core_agent.Agent = Agent
    core_agent.Completion = lightweight_agent.Completion
    core_agent.AgentLoopMetrics = lightweight_agent.AgentLoopMetrics
    core_agent.AgentLoopOutput = lightweight_agent.AgentLoopOutput
    sys.modules["agents.core.agent"] = core_agent
    core_package.agent = core_agent


class ApiTaskContext:
    """Minimal TaskContext surface consumed by ``agents.core.agent.Agent``."""

    def __init__(
        self,
        args: argparse.Namespace,
        tokenizer: Any,
        api_client: Any,
        data_parallel_rank: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.data_parallel_rank = data_parallel_rank
        self.lightweight_runtime = bool(getattr(args, "lightweight_runtime", False))
        # Evaluation is the validation basis: loops that branch on it (e.g.
        # dacomp reward_raw_official vs reward_normalized) must report the
        # official metric here, not the training-rescaled one.
        self.is_train = False
        # Loops that reproduce an upstream harness bit-for-bit (spider2_dbt)
        # rebuild the message list per call in this mode instead of using the
        # growing-sequence Agent (tokenize_chat + llm_client.create_completion).
        self.api_eval_mode = True
        self.agent_options = {
            "dab_agent_loop_variant": "altimate_noctx",
            "auto_context_mode": "none",
            "sandbox_url": args.sandbox_url,
            "bench_root": args.bench_root,
            "max_function_calls_per_turn": args.max_function_calls_per_turn,
            "max_single_observation_chars": args.max_single_observation_chars,
            "max_turn_observation_chars": args.max_turn_observation_chars,
            "large_preview_chars": args.large_preview_chars,
            "large_preview_rows": args.large_preview_rows,
        }
        trajectory_trace_path = getattr(args, "trajectory_trace_path", None)
        if trajectory_trace_path:
            self.agent_options["trajectory_trace_path"] = str(trajectory_trace_path)
        verifier_context = getattr(args, "verifier_context", None)
        if verifier_context:
            self.agent_options["verifier_context"] = str(verifier_context)
        verifier_candidates = getattr(args, "verifier_candidates", None)
        if verifier_candidates:
            self.agent_options["verifier_candidates"] = copy.deepcopy(verifier_candidates)
        self.prompt_length = args.prompt_length
        self.response_length = args.response_length
        self.last_messages: list[dict[str, Any]] = []
        self.full_messages: list[dict[str, Any]] = []
        self._loop = asyncio.get_running_loop()
        self._chat_template_kwargs = {"enable_thinking": False}
        self.llm_client = ApiLLMClient(args, self, api_client)

    def _remember_messages(self, messages: list[dict[str, Any]]) -> None:
        self.last_messages = copy.deepcopy(messages)
        if len(messages) >= len(self.full_messages):
            self.full_messages = copy.deepcopy(messages)

    def _tokenize(self, messages: list[dict[str, Any]], add_generation_prompt: bool) -> list[int]:
        self._remember_messages(messages)
        if self.lightweight_runtime:
            tokenized = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=True,
                **self._chat_template_kwargs,
            )
        else:
            from verl.utils.chat_template import apply_chat_template

            tokenized = apply_chat_template(
                self.tokenizer,
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=True,
                **self._chat_template_kwargs,
            )
        return _normalize_token_ids(tokenized)

    async def tokenize_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        truncate_to_prompt_length: bool = False,
    ) -> list[int]:
        token_ids = await self._loop.run_in_executor(
            None,
            self._tokenize,
            messages,
            add_generation_prompt,
        )
        if truncate_to_prompt_length and len(token_ids) > self.prompt_length:
            token_ids = token_ids[-self.prompt_length :]
        return token_ids

    def tokenize_chat_sync(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        truncate_to_prompt_length: bool = False,
    ) -> list[int]:
        token_ids = self._tokenize(messages, add_generation_prompt)
        if truncate_to_prompt_length and len(token_ids) > self.prompt_length:
            token_ids = token_ids[-self.prompt_length :]
        return token_ids


class ApiLLMClient:
    def __init__(self, args: argparse.Namespace, context: ApiTaskContext, client: Any):
        self.args = args
        self.context = context
        self.client = client
        self.calls = 0
        self.prompt_tokens = 0
        self.cached_prompt_tokens = 0
        self.cache_write_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0
        # OpenRouter reports the billed cost and the upstream provider per call.
        self.cost_usd = 0.0
        self.served_by: dict[str, int] = {}
        self.stripped_responses = 0
        self.forced_responses = list(getattr(args, "forced_responses", None) or [])
        self.forced_response_index = 0

    async def create_completion(
        self,
        prompt_ids: list[int],
        *,
        uid: str | None = None,
        sampling_params: dict[str, Any] | None = None,
        max_new_tokens: int | None = None,
        **_kwargs: Any,
    ) -> Any:
        del prompt_ids, uid
        if getattr(self.args, "lightweight_runtime", False):
            from agents.core.lightweight_agent import Completion
        else:
            from agents.core.agent import Completion

        messages = copy.deepcopy(self.context.last_messages)
        if not messages:
            return None

        if self.forced_response_index < len(self.forced_responses):
            content = str(self.forced_responses[self.forced_response_index])
            self.forced_response_index += 1
            token_ids = _normalize_token_ids(self.context.tokenizer.encode(content, add_special_tokens=False))
            if getattr(self.args, "api_call_logging", True):
                print(
                    json.dumps(
                        {
                            "dab_teacher_forced_call": self.forced_response_index,
                            "forced_call_count": len(self.forced_responses),
                            "content_chars": len(content),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            return Completion(
                content=content,
                token_ids=token_ids,
                log_probs=[0.0] * len(token_ids),
                metrics={"generate_sequences": 0.0, "num_preempted": -1},
                extra_fields={"teacher_forced_completions": 1},
            )

        max_tokens = int(max_new_tokens or self.args.response_length)
        if self.args.max_tokens_per_call > 0:
            max_tokens = min(max_tokens, self.args.max_tokens_per_call)
        params = dict(sampling_params or {})
        if self.args.provider == "anthropic":
            system, api_messages = _anthropic_messages(messages)
            request = {
                "model": self.args.model,
                "messages": api_messages,
                "max_tokens": max(1, max_tokens),
                "thinking": {
                    "type": "disabled" if self.args.thinking == "disabled" else "adaptive"
                },
            }
            if system:
                request["system"] = system
            # The Messages API spells it `stop_sequences`. Without this the
            # anthropic arm silently reverts to the pre-fix P2 behaviour (the
            # whole batched plan generated, all but one call discarded).
            if params.get("stop"):
                request["stop_sequences"] = list(params["stop"])
            if self.args.prompt_cache:
                request["cache_control"] = {"type": "ephemeral"}
        elif self.args.api_protocol == "responses":
            # NOTE: the Responses API has no stop-sequence parameter, so a loop
            # that relies on `stop` (data_eng_bench: one tool call per message)
            # cannot be enforced at decode on this arm and reverts to
            # generate-the-whole-plan-and-discard-it. Use --api-protocol chat
            # for those loops. See docs/DATA_ENG_BENCH_ENVIRONMENT.md §4.1.
            request = {
                "model": self.args.model,
                "input": messages,
                "max_output_tokens": max(1, max_tokens),
                "reasoning": {"effort": self.args.reasoning_effort},
                "store": False,
            }
        else:
            token_parameter = "max_completion_tokens" if self.args.provider == "openai" else "max_tokens"
            request = {
                "model": self.args.model,
                "messages": messages,
                token_parameter: max(1, max_tokens),
                "temperature": self.args.temperature,
                "top_p": self.args.top_p,
            }
            if self.args.provider == "openai":
                request["reasoning_effort"] = self.args.reasoning_effort
            elif self.args.provider == "openrouter":
                request["extra_body"] = _openrouter_extra_body(self.args)
            else:
                request["extra_body"] = {"thinking": {"type": self.args.thinking}}
            chat_template_thinking = getattr(self.args, "chat_template_enable_thinking", "auto")
            if chat_template_thinking != "auto" and self.args.provider != "openrouter":
                request.setdefault("extra_body", {})["chat_template_kwargs"] = {
                    "enable_thinking": chat_template_thinking == "enabled"
                }
            if self.context.data_parallel_rank is not None:
                request["extra_headers"] = {
                    "X-data-parallel-rank": str(self.context.data_parallel_rank)
                }
            # "stop" is part of the protocol for loops that port an upstream
            # agent verbatim (DABstep passes ["<end_code>", "Observation:"],
            # exactly what smolagents' LiteLLMModel sends).
            for key in ("temperature", "top_p", "stop"):
                if params.get(key) is not None:
                    request[key] = params[key]

        call_number = self.calls + 1
        if getattr(self.args, "api_call_logging", True):
            print(
                json.dumps(
                    {
                        "dab_api_call": "start",
                        "call": call_number,
                        "model": self.args.model,
                        "message_count": len(messages),
                        "max_tokens": max_tokens,
                        "api_protocol": self.args.api_protocol,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        started = time.perf_counter()
        response = None
        attempt = 0
        outage_started = None
        while True:
            try:
                if self.args.provider == "anthropic":
                    response = await self.client.messages.create(**request)
                elif self.args.api_protocol == "responses":
                    response = await self.client.responses.create(**request)
                else:
                    response = await self.client.chat.completions.create(**request)
                    if self.args.provider == "openrouter":
                        # OpenRouter can answer 200 with an error body / no choices when the
                        # upstream provider fails mid-request: treat it as retryable.
                        error = getattr(response, "error", None) or (getattr(response, "model_extra", None) or {}).get("error")
                        if error or not getattr(response, "choices", None):
                            raise RuntimeError(f"openrouter upstream error: {str(error)[:300]}")
                        if self.args.thinking != "enabled":
                            # Provider-side tool parsers can strip the tool-call text from content.
                            # With thinking off, billed completion tokens must be visible as content.
                            _text = response.choices[0].message.content or ""
                            _billed = int(getattr(getattr(response, "usage", None), "completion_tokens", 0) or 0)
                            if _billed >= 32:
                                _seen = len(_normalize_token_ids(self.context.tokenizer.encode(_text, add_special_tokens=False)))
                                if _seen < 0.6 * _billed:
                                    self.stripped_responses += 1
                                    _prov = (getattr(response, "model_extra", None) or {}).get("provider")
                                    raise RuntimeError(
                                        f"openrouter content stripped by provider {_prov}: billed {_billed} tokens, visible {_seen}"
                                    )
                break
            except Exception as exc:
                # A model server that is restarting (connection refused/reset) is an OUTAGE, not a bad
                # request: wait it out (up to --api-outage-wait seconds) without consuming retries, so a
                # 2-minute vLLM reload does not kill every in-flight episode.
                if type(exc).__name__ in ("APIConnectionError", "ConnectError", "ConnectionError"):
                    outage_started = outage_started or time.perf_counter()
                    if time.perf_counter() - outage_started < float(getattr(self.args, "api_outage_wait", 900.0)):
                        if getattr(self.args, "api_call_logging", True):
                            print(json.dumps({"dab_api_call": "outage_wait", "call": call_number,
                                              "waited_sec": round(time.perf_counter() - outage_started, 1)}), flush=True)
                        await asyncio.sleep(10.0 + random.random() * 5.0)
                        continue
                if attempt >= self.args.api_retries:
                    raise
                attempt += 1
                # Exponential backoff with full jitter (OpenRouter docs: back off on 429s).
                # 429s get a longer ceiling than transient 5xx/network faults.
                status_code = getattr(exc, "status_code", None)
                cap = 90.0 if status_code == 429 else 30.0
                delay = min(cap, random.uniform(1.0, float(2**attempt) + 1.0))
                response_headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
                # OpenRouter 429 responses carry Retry-After (seconds) when every provider gave a
                # hint, and X-RateLimit-Reset (unix epoch, ms or s) for platform limits.
                retry_after = response_headers.get("retry-after")
                reset_at = response_headers.get("x-ratelimit-reset")
                try:
                    if retry_after is not None:
                        try:
                            retry_secs = float(retry_after)
                        except ValueError:  # RFC 7231 allows an HTTP-date
                            from email.utils import parsedate_to_datetime

                            retry_secs = parsedate_to_datetime(str(retry_after)).timestamp() - time.time()
                        delay = max(delay, min(180.0, max(0.0, retry_secs) + random.random()))
                    elif reset_at is not None:
                        reset_val = float(reset_at)
                        if reset_val > 1e11:  # milliseconds since epoch
                            reset_val /= 1000.0
                        wait = reset_val - time.time()
                        if 0 < wait <= 180.0:
                            delay = max(delay, wait + random.random())
                except (TypeError, ValueError):
                    pass
                if getattr(self.args, "api_call_logging", True):
                    print(
                        json.dumps(
                            {
                                "dab_api_call": "retry",
                                "call": call_number,
                                "attempt": attempt,
                                "error_type": type(exc).__name__,
                                "status_code": getattr(exc, "status_code", None),
                                "delay_sec": round(delay, 3),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                await asyncio.sleep(delay)
        elapsed = time.perf_counter() - started

        if self.args.provider == "anthropic":
            content = "".join(
                str(getattr(block, "text", "") or "")
                for block in response.content
                if getattr(block, "type", None) == "text"
            )
        elif self.args.api_protocol == "responses":
            content = response.output_text or ""
        else:
            content = response.choices[0].message.content or ""
        token_ids = self.context.tokenizer.encode(content, add_special_tokens=False)
        token_ids = _normalize_token_ids(token_ids)
        usage = getattr(response, "usage", None)
        uncached_prompt_tokens = int(
            getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0) or 0
        )
        input_details = getattr(usage, "prompt_tokens_details", None) or getattr(usage, "input_tokens_details", None)
        cached_prompt_tokens = int(getattr(input_details, "cached_tokens", 0) or 0)
        cache_write_tokens = int(getattr(input_details, "cache_write_tokens", 0) or 0)
        if self.args.provider == "anthropic":
            cached_prompt_tokens = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
            cache_write_tokens = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        # OpenAI's input_tokens/prompt_tokens already includes cached input,
        # whereas Anthropic reports cache reads and writes in separate fields.
        prompt_tokens = uncached_prompt_tokens
        if self.args.provider == "anthropic":
            prompt_tokens += cached_prompt_tokens + cache_write_tokens
        completion_tokens = int(getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0) or 0)
        output_details = getattr(usage, "completion_tokens_details", None) or getattr(
            usage, "output_tokens_details", None
        )
        reasoning_tokens = int(getattr(output_details, "reasoning_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens
        call_cost_usd = 0.0
        served_by = ""
        if self.args.provider == "openrouter":
            usage_extra = getattr(usage, "model_extra", None) or {}
            try:
                call_cost_usd = float(getattr(usage, "cost", None) or usage_extra.get("cost") or 0.0)
            except (TypeError, ValueError):
                call_cost_usd = 0.0
            served_by = str(
                getattr(response, "provider", None)
                or (getattr(response, "model_extra", None) or {}).get("provider")
                or ""
            )
            self.cost_usd += call_cost_usd
            if served_by:
                self.served_by[served_by] = self.served_by.get(served_by, 0) + 1
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.cached_prompt_tokens += cached_prompt_tokens
        self.cache_write_tokens += cache_write_tokens
        self.completion_tokens += completion_tokens
        self.reasoning_tokens += reasoning_tokens
        self.total_tokens += total_tokens
        if getattr(self.args, "api_call_logging", True):
            print(
                json.dumps(
                    {
                        "dab_api_call": "finish",
                        "call": call_number,
                        "elapsed_sec": round(elapsed, 3),
                        "content_chars": len(content),
                        "prompt_tokens": prompt_tokens,
                        "cached_prompt_tokens": cached_prompt_tokens,
                        "cache_write_tokens": cache_write_tokens,
                        "completion_tokens": completion_tokens,
                        "reasoning_tokens": reasoning_tokens,
                        "total_tokens": total_tokens,
                        **({"cost_usd": call_cost_usd, "served_by": served_by} if self.args.provider == "openrouter" else {}),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

        return Completion(
            content=content,
            token_ids=token_ids,
            log_probs=[0.0] * len(token_ids),
            metrics={"generate_sequences": elapsed, "num_preempted": -1},
            extra_fields={
                "api_calls": 1,
                "api_prompt_tokens": prompt_tokens,
                "api_cached_prompt_tokens": cached_prompt_tokens,
                "api_cache_write_tokens": cache_write_tokens,
                "api_completion_tokens": completion_tokens,
                "api_reasoning_tokens": reasoning_tokens,
                "api_total_tokens": total_tokens,
            },
        )

    def usage(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "served_by": dict(self.served_by),
            "stripped_responses": self.stripped_responses,
        }


def _csv(value: str | None) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _openrouter_extra_body(args: argparse.Namespace) -> dict[str, Any]:
    """OpenRouter-only request fields: reasoning toggle, provider routing, billed-cost reporting.

    Open-weight models are served by several upstream providers at different precisions
    (bf16/fp8/fp4); pin the precision (default bf16) so an API baseline measures the same
    weights the local vLLM eval does.
    """
    routing: dict[str, Any] = {"allow_fallbacks": bool(args.openrouter_allow_fallbacks)}
    order = _csv(args.openrouter_provider_order)
    if order:
        routing["order"] = order
    only = _csv(args.openrouter_provider_only)
    if only:
        routing["only"] = only
    ignore = _csv(args.openrouter_provider_ignore)
    if ignore:
        routing["ignore"] = ignore
    quantizations = _csv(args.openrouter_quantizations)
    if quantizations:
        routing["quantizations"] = quantizations
    if args.openrouter_data_collection != "unset":
        routing["data_collection"] = args.openrouter_data_collection
    if args.thinking == "enabled":
        reasoning: dict[str, Any] = {"enabled": True}
        if args.reasoning_effort not in ("none",):
            reasoning["effort"] = "high" if args.reasoning_effort in ("xhigh", "max") else args.reasoning_effort
    else:
        reasoning = {"enabled": False}
    return {"reasoning": reasoning, "provider": routing, "usage": {"include": True}}


_METRIC_PREFIXES = (
    "data_agent_bench/",
    "ade_bench/",
    "dacomp/",
    "spider2_dbt/",
    "data_eng_bench/",
    "dabstep/",
)

# Official headline metric per benchmark: (name, reward_extra_info key).
# ``None`` key means the rollout reward_score already is the official metric.
_OFFICIAL_METRICS = {
    "data_agent_bench/": ("accuracy", None),
    "ade_bench/": ("resolved_rate", "ade_bench/is_resolved"),
    "dacomp/": ("official_score", "dacomp/reward_raw_official"),
    "spider2_dbt/": ("pass_rate", "spider2_dbt/passed"),
    # data-eng-bench's official score: upstream writes 1 to
    # /logs/verifier/reward.txt only when every test passed and none skipped,
    # and the leaderboard micro-averages that binary over all task x trial pairs.
    "data_eng_bench/": ("resolved_rate", "data_eng_bench/is_resolved"),
    "dabstep/": ("accuracy", "dabstep/passed"),
}

# N9: --agent-loop -> metric prefix, so `_summarize` knows which benchmark a run
# WAS even when every task errored and no result carries a `benchmark_prefix`.
_LOOP_METRIC_PREFIX = {
    "ade_bench": "ade_bench/",
    "dacomp_de": "dacomp/",
    "spider2_dbt": "spider2_dbt/",
    "data_eng_bench": "data_eng_bench/",
    "dabstep": "dabstep/",
    "session_prompt": "data_agent_bench/",
}

# Benchmarks whose official metric is a per-LEVEL accuracy over EVERY task,
# not a mean over the tasks that happened to finish. Upstream DABstep
# (`leaderboard.py:258-305`) reports ONLY `Easy Level Accuracy (%)` and
# `Hard Level Accuracy (%)`, each an unweighted mean over all ground-truth
# tasks at that level, and a missing task makes the submission invalid
# (`utils.py:41-42` raises KeyError). A mean over completed tasks silently
# drops every errored one, which flatters the score exactly when the harness
# is misbehaving. Value: (level_field, extra keys to split the same way).
_LEVEL_SPLIT_METRICS = {
    "dabstep/": ("official_value", "strict_value"),
}


# Defined in agents/dabstep_sandboxed/official_metric.py so this driver and
# scripts/dabstep/score_upstream_answers.py (which scores the PRISTINE upstream
# harness's answers.jsonl) can never disagree about what the metric IS.
from agents.dabstep_sandboxed.official_metric import (  # noqa: E402
    level_split_official as _level_split_official,
)


def _official_metric(prefix: str, metrics: dict[str, Any], reward_score: float) -> tuple[str, float]:
    name, key = _OFFICIAL_METRICS.get(prefix, ("accuracy", None))
    if key is None:
        return name, float(reward_score)
    return name, float(metrics.get(key, 0.0) or 0.0)


def _metric_prefix(metrics: dict[str, Any]) -> str:
    """Pick the benchmark metric namespace present in reward_extra_info.

    Defaults to the DAB prefix so DAB result extraction stays byte-identical.
    """
    for prefix in _METRIC_PREFIXES:
        if any(name.startswith(prefix) for name in metrics):
            return prefix
    return _METRIC_PREFIXES[0]


def _select_solve_output(output: Any) -> Any:
    if not isinstance(output, list):
        return output
    for item in reversed(output):
        extra_fields = getattr(item, "extra_fields", {}) or {}
        metrics = extra_fields.get("reward_extra_info", {})
        if metrics.get("data_agent_bench/agent_stage") == "solve":
            return item
    return output[-1]


def _task_key(row: dict[str, Any], index: int) -> str:
    extra = row.get("extra_info") or {}
    task_id = str(extra.get("task_id") or "").strip()
    if task_id and extra.get("query_id") is None:
        # ade_bench/dacomp/spider2_dbt rows carry a task_id instead of
        # dataset/query_id; DAB keys stay byte-identical.
        return f"{index:03d}_{re.sub(r'[^A-Za-z0-9._-]+', '_', task_id)}"
    dataset = str(extra.get("dataset") or row.get("type") or "unknown")
    query_id = int(extra.get("query_id") or 0)
    return f"{index:03d}_{dataset}_query{query_id}"


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


async def _evaluate_one(
    args: argparse.Namespace,
    tokenizer: Any,
    api_client: Any,
    row: dict[str, Any],
    index: int,
) -> dict[str, Any]:
    if args.agent_loop == "session_prompt":
        from agents.data_agent_bench_session_prompt.agent import agent_loop
    elif args.agent_loop == "ade_bench":
        from agents.ade_bench_sandboxed.agent import agent_loop
    elif args.agent_loop == "dacomp_de":
        from agents.dacomp_sandboxed.agent import agent_loop
    elif args.agent_loop == "spider2_dbt":
        from agents.spider2_dbt_sandboxed.agent import agent_loop
    elif args.agent_loop == "data_eng_bench":
        from agents.data_eng_bench_sandboxed.agent import agent_loop
    elif args.agent_loop == "dabstep":
        from agents.dabstep_sandboxed.agent import agent_loop
    else:
        from agents.data_agent_bench_sandboxed.agent_altimate import agent_loop

    key = _task_key(row, index)
    result_path = Path(args.output_dir) / "results" / f"{key}.json"
    if args.resume and result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    data_parallel_size = int(getattr(args, "data_parallel_size", 1))
    data_parallel_rank = index % data_parallel_size if data_parallel_size > 1 else None
    context = ApiTaskContext(args, tokenizer, api_client, data_parallel_rank=data_parallel_rank)
    started = time.time()
    try:
        output = _select_solve_output(await agent_loop(row, context))
        extra_fields = getattr(output, "extra_fields", {}) or {}
        metrics = extra_fields.get("reward_extra_info", {}) or {}
        prefix = _metric_prefix(metrics)
        result = {
            "key": key,
            "index": index,
            "dataset": (row.get("extra_info") or {}).get("dataset", row.get("type")),
            "query_id": (row.get("extra_info") or {}).get("query_id"),
            "reward_score": float(getattr(output, "reward_score", 0.0) or 0.0),
            "is_valid": int(metrics.get(f"{prefix}is_valid", 0) or 0),
            "reward_reason": next(
                (
                    name.rsplit("/", 1)[-1]
                    for name, value in metrics.items()
                    if name.startswith(f"{prefix}reward_reason/") and value
                ),
                "unknown",
            ),
            "duration_sec": round(time.time() - started, 3),
            "tool_calls": int(metrics.get(f"{prefix}tool_calls", 0) or 0),
            "tool_errors": int(metrics.get(f"{prefix}tool_errors", 0) or 0),
            "tool_timeouts": int(metrics.get(f"{prefix}tool_timeouts", 0) or 0),
            "parse_errors": int(metrics.get(f"{prefix}parse_errors", 0) or 0),
            "answered": int(metrics.get(f"{prefix}answered", 0) or 0),
            "terminate_reason": next(
                (
                    name.removeprefix(f"{prefix}terminated_")
                    for name, value in metrics.items()
                    if name.startswith(f"{prefix}terminated_") and value
                ),
                # The benchmark loops report a plain string instead of the
                # DAB-style terminated_* one-hot flags.
                str(metrics.get(f"{prefix}terminate_reason") or "unknown"),
            ),
            "turns": int(metrics.get(f"{prefix}turns", 0) or 0),
            "api_usage": context.llm_client.usage(),
            "error": None,
        }
        result["benchmark_prefix"] = prefix
        official_name, official_value = _official_metric(
            prefix, metrics, result["reward_score"]
        )
        result["official_metric"] = official_name
        result["official_value"] = official_value
        if prefix in _LEVEL_SPLIT_METRICS:
            result["strict_value"] = float(metrics.get(f"{prefix}strict_passed", 0.0) or 0.0)
            result["scored"] = int(metrics.get(f"{prefix}scored", 0) or 0)
            result["infra_errors"] = int(metrics.get(f"{prefix}infra_errors", 0) or 0)
            result["context_full"] = int(metrics.get(f"{prefix}context_full", 0) or 0)
            result["obs_truncated"] = int(metrics.get(f"{prefix}obs_truncated", 0) or 0)
            result["steps_used"] = int(metrics.get(f"{prefix}steps_used", 0) or 0)
    except Exception as exc:
        result = {
            "key": key,
            "index": index,
            "dataset": (row.get("extra_info") or {}).get("dataset", row.get("type")),
            "query_id": (row.get("extra_info") or {}).get("query_id"),
            "reward_score": 0.0,
            "is_valid": 0,
            "duration_sec": round(time.time() - started, 3),
            "api_usage": context.llm_client.usage(),
            "error": f"{type(exc).__name__}: {exc}",
        }
    # Level/scorability come from the ROW, so an errored task still carries them
    # and can be counted as a 0 in the right denominator.
    extra_info = row.get("extra_info") or {}
    if extra_info.get("level") is not None:
        result.setdefault("level", str(extra_info.get("level") or ""))
    if extra_info.get("task_id") is not None:
        result.setdefault("task_id", str(extra_info.get("task_id")))
    if extra_info.get("scorable") is not None:
        result.setdefault("scorable", bool(extra_info.get("scorable")))
    _write_json_atomic(result_path, result)
    print(json.dumps({"dab_api_eval": result}, ensure_ascii=False), flush=True)
    return result


def _summarize(args: argparse.Namespace, results: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [item for item in results if not item.get("error")]
    passed = sum(float(item.get("reward_score", 0.0)) for item in completed)
    usage_keys = (
        "calls",
        "prompt_tokens",
        "cached_prompt_tokens",
        "cache_write_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "total_tokens",
    )
    usage = {key: sum(int((item.get("api_usage") or {}).get(key, 0)) for item in results) for key in usage_keys}
    billed_cost_usd = sum(float((item.get("api_usage") or {}).get("cost_usd", 0.0) or 0.0) for item in results)
    served_by: dict[str, int] = {}
    for item in results:
        for name, count in ((item.get("api_usage") or {}).get("served_by") or {}).items():
            served_by[name] = served_by.get(name, 0) + int(count)
    uncached_prompt_tokens = max(
        0,
        usage["prompt_tokens"] - usage["cached_prompt_tokens"] - usage["cache_write_tokens"],
    )
    estimated_cost_usd = (
        uncached_prompt_tokens * args.input_price_per_million
        + usage["cached_prompt_tokens"] * args.cached_input_price_per_million
        + usage["cache_write_tokens"] * args.cache_write_price_per_million
        + usage["completion_tokens"] * args.output_price_per_million
    ) / 1_000_000
    agent_loop_path = {
        "session_prompt": "agents.data_agent_bench_session_prompt.agent.agent_loop",
        "ade_bench": "agents.ade_bench_sandboxed.agent.agent_loop",
        "dacomp_de": "agents.dacomp_sandboxed.agent.agent_loop",
        "spider2_dbt": "agents.spider2_dbt_sandboxed.agent.agent_loop",
        "data_eng_bench": "agents.data_eng_bench_sandboxed.agent.agent_loop",
        "dabstep": "agents.dabstep_sandboxed.agent.agent_loop",
    }.get(args.agent_loop, "agents.data_agent_bench_sandboxed.agent_altimate.agent_loop")
    # N9: which benchmark this run WAS, independent of whether any task
    # finished. `benchmark_prefix` is only written on the success path, so an
    # all-errored run used to produce `official: {}` -- no headline metric at
    # all, exactly when the run most needs one. Fall back to the prefix implied
    # by --agent-loop so the block is always emitted, with zeros.
    prefixes = {str(item.get("benchmark_prefix") or "") for item in completed}
    prefixes.discard("")
    if not prefixes:
        prefixes = {p for p in (_LOOP_METRIC_PREFIX.get(args.agent_loop),) if p}
    official_groups: dict[str, list[float]] = {}
    for item in completed:
        metric_name = item.get("official_metric")
        if metric_name:
            official_groups.setdefault(str(metric_name), []).append(
                float(item.get("official_value") or 0.0)
            )
    for prefix in prefixes:
        # Declare the metric even with no samples, so `official.<name>.count`
        # is a reported 0 rather than a missing key.
        official_groups.setdefault(_OFFICIAL_METRICS.get(prefix, ("accuracy", None))[0], [])
    official = {
        metric_name: {
            "mean": (sum(values) / len(values)) if values else 0.0,
            "sum": sum(values),
            "count": len(values),
            # N9: how many tasks are NOT in this mean because they errored.
            "errored": len(results) - len(completed),
        }
        for metric_name, values in official_groups.items()
    }
    # M3 (2026-09-21 audit): `official` above averages over COMPLETED tasks only,
    # so a harness-level failure drops the task out of the denominator entirely
    # and inflates the headline rate. Harbor counts a missing verifier_result as
    # a 0 IN the denominator (harbor/metrics/base.py:14-35, harbor/job.py:1058-1090).
    # Report both, labelled: `official` = mean over completed (what we always
    # reported), `official_all` = Harbor's convention, errored tasks scored 0.
    official_all = {
        metric_name: {
            "mean": (sum(values) / len(results)) if results else 0.0,
            "sum": sum(values),
            "count": len(results),
            "errored_counted_as_zero": len(results) - len(completed),
        }
        for metric_name, values in official_groups.items()
    }
    # Additive: benchmarks whose official metric is a per-level accuracy over
    # every task also get that, computed over ALL rows (errors = 0). `prefixes`
    # is the --agent-loop fallback set built above, so this still fires when
    # NOTHING completed (N9): `_level_split_official` reads `level` off the row,
    # which an errored result also carries.
    for prefix in sorted(p for p in prefixes if p in _LEVEL_SPLIT_METRICS):
        official.update(_level_split_official(results))
    summary = {
        "model": args.model,
        "test_file": args.test_file,
        "task_count": len(results),
        "completed": len(completed),
        "errors": len(results) - len(completed),
        "passed": passed,
        "score": passed / len(completed) if completed else 0.0,
        # Official per-benchmark headline metric(s), averaged over completed
        # tasks: DAB accuracy, ade_bench resolved_rate, dacomp official_score
        # (official CFS / 100), spider2_dbt pass_rate.
        "official": official,
        # Harbor's denominator: every task, errored ones counted as 0.
        "official_all": official_all,
        # Same distinction for the raw reward_score mean.
        "score_all": passed / len(results) if results else 0.0,
        "tool_timeout_tasks": sum(
            int(item.get("tool_timeouts") or 0) > 0 for item in completed
        ),
        "tool_timeouts": sum(int(item.get("tool_timeouts") or 0) for item in completed),
        # Health counters: a non-zero entry here means the harness misbehaved,
        # not that the policy answered badly. Reported unconditionally so "all
        # zero" is a checkable claim rather than an absence of evidence.
        "health": {
            name: sum(int(item.get(name) or 0) for item in completed)
            for name in ("infra_errors", "context_full", "obs_truncated")
        },
        "api_usage": usage,
        "estimated_cost_usd": round(estimated_cost_usd, 8),
        # Provider-reported billed cost and upstream serving providers (OpenRouter only; 0/{} otherwise).
        # Episodes the loop ended on an infrastructure fault (wrong/absent sandbox profile, dead
        # trial, capacity refusal ...). They are "completed" with reward 0, so without this count a
        # misrouted run looks like a clean 0 % — treat any non-zero value as an INVALID run.
        "fatal_episodes": sum(
            1 for item in results if str(item.get("terminate_reason") or "").startswith("fatal_error")
        ),
        "billed_cost_usd": round(billed_cost_usd, 6),
        "served_by": served_by,
        "stripped_responses": sum(int((item.get("api_usage") or {}).get("stripped_responses", 0) or 0) for item in results),
        "pricing_usd_per_million_tokens": {
            "input": args.input_price_per_million,
            "cached_input": args.cached_input_price_per_million,
            "cache_write": args.cache_write_price_per_million,
            "output": args.output_price_per_million,
        },
        "settings": {
            "agent_loop": agent_loop_path,
            "agent_loop_variant": args.agent_loop,
            "variant": "altimate_noctx",
            "prompt_length": args.prompt_length,
            "response_length": args.response_length,
            "max_iterations": args.max_iterations,
            "max_function_calls_per_turn": args.max_function_calls_per_turn,
            "max_single_observation_chars": args.max_single_observation_chars,
            "max_turn_observation_chars": args.max_turn_observation_chars,
            "large_preview_chars": args.large_preview_chars,
            "large_preview_rows": args.large_preview_rows,
            "max_tokens_per_call": args.max_tokens_per_call,
            "temperature": None if args.provider == "anthropic" else args.temperature,
            "top_p": None if args.provider == "anthropic" else args.top_p,
            "thinking": args.thinking,
            "chat_template_enable_thinking": getattr(args, "chat_template_enable_thinking", "auto"),
            "provider": args.provider,
            "api_protocol": args.api_protocol,
            "reasoning_effort": args.reasoning_effort,
            "concurrency": args.concurrency,
            "data_parallel_size": int(getattr(args, "data_parallel_size", 1)),
            "api_timeout": args.api_timeout,
            "api_retries": args.api_retries,
            "api_call_logging": args.api_call_logging,
            "prompt_cache": bool(getattr(args, "prompt_cache", False)),
            "lightweight_runtime": bool(getattr(args, "lightweight_runtime", False)),
            "tokenizer_backend": getattr(args, "resolved_tokenizer_backend", None),
            "base_url": args.base_url,
            # Provenance: run_bench_eval_api.sh forwards the operator's DABSTEP_*
            # shell environment into the loop, so a stale DABSTEP_MAX_STEPS could
            # change eval constraints with nothing in the summary to show it.
            "benchmark_env": {
                name: value for name, value in sorted(os.environ.items())
                if name.startswith(("DABSTEP_", "SPIDER2_", "ADE_BENCH_", "DACOMP_"))
                and "TOKEN" not in name and "KEY" not in name and "SECRET" not in name
            },
        },
    }
    if args.provider == "codex" and args.model in CODEX_CREDIT_RATES:
        rates = CODEX_CREDIT_RATES[args.model]
        credit_components = {
            "noncached_input": uncached_prompt_tokens * rates["input"] / 1_000_000,
            "cached_input": usage["cached_prompt_tokens"]
            * rates["cached_input"]
            / 1_000_000,
            "output": usage["completion_tokens"] * rates["output"] / 1_000_000,
        }
        summary["codex_credit_estimate"] = {
            "credits": round(sum(credit_components.values()), 6),
            "components": {
                key: round(value, 6) for key, value in credit_components.items()
            },
            "rates_per_million_tokens": rates,
            "rate_card_date": "2026-07-28",
            "rate_card_source": "https://learn.chatgpt.com/docs/pricing#what-are-tokens-and-credits",
        }
    return summary


async def _run(args: argparse.Namespace) -> int:
    args.base_url = _resolve_base_url(args.provider, args.base_url)

    if args.provider == "codex":
        api_key = "codex-chatgpt-auth"
        if args.api_protocol != "responses":
            raise ValueError("Codex provider requires --api-protocol responses")
    elif args.provider == "openai":
        api_key = _secret_from_env("OPENAI_API_KEY", "OPENAI_API_KEY_FILE")
    elif args.provider == "anthropic":
        api_key = _secret_from_env("ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY_FILE")
    elif args.provider == "openrouter":
        api_key = _secret_from_env("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_FILE") or _secret_from_env(
            "HUB_API_KEY", "HUB_API_KEY_FILE"
        )
        if args.api_protocol != "chat":
            raise ValueError("OpenRouter provider requires --api-protocol chat")
    else:
        api_key = _secret_from_env("ZAI_API_KEY", "ZAI_API_KEY_FILE")
    if not api_key:
        raise RuntimeError(f"{args.provider} API key is required")
    if not os.environ.get("SANDBOX_API_TOKEN"):
        sandbox_token = _secret_from_env("SANDBOX_API_TOKEN", "SANDBOX_API_TOKEN_FILE")
        if sandbox_token:
            os.environ["SANDBOX_API_TOKEN"] = sandbox_token

    output_dir = Path(args.output_dir)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)
    os.environ["DATA_AGENT_BENCH_ROOT"] = args.bench_root
    os.environ["DAB_SANDBOX_URL"] = args.sandbox_url
    os.environ["SANDBOX_MANAGER_URL"] = args.sandbox_url
    os.environ["DAB_AGENT_LOOP_VARIANT"] = "altimate_noctx"
    os.environ["DAB_AUTO_CONTEXT_MODE"] = "none"
    os.environ["DAB_MAX_ITERATIONS"] = str(args.max_iterations)
    os.environ["DAB_MAX_FUNCTION_CALLS_PER_TURN"] = str(args.max_function_calls_per_turn)
    os.environ["DAB_MAX_SINGLE_OBSERVATION_CHARS"] = str(args.max_single_observation_chars)
    os.environ["DAB_MAX_TURN_OBSERVATION_CHARS"] = str(args.max_turn_observation_chars)
    os.environ["DAB_LARGE_PREVIEW_CHARS"] = str(args.large_preview_chars)
    os.environ["DAB_LARGE_PREVIEW_ROWS"] = str(args.large_preview_rows)
    os.environ["DAB_TRAJECTORY_TRACE_PATH"] = str(output_dir / "agent_trajectories.jsonl")
    for trace_env in (
        "ADE_TRAJECTORY_TRACE_PATH",
        "DACOMP_TRAJECTORY_TRACE_PATH",
        "SPIDER2_TRAJECTORY_TRACE_PATH",
        # Without this, a data-eng-bench API eval wrote NO trajectories unless
        # DEB_TRAJECTORY_TRACE_PATH happened to be exported by hand — and every
        # baseline needs its trajectories kept for the failure analysis.
        "DEB_TRAJECTORY_TRACE_PATH",
        "DABSTEP_TRAJECTORY_TRACE_PATH",
    ):
        os.environ.setdefault(trace_env, str(output_dir / "agent_trajectories.jsonl"))

    if args.lightweight_runtime:
        _enable_lightweight_agent_runtime()
        tokenizer = _make_lightweight_tokenizer(args)
        test_path = Path(args.test_file)
        if test_path.suffix == ".jsonl":
            rows = [
                json.loads(line)
                for line in test_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            import pandas as pd

            rows = pd.read_parquet(test_path).to_dict(orient="records")
    else:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
        args.resolved_tokenizer_backend = "transformers"
        dataset = load_dataset("parquet", data_files=args.test_file, split="train")
        rows = [dict(dataset[index]) for index in range(len(dataset))]
    if args.limit is not None:
        rows = rows[: args.limit]

    if args.provider == "codex":
        api_client = CodexExecResponsesClient(args)
    elif args.provider == "anthropic":
        from anthropic import AsyncAnthropic

        api_client = AsyncAnthropic(
            api_key=api_key,
            base_url=args.base_url,
            timeout=args.api_timeout,
            max_retries=0,
        )
    else:
        from openai import AsyncOpenAI

        api_client = AsyncOpenAI(
            api_key=api_key,
            base_url=args.base_url,
            timeout=args.api_timeout,
            max_retries=0,
        )
    semaphore = asyncio.Semaphore(args.concurrency)

    async def guarded(row: dict[str, Any], index: int) -> dict[str, Any]:
        async with semaphore:
            return await _evaluate_one(args, tokenizer, api_client, row, index)

    # N9: `return_exceptions=True`. `_evaluate_one` catches everything it can,
    # but a failure OUTSIDE its try (the semaphore, the result write, a
    # CancelledError from the transport) used to abort the whole gather and
    # destroy every other task's result. Now one bad task costs one row.
    raw_results = await asyncio.gather(
        *(guarded(row, index) for index, row in enumerate(rows)),
        return_exceptions=True,
    )
    results: list[dict[str, Any]] = []
    for index, item in enumerate(raw_results):
        if isinstance(item, dict):
            results.append(item)
            continue
        extra_info = (rows[index].get("extra_info") or {}) if index < len(rows) else {}
        record = {
            "key": _task_key(rows[index], index) if index < len(rows) else f"{index:03d}_unknown",
            "index": index,
            "dataset": extra_info.get("dataset"),
            "query_id": extra_info.get("query_id"),
            "reward_score": 0.0,
            "is_valid": 0,
            "duration_sec": 0.0,
            "api_usage": {},
            "error": f"{type(item).__name__}: {item}",
        }
        for field in ("level", "task_id", "scorable"):
            if extra_info.get(field) is not None:
                record[field] = extra_info.get(field)
        _write_json_atomic(output_dir / "results" / f"{record['key']}.json", record)
        print(json.dumps({"dab_api_eval": record}, ensure_ascii=False), flush=True)
        results.append(record)
    summary = _summarize(args, results)
    _write_json_atomic(output_dir / "summary.json", summary)
    print(json.dumps({"dab_api_eval_summary": summary}, ensure_ascii=False), flush=True)
    if summary.get("fatal_episodes"):
        print(
            f"[eval] WARNING: {summary['fatal_episodes']}/{len(results)} episodes ended on an infrastructure "
            "fault (terminate_reason fatal_error:*) — this run is NOT a valid measurement.",
            flush=True,
        )
    await api_client.close()
    return 0 if not summary["errors"] else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--bench-root", required=True)
    parser.add_argument("--sandbox-url", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--agent-loop",
        choices=[
            "altimate",
            "session_prompt",
            "ade_bench",
            "dacomp_de",
            "spider2_dbt",
            "data_eng_bench",
            "dabstep",
        ],
        default="altimate",
    )
    parser.add_argument("--model", default="glm-5.2")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Defaults to the official endpoint selected by --provider.",
    )
    parser.add_argument(
        "--provider",
        choices=["zai", "openai", "anthropic", "codex", "openrouter"],
        default="zai",
    )
    parser.add_argument(
        "--openrouter-quantizations",
        default="",
        help="Comma list of allowed upstream precisions (OpenRouter provider.quantizations); empty = any. "
        "For qwen/qwen3.5-9b the only bf16 upstream that returns tool-call text intact is Parasail.",
    )
    parser.add_argument(
        "--openrouter-provider-ignore",
        default="DeepInfra,Venice",
        help="Comma list of upstream providers never to use. DeepInfra and Venice run a server-side tool-call "
        "parser that STRIPS the model's <function=...> text out of message.content (tokens billed, content "
        "empty, tool_calls null; measured 2026-09-21), which silently breaks every XML-tool loop in this repo.",
    )
    parser.add_argument("--openrouter-provider-order", default="", help="Comma list: preferred upstream providers, in order.")
    parser.add_argument("--openrouter-provider-only", default="", help="Comma list: restrict to these upstream providers.")
    parser.add_argument("--openrouter-allow-fallbacks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--openrouter-data-collection", choices=["unset", "allow", "deny"], default="unset")
    parser.add_argument("--api-protocol", choices=["chat", "responses", "messages"], default="chat")
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh", "max"],
        default="medium",
    )
    parser.add_argument("--prompt-length", type=int, default=16384)
    parser.add_argument("--response-length", type=int, default=49152)
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument("--max-function-calls-per-turn", type=int, default=10)
    parser.add_argument("--max-single-observation-chars", type=int, default=24000)
    parser.add_argument("--max-turn-observation-chars", type=int, default=48000)
    parser.add_argument("--large-preview-chars", type=int, default=16000)
    parser.add_argument("--large-preview-rows", type=int, default=12)
    parser.add_argument("--max-tokens-per-call", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.1)
    parser.add_argument("--thinking", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument(
        "--prompt-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the provider's automatic prompt cache when supported.",
    )
    parser.add_argument(
        "--chat-template-enable-thinking",
        choices=["auto", "enabled", "disabled"],
        default="auto",
        help="Optionally pass enable_thinking through an OpenAI-compatible server's chat-template kwargs.",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--data-parallel-size",
        type=int,
        default=1,
        help="Pin each task to index modulo this many vLLM DP ranks for prefix-cache locality.",
    )
    parser.add_argument("--api-timeout", type=float, default=600.0)
    parser.add_argument("--api-retries", type=int, default=4)
    parser.add_argument("--api-outage-wait", type=float, default=900.0,
                        help="Seconds to keep waiting on connection-refused/reset (server restart) before failing the call.")
    parser.add_argument(
        "--codex-bin",
        type=Path,
        default=Path("codex"),
        help="ChatGPT-authenticated Codex CLI used by --provider codex.",
    )
    parser.add_argument("--input-price-per-million", type=float, default=0.0)
    parser.add_argument("--cached-input-price-per-million", type=float, default=0.0)
    parser.add_argument("--cache-write-price-per-million", type=float, default=0.0)
    parser.add_argument("--output-price-per-million", type=float, default=0.0)
    parser.add_argument("--api-call-logging", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--lightweight-runtime",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run the same DAB agent loop without importing VERL/Ray/Torch training types.",
    )
    parser.add_argument(
        "--lightweight-tokenizer-backend",
        choices=["auto", "json_bpe", "character"],
        default="auto",
        help=(
            "Local context accounting for --lightweight-runtime. auto prefers a "
            "local tokenizer.json and emits a warning before character fallback."
        ),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
