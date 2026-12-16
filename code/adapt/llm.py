"""Chat client for the pipeline's models.

Same OpenRouter conventions as `scripts/eval_dab_api_model.py` (thinking off via
`reasoning.enabled=false`, explicit provider `order`/`ignore` routing so an
open-weight model is not silently served at a different precision, billed cost
reported back through `usage.include`, exponential backoff with full jitter and
`Retry-After` handling). Kept separate from that script because the pipeline
needs a plain "one prompt in, one string out" surface and per-stage spend
accounting, not the evaluation loop's trajectory bookkeeping.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

#: Provider routing for open-weight models (see the run config for why these).
DEFAULT_PROVIDER_ORDER = ("Parasail", "Together", "SiliconFlow")
DEFAULT_PROVIDER_IGNORE = ("DeepInfra", "Venice", "Darkbloom")


#: How long a CONNECTION failure is tolerated before an episode is declared an
#: infra fault. A shared endpoint that is restarting takes minutes to load its
#: weights, and during that window every request is refused instantly — so a
#: retry policy built for rate limits (six tries, seconds apart) burns through
#: its budget in under a minute and reports a dead endpoint. This budget is
#: separate from `retries` and is measured in wall clock, because the thing
#: being waited for is a model loading, not a queue draining.
CONNECT_RETRY_SECONDS = float(os.environ.get("ADAPT_CONNECT_RETRY_SECONDS", "300"))


def _is_connection_error(exc: BaseException) -> bool:
    """A refused/reset/unreachable socket, as opposed to an API-level error."""
    name = type(exc).__name__
    if name in ("APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout"):
        return True
    text = str(exc).lower()
    return any(
        s in text
        for s in ("connection error", "connection refused", "connection reset",
                  "all connection attempts failed", "temporary failure in name resolution")
    )


#: the two backends a model can be served from. They are never mixed inside one
#: comparison: an arm is entirely hosted or entirely local, because the two do
#: not produce the same distribution and a mixed comparison measures the mixture.
BACKENDS = ("hosted", "local")


def _base_url(backend: str) -> str:
    if backend == "local":
        return (
            os.environ.get("LOCAL_BASE_URL", "").strip()
            or "http://127.0.0.1:18200/v1"
        )
    return (
        os.environ.get("OPENROUTER_BASE_URL", "").strip()
        or os.environ.get("HUB_BASE_URL", "").strip()
        or "https://openrouter.ai/api/v1"
    )


def _api_key(backend: str) -> str:
    if backend == "local":
        key = os.environ.get("LOCAL_API_KEY", "").strip() or "local-vllm"
        return key
    key = (
        os.environ.get("OPENROUTER_API_KEY", "").strip()
        or os.environ.get("HUB_API_KEY", "").strip()
    )
    if not key:
        raise RuntimeError("no OPENROUTER_API_KEY / HUB_API_KEY in the environment")
    return key


@dataclass
class Spend:
    """Per-stage, per-model spend and token accounting."""

    by_stage: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))

    def add(self, stage: str, model: str, cost: float, prompt_tokens: int, completion_tokens: int) -> None:
        row = self.by_stage[f"{stage}|{model}"]
        row["cost_usd"] += cost
        row["prompt_tokens"] += prompt_tokens
        row["completion_tokens"] += completion_tokens
        row["calls"] += 1

    @property
    def total_usd(self) -> float:
        return sum(r["cost_usd"] for r in self.by_stage.values())

    def as_dict(self) -> dict[str, Any]:
        out = {}
        for key, row in self.by_stage.items():
            stage, _, model = key.partition("|")
            out.setdefault(stage, {})[model] = dict(row)
        return {"stages": out, "total_usd": round(self.total_usd, 4)}

    def dump(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.as_dict(), fh, indent=2, sort_keys=True)


class ChatModel:
    """One model id + sampling policy. Async, retrying, cost-accounting."""

    def __init__(
        self,
        model: str,
        *,
        spend: Spend,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 3000,
        retries: int = 6,
        provider_order: tuple[str, ...] = DEFAULT_PROVIDER_ORDER,
        provider_ignore: tuple[str, ...] = DEFAULT_PROVIDER_IGNORE,
        timeout: float = 300.0,
        backend: str = "hosted",
        connect_retry_seconds: float = CONNECT_RETRY_SECONDS,
    ) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
        self.model = model
        self.spend = spend
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.retries = retries
        self.provider_order = provider_order
        self.provider_ignore = provider_ignore
        self.backend = backend
        self.connect_retry_seconds = connect_retry_seconds
        self.client = AsyncOpenAI(
            base_url=_base_url(backend), api_key=_api_key(backend),
            timeout=timeout, max_retries=0,
        )
        self.served_by: dict[str, int] = defaultdict(int)

    def _extra_body(self) -> dict[str, Any]:
        if self.backend == "local":
            # REQUIRED, not cosmetic. This vLLM build derives `enable_thinking`
            # from `reasoning_effort` unless chat_template_kwargs pins it, so a
            # client that omits this silently gets a THINKING model -- a
            # different policy from the one being evaluated. We also send no
            # `reasoning` field at all, so there is nothing for it to derive
            # from. `verify_thinking_off()` checks the result empirically.
            return {"chat_template_kwargs": {"enable_thinking": False}}
        routing: dict[str, Any] = {}
        if self.provider_order:
            routing["order"] = list(self.provider_order)
        if self.provider_ignore:
            routing["ignore"] = list(self.provider_ignore)
        return {
            # thinking OFF: the policy is evaluated with thinking off, and the
            # author is asked for code, not for a monologue.
            "reasoning": {"enabled": False},
            "provider": routing,
            "usage": {"include": True},
        }

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        stage: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
    ) -> str:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "extra_body": self._extra_body(),
        }
        if stop:
            request["stop"] = list(stop)
        if seed is not None:
            request["seed"] = seed
        last: Exception | None = None
        started = time.monotonic()
        connect_waits = 0
        attempt = 0
        while True:
            try:
                response = await self.client.chat.completions.create(**request)
                error = getattr(response, "error", None) or (getattr(response, "model_extra", None) or {}).get("error")
                if error or not getattr(response, "choices", None):
                    raise RuntimeError(f"upstream error: {str(error)[:300]}")
                text = response.choices[0].message.content or ""
                self._account(response, stage)
                return text
            except Exception as exc:  # noqa: BLE001
                last = exc
                # A connection failure is not the same kind of event as an API
                # error: the endpoint may simply be loading. It gets its own
                # wall-clock budget and does not consume `retries`.
                if _is_connection_error(exc):
                    elapsed = time.monotonic() - started
                    if elapsed < self.connect_retry_seconds:
                        connect_waits += 1
                        delay = min(15.0, 1.0 + random.uniform(0.0, float(connect_waits)))
                        await asyncio.sleep(delay)
                        continue
                    raise RuntimeError(
                        f"{self.model}: endpoint unreachable for "
                        f"{elapsed:.0f}s over {connect_waits} attempts: {last}"
                    ) from last
                if attempt >= self.retries:
                    break
                status = getattr(exc, "status_code", None)
                cap = 90.0 if status == 429 else 30.0
                delay = min(cap, random.uniform(1.0, float(2 ** attempt) + 1.0))
                headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
                retry_after = headers.get("retry-after")
                if retry_after is not None:
                    try:
                        delay = max(delay, min(180.0, float(retry_after) + random.random()))
                    except (TypeError, ValueError):
                        pass
                attempt += 1
                await asyncio.sleep(delay)
        raise RuntimeError(f"{self.model}: all {self.retries + 1} attempts failed: {last}") from last

    def _account(self, response: Any, stage: str) -> None:
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        # the local endpoint bills nothing; keep the token accounting either way
        cost = float((getattr(usage, "model_extra", None) or {}).get("cost", 0.0) or 0.0)
        provider = (
            "local"
            if self.backend == "local"
            else ((getattr(response, "model_extra", None) or {}).get("provider") or "?")
        )
        self.served_by[str(provider)] += 1
        self.spend.add(stage, self.model, cost, prompt_tokens, completion_tokens)

    async def verify_thinking_off(self, *, samples: int = 4) -> dict[str, Any]:
        """Prove empirically that this client is not getting a thinking model.

        The failure is silent — a thinking model answers the same questions with
        a different distribution — so it is checked rather than assumed, and the
        result belongs in the run's provenance.
        """
        found = 0
        reasoning_tokens = 0
        texts = []
        for i in range(samples):
            reply = await self.complete(
                [{"role": "user", "content": "Reply with exactly: OK"}],
                stage="probe.thinking",
                max_tokens=64,
                temperature=0.0,
            )
            texts.append(reply[:120])
            if "<think>" in reply or "Thinking Process" in reply:
                found += 1
        return {
            "backend": self.backend,
            "model": self.model,
            "samples": samples,
            "thinking_markers": found,
            "reasoning_tokens": reasoning_tokens,
            "ok": found == 0,
            "sample_texts": texts,
        }


def extract_code(text: str) -> str:
    """Pull the last fenced code block out of a model reply (else the reply).

    Generic: the pipeline asks the author for code in a fence; this is the only
    parsing convention the pipeline imposes on its own models.
    """
    fences: list[str] = []
    lines = text.splitlines()
    inside = False
    buf: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if inside:
                fences.append("\n".join(buf))
                buf = []
                inside = False
            else:
                inside = True
                buf = []
            continue
        if inside:
            buf.append(line)
    if inside and buf:
        fences.append("\n".join(buf))
    return fences[-1].strip() if fences else text.strip()


def extract_json(text: str) -> Any:
    """Pull the first JSON value out of a model reply, tolerating a fence."""
    candidates = []
    fenced = extract_code(text)
    candidates.append(fenced)
    candidates.append(text.strip())
    for cand in candidates:
        cand = cand.strip()
        if cand.startswith("json"):
            cand = cand[4:].strip()
        for opener, closer in (("[", "]"), ("{", "}")):
            start = cand.find(opener)
            end = cand.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(cand[start : end + 1])
                except json.JSONDecodeError:
                    continue
    raise ValueError(f"no JSON value in model reply: {text[:300]!r}")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
