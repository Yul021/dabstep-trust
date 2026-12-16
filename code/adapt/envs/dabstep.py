"""The one environment-specific module.

Everything this package knows about the evaluation environment it is being run
against lives here: the sandbox profile name, the tool name, the timeouts, the
step budget and the shape of the interpreter result dict. `adapt/explore.py`,
`adapt/synth.py`, `adapt/practice.py` and `adapt/distill.py` import nothing from
this file — they receive an `EnvAdapter` and use the base interface only.

The module is exempt from the vocabulary guard *for its own environment name*
(it has to name the profile it opens) and for nothing else: it must not mention
the workspace's subject matter, its file names or its columns, because the
pipeline is supposed to discover those.

A trial gives exactly one thing: a fresh interpreter whose working directory is
a scratch workspace with the shared read-only data directory mounted under it.
The trial container has no network, and the benchmark's questions, answer key
and task files are not mounted into it (`scripts/dabstep/verify_leakage.py`
asserts the container has exactly two mounts). That is why "explore through a
trial" is the only workspace access this pipeline is allowed: the isolation is
the environment's, not ours.
"""
from __future__ import annotations

import asyncio
import os
from typing import Any

from adapt.envs.base import EnvAdapter, Observation, TrialHandle

PROFILE = "dabstep"
TOOL = "dabstep_python"

#: The workspace path inside a trial, relative to the interpreter's cwd.
WORKSPACE_ROOT = os.getenv("ADAPT_WORKSPACE_ROOT", "data/context")

#: Any trial of this profile mounts the SAME shared read-only workspace; the id
#: only selects which (unused here) gold record the server holds. We never call
#: `trial.reward()`, so nothing task-specific is ever resolved, and nothing
#: task-specific is mounted. The default is the id the repo's own parity script
#: uses as its fixture.
TRIAL_TASK_ID = os.getenv("ADAPT_TRIAL_TASK_ID", "5")

EXEC_BUDGET_SECONDS = float(os.getenv("ADAPT_EXEC_BUDGET_SECONDS", "300"))
EXEC_HARD_TIMEOUT_SECONDS = float(os.getenv("ADAPT_EXEC_HARD_TIMEOUT_SECONDS", "360"))
LEASE_SECONDS = float(os.getenv("ADAPT_LEASE_SECONDS", "1800"))

#: The number of actions an evaluation episode is allowed. Stage C practises
#: under exactly this budget.
EVAL_STEP_BUDGET = int(os.getenv("DABSTEP_EVAL_MAX_STEPS") or os.getenv("DABSTEP_MAX_STEPS") or "10")

#: Generic prose handed to the models. It describes HOW to act and WHAT the
#: budgets are. It deliberately does not describe what is in the workspace, nor
#: which calls are legal inside the interpreter: discovering the interpreter's
#: restrictions by hitting them is part of what the pipeline is measuring.
INTERFACE_DESCRIPTION = """\
How you act:

* Each reply contains exactly ONE python code block, fenced with triple \
backticks. That block is executed and you are shown its output; then you reply \
again. Nothing outside the code block is executed.
* The interpreter is PERSISTENT across your steps within a session: variables \
and imports you create in one step are still there in the next one. It is a \
restricted interpreter, not a normal python shell, so some perfectly ordinary \
python will be refused — when that happens, read the error and use a different \
construction rather than repeating yourself.
* You only see what you PRINT. A value left on the last line is not shown to \
you reliably, and very long output is cut off before you see it, so print \
summaries rather than whole objects.
* You finish by calling `final_answer(x)` with the answer as its argument. \
Until you call it the session keeps going; when you call it the session ends \
immediately, so call it only once you are sure.
* The working directory already contains the workspace; use relative paths."""


#: What the pipeline's own CODE-WRITING prompts need: the properties of the
#: interpreter, with none of the turn protocol.
#:
#: `INTERFACE_DESCRIPTION` is addressed to something *acting* in an episode, so
#: it opens with "Each reply contains exactly ONE python code block" and ends
#: with how to finish the episode. Pasted into a prompt that asks for a JSON
#: array, that instruction wins: the author replied with an exploration script
#: instead of a task, and every batch came back unparseable. A prompt that wants
#: code written for this interpreter needs the interpreter's properties and
#: nothing about whose turn it is.
CODE_EXECUTION_NOTES = """\
Code you write here is executed in a RESTRICTED python interpreter over the \
workspace, not in an ordinary shell:

* It starts EMPTY. Nothing is imported for you; import every module you use.
* Some perfectly ordinary python is refused, so prefer plain, direct \
constructions over clever ones.
* You only see what you PRINT, and very long output is cut off before it is \
seen, so print summaries rather than whole objects.
* A `return` inside a `try` block does NOT return: this interpreter implements \
`return` by raising, and an `except` around it swallows the return, so the \
function silently falls through to whatever comes after. Assign inside the \
`try` and return after it.
* The working directory already contains the workspace; use relative paths."""

#: The answer-format instruction the pipeline supplies for its own practice
#: tasks, in the slot the evaluation fills per task. Generic by construction:
#: it is about the SHAPE of an answer, not about any subject matter.
PRACTICE_GUIDELINES = (
    "Answer with the value only and nothing else: no sentence, no label, no "
    "explanation. If the answer is a number, give the number. If the answer is "
    "a list, give the members separated by commas."
)


def _harness_literal(name: str) -> Any:
    """Read a module-level constant out of the harness source, by parsing it.

    `functools.lru_cache` would be nicer but the file is read once per adapter.
    Raises if the constant is gone, so a rename in the harness is a loud failure
    here rather than a silently divergent practice loop.
    """
    import ast
    import pathlib

    source = pathlib.Path(_HARNESS_PATH).read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise RuntimeError(f"{name} not found in {_HARNESS_PATH}")


#: the harness module the interface constants are read from
_HARNESS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "agents", "dabstep_sandboxed", "agent.py",
)


class _SandboxTrialHandle(TrialHandle):
    def __init__(self, adapter: "DabstepAdapter", trial: Any, tag: str) -> None:
        self._adapter = adapter
        self._trial = trial
        self.tag = tag
        self.steps_used = 0
        self._heartbeat: asyncio.Task | None = None

    @property
    def trial_id(self) -> str:
        return str(getattr(self._trial, "trial_id", ""))

    async def run_code(self, code: str, *, timeout: float | None = None) -> Observation:
        payload = {"code": code, "budget": EXEC_BUDGET_SECONDS}
        try:
            resp = await self._trial.execute(
                TOOL, payload, timeout=timeout or EXEC_HARD_TIMEOUT_SECONDS
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller as a failed step
            return Observation(
                text=f"The environment could not run that action: {exc}",
                ok=False,
                meta={"status": "sandbox_error", "error": str(exc)},
            )
        self.steps_used += 1
        status = str(resp.get("status") or "")
        if status != "ok":
            return Observation(
                text=str(resp.get("error") or f"action failed ({status})"),
                ok=False,
                meta={"status": status, "restarted": bool(resp.get("restarted"))},
            )
        is_final = bool(resp.get("is_final_answer")) and not bool(resp.get("output_is_none"))
        return Observation(
            text=str(resp.get("observation") or ""),
            is_final=is_final,
            final_answer=str(resp.get("final_answer")) if is_final else None,
            ok=True,
            meta={"status": "ok", "generation": resp.get("generation")},
        )

    async def close(self) -> None:
        if self._heartbeat is not None:
            self._heartbeat.cancel()
            try:
                await self._heartbeat
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._heartbeat = None
        try:
            await self._trial.destroy()
        except Exception:  # noqa: BLE001 - best effort
            pass


class DabstepAdapter(EnvAdapter):
    """`EnvAdapter` over the repo's sandbox server."""

    def __init__(self, sandbox_url: str | None = None, *, timeout: float = 1800.0) -> None:
        # Imported lazily so the generic package can be imported (and unit
        # tested) without the sandbox server on the path.
        from sandbox_server.client import SandboxClient

        self.sandbox_url = sandbox_url or os.getenv("SANDBOX_MANAGER_URL") or "http://127.0.0.1:8090"
        self._client = SandboxClient(self.sandbox_url, timeout=timeout)
        self._session: Any = None
        self._lock = asyncio.Lock()
        self.workspace_root = WORKSPACE_ROOT
        self.interface_description = INTERFACE_DESCRIPTION
        self.code_execution_notes = CODE_EXECUTION_NOTES
        self.eval_step_budget = EVAL_STEP_BUDGET
        #: every trial opened, for the provenance record
        self.trials: list[dict[str, Any]] = []

    # -- faithful episode prompts -------------------------------------------
    # Stage C only transfers if the policy practises under the prompts it will
    # be evaluated under. Both strings are loaded from the harness at runtime
    # rather than copied here, so they cannot drift and so this file carries no
    # prompt text of its own. Both are domain-free agent scaffolding: the
    # system prompt describes the code-blob protocol, the task template is
    # "here is a question, here is a directory, here are the answer-format
    # guidelines".

    @property
    def episode_system_prompt(self) -> str:
        from agents.dabstep_sandboxed.prompts import CHAT_SYSTEM_PROMPT

        return CHAT_SYSTEM_PROMPT

    def build_task_message(self, question: str, guidelines: str | None = None) -> str:
        from agents.dabstep_sandboxed.prompts import build_task_prompt

        return build_task_prompt(
            question, PRACTICE_GUIDELINES if guidelines is None else guidelines
        )

    #: The generation stop sequences the evaluation harness uses.
    #:
    #: Read out of the harness SOURCE rather than imported: importing that module
    #: pulls in the training runtime (ray), which is not installed wherever this
    #: pipeline runs, and the failure mode is silent — every episode dies as an
    #: infra error and the banding reports a pass rate of zero. Parsing the
    #: literal keeps the "loaded from the harness, never copied" property without
    #: the dependency.
    @property
    def stop_sequences(self) -> list[str]:
        return _harness_literal("STOP_SEQUENCES")

    async def _ensure_session(self) -> Any:
        async with self._lock:
            if self._session is None:
                self._session = await self._client.open_session(PROFILE)
            return self._session

    async def open_trial(self, *, preload: str | None = None, tag: str = "") -> _SandboxTrialHandle:
        session = await self._ensure_session()
        trial = await session.create_trial(task_id=TRIAL_TASK_ID, lease_seconds=LEASE_SECONDS)
        handle = _SandboxTrialHandle(self, trial, tag)
        handle._heartbeat = asyncio.create_task(_heartbeat(trial))
        self.trials.append({"trial_id": handle.trial_id, "tag": tag})
        if preload:
            # Not counted against any step budget: this is the harness installing
            # artifacts before the episode starts, exactly as the eval hook does.
            obs = await handle.run_code(preload)
            handle.steps_used = 0
            if not obs.ok:
                raise RuntimeError(f"preload failed in trial {handle.trial_id}: {obs.text[:400]}")
        return handle

    async def close(self) -> None:
        if self._session is not None:
            try:
                await self._session.close()
            except Exception:  # noqa: BLE001
                pass
            self._session = None
        await self._client.close()


async def _heartbeat(trial: Any, interval: float = 60.0) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await trial.heartbeat()
        except Exception:  # noqa: BLE001
            return
