"""The environment adapter interface.

Everything above this file (`adapt/explore.py`, `adapt/synth.py`,
`adapt/practice.py`, `adapt/distill.py`) is written against this interface only
and contains no knowledge of any particular environment. To run the pipeline on
a different workspace, write one more module under `adapt/envs/` implementing
`EnvAdapter` and register it in `adapt/envs/__init__.py`.

The contract an adapter must honour:

* `open_trial()` gives a *fresh*, isolated execution context over the workspace.
  Two trials must not share interpreter state.
* `run_code(code)` executes one action and returns an `Observation`. What the
  environment considers an action (a python blob, a shell command, a SQL query)
  is the adapter's business; the pipeline only ever sends code it obtained from
  a model or from its own artifacts.
* `workspace_root` is the path, *inside the trial*, under which the data lives.
  The pipeline never resolves it on the host.
* `interface_description` is generic prose the pipeline pastes into prompts so
  the author/explorer model knows how to act. It describes the action format and
  the budgets. It must not describe the *content* of the workspace — discovering
  that is the pipeline's job.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Observation:
    """One environment step's result, as the acting model will see it."""

    #: the text the model is shown (already truncated the way the env truncates)
    text: str
    #: True when the action terminated the episode with an answer
    is_final: bool = False
    #: the answer payload when `is_final`
    final_answer: str | None = None
    #: False when the environment refused/failed the action (syntax error,
    #: timeout, interpreter restart). Still an observation the model sees.
    ok: bool = True
    #: adapter-specific detail, recorded in trajectories for debugging
    meta: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.text


class EnvAdapter(abc.ABC):
    """A workspace + an action interface, with nothing benchmark-specific above it."""

    #: path, *inside the trial*, at which the workspace is mounted
    workspace_root: str = ""

    #: generic description of the action interface and its budgets
    interface_description: str = ""
    #: The interpreter's properties, with NONE of the turn protocol, for prompts
    #: that ask a model to WRITE code rather than to act. Defaults to the full
    #: description, which is correct but lets "reply with one code block" leak
    #: into a prompt that wanted JSON.
    code_execution_notes: str = ""

    #: how many actions an *evaluation* episode is allowed. Stage C must
    #: practise under exactly this budget for its results to transfer.
    eval_step_budget: int = 10

    @abc.abstractmethod
    async def open_trial(self, *, preload: str | None = None, tag: str = "") -> "TrialHandle":
        """Create a fresh execution context.

        `preload` is optional code executed *before* the episode starts and not
        counted against any step budget — the mechanism the pipeline uses to
        install accepted skills into the interpreter.
        """

    @abc.abstractmethod
    async def close(self) -> None:
        """Release adapter-level resources (sessions, HTTP pools)."""


class TrialHandle(abc.ABC):
    """One episode's execution context."""

    @abc.abstractmethod
    async def run_code(self, code: str, *, timeout: float | None = None) -> Observation:
        ...

    @abc.abstractmethod
    async def close(self) -> None:
        ...

    async def __aenter__(self) -> "TrialHandle":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()
