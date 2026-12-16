"""The two upstream DABstep prompts (chat-model branch), dependency-free.

Kept out of agent.py so tools that only need to render a prompt (data prep,
verification scripts) do not drag in the VERL agent runtime.

Both strings are vendored, sha256-pinned copies produced from the real
smolagents 1.3.0 + baseline/prompts.py by scripts/dabstep/vendor_upstream.py;
see third_party/dabstep/UPSTREAM.md.
"""
from __future__ import annotations

from agents.dabstep_sandboxed.upstream_vendor import load_upstream

_UP = load_upstream()

#: smolagents CODE_SYSTEM_PROMPT as MultiStepAgent.run() finally renders it.
CHAT_SYSTEM_PROMPT: str = _UP.chat_system_prompt
#: baseline/prompts.py::chat_llm_task_prompt (a {ctx_path}/{question}/{guidelines} template)
CHAT_TASK_PROMPT: str = _UP.chat_task_prompt
#: baseline/utils.py::download_context returns this, relative to the repo root.
CTX_PATH = "data/context"


def build_task_prompt(question: str, guidelines: str, ctx_path: str = CTX_PATH) -> str:
    """run.py, chat branch: chat_llm_task_prompt.format(ctx_path, question, guidelines)."""
    return CHAT_TASK_PROMPT.format(ctx_path=ctx_path, question=question, guidelines=guidelines)
