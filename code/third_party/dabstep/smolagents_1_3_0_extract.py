"""VERBATIM extract of smolagents 1.3.0 (Apache-2.0, HuggingFace Inc.).

DO NOT EDIT BY HAND. Regenerate with
    scripts/dabstep/vendor_smolagents_extract.py

Everything below is `inspect.getsource` output from the installed
smolagents==1.3.0 package, in the order listed in that script. The only
modification is dedenting `MultiStepAgent.write_inner_memory_from_logs` from a
method into a module-level function (its body, including `self`, is untouched);
bind it onto any object with a `.logs` list.

Why these pieces: they are exactly the code between "what the model said" and
"what the next HTTP request contains" in the upstream DABstep baseline —
memory -> messages (write_inner_memory_from_logs), role conversion + merging of
consecutive same-role turns (get_clean_message_list, applied by LiteLLMModel
before every call), code-blob parsing and its error text (parse_code_blobs),
the final_answer assignment fixup (fix_final_answer_code) and observation
truncation (truncate_content).

`from __future__ import annotations` is prepended so the dataclass annotations
that reference smolagents-internal types (AgentError) stay strings.
"""
from __future__ import annotations

import ast
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Union


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL_CALL = "tool-call"
    TOOL_RESPONSE = "tool-response"

    @classmethod
    def roles(cls):
        return [r.value for r in cls]


tool_role_conversions = {
    MessageRole.TOOL_CALL: MessageRole.ASSISTANT,
    MessageRole.TOOL_RESPONSE: MessageRole.USER,
}


def get_clean_message_list(
    message_list: List[Dict[str, str]],
    role_conversions: Dict[MessageRole, MessageRole] = {},
) -> List[Dict[str, str]]:
    """
    Subsequent messages with the same role will be concatenated to a single message.

    Args:
        message_list (`List[Dict[str, str]]`): List of chat messages.
    """
    final_message_list = []
    message_list = deepcopy(message_list)  # Avoid modifying the original list
    for message in message_list:
        # if not set(message.keys()) == {"role", "content"}:
        #     raise ValueError("Message should contain only 'role' and 'content' keys!")

        role = message["role"]
        if role not in MessageRole.roles():
            raise ValueError(
                f"Incorrect role {role}, only {MessageRole.roles()} are supported for now."
            )

        if role in role_conversions:
            message["role"] = role_conversions[role]

        if (
            len(final_message_list) > 0
            and message["role"] == final_message_list[-1]["role"]
        ):
            final_message_list[-1]["content"] += "\n=======\n" + message["content"]
        else:
            final_message_list.append(message)
    return final_message_list


@dataclass
class ToolCall:
    name: str
    arguments: Any
    id: str


class AgentStep:
    pass


@dataclass
class ActionStep(AgentStep):
    agent_memory: List[Dict[str, str]] | None = None
    tool_calls: List[ToolCall] | None = None
    start_time: float | None = None
    end_time: float | None = None
    step: int | None = None
    error: AgentError | None = None
    duration: float | None = None
    llm_output: str | None = None
    observations: str | None = None
    action_output: Any = None


@dataclass
class PlanningStep(AgentStep):
    plan: str
    facts: str


@dataclass
class TaskStep(AgentStep):
    task: str


@dataclass
class SystemPromptStep(AgentStep):
    system_prompt: str


def write_inner_memory_from_logs(
    self, summary_mode: Optional[bool] = False
) -> List[Dict[str, str]]:
    """
    Reads past llm_outputs, actions, and observations or errors from the logs into a series of messages
    that can be used as input to the LLM.
    """
    memory = []
    for i, step_log in enumerate(self.logs):
        if isinstance(step_log, SystemPromptStep):
            if not summary_mode:
                thought_message = {
                    "role": MessageRole.SYSTEM,
                    "content": step_log.system_prompt.strip(),
                }
                memory.append(thought_message)

        elif isinstance(step_log, PlanningStep):
            thought_message = {
                "role": MessageRole.ASSISTANT,
                "content": "[FACTS LIST]:\n" + step_log.facts.strip(),
            }
            memory.append(thought_message)

            if not summary_mode:
                thought_message = {
                    "role": MessageRole.ASSISTANT,
                    "content": "[PLAN]:\n" + step_log.plan.strip(),
                }
                memory.append(thought_message)

        elif isinstance(step_log, TaskStep):
            task_message = {
                "role": MessageRole.USER,
                "content": "New task:\n" + step_log.task,
            }
            memory.append(task_message)

        elif isinstance(step_log, ActionStep):
            if step_log.llm_output is not None and not summary_mode:
                thought_message = {
                    "role": MessageRole.ASSISTANT,
                    "content": step_log.llm_output.strip(),
                }
                memory.append(thought_message)

            if step_log.tool_calls is not None:
                tool_call_message = {
                    "role": MessageRole.ASSISTANT,
                    "content": str(
                        [
                            {
                                "id": tool_call.id,
                                "type": "function",
                                "function": {
                                    "name": tool_call.name,
                                    "arguments": tool_call.arguments,
                                },
                            }
                            for tool_call in step_log.tool_calls
                        ]
                    ),
                }
                memory.append(tool_call_message)

            if step_log.tool_calls is None and step_log.error is not None:
                message_content = (
                    "Error:\n"
                    + str(step_log.error)
                    + "\nNow let's retry: take care not to repeat previous errors! If you have retried several times, try a completely different approach.\n"
                )
                tool_response_message = {
                    "role": MessageRole.ASSISTANT,
                    "content": message_content,
                }
            if step_log.tool_calls is not None and (
                step_log.error is not None or step_log.observations is not None
            ):
                if step_log.error is not None:
                    message_content = (
                        "Error:\n"
                        + str(step_log.error)
                        + "\nNow let's retry: take care not to repeat previous errors! If you have retried several times, try a completely different approach.\n"
                    )
                elif step_log.observations is not None:
                    message_content = f"Observation:\n{step_log.observations}"
                tool_response_message = {
                    "role": MessageRole.TOOL_RESPONSE,
                    "content": f"Call id: {(step_log.tool_calls[0].id if getattr(step_log.tool_calls[0], 'id') else 'call_0')}\n"
                    + message_content,
                }
                memory.append(tool_response_message)

    return memory


MAX_LENGTH_TRUNCATE_CONTENT = 20000


def truncate_content(
    content: str, max_length: int = MAX_LENGTH_TRUNCATE_CONTENT
) -> str:
    if len(content) <= max_length:
        return content
    else:
        return (
            content[: MAX_LENGTH_TRUNCATE_CONTENT // 2]
            + f"\n..._This content has been truncated to stay below {max_length} characters_...\n"
            + content[-MAX_LENGTH_TRUNCATE_CONTENT // 2 :]
        )


def parse_code_blobs(code_blob: str) -> str:
    """Parses the LLM's output to get any code blob inside. Will return the code directly if it's code."""
    pattern = r"```(?:py|python)?\n(.*?)\n```"
    matches = re.findall(pattern, code_blob, re.DOTALL)
    if len(matches) == 0:
        try:  # Maybe the LLM outputted a code blob directly
            ast.parse(code_blob)
            return code_blob
        except SyntaxError:
            pass

        if "final" in code_blob and "answer" in code_blob:
            raise ValueError(
                f"""
The code blob is invalid, because the regex pattern {pattern} was not found in {code_blob=}. It seems like you're trying to return the final answer, you can do it as follows:
Code:
```py
final_answer("YOUR FINAL ANSWER HERE")
```<end_code>""".strip()
            )
        raise ValueError(
            f"""
The code blob is invalid, because the regex pattern {pattern} was not found in {code_blob=}. Make sure to include code with the correct pattern, for instance:
Thoughts: Your thoughts
Code:
```py
# Your python code here
```<end_code>""".strip()
        )
    return "\n\n".join(match.strip() for match in matches)


def fix_final_answer_code(code: str) -> str:
    """
    Sometimes an LLM can try to assign a variable to final_answer, which would break the final_answer() tool.
    This function fixes this behaviour by replacing variable assignments to final_answer with final_answer_variable,
    while preserving function calls to final_answer().
    """
    # First, find if there's a direct assignment to final_answer
    # Use word boundary and negative lookbehind to ensure it's not an object attribute
    assignment_pattern = r"(?<!\.)(?<!\w)\bfinal_answer\s*="
    if "final_answer(" not in code or not re.search(assignment_pattern, code):
        # If final_answer tool is not called in this blob, then doing the replacement is hazardous because it could false the model's memory for next steps.
        # Let's not modify the code and leave the subsequent assignment error happen.
        return code

    # Pattern for replacing variable assignments
    # Looks for 'final_answer' followed by '=' with optional whitespace
    # Negative lookbehind ensures we don't match object attributes
    assignment_regex = r"(?<!\.)(?<!\w)(\bfinal_answer)(\s*=)"
    code = re.sub(assignment_regex, r"final_answer_variable\2", code)

    # Pattern for replacing variable usage but not function calls
    # Negative lookahead (?!\s*\() ensures we don't match function calls
    # Negative lookbehind (?<!\.|\w) ensures we don't match object methods or other variables
    variable_regex = r"(?<!\.)(?<!\w)(\bfinal_answer\b)(?!\s*\()"
    code = re.sub(variable_regex, "final_answer_variable", code)
    return code
