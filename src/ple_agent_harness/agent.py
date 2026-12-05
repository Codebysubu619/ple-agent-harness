"""Bounded iterative agent loop."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from .models import Model
from .tools import ToolError, default_tools

SYSTEM_PROMPT = """You are an assistant working on an engineering benchmark task.
Work carefully, state assumptions and units, and distinguish estimates from verified results.
You may ask the harness to run only registered tools. Never claim a tool was used unless it was.
Return exactly one JSON object per turn, with no markdown fences.
For a tool call: {"type":"tool","name":"calculator","arguments":{"expression":"..."},"message":"brief purpose"}
For a final answer: {"type":"final","answer":"...","confidence":"low|medium|high","citations":[]}
Do not fabricate citations. If information is missing or the task cannot be completed, say so in the final answer.
"""


@dataclass
class RunResult:
    task: str
    model: str
    status: str
    final_answer: str | None
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent:
    """Run a model through a bounded series of tool-use or final-answer turns."""

    def __init__(self, model: Model, max_steps: int = 8):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.model = model
        self.max_steps = max_steps
        self.tools = default_tools()

    def run(self, task: str) -> RunResult:
        if not task.strip():
            raise ValueError("task must not be empty")
        result = RunResult(task=task, model=self.model.model_name, status="step_limit", final_answer=None)
        history: list[dict[str, Any]] = []

        for step_number in range(1, self.max_steps + 1):
            prompt = self._make_prompt(task, history)
            raw = self.model.generate(prompt)
            step: dict[str, Any] = {"step": step_number, "model_response": raw}
            try:
                action = json.loads(raw)
                if not isinstance(action, dict):
                    raise ValueError("response must be a JSON object")
                action_type = action.get("type")
                if action_type == "final":
                    answer = action.get("answer")
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("final action requires a non-empty string answer")
                    step["action"] = "final"
                    result.steps.append(step)
                    result.status = "completed"
                    result.final_answer = answer
                    return result
                if action_type != "tool":
                    raise ValueError("type must be 'tool' or 'final'")
                tool_name = action.get("name")
                if not isinstance(tool_name, str) or tool_name not in self.tools:
                    raise ToolError(f"unknown tool: {tool_name!r}")
                arguments = action.get("arguments", {})
                if not isinstance(arguments, dict):
                    raise ToolError("tool arguments must be a JSON object")
                tool_result = self.tools[tool_name](**arguments)
                step.update({"action": "tool", "tool": tool_name, "arguments": arguments, "tool_result": tool_result})
                history.append({"type": "tool_result", "name": tool_name, "result": tool_result})
            except (json.JSONDecodeError, ValueError, TypeError, ToolError) as exc:
                step["error"] = str(exc)
                history.append({"type": "harness_error", "error": str(exc), "response": raw})
            result.steps.append(step)

        return result

    @staticmethod
    def _make_prompt(task: str, history: list[dict[str, Any]]) -> str:
        return (
            f"{SYSTEM_PROMPT}\n\nTask:\n{task}\n\n"
            f"Previous tool results and errors (JSON):\n{json.dumps(history, ensure_ascii=False)}\n\n"
            "Choose the next registered tool call or provide your final answer as JSON."
        )
