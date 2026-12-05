import json

import pytest

from ple_agent_harness.agent import Agent
from ple_agent_harness.tools import ToolError, calculate


class FakeModel:
    model_name = "fake-model"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return next(self.responses)


def test_calculator_supports_basic_arithmetic():
    assert calculate("2 + 3 * 4") == 14
    assert calculate("-(2**3) + 10") == 2


@pytest.mark.parametrize("expression", ["__import__('os')", "x + 1", "2**13", "1/0"])
def test_calculator_rejects_unsafe_or_invalid_expressions(expression):
    with pytest.raises(ToolError):
        calculate(expression)


def test_agent_calls_tool_then_returns_final_answer():
    model = FakeModel([
        json.dumps({"type": "tool", "name": "calculator", "arguments": {"expression": "6 * 7"}}),
        json.dumps({"type": "final", "answer": "The result is 42.", "confidence": "high", "citations": []}),
    ])
    result = Agent(model).run("Compute six times seven")
    assert result.status == "completed"
    assert result.final_answer == "The result is 42."
    assert result.steps[0]["tool_result"] == 42
    assert "42" in model.prompts[1]


def test_agent_stops_at_step_limit():
    model = FakeModel([json.dumps({"type": "tool", "name": "calculator", "arguments": {"expression": "1+1"}})])
    result = Agent(model, max_steps=1).run("Compute one plus one")
    assert result.status == "step_limit"
    assert result.final_answer is None
