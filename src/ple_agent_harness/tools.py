"""Small, bounded tools available to the agent."""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable


class ToolError(ValueError):
    """Raised when a tool request is invalid or unsafe."""


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def calculate(expression: str) -> float | int:
    """Evaluate basic arithmetic without eval, names, function calls, or attribute access."""
    if not isinstance(expression, str) or not expression or len(expression) > 256:
        raise ToolError("expression must be a non-empty string of at most 256 characters")
    try:
        tree = ast.parse(expression, mode="eval")
        value = _evaluate(tree.body)
    except (SyntaxError, ArithmeticError, OverflowError) as exc:
        raise ToolError(f"invalid arithmetic expression: {exc}") from exc
    if not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 1e100:
        raise ToolError("calculation result is non-finite or exceeds the supported magnitude")
    return value


def _evaluate(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        if abs(node.value) > 1e100:
            raise ToolError("numeric literal exceeds the supported magnitude")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ToolError("exponent magnitude must not exceed 12")
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ToolError("only numeric literals and basic arithmetic operators are allowed")


def default_tools() -> dict[str, Callable[..., object]]:
    return {"calculator": calculate}
