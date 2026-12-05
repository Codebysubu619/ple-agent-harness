"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .agent import Agent
from .models import GoogleGeminiModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a bounded PLE engineering-task agent.")
    parser.add_argument("task", help="Task statement to give the agent")
    parser.add_argument("--model", default=os.getenv("PLE_MODEL", "gemini-2.5-pro"), help="Google model ID")
    parser.add_argument("--max-steps", type=int, default=8, help="Maximum model turns (default: 8)")
    parser.add_argument("--output", type=Path, help="Optional path for a JSON run record")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        print("Set GOOGLE_API_KEY (or GEMINI_API_KEY) before running.", file=sys.stderr)
        raise SystemExit(2)
    try:
        result = Agent(GoogleGeminiModel(model_name=args.model), max_steps=args.max_steps).run(args.task)
    except (ValueError, RuntimeError) as exc:
        print(f"ple-agent: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    print(result.final_answer or f"Run stopped with status: {result.status}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Run record written to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
