# PLE Agent Harness

An open-source, extensible harness for building autonomous agents that work through long-horizon engineering problems from Physical-Engineering's Last Exam (PLE). It currently includes a Google Gemini model adapter, a bounded agent loop, a safe arithmetic tool, and JSON run traces. Bring your own authorized PLE task data; benchmark questions are not bundled in this repository.

> **Prototype and research software.** This project is not a substitute for professional engineering judgment, independent verification, codes and standards, or qualified review. Do not use its outputs to design, approve, or operate real-world systems.

## Quick start

Requires Python 3.10+ and a Google AI API key available to your account.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install -e '.[dev]'
export GOOGLE_API_KEY="your-key"  # Windows PowerShell: $env:GOOGLE_API_KEY="your-key"
ple-agent "Estimate the simply supported beam's midspan deflection using the provided values: E=200 GPa, I=8e-6 m^4, L=4 m, and a central load P=10 kN. State the formula and units."
```

The default model is `gemini-2.5-pro`. Select another model available to your Google AI account using `--model` (or `PLE_MODEL`):

```bash
ple-agent --model gemini-2.5-flash --max-steps 8 --output run.json "Your task text here"
```

Model names, availability, access, and pricing depend on your account and the provider. The adapter accepts a model ID so it can be configured for any supported model; check Google's current model catalog before running. Never commit API keys.

## What it does

- Sends an engineering task to a Google Gemini model through the official `google-genai` SDK.
- Runs a bounded, iterative agent loop. The model may request a registered tool or return a final response.
- Provides a deliberately small arithmetic calculator. Tool requests are validated and calculator expressions are parsed with a restricted Python AST; they are never passed to `eval`.
- Records the task, model, step-by-step requests/results, final answer, and status as JSON when `--output` is specified.
- Keeps benchmark data separate: use only PLE questions and associated materials you are authorized to access.

The initial version does not claim benchmark coverage or a PLE score. It is a starting point for adding task loaders, domain-specific tools, evaluators, and more provider adapters.

## Agent protocol

At each step the model must return one JSON object. A tool request looks like:

```json
{"type":"tool","name":"calculator","arguments":{"expression":"10000 * 4**3 / (48 * 200e9 * 8e-6)"},"message":"Compute the elastic-beam estimate."}
```

A final response looks like:

```json
{"type":"final","answer":"...","confidence":"...","citations":[]}
```

The harness limits the number of iterations, returns tool errors to the model for recovery, and stops if the model response is malformed or the step limit is reached. A step limit is not evidence that a task is complete. Tool outputs are not independently validated engineering results.

## Extending the harness

- **Providers:** implement the `Model` protocol in `src/ple_agent_harness/models.py` and inject it into `Agent`.
- **Tools:** register a function in `default_tools()` in `tools.py`. Keep tools narrow, deterministic, and explicit about their inputs and units. Avoid giving an agent unrestricted shell, network, or filesystem access.
- **Benchmark integration:** add a task loader/evaluator for your authorized PLE data, preserving the dataset's terms and reporting reproducible settings.
- **Evaluation:** test answer quality, tool correctness, cost, latency, and failure modes separately. Store provider/model and run settings with results.

Run the test suite:

```bash
pytest
```

## Responsible use and data

This is an experimental research harness, not a certified engineering system. Independently check calculations, assumptions, units, boundary conditions, applicable standards, and model-generated references. Do not provide sensitive, export-controlled, or confidential material to a hosted model unless you have permission and the provider's terms permit it. Respect PLE data licensing and access rules. The project does not include or redistribute the 85 benchmark tasks.

## License

Apache-2.0. See [LICENSE](LICENSE).
