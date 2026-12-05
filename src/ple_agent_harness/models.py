"""Provider interfaces and Google Gemini implementation."""

from __future__ import annotations

from typing import Protocol


class Model(Protocol):
    model_name: str

    def generate(self, prompt: str) -> str:
        """Generate one response for the given prompt."""


class GoogleGeminiModel:
    """Thin adapter around Google's supported ``google-genai`` Python SDK."""

    def __init__(self, model_name: str = "gemini-2.5-pro"):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("Install the project dependencies with: pip install -e .") from exc
        self.model_name = model_name
        self._client = genai.Client()
        self._types = types

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=self._types.GenerateContentConfig(response_mime_type="application/json"),
        )
        text = response.text
        if not text:
            raise RuntimeError("The model returned an empty response")
        return text
