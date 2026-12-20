"""Text generation through Ollama (local) or OpenAI-compatible HTTP clients."""

import json
from dataclasses import replace
from typing import Protocol

from config import PipelineConfig

from ..ocr.ollama import OllamaAdapter, strip_json_wrappers
from ..ocr.openai_compatible import OpenAICompatibleAdapter


__all__ = ["GenerationAdapter", "OllamaGenerationAdapter", "CompatibleGenerationAdapter"]


class GenerationAdapter(Protocol):
    def generate(self, phase: str, prompt: str) -> dict:
        """Return parsed JSON with text and source evidence where requested."""
        ...


class OllamaGenerationAdapter:
    """Synthesis through Ollama /api/chat using SYNTHESIS_MODEL."""

    def __init__(self, config: PipelineConfig):
        if config.ocr_provider != "ollama":
            raise ValueError("OllamaGenerationAdapter requires provider 'ollama'.")
        if not config.synthesis_model.strip():
            raise ValueError("Set SYNTHESIS_MODEL explicitly before live synthesis or LLM review.")
        self.config = replace(config, ocr_model=config.synthesis_model)
        self.client = OllamaAdapter(self.config)
        self.client._endpoint()  # Preflight only; does not contact the server.

    def generate(self, phase: str, prompt: str) -> dict:
        return self.client.generate_json(self.config.synthesis_model, prompt, self.config.synthesis_max_tokens)


class CompatibleGenerationAdapter:
    """No network in construction; requests occur only on explicit generate calls."""

    def __init__(self, config: PipelineConfig):
        if config.ocr_provider not in {"openai", "heiyu", "mistral", "openai_compatible"}:
            raise ValueError("Synthesis requires an OpenAI-compatible provider or an injected text adapter.")
        if not config.synthesis_model.strip():
            raise ValueError("Set SYNTHESIS_MODEL explicitly before live synthesis or LLM review.")
        self.config = replace(config, ocr_model=config.synthesis_model)
        self.client = OpenAICompatibleAdapter(self.config)
        self.client._api_key()  # Preflight before queuing work; does not contact the provider.
        self.client._endpoint()

    def generate(self, phase: str, prompt: str) -> dict:
        data = self.client._post_json(
            self.client._endpoint(),
            {"Authorization": f"Bearer {self.client._api_key()}", "Content-Type": "application/json"},
            {"model": self.config.synthesis_model, "temperature": 0,
             "max_tokens": self.config.synthesis_max_tokens,
             "messages": [{"role": "user", "content": prompt}]},
        )
        try:
            value = json.loads(strip_json_wrappers(self.client._extract_text(data)))
            if not isinstance(value, dict):
                raise ValueError
            return value
        except (ValueError, TypeError):
            raise ValueError("Generation response was not a JSON object (plain JSON or ```json fenced JSON expected).") from None
