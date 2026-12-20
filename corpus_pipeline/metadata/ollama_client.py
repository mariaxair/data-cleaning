"""Local Ollama text generation adapter for metadata extraction tasks."""

from typing import Any, Protocol

from config import PipelineConfig

from ..ocr.ollama import OllamaAdapter


class GenerationAdapter(Protocol):
    def generate(self, phase: str, prompt: str) -> dict:
        """Return parsed JSON with text and source evidence where requested."""
        ...


class OllamaMetadataAdapter:
    """Metadata extraction through Ollama /api/chat using METADATA_MODEL."""

    def __init__(self, config: PipelineConfig, response_schema: dict | None = None):
        if config.ocr_provider != "ollama":
            raise ValueError("OllamaMetadataAdapter requires provider 'ollama'.")
        if not config.metadata_model.strip():
            raise ValueError("Set METADATA_MODEL (or --model) explicitly before metadata extraction.")
        self.config = config
        self.response_format: str | dict = response_schema or "json"
        self.client = OllamaAdapter(config)
        self.client._endpoint()  # Preflight only; does not contact the server.

    @property
    def last_stats(self) -> dict[str, Any] | None:
        """Ollama timing/token counts for the most recent call (None before any reply)."""
        return self.client.last_stats

    def generate(self, phase: str, prompt: str) -> dict:
        return self.client.generate_json(self.config.metadata_model, prompt,
                                         self.config.metadata_max_tokens, self.response_format)
