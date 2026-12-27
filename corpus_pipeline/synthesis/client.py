"""Text generation through the existing OpenAI-compatible HTTP client."""

import json
import re
from dataclasses import replace
from typing import Protocol

from config import PipelineConfig
from ..ocr.openai_compatible import OpenAICompatibleAdapter

_FENCE = re.compile(r"```[ \t]*[A-Za-z]*[ \t]*\n?(.*?)(?:```|\Z)", re.S)


def _extract_json_object(reply: str) -> str:
    """First JSON object of a model reply: strips ``` fences and surrounding prose.

    Reasoning-capable local models (qwen4 on Basalt) sometimes wrap their JSON
    answer in fences or add a sentence around it; json.loads alone rejects both.
    """
    text = reply.strip()
    fenced = _FENCE.search(text)
    if fenced and fenced.group(1).strip():
        text = fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text


class GenerationAdapter(Protocol):
    def generate(self, phase: str, prompt: str) -> dict:
        """Return parsed JSON with text and source evidence where requested."""
        ...


class CompatibleGenerationAdapter:
    """No network in construction; requests occur only on explicit generate calls."""

    def __init__(self, config: PipelineConfig):
        if config.ocr_provider not in {"basalt", "openai_compatible"}:
            raise ValueError("Synthesis requires an OpenAI-compatible provider or an injected text adapter.")
        if not config.synthesis_model.strip():
            raise ValueError("Set SYNTHESIS_MODEL explicitly before live synthesis or LLM review.")
        # Text generation is slower than OCR and may run concurrently on one local
        # GPU; it gets its own timeout instead of reusing OCR_TIMEOUT_S.
        self.config = replace(config, ocr_model=config.synthesis_model,
                              ocr_timeout_s=config.synthesis_timeout_s)
        self.client = OpenAICompatibleAdapter(self.config)
        self.client._api_key()  # Preflight before queuing work; does not contact the provider.
        self.client._endpoint()

    def generate(self, phase: str, prompt: str) -> dict:
        payload = {"model": self.config.synthesis_model, "temperature": 0,
                   "max_tokens": self.config.synthesis_max_tokens,
                   "messages": [{"role": "user", "content": prompt}]}
        effort = self.config.synthesis_reasoning_effort
        if effort:
            payload["reasoning_effort"] = effort
        data = self.client._post_json(
            self.client._endpoint(),
            {"Authorization": f"Bearer {self.client._api_key()}", "Content-Type": "application/json"},
            payload,
        )
        try:
            value = json.loads(_extract_json_object(self.client._extract_text(data)))
            if not isinstance(value, dict):
                raise ValueError
            return value
        except (ValueError, TypeError):
            raise ValueError("Generation returned invalid JSON; expected an object.") from None