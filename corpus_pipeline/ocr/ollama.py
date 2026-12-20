"""Ollama native chat adapter (text only) for local models such as Qwen."""

import json
import os
import re
from typing import Any

from config import PipelineConfig
from ..models import OCRResult
from .base import OCRAdapter

_FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.IGNORECASE | re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)


def ollama_num_ctx() -> int:
    """Context window requested from Ollama; its small default silently truncates long prompts."""
    return int(os.getenv("OLLAMA_NUM_CTX", "16384"))


def ollama_chat_payload(model: str, prompt: str, max_tokens: int,
                        response_format: str | dict = "json") -> dict[str, Any]:
    """Non-streaming, no-thinking request for /api/chat.

    response_format is "json" (any JSON object) or a JSON schema, which Ollama
    enforces while decoding (structured outputs).
    """
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "format": response_format,
        "options": {
            "temperature": 0,
            "num_predict": max_tokens or 4096,
            "num_ctx": ollama_num_ctx(),
        },
    }


def ollama_stats(data: dict) -> dict[str, Any]:
    """Timing and token counts Ollama reports with a non-streamed reply (durations in ns)."""
    stats: dict[str, Any] = {"done_reason": data.get("done_reason")}
    for key in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
        if isinstance(data.get(key), (int, float)):
            stats[key.replace("_duration", "_s")] = round(data[key] / 1e9, 2)
    for key in ("prompt_eval_count", "eval_count"):
        if isinstance(data.get(key), int):
            stats[key] = data[key]
    if stats.get("eval_count") and stats.get("eval_s"):
        stats["tokens_per_s"] = round(stats["eval_count"] / stats["eval_s"], 2)
    return stats


def strip_json_wrappers(content: str) -> str:
    """Remove a leaked <think> block and a ```json fence around the object, if present."""
    content = _THINK_BLOCK.sub("", content).strip()
    fenced = _FENCED_JSON.fullmatch(content)
    return fenced.group(1) if fenced else content


class OllamaAdapter(OCRAdapter):
    """Transport for Ollama's native /api/chat; retries and errors come from OCRAdapter._post_json."""

    provider_name = "ollama"
    default_base_url = "http://localhost:11434"

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self.last_stats: dict[str, Any] | None = None

    def _endpoint(self) -> str:
        """Build the native chat URL, accepting a base given with or without /v1."""
        base = (self.config.ocr_base_url or self.default_base_url).strip().rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return f"{base}/api/chat"

    def _api_key(self) -> str:
        """Ollama does not use API keys."""
        return ""

    def _extract_text(self, data: dict) -> str:
        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise RuntimeError("Ollama returned a response without message.content.")
        return content

    def ocr_page(self, image: bytes, language: list[str]) -> OCRResult:
        raise RuntimeError("The ollama provider is text-only here (metadata/synthesis); choose another provider for OCR.")

    def generate_json(self, model: str, prompt: str, max_tokens: int,
                      response_format: str | dict = "json") -> dict:
        """One chat call; returns the decoded JSON object or raises ValueError."""
        self.last_stats = None
        payload = ollama_chat_payload(model, prompt, max_tokens, response_format)
        data = self._post_json(self._endpoint(), {"Content-Type": "application/json"}, payload)
        if isinstance(data, dict):
            self.last_stats = ollama_stats(data)
            if data.get("done_reason") == "length":
                raise ValueError(
                    f"Ollama stopped at num_predict={payload['options']['num_predict']} tokens "
                    "(done_reason=length): the JSON was cut off; raise METADATA_MAX_TOKENS / --max-tokens.")
        try:
            value = json.loads(strip_json_wrappers(self._extract_text(data)))
        except (ValueError, TypeError):
            value = None
        if not isinstance(value, dict):
            raise ValueError("Generation response was not a JSON object (plain JSON or ```json fenced JSON expected).")
        return value
