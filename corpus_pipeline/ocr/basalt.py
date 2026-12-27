"""Basalt local OpenAI-compatible OCR/vision adapter."""

from config import PipelineConfig
from .openai_compatible import OpenAICompatibleAdapter


class BasaltAdapter(OpenAICompatibleAdapter):
    """Basalt local runtime adapter (chat-completions wire format, keyless)."""

    provider_name = "basalt"
    default_base_url = "http://127.0.0.1:8080/v1"

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self.provider_name = "basalt"