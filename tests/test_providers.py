from config import DEFAULT_PROVIDER, PipelineConfig
from corpus_pipeline.ocr.base import probe_image, redact_secrets
from corpus_pipeline.ocr.basalt import BasaltAdapter
from corpus_pipeline.ocr.openai_compatible import OpenAICompatibleAdapter
from corpus_pipeline.ocr.registry import create_adapter


def test_compatible_endpoint_accepts_bare_host() -> None:
    config = PipelineConfig(ocr_provider="openai_compatible",
                            ocr_base_url="https://gateway.example", ocr_model="m")
    assert OpenAICompatibleAdapter(config)._endpoint() == "https://gateway.example/v1/chat/completions"


def test_compatible_endpoint_accepts_v1_base() -> None:
    config = PipelineConfig(ocr_provider="openai_compatible",
                            ocr_base_url="https://gateway.example/v1", ocr_model="m")
    assert OpenAICompatibleAdapter(config)._endpoint() == "https://gateway.example/v1/chat/completions"


def test_compatible_endpoint_accepts_full_endpoint() -> None:
    config = PipelineConfig(ocr_provider="openai_compatible",
                            ocr_base_url="https://host/v1/chat/completions", ocr_model="m")
    assert OpenAICompatibleAdapter(config)._endpoint() == "https://host/v1/chat/completions"


def test_redact_secrets_masks_keys_and_query_parameters() -> None:
    text = "Incorrect API key sk-06baa1234567890 for url?key=abc123&x=1"
    redacted = redact_secrets(text)
    assert "sk-06baa1234567890" not in redacted
    assert "abc123" not in redacted
    assert "sk-***" in redacted


def test_connection_probe_is_a_real_image() -> None:
    image = probe_image()
    assert image.startswith(b"\x89PNG")
    assert len(image) > 200


def test_basalt_is_the_default_provider() -> None:
    assert DEFAULT_PROVIDER == "basalt"
    config = PipelineConfig()
    assert config.ocr_provider == "basalt"
    assert config.ocr_base_url == "http://127.0.0.1:8080/v1"
    assert config.ocr_model == "qwen4"
    assert config.api_key_env == "BASALT_API_KEY"


def test_basalt_adapter_endpoint_uses_profile_base_url() -> None:
    config = PipelineConfig(ocr_provider="basalt")
    adapter = create_adapter(config)
    assert isinstance(adapter, BasaltAdapter)
    assert adapter._endpoint() == "http://127.0.0.1:8080/v1/chat/completions"
    assert adapter._api_key() == "basalt"  # keyless loopback placeholder


def test_registry_after_sweep_has_only_local_providers() -> None:
    from corpus_pipeline.ocr.registry import registered_providers
    assert registered_providers() == ("basalt", "openai_compatible")
