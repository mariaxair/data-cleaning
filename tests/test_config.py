from config import PipelineConfig


def test_gui_session_key_overrides_environment(monkeypatch) -> None:
    monkeypatch.setenv("BASALT_API_KEY", "environment-key")
    config = PipelineConfig(ocr_api_key="gui-session-key", session_api_key_override=True)
    assert config.effective_api_key() == "gui-session-key"


def test_provider_environment_key_is_used(monkeypatch) -> None:
    monkeypatch.setenv("OCR_API_KEY", "compatible-key")
    monkeypatch.delenv("BASALT_API_KEY", raising=False)
    config = PipelineConfig(ocr_provider="openai_compatible",
                            ocr_base_url="https://remote.example/v1",
                            ocr_api_key="configured-key")
    assert config.effective_api_key() == "compatible-key"


def test_configured_key_is_used_without_provider_env(monkeypatch) -> None:
    monkeypatch.delenv("OCR_API_KEY", raising=False)
    monkeypatch.delenv("BASALT_API_KEY", raising=False)
    config = PipelineConfig(ocr_provider="openai_compatible",
                            ocr_base_url="https://remote.example/v1",
                            ocr_api_key="configured-key")
    assert config.effective_api_key() == "configured-key"


def test_keyless_loopback_endpoint_gets_provider_placeholder(monkeypatch) -> None:
    monkeypatch.delenv("BASALT_API_KEY", raising=False)
    monkeypatch.delenv("OCR_API_KEY", raising=False)
    config = PipelineConfig(ocr_provider="basalt")
    assert config.effective_api_key() == "basalt"


def test_loopback_placeholder_requires_a_loopback_base_url(monkeypatch) -> None:
    monkeypatch.delenv("OCR_API_KEY", raising=False)
    config = PipelineConfig(ocr_provider="openai_compatible", ocr_base_url="https://remote.example/v1")
    assert config.effective_api_key() == ""


def test_provider_defaults_fill_base_url_and_model() -> None:
    basalt = PipelineConfig(ocr_provider="basalt")
    assert basalt.ocr_base_url == "http://127.0.0.1:8080/v1"
    assert basalt.ocr_model == "qwen4"
    assert basalt.api_key_env == "BASALT_API_KEY"

    compatible = PipelineConfig(ocr_provider="openai_compatible")
    assert compatible.api_key_env == "OCR_API_KEY"
    # The generic profile carries no URL or model: the operator supplies both.
    assert compatible.ocr_base_url == ""
    assert compatible.ocr_model == ""


def test_explicit_values_override_provider_defaults() -> None:
    config = PipelineConfig(
        ocr_provider="basalt",
        ocr_base_url="http://127.0.0.1:9090/v1",
        ocr_model="custom-model",
    )
    assert config.ocr_base_url == "http://127.0.0.1:9090/v1"
    assert config.ocr_model == "custom-model"


def test_unknown_provider_keeps_explicit_values() -> None:
    config = PipelineConfig(ocr_provider="mock", ocr_base_url="https://mock/v1", ocr_model="mock-model")
    assert config.ocr_provider == "mock"
    assert config.api_key_env == "OCR_API_KEY"