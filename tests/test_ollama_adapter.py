"""Offline tests for the Ollama text path used by the APS pilot (requests.post is faked)."""

import json

import pytest

from config import PipelineConfig
from corpus_pipeline.metadata.aps_jsonl import discover_aps_jsonl
from corpus_pipeline.metadata.ollama_client import OllamaMetadataAdapter
from corpus_pipeline.ocr.ollama import OllamaAdapter


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.ok, self.headers = body, status, status < 400, {}
        self.text = json.dumps(body)

    def json(self):
        return self.body


def ollama_config(tmp_path, **kwargs):
    return PipelineConfig(ocr_provider="ollama", stage_output_dir=tmp_path / "training",
                          metadata_model="qwen-test", metadata_max_calls=5, **kwargs)


def test_ollama_profile_does_not_inherit_heiyu_url(tmp_path):
    config = ollama_config(tmp_path)
    assert config.ocr_base_url == "http://localhost:11434"
    assert OllamaAdapter(config)._endpoint() == "http://localhost:11434/api/chat"
    vm = ollama_config(tmp_path, ocr_base_url="http://10.0.0.5:11434/v1/")
    assert OllamaAdapter(vm)._endpoint() == "http://10.0.0.5:11434/api/chat"


def test_ollama_metadata_payload_and_fenced_thinking_reply(tmp_path, monkeypatch):
    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, payload=json, timeout=timeout)
        content = '<think>reasoning</think>\n```json\n{"observations": []}\n```'
        return FakeResponse({"message": {"role": "assistant", "content": content}, "done": True})

    monkeypatch.setattr("corpus_pipeline.ocr.base.requests.post", fake_post)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    result = OllamaMetadataAdapter(ollama_config(tmp_path)).generate("metadata", "prompt")
    assert result == {"observations": []}
    payload = sent["payload"]
    assert sent["url"].endswith("/api/chat")
    assert payload["model"] == "qwen-test"
    assert payload["stream"] is False and payload["think"] is False and payload["format"] == "json"
    assert payload["options"]["num_ctx"] == 8192 and payload["options"]["temperature"] == 0


def test_ollama_non_json_reply_raises_value_error(tmp_path, monkeypatch):
    monkeypatch.setattr("corpus_pipeline.ocr.base.requests.post",
                        lambda *a, **k: FakeResponse({"message": {"content": "not json"}}))
    with pytest.raises(ValueError):
        OllamaMetadataAdapter(ollama_config(tmp_path)).generate("metadata", "prompt")


def test_aps_pilot_runs_end_to_end_through_ollama_adapter(tmp_path, monkeypatch):
    text = "Le Conseil de sécurité a prorogé le mandat de la MINURSO."
    source = tmp_path / "aps.jsonl"
    source.write_text(json.dumps({"uuid": "a1", "text": text, "lang": "fr", "title": "T",
                                  "category": "monde"}, ensure_ascii=False), encoding="utf-8")
    reply = {"observations": [{"label": "organization", "value": "MINURSO", "value_type": "string",
                               "scope": "document", "assertion": "explicit", "role": "mentioned",
                               "evidence": [{"quote": "MINURSO"}]}]}
    monkeypatch.setattr("corpus_pipeline.ocr.base.requests.post",
                        lambda *a, **k: FakeResponse({"message": {"content": json.dumps(reply)}}))
    config = ollama_config(tmp_path, metadata_llm_enabled=True)
    result = discover_aps_jsonl(source, config, dry_run=False, max_articles=1)
    assert result["model_calls"] == 1
    assert not result.get("failed")


def test_aps_pilot_sends_schema_and_records_ollama_timing(tmp_path, monkeypatch):
    from corpus_pipeline.artifacts import read_jsonl
    from corpus_pipeline.metadata.aps_jsonl import APS_RESPONSE_SCHEMA

    text = "Le Conseil de sécurité a prorogé le mandat de la MINURSO."
    source = tmp_path / "aps.jsonl"
    source.write_text(json.dumps({"uuid": "a1", "text": text, "lang": "fr", "title": "T",
                                  "category": "monde"}, ensure_ascii=False), encoding="utf-8")
    reply = {"observations": [{"label": "organization", "value": "MINURSO", "value_type": "string",
                               "scope": "document", "assertion": "explicit", "role": "mentioned",
                               "evidence": [{"quote": "mandat de la MINURSO"}]}]}
    sent = {}

    def fake_post(url, headers, json, timeout):
        sent["payload"] = json
        return FakeResponse({"message": {"content": __import__("json").dumps(reply)}, "done": True,
                             "done_reason": "stop", "total_duration": 12_500_000_000,
                             "eval_count": 100, "eval_duration": 10_000_000_000})

    monkeypatch.setattr("corpus_pipeline.ocr.base.requests.post", fake_post)
    result = discover_aps_jsonl(source, ollama_config(tmp_path, metadata_llm_enabled=True),
                                dry_run=False, max_articles=1)
    assert sent["payload"]["format"] == APS_RESPONSE_SCHEMA
    assert result["model_seconds"] is not None and result["mean_seconds_per_model_call"] is not None
    audit = json.loads(open(result["response_audits"][0], encoding="utf-8").read())
    assert audit["provider_stats"]["total_s"] == 12.5 and audit["provider_stats"]["tokens_per_s"] == 10.0
    assert "elapsed_s" in audit
    (document,) = read_jsonl(tmp_path / "training/metadata/aps-pilot/articles_with_metadata.jsonl")
    assert document["metadata"]["facts"]["organization"][0]["value"] == "MINURSO"


def test_ollama_truncated_reply_is_reported_as_cut_off(tmp_path, monkeypatch):
    monkeypatch.setattr("corpus_pipeline.ocr.base.requests.post",
                        lambda *a, **k: FakeResponse({"message": {"content": '{"observations": [{"label"'},
                                                      "done": True, "done_reason": "length"}))
    with pytest.raises(ValueError, match="done_reason=length"):
        OllamaMetadataAdapter(ollama_config(tmp_path)).generate("metadata", "prompt")
