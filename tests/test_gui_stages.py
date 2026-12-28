"""GUI stage callbacks must work offline and return displayable results."""

import json
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from services import (
    STAGE_SETTINGS,
    _apply_stage_settings,
    _concurrency_value,
    _load_benchmarks,
    _read_stage_inputs,
    _run_governance,
    _run_review,
    _run_stream,
    _run_synthesis,
    _run,
    _run_metadata,
    _run_metadata_evaluation,
    _setting_default,
    _runtime_config,
)
from config import PipelineConfig
from corpus_pipeline.processor import process_batch

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _ui(nav: str) -> AppTest:
    """Open one Streamlit page offline; assert it rendered without exceptions."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["nav"] = nav
    at.run()
    assert not at.exception, f"AppTest exception: {[str(e.value) for e in at.exception]}"
    return at


def _cleaned_source(path: Path) -> Path:
    path.write_text(
        "Article 1 This article describes the first rule and its conditions.\n"
        "Article 2 This article describes the second rule and its conditions.\n",
        encoding="utf-8",
    )
    return path


def _governed_record(evidence: dict | list) -> dict:
    return {
        "id": "r1",
        "question": "What is the first rule?",
        "answer": "The first rule applies.",
        "reasoning_chain": "The source states the first rule.",
        "language": "en",
        "source_text": "This article describes the first rule and its conditions.",
        "provenance": {"source_document": "law.txt", "pages": [1]},
        "evidence": evidence,
    }


def test_synthesis_tab_dry_run_selects_units(tmp_path: Path) -> None:
    source = _cleaned_source(tmp_path / "law.txt")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(
        json.dumps({str(source.resolve()): {"tier": "statutory_law"}}), encoding="utf-8")
    stage_output = tmp_path / "training"

    summary, status, artifacts = _run_synthesis(
        [str(source)], "", str(overrides), 10, True, str(stage_output),
        "openai_compatible", "", "https://example.invalid/v1", "text-model")

    assert summary["selected_units"] == 1
    assert summary["eligible_units"] == 1
    assert "Dry run" in status and "no model calls" in status
    assert str(stage_output / "synthesis" / "plan.json") in artifacts


def test_governance_tab_writes_buckets(tmp_path: Path) -> None:
    sample = tmp_path / "samples.jsonl"
    sample.write_text(json.dumps(_governed_record({})) + "\n", encoding="utf-8")
    stage_output = tmp_path / "training"

    summary, status, artifacts = _run_governance(
        [str(sample)], "", str(stage_output))

    # The sample is unambiguous English: the stopword discriminator passes it
    # instead of parking it in the manual bucket.
    assert summary["manual"] == 0
    assert summary["pass"] == 1
    assert "1 records" in status and "1 pass" in status
    assert str(stage_output / "governance" / "pass.jsonl") in artifacts
    assert (stage_output / "governance" / "summary.json").is_file()


def test_review_tab_runs_offline_on_governed_records(tmp_path: Path) -> None:
    sample = tmp_path / "manual.jsonl"
    evidence = {"question": [{"claim": "first rule", "quote": "the first rule"}], "answer": []}
    sample.write_text(json.dumps(_governed_record(evidence)) + "\n", encoding="utf-8")
    stage_output = tmp_path / "training"

    summary, status, artifacts = _run_review(
        [str(sample)], "", False, str(stage_output),
        "openai_compatible", "", "https://example.invalid/v1", "text-model")

    assert summary["manual"] == 1
    assert summary["repair_attempts"] == 0
    assert "offline deterministic review" in status
    assert str(stage_output / "review" / "audit.jsonl") in artifacts
    assert (stage_output / "review" / "summary.json").is_file()


def test_review_tab_reports_malformed_evidence_instead_of_crashing(tmp_path: Path) -> None:
    sample = tmp_path / "broken.jsonl"
    sample.write_text(
        json.dumps(_governed_record([{"claim": "first rule"}])) + "\n", encoding="utf-8")

    summary, status, artifacts = _run_review(
        [str(sample)], "", False, str(tmp_path / "training"),
        "openai_compatible", "", "https://example.invalid/v1", "text-model")

    assert summary is None and artifacts == []
    assert status.startswith("Review failed:")


def test_uploads_take_precedence_over_prefilled_paths(tmp_path: Path) -> None:
    uploaded = tmp_path / "uploaded.jsonl"
    uploaded.write_text("{}\n", encoding="utf-8")
    missing = tmp_path / "missing.jsonl"

    paths = _read_stage_inputs([str(uploaded)], str(missing))

    assert paths == [uploaded.resolve()]


def test_extraction_stream_reports_live_activity(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "sample.txt"
    source.write_text("hello", encoding="utf-8")

    def fake_process_batch(paths, config, progress=None):
        progress("Reading fake.txt")
        time.sleep(0.3)
        progress("Finished fake.txt")
        return {
            "results": [{
                "source": str(source), "status": "complete", "detected_type": "digital",
                "route_summary": "1 digital / 0 OCR / 0 suspect", "warnings": [],
                "output_path": str(tmp_path / "out.txt"), "original_text": "hello",
                "cleaned_text": "hello", "pages": [],
            }],
            "files_processed": 1, "files_skipped": 0, "files_failed": 0,
            "pages_routed_to_ocr": 0, "total_characters": 5, "provider": "openai_compatible",
        }

    monkeypatch.setattr("services.process_batch", fake_process_batch)
    chunks = list(_run_stream(
        [str(source)], "", "openai_compatible", "", "https://example.invalid/v1", "model", 1, 1, 1))

    assert len(chunks) >= 2
    assert any("Reading fake.txt" in chunk[6] for chunk in chunks)
    assert chunks[-1][4].startswith("1 processed")
    assert "Finished fake.txt" in chunks[-1][6]


def test_concurrency_zero_means_unlimited() -> None:
    assert _concurrency_value(0, 4, "Pages") == 0
    assert _concurrency_value(None, 4, "Pages") == 4
    assert _concurrency_value("", 4, "Pages") == 4
    with pytest.raises(ValueError, match="negative"):
        _concurrency_value(-1, 4, "Pages")


def test_gui_advanced_settings_override_only_the_selected_run() -> None:
    config = PipelineConfig()
    values = [getattr(config, name) for name, _, _ in STAGE_SETTINGS["metadata"]]
    values[0] = 0.65  # semantic threshold
    values[1] = 1024  # max tokens per chunk
    values[4] = ".\n؟\n؛"
    values[5] = "next"

    _apply_stage_settings(config, "metadata", tuple(values))

    assert config.metadata_semantic_threshold == 0.65
    assert config.metadata_chunk_tokens == 1024
    assert config.metadata_delimiters == [".", "؟", "؛"]
    assert config.metadata_include_delim == "next"


def test_metadata_gui_passes_chonkie_settings_to_the_run(tmp_path: Path, monkeypatch) -> None:
    import corpus_pipeline.metadata.runner as runner
    from services import _run_metadata

    source = _cleaned_source(tmp_path / "source.txt")
    captured = {}

    def fake_discover(paths, config, *, dry_run=False):
        captured.update(enabled=config.metadata_semantic_enabled,
                        embedding=config.metadata_embedding_model,
                        dry_run=dry_run)
        return {"processed": 1, "model_calls": 0, "review_cases": 0,
                "chunkers": {"chonkie_semantic_1.7.0": 1}}

    monkeypatch.setattr(runner, "discover_metadata", fake_discover)
    monkeypatch.setattr("corpus_pipeline.settings.load_json", lambda _: {"fields": []})
    result = _run_metadata(
        [str(source)], "", False, False, 5, str(tmp_path / "training"),
        "openai_compatible", "", "", "", True, "local://Qwen/Qwen3-Embedding-8B")

    assert captured == {"enabled": True, "embedding": "local://Qwen/Qwen3-Embedding-8B", "dry_run": False}
    assert "Chonkie: 1 documents" in result[1]


def test_metadata_gui_passes_deprecated_neural_selection(tmp_path: Path, monkeypatch) -> None:
    import corpus_pipeline.metadata.runner as runner
    from services import _run_metadata

    source = _cleaned_source(tmp_path / "source.txt")
    captured = {}

    def fake_discover(paths, config, *, dry_run=False):
        captured.update(chunker=config.metadata_chunker,
                        semantic_enabled=config.metadata_semantic_enabled)
        return {"processed": 1, "model_calls": 0, "review_cases": 0,
                "chunkers": {"paragraph_recursive": 1}}

    monkeypatch.setattr(runner, "discover_metadata", fake_discover)
    monkeypatch.setattr("corpus_pipeline.settings.load_json", lambda _: {"fields": []})
    result = _run_metadata(
        [str(source)], "", False, False, 5, str(tmp_path / "training"),
        "openai_compatible", "", "", "", "neural", "",
        *_settings("metadata"))

    assert result[0] is not None
    assert captured == {"chunker": "neural", "semantic_enabled": False}


def test_benchmark_tab_reads_history_from_extraction(tmp_path: Path) -> None:
    source = tmp_path / "sample.txt"
    source.write_text("hello world", encoding="utf-8")
    benchmark_dir = tmp_path / "benchmarks"
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    (reference_dir / "sample.txt").write_text("hello world", encoding="utf-8")
    config = PipelineConfig(
        output_dir=tmp_path / "out",
        cache_db=tmp_path / "cache.sqlite3",
        benchmark_dir=benchmark_dir,
        benchmark_reference_dir=reference_dir,
        ocr_provider="openai_compatible",
        ocr_model="model-a",
    )
    process_batch([source], config)

    rows, status, leader, comparison, artifacts = _load_benchmarks(
        str(benchmark_dir), str(reference_dir))

    assert len(rows) == 1
    assert rows[0][0] == "openai_compatible" and rows[0][1] == "model-a"
    assert rows[0][10] == 0.0  # mean CER against an identical reference
    assert "1 saved document rows" in status
    assert "model-a" in leader and "0.0000" in leader
    assert comparison["groups"][0]["documents"] == 1
    assert str(benchmark_dir / "history.jsonl") in artifacts


def test_benchmark_tab_handles_empty_history(tmp_path: Path) -> None:
    rows, status, leader, comparison, artifacts = _load_benchmarks(
        str(tmp_path / "benchmarks"), str(tmp_path / "reference"))

    assert rows == [] and artifacts == []
    assert comparison is not None
    assert "No benchmark rows yet" in status
    assert "No reference-based CER yet" in leader


def _settings(stage: str, **changes) -> list:
    config = PipelineConfig()
    return [changes.get(name, _setting_default(config, name, kind))
            for name, kind, _ in STAGE_SETTINGS[stage]]


def test_every_runtime_setting_is_available_or_has_a_nonredundant_equivalent():
    from dataclasses import fields
    settings = {name for schema in STAGE_SETTINGS.values() for name, _, _ in schema}
    direct_controls = {
        "input_dir", "ocr_provider", "ocr_api_key", "ocr_base_url", "ocr_model",
        "file_concurrency", "page_concurrency", "ocr_concurrency", "synthesis_model",
        "manual_overrides_path", "synthesis_max_samples", "synthesis_screening_mode",
        "topic_max_calls", "stage_output_dir", "metadata_model", "metadata_llm_enabled",
        "metadata_max_calls", "metadata_semantic_enabled", "metadata_embedding_model", "review_llm_enabled",
        "metadata_chunker", "metadata_chunk_legal_documents", "chunk_judge_mode",
    }
    # Stage buttons replace CLI auto-selection flags; skip-window is fixed by the source contract.
    equivalents = {"synthesis_enabled", "metadata_enabled", "review_enabled", "corpus_processing_enabled",
                   "session_api_key_override", "metadata_skip_window"}
    assert {f.name for f in fields(PipelineConfig)} == settings | direct_controls | equivalents
    for schema in STAGE_SETTINGS.values():
        assert len({name for name, _, _ in schema}) == len(schema)


@pytest.mark.parametrize("stage,shared", [
    ("extract", ["benchmarks"]), ("synthesis", ["generation"]),
    ("metadata", ["generation"]), ("review", ["governance", "generation"]),
])
def test_stage_and_shared_controls_are_applied_together(stage, shared, monkeypatch):
    import os
    before = dict(os.environ)
    config = PipelineConfig()
    values = _settings(stage)
    for group in shared:
        changes = {"ocr_timeout_s": 123, "ocr_max_retries": 0, "ocr_retry_base_s": 0.25} if group == "generation" else {}
        values += _settings(group, **changes)
    _apply_stage_settings(config, stage, tuple(values))
    if "generation" in shared:
        assert config.ocr_timeout_s == 123 and config.ocr_max_retries == 0 and config.ocr_retry_base_s == 0.25
    assert dict(os.environ) == before


@pytest.mark.parametrize("name,value", [
    ("render_dpi", 1.5), ("ocr_max_retries", -1), ("ocr_retry_base_s", float("nan")),
    ("min_valid_char_ratio", 1.1), ("languages", []), ("page_marker_template", "{secret}"),
])
def test_invalid_gui_settings_fail_before_mutating_config(name, value):
    from dataclasses import asdict
    config = PipelineConfig()
    original = asdict(config)
    with pytest.raises((ValueError, TypeError)):
        _apply_stage_settings(config, "extract", tuple(_settings("extract", **{name: value})))
    assert asdict(config) == original


def test_review_and_governance_use_the_same_dialect_controls(tmp_path, monkeypatch):
    import corpus_pipeline.review.runner as review_runner
    import corpus_pipeline.governance.runner as governance_runner
    sample = tmp_path / "records.jsonl"
    sample.write_text("{}\n", encoding="utf-8")
    captured = []

    def fake(records, config):
        captured.append(config)
        return {}

    monkeypatch.setattr(review_runner, "review_corpus", fake)
    monkeypatch.setattr(governance_runner, "process_corpus", fake)
    shared = _settings("governance", dialect_backend="marbert", dialect_model_path="local/model",
                       dialect_validated=True, language_mixing_threshold=0.15)
    _run_governance([str(sample)], "", str(tmp_path), *shared)
    _run_review([str(sample)], "", False, str(tmp_path), "openai_compatible", "", "", "", *(
        _settings("review", synthesis_max_tokens=512) + shared + _settings("generation", ocr_timeout_s=30)))
    assert len(captured) == 2
    for config in captured:
        assert config.dialect_backend == "marbert" and config.dialect_model_path == Path("local/model")
        assert config.dialect_validated and config.language_mixing_threshold == 0.15
    assert captured[-1].synthesis_max_tokens == 512 and captured[-1].ocr_timeout_s == 30


def test_metadata_ui_custom_embedding_and_transport_apply_only_to_this_run(tmp_path, monkeypatch):
    import corpus_pipeline.metadata.runner as runner
    import os
    source = _cleaned_source(tmp_path / "source.txt")
    captured = []
    before = dict(os.environ)

    def fake(paths, config, *, dry_run):
        captured.append(config)
        return {"processed": 1, "model_calls": 0, "review_cases": 0}

    monkeypatch.setattr(runner, "discover_metadata", fake)
    advanced = _settings("metadata") + _settings("generation", ocr_timeout_s=9, ocr_max_retries=0)
    for enabled, model in ((True, "C:/local multilingual model"), (False, "")):
        result = _run_metadata([str(source)], "", True, False, 7, str(tmp_path / "out"), "openai_compatible", "", "", "",
                               enabled, model, *advanced)
        assert result[0] is not None
    assert captured[0].metadata_semantic_enabled and captured[0].metadata_embedding_model == "C:/local multilingual model"
    assert not captured[1].metadata_semantic_enabled and captured[1].metadata_embedding_model == ""
    assert captured[0].ocr_timeout_s == 9 and captured[0].ocr_max_retries == 0
    assert dict(os.environ) == before


def test_synthesis_ui_passes_limits_and_transport_to_run(tmp_path, monkeypatch):
    import corpus_pipeline.synthesis.runner as runner
    source = _cleaned_source(tmp_path / "source.txt")
    captured = {}

    def fake(paths, config, **kwargs):
        captured.update(config=config, **kwargs)
        return {"selected_units": 1, "eligible_units": 1}

    monkeypatch.setattr(runner, "synthesize", fake)
    result = _run_synthesis([str(source)], "", "", 3, True, str(tmp_path / "out"), "openai_compatible", "", "", "fake-text",
                            "automatic", True, 17, *(_settings("synthesis", synthesis_metadata_enabled=True,
                                                               article_group_size=4) + _settings("generation", ocr_timeout_s=18)))
    assert result[0] is not None
    assert captured["config"].synthesis_metadata_enabled
    assert captured["config"].article_group_size == 4 and captured["config"].ocr_timeout_s == 18
    assert captured["config"].topic_max_calls == 17 and captured["max_samples"] == 3 and captured["topics_only"]


def test_extraction_ui_force_preflight_and_cleaning_report(tmp_path, monkeypatch):
    calls = []
    source = tmp_path / "input.txt"
    source.write_text("data", encoding="utf-8")

    class FakeOCR:
        def test_connection(self):
            calls.append("preflight")

    def fake(paths, config, **kwargs):
        calls.append((config, kwargs))
        return {"results": [{"source": str(source), "pages": [{"page_number": 1, "route": "DIGITAL",
                 "signals": {"extracted_characters": 4, "valid_character_ratio": 1, "full_page_image_ratio": 0},
                 "warnings": [], "ocr_failed": False, "cleaning_hits": {"html": 2}}]}],
                "files_processed": 1, "files_skipped": 0, "files_failed": 0,
                "pages_routed_to_ocr": 0, "total_characters": 4, "provider": "openai_compatible"}

    monkeypatch.setattr("services.create_adapter", lambda _: FakeOCR())
    monkeypatch.setattr("services.process_batch", fake)
    settings = _settings("extract", output_dir=str(tmp_path / "out"), semantic_rules_enabled=True,
                         page_marker_template="Page {page}\n") + _settings("benchmarks", benchmark_dir=str(tmp_path / "metrics"))
    result = _run([str(source)], "", "openai_compatible", "", "", "model", 2, 3, 1, None, True, True, True, *settings)
    assert calls[0] == "preflight"
    config, kwargs = calls[1]
    assert kwargs["force"] and config.semantic_rules_enabled and config.page_marker_template == "Page {page}\n"
    assert config.benchmark_dir == tmp_path / "metrics" and config.file_concurrency == 2
    report = tmp_path / "out/rules-report.json"
    assert json.loads(report.read_text(encoding="utf-8")) == {"html": 2}
    assert str(report) in result[-1]


def test_metadata_evaluation_handles_missing_precision_without_crash(tmp_path, monkeypatch):
    monkeypatch.setattr("corpus_pipeline.benchmark.evaluate_metadata", lambda *a, **kw: {"precision": None, "recall": None})
    result, status = _run_metadata_evaluation("references.jsonl", str(tmp_path), 0.98, 0.9, 20)
    assert result is not None and "unavailable" in status


def test_cleared_generation_model_overrides_env_default(monkeypatch):
    monkeypatch.setenv("SYNTHESIS_MODEL", "ENV_MODEL")
    config = _runtime_config("openai_compatible", "", "", "", synthesis_model="")
    assert config.synthesis_model == ""


def test_cleared_optional_override_path_really_disables_env_override(monkeypatch):
    monkeypatch.setenv("MANUAL_OVERRIDES_PATH", "missing-overrides.json")
    config = _runtime_config("openai_compatible", "", "", "", manual_overrides="")
    assert config.manual_overrides_path is None


def test_streamlit_controls_are_shared_and_not_duplicated():
    """One control per concern, shared across pages: one widget key per input,
    never registered twice, with a single stage root driving every suggestion."""
    from services import _DEFAULTS

    at = _ui("Préparer les contenus")
    keys = [t.key for t in at.text_input]
    assert len(keys) == len(set(keys)), "a suggested path is registered twice"
    for key in ("clean_folder", "prep_folder", "gov_path", "rev_path", "corpus_path",
                "chunk_eval_path", "meta_quality_path", "qa_quality_path",
                "review_quality_path", "prep_path"):
        assert keys.count(key) == 1

    # Suggested inputs follow the stage root and stay session-only.
    values = {t.key: t.value for t in at.text_input}
    root = Path("data")
    assert values["clean_folder"] == str(root / "ocr")
    assert values["gov_path"] == str(root / "synthesis" / "qa.jsonl")
    assert values["review_quality_path"] == str(root / "review" / "audit.jsonl")

    # Chunker selection: three strategies (neural deprecated), config default embeddings.
    chunker = next(s for s in at.selectbox if s.key == "prep_chunker")
    assert len(chunker.options) == 3
    assert at.session_state["prep_chunker"] in {"recursive", "semantic", "neural"}
    assert at.session_state["prep_embedding"] == _DEFAULTS.metadata_embedding_model
    # Evaluation thresholds live on the quality page, not in the metadata panels.
    assert not any(key.startswith(("mc::metadata_eval", "me::metadata_eval"))
                   for key in at.session_state)

    # Benchmark folders are one shared pair of keys across the OCR and quality pages.
    at = _ui("Importer / OCR")
    assert "benchmarks::benchmark_dir" in {t.key for t in at.text_input}
    at.session_state["benchmarks::benchmark_dir"] = "shared-benchmarks"
    at.run()
    assert not at.exception
    at.session_state["nav"] = "Qualité & paramètres avancés"
    at.run()
    assert not at.exception
    shared = {t.key: t.value for t in at.text_input}["benchmarks::benchmark_dir"]
    assert shared == "shared-benchmarks"


def test_quality_evaluation_gui_callbacks_use_separate_reports(tmp_path, monkeypatch):
    from services import _run_llm_quality_evaluation
    from corpus_pipeline import benchmark
    from corpus_pipeline.artifacts import write_jsonl

    source = tmp_path / "input.jsonl"
    write_jsonl(source, [{"text": "sample"}])
    captured = []

    def fake_evaluator(input_path, output_path, **kwargs):
        captured.append((input_path, output_path, kwargs))
        return {"judge_calls": 0, "judged_records": 0, "flagged_records": 0}

    monkeypatch.setattr(benchmark, "evaluate_qa_quality", fake_evaluator)
    report, status, artifacts = _run_llm_quality_evaluation(
        "qa", str(source), str(tmp_path / "out"), "openai_compatible", "", "", "judge-model", 0)
    assert report["judge_calls"] == 0 and "Evaluation complete" in status
    assert captured[0][1] == tmp_path / "out/evaluation/qa-quality.json"
    assert captured[0][2]["judge_model"] == "judge-model" and captured[0][2]["max_calls"] == 0
    assert artifacts == [str(tmp_path / "out/evaluation/qa-quality.json")]

    quality = _ui("Qualité & paramètres avancés")
    labels = {b.label for b in quality.button}
    assert {"Évaluer la qualité des métadonnées",
            "Évaluer la qualité des questions-réponses", "Évaluer la qualité de la review"} <= labels
    # The chunk judge lives under the Chunking rubrique of the prepare page.
    prepare = _ui("Préparer les contenus")
    assert "Juger les chunks" in {b.label for b in prepare.button}


def test_chunk_evaluation_gui_emits_derived_referrals_without_replacing_raw(tmp_path, monkeypatch):
    from services import _run_llm_quality_evaluation
    from corpus_pipeline import benchmark
    from corpus_pipeline.artifacts import read_jsonl, write_jsonl

    source = tmp_path / "chunks.jsonl"
    rows = [
        {"text": "First chunk.", "uuid": "first", "provenance": {
            "document_id": "doc", "unit_id": "first", "char_start": 0, "char_end": 12}},
        {"text": "Second chunk.", "uuid": "second", "provenance": {
            "document_id": "doc", "unit_id": "second", "char_start": 12, "char_end": 25}},
    ]
    write_jsonl(source, rows)
    raw_before = source.read_bytes()

    def fake_evaluator(input_path, output_path, **kwargs):
        report = {"judge_calls": 2, "judged_chunks": 2, "flagged_chunks": 1, "results": [
            {"document_id": "doc", "chunk_id": "first", "judge": {"standalone": 2,
             "referral_chunk_ids": ["second"]}},
            {"document_id": "doc", "chunk_id": "second", "judge": {"standalone": 5,
             "referral_chunk_ids": []}},
        ]}
        return report

    monkeypatch.setattr(benchmark, "evaluate_chunk_quality", fake_evaluator)
    report, status, artifacts = _run_llm_quality_evaluation(
        "chunks", str(source), str(tmp_path / "out"), "openai_compatible", "", "", "judge-model", 2)
    referred_path = tmp_path / "out/synthesis/chunking/chunks-referred.jsonl"
    assert report["referred_chunks"]["chunks_with_referrals"] == 1
    assert artifacts == [str(tmp_path / "out/synthesis/chunking/evaluation.json"), str(referred_path)]
    assert "source chunks JSONL remains unchanged" in status
    assert source.read_bytes() == raw_before
    assert read_jsonl(referred_path)[0]["referral_chunk_ids"] == ["second"]


def test_metadata_gui_cleared_embedding_does_not_reuse_env(tmp_path, monkeypatch):
    import corpus_pipeline.metadata.runner as runner
    source = _cleaned_source(tmp_path / "source.txt")
    monkeypatch.setenv("METADATA_EMBEDDING_MODEL", "ENV_MODEL")
    captured = []

    def fake(paths, config, *, dry_run):
        captured.append(config.metadata_embedding_model)
        return {"processed": 1, "model_calls": 0, "review_cases": 0}

    monkeypatch.setattr(runner, "discover_metadata", fake)
    result = _run_metadata([str(source)], "", True, False, 1, str(tmp_path), "openai_compatible", "", "", "", True, None)
    assert result[0] is not None and captured == [""]


def test_gui_has_seven_ordered_pipeline_pages():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    nav = next(radio for radio in at.radio if radio.key == "nav")
    assert nav.options == ["Vue d'ensemble", "Importer / OCR", "Nettoyer", "Préparer les contenus",
                           "Contrôler", "Exporter", "Qualité & paramètres avancés"]
    assert nav.value == "Vue d'ensemble"


def test_ocr_and_cleaning_gui_are_separate_and_resume(tmp_path):
    from services import _run_ocr_stream, _run_cleaning
    source = tmp_path / "raw.txt"
    source.write_text("word word<br>next", encoding="utf-8")
    root = tmp_path / "data"
    ocr_settings = _settings("ocr", cache_db=str(root / "pipeline.sqlite3"), benchmark_enabled=False)
    final = list(_run_ocr_stream([str(source)], "", "openai_compatible", "", "", "fake", 1, 1, 1,
                                 False, False, str(root), False,
                                 *(ocr_settings + _settings("benchmarks"))))[-1]
    raw = next((root / "ocr").glob("*.txt"))
    assert "word word<br>next" in raw.read_text(encoding="utf-8")
    assert len(final) == 6 and "1 processed" in final[3]
    result = _run_cleaning(None, str(root / "ocr"), str(root), True, False, *_settings("cleaning"))
    cleaned = next((root / "cleaning").glob("*.txt"))
    body = cleaned.read_text(encoding="utf-8")
    assert body.endswith("word\nnext\n")
    assert body.count("--- Page 1 ---") == 1
    assert result[0]["hit_counts"]["adjacent_word_duplicates"] == 1
    assert not (root / "synthesis").exists()
    resumed = _run_cleaning(None, str(root / "ocr"), str(root), True, False, *_settings("cleaning"))
    assert resumed[0]["files_skipped"] == 1


def test_ocr_gui_force_ocr_checkbox_reaches_pipeline(tmp_path, monkeypatch):
    from services import _run_ocr_stream
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"pdf")
    captured = {}

    def fake_batch(paths, config, **kwargs):
        captured.update(kwargs)
        return {"results": [], "files_processed": 0, "files_skipped": 0, "files_failed": 0,
                "pages_routed_to_ocr": 0, "total_characters": 0, "provider": "openai_compatible"}

    monkeypatch.setattr("services.process_batch", fake_batch)
    settings = _settings("ocr", benchmark_enabled=False) + _settings("benchmarks")
    updates = list(_run_ocr_stream([str(source)], "", "openai_compatible", "", "", "fake", 1, 1, 1,
                                   False, False, str(tmp_path), True, *settings))
    assert captured["apply_cleaning"] is False and captured["force_ocr"] is True
    assert "0 processed" in updates[-1][3]


def test_metadata_gui_exports_exact_chunks_under_synthesis(tmp_path):
    from services import _run_synthesis_metadata
    from corpus_pipeline.artifacts import read_jsonl
    source = _cleaned_source(tmp_path / "law.txt")
    root = tmp_path / "data"
    result = _run_synthesis_metadata([str(source)], "", False, False, 1, str(root),
                                      "openai_compatible", "", "", "", False, "")
    assert result[0] is not None, result[1]
    assert (root / "synthesis/metadata/documents.jsonl").is_file()
    chunks = read_jsonl(root / "synthesis/chunking/chunks.jsonl")
    assert "".join(row["text"] for row in chunks) == source.read_bytes().decode("utf-8")
    assert all(row["chunking"]["degraded"] for row in chunks)
    assert not (root / "metadata").exists()


def test_metadata_export_names_chunk_files_after_their_sources(tmp_path):
    from services import _run_synthesis_metadata
    from corpus_pipeline.artifacts import read_jsonl
    law = tmp_path / "loi-finances.txt"
    law.write_text("Article 1 La loi fixe les règles financières.\n"
                   "Article 2 Le contrôle porte sur les dépenses publiques.\n", encoding="utf-8")
    arrete = tmp_path / "arrete.txt"
    arrete.write_text("Article 1 L'arrête fixe les règles d'organisation.\n"
                      "Article 2 La commission délibère et rend son avis.\n", encoding="utf-8")
    root = tmp_path / "data"
    result = _run_synthesis_metadata([str(law), str(arrete)], "", False, False, 5, str(root),
                                     "openai_compatible", "", "", "", False, "")
    assert result[0] is not None, result[1]
    chunking = root / "synthesis" / "chunking"
    loi_rows = read_jsonl(chunking / "loi-finances-chunks.jsonl")
    arrete_rows = read_jsonl(chunking / "arrete-chunks.jsonl")
    merged = read_jsonl(chunking / "chunks.jsonl")
    assert {row["uuid"] for row in merged} == (
        {row["uuid"] for row in loi_rows} | {row["uuid"] for row in arrete_rows})
    assert len(merged) == len(loi_rows) + len(arrete_rows)
    # Per-source files are offered as download artifacts next to the merged file.
    assert str(chunking / "loi-finances-chunks.jsonl") in result[4]
    assert str(chunking / "arrete-chunks.jsonl") in result[4]


def test_corpus_gui_excludes_manual_and_rejected_records(tmp_path):
    from services import _run_corpus
    from corpus_pipeline.artifacts import write_jsonl, read_jsonl
    source = tmp_path / "review.jsonl"
    records = [{"question": "Question?", "answer": "Answer.", "status": status,
                "provenance": {"source_file": "source.txt"}, "pending_checks": []}
               for status in ("accept", "manual", "reject")]
    write_jsonl(source, records + [records[0]])
    result = _run_corpus([str(source)], "", str(tmp_path / "data"))
    assert result[0]["exported"] == 1 and result[0]["excluded"] == 3
    corpus = read_jsonl(tmp_path / "data/corpus/corpus.jsonl")
    assert corpus == [{"instruction": "Question?", "input": "", "output": "Answer."}]


def test_saved_chunk_agents_dry_run_needs_no_key(tmp_path, monkeypatch):
    from services import _run_synthesis_agents
    from corpus_pipeline.artifacts import write_jsonl
    source = tmp_path / "chunks.jsonl"
    write_jsonl(source, [{"text": "substantive text " * 5, "source": "example.txt"}])
    result = _run_synthesis_agents([str(source)], "", 2, True, str(tmp_path / "data"),
                                    "openai_compatible", "", "", "", False)
    assert result[0]["selected_units"] == 1 and "no model calls" in result[1]


def test_cleaning_preserves_partial_pdf_pages_and_changes_marker_once(tmp_path):
    from corpus_pipeline.artifacts import write_json
    from corpus_pipeline.cleaning import clean_files
    from corpus_pipeline.processor import _join_pages
    from dataclasses import replace
    config = PipelineConfig(stage_output_dir=tmp_path, include_page_markers=True, page_marker_template="--- Page {page} ---")
    source = tmp_path / "ocr.txt"
    pages = ["one one", "", "three three"]
    source.write_text(_join_pages(pages, config), encoding="utf-8")
    write_json(source.with_suffix(".report.json"), {"stage": "ocr", "source": "original.pdf",
               "status": "partial", "failed_pages": [2], "page_texts": pages,
               "page_markers": [True, config.page_marker_template],
               "pages": [{"page_number": n} for n in (1, 2, 3)]})
    result = clean_files([source], replace(config, page_marker_template="[Page {page}]"))
    record = result["results"][0]
    assert record["status"] == "partial" and record["failed_pages"] == [2]
    assert "--- Page" not in record["cleaned_text"]
    assert record["cleaned_text"].count("[Page") == 3
    assert record["pages"][0]["cleaning_hits"]["adjacent_word_duplicates"] == 1


def test_format_and_semantic_cleaning_are_independent():
    from corpus_pipeline.cleaning import clean_text
    original = "Article I word word<br>next"
    off = PipelineConfig(semantic_rules_enabled=False)
    on = PipelineConfig(semantic_rules_enabled=True)
    assert clean_text(original, config=off, format_cleaning=False).text == original
    semantic = clean_text(original, config=on, format_cleaning=False)
    assert "Article 1" in semantic.text and "word word<br>" in semantic.text
    assert semantic.hit_counts["article_digit_confusion"] == 1


def test_chunking_gui_never_enables_metadata_network_calls(tmp_path, monkeypatch):
    from services import _run_synthesis_chunking
    captured = {}
    def fake(*args, **kwargs):
        captured["use_model"] = args[3]
        captured["chunk_legal"] = kwargs.get("chunk_legal")
        return ({}, "done", [], [], [])
    monkeypatch.setattr("services._run_synthesis_metadata", fake)
    _run_synthesis_chunking(None, "", False, 10, str(tmp_path), "openai_compatible", "", "", "", False, "",
                            chunk_legal=True)
    assert captured["use_model"] is False
    assert captured["chunk_legal"] is True


def test_chunk_legal_is_keyword_only_end_to_end():
    """A stray positional can never leak into the settings tuple again: the
    interface passes chunk_legal by keyword, and both signatures refuse one."""
    import inspect
    from services import _run_synthesis_chunking, _run_synthesis_metadata
    for callback in (_run_synthesis_metadata, _run_synthesis_chunking):
        parameter = inspect.signature(callback).parameters["chunk_legal"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_default_processor_output_remains_legacy_cleaned_text(tmp_path):
    from corpus_pipeline.processor import process_file
    source = tmp_path / "input.txt"
    source.write_text("word word<br>next", encoding="utf-8")
    config = PipelineConfig(output_dir=tmp_path / "legacy", cache_db=tmp_path / "cache.sqlite3",
                            semantic_rules_enabled=False, include_page_markers=False, benchmark_enabled=False)
    result = process_file(source, config)
    assert Path(result["output_path"]).read_bytes() == b"word\r\nnext\r\n"
    assert "stage" not in result and "page_texts" not in result



def test_chunk_repair_gui_forwards_limits_budget_and_has_explicit_agent_selection(tmp_path, monkeypatch):
    from services import _run_llm_quality_evaluation
    from corpus_pipeline import benchmark
    from corpus_pipeline.artifacts import write_jsonl
    source = tmp_path / "chunks.jsonl"
    write_jsonl(source, [{"text": "source"}])
    captured = {}
    def evaluate(path, output, **kwargs):
        captured.update(kwargs)
        return {"evaluation": {"judge_calls": 0}, "referred_chunks": str(output / "chunks-referred.jsonl"),
                "referral_summary": {"chunks_with_referrals": 0},
                "repair": {"accepted_regions": 0, "unresolved_regions": 1, "additional_calls": 0,
                           "outputs": {"chunks": str(output / "chunks-repaired.jsonl"),
                                       "report": str(output / "repair-report.json"),
                                       "evaluation": str(output / "evaluation-repaired.json")}}}
    monkeypatch.setattr(benchmark, "evaluate_chunks", evaluate)
    report, status, paths = _run_llm_quality_evaluation(
        "chunks", str(source), str(tmp_path / "out"), "openai_compatible", "", "", "judge", 0, True, 8, 1234, 567)
    assert report and "Repair accepted 0" in status and len(paths) == 5
    assert captured["repair_enabled"] and captured["repair_max_calls"] == 8
    assert captured["max_chunk_chars"] == 1234 and captured["max_chunk_tokens"] == 567
    assert captured["judge_mode"] == "heuristic"
    # Agent chunk selection is explicit in the UI; nothing prefills repaired chunks.
    prep = _ui("Préparer les contenus")
    choices = next(s for s in prep.selectbox if s.key == "prep_artifact").options
    assert "Chunks réparés" in choices
    assert not any("chunks-repaired" in str(t.value) for t in prep.text_input)
    assert _run_llm_quality_evaluation("chunks", str(source), "", "", "", "", "", 0, True, 1.5)[0] is None


def test_chunk_repair_gui_withholds_provider_errors(tmp_path, monkeypatch):
    from services import _run_llm_quality_evaluation
    from corpus_pipeline import benchmark
    source = tmp_path / "chunks.jsonl"
    source.write_text('{}', encoding="utf-8")
    def fail(*args, **kwargs):
        raise RuntimeError("opaque-private-key")
    monkeypatch.setattr(benchmark, "evaluate_chunks", fail)
    _, status, outputs = _run_llm_quality_evaluation(
        "chunks", str(source), str(tmp_path), "openai_compatible", "opaque-private-key", "", "judge", 0, True)
    assert "opaque-private-key" not in status and outputs == []



def _created_chunks(root: Path) -> Path:
    """Two synthesis-style chunk records, as the creation button writes them."""
    from corpus_pipeline.artifacts import write_jsonl
    source = root / "synthesis" / "chunking" / "chunks.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(source, [
        {"text": "First chunk text.", "lang": "fr", "source": "loi.txt", "uuid": "u1",
         "provenance": {"cleaned_source_file": str(root / "cleaning" / "loi.txt"),
                        "cleaned_sha256": "sha-loi", "char_start": 0, "char_end": 17,
                        "pages": [1, 2]},
         "metadata": [{"field_id": "date"}]},
        {"text": "Second chunk text.", "lang": "fr", "source": "loi.txt", "uuid": "u2",
         "provenance": {"cleaned_source_file": str(root / "cleaning" / "loi.txt"),
                        "char_start": 17, "char_end": 36, "pages": [2]}},
    ])
    return source


def test_chunk_followup_enriches_created_chunks_without_resplitting(tmp_path):
    from services import _run_chunk_followup
    from corpus_pipeline.artifacts import read_jsonl
    root = tmp_path / "data"
    _created_chunks(root)
    raw_before = (root / "synthesis" / "chunking" / "chunks.jsonl").read_bytes()

    result, status, artifacts = _run_chunk_followup(
        str(root), "openai_compatible", "", "", "text-model", False)

    assert result is not None, status
    enriched = read_jsonl(root / "chunking" / "chunks.jsonl")
    assert len(enriched) == 2
    # Headers come from provenance; the cleaned source is never re-read.
    assert enriched[0]["header"].startswith("[Doc] loi")
    assert "[Pages] 1–2" in enriched[0]["header"]
    assert enriched[0]["source_file"].endswith("loi.txt")
    assert enriched[0]["document_id"] == "u1"
    assert enriched[0]["metadata"] == [{"field_id": "date"}]
    assert enriched[0]["offset_start"] == 0 and enriched[0]["page_end"] == 2
    assert enriched[0]["tokens"] > 0
    # The creation output is untouched; the Qdrant export rides along.
    assert (root / "synthesis" / "chunking" / "chunks.jsonl").read_bytes() == raw_before
    payloads = read_jsonl(root / "chunking" / "chunks.export.jsonl")
    assert len(payloads) == 2 and payloads[0]["text"] == "First chunk text."
    assert str(root / "chunking" / "chunks.export.jsonl") in artifacts
    assert "2 chunks enriched" in status and "Qdrant export: 2 payloads" in status


def test_chunk_followup_contextualizes_without_losing_provenance(tmp_path, monkeypatch):
    from services import _run_chunk_followup
    from corpus_pipeline.artifacts import read_jsonl
    root = tmp_path / "data"
    _created_chunks(root)

    class FakeAdapter:
        def generate(self, kind, prompt):
            assert kind == "contextualize" and "[Doc] loi" in prompt
            return {"contextual_text": "Rewritten with context.", "scope_note": "scope"}

    class FakeCache:
        def get_text(self, key):
            return None

        def put_text(self, key, value):
            pass

    monkeypatch.setattr("corpus_pipeline.synthesis.client.CompatibleGenerationAdapter",
                        lambda config: FakeAdapter())
    monkeypatch.setattr("corpus_pipeline.chunking.runner.PipelineCache", lambda path: FakeCache())
    result, status, _artifacts = _run_chunk_followup(
        str(root), "openai_compatible", "", "", "text-model", True)

    enriched = read_jsonl(root / "chunking" / "chunks.jsonl")
    assert enriched[0]["contextual_text"] == "Rewritten with context."
    assert enriched[0]["scope_note"] == "scope"
    assert enriched[0]["provenance"]["pages"] == [1, 2]
    assert result["contextualization"]["contextualized"] == 2
    assert "Contextualized: 2 new" in status


def test_chunk_followup_without_created_chunks_reports_and_stops(tmp_path):
    from services import _run_chunk_followup
    result, status, artifacts = _run_chunk_followup(
        str(tmp_path / "data"), "openai_compatible", "", "", "text-model", False)
    assert result is None and artifacts == []
    assert "Créer / rafraîchir les chunks" in status


def test_chunk_judge_mode_dropdown_matches_config_default():
    from services import _DEFAULTS
    at = _ui("Préparer les contenus")
    assert at.session_state["chunk_judge_mode"] == _DEFAULTS.chunk_judge_mode
    selectboxes = [s for s in at.selectbox if s.key == "chunk_judge_mode"]
    assert len(selectboxes) == 1
    assert {"heuristic", "llm"} <= set(selectboxes[0].options)


def test_synthesis_chunking_callback_passes_legal_override(tmp_path, monkeypatch):
    from services import _run_metadata, _run_synthesis_metadata
    from corpus_pipeline import metadata
    import corpus_pipeline.metadata.runner as runner
    captured = {}
    def fake_discover(paths, config, *, dry_run=False):
        captured["chunk_legal"] = config.metadata_chunk_legal_documents
        return {"processed": 0, "model_calls": 0, "review_cases": 0, "chunkers": {}}
    monkeypatch.setattr(runner, "discover_metadata", fake_discover)
    monkeypatch.setattr("corpus_pipeline.settings.load_json", lambda _: {"fields": []})
    # Empty path returns early; the callback's actual configuration is asserted through _run_metadata below.
    source = tmp_path / "source.txt"
    source.write_text("Generic text", encoding="utf-8")
    _run_metadata([str(source)], "", True, False, 5, str(tmp_path / "out"), "openai_compatible", "", "", "",
                  "semantic", "local://Qwen/Qwen3-Embedding-8B",
                  *_settings("metadata"), chunker_on_legal=True)
    assert captured["chunk_legal"] is True
    # The UI checkbox defaults to off.
    prep = _ui("Préparer les contenus")
    checkbox = next(c for c in prep.checkbox if c.key == "prep_chunk_legal")
    assert checkbox.value is False
