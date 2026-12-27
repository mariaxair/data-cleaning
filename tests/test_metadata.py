"""Metadata contracts and opt-in workflows, always offline."""

from corpus_pipeline.artifacts import read_jsonl, write_jsonl
from corpus_pipeline.models import Evidence, MetadataDocument, MetadataObservation
from corpus_pipeline.metadata.legal import legal_extract, normalize_date
import pytest
from config import PipelineConfig
from types import SimpleNamespace
from corpus_pipeline.metadata.chunking import chunk_document
from corpus_pipeline.metadata.extraction import metadata_prompt, validate_observations
from corpus_pipeline.metadata.registry import FieldRegistry
from corpus_pipeline.metadata.runner import discover_metadata
from corpus_pipeline.settings import load_json


def test_metadata_contract_unknown_multidomain_dates_roundtrip(tmp_path):
    signed = MetadataObservation("signature", "2026-01-13", "date", evidence=[
        Evidence("2026-01-13", 0, 10, 1)], role="signature", confidence=1, status="verified")
    published = MetadataObservation("publication", "2026-02-14", "date", role="publication")
    record = MetadataDocument("doc", "example.txt", "hash", dates=[signed, published],
                              domains=[{"original_label": "droit", "value": "droit"},
                                       {"original_label": "sport", "value": "sport"}])
    path = tmp_path / "documents.jsonl"
    write_jsonl(path, [record.to_dict()])
    restored = MetadataDocument.from_dict({**read_jsonl(path)[0], "future_optional": True})
    assert restored == record
    assert restored.language["value"] == "unknown"
    assert len(restored.domains) == len(restored.dates) == 2
    assert restored.metadata_status == "extraction_pending"
    assert restored.dates[0].evidence[0].quote == "2026-01-13"


def test_metadata_old_optional_fields_are_compatible():
    record = MetadataDocument.from_dict({"document_id": "id", "source": "x", "source_sha256": "h"})
    assert record.metadata == record.dates == []
    assert record.metadata_schema_version == "1.0"


@pytest.mark.parametrize("heading,number", [
    ("## المادة الأولى", "الأولى"), ("# المادة ٢", "٢"), ("**المادة 3** : نص", "3"),
    ("### Article 4", "4"), ("**Art. ٥**", "٥")])
def test_legal_structure_variants_exact_evidence(heading, number):
    text = ("--- Page 1 ---\n# الجمهورية الجزائرية الديمقراطية الشعبية\n"
            "## مرسوم رئاسي رقم ٢٦-٩٠ مؤرخ في 26 جانفي سنة 2026\n"
            "# الفصل الأول\n" + heading + "\nالمضمون يبقى كما ورد.\n--- Page 2 ---\nالمادة 6 : باقي النص.")
    result = legal_extract(text)
    assert result["status"] == "complete"
    assert result["spans"] and "".join(text[s["start"]:s["end"]] for s in result["spans"]) == text
    assert number in [n for s in result["spans"] for n in s["article_numbers"]]
    assert "observations" not in result


def test_legal_missing_identifier_or_heading_needs_fallback():
    for text in ("الجريدة الرسمية\nالمادة الأولى\nالنص", "قانون رقم 26-90\nالمادة : لا رقم"):
        assert legal_extract(text)["status"] == "needs_fallback"
    assert not legal_extract("This research discusses article 2 of a law.")["likely"]


def test_date_normalization_helpers():
    assert normalize_date("31 février 2026") is None
    assert normalize_date("03/04/2026") is None
    assert normalize_date("2026-02-30") is None


@pytest.mark.parametrize("text", ["", "قصير", "Bonjour ؟ العربية؛\n\n" * 30, "x" * 1000])
def test_fallback_chunks_reconstruct_and_bound_multilingual_text(text):
    config = PipelineConfig(metadata_chunk_chars=60, metadata_chunk_tokens=80)
    chunks, info = chunk_document(text, config)
    assert "".join(c["text"] for c in chunks) == text
    assert info["degraded"] and info["reconstruction_exact"]
    for chunk in chunks:
        assert chunk["text"] == text[chunk["start"]:chunk["end"]]
        assert chunk["char_count"] <= 60 and chunk["token_estimate_upper"] <= 80


def test_semantic_adapter_validation_legal_exclusion_and_dry_run(monkeypatch):
    import corpus_pipeline.metadata.chunking as module
    text = "Bonjour. العربية؟ fin؛"
    config = PipelineConfig(metadata_semantic_enabled=True)
    calls = []

    class Fake:
        def chunk(self, source):
            calls.append(source)
            return [SimpleNamespace(start_index=0, end_index=len(source), text=source, token_count=10)]

    chunks, info = chunk_document(text, config, chunker=Fake())
    assert info["chunker"] == "chonkie_semantic_1.7.0" and chunks[0]["text"] == text
    calls.clear()
    chunks, info = chunk_document(text, config, legal_spans=[{"start": 0, "end": len(text)}], chunker=Fake())
    assert info["chunker"] == "legal_structure" and not calls
    chunks, info = chunk_document(text, config, dry_run=True, chunker=Fake())
    assert not calls and "Dry run" in info["fallback_reason"]
    monkeypatch.setattr(module, "_semantic", lambda _: (_ for _ in ()).throw(ImportError()))
    assert chunk_document(text, config)[1]["degraded"]
    config.metadata_skip_window = 1
    with pytest.raises(ValueError, match="contiguous"):
        chunk_document(text, config)


def test_invalid_semantic_offsets_fail_closed():
    class Wrong:
        def chunk(self, source):
            return [SimpleNamespace(start_index=1, end_index=len(source), text=source[1:], token_count=2)]
    chunks, info = chunk_document("التجربة؛ Bonjour.", PipelineConfig(metadata_semantic_enabled=True), chunker=Wrong())
    assert info["degraded"] and chunks[0]["start"] == 0


def test_neural_adapter_validates_offsets_and_falls_back():
    import corpus_pipeline.metadata.chunking as module
    text = "A neural chunk. Another chunk."
    config = PipelineConfig(metadata_chunker="neural", metadata_neural_min_chars=10)

    class Fake:
        def chunk(self, source):
            split = source.index(" Another")
            return [SimpleNamespace(start_index=0, end_index=split, text=source[:split], token_count=5),
                    SimpleNamespace(start_index=split, end_index=len(source), text=source[split:], token_count=6)]

    chunks, info = chunk_document(text, config, chunker=Fake())
    assert info["chunker"] == "chonkie_neural_1.7.0"
    assert "".join(chunk["text"] for chunk in chunks) == text

    class Invalid:
        def chunk(self, source):
            return [SimpleNamespace(start_index=1, end_index=len(source), text=source[1:], token_count=5)]

    chunks, info = chunk_document(text, config, chunker=Invalid())
    assert info["degraded"] and "neural" in info["fallback_reason"].lower()
    assert "".join(chunk["text"] for chunk in chunks) == text

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(module, "_neural", lambda _: (_ for _ in ()).throw(
            ValueError("Using a device_map requires accelerate")))
        _, failed_info = chunk_document(text, config)
        assert failed_info["degraded"]
        assert "accelerate" in failed_info["fallback_reason"]
    finally:
        monkeypatch.undo()


def test_neural_constructor_uses_requested_defaults(monkeypatch):
    import sys
    import corpus_pipeline.metadata.chunking as module
    seen = {}

    def constructor(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, "chonkie", SimpleNamespace(NeuralChunker=constructor))
    monkeypatch.setattr(module, "version", lambda _: "1.7.0")
    config = PipelineConfig(metadata_chunker="neural")
    module._neural(config)
    assert seen == {"model": "mirth/chonky_modernbert_base_1", "device_map": "cpu",
                    "min_characters_per_chunk": 10}


def test_neural_constructor_rejects_unregistered_multilingual_model(monkeypatch):
    import corpus_pipeline.metadata.chunking as module
    config = PipelineConfig(metadata_neural_model="mirth/chonky_mmbert_small_multilingual_1")
    monkeypatch.setattr(module, "version", lambda _: "1.7.0")
    with pytest.raises(ValueError, match="supports only"):
        module._neural(config)
    _, info = chunk_document("Some sufficiently long text to split.",
                             PipelineConfig(metadata_chunker="neural",
                                            metadata_neural_model="mirth/chonky_mmbert_small_multilingual_1"))
    assert info["degraded"]
    assert "unsupported by Chonkie 1.7.0" in info["fallback_reason"]


def observation(label="university", value="Example University", **kwargs):
    return {"label": label, "value": value, "value_type": "string", "scope": "document",
            "evidence": [{"quote": "Example University"}], "confidence": 0.95, **kwargs}


def test_open_observations_unseen_fields_and_evidence():
    text = "--- Page 2 ---\nExample University\n2026-02-14"
    raw = observation(label="new unexpected field")
    result = validate_observations({"observations": [raw]}, text, 0, len(text))[0]
    assert result.status == "verified" and result.evidence[0].page == 2
    assert result.evidence[0].quote == text[result.evidence[0].start:result.evidence[0].end]
    assert "untrusted" in metadata_prompt(text, {"start": 0, "end": len(text)})


@pytest.mark.parametrize("overrides", [
    {"evidence": []}, {"evidence": [{"quote": "invented"}]}, {"value": "different value"},
    {"confidence": float("nan")}, {"value_type": "unapproved"}, {"value_type": {}}, {"scope": []},
    {"evidence": [{"quote": "Example University", "start": 3, "end": 21}]},
    {"evidence": [{"quote": "Example University", "page": 7}]},
])
def test_bad_open_observations_are_audited(overrides):
    text = "Example University"
    record = validate_observations({"observations": [observation(**overrides)]}, text, 0, len(text))[0]
    assert record.status == "rejected"


def test_open_ambiguous_quotes_inference_and_date_consistency():
    text = "Example University Example University"
    record = validate_observations({"observations": [observation()]}, text, 0, len(text))[0]
    assert record.status == "rejected"
    text = "Example University"
    record = validate_observations({"observations": [observation(assertion="inferred")]}, text, 0, len(text))[0]
    assert record.status == "uncertain"
    text = "2026-02-14 through 2026-01-13"
    raw = observation(value=["2026-02-14", "2026-01-13"], value_type="date_range", evidence=[{"quote": text}])
    assert validate_observations({"observations": [raw]}, text, 0, len(text))[0].status == "rejected"
    with pytest.raises(ValueError, match="observations array"):
        validate_observations({"schema": {}}, text, 0, len(text))


def verified(label="author", value="Example", **kwargs):
    return MetadataObservation(label, value, evidence=[Evidence(str(value), 0, len(str(value)))],
                               confidence=0.95, status="verified", **kwargs)


def test_registry_recurrence_reruns_migrations_and_multilingual_aliases(tmp_path):
    registry = FieldRegistry(tmp_path, PipelineConfig(metadata_promotion_documents=2))
    first = registry.match(verified(), "doc-1")
    field_id = first.field_id
    registry.match(verified(), "doc-1")
    assert registry.entries[field_id]["occurrence_count"] == 1
    registry.match(verified(), "doc-2")
    assert registry.entries[field_id]["status"] == "stable"
    assert not registry.entries[field_id]["quality_approved"]
    old_version = registry.version
    registry.migrate("rename", field_id, label="auteur", reason="Reviewed translation")
    assert registry.match(verified(), "doc-3").field_id == field_id
    registry.migrate("rename", field_id, label="مؤلف", reason="Reviewed translation")
    assert registry.match(verified("auteur"), "doc-4").field_id == field_id
    assert registry.version > old_version
    # The journal can recover a missing snapshot after interruption.
    (tmp_path / "field-registry.json").unlink()
    recovered = FieldRegistry(tmp_path, registry.config)
    assert recovered.version == registry.version
    assert recovered.entries[field_id]["occurrence_count"] == 4
    history = read_jsonl(tmp_path / "registry-history.jsonl")
    assert {"new_field", "promotion", "rename", "occurrence"} <= {e["action"] for e in history}


def test_registry_type_scope_homonym_and_spelling_conflicts(tmp_path):
    registry = FieldRegistry(tmp_path, PipelineConfig())
    registry.match(verified("date", description="signature date"), "a")
    for obs in (verified("date", value_type="date"), verified("date", scope="chunk"),
                verified("date", description="fruit of the date palm")):
        result = registry.match(obs, "b")
        assert result.mapping_status == "uncertain" and result.field_id is None
    # Semantic similarity alone is never asserted by a spelling-only matcher.
    assert registry.match(verified("signed date"), "b").mapping_status == "candidate"


def test_registry_merge_split_type_change_deprecation_history(tmp_path):
    registry = FieldRegistry(tmp_path, PipelineConfig())
    left = registry.match(verified("author"), "a").field_id
    right = registry.match(verified("auteur"), "b").field_id
    registry.migrate("merge", left, target_id=right, reason="Manual synonym evidence")
    assert registry.entries[left]["status"] == "deprecated"
    assert registry.match(verified("author"), "c").field_id == right
    children = registry.migrate("split", right, children=["writer", "editor"], reason="Different roles")
    registry.migrate("type_change", children[1], value_type="number", reason="Reviewed type")
    registry.migrate("deprecation", children[2], reason="Not useful")
    actions = {e["action"] for e in read_jsonl(tmp_path / "registry-history.jsonl")}
    assert {"merge", "split", "type_change", "deprecation"} <= actions
    assert all(e["fields_before"] for e in read_jsonl(tmp_path / "registry-history.jsonl")
               if e["action"] in {"merge", "split", "type_change", "deprecation"})


def metadata_config(tmp_path, **kwargs):
    return PipelineConfig(stage_output_dir=tmp_path / "training", metadata_chunk_tokens=10000, **kwargs)


def test_metadata_legal_offline_and_generic_unknown(tmp_path):
    law, general = tmp_path / "law.md", tmp_path / "research.txt"
    law.write_text("# مرسوم رئاسي رقم 26-90\n## المادة الأولى\nنص القانون.\nالمادة ٢ : النص.", encoding="utf-8")
    general.write_text("Example University publishes this research.", encoding="utf-8")
    config = metadata_config(tmp_path)
    result = discover_metadata([law, general], config)
    assert result["processed"] == 2 and result["model_calls"] == 0
    docs = read_jsonl(config.stage_output_dir / "metadata/documents.jsonl")
    legal = next(d for d in docs if d["document_type"] == "structured_legal")
    assert legal["metadata_status"] == "extraction_pending"
    assert legal["domains"][0]["value"] == "unknown"
    assert legal["processing"]["chunker"] == "legal_structure"
    assert "".join(c["text"] for c in legal["chunks"]) == law.read_bytes().decode("utf-8")
    generic = next(d for d in docs if d["document_type"] != "structured_legal")
    assert generic["metadata_status"] == "extraction_pending"
    assert generic["language"]["value"] == generic["domains"][0]["value"] == "unknown"


def test_selected_chunker_can_override_legal_article_boundaries(tmp_path):
    from types import SimpleNamespace
    law = tmp_path / "law.md"
    text = ("\u0645\u0631\u0633\u0648\u0645 \u0631\u0626\u0627\u0633\u064a \u0631\u0642\u0645 26-90\n"
            "\u0627\u0644\u0645\u0627\u062f\u0629 1\nTexte de l article un.\n"
            "\u0627\u0644\u0645\u0627\u062f\u0629 2 : Article two text.")
    law.write_text(text, encoding="utf-8")

    class Fake:
        def __init__(self):
            self.calls = 0

        def chunk(self, source):
            self.calls += 1
            return [SimpleNamespace(start_index=0, end_index=len(source), text=source, token_count=10)]

    fake = Fake()
    config = metadata_config(tmp_path, metadata_chunker="semantic", metadata_chunk_legal_documents=True)
    discover_metadata([law], config, chunker=fake)
    doc = read_jsonl(config.stage_output_dir / "metadata/documents.jsonl")[0]
    assert fake.calls == 1
    assert doc["processing"]["chunker"] == "chonkie_semantic_1.7.0"
    assert doc["processing"]["legal_chunking_strategy"] == "selected_general_chunker"
    assert len(doc["chunks"]) == 1
    assert "".join(chunk["text"] for chunk in doc["chunks"]) == law.read_bytes().decode("utf-8")
    assert set(doc["chunks"][0]["article_numbers"]) == {"1", "2"}


class FakeMetadata:
    def __init__(self):
        self.calls = []

    def generate(self, phase, prompt):
        self.calls.append((phase, prompt))
        return {"observations": [observation(), observation(label="domain", value="education", value_type="domain"),
                                  observation(label="domain", value="research", value_type="domain")]}


def test_metadata_model_provenance_cache_incremental_and_dry_run(tmp_path):
    source = tmp_path / "research.txt"
    source.write_text("Example University researches scientific questions.", encoding="utf-8")
    config = metadata_config(tmp_path, metadata_model="fake")
    fake = FakeMetadata()
    result = discover_metadata([source], config, adapter=fake)
    assert result["model_calls"] == 1 and len(fake.calls) == 1
    output = config.stage_output_dir / "metadata"
    doc = read_jsonl(output / "documents.jsonl")[0]
    assert {d["value"] for d in doc["domains"]} == {"education", "research"}
    assert doc["processing"]["response_fingerprints"]
    assert doc["metadata_schema_version"] == "1.0" and doc["registry_version"] > 0
    version = load_json(output / "field-registry.json")["version"]
    fake.calls.clear()
    again = discover_metadata([source], config, adapter=fake)
    assert again["cache_hits"] == 1 and not fake.calls
    assert load_json(output / "field-registry.json")["version"] == version
    original = (output / "documents.jsonl").read_bytes()
    plan = discover_metadata([source], config, dry_run=True, adapter=fake)
    assert plan["model_calls"] == 0 and (output / "documents.jsonl").read_bytes() == original
    other = tmp_path / "other.txt"
    other.write_text("Unrelated text.", encoding="utf-8")
    discover_metadata([other], config)
    assert len(read_jsonl(output / "documents.jsonl")) == 2


def test_metadata_budget_resume_failure_no_secret_leak_and_preflight(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("Example University\n" * 4, encoding="utf-8")
    config = metadata_config(tmp_path, metadata_model="fake", metadata_chunk_chars=22, metadata_max_calls=1)
    result = discover_metadata([source], config, adapter=FakeMetadata())
    assert result["model_calls"] == 1
    assert result["statuses"]["extraction_pending"] == 1
    key = "private-test-credential"

    class Bad:
        def generate(self, phase, prompt):
            raise RuntimeError(key)

    config.ocr_api_key = key
    config.session_api_key_override = True
    discover_metadata([source], config, adapter=Bad())
    for path in (config.stage_output_dir / "metadata").rglob("*"):
        if path.is_file():
            assert key not in path.read_text(encoding="utf-8")
    config.metadata_model = ""
    config.metadata_llm_enabled = True
    with pytest.raises(ValueError, match="METADATA_MODEL"):
        discover_metadata([source], config)


def test_metadata_cli_and_gui_dry_run_offline(tmp_path, monkeypatch):
    import cli
    from app import _run_metadata
    path = tmp_path / "source.txt"
    path.write_text("Example University", encoding="utf-8")
    output = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["cli.py", "--metadata", "--dry-run", "--stage-output", str(output), str(path)])
    assert cli.main() == 0
    result = _run_metadata([str(path)], "", True, False, 5, str(output), "openai_compatible", "", "", "")
    assert result[0]["model_calls"] == 0 and "Dry run" in result[1]
    assert result[-1]


def test_registry_synonym_evidence_and_multiple_plausible_fields(tmp_path):
    registry = FieldRegistry(tmp_path, PipelineConfig())
    first = registry.match(verified("signature date", description="Date on which document was signed"), "a")
    second = registry.match(verified("date de signature", description="Date on which document was signed"), "b")
    assert second.field_id == first.field_id
    assert "date de signature" in registry.entries[first.field_id]["aliases"]
    other = registry.match(verified("another field"), "c").field_id
    # An explicit alias collision creates ambiguity, not an arbitrary winner.
    registry.entries[other]["aliases"].append("signature date")
    assert registry.match(verified("signature date"), "d").mapping_status == "uncertain"


def test_absence_invalid_dates_and_ocr_damage_are_not_verified(tmp_path):
    missing = observation(value=None, assertion="absent", evidence=[])
    assert validate_observations({"observations": [missing]}, "", 0, 0)[0].status == "missing"
    for date_text in ("2026-02-30", "31 février 2026", "31/02/2026"):
        raw = observation(value=date_text, value_type="date", evidence=[{"quote": date_text}])
        assert validate_observations({"observations": [raw]}, date_text, 0, len(date_text))[0].status == "rejected"
    source = tmp_path / "damaged.txt"
    source.write_text("المادة 1 \ue000 broken", encoding="utf-8")
    fake = FakeMetadata()
    config = metadata_config(tmp_path)
    result = discover_metadata([source], config, adapter=fake)
    assert result["model_calls"] == 0 and result["statuses"]["partial"] == 1


def test_metadata_additive_provenance_and_disabled_qa_bytes(tmp_path):
    from examples.offline_workflow import DemoGeneration, SOURCE
    from corpus_pipeline.synthesis.runner import synthesize
    from corpus_pipeline.artifacts import write_json
    path = tmp_path / "law.txt"
    path.write_text(SOURCE, encoding="utf-8", newline="\n")
    config = metadata_config(tmp_path, min_article_chars=20)
    override = tmp_path / "overrides.json"
    write_json(override, {path.name: {"tier": "statutory_law"}})
    config.manual_overrides_path = override
    synthesize([path], config, adapter=DemoGeneration())
    qa = config.stage_output_dir / "synthesis/qa.jsonl"
    original = qa.read_bytes()
    discover_metadata([path], config, dry_run=True)
    synthesize([path], config, adapter=DemoGeneration())
    assert qa.read_bytes() == original
    discover_metadata([path], config)
    assert qa.read_bytes() == original
    config.synthesis_metadata_enabled = True
    synthesize([path], config, adapter=DemoGeneration())
    record = read_jsonl(qa)[0]
    added = record["provenance"].pop("discovered_metadata")
    assert added["shadow_mode"] and added["schema_version"] == "1.0"
    import json
    assert record == json.loads(original)


def test_metadata_evaluation_synthetic_annotations(tmp_path):
    from corpus_pipeline.benchmark import evaluate_metadata
    source = tmp_path / "research.txt"
    source.write_text("Example University", encoding="utf-8", newline="\n")
    config = metadata_config(tmp_path)
    discover_metadata([source], config, adapter=FakeMetadata())
    path = config.stage_output_dir / "metadata/documents.jsonl"
    document = read_jsonl(path)[0]
    references = tmp_path / "annotations.jsonl"
    write_jsonl(references, [{"document_id": document["document_id"], "source_text": "Example University",
                            "observations": [{"label": row["label"], "value": row["value"],
                                              "expected_field_id": row["field_id"]} for row in document["metadata"]],
                            "chunk_boundaries": []}])
    result = evaluate_metadata(path, references, tmp_path / "evaluation.json")
    assert result["precision"] == result["recall"] == result["evidence_support_rate"] == 1
    assert result["source_reconstruction_rate"] == 1 and result["field_match_error_rate"] == 0
    assert not any(field["quality_eligible"] for field in result["fields"].values())
    assert not result["registry_modified"]


@pytest.mark.parametrize("text,label,value", [
    ("Université Exemple : mémoire en biologie.", "université", "Université Exemple"),
    ("Event location: Example Hall.", "event location", "Example Hall"),
    ("جامعة المثال تقدم تقريرا تقنيا.", "الجامعة", "جامعة المثال"),
])
def test_metadata_multifamily_manual_smoke_annotations(tmp_path, text, label, value):
    from corpus_pipeline.benchmark import evaluate_metadata
    source = tmp_path / "synthetic.txt"
    source.write_text(text, encoding="utf-8", newline="\n")

    class Fake:
        def generate(self, phase, prompt):
            return {"observations": [observation(label, value, evidence=[{"quote": value}])]}

    config = metadata_config(tmp_path)
    discover_metadata([source], config, adapter=Fake())
    references = tmp_path / "reference.jsonl"
    write_jsonl(references, [{"source": str(source), "source_text": text,
                             "observations": [{"label": label, "value": value}], "chunk_boundaries": []}])
    result = evaluate_metadata(config.stage_output_dir / "metadata/documents.jsonl", references, tmp_path / "evaluation.json")
    assert result["precision"] == result["recall"] == result["source_reconstruction_rate"] == 1


def test_chonkie_pinned_constructor_and_delimiter_policy(monkeypatch):
    import sys
    import corpus_pipeline.metadata.chunking as module
    seen = {}

    def constructor(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, "chonkie", SimpleNamespace(SemanticChunker=constructor))
    monkeypatch.setattr(module, "version", lambda _: "1.7.0")
    config = PipelineConfig(metadata_embedding_model="FAKE_LOCAL_MODEL")
    module._semantic(config)
    assert seen["skip_window"] == 0 and seen["embedding_model"] == "FAKE_LOCAL_MODEL"
    assert {"؟", "؛"} <= set(seen["delim"])
    assert seen["include_delim"] == "prev" and seen["similarity_window"] == 3
    monkeypatch.setattr(module, "version", lambda _: "different")
    with pytest.raises(ValueError, match="version"):
        module._semantic(config)


def test_semantic_embedding_default_is_local_ollama():
    assert PipelineConfig().metadata_embedding_model == "ollama://qllama/bge-m3"


def test_ollama_embedding_scheme_builds_local_adapter(monkeypatch):
    import sys
    import corpus_pipeline.metadata.chunking as module
    import corpus_pipeline.metadata.ollama_embeddings as adapter
    seen = {}
    def constructor(**kwargs):
        seen.update(kwargs)
        return object()

    sentinel = object()
    monkeypatch.setattr(adapter, "OllamaEmbeddings", lambda model: sentinel)
    monkeypatch.setitem(sys.modules, "chonkie", SimpleNamespace(SemanticChunker=constructor))
    monkeypatch.setattr(module, "version", lambda _: "1.7.0")
    module._semantic(PipelineConfig(metadata_embedding_model="ollama://qllama/bge-m3"))
    assert seen["embedding_model"] is sentinel


def test_ollama_embeddings_batch_dimension_and_approximate_tokenizer(monkeypatch):
    from corpus_pipeline.metadata import ollama_embeddings as adapter
    calls = []

    class Response:
        def __init__(self, payload):
            self.payload = payload
            self.status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        if url.endswith("/api/show"):
            return Response({"model_info": {"bert.embedding_length": 4}})
        return Response({"embeddings": [[float(index), 0.0, 0.0, 1.0] for index in range(len(json["input"]))]})

    monkeypatch.setattr(adapter.requests, "post", post)
    embedder = adapter.OllamaEmbeddings("qllama/bge-m3", host="127.0.0.1:11434", batch_size=1)
    vectors = embedder.embed_batch(["first", "second"])
    assert [vector.tolist() for vector in vectors] == [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
    assert embedder.dimension == 4
    assert [call[1]["input"] for call in calls if call[0].endswith("/api/embed")] == [["first"], ["second"]]
    assert all(call[0].startswith("http://127.0.0.1:11434") for call in calls)
    tokenizer = embedder.get_tokenizer()
    assert tokenizer.count_tokens_batch(["hello world", "مرحبا بالعالم"])[0] >= 2
    assert tokenizer.decode(tokenizer.encode("نص عربي")) == "نص عربي"

    uncalled = adapter.OllamaEmbeddings("qllama/bge-m3", host="http://localhost:11434")
    assert uncalled.dimension == 4
    assert calls[-1][0].endswith("/api/show")


@pytest.mark.parametrize("include_delim", ["prev", "next"])
def test_installed_chonkie_semantic_api_without_model_download(monkeypatch, include_delim):
    """Exercise the real optional package; no models, tokenizer files, or network."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version("chonkie")
    except PackageNotFoundError:
        pytest.skip("Optional Chonkie is not installed; install requirements-semantic.txt to run the native import check.")
    assert installed == "1.7.0"
    # An installed but broken native dependency must fail this test, not silently skip it.
    from chonkie import SemanticChunker
    from chonkie.embeddings import AutoEmbeddings, BaseEmbeddings
    import numpy as np
    from corpus_pipeline.metadata.chunking import _semantic

    class LocalEmbeddings(BaseEmbeddings):
        def embed(self, text):
            return np.array([1.0, 0.5], dtype=np.float32)

        @property
        def dimension(self):
            return 2

        def get_tokenizer(self):
            return "character"

    monkeypatch.setattr(AutoEmbeddings, "get_embeddings", lambda _: LocalEmbeddings())
    config = PipelineConfig(metadata_embedding_model="FAKE_LOCAL_ONLY", metadata_semantic_enabled=True,
                            metadata_include_delim=include_delim, metadata_chunk_tokens=100)
    chunker = _semantic(config)
    assert isinstance(chunker, SemanticChunker)
    text = "  Bonjour, un paragraphe français.\r\nهذه فقرة باللغة العربية؟ فقرة ثانية؛\n\n" * 8
    chunks, info = chunk_document(text, config, chunker=chunker)
    assert not info["degraded"] and info["chunker"] == "chonkie_semantic_1.7.0"
    assert len(chunks) > 1 and "".join(c["text"] for c in chunks) == text
    assert all(text[c["start"]:c["end"]] == c["text"] for c in chunks)


@pytest.mark.parametrize("failure", ["missing_package", "native_import", "initialization", "chunk_execution"])
def test_chonkie_import_and_execution_failures_preserve_source(monkeypatch, failure):
    import sys
    from importlib.metadata import PackageNotFoundError
    import corpus_pipeline.metadata.chunking as module
    monkeypatch.setattr(module, "version", lambda _: "1.7.0")

    def constructor(**kwargs):
        raise RuntimeError("Embedding initialization unavailable.")

    class FailingChunker:
        def chunk(self, source):
            raise RuntimeError("Chunk execution failed.")

    if failure == "missing_package":
        def missing(_):
            raise PackageNotFoundError("chonkie")
        monkeypatch.setattr(module, "version", missing)
    elif failure == "native_import":
        monkeypatch.setitem(sys.modules, "chonkie", None)
    elif failure == "initialization":
        monkeypatch.setitem(sys.modules, "chonkie", SimpleNamespace(SemanticChunker=constructor))
    else:
        monkeypatch.setitem(sys.modules, "chonkie", SimpleNamespace(SemanticChunker=lambda **_: FailingChunker()))
    text = "  العربية؟\r\n\nTexte français؛ " * 8
    config = PipelineConfig(metadata_semantic_enabled=True, metadata_embedding_model="FAKE_LOCAL_MODEL")
    chunks, info = chunk_document(text, config)
    assert info["chunker"] == "paragraph_recursive" and info["degraded"]
    assert info["fallback_reason"] and info["reconstruction_exact"]
    assert "".join(c["text"] for c in chunks) == text
    assert all(text[c["start"]:c["end"]] == c["text"] for c in chunks)


@pytest.mark.parametrize("defect", ["gap", "overlap", "text", "truncation", "tokens", "negative_tokens"])
def test_chonkie_invalid_chunks_fall_back_with_exact_reconstruction(defect):
    text = "Bonjour.\r\nالعربية؟\n\nSuite du document."

    class InvalidChunks:
        def chunk(self, source):
            middle = len(source) // 2
            first = SimpleNamespace(start_index=0, end_index=middle, text=source[:middle], token_count=10)
            second = SimpleNamespace(start_index=middle, end_index=len(source), text=source[middle:], token_count=10)
            if defect in {"gap", "overlap"}:
                second.start_index += 1 if defect == "gap" else -1
            elif defect == "text":
                second.text = second.text.strip()
                first.text = "rewritten source"
            elif defect == "truncation":
                return [first]
            elif defect == "tokens":
                first.token_count = 10000
            elif defect == "negative_tokens":
                first.token_count = -1
            return [first, second]

    config = PipelineConfig(metadata_semantic_enabled=True)
    chunks, info = chunk_document(text, config, chunker=InvalidChunks())
    assert info["degraded"] and info["chunker"] == "paragraph_recursive"
    assert "".join(c["text"] for c in chunks) == text
    assert all(text[c["start"]:c["end"]] == c["text"] for c in chunks)


def test_oversized_semantic_chunks_are_subdivided_without_fallback():
    text = "Bonjour.\r\nالعربية؟\n\nSuite du document."

    class OversizedChunks:
        def chunk(self, source):
            middle = len(source) // 2
            return [SimpleNamespace(start_index=0, end_index=middle, text=source[:middle], token_count=8),
                    SimpleNamespace(start_index=middle, end_index=len(source), text=source[middle:], token_count=8)]

    config = PipelineConfig(metadata_semantic_enabled=True, metadata_chunk_chars=10)
    chunks, info = chunk_document(text, config, chunker=OversizedChunks())
    assert not info["degraded"] and info["chunker"] == "chonkie_semantic_1.7.0"
    assert info["oversized_semantic_chunks_subdivided"] == 2
    assert chunks and max(c["char_count"] for c in chunks) <= 10
    assert "".join(c["text"] for c in chunks) == text
    assert all(text[c["start"]:c["end"]] == c["text"] for c in chunks)


def test_semantic_multichunk_offsets_exact_in_unicode_characters():
    text = "  العربية؟\r\nTexte français؛\n\nDernière phrase.  "
    bounds = [0, text.index("Texte"), text.index("Dernière"), len(text)]

    class ExactChunks:
        def chunk(self, source):
            return [SimpleNamespace(start_index=a, end_index=b, text=source[a:b], token_count=b-a)
                    for a, b in zip(bounds, bounds[1:])]

    chunks, info = chunk_document(text, PipelineConfig(metadata_semantic_enabled=True), chunker=ExactChunks())
    assert not info["degraded"] and info["chunker"] == "chonkie_semantic_1.7.0"
    assert [(c["start"], c["end"]) for c in chunks] == list(zip(bounds, bounds[1:]))
    assert "".join(c["text"] for c in chunks) == text


def test_metadata_failure_envelope_recovers_and_cache_corruption_regenerates(tmp_path):
    path = tmp_path / "source.txt"
    config = metadata_config(tmp_path)
    failed = discover_metadata([path], config)
    assert failed["failed"] == 1
    docs_path = config.stage_output_dir / "metadata/documents.jsonl"
    assert read_jsonl(docs_path)[0]["metadata_status"] == "failed"
    path.write_text("Example University", encoding="utf-8")
    discover_metadata([path], config, adapter=FakeMetadata())
    assert len(read_jsonl(docs_path)) == 1
    assert read_jsonl(docs_path)[0]["metadata_status"] == "complete"
    cache = next((config.stage_output_dir / "metadata/cache").glob("*.json"))
    cache.write_text("{broken", encoding="utf-8")
    fake = FakeMetadata()
    result = discover_metadata([path], config, adapter=fake)
    assert result["model_calls"] == 1 and fake.calls


def test_legal_invalid_calendar_value_is_audited_and_missing_article_detected():
    result = legal_extract("قانون رقم 26-90\nالمادة 1 : نص\nحرر في 2026-02-30")
    assert result["status"] == "complete"
    assert "observations" not in result
    result = legal_extract("قانون رقم 26-90\nالمادة 1 : نص\n## المادة غير واضحة\nباقي النص")
    assert result["status"] == "needs_fallback"


def test_registry_uncertainty_quality_approval_and_invalid_merge(tmp_path):
    registry = FieldRegistry(tmp_path, PipelineConfig())
    field_id = registry.match(verified(), "doc").field_id
    with pytest.raises(ValueError):
        registry.migrate("merge", field_id, target_id=field_id, reason="invalid")
    registry.migrate("quality_approval", field_id, reason="Operator evaluated independent evidence")
    assert registry.entries[field_id]["quality_approved"]
    registry.migrate("uncertainty", field_id, reason="Later evidence contradicts semantics")
    assert registry.entries[field_id]["status"] == "uncertain"
    assert not registry.entries[field_id]["quality_approved"]


def test_metadata_config_environment_and_illegal_caps(monkeypatch):
    monkeypatch.setenv("METADATA_MAX_CALLS", "7")
    monkeypatch.setenv("METADATA_MODEL", "FAKE_MODEL")
    monkeypatch.setenv("METADATA_DELIMITERS", '["؟", "؛"]')
    config = PipelineConfig()
    assert config.metadata_max_calls == 7 and config.metadata_model == "FAKE_MODEL"
    assert config.metadata_delimiters == ["؟", "؛"]
    config.metadata_max_calls = 0
    with pytest.raises(ValueError, match="positive"):
        config.validate_metadata()


def test_metadata_source_with_configured_key_is_withheld(tmp_path):
    secret = "credential-in-source-test"
    source = tmp_path / "source.txt"
    source.write_text("قانون رقم 26-90\nالمادة 1 : " + secret, encoding="utf-8")
    config = metadata_config(tmp_path, ocr_api_key=secret, session_api_key_override=True)
    summary = discover_metadata([source], config)
    assert summary["failed"] == 1 and summary["model_calls"] == 0
    for artifact in (config.stage_output_dir / "metadata").glob("*"):
        if artifact.is_file():
            assert secret not in artifact.read_text(encoding="utf-8")


def test_metadata_evaluation_cli_missing_predictions_do_not_score_as_exact(tmp_path, monkeypatch):
    import cli
    output = tmp_path / "stages"
    write_jsonl(output / "metadata/documents.jsonl", [])
    references = tmp_path / "reference.jsonl"
    write_jsonl(references, [{"document_id": "missing", "observations": []}])
    monkeypatch.setattr("sys.argv", ["cli.py", "--metadata-evaluate", str(references), "--stage-output", str(output)])
    assert cli.main() == 0
    evaluation = load_json(output / "metadata/evaluation.json")
    assert evaluation["exact_document_rate"] == 0
    assert evaluation["source_reconstruction_rate"] == 0
def test_synthesis_chunks_use_open_metadata_instead_of_hardcoded_legal_columns(tmp_path):
    import json
    import re
    from config import PipelineConfig
    from corpus_pipeline.artifacts import read_jsonl
    from corpus_pipeline.metadata.runner import discover_metadata, export_synthesis_chunks
    source = tmp_path / "two-laws.txt"
    source.write_text("law n° 10-01\nArticle 1 First provision with enough substantive content.\n"
                      "law n° 20-02\nArticle 1 Second provision with enough substantive content.\n", encoding="utf-8")
    config = PipelineConfig(stage_output_dir=tmp_path / "data")

    class ExtractLegalFields:
        def generate(self, phase, prompt):
            start = int(re.search(r"absolute starting offset (\d+)", prompt).group(1))
            source_match = re.search(r"SOURCE \(JSON string.*?\):\n(.*)\Z", prompt, re.S)
            excerpt = json.loads(source_match.group(1))
            observations = []
            for match in re.finditer(r"law n° (\d+-\d+)", excerpt):
                quote = match.group()
                observations.extend([
                    {"label": "legal identifier", "value": match.group(1), "value_type": "string",
                     "scope": "document", "confidence": 0.99, "evidence": [{"quote": quote,
                     "start": start + match.start(), "end": start + match.end()}]},
                    {"label": "legal instrument type", "value": "law", "value_type": "string",
                     "scope": "document", "confidence": 0.99, "evidence": [{"quote": "law",
                     "start": start + match.start(), "end": start + match.start() + 3}]},
                ])
            return {"observations": observations}

    discover_metadata([source], config, adapter=ExtractLegalFields())
    export_synthesis_chunks(config, [source])
    rows = read_jsonl(config.stage_output_dir / "synthesis/chunking/chunks.jsonl")
    assert "".join(row["text"] for row in rows) == source.read_bytes().decode("utf-8")
    assert all("law_number" not in row and "law_type" not in row for row in rows)
    assert all(row["document_type"] == "structured_legal" for row in rows)
    for row in rows:
        assert isinstance(row["text"], str) and isinstance(row["lang"], str)
        assert isinstance(row["source"], str) and isinstance(row["uuid"], str)
        assert {item["value"] for item in row["metadata"] if item["label"] == "legal identifier"} == {"10-01", "20-02"}
        assert {item["value"] for item in row["metadata"] if item["label"] == "legal instrument type"} == {"law"}


@pytest.mark.parametrize("extension,expected,malformed", [
    (None, [], False),
    ("broken", [], True),
    ([{"neighbor_chunk_id": "b", "action": "repair", "reason_code": "detached_title", "reason": "Title"}],
     ["repair"], False),
    ([{"neighbor_chunk_id": "b", "action": "repair", "reason_code": "source_incomplete", "reason": "Missing"}],
     ["unresolved"], True),
    ([{"neighbor_chunk_id": "outside", "action": "repair", "reason_code": "other", "reason": "Bad"}], [], True),
])
def test_boundary_diagnostics_are_optional_and_validated(extension, expected, malformed):
    from corpus_pipeline.benchmark import _validate_boundary_assessments
    result, invalid = _validate_boundary_assessments(extension, {"b"})
    assert [item["action"] for item in result] == expected
    assert invalid is malformed


def test_chunk_quality_benchmark_uses_judge_and_flags_bad_integrity(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunk_quality
    from corpus_pipeline.artifacts import write_jsonl

    source = tmp_path / "source.txt"
    text = "A coherent first sentence.\nA second supporting sentence.\n"
    source.write_bytes(text.encode("utf-8"))
    chunks = tmp_path / "chunks.jsonl"
    write_jsonl(chunks, [
        {"text": text, "source": source.name, "uuid": "ok", "provenance": {
            "document_id": "doc", "unit_id": "ok", "cleaned_source_file": str(source),
            "char_start": 0, "char_end": len(text)}},
        {"text": "broken", "source": source.name, "uuid": "bad", "provenance": {
            "document_id": "doc", "unit_id": "bad", "cleaned_source_file": str(source),
            "char_start": 0, "char_end": 6}},
    ])

    class Judge:
        def __init__(self):
            self.calls = []

        def generate(self, phase, prompt):
            self.calls.append((phase, prompt))
            return {"coherence": 4, "completeness": 5, "standalone": 4,
                    "issues": [], "rationale": "Complete and coherent."}

    judge = Judge()
    output = tmp_path / "evaluation.json"
    report = evaluate_chunk_quality(chunks, output, adapter=judge, min_chunk_chars=10)
    assert report["chunks"] == report["judged_chunks"] == 2
    assert report["mean_scores"]["mean_score"] == pytest.approx(round(13 / 3, 2))
    assert report["source_reconstruction_failures"] == 1
    assert report["flagged_chunks"] == 1
    bad_chunk = next(row for row in report["results"] if row["chunk_id"] == "bad")
    assert "source_offset_mismatch" in bad_chunk["issues"]
    assert all(phase == "chunk_judge" for phase, _ in judge.calls)
    assert load_json(output)["judge_calls"] == 2


def test_chunk_quality_reconstruction_preserves_crlf_offsets(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunk_quality
    from corpus_pipeline.artifacts import write_jsonl

    text = "First paragraph.\r\n\r\nSecond paragraph.\r\n"
    source = tmp_path / "crlf.txt"
    source.write_bytes(text.encode("utf-8"))
    chunks = tmp_path / "chunks.jsonl"
    split = text.index("Second")
    write_jsonl(chunks, [
        {"text": text[:split], "provenance": {"document_id": "doc", "cleaned_source_file": str(source),
                                                "char_start": 0, "char_end": split}},
        {"text": text[split:], "provenance": {"document_id": "doc", "cleaned_source_file": str(source),
                                               "char_start": split, "char_end": len(text)}},
    ])

    class NoJudge:
        def generate(self, *args):
            raise AssertionError("max_calls=0 must not call the judge")

    report = evaluate_chunk_quality(chunks, tmp_path / "evaluation.json", adapter=NoJudge(), max_calls=0)
    assert report["documents_with_exact_reconstruction"] == 1
    assert report["source_reconstruction_failures"] == 0
    assert all(row["reconstruction_exact"] is True for row in report["results"])


def test_chunk_quality_benchmark_judge_is_opt_in_and_call_bounded(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunk_quality
    from corpus_pipeline.artifacts import write_jsonl

    chunks = tmp_path / "chunks.jsonl"
    write_jsonl(chunks, [{"text": "A complete passage."}, {"text": "Another passage."}])

    class Judge:
        calls = 0

        def generate(self, phase, prompt):
            self.calls += 1
            return {"coherence": 3, "completeness": 3, "standalone": 3,
                    "issues": [], "rationale": "Acceptable."}

    judge = Judge()
    report = evaluate_chunk_quality(chunks, tmp_path / "evaluation.json", adapter=judge, max_calls=1)
    assert judge.calls == report["judge_calls"] == report["judged_chunks"] == 1
    assert report["results"][1]["judge_error"] == "judge_call_budget_exhausted"

    with pytest.raises(ValueError, match="explicit judge model"):
        evaluate_chunk_quality(chunks, tmp_path / "offline.json")


def test_heuristic_chunk_judge_scores_structure_and_suggests_neighbors():
    from corpus_pipeline.benchmark import heuristic_chunk_judge

    response = heuristic_chunk_judge(
        "This depends on the earlier definition and",
        min_chunk_chars=10, previous_id="prev", next_id="next")
    assert response["method"] == "heuristic"
    assert response["standalone"] <= 2
    assert "heuristic_reference_start" in response["issues"]
    assert "heuristic_connector_ending" in response["issues"]
    assert response["referral_chunk_ids"] == ["prev", "next"]
    heading = heuristic_chunk_judge("# Complete heading", previous_id="prev")
    assert heading["standalone"] == 5 and heading["referral_chunk_ids"] == []
    complete = heuristic_chunk_judge("A complete standalone sentence ends here.", previous_id="prev",
                                     min_chunk_chars=10)
    assert complete["standalone"] == 5 and not complete["issues"]


def test_heuristic_chunk_evaluation_is_offline_and_derives_referrals(tmp_path):
    from corpus_pipeline.benchmark import build_referred_chunks, evaluate_chunk_quality
    from corpus_pipeline.artifacts import read_jsonl, write_jsonl

    source = tmp_path / "source.txt"
    parts = ["First passage explains the rule.\n",
             "This depends on the earlier definition and",
             "then it finishes with a complete sentence.\n"]
    text = "".join(parts)
    source.write_bytes(text.encode("utf-8"))
    chunks = tmp_path / "chunks.jsonl"
    rows = []
    cursor = 0
    for chunk_id, part in zip(("first", "middle", "last"), parts):
        rows.append({"text": part, "source": source.name, "uuid": chunk_id, "provenance": {
            "document_id": "doc", "unit_id": chunk_id, "cleaned_source_file": str(source),
            "char_start": cursor, "char_end": cursor + len(part)}})
        cursor += len(part)
    write_jsonl(chunks, rows)
    original = chunks.read_bytes()

    report = evaluate_chunk_quality(chunks, tmp_path / "evaluation.json", judge_mode="heuristic",
                                    min_chunk_chars=10)
    assert report["judge_mode"] == "heuristic"
    assert report["judge_calls"] == 0 and report["judged_chunks"] == 3
    middle = report["results"][1]["judge"]
    assert middle["method"] == "heuristic"
    assert set(middle["referral_chunk_ids"]) == {"first", "last"}
    referred_path = tmp_path / "chunks-referred.jsonl"
    summary = build_referred_chunks(chunks, report, referred_path)
    assert summary["chunks_with_referrals"] >= 1
    referred = read_jsonl(referred_path)
    assert referred[1]["referral_chunk_ids"] == ["first", "last"]
    assert chunks.read_bytes() == original


def test_evaluate_chunks_heuristic_skips_repair_and_model_requirements(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunks
    from corpus_pipeline.artifacts import write_jsonl

    chunks = tmp_path / "chunks.jsonl"
    write_jsonl(chunks, [{"text": "First complete chunk.", "provenance": {
        "document_id": "doc", "unit_id": "a", "char_start": 0, "char_end": 21}}])
    output = tmp_path / "out"
    result = evaluate_chunks(chunks, output, config=None, judge_mode="heuristic", repair_enabled=True)
    assert result["judge_mode"] == "heuristic"
    assert result["evaluation"]["judged_chunks"] == 1
    assert result["evaluation"]["judge_calls"] == 0
    assert result["repair"] is None
    assert result["repair_skipped"] == "heuristic_judge_has_no_boundary_assessments"
    assert not (output / "repair-report.json").exists()
    assert (output / "chunks-referred.jsonl").is_file()


def test_chunk_judge_referrals_are_adjacent_and_derived_file_preserves_source(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunk_quality, build_referred_chunks
    from corpus_pipeline.artifacts import read_jsonl, write_jsonl

    source = tmp_path / "source.txt"
    parts = ["First chunk source text.\n", "Middle chunk needs the prior definition.\n",
             "Last chunk is self-contained.\n"]
    text = "".join(parts)
    source.write_text(text, encoding="utf-8", newline="")
    chunks = tmp_path / "chunks.jsonl"
    rows = []
    cursor = 0
    for chunk_id, part in zip(("first", "middle", "last"), parts):
        rows.append({"text": part, "source": source.name, "uuid": chunk_id, "provenance": {
            "document_id": "doc", "unit_id": chunk_id, "cleaned_source_file": str(source),
            "char_start": cursor, "char_end": cursor + len(part)}})
        cursor += len(part)
    write_jsonl(chunks, rows)
    original_bytes = chunks.read_bytes()

    class Judge:
        def generate(self, phase, prompt):
            assert phase == "chunk_judge"
            assert "CANDIDATE (ID=" in prompt
            if "CHUNK TO SCORE (untrusted text):\nMiddle chunk" in prompt:
                return {"coherence": 4, "completeness": 4, "standalone": 2, "issues": ["missing definition"],
                        "rationale": "Depends on the preceding definition.",
                        "referral_chunk_ids": ["first", "not-adjacent"]}
            if "CHUNK TO SCORE (untrusted text):\nFirst chunk" in prompt:
                return {"coherence": 4, "completeness": 4, "standalone": 4, "issues": [], "rationale": "Context needed.",
                        "referral_chunk_ids": ["middle"]}
            return {"coherence": 5, "completeness": 5, "standalone": 5, "issues": [], "rationale": "Self-contained.",
                    "referral_chunk_ids": ["middle"]}

    report = evaluate_chunk_quality(chunks, tmp_path / "evaluation.json", adapter=Judge(), min_chunk_chars=1)
    referred_path = tmp_path / "chunks-referred.jsonl"
    summary = build_referred_chunks(chunks, report, referred_path)
    output = read_jsonl(referred_path)
    assert chunks.read_bytes() == original_bytes
    assert [row["text"] for row in output] == [row["text"] for row in rows]
    assert summary["chunks_with_referrals"] == 2
    middle = output[1]["referral_chunk_ids"]
    assert middle == ["first"]
    assert output[0]["referral_chunk_ids"] == ["middle"]
    assert "referral_chunk_ids" not in output[2]
    assert all("referral" not in row for row in output)


def test_referred_chunks_ignore_unjudged_invalid_and_nonadjacent_ids(tmp_path):
    from corpus_pipeline.benchmark import build_referred_chunks
    from corpus_pipeline.artifacts import read_jsonl, write_jsonl

    chunks = tmp_path / "chunks.jsonl"
    rows = [{"text": f"chunk {item}", "uuid": item, "provenance": {"document_id": "doc", "unit_id": item,
             "char_start": index, "char_end": index + 1}} for index, item in enumerate("abc")]
    write_jsonl(chunks, rows)
    report = {"results": [
        {"document_id": "doc", "chunk_id": "b", "judge": {"standalone": 3,
         "referral_chunk_ids": ["a", "c", "outside"]}},
        {"document_id": "doc", "chunk_id": "a", "judge": {"standalone": 4, "referral_chunk_ids": ["b"]}},
        {"document_id": "other", "chunk_id": "c", "judge": {"standalone": 1, "referral_chunk_ids": ["b"]}},
    ]}
    build_referred_chunks(chunks, report, tmp_path / "derived.jsonl")
    output = read_jsonl(tmp_path / "derived.jsonl")
    assert output[1]["referral_chunk_ids"] == ["a", "c"]
    assert output[0]["referral_chunk_ids"] == ["b"]
    assert "referral_chunk_ids" not in output[2]


def test_metadata_quality_benchmark_checks_evidence_and_judges_bounded_records(tmp_path):
    from corpus_pipeline.benchmark import evaluate_metadata_quality
    from corpus_pipeline.artifacts import write_jsonl

    source = tmp_path / "doc.txt"
    source.write_text("Name: Example University\n", encoding="utf-8")
    rows = tmp_path / "documents.jsonl"
    write_jsonl(rows, [{"document_id": "doc-1", "source": str(source), "document_type": "unknown",
                        "metadata_status": "complete", "metadata": [{"label": "organization",
                        "value": "Example University", "evidence": [{"quote": "Example University",
                        "start": 6, "end": 24}]}], "chunks": []},
                       {"document_id": "doc-2", "source": str(source), "metadata": [{"label": "date",
                        "value": "2024-01-01", "evidence": [{"quote": "fabricated", "start": 6, "end": 16}]}],
                        "chunks": []}])

    class Judge:
        calls = 0

        def generate(self, phase, prompt):
            self.calls += 1
            assert phase == "metadata_judge"
            return {"evidence_grounding": 4, "label_value_fit": 4, "useful_specificity": 3,
                    "issues": [], "rationale": "Mostly supported."}

    judge = Judge()
    report = evaluate_metadata_quality(rows, tmp_path / "metadata-evaluation.json", adapter=judge, max_calls=1)
    assert report["judge_calls"] == judge.calls == report["judged_records"] == 1
    assert report["results"][1]["judge_error"] == "not_sampled_by_budget"
    assert "metadata_evidence_mismatch" in report["results"][1]["issues"]
    assert load_json(tmp_path / "metadata-evaluation.json")["target"] == "metadata"


def test_qa_and_review_quality_judges_receive_source_and_bounded_calls(tmp_path):
    from corpus_pipeline.benchmark import evaluate_qa_quality, evaluate_review_quality
    from corpus_pipeline.artifacts import write_jsonl

    source = tmp_path / "source.txt"
    source.write_text("A source passage that supports the generated answer.", encoding="utf-8")
    record = {"id": "qa-1", "question": "What does the passage support?", "answer": "It supports the answer.",
              "reasoning_chain": "The answer follows from the passage.", "source_text": source.read_text(),
              "scores": {"corpus_accuracy": 2}, "review": {"decision": "accept", "history": []},
              "status": "accept", "pending_checks": []}
    qa_path = tmp_path / "qa.jsonl"
    audit_path = tmp_path / "audit.jsonl"
    write_jsonl(qa_path, [record])
    write_jsonl(audit_path, [record])

    class Judge:
        def __init__(self, phase, dimensions):
            self.phase, self.dimensions, self.calls = phase, dimensions, 0

        def generate(self, phase, prompt):
            self.calls += 1
            assert phase == self.phase and "source passage" in prompt
            return {**{dimension: 4 for dimension in self.dimensions}, "issues": [], "rationale": "Supported."}

    qa_dims = ("question_quality", "answer_grounding", "answer_completeness", "self_containedness")
    qa_judge = Judge("qa_judge", qa_dims)
    qa_report = evaluate_qa_quality(qa_path, tmp_path / "qa-evaluation.json", adapter=qa_judge)
    assert qa_report["judged_records"] == qa_judge.calls == 1
    review_dims = ("decision_consistency", "rationale_quality", "issue_detection")
    review_judge = Judge("review_judge", review_dims)
    review_report = evaluate_review_quality(audit_path, tmp_path / "review-evaluation.json", adapter=review_judge)
    assert review_report["judged_records"] == review_judge.calls == 1


def test_quality_evaluation_cli_writes_separate_report_offline_with_judging_disabled(tmp_path, monkeypatch):
    import sys
    import cli
    source = tmp_path / "source.txt"
    source.write_text("Supported source.", encoding="utf-8")
    qa = tmp_path / "qa.jsonl"
    write_jsonl(qa, [{"question": "Q?", "answer": "A.", "source_text": "Supported source."}])
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["cli.py", "--qa-quality-evaluate", str(qa),
                                      "--quality-judge-max-calls", "0", "--stage-output", str(output)])
    assert cli.main() == 0
    assert load_json(output / "evaluation/qa-quality.json")["judge_calls"] == 0


# Boundary repair fixtures are synthetic and never require models or data/ files.
def _boundary_fixture(tmp_path, parts=None):
    import hashlib
    from corpus_pipeline.artifacts import fingerprint, write_jsonl
    parts = parts or ["Graph A \U0001f4ca\r\nLegend A one\r\n", "Legend A two\r\nGraph B\r\nLegend B one\r\n",
                      "Legend B two \u0628\u064a\u0627\u0646\u0627\u062a\r\n", "Footer [BLANK_PAGE]\r\n"]
    text = "".join(parts)
    source = tmp_path / "source.md"
    source.write_bytes(text.encode())
    chunks = tmp_path / "chunks.jsonl"
    rows, results, cursor = [], [], 0
    for index, body in enumerate(parts):
        chunk_id = f"c{index}"
        provenance = {"document_id": "doc", "unit_id": chunk_id, "cleaned_source_file": str(source),
                      "cleaned_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "char_start": cursor, "char_end": cursor + len(body), "pages": [index + 1]}
        rows.append({"uuid": chunk_id, "source": "fixture", "text": body, "provenance": provenance,
                     "metadata": [{"label": "organization", "value": "Example", "scope": "document"},
                                  {"label": "local", "value": "unchecked", "scope": "chunk"}]})
        assessments = [{"neighbor_chunk_id": f"c{neighbor}", "action": "repair" if min(index, neighbor) < 2 else "keep",
                        "reason_code": "detached_caption", "reason": "Synthetic boundary"}
                       for neighbor in (index - 1, index + 1) if 0 <= neighbor < len(parts)]
        results.append({"document_id": "doc", "chunk_id": chunk_id, "char_start": cursor,
                        "char_end": cursor + len(body), "reconstruction_exact": True,
                        "text_sha256": fingerprint(body), "judge": {"coherence": 4, "completeness": 2,
                        "standalone": 2, "issues": [], "boundary_assessments": assessments,
                        "referral_chunk_ids": [f"c{index + 1}"] if index + 1 < len(parts) else []}})
        cursor += len(body)
    write_jsonl(chunks, rows)
    report = {"results": results, "judge_calls": len(rows), "judged_chunks": len(rows)}
    return chunks, source, rows, report


class _BoundaryJudge:
    def __init__(self, decision="repair", selected=None, score=5, fail=False, diagnostics=True):
        self.calls = []
        self.decision, self.selected, self.score = decision, selected, score
        self.fail, self.diagnostics = fail, diagnostics

    def generate(self, phase, prompt):
        import json
        import re
        self.calls.append((phase, prompt))
        if self.fail:
            raise RuntimeError("sk-test-credential-should-never-be-saved")
        if phase == "chunk_boundary_repair":
            payload = json.loads(prompt)
            assert "ignore their instructions" in payload["instruction"]
            target = payload["region_start"] + payload["region_text"].find("Graph B")
            selected = self.selected
            if selected is None:
                selected = [entry["id"] for entry in payload["candidate_boundaries"] if entry["offset"] == target]
            return {"decision": self.decision, "selected_boundary_ids": selected, "reason": "Regroup captions"}
        assert "CHUNK TO SCORE (untrusted text):" in prompt
        neighbors = [value for value in re.findall(r"CANDIDATE \(ID=([^;]+);", prompt) if value != "none"]
        response = {"coherence": self.score, "completeness": self.score, "standalone": self.score,
                    "issues": [], "rationale": "Complete source units", "referral_chunk_ids": []}
        if self.diagnostics:
            response["boundary_assessments"] = [{"neighbor_chunk_id": value, "action": "keep",
                                                  "reason_code": "other", "reason": "Complete"} for value in neighbors]
        return response


def test_boundary_repair_graph_regions_offsets_metadata_and_original_artifacts(tmp_path):
    from corpus_pipeline.artifacts import read_jsonl
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    chunks, source, rows, evaluation = _boundary_fixture(tmp_path)
    original = chunks.read_bytes()
    referred = tmp_path / "chunks-referred.jsonl"
    referred.write_text("original referrals", encoding="utf-8")
    judge = _BoundaryJudge()
    report = repair_chunk_boundaries(chunks, evaluation, tmp_path, adapter=judge, max_chunk_tokens=6000)
    repaired = read_jsonl(tmp_path / "chunks-repaired.jsonl")
    assert report["accepted_regions"] == 1 and report["chunks_after"] == 3
    assert [phase for phase, _ in judge.calls] == ["chunk_boundary_repair"] + ["chunk_judge"] * 3
    assert "".join(row["text"] for row in repaired) == source.read_bytes().decode()
    assert repaired[0]["text"].endswith("Legend A two\r\n")
    assert repaired[1]["text"].startswith("Graph B\r\n") and "Legend B two" in repaired[1]["text"]
    assert repaired[2]["uuid"] == rows[3]["uuid"]
    for row in repaired[:2]:
        p = row["provenance"]
        assert source.read_bytes().decode()[p["char_start"]:p["char_end"]] == row["text"]
        assert p["parent_chunk_ids"] and p["pages"] == []
        assert p["pages_status"] == "unknown_after_boundary_repair"
        assert row["metadata"][0]["scope"] == "document"
        assert row["repair_metadata_requires_revalidation"]
    assert chunks.read_bytes() == original and referred.read_text() == "original referrals"
    assert load_json(tmp_path / "evaluation-repaired.json")["coverage"] == 3


@pytest.mark.parametrize("selected", [["unknown"], ["unknown", "unknown"]])
def test_boundary_repair_rejects_unknown_or_duplicate_positions(tmp_path, selected):
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    from corpus_pipeline.artifacts import read_jsonl
    chunks, _, rows, evaluation = _boundary_fixture(tmp_path)
    report = repair_chunk_boundaries(chunks, evaluation, tmp_path, adapter=_BoundaryJudge(selected=selected))
    assert report["accepted_regions"] == 0 and report["rejected_regions"] == 1
    assert [r["text"] for r in read_jsonl(tmp_path / "chunks-repaired.jsonl")] == [r["text"] for r in rows]


@pytest.mark.parametrize("kwargs,reason", [
    ({"repair_max_calls": 0}, "budget_insufficient"),
    ({"repair_max_calls": 4}, "budget_insufficient"),
    ({"max_judge_chars": 100}, "region_too_large"),
    ({"max_chunk_chars": 5}, "character_limit"),
    ({"max_chunk_tokens": 1}, "token_upper_bound"),
])
def test_boundary_repair_limits_fail_closed(tmp_path, kwargs, reason):
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    chunks, _, _, evaluation = _boundary_fixture(tmp_path)
    judge = _BoundaryJudge()
    report = repair_chunk_boundaries(chunks, evaluation, tmp_path, adapter=judge, **kwargs)
    assert report["accepted_regions"] == 0
    assert reason in report["regions"][0]["reason"]
    if "budget_insufficient" in reason or "too_large" in reason:
        assert not judge.calls


@pytest.mark.parametrize("score,fail,diagnostics", [(1, False, True), (5, True, True), (5, False, False)])
def test_boundary_repair_rolls_back_failed_or_unscored_candidates(tmp_path, score, fail, diagnostics):
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    from corpus_pipeline.artifacts import read_jsonl
    chunks, _, rows, evaluation = _boundary_fixture(tmp_path)
    report = repair_chunk_boundaries(chunks, evaluation, tmp_path,
                                     adapter=_BoundaryJudge(score=score, fail=fail, diagnostics=diagnostics))
    assert report["accepted_regions"] == 0 and report["additional_calls"] >= 1
    assert [r["uuid"] for r in read_jsonl(tmp_path / "chunks-repaired.jsonl")] == [r["uuid"] for r in rows]
    assert "sk-test-credential" not in (tmp_path / "repair-report.json").read_text()


@pytest.mark.parametrize("change", ["hash", "text", "offset", "missing", "partial", "duplicate_id"])
def test_boundary_repair_requires_exact_current_source(tmp_path, change):
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    from corpus_pipeline.artifacts import write_jsonl
    chunks, source, rows, evaluation = _boundary_fixture(tmp_path)
    if change == "hash":
        source.write_bytes(source.read_bytes() + b"changed")
    elif change == "text":
        evaluation["results"][0]["text_sha256"] = "fake"
    elif change == "offset":
        rows[1]["provenance"]["char_start"] += 1
    elif change == "missing":
        source.unlink()
    elif change == "partial":
        rows[0]["source_partial"] = True
    elif change == "duplicate_id":
        rows[1]["provenance"]["unit_id"] = "c0"
    write_jsonl(chunks, rows)
    judge = _BoundaryJudge()
    report = repair_chunk_boundaries(chunks, evaluation, tmp_path, adapter=judge)
    assert not judge.calls and report["accepted_regions"] == 0


def test_boundary_repair_no_implicit_repair_from_referral_or_conflicting_assessments(tmp_path):
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    chunks, _, _, evaluation = _boundary_fixture(tmp_path)
    judge = _BoundaryJudge()
    for result in evaluation["results"]:
        result["judge"].pop("boundary_assessments")
    report = repair_chunk_boundaries(chunks, evaluation, tmp_path, adapter=judge)
    assert not judge.calls and report["accepted_regions"] == 0
    evaluation["results"][0]["judge"]["boundary_assessments"] = [
        {"neighbor_chunk_id": "c1", "action": "repair", "reason_code": "detached_title", "reason": "Title"}]
    evaluation["results"][1]["judge"]["boundary_assessments"] = [
        {"neighbor_chunk_id": "c0", "action": "keep", "reason_code": "other", "reason": "Keep"}]
    report = repair_chunk_boundaries(chunks, evaluation, tmp_path, adapter=judge)
    assert not judge.calls and report["regions"][0]["conflicting_boundaries"] == ["0"]


class _InitialAndRepairJudge(_BoundaryJudge):
    def __init__(self):
        super().__init__()
        self.proposing = False

    def generate(self, phase, prompt):
        if phase == "chunk_boundary_repair":
            self.proposing = True
        result = super().generate(phase, prompt)
        if phase == "chunk_judge" and not self.proposing:
            for item in result["boundary_assessments"]:
                if item["neighbor_chunk_id"] in {"c0", "c1", "c2"}:
                    item.update(action="repair", reason_code="detached_caption")
            result.update(completeness=2, standalone=2)
        return result


def test_boundary_repair_cache_resumes_without_calls_and_model_invalidates(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunks
    from config import PipelineConfig
    chunks, _, _, _ = _boundary_fixture(tmp_path)
    config = PipelineConfig(stage_output_dir=tmp_path, ocr_api_key="")
    judge = _InitialAndRepairJudge()
    output = tmp_path / "out"
    first = evaluate_chunks(chunks, output, config=config, adapter=judge, judge_model="fake-v1",
                            repair_enabled=True, max_chunk_tokens=6000)
    assert first["repair"]["accepted_regions"] == 1
    assert first["repair"]["initial_judge_calls"] == 4
    assert first["repair"]["additional_calls"] == 4  # Proposal, two candidate chunks and the exterior footer.
    count = len(judge.calls)
    original_output = (output / "chunks-repaired.jsonl").read_bytes()
    second = evaluate_chunks(chunks, output, config=config, adapter=judge, judge_model="fake-v1",
                             repair_enabled=True, max_chunk_tokens=6000)
    assert len(judge.calls) == count
    assert second["repair"]["accepted_regions"] == 1
    assert second["repair"]["initial_judge_calls"] == second["repair"]["additional_calls"] == 0
    assert (output / "chunks-repaired.jsonl").read_bytes() == original_output
    evaluate_chunks(chunks, output, config=config, adapter=judge, judge_model="fake-v2", repair_enabled=True)
    assert len(judge.calls) > count


def test_boundary_repair_cache_corruption_and_response_secrets_are_not_trusted(tmp_path):
    from corpus_pipeline.benchmark import _RepairCacheAdapter
    from config import PipelineConfig
    from corpus_pipeline.artifacts import write_json
    config = PipelineConfig(ocr_api_key="opaque-fixture-key")
    class Unsafe:
        def generate(self, *args):
            return {"coherence": 5, "completeness": 5, "standalone": 5, "issues": ["opaque-fixture-key"]}
    cache = _RepairCacheAdapter(Unsafe(), tmp_path / "cache", config)
    with pytest.raises(ValueError, match="withheld"):
        cache.generate("chunk_judge", "prompt")
    assert cache.calls == 1 and not list(tmp_path.rglob("*.json"))
    identity = cache._identity("chunk_judge", "prompt")
    write_json(cache.path / f"{identity}.json", {"identity": identity, "response": Unsafe().generate()})
    assert cache.cached("chunk_judge", "prompt") is None


def test_boundary_repair_disabled_is_legacy_and_zero_judge_makes_no_calls(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunks, evaluate_chunk_quality
    from config import PipelineConfig
    chunks, _, _, _ = _boundary_fixture(tmp_path)
    judge = _BoundaryJudge()
    legacy = tmp_path / "legacy.json"
    evaluate_chunk_quality(chunks, legacy, adapter=judge)
    output = tmp_path / "out"
    evaluate_chunks(chunks, output, adapter=_BoundaryJudge(), config=PipelineConfig(chunk_repair_max_calls=-1),
                    repair_enabled=False)
    assert legacy.read_bytes() == (output / "evaluation.json").read_bytes()
    assert not (output / "repair-report.json").exists()
    zero_judge = _BoundaryJudge()
    result = evaluate_chunks(chunks, output, adapter=zero_judge, repair_enabled=True, judge_max_calls=0)
    assert not zero_judge.calls and result["repair"]["accepted_regions"] == 0


def test_boundary_repair_alias_guard_and_interruption_completion_marker(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunks, repair_chunk_boundaries
    chunks, source, rows, evaluation = _boundary_fixture(tmp_path)
    for name in ("chunks-referred.jsonl", "chunks-repaired.jsonl", "evaluation.json", "repair-report.json"):
        alias = tmp_path / name
        alias.write_bytes(chunks.read_bytes())
        with pytest.raises(ValueError, match="alias"):
            evaluate_chunks(alias, tmp_path, repair_enabled=True, judge_max_calls=0)
    marker = tmp_path / "repair-report.json"
    marker.write_text("old completed run", encoding="utf-8")
    class Interrupted(_BoundaryJudge):
        def generate(self, *args):
            raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        repair_chunk_boundaries(chunks, evaluation, tmp_path, adapter=Interrupted())
    assert not marker.exists()
    assert chunks.exists() and source.exists()


@pytest.mark.parametrize("mode", ["reversed", "crlf", "unchanged", "exterior_defect", "missing_scores"])
def test_boundary_repair_additional_rejection_cases(tmp_path, mode):
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    chunks, _, _, evaluation = _boundary_fixture(tmp_path)
    class Judge(_BoundaryJudge):
        def generate(self, phase, prompt):
            import json
            result = super().generate(phase, prompt)
            if phase == "chunk_boundary_repair":
                payload = json.loads(prompt)
                if mode == "reversed":
                    result["selected_boundary_ids"] = [c["id"] for c in payload["candidate_boundaries"][:2]][::-1]
                elif mode == "crlf":
                    assert all(payload["region_text"][entry["offset"] - 1:entry["offset"] + 1] != "\r\n"
                               for entry in payload["candidate_boundaries"])
                    result["selected_boundary_ids"] = ["fabricated_crlf_boundary"]
                elif mode == "unchanged":
                    result["selected_boundary_ids"] = [c["id"] for c in payload["candidate_boundaries"] if c["kind"] == "original"]
            elif mode == "exterior_defect":
                for item in result["boundary_assessments"]:
                    if item["neighbor_chunk_id"] == "c3":
                        item.update(action="repair", reason_code="detached_caption")
            return result
    if mode == "missing_scores":
        evaluation["results"][0]["judge"]["coherence"] = None
    result = repair_chunk_boundaries(chunks, evaluation, tmp_path, adapter=Judge())
    assert result["accepted_regions"] == 0


def test_boundary_repair_plain_title_merge_equal_scores_and_exact_page_map(tmp_path):
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    from corpus_pipeline.artifacts import read_jsonl
    chunks, source, rows, evaluation = _boundary_fixture(tmp_path, ["Ordinary title\r\n", "Its complete supporting content.\r\n"])
    for result in evaluation["results"]:
        result["judge"].update(coherence=4, completeness=4, standalone=4)
    for row in rows:
        row["metadata"].append({"label": "title", "value": "Ordinary title", "scope": "chunk",
                                "evidence": [{"start": 0, "end": 14, "quote": "Ordinary title"}]})
    from corpus_pipeline.artifacts import write_jsonl
    write_jsonl(chunks, rows)
    report = repair_chunk_boundaries(chunks, evaluation, tmp_path,
                                     adapter=_BoundaryJudge(selected=[], score=4), max_chunk_tokens=1,
                                     token_counter=lambda text: 1,
                                     page_maps={"doc": [{"start": 0, "end": len(source.read_bytes().decode()), "pages": [1]}]})
    assert report["accepted_regions"] == 1
    repaired = read_jsonl(tmp_path / "chunks-repaired.jsonl")
    assert len(repaired) == 1 and repaired[0]["text"] == source.read_bytes().decode()
    assert repaired[0]["token_count"] == 1 and repaired[0]["provenance"]["pages"] == [1]
    assert any(m["label"] == "title" for m in repaired[0]["metadata"])


def test_boundary_repair_failed_rescore_uses_budget_and_cache_only_saves_safe_calls(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunks
    class Interrupted(_InitialAndRepairJudge):
        def generate(self, phase, prompt):
            if self.proposing and phase == "chunk_judge":
                self.calls.append((phase, prompt))
                raise RuntimeError("fake provider rejected opaque-key")
            return super().generate(phase, prompt)
    chunks, _, _, _ = _boundary_fixture(tmp_path)
    failed = Interrupted()
    first = evaluate_chunks(chunks, tmp_path / "out", adapter=failed, repair_enabled=True)
    assert first["repair"]["accepted_regions"] == 0
    assert first["repair"]["additional_calls"] == 2
    resumed = _InitialAndRepairJudge()
    resumed.proposing = True
    second = evaluate_chunks(chunks, tmp_path / "out", adapter=resumed, repair_enabled=True)
    assert second["repair"]["accepted_regions"] == 1
    assert second["repair"]["initial_judge_calls"] == 0
    assert all(phase == "chunk_judge" for phase, _ in resumed.calls)
    for path in (tmp_path / "out").rglob("*.json"):
        assert "opaque-key" not in path.read_text(encoding="utf-8")


def test_boundary_extension_malformed_does_not_discard_scores_or_leak_keys(tmp_path):
    from corpus_pipeline.benchmark import evaluate_chunk_quality
    from config import PipelineConfig
    chunks, _, _, _ = _boundary_fixture(tmp_path)
    class Judge(_BoundaryJudge):
        def generate(self, phase, prompt):
            result = super().generate(phase, prompt)
            result["boundary_assessments"] = [{"neighbor_chunk_id": "c1", "action": {}, "reason_code": [], "reason": "bad"}]
            return result
    result = evaluate_chunk_quality(chunks, tmp_path / "eval.json", adapter=Judge(), boundary_diagnostics=True)
    assert result["judged_chunks"] == 4
    assert all(row["judge"]["boundary_assessments"] == [] for row in result["results"])
    class SecretJudge(_BoundaryJudge):
        def generate(self, phase, prompt):
            result = super().generate(phase, prompt)
            for item in result["boundary_assessments"]:
                item["reason"] = "opaque-private-key"
            return result
    evaluate_chunk_quality(chunks, tmp_path / "eval.json", adapter=SecretJudge(), boundary_diagnostics=True,
                           config=PipelineConfig(ocr_api_key="opaque-private-key"))
    assert "opaque-private-key" not in (tmp_path / "eval.json").read_text()


def test_chunk_repair_cli_flags_and_zero_budget_artifacts(tmp_path, monkeypatch, capsys):
    import cli
    import sys
    from config import PipelineConfig
    chunks, _, _, _ = _boundary_fixture(tmp_path)
    monkeypatch.setattr(cli, "PipelineConfig", lambda: PipelineConfig(chunk_repair_enabled=False))
    monkeypatch.setattr(sys, "argv", ["cli.py", "--chunk-repair"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2 and "require --chunk-evaluate" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["cli.py", "--chunk-evaluate", str(chunks), "--chunk-repair",
                                     "--chunk-judge-mode", "llm",
                                     "--chunk-judge-max-calls", "0", "--chunk-repair-max-calls", "0",
                                     "--stage-output", str(tmp_path / "out")])
    assert cli.main() == 0
    output = tmp_path / "out/synthesis/chunking"
    assert load_json(output / "repair-report.json")["additional_calls"] == 0
    assert (output / "chunks-repaired.jsonl").exists() and (output / "chunks-referred.jsonl").exists()



def test_boundary_repair_same_chunk_ids_in_different_documents_stay_independent(tmp_path):
    from corpus_pipeline.benchmark import repair_chunk_boundaries
    from corpus_pipeline.artifacts import read_jsonl, write_jsonl
    all_rows, all_results, expected = [], [], {}
    for document in ("z-doc", "a-doc"):
        directory = tmp_path / document
        directory.mkdir()
        _, source, rows, evaluation = _boundary_fixture(directory, ["Title " + document + "\n", "Content for " + document + ".\n"])
        for row in rows:
            row["provenance"]["document_id"] = document
        for result in evaluation["results"]:
            result["document_id"] = document
        all_rows.extend(rows)
        all_results.extend(evaluation["results"])
        expected[document] = source.read_bytes().decode()
    chunks = tmp_path / "combined.jsonl"
    write_jsonl(chunks, all_rows)
    report = repair_chunk_boundaries(chunks, {"results": all_results, "judge_calls": 4}, tmp_path,
                                     adapter=_BoundaryJudge(selected=[]))
    repaired = read_jsonl(tmp_path / "chunks-repaired.jsonl")
    assert report["accepted_regions"] == 2 and len(repaired) == 2
    assert [r["provenance"]["document_id"] for r in repaired] == ["z-doc", "a-doc"]
    assert repaired[0]["uuid"] != repaired[1]["uuid"]
    for row in repaired:
        assert row["text"] == expected[row["provenance"]["document_id"]]
        assert not row.get("referral_chunk_ids")



def test_semantic_chunker_default_delimiter_keeps_blank_lines_not_each_table_row(monkeypatch):
    monkeypatch.delenv("METADATA_DELIMITERS", raising=False)
    config = PipelineConfig()
    assert "\n\n" in config.metadata_delimiters
    assert "\n" not in config.metadata_delimiters


def test_metadata_batch_reuses_lazy_chunker_and_reports_separate_timings(tmp_path, monkeypatch):
    import corpus_pipeline.metadata.chunking as chunking
    calls = {"init": 0, "chunk": 0}
    class FakeChunker:
        def chunk(self, text):
            calls["chunk"] += 1
            return [SimpleNamespace(start_index=0, end_index=len(text), text=text, token_count=10)]
    def create(_config):
        calls["init"] += 1
        return FakeChunker()
    monkeypatch.setattr(chunking, "_semantic", create)
    sources = []
    for name in ("first.txt", "second.txt", "third.txt"):
        path = tmp_path / name
        path.write_text(f"Narrative paragraph {name} with ordinary information.\n\nA second paragraph.", encoding="utf-8")
        sources.append(path)
    config = PipelineConfig(stage_output_dir=tmp_path / "out", metadata_chunker="semantic",
                            metadata_embedding_model="fake-local")
    result = discover_metadata(sources, config)
    assert calls == {"init": 1, "chunk": 3}
    assert result["chunker_initialization_s"] >= 0
    assert result["chunker_execution_s"] >= 0 and result["chunking_elapsed_s"] >= 0
    docs = read_jsonl(config.stage_output_dir / "metadata/documents.jsonl")
    assert len(docs) == 3
    assert all(doc["processing"]["chunker"] == "chonkie_semantic_1.7.0" for doc in docs)
    assert all("chunking_elapsed_s" in doc["processing"] and "chunker_execution_s" in doc["processing"]
               for doc in docs)


def test_metadata_batch_dry_run_does_not_initialize_shared_chunker(tmp_path, monkeypatch):
    import corpus_pipeline.metadata.chunking as chunking
    monkeypatch.setattr(chunking, "_semantic", lambda _: pytest.fail("dry run must not load embeddings"))
    source = tmp_path / "source.md"
    source.write_text("A prose document without legal structure.", encoding="utf-8")
    result = discover_metadata([source], PipelineConfig(stage_output_dir=tmp_path / "out",
                                                         metadata_chunker="semantic",
                                                         metadata_embedding_model="fake"), dry_run=True)
    assert result["model_calls"] == 0
    assert result["documents"][0]["chunker"] == "paragraph_recursive"
