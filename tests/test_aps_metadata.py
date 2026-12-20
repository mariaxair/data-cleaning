import json

from config import PipelineConfig
from corpus_pipeline.metadata.aps_jsonl import discover_aps_jsonl
from corpus_pipeline.artifacts import read_jsonl


def config(tmp_path, **kwargs):
    return PipelineConfig(stage_output_dir=tmp_path / "training", metadata_model="fake",
                          metadata_max_calls=10, **kwargs)


def article(uuid, lang, category, text):
    return {"uuid": uuid, "text": text, "lang": lang, "title": "Collected title",
            "source_url": f"https://example.test/{uuid}", "published": "2026-11-02",
            "category": category}


class FakeMetadata:
    def __init__(self):
        self.calls = []

    def generate(self, phase, prompt):
        self.calls.append((phase, prompt))
        return {"observations": [{
            "label": "organization", "value": "MINURSO", "value_type": "string",
            "scope": "document", "assertion": "explicit", "role": "mentioned",
            "evidence": [{"quote": "MINURSO", "start": 18, "end": 25}],
        }]}


def test_aps_pilot_dry_run_samples_without_provider_calls(tmp_path):
    source = tmp_path / "aps.jsonl"
    rows = [article(f"a{i}", "ar" if i % 2 else "fr", f"category-{i % 3}", f"Article content {i}")
            for i in range(20)]
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    result = discover_aps_jsonl(source, config(tmp_path), dry_run=True, max_articles=6, seed=12)
    assert result["total_lines"] == 20
    assert result["selected_articles"] == 6
    assert result["model_calls"] == 0
    assert result["sample_strata"]
    assert not (tmp_path / "training/metadata/aps-pilot/candidates.jsonl").exists()


def test_aps_pilot_preserves_source_metadata_and_requires_review(tmp_path):
    source = tmp_path / "aps.jsonl"
    row = article("one", "en", "World", "A report mentions MINURSO and the United Nations.")
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    fake = FakeMetadata()
    output = discover_aps_jsonl(source, config(tmp_path), dry_run=False, adapter=fake,
                                max_articles=1)
    candidate = read_jsonl(tmp_path / "training/metadata/aps-pilot/candidates.jsonl")[0]
    assert output["processed"] == 1 and output["model_calls"] == 1
    assert candidate["source_record"] == row
    assert candidate["metadata_extraction"]["status"] == "needs_review"
    observation = candidate["metadata_extraction"]["observations"][0]
    assert observation["status"] == "needs_review"
    assert observation["evidence_status"] == "verified"
    assert fake.calls[0][0] == "metadata"
    assert "Collected title" in fake.calls[0][1]
    assert json.loads(source.read_text(encoding="utf-8")) == row


def test_aps_pilot_isolates_bad_lines_and_rejects_unverifiable_evidence(tmp_path):
    source = tmp_path / "aps.jsonl"
    row = article("one", "ar", "News", "Only this text is present.")
    source.write_text("not json\n" + json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    class BadEvidence:
        def generate(self, phase, prompt):
            return {"observations": [{"label": "organization", "value": "Made up",
                                      "value_type": "string", "scope": "document",
                                      "assertion": "explicit", "evidence": [
                                          {"quote": "not in source", "start": 0, "end": 13}]}]}

    result = discover_aps_jsonl(source, config(tmp_path), dry_run=False, adapter=BadEvidence(), max_articles=1)
    root = tmp_path / "training/metadata/aps-pilot"
    assert result["malformed_or_empty_lines"] == 1
    assert len(read_jsonl(root / "input-errors.jsonl")) == 1
    candidate = read_jsonl(root / "candidates.jsonl")[0]
    observation = candidate["metadata_extraction"]["observations"][0]
    assert observation["status"] == "rejected"
    assert observation["evidence"] == []


def test_aps_pilot_keeps_inferred_classification_as_uncertain(tmp_path):
    source = tmp_path / "aps.jsonl"
    row = article("one", "en", "World", "The report discusses MINURSO and the Sahara.")
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    class Inferred:
        def generate(self, phase, prompt):
            return {"observations": [{"label": "theme", "value": "regional diplomacy",
                                      "value_type": "string", "scope": "document",
                                      "assertion": "inferred", "role": "topic",
                                      "evidence": [{"quote": "discusses MINURSO and the Sahara",
                                                    "start": 11, "end": 43}]}]}

    discover_aps_jsonl(source, config(tmp_path), dry_run=False, adapter=Inferred(), max_articles=1)
    observation = read_jsonl(tmp_path / "training/metadata/aps-pilot/candidates.jsonl")[0][
        "metadata_extraction"]["observations"][0]
    assert observation["evidence_status"] == "uncertain"
    assert observation["status"] == "uncertain"


def test_aps_pilot_reuses_validated_cache(tmp_path):
    source = tmp_path / "aps.jsonl"
    row = article("one", "en", "World", "A report mentions MINURSO and the United Nations.")
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    fake = FakeMetadata()
    settings = config(tmp_path)
    discover_aps_jsonl(source, settings, dry_run=False, adapter=fake, max_articles=1)
    second = discover_aps_jsonl(source, settings, dry_run=False, adapter=fake, max_articles=1)
    assert second["cache_hits"] == 1 and second["model_calls"] == 0
    assert len(fake.calls) == 1


def test_aps_pilot_accepts_bare_string_quotes(tmp_path):
    """Small local models flatten evidence to strings; the quote is still located exactly."""
    source = tmp_path / "aps.jsonl"
    row = article("one", "en", "World", "A report mentions MINURSO and the United Nations.")
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    class BareQuotes:
        def generate(self, phase, prompt):
            return {"observations": [
                {"label": "organization", "value": "MINURSO", "value_type": "string", "scope": "document",
                 "assertion": "explicit", "role": "mentioned", "evidence": ["report mentions MINURSO"]},
                {"label": "organization", "value": "UNESCO", "value_type": "string", "scope": "document",
                 "assertion": "explicit", "role": "mentioned", "evidence": ["UNESCO"]}]}

    discover_aps_jsonl(source, config(tmp_path), dry_run=False, adapter=BareQuotes(), max_articles=1)
    observations = read_jsonl(tmp_path / "training/metadata/aps-pilot/candidates.jsonl")[0][
        "metadata_extraction"]["observations"]
    assert [o["evidence_status"] for o in observations] == ["verified", "rejected"]
    assert observations[0]["evidence"][0]["quote"] == "report mentions MINURSO"


def test_qa_export_drops_articles_without_usable_metadata_and_writes_clean_document(tmp_path):
    source = tmp_path / "aps.jsonl"
    rows = [article("good", "en", "World", "Title line\r\n\r\n\r\nA report mentions MINURSO.  \r\nEnd."),
            article("empty", "fr", "Monde", "Rien de vérifiable ici.")]
    source.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    class Mixed:
        def generate(self, phase, prompt):
            if "MINURSO" in prompt:
                return {"observations": [
                    {"label": "organization", "value": "MINURSO", "value_type": "string", "scope": "document",
                     "assertion": "explicit", "role": "mentioned", "evidence": [{"quote": "mentions MINURSO"}]},
                    {"label": "organization", "value": "MINURSO", "value_type": "string", "scope": "document",
                     "assertion": "explicit", "role": "mentioned", "evidence": [{"quote": "report mentions MINURSO"}]},
                    {"label": "theme", "value": "peacekeeping", "value_type": "string", "scope": "document",
                     "assertion": "inferred", "role": "topic", "evidence": [{"quote": "A report mentions MINURSO"}]}]}
            return {"observations": [{"label": "organization", "value": "ONU", "value_type": "string",
                                      "scope": "document", "assertion": "explicit", "role": "unknown",
                                      "evidence": [{"quote": "ONU"}]}]}

    result = discover_aps_jsonl(source, config(tmp_path), dry_run=False, adapter=Mixed(), max_articles=2)
    root = tmp_path / "training/metadata/aps-pilot"
    assert result["qa_export"]["exported"] == 1
    assert result["qa_export"]["excluded_reasons"] == {"no_usable_metadata": 1}
    assert read_jsonl(root / "qa_excluded.jsonl")[0]["article_id"] == "empty"
    assert [r["id"] for r in read_jsonl(root / "qa_inputs.jsonl")] == ["good"]

    (document,) = read_jsonl(root / "articles_with_metadata.jsonl")
    assert document["id"] == "good" and document["title"] == "Collected title"
    assert document["text"] == "Title line\n\nA report mentions MINURSO.\nEnd."
    assert document["metadata"]["facts"] == {
        "organization": [{"value": "MINURSO", "role": "mentioned", "evidence": "mentions MINURSO"}]}
    assert document["metadata"]["classifications"]["theme"][0]["value"] == "peacekeeping"
    markdown = (root / "articles_with_metadata.md").read_text(encoding="utf-8")
    assert "| organization | MINURSO | mentioned |" in markdown and "Rien de vérifiable" not in markdown


def test_aps_pilot_matches_quotes_across_source_line_breaks_and_downgrades_themes(tmp_path):
    source = tmp_path / "aps.jsonl"
    row = article("one", "fr", "Monde", "entre les deux parties au\r\nconflit, le Royaume du Maroc et le Front Polisario. "
                                        "Le Front Polisario a répondu.")
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    class Reply:
        def generate(self, phase, prompt):
            return {"observations": [
                {"label": "organization", "value": "Royaume du Maroc", "value_type": "string", "scope": "document",
                 "assertion": "explicit", "role": "unknown",
                 "evidence": [{"quote": "parties au conflit, le Royaume du Maroc"}]},
                {"label": "organization", "value": "Front Polisario", "value_type": "string", "scope": "document",
                 "assertion": "explicit", "role": "unknown", "evidence": [{"quote": "Front  Polisario"}]},
                {"label": "Theme", "value": "conflit régional", "value_type": "string", "scope": "document",
                 "assertion": "explicit", "role": "unknown", "evidence": [{"quote": "deux parties au conflit"}]}]}

    discover_aps_jsonl(source, config(tmp_path), dry_run=False, adapter=Reply(), max_articles=1)
    rows = read_jsonl(tmp_path / "training/metadata/aps-pilot/candidates.jsonl")[0]["metadata_extraction"]["observations"]
    assert rows[0]["evidence_status"] == "verified"
    assert rows[0]["evidence"][0]["quote"] == "parties au\r\nconflit, le Royaume du Maroc"
    assert rows[1]["evidence_status"] == "rejected"  # whitespace-tolerant match is still ambiguous
    assert rows[2]["evidence_status"] == "uncertain" and rows[2]["assertion"] == "inferred"
