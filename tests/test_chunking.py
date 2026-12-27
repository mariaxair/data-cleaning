"""Offline chunking tests: fakes only, no network, no embedder weights."""

import hashlib
import json
import re
import sys

import pytest

import cli
from config import PipelineConfig
from corpus_pipeline.artifacts import read_jsonl, write_jsonl
from corpus_pipeline.chunking.chunker import (
    PAGE_PATTERN, Block, build_blocks, chunk_document, chunk_document_with_report,
    document_id_for, extract_date, extract_title, build_header,
)
from corpus_pipeline.chunking.embedder import (
    prefixed, resolve_style, truncate_to_dimensions,
)
from corpus_pipeline.chunking.export import normalize_category, to_payload
from corpus_pipeline.chunking.judge import stratified_sample
from corpus_pipeline.chunking.runner import (
    chunk_paths, export_chunk_files, judge_chunk_files,
)
from corpus_pipeline.chunking.sentences import (
    SentenceSegmenter, detect_language, estimate_tokens, split_sentences,
)

LAW = """LOI N 12-34 DU 15 MARS 2026

Article 1er
La presente loi a pour objet de regir le traitement des donnees a caractere
personnel dans les relations entre personnes morales.

Article 2
Tout traitement de donnees doit faire l'objet d'une declaration prealable
aupres de l'autorite competencee. La autorite delivre un accusé de reception.
"""

ARABIC = """قرار رقم 12-34 بتاريخ 15 مارس 2026

المادة الأولى
يحق للموظف طلب إجازة وفق الشروط المحددة في النص.

المادة الثانية
يقدم الطلب إلى الجهة المختصة للفصل فيه؛ وفي حالة الرفض يكون التسبيب مكتوبًا.
"""


class FakeEmbedder:
    """Topic-keyed deterministic vectors: alpha blocks cluster, beta blocks cluster."""

    model_name = "FAKE-TOPIC"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, *, purpose="passage"):
        self.calls += 1
        vectors = []
        for text in texts:
            words = text.lower().split()
            first = words[0] if words else ""
            if first.startswith("alpha"):
                vector = [0.743, 0.669, 0.0, 0.0]
            elif first.startswith("beta"):
                vector = [0.0, 0.0, 0.743, 0.669]
            else:
                vector = [0.5, 0.5, 0.5, 0.5]
            vectors.append(vector)
        return vectors


class FakeGeneration:
    """Contextualization + judge fakes; counts every generate call."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def generate(self, phase: str, prompt: str) -> dict:
        self.calls.append((phase, prompt))
        if phase == "contextualize":
            marker = prompt.strip()[-60:]
            return {"contextual_text": f"REWRITTEN[{marker}]", "scope_note": "note"}
        if phase == "judge":
            indices = [int(match) for match in re.findall(r'"index": (\d+)', prompt)]
            scores = []
            for index in indices:
                entry = {"index": index,
                         "raw": {"score": 2, "subject_present": False,
                                 "references_resolvable": False,
                                 "understandable_alone": False, "rationale": "needs context"}}
                # Payload lines carry the record's "text" key; the prompt's JSON
                # example also mentions indices but has no "text" key.
                line = next((line for line in prompt.splitlines()
                             if f'"index": {index}' in line and '"text"' in line), "")
                if "contextual_text" in line:
                    entry["contextual"] = {"score": 4, "subject_present": True,
                                           "references_resolvable": True,
                                           "understandable_alone": True,
                                           "rationale": "self-contained"}
                scores.append(entry)
            return {"scores": scores}
        raise AssertionError(f"unexpected phase {phase}")


def make_config(tmp_path, **overrides) -> PipelineConfig:
    defaults = dict(
        stage_output_dir=tmp_path / "training",
        cache_db=tmp_path / "cache.sqlite3",
        chunk_min_tokens=40, chunk_max_tokens=200,
        chunk_contextualize=False,  # offline default; tests opt in explicitly
    )
    defaults.update(overrides)
    return PipelineConfig(**defaults)


# --- sentences / language / tokens -------------------------------------------------

def test_split_sentences_french_decimals_and_abbreviations() -> None:
    assert split_sentences("Le traitement est limité. La durée est de cinq ans.") == [
        "Le traitement est limité.", "La durée est de cinq ans."]
    assert split_sentences("Il mesure 1.5 mètres. Ensuite vient l'autre.") == [
        "Il mesure 1.5 mètres.", "Ensuite vient l'autre."]
    assert split_sentences("Voir l'Art. suivant. La suite ici.") == [
        "Voir l'Art. suivant.", "La suite ici."]


def test_split_sentences_arabic_terminators() -> None:
    sentences = split_sentences("يحق للموظف طلب إجازة؟ الجواب نعم؛ لأن النص واضح.")
    assert sentences == ["يحق للموظف طلب إجازة؟", "الجواب نعم؛", "لأن النص واضح."]


def test_detect_language() -> None:
    assert detect_language(ARABIC) == "ar"
    assert detect_language(LAW) == "fr"
    assert detect_language(
        "The responsible party shall take appropriate measures for security.") == "en"
    assert detect_language("1234 5678 !! ##") == "unknown"


def test_estimate_tokens_is_bounded_and_positive() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("x" * 400) == 100


# --- embedder style / prefixes / truncation -----------------------------------------

def test_resolve_style_detects_families() -> None:
    assert resolve_style("Qwen/Qwen3-Embedding-8B") == "qwen3"
    assert resolve_style("intfloat/multilingual-e5-large") == "e5"
    assert resolve_style("mystery/model", "e5") == "e5"
    assert resolve_style("mystery/model", "qwen3") == "qwen3"
    with pytest.raises(ValueError, match="LOCAL_EMBEDDING_STYLE"):
        resolve_style("mystery/model")


def test_prefixed_is_family_aware() -> None:
    assert prefixed("text", "e5", "query") == "query: text"
    assert prefixed("text", "e5", "passage") == "passage: text"
    assert prefixed("text", "qwen3", "query") == "text"
    assert prefixed("text", "qwen3", "passage") == "text"


def test_truncate_to_dimensions_renormalises() -> None:
    vector = [3.0, 4.0, 0.0, 0.0]  # norm 5
    truncated = truncate_to_dimensions(vector, 2)
    assert truncated == [0.6, 0.8]
    assert truncate_to_dimensions(vector, 0) == vector
    assert truncate_to_dimensions(vector, 8) == vector


# --- blocks and structure ------------------------------------------------------------

def test_build_blocks_classifies_markers_headings_articles() -> None:
    text = "--- Page 1 ---\n\nLOI DE TEST\n\nArticle 1\nPremier article.\n\n" \
           "--- Page 2 ---\n\nArticle 2\nDeuxieme article."
    blocks = build_blocks(text, max_tokens=600)
    kinds = [block.kind for block in blocks]
    assert kinds == ["marker", "heading", "article", "paragraph",
                     "marker", "article", "paragraph"]
    assert blocks[0].pages == [1]
    assert blocks[2].section == "Article 1"
    assert blocks[5].pages == [2]
    assert blocks[2].text.startswith("Article 1")
    assert blocks[5].text.startswith("Article 2")


def test_build_blocks_refragments_oversized_paragraph() -> None:
    sentences = [" Phrase numero " + str(i) + " avec suffisamment de mots pour exister."
                 for i in range(30)]
    text = "TITRE DU DOCUMENT\n\n" + "".join(sentences)
    blocks = build_blocks(text, max_tokens=25)
    assert len(blocks) > 1
    assert all(block.tokens <= 25 + 12 for block in blocks if block.kind != "marker")
    # Every fragment stays within the source text.
    joined = "".join(block.text for block in blocks if block.kind == "paragraph")
    assert "Phrase numero 0" in joined and "Phrase numero 29" in joined


def test_chunk_document_never_splits_inside_a_page_marker() -> None:
    text = (LAW + "\n\n--- Page 2 ---\n\n" + ARABIC.replace("قرار رقم 12-34 بتاريخ 15 مارس 2026",
            "تكملة القانون. " * 40))
    chunks = chunk_document(text, "law.txt", min_tokens=40, max_tokens=120)
    assert len(chunks) > 1
    for chunk in chunks:
        for match in PAGE_PATTERN.finditer(text):
            inside = chunk.offset_start <= match.start() < chunk.offset_end
            if inside:
                # A marker inside the span must be fully contained.
                assert match.end() <= chunk.offset_end
                assert text[match.start():match.end()].strip() == match.group().strip()


def test_chunk_document_offsets_and_headers_are_exact() -> None:
    # The whole document is below min_tokens, so it stays one chunk.
    chunks = chunk_document(LAW, "loi.txt", min_tokens=200, max_tokens=600)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.text == LAW[chunk.offset_start:chunk.offset_end]
    assert chunk.boundary == "structure"
    assert chunk.title == "LOI N 12-34 DU 15 MARS 2026"
    assert chunk.date == "15 MARS 2026"
    assert chunk.language == "fr"
    assert chunk.header == build_header(chunk.title, chunk.section_path,
                                        chunk.page_start, chunk.page_end,
                                        chunk.language, chunk.date)
    assert "[Doc] LOI N 12-34 DU 15 MARS 2026" in chunk.header
    assert "[Date] 15 MARS 2026" in chunk.header
    assert chunk.document_id == document_id_for(LAW)
    assert chunk.source_sha256 == hashlib.sha256(LAW.encode("utf-8")).hexdigest()
    assert chunk.segmentation == "unused"  # no oversized block ever re-fragmented


def test_extract_title_and_date_fallbacks() -> None:
    assert extract_title("texte sans titre", "mon-fichier.txt") == "mon-fichier"
    assert extract_date("aucune date ici") == ""
    assert extract_date("Rapport du 2026-01-05 officialisé.") == "2026-01-05"


def test_semantic_valleys_split_between_topics() -> None:
    alpha = ("alpha bloc complet avec plusieurs phrases pour atteindre la taille minimale "
             "et tester le decoupeur semantique. ")
    beta = ("beta autre sujet entierement different avec plusieurs phrases pour atteindre la "
            "taille minimale et tester le decoupeur. ")
    text = "LOI DE TEST\n\n" + "\n\n".join([alpha] * 2 + [beta] * 2)
    chunks = chunk_document(text, "topics.txt", min_tokens=40, max_tokens=200,
                            embedder=FakeEmbedder(), thresholds={"default": 0.55})
    assert len(chunks) == 2
    assert "alpha" in chunks[0].text and "beta" not in chunks[0].text
    assert "beta" in chunks[1].text
    assert "semantic" in {chunk.boundary for chunk in chunks}


def test_undersized_tail_merges_into_previous() -> None:
    body = ("Il traite des donnees personnelles et les mesures de securite associees. ") * 12
    text = f"LOI DE TEST\n\n{body}\n\nFin."
    chunks = chunk_document(text, "tail.txt", min_tokens=40, max_tokens=600)
    assert len(chunks) == 1
    assert chunks[0].text.endswith("Fin.")
    assert chunks[0].text == text[chunks[0].offset_start:chunks[0].offset_end]


# --- boundary kinds, degraded flags, per-language valleys ----------------------------

def test_oversized_sentence_hard_split_is_degraded() -> None:
    # One sentence with no terminator at all: word-level cut, flagged degraded.
    text = "LOI DE TEST\n\n" + ("mot sans fin " * 200)
    chunks = chunk_document(text, "longue.txt", min_tokens=40, max_tokens=100)
    assert len(chunks) > 1
    assert all(chunk.degraded for chunk in chunks)
    assert {chunk.boundary for chunk in chunks} <= {"degraded"}


def test_report_segmentation_reason_when_segmenter_disabled() -> None:
    sentences = [" Phrase numero " + str(i) + " avec suffisamment de mots pour exister."
                 for i in range(30)]
    text = "TITRE DU DOCUMENT\n\n" + "".join(sentences)
    _, report = chunk_document_with_report(
        text, "frag.txt", min_tokens=20, max_tokens=40, semantic=False,
        segmenter=SentenceSegmenter(model_name=""))
    assert report.segmentation == "deterministic"
    assert report.segmentation_reason == "segmenter disabled"
    assert report.semantic is False and report.semantic_reason == "disabled"
    assert report.degraded_chunks == report.chunks


def test_sat_segmenter_used_when_available(monkeypatch) -> None:
    from types import SimpleNamespace

    class FakeSaT:
        @classmethod
        def from_pretrained(cls, name):
            return cls()

        @staticmethod
        def segment(text):
            # Exact substrings of the source, one per sentence.
            return re.findall(r"[^.]*\.", text)

    monkeypatch.setitem(sys.modules, "wtpsplit", SimpleNamespace(SaT=FakeSaT))
    sentences = [" Phrase numero " + str(i) + " avec suffisamment de mots pour exister."
                 for i in range(20)]
    text = "TITRE DU DOCUMENT\n\n" + "".join(sentences)
    _, report = chunk_document_with_report(
        text, "frag.txt", min_tokens=20, max_tokens=60, semantic=False,
        segmenter=SentenceSegmenter())
    assert report.segmentation == "sat"
    assert report.segmentation_reason == ""


def test_valley_thresholds_are_per_language() -> None:
    from corpus_pipeline.chunking.chunker import _valley_breaks

    blocks = [
        Block("alpha principe français un deux trois quatre", 0, 45, "paragraph"),
        Block("beta principe français un deux trois quatre", 46, 91, "paragraph"),
        Block("alpha english words here now", 92, 115, "paragraph"),
        Block("beta english words here now", 116, 139, "paragraph"),
    ]
    embedder = FakeEmbedder()
    # fr pair: cosine 0 under a 0.9 fr threshold -> break; unknown pair under
    # the 0.5 default -> break; under a 0.0 default -> no break.
    strict = _valley_breaks(blocks, embedder, {"fr": 0.9, "default": 0.5})
    lenient = _valley_breaks(blocks, embedder, {"fr": 0.9, "default": 0.0})
    assert strict == {1, 2, 3}
    assert lenient == {1, 2}


# --- runner: chunk_paths, contextualization, judge, export -----------------------------

def test_chunk_paths_writes_chunks_and_summary(tmp_path) -> None:
    source = tmp_path / "loi.txt"
    source.write_text(LAW + "\n\n" + ARABIC, encoding="utf-8")
    config = make_config(tmp_path)
    summary = chunk_paths([source], config, semantic=False)
    assert summary["documents"] == 1
    assert summary["chunks"] >= 2
    assert summary["embedder"] == "disabled"
    assert summary["embedder_policy"] is None
    assert summary["valley_thresholds"]["default"] == 0.55
    records = read_jsonl(config.stage_output_dir / "chunking/chunks.jsonl")
    assert len(records) == summary["chunks"]
    source_text = LAW + "\n\n" + ARABIC
    assert {record["language"] for record in records} <= {"ar", "fr", "en", "mixed", "unknown"}
    for record in records:
        assert record["text"] == source_text[record["offset_start"]:record["offset_end"]]
        assert record["source_sha256"] == hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    assert summary["files"][0]["segmentation"] in {"sat", "deterministic", "unused"}
    assert (config.stage_output_dir / "chunking/chunking-summary.json").is_file()


def test_chunk_paths_names_chunk_files_after_their_sources(tmp_path) -> None:
    first = tmp_path / "loi.txt"
    first.write_text(LAW, encoding="utf-8")
    second = tmp_path / "arrete.txt"
    second.write_text(ARABIC, encoding="utf-8")
    duplicate = tmp_path / "nested" / "loi.txt"
    duplicate.parent.mkdir()
    duplicate.write_text(LAW + "\n\nSuite distincte pour lever le doublon.\n", encoding="utf-8")
    config = make_config(tmp_path)
    summary = chunk_paths([first, second, duplicate], config, semantic=False)
    output = config.stage_output_dir / "chunking"
    assert (output / "loi-chunks.jsonl").is_file()
    assert (output / "arrete-chunks.jsonl").is_file()
    # Same stem in another folder: the collision gets a numeric suffix.
    assert (output / "loi-2-chunks.jsonl").is_file()
    merged = read_jsonl(output / "chunks.jsonl")
    assert len(merged) == summary["chunks"]
    assert summary["outputs"][str(first)].endswith("loi-chunks.jsonl")
    assert summary["outputs"][str(duplicate)].endswith("loi-2-chunks.jsonl")


def test_chunk_paths_rejects_non_text(tmp_path) -> None:
    source = tmp_path / "loi.pdf"
    source.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="cleaned TXT/MD"):
        chunk_paths([source], make_config(tmp_path), semantic=False)


def test_contextualization_pass_caches_by_content(tmp_path) -> None:
    source = tmp_path / "loi.txt"
    source.write_text(LAW, encoding="utf-8")
    config = make_config(tmp_path)
    fake = FakeGeneration()
    summary = chunk_paths([source], config, semantic=False, contextualize=True, adapter=fake)
    assert summary["contextualization"]["contextualized"] == summary["chunks"]
    records = read_jsonl(config.stage_output_dir / "chunking/chunks.jsonl")
    assert all(record["contextual_text"].startswith("REWRITTEN[") for record in records)
    calls_after_first = len(fake.calls)
    assert calls_after_first == summary["chunks"]
    # Second run: everything comes from the text cache, no model calls.
    summary2 = chunk_paths([source], config, semantic=False, contextualize=True, adapter=fake)
    assert summary2["contextualization"]["cached"] == summary["chunks"]
    assert summary2["contextualization"]["contextualized"] == 0
    assert len(fake.calls) == calls_after_first


def test_contextualization_cache_includes_preceding_line() -> None:
    from corpus_pipeline.chunking.chunker import Chunk
    from corpus_pipeline.chunking.contextualize import preceding_line

    body = "Le principe fixe les regles de la circonscription administrative."
    first = Chunk("d", "s.txt", 0, body, "h", "t", "", "fr", "", 0, len(body), [], None, None, 10, "structure")
    second = Chunk("d", "s.txt", 1, body, "h", "t", "", "fr", "", 0, len(body), [], None, None, 10, "structure")
    assert preceding_line([first, second], 0) == "(none)"
    assert preceding_line([first, second], 1) == body
    assert preceding_line([first], 0) == "(none)"


def test_judge_scores_raw_and_contextual_with_language_breakdown(tmp_path) -> None:
    source = tmp_path / "loi.txt"
    source.write_text(LAW, encoding="utf-8")
    config = make_config(tmp_path, chunk_judge_batch_size=1)
    chunk_paths([source], config, semantic=False, contextualize=True,
                adapter=FakeGeneration())
    records = read_jsonl(config.stage_output_dir / "chunking/chunks.jsonl")
    assert all(record["contextual_text"] for record in records)
    fake = FakeGeneration()
    summary = judge_chunk_files([config.stage_output_dir / "chunking/chunks.jsonl"],
                                config, fake)
    rows = read_jsonl(config.stage_output_dir / "chunking/judge.jsonl")
    assert summary["chunks"] == len(records)
    assert summary["chunks_total"] == len(records)
    assert summary["sampled"] == len(records)
    assert summary["mean_raw"] == 2
    assert summary["mean_contextual"] == 4
    assert summary["delta"] == 2
    assert summary["model_calls"] == len(records)
    assert summary["languages"]["fr"]["chunks"] == len(records)
    assert summary["languages"]["fr"]["delta"] == 2
    assert (config.stage_output_dir / "chunking/judge-summary.json").is_file()
    assert len(rows) == len(records)
    assert all(row["boundary"] in {"structure", "semantic", "degraded"} for row in rows)


def test_judge_records_missing_responses_without_guessing(tmp_path) -> None:
    config = make_config(tmp_path, chunk_judge_batch_size=5)
    records = [{"document_id": "d", "source_file": "s.txt", "chunk_index": 0,
                "text": "fragment orphelin sans sujet.", "language": "fr"}]

    class Broken:
        def generate(self, phase, prompt):
            raise RuntimeError("provider exploded with key=***")

    write_jsonl(tmp_path / "in.jsonl", records)
    summary = judge_chunk_files([tmp_path / "in.jsonl"], config, Broken())
    rows = read_jsonl(tmp_path / "training/chunking/judge.jsonl")
    assert rows[0]["raw"]["score"] is None
    assert rows[0]["raw"]["rationale"] == "missing_response"
    assert summary["mean_raw"] is None
    assert summary["model_calls"] == 1


def test_stratified_sample_round_robins_strata() -> None:
    records = [
        {"language": "ar", "boundary": "structure", "n": 0},
        {"language": "ar", "boundary": "structure", "n": 1},
        {"language": "fr", "boundary": "semantic", "n": 2},
        {"language": "fr", "boundary": "semantic", "n": 3},
        {"language": "en", "boundary": "degraded", "n": 4},
    ]
    assert stratified_sample(records, 0) == records  # 0 = every chunk
    assert stratified_sample(records, 99) == records
    sample = stratified_sample(records, 4)
    # Sorted strata: ar|structure, en|degraded, fr|semantic — one each, then ar again.
    assert [record["n"] for record in sample] == [0, 4, 2, 1]


def test_export_matches_qdrant_payload_contract(tmp_path) -> None:
    source = tmp_path / "loi.txt"
    source.write_text(LAW, encoding="utf-8")
    config = make_config(tmp_path)
    chunk_paths([source], config, semantic=False)
    chunks_file = config.stage_output_dir / "chunking/chunks.jsonl"
    result = export_chunk_files([chunks_file], config)
    target = chunks_file.parent / "chunks.export.jsonl"
    assert result["output"] == str(target)
    payloads = read_jsonl(target)
    assert result["records"] == len(payloads) >= 1
    contract = {"text", "document_id", "source", "primary_category", "reference_categories",
                "language", "page_start", "page_end", "chunk_index", "metadata_status",
                "offset_start", "offset_end", "title"}
    for payload, record in zip(payloads, read_jsonl(chunks_file)):
        assert contract <= set(payload)
        assert payload["document_id"]
        assert payload["primary_category"] != ""
        assert payload["text"]
        # Provenance rides along for the VDB cutover.
        assert payload["source_sha256"] == record["source_sha256"]
        assert payload["boundary"] == record["boundary"]
        assert payload["degraded"] == record["degraded"]
        assert payload["segmentation"] == record["segmentation"]
    assert normalize_category("Chapitre II - Traitement") == "chapitre_ii_traitement"


def test_export_prefers_contextual_text_and_rejects_empty() -> None:
    payload = to_payload({"text": "raw", "contextual_text": "rewrite",
                          "source_file": "s.txt", "chunk_index": 0})
    assert payload["text"] == "rewrite"
    assert payload["raw_text"] == "raw"
    assert payload["contextual_text"] == "rewrite"
    with pytest.raises(ValueError, match="is empty"):
        to_payload({"text": "  ", "source_file": "s.txt", "chunk_index": 3})


# --- chunking CLI stages ---------------------------------------------------------------

def test_cli_chunk_and_export_offline(tmp_path, monkeypatch) -> None:
    source = tmp_path / "loi.txt"
    source.write_text(LAW + "\n\n" + ARABIC, encoding="utf-8")
    root = tmp_path / "training"
    monkeypatch.setattr(sys, "argv", [
        "cli.py", "--chunk", "--no-semantic", "--no-contextualize",
        "--stage-output", str(root), str(source)])
    assert cli.main() == 0
    records = read_jsonl(root / "chunking/chunks.jsonl")
    assert records
    monkeypatch.setattr(sys, "argv", [
        "cli.py", "--export-chunks", "--stage-output", str(root),
        str(root / "chunking/chunks.jsonl")])
    assert cli.main() == 0
    assert (root / "chunking/chunks.export.jsonl").is_file()


def test_cli_contextualize_requires_chunk(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["cli.py", "--contextualize"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


# --- settings validation -----------------------------------------------------------------

def test_chunk_settings_are_validated(monkeypatch) -> None:
    monkeypatch.setenv("CHUNK_MIN_TOKENS", "300")
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "200")
    config = PipelineConfig()
    with pytest.raises(ValueError, match="CHUNK_MIN_TOKENS"):
        config.validate_training()
    monkeypatch.setenv("CHUNK_MIN_TOKENS", "200")
    monkeypatch.setenv("LOCAL_EMBEDDING_STYLE", "e5x")
    config = PipelineConfig()
    with pytest.raises(ValueError, match="LOCAL_EMBEDDING_STYLE"):
        config.validate_training()
    monkeypatch.setenv("LOCAL_EMBEDDING_STYLE", "auto")
    monkeypatch.setenv("EMBEDDING_DEVICE", "gpu")
    config = PipelineConfig()
    with pytest.raises(ValueError, match="EMBEDDING_DEVICE"):
        config.validate_training()


def test_chunk_defaults_come_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("CHUNK_MIN_TOKENS", "120")
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "480")
    monkeypatch.setenv("LOCAL_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-4B")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "2560")
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")
    config = PipelineConfig()
    assert config.chunk_min_tokens == 120 and config.chunk_max_tokens == 480
    assert config.local_embedding_model == "Qwen/Qwen3-Embedding-4B"
    assert config.embedding_dimensions == 2560
    assert config.embedding_device == "cpu"
    config.validate_training()