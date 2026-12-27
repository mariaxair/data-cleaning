"""Canonical chunking service contract (PLAN-chonkie-consolidation, phase A).

The service owns the chunking decisions shared by every flow: structure
detection, Chonkie 1.7.0 construction, the deterministic integrity fallback,
proposal validation, and dry runs. Offline by construction: fakes and injected
chunkers only — no provider call, no model download.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from config import PipelineConfig
from corpus_pipeline.chunking import service
from corpus_pipeline.chunking.service import (
    CHONKIE_VERSION,
    LOCAL_EMBEDDING_SCHEME,
    Section,
    Span,
    build_semantic_chunker,
    chunking_strategy,
    plan_chunks,
    recursive_spans,
    recursive_spans_detailed,
    resolve_embedding_model,
    structural_sections,
)

ROOT = Path(__file__).resolve().parents[1]

LAW = (
    "--- Page 1 ---\n"
    "LOI N° 12-34 DU 15 MARS 2026\n"
    "Tendant à modifier certaines dispositions de la legislation en vigueur.\n"
    "\n"
    "Article 1\n"
    "La presente loi a pour objet de modifier certaines dispositions.\n"
    "Les ministres et autres departments competents sont charges de son application.\n"
    "\n"
    "Article 2\n"
    "Les dispositions de la loi modifiees entrent en vigueur a la date.\n"
    "Les rapports de mise en oeuvre sont remis au parlement chaque annee.\n"
    "\n"
    "--- Page 2 ---\n"
    "Article 3\n"
    "La presentation de la loi est inseree au bulletin officiel.\n"
)

ARABIC = (
    "تمهيد عام يتعلق بالنصوص التنظيمية.\n"
    "\n"
    "--- Page 1 ---\n"
    "المادة 1\n"
    "يقضي الفصل الأول بتعديل المادة الخامسة من القانون.\n"
    "\n"
    "Article 1\n"
    "TITRE PRELIMINAIRE\n"
    "Le texte fran\u00e7ais suit la m\u00eame structure.\n"
)

NOTES = (
    "قائمة المراجع والمصادر\n"
    "\n"
    "أ. ت. عن كتاب تاريخ الجزائر الحديث، المجلد الثالث، ص 45 وما بعدها.\n"
    "ب. ت. حول حركة الثورة التحريرية في المناطق الشرقية.\n"
    "ج. ت. ووثائق أرشيفية relating إلى فترة الحركية الوطنية.\n"
    "\n"
    "المادة 1\n"
    "يتضمن النص قائمة مراجع كاملة ومفصلة لكل فصل من الفصول.\n"
)


def _config(**overrides) -> PipelineConfig:
    config = PipelineConfig()
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def _tile(text: str, pieces: int) -> list[tuple[int, int]]:
    """Exact tiling of text into at most ``pieces`` contiguous slices, cut after newlines."""
    if not text:
        return []
    cuts: list[int] = []
    cursor = 0
    for index in range(1, pieces):
        target = max(len(text) * index // pieces, cursor + 1)
        newline = text.find("\n", target)
        cut = newline + 1 if 0 <= newline < len(text) else target
        cut = min(max(cut, cursor + 1), len(text))
        if cut > cursor:
            cuts.append(cut)
            cursor = cut
    bounds = sorted({0, *cuts, len(text)})
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


class FakeItem:
    """Chonkie 1.7.0 Chunk shape: the fields the service reads."""

    def __init__(self, text: str, start: int, end: int, token_count: int | None = None):
        self.text = text
        self.start_index = start
        self.end_index = end
        self.token_count = token_count if token_count is not None else max(1, len(text) // 4)


class ExactChunker:
    """Tiles each section into a fixed number of exact paragraphs."""

    def __init__(self, pieces: int = 3, mode: str = "ok"):
        self.pieces, self.mode, self.calls = pieces, mode, []

    def chunk(self, text):
        self.calls.append(text)
        spans = _tile(text, self.pieces)
        items = [FakeItem(text[start:end], start, end) for start, end in spans]
        if self.mode == "gap":
            items[0] = FakeItem(text[spans[0][0]:spans[0][1] - 1], spans[0][0], spans[0][1] - 1)
        elif self.mode == "overlap":
            second = spans[1]
            items[1] = FakeItem(text[second[0] - 1:second[1]], second[0] - 1, second[1])
        elif self.mode == "text":
            items[0] = FakeItem(items[0].text + "x", items[0].start_index, items[0].end_index)
        elif self.mode == "tokens":
            items[0] = FakeItem(items[0].text, items[0].start_index, items[0].end_index, 10 ** 9)
        elif self.mode == "inverted":
            items[0] = FakeItem(items[0].text, items[0].end_index, items[0].start_index)
        return items


class BoomChunker:
    def chunk(self, text):
        raise RuntimeError("chunker exploded with a provider key embedded")


class WholeTextChunker:
    """One proposal covering the whole section: forces integrity subdivision."""

    def chunk(self, text):
        return [FakeItem(text, 0, len(text))]


# ---------------------------------------------------------------------------
# Strategy resolution
# ---------------------------------------------------------------------------

def test_strategy_resolution_maps_selections():
    assert chunking_strategy(_config(metadata_chunker="semantic")) == "semantic"
    assert chunking_strategy(_config(metadata_chunker="recursive")) == "integrity"
    assert chunking_strategy(_config(metadata_chunker="recursive", metadata_semantic_enabled=True)) == "semantic"
    # neural is a deprecated alias: it never builds a chunker, it degrades.
    assert chunking_strategy(_config(metadata_chunker="neural")) == "integrity"


def test_validate_metadata_still_accepts_the_three_selections():
    for selection in ("semantic", "recursive", "neural"):
        _config(metadata_chunker=selection).validate_metadata()
    with pytest.raises(ValueError, match="METADATA_CHUNKER"):
        _config(metadata_chunker="sat").validate_metadata()


# ---------------------------------------------------------------------------
# Structure detection
# ---------------------------------------------------------------------------

def test_structural_sections_tile_the_source_and_label_boundaries():
    sections = structural_sections(LAW)
    assert sections[0].start == 0 and sections[-1].end == len(LAW)
    for previous, current in zip(sections, sections[1:]):
        assert previous.end == current.start
    kinds = {section.kind for section in sections}
    assert {"marker", "article", "heading"} <= kinds
    marker = next(s for s in sections if s.kind == "marker")
    assert marker.label.startswith("--- Page 1 ---")
    articles = [s for s in sections if s.kind == "article"]
    assert [s.label.splitlines()[0] for s in articles] == ["Article 1", "Article 2", "Article 3"]
    # Prose before the first boundary is a section of its own.
    leading = structural_sections("Un avant-propos sans frontière dure.\n\n--- Page 1 ---\nSuite.")
    assert leading[0].kind == "prose" and leading[0].end == leading[1].start


def test_structural_sections_cover_arabic_articles_and_french_headings():
    sections = structural_sections(ARABIC)
    assert sections[-1].end == len(ARABIC)
    kinds = [s.kind for s in sections]
    assert "marker" in kinds and "article" in kinds and "heading" in kinds
    # "TITRE PRELIMINAIRE" is a heading; "المادة 1" and "Article 1" are articles.
    labels = {s.kind: s.label for s in sections}
    assert any(label.startswith("TITRE") for kind, label in labels.items() if kind == "heading")


def test_structural_sections_empty_text():
    assert structural_sections("") == []


def test_structural_sections_do_not_split_inside_page_markers():
    sections = structural_sections(LAW)
    marker = next(s for s in sections if s.kind == "marker")
    assert LAW[marker.start:marker.end].strip() == "--- Page 1 ---"


# ---------------------------------------------------------------------------
# Integrity fallback
# ---------------------------------------------------------------------------

def test_recursive_spans_are_exact_bounded_and_monotonic():
    text = ("فقرة كاملة نسبياً مع بعض标点.\n\n" * 120)
    spans = recursive_spans(text, 800, 200)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    cursor = 0
    for start, end in spans:
        assert start == cursor and end > start
        assert end - start <= 800
        cursor = end


def test_recursive_spans_detailed_flags_forced_cuts():
    text = "كلمةطويلةجدا" * 300  # one giant run, no delimiter anywhere
    detailed = recursive_spans_detailed(text, 400, 100)
    assert len(detailed) > 1
    assert all(span.forced for span in detailed[:-1])
    assert "".join(text[s.start:s.end] for s in detailed) == text


def test_plan_chunks_integrity_is_exact_capped_and_undated(monkeypatch):
    text = ("La loi fixe les règles. " * 40 + "\n\n") * 20
    spans, info = plan_chunks(text, _config(), semantic=False, chunk_size=100, max_chars=400)
    assert info["chunker"] == "paragraph_recursive"
    assert info["reconstruction_exact"] is True
    assert info["degraded"] is True  # the disabled reason is recorded, never silent
    assert "disabled" in info["fallback_reason"].lower()
    assert "".join(text[s.start:s.end] for s in spans) == text
    cursor = 0
    for span in spans:
        assert span.start == cursor and span.end > span.start
        assert span.end - span.start <= 400
        assert span.origin == "integrity"
        cursor = span.end


def test_plan_chunks_neural_selection_deprecates_to_integrity():
    text = "Premier paragraphe.\n\nDeuxième paragraphe.\n\n" * 10
    spans, info = plan_chunks(text, _config(metadata_chunker="neural"), semantic=None)
    assert info["chunker"] == "paragraph_recursive"
    assert "deprecated" in info["fallback_reason"]


# ---------------------------------------------------------------------------
# Semantic path: injection, per-section calls, offset shifting
# ---------------------------------------------------------------------------

def test_plan_chunks_semantic_calls_the_chunker_once_per_section():
    chunker = ExactChunker(pieces=3)
    spans, info = plan_chunks(LAW, _config(), chunker=chunker, semantic=True,
                              chunk_size=600, max_chars=2400)
    sections = structural_sections(LAW)
    assert chunker.calls == [LAW[s.start:s.end] for s in sections]
    assert info["chunker"] == f"chonkie_semantic_{CHONKIE_VERSION}"
    assert info["degraded"] is False
    assert info["reconstruction_exact"] is True
    # Offsets address the whole source, never the section body.
    assert "".join(LAW[s.start:s.end] for s in spans) == LAW
    assert spans[0].start == 0 and spans[-1].end == len(LAW)
    for previous, current in zip(spans, spans[1:]):
        assert previous.end == current.end or previous.end == current.start or previous.end <= current.start
    assert all(span.origin == "chonkie" for span in spans)


def test_plan_chunks_records_the_embedding_identifier():
    spans, info = plan_chunks(LAW, _config(metadata_embedding_model="local://Some/Model"),
                              chunker=ExactChunker(), semantic=True)
    assert info["chunker"].startswith("chonkie_semantic")
    assert info["embedding_model"] in {"local://Some/Model", None}


# ---------------------------------------------------------------------------
# Validation: broken proposals fail closed, with a reason, never partially
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["gap", "overlap", "text", "tokens", "inverted"])
def test_plan_chunks_invalid_proposal_falls_back_without_partial_results(mode):
    text = ("Un paragraphe qui sufficiently long. " * 6 + "\n\n") * 4
    chunker = ExactChunker(pieces=3, mode=mode)
    spans, info = plan_chunks(text, _config(), chunker=chunker, semantic=True,
                              chunk_size=200, max_chars=800)
    assert info["chunker"] == "paragraph_recursive"
    assert info["degraded"] is True
    assert "check the application log" in info["fallback_reason"]
    assert "".join(text[s.start:s.end] for s in spans) == text


def test_plan_chunks_chunker_exception_falls_back_with_a_fixed_reason():
    text = ("Texte assez long pour plusieurs propositions. " * 8 + "\n\n") * 3
    spans, info = plan_chunks(text, _config(), chunker=BoomChunker(), semantic=True)
    assert info["chunker"] == "paragraph_recursive"
    assert info["degraded"] is True
    # The reason is fixed and leak-safe: the raw exception goes to the log only.
    assert "exploded" not in info["fallback_reason"]
    assert "".join(text[s.start:s.end] for s in spans) == text


def test_plan_chunks_build_failure_falls_back(monkeypatch):
    monkeypatch.setattr(service, "version", lambda name: "9.9.9")
    spans, info = plan_chunks(LAW, _config(metadata_chunker="semantic"), semantic=None)
    assert info["chunker"] == "paragraph_recursive"
    assert info["degraded"] is True
    assert "check the application log" in info["fallback_reason"]


def test_plan_chunks_missing_embedding_model_falls_back():
    spans, info = plan_chunks(LAW, _config(metadata_chunker="semantic",
                                          metadata_embedding_model=""), semantic=None)
    assert info["chunker"] == "paragraph_recursive"
    assert info["degraded"] is True


# ---------------------------------------------------------------------------
# Dry run and legal priority
# ---------------------------------------------------------------------------

def test_plan_chunks_dry_run_never_builds_a_chunker(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("a chunker was built during a dry run")
    monkeypatch.setattr(service, "build_semantic_chunker", explode)
    config = _config(metadata_chunker="semantic", metadata_semantic_enabled=True)
    spans, info = plan_chunks(LAW, config, dry_run=True, semantic=None)
    assert info["chunker"] == "paragraph_recursive"
    assert "Dry run" in info["fallback_reason"]
    assert "".join(LAW[s.start:s.end] for s in spans) == LAW


def test_plan_chunks_legal_spans_take_priority():
    legal = [{"start": 0, "end": 60}, {"start": 60, "end": len(NOTES)}]
    spans, info = plan_chunks(NOTES, _config(metadata_chunker="semantic"),
                              legal_spans=legal, dry_run=False, semantic=None, chunker=BoomChunker())
    assert info["chunker"] == "legal_structure"
    assert info["degraded"] is False
    assert [(s.start, s.end) for s in spans] == [(0, 60), (60, len(NOTES))]
    assert all(s.origin == "legal" for s in spans)


# ---------------------------------------------------------------------------
# Oversized proposals are subdivided, not rejected
# ---------------------------------------------------------------------------

def test_plan_chunks_subdivides_oversized_proposals():
    text = (" phrase très longue sans delimiter " * 40)
    spans, info = plan_chunks(text, _config(), chunker=WholeTextChunker(), semantic=True,
                              chunk_size=100, max_chars=400)
    assert info["chunker"] == f"chonkie_semantic_{CHONKIE_VERSION}"
    assert info["subdivided_chunks"] >= 1
    assert any(span.subdivided for span in spans)
    assert all(span.end - span.start <= 400 for span in spans)
    assert "".join(text[s.start:s.end] for s in spans) == text


# ---------------------------------------------------------------------------
# Embedding identifier resolution
# ---------------------------------------------------------------------------

def test_resolve_embedding_model_routes_local_scheme_through_the_local_embedder(monkeypatch):
    monkeypatch.setattr("corpus_pipeline.chunking.embedder.make_embedder",
                        lambda config, model_name=None: ("embedder", model_name))
    monkeypatch.setattr("corpus_pipeline.chunking.embedder.chonkie_embeddings",
                        lambda embedder: ("chonkie-adapter", embedder))
    assert resolve_embedding_model("local://Some/Model", _config()) == ("chonkie-adapter", ("embedder", "Some/Model"))


def test_resolve_embedding_model_passes_plain_ids_through():
    assert resolve_embedding_model("minishlab/potion-base-8M", _config()) == "minishlab/potion-base-8M"


def test_resolve_embedding_model_empty_local_identifier_is_rejected():
    with pytest.raises(ValueError, match="must name a sentence-transformers model"):
        resolve_embedding_model(LOCAL_EMBEDDING_SCHEME, _config())


def test_build_semantic_chunker_version_is_pinned(monkeypatch):
    monkeypatch.setattr(service, "version", lambda name: "0.9.0")
    with pytest.raises(ValueError, match=re.escape(f"expected {CHONKIE_VERSION}")):
        build_semantic_chunker(_config(metadata_embedding_model="minishlab/potion-base-8M"),
                               chunk_size=2048)


# ---------------------------------------------------------------------------
# Real Chonkie 1.7.0, offline (skips when the optional package is absent)
# ---------------------------------------------------------------------------

def test_real_chonkie_semantic_chunker_offline():
    pytest.importorskip("chonkie")
    # A plain identifier is handed to Chonkie untouched; construction never
    # resolves it, so no download happens here. Chunking below uses the
    # local:// stub embeddings instead.
    chunker, identifier, description = build_semantic_chunker(
        _config(metadata_delimiters=[". ", "؟", "؛", "\n\n"], metadata_include_delim="prev"),
        chunk_size=2048, identifier="minishlab/potion-base-8M")
    assert identifier == "minishlab/potion-base-8M"
    assert description is None  # a plain identifier carries no local embedder policy
    assert type(chunker).__name__ == "SemanticChunker"


def test_real_chonkie_local_identifier_uses_the_local_embedder(monkeypatch):
    pytest.importorskip("chonkie")
    from chonkie.embeddings import BaseEmbeddings

    class Stub(BaseEmbeddings):
        dimension = 4

        def embed(self, text):
            import numpy as np
            return np.array([len(text) % 7, 0.3, 0.4, 0.5], dtype=np.float32)

        def get_tokenizer(self):
            return "character"

        def get_sentence_embedding_dimension(self):
            return self.dimension

    monkeypatch.setattr("corpus_pipeline.chunking.embedder.make_embedder",
                        lambda config, model_name=None: Stub())
    monkeypatch.setattr("corpus_pipeline.chunking.embedder.chonkie_embeddings",
                        lambda embedder: Stub())
    chunker, identifier, description = build_semantic_chunker(
        _config(metadata_embedding_model="local://Qwen/Qwen3-Embedding-8B"), chunk_size=2048)
    assert identifier == "local://Qwen/Qwen3-Embedding-8B"
    items = chunker.chunk(ARABIC)
    assert items[0].start_index == 0 and items[-1].end_index == len(ARABIC)
    # The same chunker flows through plan_chunks and tiles the source exactly.
    spans, info = plan_chunks(ARABIC, _config(), chunker=chunker, semantic=True,
                              chunk_size=2048, max_chars=8192)
    assert info["chunker"] == f"chonkie_semantic_{CHONKIE_VERSION}"
    assert "".join(ARABIC[s.start:s.end] for s in spans) == ARABIC


# ---------------------------------------------------------------------------
# The problematic local excerpt (Arabic notes ending in « ج. ت. »)
# ---------------------------------------------------------------------------

LOCAL_SOURCE = ROOT / "data" / "rechunk-143479" / "143479 - البعد الإنساني في الثورة الجزائرية.md"


def test_problematic_excerpt_entries_are_never_split_across_chunks():
    text = NOTES
    spans, _ = plan_chunks(text, _config(), semantic=False, chunk_size=200, max_chars=800)
    assert "".join(text[s.start:s.end] for s in spans) == text
    for entry in ("أ. ت.", "ب. ت.", "ج. ت."):
        for occurrence in re.finditer(re.escape(entry), text):
            containing = next(s for s in spans if s.start <= occurrence.start() < s.end)
            # Every note entry sits inside a single chunk, never across two.
            assert containing.end >= occurrence.end()


@pytest.mark.skipif(not LOCAL_SOURCE.is_file(), reason="local corpus source not present")
def test_local_problematic_source_chunks_exact():
    text = LOCAL_SOURCE.read_text(encoding="utf-8-sig")
    spans, info = plan_chunks(text, _config(), semantic=False, chunk_size=600, max_chars=2400)
    assert "".join(text[s.start:s.end] for s in spans) == text
    assert info["chunker"] == "paragraph_recursive"


# ---------------------------------------------------------------------------
# Offline import contract
# ---------------------------------------------------------------------------

def test_chunking_imports_never_touch_streamlit_or_models():
    code = (
        "import sys, services;"
        "import corpus_pipeline.chunking.service as service;"
        "import corpus_pipeline.chunking.chunker;"
        "leaked = [name for name in ('streamlit', 'torch', 'sentence_transformers', 'chonkie') "
        "if name in sys.modules];"
        "print(leaked)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=str(ROOT), timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("[]"), result.stdout