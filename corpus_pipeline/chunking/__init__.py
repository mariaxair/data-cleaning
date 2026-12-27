"""Local-model chunking stage: canonical plan, provenance, contextualization, judge, export.

Pipeline: cleaned TXT/MD -> canonical chunking plan (hard structural sections,
Chonkie 1.7.0 semantic proposals, deterministic integrity fallback — see
service.py) -> Chunks with exact source provenance and context headers ->
grounded contextualization -> standalone judge -> Qdrant payload export. See
chunking-summary.json for per-document diagnostics.
"""

from .chunker import (Chunk, ChunkingReport, build_header, chunk_document,
                      chunk_document_with_report, document_id_for, extract_date,
                      extract_title, source_sha256_for)
from .sentences import detect_language, estimate_tokens, split_sentence_spans, split_sentences
from .service import (CHONKIE_VERSION, LOCAL_EMBEDDING_SCHEME, Section, Span,
                      build_semantic_chunker, chunking_strategy, plan_chunks,
                      recursive_spans, recursive_spans_detailed, structural_sections)

__all__ = [
    "Chunk", "ChunkingReport", "build_header", "chunk_document",
    "chunk_document_with_report", "document_id_for", "extract_date", "extract_title",
    "source_sha256_for", "detect_language", "estimate_tokens", "split_sentence_spans",
    "split_sentences", "CHONKIE_VERSION", "LOCAL_EMBEDDING_SCHEME", "Section", "Span",
    "build_semantic_chunker", "chunking_strategy", "plan_chunks", "recursive_spans",
    "recursive_spans_detailed", "structural_sections",
]