"""Local-model chunking stage: boundaries, contextualization, judge, export.

Pipeline: cleaned TXT/MD -> SaT-aligned sentence segmentation (deterministic
fallback) -> structure+semantic chunking with exact source provenance ->
grounded contextualization (Qwen4 via Basalt) -> standalone judge -> Qdrant
payload export. See chunking-summary.json for per-document diagnostics.
"""

from .chunker import (Block, Chunk, ChunkingReport, build_blocks, build_header,
                      chunk_document, chunk_document_with_report, document_id_for,
                      extract_date, extract_title, source_sha256_for)
from .sentences import (SAT_MODEL, SentenceSegmenter, detect_language, estimate_tokens,
                        split_sentence_spans, split_sentences)

__all__ = [
    "Block", "Chunk", "ChunkingReport", "build_blocks", "build_header",
    "chunk_document", "chunk_document_with_report", "document_id_for",
    "extract_date", "extract_title", "source_sha256_for",
    "SAT_MODEL", "SentenceSegmenter", "detect_language", "estimate_tokens",
    "split_sentence_spans", "split_sentences",
]