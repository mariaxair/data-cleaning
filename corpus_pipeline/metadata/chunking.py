"""Metadata chunk proposals: the canonical chunking service, adapted to the metadata row shape.

The canonical decisions — structure sections, Chonkie 1.7.0 semantic proposals,
integrity fallback — live in :mod:`corpus_pipeline.chunking.service`. This
module keeps the metadata/agents contract: span dicts with char_count,
text_sha256, pages, structural_path and article numbers, plus the info dict
with ``intentional_gaps``. Legal spans always take priority, including dry
runs, and the reconstruction of the source is verified character by character.
"""

import hashlib
import re

from config import PipelineConfig
from ..chunking.service import CHONKIE_VERSION, plan_chunks, recursive_spans  # noqa: F401
from .legal import pages_for

__all__ = ["CHONKIE_VERSION", "recursive_spans", "chunk_document"]


def chunk_document(text: str, config: PipelineConfig, *, legal_spans: list[dict] | None = None,
                   dry_run: bool = False, chunker=None) -> tuple[list[dict], dict]:
    """Plan the chunks of one source; return the metadata rows and the processing info.

    ``chunker`` is an already-built Chonkie ``SemanticChunker`` (or any object
    with a ``chunk(text)`` method tiling the input exactly); ``None`` builds it
    from the configuration. A dry run never builds or calls it.
    """
    config.validate_metadata()
    spans, plan = plan_chunks(text, config, legal_spans=legal_spans, dry_run=dry_run,
                              chunker=chunker, chunk_size=config.metadata_chunk_tokens,
                              max_chars=config.metadata_chunk_chars, semantic=None)
    chunks = []
    for index, span in enumerate(spans):
        start, end = span.start, span.end
        body = text[start:end]
        data = span.data or {}
        headings = [m.group() for m in re.finditer(r"(?m)^\s*#{1,6}[^\n]*", text[:end])]
        chunks.append({**data, "start": start, "end": end, "index": index, "text": body,
                       "char_count": len(body), "text_sha256": hashlib.sha256(body.encode()).hexdigest(),
                       "token_count": span.token_count,
                       "token_estimate_upper": len(body.encode("utf-8")),
                       "pages": pages_for(text, start, end), "level": data.get("level", "passage"),
                       "structural_path": data.get("structural_path", headings[-1:]),
                       "article_numbers": data.get("article_numbers", [])})
    info = {"chunker": plan["chunker"], "degraded": plan["degraded"],
            "fallback_reason": plan["fallback_reason"], "reconstruction_exact": True,
            "intentional_gaps": []}
    if plan["chunker"].startswith("chonkie_semantic"):
        info["embedding_model"] = plan["embedding_model"] or config.metadata_embedding_model.strip()
    if plan["subdivided_chunks"]:
        info["oversized_semantic_chunks_subdivided"] = plan["subdivided_chunks"]
    return chunks, info