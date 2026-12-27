"""Source-preserving chunk proposals; Chonkie stays optional and lazy."""

import hashlib
import re
from importlib.metadata import version

from config import PipelineConfig
from .legal import pages_for

CHONKIE_VERSION = "1.7.0"
LOCAL_EMBEDDING_SCHEME = "local://"
NEURAL_SUPPORTED_MODELS = (
    "mirth/chonky_distilbert_base_uncased_1",
    "mirth/chonky_modernbert_base_1",
    "mirth/chonky_modernbert_large_1",
)


def _resolve_embedding_model(identifier: str, config: PipelineConfig | None = None):
    """Resolve ``local://`` identifiers through the local embedder; leave other IDs to Chonkie."""
    identifier = identifier.strip()
    if identifier.startswith(LOCAL_EMBEDDING_SCHEME):
        from ..chunking.embedder import chonkie_embeddings, make_embedder
        model_name = identifier[len(LOCAL_EMBEDDING_SCHEME):].strip()
        if not model_name:
            raise ValueError("A local:// embedding identifier must name a sentence-transformers model.")
        return chonkie_embeddings(make_embedder(config or PipelineConfig(), model_name=model_name))
    return identifier


def _semantic(config: PipelineConfig):
    """Explicit enablement may initialize the operator-selected embedding model."""
    if version("chonkie") != CHONKIE_VERSION:
        raise ValueError(f"Unsupported optional chunker version; expected {CHONKIE_VERSION}.")
    if not config.metadata_embedding_model.strip():
        raise ValueError("Set an embedding model explicitly.")
    from chonkie import SemanticChunker
    # 1.7.0 retains these public arguments and Chunk's character-index fields.
    return SemanticChunker(
        embedding_model=_resolve_embedding_model(config.metadata_embedding_model, config),
        threshold=config.metadata_semantic_threshold,
        chunk_size=config.metadata_chunk_tokens, similarity_window=config.metadata_similarity_window,
        skip_window=0, delim=config.metadata_delimiters, include_delim=config.metadata_include_delim)


def _neural(config: PipelineConfig):
    """Build Chonkie's optional neural model chunker only when explicitly selected."""
    if version("chonkie") != CHONKIE_VERSION:
        raise ValueError(f"Unsupported optional chunker version; expected {CHONKIE_VERSION}.")
    if not config.metadata_neural_model.strip():
        raise ValueError("Set a neural chunker model explicitly.")
    if config.metadata_neural_model.strip() not in NEURAL_SUPPORTED_MODELS:
        supported = ", ".join(NEURAL_SUPPORTED_MODELS)
        raise ValueError(f"NeuralChunker in Chonkie {CHONKIE_VERSION} supports only: {supported}")
    from chonkie import NeuralChunker
    return NeuralChunker(model=config.metadata_neural_model.strip(),
                         device_map=config.metadata_neural_device.strip() or "cpu",
                         min_characters_per_chunk=config.metadata_neural_min_chars)


def recursive_spans(text: str, max_chars: int, max_tokens: int) -> list[tuple[int, int]]:
    """Prefer paragraphs/sentences; UTF-8 byte counts bound fallback token estimates."""
    spans, start = [], 0
    while start < len(text):
        end = start
        size = 0
        while end < len(text) and end - start < max_chars:
            cost = len(text[end].encode("utf-8"))
            if size + cost > max_tokens and end > start:
                break
            size += cost
            end += 1
        if end < len(text):
            for separator in ("\n\n", "\n", "؟", "؛", ". ", " "):
                found = text.rfind(separator, start + (end - start) // 2, end)
                if found >= start:
                    end = found + len(separator)
                    break
        spans.append((start, end))
        start = end
    return spans


def chunk_document(text: str, config: PipelineConfig, *, legal_spans: list[dict] | None = None,
                   dry_run: bool = False, chunker=None) -> tuple[list[dict], dict]:
    """Validate reconstruction; legal spans always take priority, including dry runs."""
    config.validate_metadata()
    reason, selected = None, "legal_structure" if legal_spans is not None else "paragraph_recursive"
    semantic_subdivided = 0
    spans = legal_spans
    if spans is None:
        selected_chunker = config.metadata_chunker
        # Preserve the pre-selector API for callers that opt into semantics by
        # setting only metadata_semantic_enabled=True.
        if selected_chunker == "recursive" and config.metadata_semantic_enabled:
            selected_chunker = "semantic"
        if selected_chunker == "semantic" and not dry_run:
            try:
                proposal = (chunker or _semantic(config)).chunk(text) if text else []
                candidate, cursor, subdivided = [], 0, 0
                for item in proposal:
                    start, end = item.start_index, item.end_index
                    if type(start) is not int or type(end) is not int:
                        raise ValueError("Unverified semantic chunk offsets.")
                    body = text[start:end]
                    # Token counts cannot exceed a small multiple of the source
                    # characters; reject clearly broken proposals rather than
                    # silently treating them as merely oversized chunks.
                    if (start != cursor or not start < end <= len(text) or body != item.text or
                            type(item.token_count) is not int or
                            not 0 <= item.token_count <= max(1, len(body)) * 4):
                        raise ValueError("Unverified semantic chunk offsets/text/tokens.")
                    if (item.token_count <= config.metadata_chunk_tokens and
                            end - start <= config.metadata_chunk_chars):
                        candidate.append({"start": start, "end": end, "token_count": item.token_count})
                    else:
                        # Chonkie cannot split a single oversized sentence/paragraph.
                        # Keep its other semantic boundaries and subdivide only the
                        # offending span at deterministic source positions.
                        for offset_start, offset_end in recursive_spans(
                                body, config.metadata_chunk_chars, config.metadata_chunk_tokens):
                            candidate.append({"start": start + offset_start, "end": start + offset_end,
                                              "token_count": None})
                        subdivided += 1
                    cursor = end
                if cursor != len(text):
                    raise ValueError("Incomplete semantic reconstruction.")
                spans, selected = candidate, f"chonkie_semantic_{CHONKIE_VERSION}"
                semantic_subdivided = subdivided
            except Exception:
                import logging
                logging.getLogger(__name__).exception(
                    "Semantic chunker failed; using deterministic fallback")
                # Exceptions can contain paths/credentials; keep a fixed, actionable reason.
                reason = ("Semantic chunking unavailable or failed source validation; "
                          "check the application log for the cause. Using deterministic fallback.")
        elif selected_chunker == "neural" and not dry_run:
            try:
                proposal = (chunker or _neural(config)).chunk(text) if text else []
                candidate, cursor = [], 0
                for item in proposal:
                    start, end = item.start_index, item.end_index
                    if (type(start) is not int or type(end) is not int or start != cursor or
                            not start < end <= len(text) or text[start:end] != item.text or
                            end - start > config.metadata_chunk_chars or
                            len(item.text) < config.metadata_neural_min_chars):
                        raise ValueError("Unverified neural chunk offsets/size.")
                    token_count = item.token_count if type(item.token_count) is int else None
                    candidate.append({"start": start, "end": end, "token_count": token_count})
                    cursor = end
                if cursor != len(text):
                    raise ValueError("Incomplete neural reconstruction.")
                spans, selected = candidate, f"chonkie_neural_{CHONKIE_VERSION}"
            except Exception as exc:
                if config.metadata_neural_model.strip() not in NEURAL_SUPPORTED_MODELS:
                    reason = (f"Neural model is unsupported by Chonkie {CHONKIE_VERSION}; supported IDs: "
                              f"{', '.join(NEURAL_SUPPORTED_MODELS)}. Using deterministic fallback.")
                else:
                    import logging
                    logging.getLogger(__name__).exception("Neural chunker failed; using deterministic fallback")
                    message = str(exc).lower()
                    if "accelerate" in message and ("require" in message or "install" in message):
                        reason = ("Neural model loading requires the optional 'accelerate' package. "
                                  "Install requirements-semantic.txt, then retry; using deterministic fallback.")
                    else:
                        reason = ("Neural chunking failed; check the application log for the cause. "
                                  "Using deterministic fallback.")
        elif selected_chunker == "neural":
            reason = "Dry run: neural model was not initialized; fallback boundaries are provisional."
        elif selected_chunker == "semantic":
            reason = "Dry run: semantic embeddings were not initialized; fallback boundaries are provisional."
        elif selected_chunker == "recursive":
            reason = "Semantic chunking disabled; using deterministic fallback (not semantic boundaries)."
        else:
            reason = "Semantic chunking is selected but not enabled; using deterministic fallback."
        if spans is None:
            spans = [{"start": start, "end": end} for start, end in recursive_spans(
                text, config.metadata_chunk_chars, config.metadata_chunk_tokens)]
    chunks = []
    for index, span in enumerate(spans):
        start, end = span["start"], span["end"]
        body = text[start:end]
        headings = [m.group() for m in re.finditer(r"(?m)^\s*#{1,6}[^\n]*", text[:end])]
        chunks.append({**span, "index": index, "text": body, "char_count": len(body),
                       "text_sha256": hashlib.sha256(body.encode()).hexdigest(),
                       "token_count": span.get("token_count"), "token_estimate_upper": len(body.encode("utf-8")),
                       "pages": pages_for(text, start, end), "level": span.get("level", "passage"),
                       "structural_path": span.get("structural_path", headings[-1:]),
                       "article_numbers": span.get("article_numbers", [])})
    if "".join(chunk["text"] for chunk in chunks) != text:
        raise ValueError("Chunk reconstruction must exactly match the source.")
    info = {"chunker": selected, "degraded": reason is not None, "fallback_reason": reason,
            "reconstruction_exact": True, "intentional_gaps": []}
    if selected.startswith("chonkie_semantic"):
        info["embedding_model"] = config.metadata_embedding_model.strip()
    if semantic_subdivided:
        info["oversized_semantic_chunks_subdivided"] = semantic_subdivided
    return chunks, info
