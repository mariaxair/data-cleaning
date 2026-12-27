"""Canonical chunking decisions: structure detection, Chonkie 1.7.0, integrity fallback.

Every chunking flow (stage-7 documents, metadata/agents exports) goes through
:func:`plan_chunks`: hard structural boundaries (page markers, articles,
headings) tile the source into sections, Chonkie's ``SemanticChunker`` proposes
boundaries inside each section, and the deterministic integrity fallback
(:func:`recursive_spans`) keeps the run alive when the semantic path is
disabled, dry, deprecated, or fails. Proposals are validated against the exact
source (offsets, text, token bounds) before they are accepted; failures fall
back with a recorded reason, never silently.

Chonkie stays optional and lazy: nothing here imports ``chonkie`` at module
scope, and the version is pinned to ``CHONKIE_VERSION`` at construction time.
"""

import logging
import re
from dataclasses import dataclass
from importlib.metadata import version

from config import PipelineConfig
from ..synthesis.passages import PAGE_PATTERN
from ..synthesis.segmentation import ARTICLE_PATTERN

CHONKIE_VERSION = "1.7.0"
LOCAL_EMBEDDING_SCHEME = "local://"

SEMANTIC = "semantic"
INTEGRITY = "integrity"

_HEADING = re.compile(r"(?m)^[ \t]*(?:#+[ \t]*|[A-ZÉÈÀÂÎÔÛ][A-ZÉÈÀÂÎÔÛ0-9 ,:;()«»'’\-–—/]{7,}$)")
_BOUNDARY = re.compile(r"(?im)^[ \t#]*(?:chapitre|chapter|section|الفصل|الباب|القسم|loi|law|قانون)\b[^\n]*")
_SHORT_LINE_COLON = re.compile(r"^[^\n]{0,110}[:—-]$")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Section:
    """One hard-boundary-bounded slice of the source; sections tile [0, len(text))."""

    start: int
    end: int
    label: str
    kind: str  # marker | article | heading | prose


@dataclass(frozen=True)
class Span:
    """A proposed chunk: exact source offsets, recorded token count, provenance flags.

    ``forced`` marks an integrity cut made without any delimiter (the source
    had no boundary inside the span); ``subdivided`` marks a span produced by
    breaking up an oversized proposal. ``origin`` is chonkie | integrity | legal.
    ``data`` carries a legal span's payload (level, structural_path, article
    numbers) through to the metadata row shape.
    """

    start: int
    end: int
    token_count: int | None = None
    forced: bool = False
    subdivided: bool = False
    origin: str = "integrity"
    data: dict | None = None


def _classify_line(stripped: str) -> str:
    if PAGE_PATTERN.match(stripped):
        return "marker"
    if ARTICLE_PATTERN.match(stripped):
        return "article"
    if stripped.startswith("#") or _HEADING.match(stripped) or _BOUNDARY.match(stripped) \
            or _SHORT_LINE_COLON.match(stripped):
        return "heading"
    return "prose"


def structural_sections(text: str) -> list[Section]:
    """Tile the source at hard boundaries: page markers, articles, headings.

    A section starts at a boundary line and ends where the next one starts;
    prose before the first boundary is a section of its own. The tiling is
    exact: ``sections[0].start == 0``, ``sections[-1].end == len(text)``, and
    consecutive sections share their border offset.
    """
    boundaries: list[tuple[int, str, str]] = []
    position, length = 0, len(text)
    while position < length:
        newline = text.find("\n", position)
        line_end = length if newline < 0 else newline
        stripped = text[position:line_end].strip()
        if stripped:
            kind = _classify_line(stripped)
            if kind != "prose":
                boundaries.append((position, kind, stripped[:160]))
        position = line_end + 1
    if not boundaries:
        return [Section(0, length, "", "prose")] if length else []
    sections: list[Section] = []
    if boundaries[0][0] > 0:
        sections.append(Section(0, boundaries[0][0], "", "prose"))
    for index, (start, kind, label) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else length
        sections.append(Section(start, end, label, kind))
    return sections


def recursive_spans_detailed(text: str, max_chars: int, max_tokens: int) -> list[Span]:
    """Integrity fallback: prefer paragraphs/sentences; UTF-8 bytes bound tokens.

    A span that reaches its bound without finding any delimiter in its second
    half is ``forced``: the cut lands mid-stream and is reported as degraded.
    A cut never falls inside a page-marker line: markers carry page provenance,
    so a boundary touching one is pushed past its end.
    """
    spans: list[Span] = []
    markers = [(match.start(), match.end()) for match in PAGE_PATTERN.finditer(text)]
    start = 0
    while start < len(text):
        end = start
        size = 0
        while end < len(text) and end - start < max_chars:
            cost = len(text[end].encode("utf-8"))
            if size + cost > max_tokens and end > start:
                break
            size += cost
            end += 1
        forced = False
        if end < len(text):
            found = -1
            for separator in ("\n\n", "\n", "؟", "؛", ". ", " "):
                found = text.rfind(separator, start + (end - start) // 2, end)
                if found >= start:
                    end = found + len(separator)
                    break
            forced = found < 0
        for marker_start, marker_end in markers:
            if marker_start < end < marker_end:
                end = marker_end
                break
        spans.append(Span(start, end, None, forced=forced))
        start = end
    return spans


def recursive_spans(text: str, max_chars: int, max_tokens: int) -> list[tuple[int, int]]:
    """``(start, end)`` view of :func:`recursive_spans_detailed` (legacy callers)."""
    return [(span.start, span.end) for span in recursive_spans_detailed(text, max_chars, max_tokens)]


def resolve_embedding_model(identifier: str, config: PipelineConfig | None = None):
    """Resolve ``local://`` identifiers through the local embedder; leave other IDs to Chonkie."""
    identifier = identifier.strip()
    if identifier.startswith(LOCAL_EMBEDDING_SCHEME):
        from .embedder import chonkie_embeddings, make_embedder
        model_name = identifier[len(LOCAL_EMBEDDING_SCHEME):].strip()
        if not model_name:
            raise ValueError("A local:// embedding identifier must name a sentence-transformers model.")
        return chonkie_embeddings(make_embedder(config or PipelineConfig(), model_name=model_name))
    return identifier


def build_semantic_chunker(config: PipelineConfig, *, chunk_size: int,
                           identifier: str | None = None) -> tuple:
    """Build Chonkie's ``SemanticChunker`` once; return ``(chunker, identifier, description)``.

    ``identifier`` defaults to ``METADATA_EMBEDDING_MODEL``; ``local://`` routes
    through the local sentence-transformers embedder (the description dict then
    records the embedding policy), any other identifier is handed to Chonkie.
    The optional package version is pinned: an unexpected version fails closed.
    """
    if version("chonkie") != CHONKIE_VERSION:
        raise ValueError(f"Unsupported optional chunker version; expected {CHONKIE_VERSION}.")
    identifier = (identifier or config.metadata_embedding_model).strip()
    if not identifier:
        raise ValueError("Set an embedding model explicitly.")
    from chonkie import SemanticChunker
    description = None
    if identifier.startswith(LOCAL_EMBEDDING_SCHEME):
        from .embedder import chonkie_embeddings, make_embedder
        model_name = identifier[len(LOCAL_EMBEDDING_SCHEME):].strip()
        if not model_name:
            raise ValueError("A local:// embedding identifier must name a sentence-transformers model.")
        embedder = make_embedder(config, model_name=model_name)
        embeddings = chonkie_embeddings(embedder)
        # The policy description is artifact-only: fake/ad-hoc embedders without
        # the EmbeddingModel shape simply carry no description.
        description = (embedder.describe()
                       if hasattr(embedder, "describe") and hasattr(embedder, "model_name") else None)
    else:
        embeddings = identifier
    # 1.7.0 retains these public arguments and Chunk's character-index fields.
    chunker = SemanticChunker(
        embedding_model=embeddings,
        threshold=config.metadata_semantic_threshold,
        chunk_size=chunk_size, similarity_window=config.metadata_similarity_window,
        skip_window=0, delim=config.metadata_delimiters, include_delim=config.metadata_include_delim)
    return chunker, identifier, description


def chunking_strategy(config: PipelineConfig) -> str:
    """Resolve the configured selection to a canonical strategy.

    ``semantic`` selects the semantic path; ``recursive`` follows
    ``METADATA_SEMANTIC_ENABLED``; ``neural`` is a deprecated alias that never
    builds a chunker and degrades to the integrity fallback.
    """
    selection = config.metadata_chunker
    if selection == "semantic":
        return SEMANTIC
    if selection == "recursive":
        return SEMANTIC if config.metadata_semantic_enabled else INTEGRITY
    return INTEGRITY


def _stitch(text: str, spans: list[Span]) -> list[Span]:
    """Close gaps left by whitespace-only sections so spans keep tiling the source."""
    stitched: list[Span] = []
    for span in spans:
        if not stitched:
            if span.start > 0:
                span = Span(0, span.end, span.token_count, span.forced, span.subdivided, span.origin,
                            span.data)
            stitched.append(span)
            continue
        if span.start > stitched[-1].end:
            previous = stitched[-1]
            stitched[-1] = Span(previous.start, span.start, previous.token_count,
                                previous.forced, previous.subdivided, previous.origin, previous.data)
        stitched.append(span)
    if stitched and stitched[-1].end < len(text):
        last = stitched[-1]
        stitched[-1] = Span(last.start, len(text), last.token_count,
                            last.forced, last.subdivided, last.origin, last.data)
    return stitched


def _validated_chonkie(text: str, chunker, chunk_size: int, max_chars: int) -> tuple[list[Span], int]:
    """Chunk each section, validating every proposal against the exact source.

    Offsets are shifted from section-local to source coordinates. A proposal
    that exceeds the token/character bounds is subdivided with the integrity
    fallback (Chonkie cannot split a single oversized sentence); anything else
    — non-int offsets, gaps, overlaps, altered text, impossible token counts,
    an incomplete reconstruction — fails closed for the whole document.
    """
    spans: list[Span] = []
    subdivided = 0
    for section in structural_sections(text):
        body = text[section.start:section.end]
        if not body.strip():
            continue  # whitespace-only sections are absorbed by the stitching pass
        cursor = 0
        for item in chunker.chunk(body):
            start, end = item.start_index, item.end_index
            if type(start) is not int or type(end) is not int:
                raise ValueError("Unverified semantic chunk offsets.")
            piece = body[start:end]
            # Token counts cannot exceed a small multiple of the source
            # characters; reject clearly broken proposals rather than silently
            # treating them as merely oversized chunks.
            if (start != cursor or not start < end <= len(body) or piece != item.text or
                    type(item.token_count) is not int or
                    not 0 <= item.token_count <= max(1, len(piece)) * 4):
                raise ValueError("Unverified semantic chunk offsets/text/tokens.")
            if item.token_count <= chunk_size and end - start <= max_chars:
                spans.append(Span(section.start + start, section.start + end, item.token_count,
                                  origin="chonkie"))
            else:
                base = section.start + start
                for offset in recursive_spans_detailed(piece, max_chars, chunk_size):
                    spans.append(Span(base + offset.start, base + offset.end,
                                      None, forced=offset.forced, subdivided=True, origin="chonkie"))
                subdivided += 1
            cursor = end
        if cursor != len(body):
            raise ValueError("Incomplete semantic reconstruction.")
    return _stitch(text, spans), subdivided


def plan_chunks(text: str, config: PipelineConfig, *, legal_spans: list[dict] | None = None,
                dry_run: bool = False, chunker=None, chunk_size: int | None = None,
                max_chars: int | None = None, semantic: bool | None = None) -> tuple[list[Span], dict]:
    """Plan the chunks of one source; return ``(spans, info)``.

    Legal spans always take priority, including dry runs. Otherwise the
    semantic path (injected chunker or :func:`build_semantic_chunker`) proposes
    boundaries per section; disabled, dry, deprecated, or failed selections
    degrade to the integrity fallback with a recorded reason. ``info`` records
    the selected chunker name, degraded flag, fallback reason, embedding
    identifier, and the count of subdivided oversized proposals.
    """
    chunk_size = chunk_size or config.metadata_chunk_tokens
    max_chars = max_chars or config.metadata_chunk_chars
    if semantic is None:
        semantic = chunking_strategy(config) == SEMANTIC
    name = "paragraph_recursive"
    reason: str | None = None
    embedding_model: str | None = None
    subdivided = 0
    if legal_spans is not None:
        name = "legal_structure"
        spans = [Span(item["start"], item["end"], item.get("token_count"), origin="legal",
                      data=item) for item in legal_spans]
    elif semantic and not dry_run:
        try:
            if chunker is None:
                chunker, identifier, _description = build_semantic_chunker(config, chunk_size=chunk_size)
            else:
                identifier = config.metadata_embedding_model.strip() or None
            spans, subdivided = _validated_chonkie(text, chunker, chunk_size, max_chars)
            name = f"chonkie_semantic_{CHONKIE_VERSION}"
            embedding_model = identifier
        except Exception:
            logger.exception("Semantic chunker failed; using deterministic integrity fallback")
            # Exceptions can contain paths/credentials; keep a fixed, actionable reason.
            reason = ("Semantic chunking unavailable or failed source validation; "
                      "check the application log for the cause. Using deterministic fallback.")
            spans = None
        if spans is None:
            spans = recursive_spans_detailed(text, max_chars, chunk_size)
    else:
        if dry_run:
            reason = ("Dry run: semantic embeddings were not initialized; "
                      "fallback boundaries are provisional.")
        elif config.metadata_chunker == "neural":
            reason = ("METADATA_CHUNKER=neural is deprecated: the neural model chunker is "
                      "no longer built. Using the deterministic integrity fallback.")
        else:
            reason = ("Semantic chunking disabled; using deterministic fallback "
                      "(not semantic boundaries).")
        spans = recursive_spans_detailed(text, max_chars, chunk_size)
    if "".join(text[span.start:span.end] for span in spans) != text:
        raise ValueError("Chunk reconstruction must exactly match the source.")
    info = {"chunker": name, "degraded": reason is not None, "fallback_reason": reason,
            "reconstruction_exact": True, "embedding_model": embedding_model,
            "subdivided_chunks": subdivided}
    return spans, info