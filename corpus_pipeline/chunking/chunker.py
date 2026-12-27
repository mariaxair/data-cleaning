"""Stage-7 document chunking: the canonical plan materialised into Chunks.

:func:`corpus_pipeline.chunking.service.plan_chunks` owns the boundaries
(hard structural sections, Chonkie 1.7.0 semantic proposals, integrity
fallback); this module turns them into retrieval-ready chunks: exact source
offsets, page provenance, language, a deterministic one-line context header
(title, section path, pages, language, date), the boundary kind
(``structure | semantic | degraded``), a degraded flag, and forward merging of
undersized chunks. Every chunk keeps the source sha256; offsets address the
cleaned text, never the original PDF.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from config import PipelineConfig
from ..synthesis.passages import PAGE_PATTERN
from .sentences import detect_language, estimate_tokens
from .service import plan_chunks, structural_sections

_DATE_PATTERNS = (
    re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b"),
    re.compile(r"(?i)\b(\d{1,2}\s+(?:janvier|f[eé]vrier|mars|avril|mai|juin|juillet|ao[^uû]t|septembre|"
               r"octobre|novembre|d[eé]cembre)\s+\d{4})\b"),
    re.compile(r"\b(\d{1,2}\s+(?:جانفي|جانويه|فيفري|مارس|أفريل|ماي|يونيو|جويلية|"
               r"أوت|غشت|سبتمبر|أكتوبر|نوفمبر|ديسمبر)\s+\d{4})\b"),
)


@dataclass
class Chunk:
    document_id: str
    source_file: str
    chunk_index: int
    text: str
    header: str
    title: str
    section_path: str
    language: str
    date: str
    offset_start: int
    offset_end: int
    pages: list[int]
    page_start: int | None
    page_end: int | None
    tokens: int
    boundary: str  # structure | semantic | degraded
    source_sha256: str = ""
    degraded: bool = False
    segmentation: str = ""  # document-level: chonkie | integrity | unused
    contextual_text: str = ""
    scope_note: str = ""

    def to_record(self) -> dict:
        return {
            "document_id": self.document_id,
            "source_file": self.source_file,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "contextual_text": self.contextual_text,
            "scope_note": self.scope_note,
            "header": self.header,
            "title": self.title,
            "section_path": self.section_path,
            "language": self.language,
            "date": self.date,
            "offset_start": self.offset_start,
            "offset_end": self.offset_end,
            "source_sha256": self.source_sha256,
            "pages": self.pages,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "tokens": self.tokens,
            "boundary": self.boundary,
            "degraded": self.degraded,
            "segmentation": self.segmentation,
        }


@dataclass
class ChunkingReport:
    """Per-document diagnostics: selected chunker, semantic status, boundary mix."""

    document_id: str
    source_file: str
    characters: int
    chunks: int
    tokens: int
    languages: list[str]
    title: str
    segmentation: str  # chonkie | integrity | unused
    segmentation_reason: str
    semantic: bool
    semantic_reason: str
    chunker: str  # selected name: chonkie_semantic_1.7.0 | paragraph_recursive | legal_structure
    embedder: dict | None  # local embedder policy when the semantic path ran
    boundaries: dict  # kind -> chunk count
    degraded_chunks: int

    def to_summary(self) -> dict:
        return {
            "document_id": self.document_id, "source_file": self.source_file,
            "characters": self.characters, "chunks": self.chunks, "tokens": self.tokens,
            "languages": self.languages, "title": self.title,
            "segmentation": self.segmentation, "segmentation_reason": self.segmentation_reason,
            "semantic": self.semantic, "semantic_reason": self.semantic_reason,
            "chunker": self.chunker, "embedder": self.embedder,
            "boundaries": self.boundaries, "degraded_chunks": self.degraded_chunks,
        }


def extract_title(text: str, source_name: str) -> str:
    """Deterministic title: first heading-like line in the opening, else the file stem."""
    head = text[:4000]
    for line in head.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if not stripped or len(stripped) > 120:
            continue
        if stripped.isupper() and len(stripped) >= 8:
            return stripped
        if re.match(r"(?i)^(loi|décret|decret|ordonnance|arr[eê]t[ée]|circulaire)\b", stripped):
            return stripped
    stem = re.sub(r"\.(txt|md)$", "", Path(source_name).name, flags=re.I)
    return stem or Path(source_name).name or source_name


def extract_date(text: str) -> str:
    """First recognisable date in the opening of the document, else empty."""
    head = text[:3000]
    for pattern in _DATE_PATTERNS:
        match = pattern.search(head)
        if match:
            return match.group(1)
    return ""


def document_id_for(text: str) -> str:
    """Stable document identity: sha256 of the exact chunked text, hex prefix."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def source_sha256_for(text: str) -> str:
    """Full sha256 of the exact cleaned source text (provenance contract)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_header(title: str, section_path: str, page_start: int | None, page_end: int | None,
                 language: str, date: str) -> str:
    """One deterministic line; empty fields are omitted, order is fixed."""
    parts = [f"[Doc] {title}"] if title else []
    if section_path:
        parts.append(f"[Section] {section_path}")
    if page_start is not None and page_end is not None and page_start != page_end:
        parts.append(f"[Pages] {page_start}\u2013{page_end}")
    elif page_start is not None:
        parts.append(f"[Pages] {page_start}")
    if language and language != "unknown":
        parts.append(f"[Lang] {language}")
    if date:
        parts.append(f"[Date] {date}")
    return " | ".join(parts)


def chunk_document_with_report(text: str, source_name: str, *, config: PipelineConfig,
                               min_tokens: int = 200, max_tokens: int = 600, chunker=None,
                               semantic: bool = True, document_id: str = "") -> tuple[list[Chunk], ChunkingReport]:
    """Chunk one cleaned document; return (chunks, per-document diagnostics)."""
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError("Chunk token bounds must satisfy 1 <= min <= max.")
    title = extract_title(text, source_name)
    date = extract_date(text)
    doc_id = document_id or document_id_for(text)
    sha = source_sha256_for(text)
    spans, info = plan_chunks(text, config, chunker=chunker, semantic=semantic,
                              chunk_size=max_tokens, max_chars=4 * max_tokens)
    sections = structural_sections(text)
    markers = list(PAGE_PATTERN.finditer(text))

    def pages_at(start: int, end: int) -> list[int]:
        preceding = [m for m in markers if m.start() <= start]
        pages = [int(preceding[-1]["page"])] if preceding else []
        pages += [int(m["page"]) for m in markers if start < m.start() < end]
        return sorted(set(pages))

    def section_context(start: int) -> str:
        """The section label at ``start``, else the last boundary label before it."""
        label = ""
        for section in sections:
            if section.start <= start < section.end:
                return section.label or label
            if section.end <= start and section.label:
                label = section.label
        return label

    def ends_at_section_end(end: int) -> bool:
        return end == len(text) or any(section.end == end for section in sections)

    segmentation = ("unused" if not text.strip() else
                    "chonkie" if info["chunker"].startswith("chonkie_") else "integrity")
    semantic_on = bool(semantic and text.strip())
    if not semantic_on:
        semantic_reason = "disabled"
    elif info["fallback_reason"]:
        semantic_reason = info["fallback_reason"][:200]
    else:
        semantic_reason = ""

    chunks: list[Chunk] = []
    for span in spans:
        raw = text[span.start:span.end]
        pages = pages_at(span.start, span.end)
        language = detect_language(raw)
        section_path = section_context(span.start)
        # A forced or subdivided span is a degraded boundary, whatever closed it;
        # a Chonkie proposal closing mid-section is a semantic boundary; anything
        # closing at a hard section end (or the source end) is structural.
        degraded = span.forced or span.subdivided
        if degraded:
            boundary = "degraded"
        elif span.origin == "chonkie" and not ends_at_section_end(span.end):
            boundary = "semantic"
        else:
            boundary = "structure"
        chunks.append(Chunk(
            document_id=doc_id, source_file=source_name, chunk_index=len(chunks),
            text=raw, header=build_header(title, section_path, pages[0] if pages else None,
                                          pages[-1] if pages else None, language, date),
            title=title, section_path=section_path, language=language, date=date,
            offset_start=span.start, offset_end=span.end, pages=pages,
            page_start=pages[0] if pages else None, page_end=pages[-1] if pages else None,
            tokens=estimate_tokens(raw), boundary=boundary, source_sha256=sha,
            degraded=degraded, segmentation=segmentation,
        ))

    # Merge undersized chunks forward into the previous one; the merged span is
    # re-sliced from the source so text[offset_start:offset_end] stays exact.
    # The condition watches the accumulated previous chunk, not the incoming
    # one: the integrity planner bounds spans in UTF-8 bytes while tokens are
    # counted at ~4 chars/token, so Arabic spans can each fall under min_tokens
    # and merging must continue until the previous chunk reaches the floor.
    merged: list[Chunk] = []
    for chunk in chunks:
        if merged and merged[-1].tokens < min_tokens:
            previous = merged[-1]
            previous.offset_end = chunk.offset_end
            previous.text = text[previous.offset_start:previous.offset_end]
            previous.tokens += chunk.tokens
            previous.pages = sorted(set(previous.pages) | set(chunk.pages))
            previous.page_start = previous.pages[0] if previous.pages else None
            previous.page_end = previous.pages[-1] if previous.pages else None
            previous.degraded = previous.degraded or chunk.degraded
            previous.header = build_header(previous.title, previous.section_path,
                                           previous.page_start, previous.page_end,
                                           previous.language, previous.date)
            continue
        merged.append(chunk)
    # A lone trailing undersized chunk merges backwards.
    while len(merged) > 1 and merged[-1].tokens < min_tokens:
        last = merged.pop()
        previous = merged[-1]
        previous.offset_end = last.offset_end
        previous.text = text[previous.offset_start:previous.offset_end]
        previous.tokens += last.tokens
        previous.pages = sorted(set(previous.pages) | set(last.pages))
        previous.page_start = previous.pages[0] if previous.pages else None
        previous.page_end = previous.pages[-1] if previous.pages else None
        previous.degraded = previous.degraded or last.degraded
    for index, chunk in enumerate(merged):
        chunk.chunk_index = index

    report = ChunkingReport(
        document_id=doc_id, source_file=source_name, characters=len(text),
        chunks=len(merged), tokens=sum(chunk.tokens for chunk in merged),
        languages=sorted({chunk.language for chunk in merged}), title=title,
        segmentation=segmentation, segmentation_reason=info["fallback_reason"] or "",
        semantic=semantic_on, semantic_reason=semantic_reason, chunker=info["chunker"],
        embedder=None,  # filled by the runner from the built embedder's policy
        boundaries={}, degraded_chunks=sum(1 for chunk in merged if chunk.degraded),
    )
    for chunk in merged:
        report.boundaries[chunk.boundary] = report.boundaries.get(chunk.boundary, 0) + 1
    return merged, report


def chunk_document(text: str, source_name: str, *, config: PipelineConfig, min_tokens: int = 200,
                   max_tokens: int = 600, chunker=None, semantic: bool = True,
                   document_id: str = "") -> list[Chunk]:
    """Chunk one cleaned document. Returns Chunks with offsets, pages, headers."""
    chunks, _ = chunk_document_with_report(
        text, source_name, config=config, min_tokens=min_tokens, max_tokens=max_tokens,
        chunker=chunker, semantic=semantic, document_id=document_id)
    return chunks