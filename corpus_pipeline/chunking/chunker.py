"""Structure-aware and semantic chunking with deterministic context headers.

Blocks are built from the cleaned text: `--- Page N ---` markers, headings,
article starts (ARTICLE_PATTERN), and paragraphs. Chunks never split inside a
page marker or mid-sentence when a sentence boundary exists. Oversized blocks
are re-fragmented at SaT-aligned sentence spans (deterministic fallback with
an explicit reason, never silent); a single over-limit sentence is hard-split
at words and flagged degraded.

Within a structural block, boundaries prefer cosine-similarity valleys between
neighbouring paragraph blocks under per-language thresholds; without an embedder
(or with CHUNK_SEMANTIC=false) the split is purely structural. Boundary kinds
are ``structure | semantic | degraded``. Every chunk keeps exact character
offsets into the cleaned text, the source sha256, and page provenance, and
receives a deterministic one-line context header (title, section path, pages,
language, date) so a retrieval hit is understandable with zero neighbours.

Embeddings drive boundary decisions only; the VDB collection embedding of the
final text is a downstream concern (see export.py and ChunkingReport.embedder).
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..synthesis.passages import PAGE_PATTERN
from ..synthesis.segmentation import ARTICLE_PATTERN
from .embedder import cosine
from .sentences import SentenceSegmenter, detect_language, estimate_tokens, split_sentence_spans

_HEADING = re.compile(r"(?m)^[ \t]*(?:#+[ \t]*|[A-ZÉÈÀÂÎÔÛ][A-ZÉÈÀÂÎÔÛ0-9 ,:;()«»'’\-–—/]{7,}$)")
_BOUNDARY = re.compile(r"(?im)^[ \t#]*(?:chapitre|chapter|section|الفصل|الباب|القسم|loi|law|قانون)\b[^\n]*")
_SHORT_LINE_COLON = re.compile(r"^[^\n]{0,110}[:—-]$")

_DATE_PATTERNS = (
    re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b"),
    re.compile(r"(?i)\b(\d{1,2}\s+(?:janvier|f[eé]vrier|mars|avril|mai|juin|juillet|ao[^uû]t|septembre|"
               r"octobre|novembre|d[eé]cembre)\s+\d{4})\b"),
    re.compile(r"\b(\d{1,2}\s+(?:جانفي|جانويه|فيفري|مارس|أفريل|ماي|يونيو|جويلية|"
               r"أوت|غشت|سبتمبر|أكتوبر|نوفمبر|ديسمبر)\s+\d{4})\b"),
)


@dataclass
class Block:
    text: str
    start: int
    end: int
    kind: str  # marker | heading | article | paragraph
    pages: list[int] = field(default_factory=list)
    section: str = ""
    tokens: int = 0
    segmentation: str = ""  # sat | deterministic (set when re-fragmented)
    segmentation_reason: str = ""
    degraded: bool = False  # deterministic spans or word-level hard split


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
    segmentation: str = ""  # document-level: sat | deterministic | unused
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
    """Per-document diagnostics: segmentation method, semantic status, boundary mix."""

    document_id: str
    source_file: str
    characters: int
    chunks: int
    tokens: int
    languages: list[str]
    title: str
    segmentation: str  # sat | deterministic | unused
    segmentation_reason: str
    semantic: bool
    semantic_reason: str
    valley_thresholds: dict
    embedder: dict | None  # EmbeddingModel.describe() when semantic ran
    boundaries: dict  # kind -> chunk count
    degraded_chunks: int

    def to_summary(self) -> dict:
        return {
            "document_id": self.document_id, "source_file": self.source_file,
            "characters": self.characters, "chunks": self.chunks, "tokens": self.tokens,
            "languages": self.languages, "title": self.title,
            "segmentation": self.segmentation, "segmentation_reason": self.segmentation_reason,
            "semantic": self.semantic, "semantic_reason": self.semantic_reason,
            "valley_thresholds": self.valley_thresholds, "embedder": self.embedder,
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


def _classify_line(stripped: str) -> str:
    if PAGE_PATTERN.match(stripped):
        return "marker"
    if ARTICLE_PATTERN.match(stripped):
        return "article"
    if stripped.startswith("#") or _HEADING.match(stripped) or _BOUNDARY.match(stripped) \
            or _SHORT_LINE_COLON.match(stripped):
        return "heading"
    return "paragraph"


def build_blocks(text: str, max_tokens: int, segmenter: SentenceSegmenter | None = None) -> list[Block]:
    """Line-based block scan: page markers, headings, articles, paragraphs.

    Blank lines separate paragraphs; a page marker line is its own block and is
    never merged with prose. Blocks larger than max_tokens are pre-split at
    sentence boundaries so no single block can force an oversized chunk.
    """
    markers = list(PAGE_PATTERN.finditer(text))

    def pages_at(start: int, end: int) -> list[int]:
        preceding = [m for m in markers if m.start() <= start]
        pages = [int(preceding[-1]["page"])] if preceding else []
        pages += [int(m["page"]) for m in markers if start < m.start() < end]
        return sorted(set(pages))

    blocks: list[Block] = []
    paragraph_lines: list[tuple[int, int]] = []
    current_heading = ""
    current_article = ""

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if not paragraph_lines:
            return
        start = paragraph_lines[0][0]
        while start < paragraph_lines[-1][1] and text[start].isspace():
            start += 1
        end = paragraph_lines[-1][1]
        while end > start and text[end - 1].isspace():
            end -= 1
        body = text[start:end]
        if body.strip():
            kind = _classify_line(body.splitlines()[0].strip())
            section = current_article or current_heading
            blocks.append(Block(body, start, end, kind, pages_at(start, end), section))
        paragraph_lines = []

    # Manual line scanner so every block carries exact source offsets.
    position = 0
    length = len(text)
    while position < length:
        newline = text.find("\n", position)
        line_end = length if newline < 0 else newline
        line = text[position:line_end]
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
        elif PAGE_PATTERN.match(stripped):
            flush_paragraph()
            page = int(PAGE_PATTERN.match(stripped)["page"])
            section = current_article or current_heading
            blocks.append(Block(stripped, position, line_end, "marker", [page], section))
        else:
            kind = _classify_line(stripped)
            if kind == "heading":
                flush_paragraph()
                current_heading = stripped[:160]
                current_article = ""
                blocks.append(Block(stripped, position, line_end, kind,
                                    pages_at(position, line_end), current_heading))
            elif kind == "article":
                flush_paragraph()
                current_article = stripped[:120]
                blocks.append(Block(stripped, position, line_end, kind,
                                    pages_at(position, line_end), current_article))
            else:
                paragraph_lines.append((position, line_end))
        position = line_end + 1
    flush_paragraph()

    # Pre-split oversized blocks at sentence boundaries.
    result: list[Block] = []
    for block in blocks:
        block.tokens = estimate_tokens(block.text)
        if block.kind != "marker" and block.tokens > max_tokens:
            result.extend(_refragment(block, max_tokens, segmenter))
        else:
            result.append(block)
    return result


def _make_fragment(block: Block, body: str, start: int, end: int, *,
                   degraded: bool | None = None) -> Block:
    fragment = Block(body[start:end].strip(), block.start + start, block.start + end,
                     block.kind, list(block.pages), block.section)
    fragment.tokens = estimate_tokens(fragment.text)
    fragment.segmentation = block.segmentation
    fragment.segmentation_reason = block.segmentation_reason
    fragment.degraded = block.degraded if degraded is None else degraded
    return fragment


def _word_fragments(block: Block, body: str, max_tokens: int) -> list[Block]:
    """Last resort for an oversized block with no sentence boundaries: cut at words.

    Every fragment is degraded: a single over-limit sentence was hard-split.
    """
    if estimate_tokens(body) <= max_tokens:
        return [block]
    fragments: list[Block] = []
    frag_start = 0
    frag_end = 0
    frag_tokens = 0
    for match in re.finditer(r"\S+|\s+", body):
        word = match.group()
        size = estimate_tokens(word)
        if frag_tokens + size > max_tokens and frag_end > frag_start:
            fragments.append(_make_fragment(block, body, frag_start, frag_end, degraded=True))
            frag_start = match.start()
            frag_tokens = 0
        frag_end = match.end()
        frag_tokens += size
    if frag_end > frag_start:
        fragments.append(_make_fragment(block, body, frag_start, frag_end, degraded=True))
    return fragments or [block]


def _refragment(block: Block, max_tokens: int,
                segmenter: SentenceSegmenter | None) -> list[Block]:
    """Sentence-span regrouping of one oversized block, SaT-aligned when available."""
    body = block.text
    if segmenter is not None:
        spans, method, reason = segmenter.split(body)
    else:
        spans, method, reason = split_sentence_spans(body), "deterministic", "segmenter disabled"
    block.segmentation = method
    block.segmentation_reason = reason
    if method != "sat":
        block.degraded = True
    if len(spans) < 2:
        return _word_fragments(block, body, max_tokens)
    fragments: list[Block] = []
    frag_start, frag_end = spans[0]
    frag_tokens = estimate_tokens(body[frag_start:frag_end])
    for start, end in spans[1:]:
        size = estimate_tokens(body[start:end])
        if frag_tokens + size > max_tokens:
            fragments.append(_make_fragment(block, body, frag_start, frag_end))
            frag_start, frag_end, frag_tokens = start, end, size
        else:
            frag_end = end
            frag_tokens += size
    fragments.append(_make_fragment(block, body, frag_start, frag_end))
    return [item for item in fragments if item.text.strip()]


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


def _valley_breaks(blocks: list[Block], embedder, thresholds: dict) -> set[int]:
    """Indices i where blocks[i-1] and blocks[i] are semantically dissimilar.

    Only paragraph blocks are embedded: article labels and headings are short
    structural text whose similarity to any prose is noise. One encode call
    per document; markers and headings inherit their neighbours' decision.
    Valley thresholds are per language (ar/fr/en overrides beat the default).
    """
    embeddable = [index for index, block in enumerate(blocks)
                  if block.kind == "paragraph" and block.text.strip()]
    if len(embeddable) < 2:
        return set()
    vectors = embedder.encode([blocks[index].text for index in embeddable])
    default = float(thresholds.get("default", 0.55))
    breaks: set[int] = set()
    for position in range(1, len(embeddable)):
        previous, current = embeddable[position - 1], embeddable[position]
        pair_language = detect_language(blocks[previous].text + " " + blocks[current].text)
        threshold = float(thresholds.get(pair_language, default))
        if cosine(vectors[position - 1], vectors[position]) < threshold:
            breaks.add(current)
    return breaks


def _greedy_group(blocks: list[Block], valleys: set[int], min_tokens: int, max_tokens: int,
                  semantic: bool) -> list[tuple[int, int, str]]:
    """Return (start_index, end_index, boundary_kind) spans over blocks.

    A span closes when it reaches min tokens at a hard boundary (article,
    heading, or page marker), or at a semantic valley once min tokens are met.
    An oversized span force-closes at the last eligible boundary, else at the
    overflow point. Never splits inside a marker block.
    """
    spans: list[tuple[int, int, str]] = []
    start = 0
    tokens = 0
    last_eligible: int | None = None
    index = 0
    count = len(blocks)
    while index < count:
        block = blocks[index]
        size = block.tokens
        # Page marker: a natural close point once the span has enough content.
        if block.kind == "marker" and tokens >= min_tokens and index > start:
            spans.append((start, index, "structure"))
            start, tokens, last_eligible = index, 0, None
            index += 1
            continue
        if tokens and tokens + size > max_tokens:
            close = last_eligible or index
            kind = "semantic" if (semantic and close in valleys) else (
                "structure" if blocks[close].kind in {"marker", "heading", "article"} else "forced")
            spans.append((start, close, kind))
            start = close
            tokens = sum(b.tokens for b in blocks[close:index])
            last_eligible = None
            index += 1
            continue
        tokens += size
        if tokens >= min_tokens and index + 1 < count:
            nxt = blocks[index + 1]
            hard = nxt.kind in {"marker", "heading", "article"}
            valley = semantic and (index + 1) in valleys
            if hard or valley:
                spans.append((start, index + 1, "structure" if hard else "semantic"))
                start, tokens, last_eligible = index + 1, 0, None
                index += 1
                continue
            if last_eligible is None:
                last_eligible = index + 1
        index += 1
    if start < count:
        spans.append((start, count, "whole" if not spans else "structure"))
    return spans


# Internal span kinds map onto the published boundary contract.
_BOUNDARY_MAP = {"forced": "degraded", "whole": "structure"}


def chunk_document_with_report(text: str, source_name: str, *, min_tokens: int = 200,
                               max_tokens: int = 600, embedder=None, semantic: bool = True,
                               thresholds: dict | None = None, segmenter: SentenceSegmenter | None = None,
                               document_id: str = "") -> tuple[list[Chunk], ChunkingReport]:
    """Chunk one cleaned document; return (chunks, per-document diagnostics)."""
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError("Chunk token bounds must satisfy 1 <= min <= max.")
    thresholds = dict(thresholds or {"default": 0.55})
    title = extract_title(text, source_name)
    date = extract_date(text)
    doc_id = document_id or document_id_for(text)
    sha = source_sha256_for(text)
    blocks = build_blocks(text, max_tokens, segmenter)
    segmentation_methods = [block.segmentation for block in blocks if block.segmentation]
    reasons = [block.segmentation_reason for block in blocks if block.segmentation_reason]
    segmentation_reason = reasons[0] if reasons else ""
    if segmentation_methods:
        segmentation = segmentation_methods[0]
        if any(method != segmentation for method in segmentation_methods):
            segmentation = "mixed"
    else:
        segmentation = "unused"  # No oversized block ever needed sentence segmentation.

    semantic_on = bool(semantic and embedder is not None and text.strip())
    semantic_reason = ""
    valleys: set[int] = set()
    if not semantic:
        semantic_reason = "disabled"
    elif embedder is None:
        semantic_reason = "no_embedder"
    else:
        try:
            valleys = _valley_breaks(blocks, embedder, thresholds)
        except Exception as exc:
            # Embedding failure degrades to structural chunking, with a reason.
            valleys = set()
            semantic_reason = f"embedder_failed: {type(exc).__name__}: {exc}"[:200]
    spans = _greedy_group(blocks, valleys, min_tokens, max_tokens, semantic_on)

    chunks: list[Chunk] = []
    for start_index, end_index, boundary in spans:
        span = blocks[start_index:end_index]
        content = [b for b in span if b.kind != "marker" and b.text.strip()]
        if not content:
            continue
        offset_start = content[0].start
        offset_end = content[-1].end
        while offset_start < offset_end and text[offset_start].isspace():
            offset_start += 1
        while offset_end > offset_start and text[offset_end - 1].isspace():
            offset_end -= 1
        raw = text[offset_start:offset_end]
        pages = sorted({page for block in span for page in block.pages})
        language = detect_language(raw)
        labels = [b.section for b in span if b.section]
        section_path = labels[0] if labels else ""
        kind = _BOUNDARY_MAP.get(boundary, boundary)
        # Hard-split or deterministically segmented content outranks the close
        # mechanism: a degraded span is a degraded boundary, whatever closed it.
        if kind != "degraded" and any(b.degraded for b in span):
            kind = "degraded"
        degraded = kind == "degraded" or any(b.degraded for b in span)
        header = build_header(title, section_path, pages[0] if pages else None,
                              pages[-1] if pages else None, language, date)
        tokens = sum(b.tokens for b in content)
        chunks.append(Chunk(
            document_id=doc_id, source_file=source_name, chunk_index=len(chunks),
            text=raw, header=header, title=title, section_path=section_path,
            language=language, date=date, offset_start=offset_start, offset_end=offset_end,
            pages=pages, page_start=pages[0] if pages else None,
            page_end=pages[-1] if pages else None, tokens=tokens, boundary=kind,
            source_sha256=sha, degraded=degraded, segmentation=segmentation,
        ))

    # Merge undersized chunks forward into the previous one; the merged span is
    # re-sliced from the source so text[offset_start:offset_end] stays exact.
    merged: list[Chunk] = []
    for chunk in chunks:
        if merged and chunk.tokens < min_tokens:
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

    describe = getattr(embedder, "describe", None)
    report = ChunkingReport(
        document_id=doc_id, source_file=source_name, characters=len(text),
        chunks=len(merged), tokens=sum(chunk.tokens for chunk in merged),
        languages=sorted({chunk.language for chunk in merged}), title=title,
        segmentation=segmentation, segmentation_reason=segmentation_reason,
        semantic=semantic_on, semantic_reason=semantic_reason,
        valley_thresholds=thresholds,
        embedder=describe() if (semantic_on and callable(describe)) else None,
        boundaries={}, degraded_chunks=sum(1 for chunk in merged if chunk.degraded),
    )
    for chunk in merged:
        report.boundaries[chunk.boundary] = report.boundaries.get(chunk.boundary, 0) + 1
    return merged, report


def chunk_document(text: str, source_name: str, *, min_tokens: int = 200, max_tokens: int = 600,
                   embedder=None, semantic: bool = True, thresholds: dict | None = None,
                   segmenter: SentenceSegmenter | None = None,
                   document_id: str = "") -> list[Chunk]:
    """Chunk one cleaned document. Returns Chunks with offsets, pages, headers."""
    chunks, _ = chunk_document_with_report(
        text, source_name, min_tokens=min_tokens, max_tokens=max_tokens, embedder=embedder,
        semantic=semantic, thresholds=thresholds, segmenter=segmenter, document_id=document_id)
    return chunks