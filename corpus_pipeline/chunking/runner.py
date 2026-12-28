"""Stage orchestration: chunk cleaned TXT/MD, contextualize, judge, and export.

Artifacts land under STAGE_OUTPUT_DIR/chunking:

| Artifact              | Content                                              |
| --------------------- | ---------------------------------------------------- |
| chunks.jsonl          | Rich records: text, contextual_text, header, offsets |
| chunks.export.jsonl   | Qdrant payload contract (ChatBot src/qdrant_schema)  |
| judge.jsonl           | Per-chunk judge rows (raw + contextual scores)       |
| judge-summary.json    | Means overall and per language, deltas, call counts  |
| chunking-summary.json | Documents, chunks, tokens, embedder, per-document    |
|                       | segmentation/semantic diagnostics, pass summaries    |
"""

from pathlib import Path
from typing import Callable

from config import PipelineConfig
from ..artifacts import chunk_file_name, read_jsonl, write_json, write_jsonl
from ..cache import PipelineCache
from .chunker import Chunk, build_header, chunk_document_with_report
from .sentences import estimate_tokens
from .export import export_records
from .service import build_semantic_chunker


def _semantic_chunker(config: PipelineConfig):
    """Build the shared semantic chunker once per run; return (chunker, note, description).

    The identifier follows the stage-7 embedder setting (LOCAL_EMBEDDING_MODEL),
    falling back to METADATA_EMBEDDING_MODEL. A build failure degrades the run
    to the integrity fallback; the fixed note records it without leaking paths.
    """
    identifier = config.local_embedding_model.strip() or config.metadata_embedding_model
    try:
        chunker, resolved, description = build_semantic_chunker(
            config, chunk_size=config.chunk_max_tokens, identifier=identifier)
    except Exception:
        return None, "unavailable", None
    if description:
        note = f"{description['model']} on {description['device']} ({description['device_reason']})"
    else:
        note = f"{resolved} (Chonkie-resolved)"
    return chunker, note, description


def chunk_paths(paths: list[Path], config: PipelineConfig, *, chunker=None,
                semantic: bool = True, contextualize: bool | None = None,
                adapter=None, progress: Callable[[str], None] | None = None) -> dict:
    """Chunk every cleaned document and write chunks.jsonl + summary."""
    config.validate_training()
    if any(path.suffix.lower() not in {".txt", ".md"} for path in paths):
        raise ValueError("Chunking consumes cleaned TXT/MD; run extraction first.")
    if not semantic:
        embedder_note, description = "disabled", None
    elif chunker is None:
        chunker, embedder_note, description = _semantic_chunker(config)
    else:
        embedder_note = f"injected ({getattr(chunker, 'model_name', type(chunker).__name__)})"
    records: list[dict] = []
    documents = []
    embedder_policy = None
    for path in paths:
        text = path.read_text(encoding="utf-8-sig")
        chunks, report = chunk_document_with_report(
            text, str(path), config=config, min_tokens=config.chunk_min_tokens,
            max_tokens=config.chunk_max_tokens, chunker=chunker, semantic=semantic)
        if embedder_policy is None and description is not None:
            embedder_policy = description
        documents.append({
            "source_file": str(path), "characters": len(text), "chunks": len(chunks),
            "tokens": sum(chunk.tokens for chunk in chunks),
            "languages": sorted({chunk.language for chunk in chunks}),
            "title": chunks[0].title if chunks else "",
            "chunker": report.chunker,
            "segmentation": report.segmentation,
            "segmentation_reason": report.segmentation_reason,
            "semantic_reason": report.semantic_reason,
            "boundaries": report.boundaries,
            "degraded_chunks": report.degraded_chunks,
        })
        if progress:
            progress(f"{path.name}: {len(chunks)} chunks")
        records.extend(chunk.to_record() for chunk in chunks)

    pass_summary = None
    wants_context = config.chunk_contextualize if contextualize is None else contextualize
    if wants_context and records:
        from .contextualize import contextualize_chunks
        if adapter is None:
            from ..synthesis.client import CompatibleGenerationAdapter
            adapter = CompatibleGenerationAdapter(config)
        cache = PipelineCache(config.cache_db)
        chunks = _chunks_from_records(records)
        pass_summary = contextualize_chunks(chunks, config, adapter, cache, progress=progress)
        records = [chunk.to_record() for chunk in chunks]

    output = config.stage_output_dir / "chunking"
    write_jsonl(output / "chunks.jsonl", records)
    # One file per source document, named after it, next to the merged file.
    by_source: dict[str, list[dict]] = {}
    for record in records:
        by_source.setdefault(str(record.get("source_file") or ""), []).append(record)
    used: set[str] = set()
    outputs: dict[str, str] = {}
    for source_file, source_records in by_source.items():
        name = chunk_file_name(source_file, used)
        write_jsonl(output / name, source_records)
        outputs[source_file or "unknown"] = str(output / name)
    summary = {
        "documents": len(documents),
        "chunks": len(records),
        "tokens": sum(record["tokens"] for record in records),
        "contextualized_records": sum(1 for record in records if record.get("contextual_text")),
        "semantic": semantic,
        "embedder": embedder_note,
        "embedder_policy": embedder_policy,
        "chunker": documents[0]["chunker"] if documents else "",
        "contextualization": pass_summary,
        "min_tokens": config.chunk_min_tokens,
        "max_tokens": config.chunk_max_tokens,
        "files": documents,
        "outputs": outputs,
    }
    write_json(output / "chunking-summary.json", summary)
    return summary


def _chunks_from_records(records: list[dict]) -> list[Chunk]:
    known = set(Chunk.__dataclass_fields__)
    return [Chunk(**{key: value for key, value in record.items() if key in known})
            for record in records]


def judge_chunk_files(paths: list[Path], config, adapter=None, *,
                      progress: Callable[[str], None] | None = None) -> dict:
    """Score chunks.jsonl records (raw + contextual) and write judge artifacts."""
    records = [row for path in paths for row in read_jsonl(path)]
    if not records:
        raise ValueError("No chunk records found in the given JSONL files.")
    if adapter is None:
        from ..synthesis.client import CompatibleGenerationAdapter
        adapter = CompatibleGenerationAdapter(config)
    from .judge import judge_chunks
    rows, summary = judge_chunks(records, config, adapter, progress=progress)
    output = config.stage_output_dir / "chunking"
    write_jsonl(output / "judge.jsonl", rows)
    write_json(output / "judge-summary.json", summary)
    return summary


def export_chunk_files(paths: list[Path], config, *,
                       output_path: Path | None = None) -> dict:
    """Write the Qdrant payload export beside the input chunks.jsonl by default."""
    records = [row for path in paths for row in read_jsonl(path)]
    if not records:
        raise ValueError("No chunk records found in the given JSONL files.")
    payloads = export_records(records)
    target = output_path or (paths[0].parent / "chunks.export.jsonl")
    write_jsonl(target, payloads)
    return {"records": len(payloads), "output": str(target)}


def _enriched_record(record: dict, index: int) -> dict:
    """One created chunk in stage-7 record shape: a provenance-derived context
    header plus the source_file/document_id/language aliases the export and the
    judge read. Original fields (metadata, provenance, uuid) are kept."""
    provenance = record.get("provenance") or {}
    pages = list(provenance.get("pages") or [])
    source_file = str(provenance.get("cleaned_source_file") or record.get("source") or "")
    title = str(record.get("title") or Path(source_file).stem)
    language = str(record.get("language") or record.get("lang") or "unknown")
    header = str(record.get("header") or "") or build_header(
        title, "", pages[0] if pages else None, pages[-1] if pages else None, language, "")
    return {**record,
            "document_id": record.get("document_id") or record.get("uuid", ""),
            "source_file": source_file,
            "chunk_index": int(record.get("chunk_index", index)),
            "header": header, "title": title, "language": language,
            "section_path": str(record.get("section_path") or ""),
            "date": str(record.get("date") or ""),
            "tokens": int(record.get("tokens") or estimate_tokens(str(record.get("text", "")))),
            "offset_start": provenance.get("char_start", record.get("offset_start")),
            "offset_end": provenance.get("char_end", record.get("offset_end")),
            "source_sha256": provenance.get("cleaned_sha256") or record.get("source_sha256", ""),
            "pages": pages,
            "page_start": pages[0] if pages else None,
            "page_end": pages[-1] if pages else None,
            "boundary": record.get("boundary", ""),
            "degraded": bool(record.get("degraded", False))}


def enrich_chunk_files(source: Path, config: PipelineConfig, *, contextualize: bool = False,
                       adapter=None, progress: Callable[[str], None] | None = None) -> dict:
    """Stage-7 follow-up on the chunks the creation step produced: context headers,
    optional contextualization, Qdrant export. Reads one JSONL; never re-splits."""
    records = read_jsonl(source)
    if not records:
        raise ValueError("No chunk records found; create the chunks first.")
    enriched = [_enriched_record(record, index) for index, record in enumerate(records)]

    pass_summary = None
    if contextualize:
        from .contextualize import contextualize_chunks
        if adapter is None:
            from ..synthesis.client import CompatibleGenerationAdapter
            adapter = CompatibleGenerationAdapter(config)
        cache = PipelineCache(config.cache_db)
        chunks = _chunks_from_records(enriched)
        pass_summary = contextualize_chunks(chunks, config, adapter, cache, progress=progress)
        for record, chunk in zip(enriched, chunks):
            record["contextual_text"] = chunk.contextual_text
            record["scope_note"] = chunk.scope_note

    output = config.stage_output_dir / "chunking"
    write_jsonl(output / "chunks.jsonl", enriched)
    # One file per source document, named after it, next to the merged file.
    by_source: dict[str, list[dict]] = {}
    for record in enriched:
        by_source.setdefault(str(record.get("source_file") or ""), []).append(record)
    used: set[str] = set()
    outputs: dict[str, str] = {}
    for source_file, source_records in by_source.items():
        name = chunk_file_name(source_file, used)
        write_jsonl(output / name, source_records)
        outputs[source_file or "unknown"] = str(output / name)

    from .export import export_records
    write_jsonl(output / "chunks.export.jsonl", export_records(enriched))

    summary = {"chunks": len(enriched), "documents": len(by_source),
               "headers": sum(1 for record in enriched if record.get("header")),
               "contextualized_records": sum(1 for record in enriched if record.get("contextual_text")),
               "contextualization": pass_summary, "source": str(source), "outputs": outputs}
    write_json(output / "chunking-summary.json", summary)
    return summary