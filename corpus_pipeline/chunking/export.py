"""chunks.jsonl export matching ChatBot's src/qdrant_schema.chunk_payload contract.

The export is the input of ChatBot's `qdrant_upsert.py`: every field below is
either consumed directly by `chunk_payload` or kept beside it for traceability.
`text` carries the retrieval text — the contextual rewrite when one exists,
otherwise the raw chunk — and `raw_text`/`contextual_text` keep both versions.
Boundary kind, degraded flag, segmentation method, and the source sha256 ride
along so the VDB cutover needs no re-chunking and every point traces back to
the exact cleaned source span it was cut from.
"""

import re
from typing import Any


def normalize_category(value: Any) -> str:
    """Mirror of ChatBot src/qdrant_schema.normalize_category (kept local: no cross-repo import)."""
    if value is None:
        return "unknown"
    if isinstance(value, (list, tuple, set)):
        value = next(iter(value), "unknown")
    result = re.sub(r"[\s-]+", "_", str(value).strip().lower())
    result = re.sub(r"[^\w]+", "_", result, flags=re.UNICODE).strip("_")
    return result or "unknown"


def to_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one rich chunk record into the Qdrant payload contract."""
    raw_text = str(record.get("text", "")).strip()
    contextual = str(record.get("contextual_text", "") or "").strip()
    text = contextual or raw_text
    if not text:
        raise ValueError(f"chunk {record.get('source_file')}#{record.get('chunk_index')} is empty.")
    pages = record.get("pages") or []
    page_start = record.get("page_start", pages[0] if pages else None)
    page_end = record.get("page_end", pages[-1] if pages else None)
    category = record.get("section_path") or record.get("title") or "general"
    payload: dict[str, Any] = {
        "text": text,
        "document_id": str(record.get("document_id", "")),
        "source": str(record.get("source_file", "")),
        "primary_category": normalize_category(category),
        "reference_categories": [],
        "language": str(record.get("language", "unknown")),
        "page_start": page_start,
        "page_end": page_end,
        "chunk_index": int(record.get("chunk_index", 0)),
        "metadata_status": "complete",
        "offset_start": record.get("offset_start"),
        "offset_end": record.get("offset_end"),
        "source_sha256": record.get("source_sha256", ""),
        "boundary": record.get("boundary", ""),
        "degraded": bool(record.get("degraded", False)),
        "segmentation": record.get("segmentation", ""),
        "title": record.get("title", ""),
        "raw_text": raw_text,
        "header": record.get("header", ""),
        "date": record.get("date", ""),
        "section_path": record.get("section_path", ""),
    }
    if contextual:
        payload["contextual_text"] = contextual
    return payload


def export_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [to_payload(record) for record in records]