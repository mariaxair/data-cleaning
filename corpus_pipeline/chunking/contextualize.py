"""LLM contextualization pass: make every chunk self-contained, with caching.

Each chunk is rewritten by the configured text model (qwen4 via Basalt) so
pronouns and elided subjects are resolved and a one-line scope note is added.
BOTH versions are stored: `text` stays raw (retrieval fallback) and
`contextual_text` carries the rewrite. The pass is bounded by CHUNK_CONCURRENCY
and cached in the pipeline SQLite cache by content hash + header + preceding
line + model + prompt version, so reruns never pay twice for the same chunk.
Failures carry a redacted reason and never kill the run.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Template

from ..artifacts import fingerprint
from ..ocr.base import redact_secrets

# v2 adds the preceding-chunk continuity line to the prompt.
PROMPT_VERSION = "2"
_PROMPT_FILE = Path(__file__).parent / "prompts" / "contextualize.txt"


def load_template() -> Template:
    template = Template(_PROMPT_FILE.read_text(encoding="utf-8"))
    if not template.is_valid():
        raise ValueError("Invalid contextualize prompt template.")
    return template


def preceding_line(chunks: list, index: int) -> str:
    """At most one short preceding-chunk summary line, for continuity only."""
    if index <= 0:
        return "(none)"
    flat = " ".join(chunks[index - 1].text.split())
    if not flat:
        return "(none)"
    return (flat[:240] + "\u2026") if len(flat) > 240 else flat


def cache_key(header: str, text: str, config, preceding: str = "") -> str:
    """Content hash + header + preceding line + model + prompt version.

    No endpoint keys, no filenames: the same chunk in the same document context
    under the same model and prompt never pays twice.
    """
    return fingerprint({
        "version": PROMPT_VERSION,
        "model": config.synthesis_model,
        "provider": config.ocr_provider,
        "endpoint": config.ocr_base_url,
        "text_sha256": hashlib.sha256(f"{header}\n{text}".encode("utf-8")).hexdigest(),
        "preceding_sha256": hashlib.sha256(preceding.encode("utf-8")).hexdigest(),
    })


def _parse_response(response: dict) -> dict | None:
    value = response.get("contextual_text")
    if not isinstance(value, str) or not value.strip():
        return None
    note = response.get("scope_note")
    return {"contextual_text": value.strip(),
            "scope_note": note.strip() if isinstance(note, str) else ""}


def load_json_path(cache, key: str) -> dict | None:
    """Read a cached contextualization payload from the text cache table."""
    raw = cache.get_text(key)
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def contextualize_chunks(chunks: list, config, adapter, cache, *,
                         progress=None) -> dict:
    """Rewrite chunks in place (contextual_text/scope); return a pass summary."""
    template = load_template()
    todo: list[tuple[int, str]] = []
    summary = {"contextualized": 0, "cached": 0, "failed": 0, "chunks": len(chunks)}
    for index, chunk in enumerate(chunks):
        preceding = preceding_line(chunks, index)
        key = cache_key(chunk.header, chunk.text, config, preceding)
        stored = load_json_path(cache, key)
        if stored is not None:
            parsed = _parse_response(stored)
            if parsed:
                chunk.contextual_text = parsed["contextual_text"]
                chunk.scope_note = parsed["scope_note"]
                summary["cached"] += 1
                continue
        todo.append((index, key, preceding))
    if not todo:
        return summary

    def run(item: tuple[int, str, str]) -> tuple[int, str, dict | None, str]:
        index, key, preceding = item
        chunk = chunks[index]
        prompt = template.substitute(header=chunk.header or "(no header)",
                                     language=chunk.language or "unknown",
                                     preceding=preceding,
                                     text=chunk.text)
        try:
            response = adapter.generate("contextualize", prompt)
        except Exception as exc:
            # Provider errors may contain credentials: redact before logging.
            reason = redact_secrets(f"{type(exc).__name__}: {exc}")[:200]
            return index, key, None, reason
        parsed = _parse_response(response)
        if parsed is None:
            return index, key, None, "unparseable_response"
        return index, key, parsed, ""

    workers = max(1, config.chunk_concurrency)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="contextualize") as pool:
        for index, key, parsed, reason in pool.map(run, todo):
            if parsed is None:
                summary["failed"] += 1
                if progress:
                    progress(f"chunk {index}: contextualization failed ({reason})")
                continue
            chunks[index].contextual_text = parsed["contextual_text"]
            chunks[index].scope_note = parsed["scope_note"]
            cache.put_text(key, parsed)
            summary["contextualized"] += 1
            if progress:
                progress(f"chunk {index}: contextualized")
    return summary