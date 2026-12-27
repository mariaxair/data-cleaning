"""LLM-as-judge harness: standalone quality of chunks, 0-5 with an explicit rubric.

Each chunk record is scored on whether it is understandable with ZERO
neighbours: subject present, references resolvable, self-contained. Chunks
carrying a `contextual_text` are scored twice — raw text (before) and the
contextual rewrite (after) — so one run produces the before/after comparison
and the per-language delta. The sample is stratified over language x boundary
kind (CHUNK_JUDGE_SAMPLE_SIZE, 0 = every chunk); scores are integers 0-5 with
the three rubric booleans and a short rationale. Invalid or missing entries
are recorded, never guessed. The judge is a triage signal, not a certification.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Template
from typing import Callable

from ..synthesis.client import GenerationAdapter

PROMPT_VERSION = "1"
_PROMPT_FILE = Path(__file__).parent / "prompts" / "judge.txt"
RUBRIC = (
    "score 5: fully standalone — subject named, every reference resolvable, "
    "no dangling pronouns or elided subjects\n"
    "score 4: standalone with a minor ambiguity\n"
    "score 3: mostly understandable, some context missing\n"
    "score 2: needs one neighbour to make sense\n"
    "score 1: needs most of the document\n"
    "score 0: fragment only — meaningless alone"
)


def load_template() -> Template:
    template = Template(_PROMPT_FILE.read_text(encoding="utf-8"))
    if not template.is_valid():
        raise ValueError("Invalid judge prompt template.")
    return template


def stratified_sample(records: list[dict], size: int) -> list[dict]:
    """Deterministic held-out sample: round-robin over language x boundary strata.

    Strata are visited in sorted (language, boundary) order; records keep their
    source order inside a stratum. size <= 0 or >= len(records) samples all.
    """
    if size is None or size <= 0 or size >= len(records):
        return list(records)
    strata: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        key = (str(record.get("language", "unknown")), str(record.get("boundary", "")))
        strata.setdefault(key, []).append(record)
    sampled: list[dict] = []
    keys = sorted(strata)
    position = 0
    while len(sampled) < size:
        added = False
        for key in keys:
            bucket = strata[key]
            if position < len(bucket):
                sampled.append(bucket[position])
                added = True
                if len(sampled) == size:
                    break
        if not added:
            break
        position += 1
    return sampled


def _batch_payload(batch: list[tuple[int, dict]]) -> str:
    lines = []
    for position, record in batch:
        entry = {"index": position, "text": record.get("text", "")}
        contextual = (record.get("contextual_text") or "").strip()
        if contextual:
            entry["contextual_text"] = contextual
        lines.append(json.dumps(entry, ensure_ascii=False))
    return "\n".join(lines)


def _parse_scores(response: dict, expected: list[int]) -> dict[int, dict]:
    scores = response.get("scores")
    if not isinstance(scores, list):
        return {}
    parsed: dict[int, dict] = {}
    for item in scores:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if index not in expected:
            continue
        parsed[index] = item
    return parsed


def _score_fields(item: dict) -> dict:
    score = item.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 5:
        score = None
    else:
        score = int(score)
    return {
        "score": score,
        "subject_present": item.get("subject_present"),
        "references_resolvable": item.get("references_resolvable"),
        "understandable_alone": item.get("understandable_alone"),
        "rationale": str(item.get("rationale", ""))[:300],
    }


def _default_fields(reason: str) -> dict:
    return {"score": None, "subject_present": None, "references_resolvable": None,
            "understandable_alone": None, "rationale": reason}


def _mean(values: list[float]) -> float | None:
    numbers = [value for value in values if value is not None]
    return round(sum(numbers) / len(numbers), 3) if numbers else None


def judge_chunks(records: list[dict], config, adapter: GenerationAdapter, *,
                 progress: Callable[[str], None] | None = None,
                 sample_size: int | None = None) -> tuple[list[dict], dict]:
    """Score chunk records; returns (per-chunk judge rows, aggregate summary)."""
    template = load_template()
    batch_size = max(1, config.chunk_judge_batch_size)
    sample = stratified_sample(records, config.chunk_judge_sample_size if sample_size is None
                               else sample_size)
    batches = [sample[i:i + batch_size] for i in range(0, len(sample), batch_size)]
    rows: list[dict] = []

    def run(batch: list[dict]) -> list[dict]:
        expected = list(range(len(batch)))
        prompt = template.substitute(rubric=RUBRIC, chunks=_batch_payload(
            list(enumerate(batch))))
        try:
            response = adapter.generate("judge", prompt)
        except Exception:
            response = None  # Never serialize provider errors; they may hold keys.
        parsed = _parse_scores(response, expected) if isinstance(response, dict) else {}
        results = []
        for position, record in zip(expected, batch):
            item = parsed.get(position, {})
            row = {
                "document_id": record.get("document_id", ""),
                "source_file": record.get("source_file", ""),
                "chunk_index": record.get("chunk_index", position),
                "language": record.get("language", "unknown"),
                "boundary": record.get("boundary", ""),
                "degraded": bool(record.get("degraded", False)),
                "section_path": record.get("section_path", ""),
                "raw": _score_fields(item.get("raw", {})) if isinstance(item.get("raw"), dict)
                else _default_fields("missing_response"),
                "contextual": _score_fields(item.get("contextual", {}))
                if isinstance(item.get("contextual"), dict)
                and (record.get("contextual_text") or "").strip()
                else None,
            }
            results.append(row)
        return results

    workers = max(1, config.chunk_concurrency)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="judge") as pool:
        for batch_rows in pool.map(run, batches):
            rows.extend(batch_rows)
            if progress:
                progress(f"judged {len(rows)}/{len(sample)} chunks")

    summary = _aggregate(rows, len(batches), config, len(records), len(sample))
    return rows, summary


def _aggregate(rows: list[dict], calls: int, config, total: int, sampled: int) -> dict:
    by_language: dict[str, list[dict]] = {}
    for row in rows:
        by_language.setdefault(row["language"], []).append(row)
    languages = {}
    for language, language_rows in sorted(by_language.items()):
        mean_raw = _mean([r["raw"]["score"] for r in language_rows])
        mean_contextual = _mean([r["contextual"]["score"] for r in language_rows
                                 if r.get("contextual")])
        languages[language] = {
            "chunks": len(language_rows),
            "mean_raw": mean_raw,
            "mean_contextual": mean_contextual,
            "delta": round(mean_contextual - mean_raw, 3)
            if mean_raw is not None and mean_contextual is not None else None,
        }
    mean_raw = _mean([r["raw"]["score"] for r in rows])
    mean_contextual = _mean([r["contextual"]["score"] for r in rows if r.get("contextual")])
    return {
        "prompt_version": PROMPT_VERSION,
        "model": config.synthesis_model,
        "provider": config.ocr_provider,
        "chunks": len(rows),
        "chunks_total": total,
        "sampled": sampled,
        "sample_size": config.chunk_judge_sample_size,
        "model_calls": calls,
        "batch_size": config.chunk_judge_batch_size,
        "mean_raw": mean_raw,
        "mean_contextual": mean_contextual,
        "delta": round(mean_contextual - mean_raw, 3)
        if mean_raw is not None and mean_contextual is not None else None,
        "contextual_chunks": sum(1 for r in rows if r.get("contextual")),
        "languages": languages,
    }