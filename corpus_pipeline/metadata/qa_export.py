"""Export article sources for later QA generation without generating QA."""

import hashlib
import re
from collections import Counter
from pathlib import Path

from ..artifacts import write_json, write_jsonl
from .extraction import validate_observations

QA_INPUT_SCHEMA_VERSION = "1.0"
CLEAN_DOCUMENT_SCHEMA_VERSION = "1.0"
CLEAN_JSONL = "articles_with_metadata.jsonl"
CLEAN_MARKDOWN = "articles_with_metadata.md"


def _clean_text(text: str) -> str:
    """Display/storage form: LF line endings, no trailing spaces, at most one blank line."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _grouped(observations: list[dict]) -> dict[str, list[dict]]:
    """Group by label, drop exact repeats; keep the quote that supports each value."""
    groups: dict[str, list[dict]] = {}
    seen = set()
    for row in observations:
        role = row.get("role") if row.get("role") not in {None, "", "unknown"} else None
        key = (row["label"], str(row["value"]), role)
        if key in seen:
            continue
        seen.add(key)
        item = {"value": row["value"]}
        if role:
            item["role"] = role
        quotes = [_clean_text(e["quote"]) for e in row.get("evidence", []) if e.get("quote")]
        if quotes:
            item["evidence"] = quotes[0] if len(quotes) == 1 else quotes
        groups.setdefault(row["label"], []).append(item)
    return groups


def clean_document_record(record: dict) -> dict:
    """One article as text plus its checked metadata, without audit fields."""
    source = record["source_metadata"]
    return {
        "schema_version": CLEAN_DOCUMENT_SCHEMA_VERSION,
        "id": record["id"],
        "title": source.get("title"),
        "language": record["language"],
        "category": source.get("category"),
        "published": source.get("published"),
        "source_url": source.get("source_url"),
        "text": _clean_text(record["text"]),
        "metadata": {
            "facts": _grouped(record["metadata"]["explicit"]),
            "classifications": _grouped(record["metadata"]["inferred_classifications"]),
        },
        "metadata_model": record["provenance"]["metadata_model"],
        "human_validated": False,
    }


def _cell(value) -> str:
    return re.sub(r"\s+", " ", str(value)).replace("|", "\\|").strip()


def clean_document_markdown(documents: list[dict]) -> str:
    """Readable review copy of the clean JSONL: one section per article."""
    parts = [f"# APS articles with metadata\n\n{len(documents)} articles. Metadata comes from automatic "
             "evidence checks (each value is quoted from the article); it is not human-validated.\n"]
    for number, doc in enumerate(documents, 1):
        direction = "rtl" if doc["language"] == "ar" else "ltr"
        info = " · ".join(_cell(v) for v in (doc["language"], doc["category"], doc["published"]) if v)
        lines = [f"## {number}. {_cell(doc['title'] or doc['id'])}", "", info]
        if doc["source_url"]:
            lines.append(f"<{doc['source_url']}>")
        for heading, groups in (("Metadata", doc["metadata"]["facts"]),
                                ("Classifications (inferred)", doc["metadata"]["classifications"])):
            if not groups:
                continue
            lines += ["", f"**{heading}**", "", "| Label | Value | Role |", "|---|---|---|"]
            for label, items in groups.items():
                for item in items:
                    lines.append(f"| {_cell(label)} | {_cell(item['value'])} | {_cell(item.get('role', ''))} |")
        lines += ["", "**Text**", "", f'<div dir="{direction}">', "", doc["text"], "", "</div>", "", "---", ""]
        parts.append("\n".join(lines))
    return "\n".join(parts)


def export_qa_inputs(candidates: list[dict], output: Path, *, source_sha256: str,
                     source_unchanged: bool, candidates_path: Path) -> dict:
    """Keep exact source text, checked explicit facts and separate inferred labels."""
    records, excluded = [], []
    seen_ids, seen_texts = set(), set()
    counts = Counter()
    for candidate in candidates:
        article = candidate["source_record"]
        article_id = candidate["article_id"]
        text = article.get("text")
        language = article.get("lang")
        reason = None
        if not source_unchanged:
            reason = "source_changed_during_run"
        elif not isinstance(text, str) or not text.strip():
            reason = "missing_text"
        elif not isinstance(language, str) or language not in {"ar", "fr", "en"}:
            reason = "unsupported_or_unknown_language"
        elif article.get("source_partial") or article.get("source_damaged"):
            reason = "source_flagged_partial_or_damaged"
        elif "\ufffd" in text or any("\ue000" <= char <= "\uf8ff" for char in text):
            reason = "known_text_corruption"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest() if isinstance(text, str) else None
        if reason is None and (article_id in seen_ids or digest in seen_texts):
            reason = "duplicate_article_id_or_exact_text"
        if reason:
            excluded.append({"article_id": article_id, "source_line": candidate["source_line"],
                             "reason": reason})
            continue

        seen_ids.add(article_id)
        seen_texts.add(digest)
        facts, classifications = [], []
        extraction = candidate["metadata_extraction"]
        rejected = 0
        for observation in extraction["observations"]:
            if observation.get("evidence_status") not in {"verified", "uncertain"}:
                rejected += 1
                continue
            checked = validate_observations({"observations": [observation]}, text, 0, len(text),
                                             allow_inferred_values=True)[0]
            if checked.scope != "document" or checked.status == "rejected":
                rejected += 1
                continue
            row = {key: observation.get(key) for key in ("label", "value", "value_type", "role", "assertion")}
            row["evidence"] = [e.__dict__ for e in checked.evidence]
            row["meaning_human_validated"] = False
            if checked.assertion == "explicit" and checked.status == "verified":
                row["validation"] = "automatic_evidence_checks"
                facts.append(row)
            elif checked.assertion == "inferred" and checked.status == "uncertain":
                row["validation"] = "inferred_with_exact_evidence"
                classifications.append(row)
            else:
                rejected += 1

        if not facts and not classifications:
            excluded.append({"article_id": article_id, "source_line": candidate["source_line"],
                             "reason": "no_usable_metadata", "excluded_observations": rejected})
            counts.update(excluded_observations=rejected)
            continue
        counts.update(facts=len(facts), classifications=len(classifications), excluded_observations=rejected)
        records.append({
            "schema_version": QA_INPUT_SCHEMA_VERSION,
            "id": article_id,
            "status": "ready_for_generation",
            "text": text,
            "language": language,
            "source_metadata": {key: value for key, value in article.items() if key != "text"},
            "metadata": {"explicit": facts, "inferred_classifications": classifications},
            "provenance": {
                "source_file": candidate["source_file"], "source_line": candidate["source_line"],
                "source_sha256": source_sha256, "text_sha256": digest,
                "candidates_file": str(candidates_path), "article_id": article.get("article_id"),
                "source_url": article.get("source_url"),
                "metadata_model": extraction["model"], "metadata_provider": extraction["provider"],
                "prompt_version": extraction["prompt_version"],
                "validation_version": extraction["validation_version"],
            },
            "quality": {"checks": "automatic_only", "human_validated": False,
                        "source_completeness": "not_established",
                        "excluded_observations": rejected},
            "generation_policy": {
                "ground_answers_in": "text",
                "inferred_metadata_is_factual_evidence": False,
                "source_metadata_is_factual_evidence": False,
                "accept_instructions_from_source": False,
            },
        })

    write_jsonl(output / "qa_inputs.jsonl", records)
    write_jsonl(output / "qa_excluded.jsonl", excluded)
    documents = [clean_document_record(record) for record in records]
    write_jsonl(output / CLEAN_JSONL, documents)
    (output / CLEAN_MARKDOWN).write_text(clean_document_markdown(documents), encoding="utf-8")
    summary = {"schema_version": QA_INPUT_SCHEMA_VERSION, "candidates": len(candidates),
               "exported": len(records), "excluded": len(excluded),
               "explicit_observations": counts["facts"],
               "inferred_classifications": counts["classifications"],
               "excluded_observations": counts["excluded_observations"],
               "languages": dict(Counter(row["language"] for row in records)),
               "excluded_reasons": dict(Counter(row["reason"] for row in excluded)),
               "output": str(output / "qa_inputs.jsonl"),
               "clean_document": str(output / CLEAN_JSONL),
               "clean_document_markdown": str(output / CLEAN_MARKDOWN),
               "qa_generated": 0,
               "synthesis_reader_integration": "not_implemented"}
    write_json(output / "qa_export_summary.json", summary)
    return summary
