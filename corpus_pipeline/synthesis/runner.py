"""Bounded, resumable three-phase synthesis with a no-network dry run."""

import json
import hashlib
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Template
from typing import Callable

from config import PipelineConfig
from ..artifacts import fingerprint, write_json, write_jsonl
from ..settings import load_json
from .client import CompatibleGenerationAdapter, GenerationAdapter
from .screening import screen_document
from .segmentation import SynthesisUnit, segment_document
from .validation import validate_generation

PROMPTS = Path(__file__).parent / "prompts"
PHASES = ("question", "answer", "explanation")
REASONING_TYPES = ("conditional_application", "exception_analysis", "procedural_tracing", "deadline_calculation")
GENERAL_TASKS = ("concept_explanation", "comparison", "practical_application", "procedural_explanation")


def prompt_templates(*, general: bool = False) -> dict[str, Template]:
    """Read and validate every prompt even when no units are eligible."""
    result = {}
    for phase in PHASES:
        filename = f"general_{phase}.txt" if general else f"{phase}.txt"
        template = Template((PROMPTS / filename).read_text(encoding="utf-8"))
        if not template.is_valid():
            raise ValueError(f"Invalid {phase} prompt template.")
        result[phase] = template
    return result


def generate_unit(unit: SynthesisUnit, config: PipelineConfig, adapter: GenerationAdapter,
                  templates: dict[str, Template], index: int, checkpoint_dir: Path,
                  run_fingerprint: str, *, stop_after: str | None = None,
                  on_phase: Callable | None = None) -> dict:
    """Checkpoint valid phase outputs; retry failed validation without losing earlier phases."""
    identity = fingerprint([unit.id, run_fingerprint, index % len(REASONING_TYPES), index % 2])
    checkpoint = checkpoint_dir / f"{identity}.json"
    previous = load_json(checkpoint)
    responses = previous.get("responses", {})
    prompts = previous.get("prompts", {})
    from ..ocr.base import redact_secrets
    secrets = {config.effective_api_key(), config.ocr_api_key} - {""}
    validations = {}
    tasks = GENERAL_TASKS if unit.tier == "general" else REASONING_TYPES
    fields = {"language": config.synthesis_language, "source": unit.text,
              "perspective": ("first_person", "third_person_generic_roles")[index % 2],
              "reasoning_type": tasks[index % len(tasks)],
              "question": "", "answer": ""}
    for phase in PHASES:
        errors = []
        for attempt in range(config.synthesis_max_attempts):
            response = responses.get(phase)
            prompt = templates[phase].substitute(fields)
            if response is None:
                # Explanation template has no source placeholder, so raw source is never transmitted.
                if errors:
                    prompt += "\nCorrect validation failures: " + ", ".join(errors)
                response = adapter.generate(phase, prompt)
                prompts[phase] = prompt
            serialized = json.dumps(response, ensure_ascii=False)
            if redact_secrets(serialized) != serialized or any(secret in serialized for secret in secrets):
                responses.pop(phase, None)
                errors = ["Credential-like content in generated response; withheld."]
                continue
            validation = validate_generation(
                phase, response, unit, config.synthesis_language,
                question=fields["question"], answer=fields["answer"])
            if validation.passed:
                response = {key: response[key] for key in ("text", "evidence") if key in response}
                responses[phase] = response
                validations[phase] = asdict(validation)
                if phase in fields:
                    fields[phase] = response["text"]
                saved = {"responses": responses}
                if on_phase is not None:
                    saved["prompts"] = prompts
                write_json(checkpoint, saved)
                if on_phase is not None:
                    on_phase(phase, response, prompts.get(phase, prompt), identity)
                if phase == stop_after:
                    return {"id": identity, "status": "question_ready", "source_file": unit.source_file}
                break
            errors = validation.errors
            responses.pop(phase, None)
        else:
            return {"id": identity, "status": "validation_failed", "phase": phase,
                    "errors": errors, "source_file": unit.source_file}
    metadata = {
        "source_file": unit.source_document or unit.source_file,
        "source_sha256": unit.source_document_sha256 or unit.source_sha256,
        "cleaned_source_file": unit.source_file, "cleaned_sha256": unit.source_sha256,
        "unit_id": unit.id,
        "law_title": unit.law_title, "law_number": unit.law_number,
        "article_numbers": unit.article_numbers, "pages": unit.pages, "category": unit.category,
        "tier": unit.tier,
    }
    if unit.synthesis_mode == "automatic":
        metadata.update(topic=unit.topic, topic_group_id=unit.topic_group_id,
                        char_start=unit.char_start, char_end=unit.char_end)
    if config.synthesis_metadata_enabled:
        from ..metadata.runner import metadata_provenance
        metadata["discovered_metadata"] = metadata_provenance(unit.source_sha256, config)
    return {
        "id": identity, "status": "pending_review", "question": responses["question"]["text"],
        "answer": responses["answer"]["text"], "reasoning_chain": responses["explanation"]["text"],
        "native_chain_of_thought": None, "rationale_kind": "public_explanation",
        "source_text": unit.text, "provenance": metadata,
        "sensitive_values": unit.sensitive_values,
        "evidence": {phase: responses[phase].get("evidence", []) for phase in ("question", "answer")},
        "language": config.synthesis_language, "question_type": fields["perspective"],
        "reasoning_type": fields["reasoning_type"], "scores": {}, "validations": validations,
        "pending_checks": ["semantic_grounding", "personal_names_review", "dialect_screening", "quality_review"],
        "provider": config.ocr_provider, "model": config.synthesis_model,
    }


def synthesize(paths: list[Path], config: PipelineConfig, *, dry_run: bool = False,
               adapter: GenerationAdapter | None = None, max_samples: int | None = None,
               topics_only: bool = False, progress: Callable[[str], None] | None = None) -> dict:
    """Write a plan, candidates, failures, and summary without modifying legacy exports."""
    config.validate_training()
    limit = config.synthesis_max_samples if max_samples is None else max_samples
    if limit < 1:
        raise ValueError("--max-samples must be positive.")
    templates = prompt_templates()
    general_templates = prompt_templates(general=True)
    automatic = config.synthesis_screening_mode == "automatic"
    if topics_only and not automatic:
        raise ValueError("Topic discovery requires automatic screening mode.")
    if any(path.suffix.lower() not in {".txt", ".md"} for path in paths):
        raise ValueError("Synthesis consumes cleaned TXT/MD; run extraction first.")
    # Validate live credentials/model before processing a batch. Fakes and dry runs need neither.
    if not dry_run and adapter is None:
        adapter = CompatibleGenerationAdapter(config)
    policy, overrides = load_json(config.screening_path), load_json(config.manual_overrides_path)
    discovery = None
    topic_screens = {}
    if automatic:
        from .topics import TopicDiscovery, topic_screening
        automatic_paths = [path for path in paths if not overrides.get(
            str(path.resolve()), overrides.get(path.name))]
        discovery = TopicDiscovery(config, adapter, dry_run, progress).discover(automatic_paths)
        topic_screens = {doc["source_file"]: topic_screening(doc) for doc in discovery["documents"]}
        write_json(config.stage_output_dir / "synthesis" / "topics.json", discovery)
    units: list[SynthesisUnit] = []
    documents = []
    for path in paths:
        if path.suffix.lower() not in {".txt", ".md"}:
            raise ValueError("Synthesis consumes cleaned TXT/MD; run extraction first.")
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")
        overridden = bool(overrides.get(str(path.resolve()), overrides.get(path.name)))
        screening = (topic_screens[str(path)] if automatic and not overridden
                     else screen_document(text, path, policy, overrides))
        source_hash = hashlib.sha256(raw).hexdigest()
        segmented = segment_document(text, path, screening, group_size=config.article_group_size,
                                     min_chars=config.min_article_chars, policy=policy, source_hash=source_hash,
                                     general_chunk_chars=config.general_chunk_chars)
        fallback_warning = []
        if automatic and not overridden and not segmented and screening.tier in {"statutory_law", "case_law"}:
            # A thematic classifier must never make article headings a prerequisite for general text.
            screening.tier = "general"
            segmented = segment_document(text, path, screening, min_chars=config.min_article_chars,
                                         source_hash=source_hash, general_chunk_chars=config.general_chunk_chars)
            fallback_warning.append("No usable legal segments; using general passages.")
        if automatic:
            for unit in segmented:
                unit.synthesis_mode = "automatic"
                unit.topic = screening.metadata.get("topic", "")
                unit.topic_group_id = screening.metadata.get("topic_group_id")
        extraction_report = load_json(path.with_suffix(".report.json"))
        for unit in segmented:
            unit.source_document = extraction_report.get("source", "")
            unit.source_document_sha256 = extraction_report.get("source_sha256", "")
        # Unvalidated keyword-only decisions require manual adjudication, except exclusion.
        partial = bool(extraction_report.get("failed_pages")) or extraction_report.get("status") == "partial"
        allowed = not screening.degraded or (automatic and screening.tier == "general")
        eligible = segmented if allowed and screening.tier not in {"administrative_noise", "manual"} and not partial else []
        units.extend(eligible)
        documents.append({"source_file": str(path), "bytes": len(raw), "screening": asdict(screening),
                          "eligible_units": len(eligible), "segmented_units": len(segmented),
                          "warnings": ((["Unvalidated screening: manual adjudication required."]
                                       if screening.degraded and not automatic else []) +
                                       screening.metadata.get("topic_warnings", []) + fallback_warning +
                                       (["Partial extraction: repair failed pages before synthesis."] if partial else []))})
    selected = units[:limit]
    output = config.stage_output_dir / "synthesis"
    identity_settings = {
        "version": 1, "prompts": {k: v.template for k, v in templates.items()},
        "model": config.synthesis_model, "provider": config.ocr_provider,
        "endpoint": config.ocr_base_url, "language": config.synthesis_language,
        "tokens": config.synthesis_max_tokens,
    }
    if automatic:
        identity_settings["general_prompts"] = {k: v.template for k, v in general_templates.items()}
    identity = fingerprint(identity_settings)
    plan = {"dry_run": dry_run, "documents": documents, "eligible_units": len(units),
            "selected_units": len(selected), "max_samples": limit,
            "max_generation_requests": len(selected) * 3 * config.synthesis_max_attempts,
            "units": [{k: v for k, v in asdict(u).items() if k != "sensitive_values"} for u in selected]}
    if automatic:
        plan.update(screening_mode="automatic", topic_groups=len(discovery["groups"]),
                    topic_model_calls=discovery["model_calls"], topics_only=topics_only,
                    topic_max_calls=config.topic_max_calls,
                    topic_pending_documents=sum(doc["status"] != "discovered" for doc in discovery["documents"]),
                    topic_ungrouped_documents=sum(doc["grouping_status"] != "grouped" for doc in discovery["documents"]))
    write_json(output / "plan.json", plan)
    if dry_run or topics_only:
        write_json(output / ("dry-run-summary.json" if dry_run else "topics-summary.json"), plan)
        return plan

    def run(item: tuple[int, SynthesisUnit]) -> dict:
        index, unit = item
        try:
            selected_templates = general_templates if unit.tier == "general" else templates
            return generate_unit(unit, config, adapter, selected_templates, index, output / "checkpoints", identity)
        except Exception:
            # Provider errors or custom adapter exceptions may contain credentials: never serialize them.
            return {"id": fingerprint([unit.id, identity]), "status": "generation_failed",
                    "source_file": unit.source_file, "errors": [
                        f"Generation failed for provider {config.ocr_provider}; check settings or retry."]}

    with ThreadPoolExecutor(max_workers=config.synthesis_concurrency, thread_name_prefix="synthesis") as pool:
        results = list(pool.map(run, enumerate(selected)))
    candidates = [record for record in results if record["status"] == "pending_review"]
    failures = [record for record in results if record["status"] != "pending_review"]
    write_jsonl(output / "qa.jsonl", candidates)
    write_jsonl(output / "failed.jsonl", failures)
    summary = {"generated": len(candidates), "failed": len(failures), "selected": len(selected),
               "provider": config.ocr_provider, "model": config.synthesis_model,
               "degraded": any(doc["screening"]["degraded"] for doc in documents),
               "manual_documents": sum(doc["screening"]["tier"] == "manual" or doc["screening"]["degraded"]
                                       for doc in documents)}
    if automatic:
        summary.update(screening_mode="automatic", topic_groups=len(discovery["groups"]),
                       topic_model_calls=discovery["model_calls"],
                       topic_pending_documents=sum(doc["status"] != "discovered" for doc in discovery["documents"]),
                       topic_ungrouped_documents=sum(doc["grouping_status"] != "grouped" for doc in discovery["documents"]))
    write_json(output / "summary.json", summary)
    return summary


def synthesize_chunks(records: list[dict], config: PipelineConfig, *, questions_only: bool = False,
                      dry_run: bool = False, adapter: GenerationAdapter | None = None,
                      max_samples: int | None = None, progress: Callable[[str], None] | None = None) -> dict:
    """Run the question and answer agents on saved chunks, preserving their identities."""
    from .segmentation import ARTICLE_PATTERN
    from ..ocr.base import redact_secrets
    config.validate_training()
    material = json.dumps(records, ensure_ascii=False)
    if redact_secrets(material) != material or any(
            secret and secret in material for secret in (config.effective_api_key(), config.ocr_api_key)):
        raise ValueError("Source contains a credential; synthesis was withheld.")
    limit = config.synthesis_max_samples if max_samples is None else max_samples
    if limit < 1:
        raise ValueError("Maximum samples must be positive.")
    selected = [row for row in records if not row.get("source_partial") and not row.get("source_damaged")
                and len(row.get("text", "").strip()) >= config.min_article_chars][:limit]
    # Repeated uploads must not race on the same checkpoint file.
    selected = list({fingerprint(row): row for row in selected}.values())
    records_by_id = {}
    adjacent_ids_by_id = {}
    rows_by_doc = {}
    for index, item in enumerate(records):
        provenance = item.get("provenance", {})
        chunk_id = provenance.get("unit_id") or item.get("uuid", "")
        doc_id = provenance.get("document_id") or item.get("source", f"row-{index}")
        if chunk_id:
            records_by_id.setdefault((doc_id, chunk_id), item)
        rows_by_doc.setdefault(doc_id, []).append((index, chunk_id, item))
    for doc_id, group in rows_by_doc.items():
        group.sort(key=lambda entry: (entry[2].get("provenance", {}).get("char_start", -1),
                                      entry[2].get("provenance", {}).get("char_end", -1)))
        for index, (_, chunk_id, _) in enumerate(group):
            if chunk_id:
                adjacent_ids_by_id[(doc_id, chunk_id)] = {candidate for candidate in (
                    group[index - 1][1] if index else "",
                    group[index + 1][1] if index + 1 < len(group) else "") if candidate}
    templates = prompt_templates(general=True)
    legal_templates = prompt_templates()
    output = config.stage_output_dir / "synthesis"
    identity = fingerprint({"version": "saved-chunks-1", "model": config.synthesis_model,
                            "provider": config.ocr_provider, "endpoint": config.ocr_base_url,
                            "language": config.synthesis_language, "tokens": config.synthesis_max_tokens,
                            "prompts": [t.template for t in [*templates.values(), *legal_templates.values()]]})
    plan = {"selected_units": len(selected), "eligible_units": len(selected), "dry_run": dry_run,
            "excluded": len(records) - len(selected), "questions_only": questions_only,
            "max_generation_requests": len(selected) * (1 if questions_only else 3) * config.synthesis_max_attempts}
    write_json(output / "agents-plan.json", plan)
    if dry_run:
        return plan
    adapter = adapter or CompatibleGenerationAdapter(config)

    def run(item: tuple[int, dict]) -> tuple[dict, dict]:
        index, row = item
        import uuid
        row = {"lang": "unknown", **row}
        row.setdefault("uuid", str(uuid.uuid5(uuid.NAMESPACE_URL, fingerprint(row))))
        provenance = row.get("provenance", {})
        # New metadata exports declare structural type explicitly. Preserve the
        # old JORADP schema as a compatibility path for previously saved chunks.
        legal = (row.get("document_type") == "structured_legal" or
                 ("document_type" not in row and bool(row.get("law_number"))))
        original_text = row["text"]
        current_id = provenance.get("unit_id") or row.get("uuid", "")
        current_doc = provenance.get("document_id") or row.get("source", f"row-{index}")
        requested_ids = row.get("referral_chunk_ids", [])
        if not isinstance(requested_ids, list):
            requested_ids = []
        referral_ids = list(dict.fromkeys(
            item for item in requested_ids
            if isinstance(item, str) and item in adjacent_ids_by_id.get((current_doc, current_id), set())
            and (current_doc, item) in records_by_id))
        referral_chunks = [(chunk_id, records_by_id[(current_doc, chunk_id)]) for chunk_id in referral_ids]
        generation_text = original_text
        if referral_chunks:
            context = "\n\n".join(f"[Referenced adjacent chunk {chunk_id}]\n{item.get('text', '')}"
                                   for chunk_id, item in referral_chunks)
            generation_text += f"\n\nREFERENCED CONTEXT (supplementary; original chunk above):\n{context}"
        unit = SynthesisUnit(provenance.get("cleaned_source_file", provenance.get("source_file", row["source"])),
                             provenance.get("cleaned_sha256", provenance.get("source_sha256", "")),
                             generation_text, "statutory_law" if legal else "general",
                             "", "",
                             row.get("article_numbers") or [m["number"] for m in ARTICLE_PATTERN.finditer(row["text"])],
                             provenance.get("pages", []), char_start=provenance.get("char_start"),
                             char_end=provenance.get("char_end"))
        unit.source_document = provenance.get("source_file", "")
        unit.source_document_sha256 = provenance.get("source_sha256", "")
        exports = {}

        def on_phase(phase: str, response: dict, prompt: str, record_id: str) -> None:
            if phase == "question":
                exports["question"] = {**row, "instruction": response["text"], "prompt_Q": prompt}
            elif phase == "answer":
                exports["answer"] = {**exports["question"], "output": response["text"], "prompt_A": prompt}

        try:
            result = generate_unit(unit, config, adapter, legal_templates if legal else templates,
                                   index, output / "checkpoints", identity,
                                   stop_after="question" if questions_only else None, on_phase=on_phase)
            if result["status"] == "pending_review":
                result["provenance"].update(provenance)
                result["source_text"] = original_text
                if "referral_chunk_ids" in row:
                    result["referral_chunk_ids"] = referral_ids
                result.update({k: v for k, v in exports["answer"].items() if k != "provenance"})
            if progress:
                progress(f"Generated unit {index + 1}/{len(selected)}")
            return result, exports
        except Exception:
            return {"status": "generation_failed", "source": row.get("source"),
                    "errors": [f"Generation failed for provider {config.ocr_provider}; check settings or retry."]}, exports

    with ThreadPoolExecutor(max_workers=config.synthesis_concurrency, thread_name_prefix="synthesis") as pool:
        results = list(pool.map(run, enumerate(selected)))
    write_jsonl(output / "questions" / "questions.jsonl", [exports["question"] for _, exports in results if "question" in exports])
    if not questions_only:
        write_jsonl(output / "answers" / "answers.jsonl", [exports["answer"] for _, exports in results if "answer" in exports])
        write_jsonl(output / "qa.jsonl", [r for r, _ in results if r["status"] == "pending_review"])
    failures = [r for r, _ in results if r["status"] not in {"question_ready", "pending_review"}]
    write_jsonl(output / "failed.jsonl", failures)
    summary = {**plan, "generated": len(results) - len(failures), "failed": len(failures),
               "provider": config.ocr_provider, "model": config.synthesis_model}
    write_json(output / ("questions-summary.json" if questions_only else "summary.json"), summary)
    return summary
