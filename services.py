"""Service layer: the business callbacks behind the Streamlit interface.

Importable without a server: the Streamlit UI in ``app.py`` and the tests both
call these callbacks, and no provider, model, or network is touched at import.
"""

import os
import math
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator


from config import DEFAULT_PROVIDER, LOG_LEVEL, PipelineConfig, provider_choices, provider_profile
from corpus_pipeline.logging_utils import configure_logging
from corpus_pipeline.ocr.registry import create_adapter
from corpus_pipeline.processor import process_batch

configure_logging(LOG_LEVEL)

_DEFAULTS = PipelineConfig()
STAGE_OUTPUT_DEFAULT = "data"  # GUI root; legacy CLI defaults are unchanged.
BENCHMARK_DIR_DEFAULT = str(_DEFAULTS.benchmark_dir)
REFERENCE_DIR_DEFAULT = str(_DEFAULTS.benchmark_reference_dir)
MANUAL_OVERRIDES_DEFAULT = str(_DEFAULTS.manual_overrides_path or "")
LIVE_LOG_LINES = 400
EMBEDDING_PRESETS = [
    "local://Qwen/Qwen3-Embedding-8B",
    "minishlab/potion-base-8M",
    "minishlab/potion-multilingual-128M",
]

# Malformed JSONL records raise KeyError/TypeError/AttributeError from stage internals;
# report those as stage failures instead of letting the GUI event crash.
STAGE_ERRORS = (ValueError, RuntimeError, OSError, KeyError, TypeError, AttributeError)

# Only these providers expose an OpenAI-compatible text endpoint for stages 3 and 5.
GENERATION_PROVIDER_IDS = {"basalt", "openai_compatible"}
GENERATION_PROVIDERS = [choice for choice in provider_choices() if choice[1] in GENERATION_PROVIDER_IDS]
GENERATION_DEFAULT = (
    DEFAULT_PROVIDER if DEFAULT_PROVIDER in GENERATION_PROVIDER_IDS
    else GENERATION_PROVIDERS[0][1]
)

# Advanced settings are grouped by the stage that consumes them. The defaults
# come from PipelineConfig (and therefore still honor .env); GUI edits only
# override the current run.
STAGE_SETTINGS = {
    "generation": [
        ("ocr_timeout_s", "int", "Request timeout (seconds)"),
        ("ocr_max_retries", "nonnegative_int", "HTTP retry attempts"),
        ("ocr_retry_base_s", "float", "Initial retry delay (seconds)"),
        ("synthesis_timeout_s", "int", "Text generation timeout (seconds)"),
        ("synthesis_reasoning_effort", "text", "Reasoning effort hint (empty = server default)"),
    ],
    "chunking": [
        ("chunk_min_tokens", "int", "Minimum chunk tokens"),
        ("chunk_max_tokens", "int", "Maximum chunk tokens"),
        ("chunk_semantic", "bool", "Semantic boundaries (local embedder)"),
        ("chunk_similarity_threshold", "float", "Valley threshold (shared default)"),
        ("chunk_similarity_threshold_ar", "float", "Valley threshold (Arabic)"),
        ("chunk_similarity_threshold_fr", "float", "Valley threshold (French)"),
        ("chunk_similarity_threshold_en", "float", "Valley threshold (English)"),
        ("chunk_contextualize", "bool", "Contextualize chunks (local generation model)"),
        ("chunk_concurrency", "int", "File concurrency"),
        ("chunk_judge_batch_size", "int", "Judge batch size"),
        ("chunk_judge_sample_size", "int", "Judge sample size (0 = every chunk)"),
        ("sentence_segmenter_model", "text", "Sentence segmenter model (empty = deterministic)"),
        ("local_embedding_model", "text", "Local embedding model"),
        ("local_embedding_style", "text", "Embedding prefix style (auto/e5/qwen3)"),
        ("embedding_dimensions", "int", "Embedding dimensions (MRL target)"),
        ("embedding_device", "text", "Embedding device (auto/cuda/cpu)"),
        ("embedding_batch_size", "int", "Embedding batch size"),
    ],
    "benchmarks": [
        ("benchmark_dir", "path", "Benchmark history folder"),
        ("benchmark_reference_dir", "path", "Corrected reference text folder"),
    ],
    "extract": [
        ("output_dir", "path", "Extraction output folder"),
        ("cache_db", "path", "OCR cache database"),
        ("include_page_markers", "bool", "Include page markers in extracted text"),
        ("page_marker_template", "text", "Page marker template (use {page} for the page number)"),
        ("languages", "languages", "OCR language hints"),
        ("semantic_rules_enabled", "bool", "Apply deterministic text corrections"),
        ("rules_data_path", "path", "Correction rules file"),
        ("wrong_words_path", "path", "Word corrections file"),
        ("render_dpi", "int", "PDF render DPI"),
        ("ocr_timeout_s", "int", "OCR request timeout (seconds)"),
        ("ocr_max_retries", "nonnegative_int", "OCR retry attempts"),
        ("ocr_retry_base_s", "float", "Retry delay (seconds)"),
        ("min_extracted_chars", "nonnegative_int", "Minimum extracted characters before OCR"),
        ("min_valid_char_ratio", "float01", "Minimum valid-character ratio"),
        ("full_page_image_ratio", "float01", "Full-page image threshold"),
        ("benchmark_enabled", "bool", "Save extraction benchmark metrics"),
        ("benchmark_strip_diacritics", "bool", "Ignore Arabic diacritics in comparison"),
        ("benchmark_unify_alef", "bool", "Unify Alef variants in comparison"),
        ("benchmark_unify_ya", "bool", "Unify Ya variants in comparison"),
        ("benchmark_max_eval_chars", "int", "Maximum benchmark characters per document"),
    ],
    "synthesis": [
        ("synthesis_language", "text", "Generated QA language"),
        ("synthesis_concurrency", "int", "QA units generated concurrently"),
        ("synthesis_max_attempts", "int", "Attempts per QA unit"),
        ("synthesis_max_tokens", "int", "Maximum generation tokens"),
        ("topic_sample_chars", "int", "Characters sampled per document"),
        ("topic_group_batch_size", "int", "Existing theme groups compared per request"),
        ("topic_similarity_threshold", "float01", "Theme similarity threshold"),
        ("general_chunk_chars", "int", "Text chunk size (characters)"),
        ("article_group_size", "choice_int:2|3|4", "Articles per QA unit"),
        ("min_article_chars", "int", "Minimum article length"),
        ("screening_path", "path", "Screening rules file"),
        ("synthesis_metadata_enabled", "bool", "Attach metadata references to QA provenance"),
    ],
    "metadata": [
        ("metadata_semantic_threshold", "float01", "Semantic boundary threshold"),
        ("metadata_chunk_tokens", "int", "Maximum tokens per semantic chunk"),
        ("metadata_chunk_chars", "int", "Maximum characters per chunk"),
        ("metadata_similarity_window", "int", "Semantic similarity window"),
        ("metadata_delimiters", "delimiters", "Sentence delimiters (one per line; use \\n\\n for blank line)"),
        ("metadata_include_delim", "choice:prev|next", "Keep delimiter with previous or next chunk"),
        ("metadata_max_attempts", "int", "Metadata extraction attempts"),
        ("metadata_max_tokens", "int", "Maximum metadata response tokens"),
        ("metadata_match_threshold", "float01", "Field match threshold"),
        ("metadata_match_margin", "float01", "Minimum field-match margin"),
        ("metadata_promotion_documents", "int", "Documents required to promote a field"),
        ("metadata_min_confidence", "float01", "Minimum confidence for field promotion"),
    ],
    "metadata_chunking": [
        ("metadata_semantic_threshold", "float01", "Semantic boundary threshold"),
        ("metadata_chunk_tokens", "int", "Maximum tokens per chunk"),
        ("metadata_chunk_chars", "int", "Maximum characters per chunk"),
        ("metadata_similarity_window", "int", "Semantic similarity window"),
        ("metadata_delimiters", "delimiters", "Sentence delimiters (one per line; use \\n\\n for blank line)"),
        ("metadata_include_delim", "choice:prev|next", "Keep delimiter with previous or next chunk"),
    ],
    "metadata_extraction": [
        ("metadata_max_attempts", "int", "Metadata extraction attempts"),
        ("metadata_max_tokens", "int", "Maximum metadata response tokens"),
        ("metadata_match_threshold", "float01", "Field match threshold"),
        ("metadata_match_margin", "float01", "Minimum field-match margin"),
        ("metadata_promotion_documents", "int", "Documents required to promote a field"),
        ("metadata_min_confidence", "float01", "Minimum confidence for field promotion"),
    ],
    "governance": [
        ("language_mixing_threshold", "float01", "Language mixing threshold"),
        ("dialect_backend", "choice:lexicon|marbert", "Dialect detection method"),
        ("dialect_model_path", "optional_path", "Dialect model path (for model method)"),
        ("dialect_lexicon_path", "path", "Dialect lexicon file"),
        ("dialect_pass_threshold", "float01", "Dialect pass threshold"),
        ("dialect_intercept_threshold", "float01", "Dialect interception threshold"),
        ("dialect_degraded_intercept_threshold", "float01", "Degraded-model interception threshold"),
        ("dialect_validated", "bool", "Mark dialect model as validated"),
    ],
    "review": [
        ("review_max_attempts", "nonnegative_int", "Maximum targeted repair attempts"),
        ("synthesis_max_tokens", "int", "Maximum review / repair response tokens"),
    ],
    "evaluation": [
        ("metadata_eval_min_precision", "float01", "Evaluation minimum precision"),
        ("metadata_eval_min_recall", "float01", "Evaluation minimum recall"),
        ("metadata_eval_min_examples", "int", "Evaluation minimum examples"),
    ],
    "chunk_repair": [
        ("chunk_repair_enabled", "bool", "Repair defective chunk boundaries after evaluation"),
        ("chunk_repair_max_calls", "nonnegative_int", "Additional repair / re-evaluation calls"),
    ],
}

# The OCR tab exposes only settings used before Cleaning. The legacy extract
# schema remains available to existing callback callers.
STAGE_SETTINGS["ocr"] = [item for item in STAGE_SETTINGS["extract"] if item[0] not in {
    "output_dir", "semantic_rules_enabled", "rules_data_path", "wrong_words_path"}]
STAGE_SETTINGS["cleaning"] = [item for item in STAGE_SETTINGS["extract"] if item[0] in {
    "languages", "include_page_markers", "page_marker_template", "semantic_rules_enabled",
    "rules_data_path", "wrong_words_path"}]
STAGE_SETTINGS["agents"] = [item for item in STAGE_SETTINGS["synthesis"] if item[0] in {
    "synthesis_language", "synthesis_concurrency", "synthesis_max_attempts", "synthesis_max_tokens",
    "min_article_chars"}]


def _setting_default(config: PipelineConfig, name: str, kind: str) -> Any:
    value = getattr(config, name)
    if kind == "delimiters":
        return "\n".join(item.replace("\n", "\\n") for item in value)
    if kind == "languages":
        return value
    if kind == "optional_path":
        return str(value) if value is not None else ""
    return str(value) if kind == "path" and value is not None else value


def _apply_stage_settings(config: PipelineConfig, stage: str, values: tuple[Any, ...]) -> None:
    """Apply GUI settings to one run without modifying process environment."""
    if not values:
        return
    schema = STAGE_SETTINGS[stage]
    shared = (STAGE_SETTINGS["benchmarks"] if stage == "extract" else
              STAGE_SETTINGS["governance"] + STAGE_SETTINGS["generation"] if stage == "review" else
              STAGE_SETTINGS["generation"] if stage in {"synthesis", "metadata", "agents"} else [])
    if shared and len(values) == len(schema) + len(shared):
        schema = schema + shared
    if len(values) != len(schema):
        raise ValueError(f"Invalid {stage} settings: expected {len(schema)} values, got {len(values)}.")
    converted = {}
    for (name, kind, label), value in zip(schema, values):
        if kind == "bool":
            value = bool(value)
        elif kind in {"int", "nonnegative_int"}:
            number = float(value)
            minimum = 1 if kind == "int" else 0
            if not math.isfinite(number) or not number.is_integer() or number < minimum:
                raise ValueError(f"{label}: enter an integer >= {minimum}.")
            value = int(number)
        elif kind in {"float", "float01"}:
            value = float(value)
            if not math.isfinite(value) or value < 0 or (kind == "float01" and value > 1):
                raise ValueError(f"{label}: enter a finite number " + ("between 0 and 1." if kind == "float01" else ">= 0."))
        elif kind.startswith(("choice:", "choice_int:")):
            choices = kind.split(":", 1)[1].split("|")
            if str(value) not in choices:
                raise ValueError(f"{label}: choose one of {', '.join(choices)}.")
            if kind.startswith("choice_int:"):
                value = int(value)
        elif kind == "path":
            if not str(value or "").strip():
                raise ValueError(f"{label}: enter a path.")
            value = Path(str(value).strip()).expanduser()
        elif kind == "optional_path":
            value = Path(str(value).strip()).expanduser() if str(value or "").strip() else None
        elif kind == "delimiters":
            value = [item.replace("\\n", "\n") for item in str(value).splitlines() if item]
        elif kind == "languages":
            value = list(value or [])
            if not value:
                raise ValueError("Select at least one language hint.")
        if name == "page_marker_template":
            from string import Formatter
            if any(field not in {None, "page"} for _, field, _, _ in Formatter().parse(value)):
                raise ValueError("The page marker template supports only {page}.")
            value.format(page=1)
        converted[name] = value
    for name, value in converted.items():
        setattr(config, name, value)


def _provider_defaults(provider: str) -> tuple[str, str, str, str]:
    """Return base URL, model, API key, and a status line for one provider."""
    try:
        profile = provider_profile(provider)
    except ValueError as exc:
        return "", "", "", f"**{exc}**"
    key = os.environ.get(profile.api_key_env, "").strip()
    if key:
        status = (
            f"Key loaded from `{profile.api_key_env}` (masked, session-only, never logged). "
            "Edit it here to override for this session."
        )
    else:
        status = (
            f"No key found. Add `{profile.api_key_env}=...` to `.env`, "
            "or type a key here for this session only."
        )
    if profile.notes:
        status = f"{status}\n\n{profile.notes}"
    return profile.base_url, profile.model, key, status


def _generation_defaults(provider: str) -> tuple[str, str, str, str]:
    """Base URL, text model, key, and status for synthesis/LLM review."""
    try:
        profile = provider_profile(provider)
    except ValueError as exc:
        return "", "", "", f"**{exc}**"
    key = os.environ.get(profile.api_key_env, "").strip()
    model = os.environ.get("SYNTHESIS_MODEL", "").strip()
    status = (
        "Set a text-capable model explicitly. This is separate from the OCR vision model; "
        "the same provider key is used."
    )
    if not model:
        status += " `SYNTHESIS_MODEL` is empty, so live synthesis and LLM review will refuse to start."
    return profile.base_url, model, key, status


def _runtime_config(
    provider: str,
    key: str,
    base_url: str,
    model: str,
    *,
    synthesis_model: str | None = None,
    stage_output: str = "",
    manual_overrides: str | None = None,
) -> PipelineConfig:
    key = (key or "").strip()
    config = PipelineConfig(
        ocr_provider=provider,
        ocr_api_key=key,
        session_api_key_override=bool(key),
        ocr_base_url=base_url.strip(),
        ocr_model=model.strip(),
    )
    if synthesis_model is not None:
        config.synthesis_model = synthesis_model.strip()
    if stage_output and stage_output.strip():
        config.stage_output_dir = Path(stage_output.strip()).expanduser()
    if manual_overrides is not None:
        config.manual_overrides_path = Path(manual_overrides).expanduser() if manual_overrides.strip() else None
    return config


def _test_connection(provider: str, key: str, base_url: str, model: str) -> str:
    try:
        result = create_adapter(_runtime_config(provider, key, base_url, model)).test_connection()
        return f"Connection successful. Provider: {result.provider}"
    except Exception as exc:
        return f"Connection failed: {exc}"


def _collect_paths(files: Any, folder: str, extensions: set[str]) -> list[Path]:
    """Combine uploads and a folder path, keeping supported files in a stable order."""
    if files is None:
        items: list[Any] = []
    elif isinstance(files, (str, Path)):
        items = [files]
    else:
        items = list(files)
    paths: list[Path] = [Path(item) for item in items if item]
    folder = (folder or "").strip()
    if folder:
        folder_path = Path(folder).expanduser()
        if not folder_path.is_dir():
            raise ValueError(f"Folder does not exist or is not a directory: {folder_path}")
        paths.extend(sorted(
            path for path in folder_path.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions))
    deduplicated = list(dict.fromkeys(path.resolve() for path in paths))
    unsupported = [path for path in deduplicated if path.suffix.lower() not in extensions]
    if unsupported:
        raise ValueError(f"Unsupported file type: {unsupported[0].name}")
    return deduplicated


def _single_path(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return str(value) if value else ""


def _stage_output_path(value: str) -> Path:
    return Path((value or STAGE_OUTPUT_DEFAULT).strip()).expanduser()


def _concurrency_value(value: Any, default: int, name: str) -> int:
    """Interpret a GUI concurrency field; 0 means no limit."""
    if value in (None, ""):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer; use 0 for no limit.") from None
    if number < 0:
        raise ValueError(f"{name} cannot be negative; use 0 for no limit.")
    return number


def _stage_files(output: Path, names: tuple[str, ...]) -> list[str]:
    return [str(output / name) for name in names if (output / name).is_file()]


def _run(
    files: list[str] | None,
    folder: str,
    provider: str,
    key: str,
    base_url: str,
    model: str,
    file_concurrency: float | None = None,
    page_concurrency: float | None = None,
    ocr_concurrency: float | None = None,
    report: Callable[[str], None] | None = None,
    force: bool = False,
    test_connection: bool = False,
    rules_report: bool = False,
    *advanced_settings: Any,
    ocr_only: bool = False,
    force_ocr: bool = False,
) -> tuple[Any, ...]:
    try:
        paths = _collect_paths(files, folder, {".pdf", ".txt", ".md", ".docx"})
        file_workers = _concurrency_value(
            file_concurrency, _DEFAULTS.file_concurrency, "Documents at once")
        page_workers = _concurrency_value(
            page_concurrency, _DEFAULTS.page_concurrency, "Pages per document")
        ocr_workers = _concurrency_value(
            ocr_concurrency, _DEFAULTS.ocr_concurrency, "OCR calls in total")
        config = _runtime_config(provider, key, base_url, model)
        _apply_stage_settings(config, "extract", advanced_settings)
    except (ValueError, OSError, TypeError) as exc:
        return [], [], "", "", str(exc), []
    if not paths:
        return [], [], "", "", "Upload files or enter a folder path.", []
    config.file_concurrency = file_workers
    config.page_concurrency = page_workers
    config.ocr_concurrency = ocr_workers

    if test_connection:
        try:
            create_adapter(config).test_connection()
        except Exception:
            return [], [], "", "", "OCR connection test failed; check the provider, key, URL and model.", []
    options = {"apply_cleaning": False, "force_ocr": force_ocr} if ocr_only else {}
    summary = (process_batch(paths, config, force=True, progress=report, **options) if force else
               process_batch(paths, config, progress=report, **options))
    status_rows, page_rows, original, cleaned, outputs = [], [], [], [], []
    for result in summary["results"]:
        status_rows.append([Path(result["source"]).name, result.get("status", "failed"),
                            result.get("detected_type", ""), result.get("route_summary", ""),
                            "; ".join(result.get("warnings", [])) or result.get("error", "")])
        if result.get("output_path"):
            outputs.append(result["output_path"])
        if result.get("report_path") and Path(result["report_path"]).is_file():
            outputs.append(result["report_path"])
        if "original_text" in result:
            original.append(f"### {Path(result['source']).name}\n{result['original_text']}")
            cleaned.append(f"### {Path(result['source']).name}\n{result['cleaned_text']}")
        for page in result.get("pages", []):
            signals = page["signals"]
            page_rows.append([Path(result["source"]).name, page["page_number"], page["route"],
                              signals["extracted_characters"], signals["valid_character_ratio"],
                              signals["full_page_image_ratio"], "; ".join(page["warnings"]),
                              page["ocr_failed"]])
    summary_text = (f"{summary['files_processed']} processed, {summary['files_skipped']} skipped, "
                    f"{summary['files_failed']} failed; {summary['pages_routed_to_ocr']} pages routed to OCR; "
                    f"{summary['total_characters']} output characters. Provider: {summary['provider']}.")
    if summary.get("benchmark"):
        summary_text += f" Metrics history: {summary['benchmark']['history_path']}."
    if rules_report:
        from collections import Counter
        from corpus_pipeline.artifacts import write_json
        from corpus_pipeline.settings import load_json
        counts = Counter()
        for result in summary["results"]:
            pages = result.get("pages")
            if pages is None and result.get("report_path"):
                pages = load_json(Path(result["report_path"])).get("pages", [])
            for page in pages or []:
                counts.update(page.get("cleaning_hits", {}))
        report_path = config.output_dir / "rules-report.json"
        write_json(report_path, dict(counts))
        outputs.append(str(report_path))
    return status_rows, page_rows, "\n\n".join(original), "\n\n".join(cleaned), summary_text, outputs


def _run_stream(
    files: list[str] | None,
    folder: str,
    provider: str,
    key: str,
    base_url: str,
    model: str,
    file_concurrency: float | None = None,
    page_concurrency: float | None = None,
    ocr_concurrency: float | None = None,
    force: bool = False,
    test_connection: bool = False,
    rules_report: bool = False,
    *advanced_settings: Any,
    ocr_only: bool = False,
    force_ocr: bool = False,
) -> Iterator[tuple[Any, ...]]:
    """Stream live extraction events, then yield the final tables and outputs."""
    updates: queue.Queue[tuple[str, Any]] = queue.Queue()
    outcome: dict[str, Any] = {}

    def notify(message: str) -> None:
        updates.put(("log", message))

    def work() -> None:
        try:
            result = _run(
                files, folder, provider, key, base_url, model,
                file_concurrency, page_concurrency, ocr_concurrency, notify,
                force, test_connection, rules_report,
                *advanced_settings, ocr_only=ocr_only, force_ocr=force_ocr)
            outcome["result"] = result
            updates.put(("result", result))
        except BaseException as exc:  # Keep the generator alive to report the failure.
            outcome["error"] = str(exc) or exc.__class__.__name__
        finally:
            updates.put(("done", None))

    worker = threading.Thread(target=work, daemon=True, name="gui-extraction")
    worker.start()

    lines: list[str] = []
    last_message = "Starting extraction"
    last_update = 0.0
    result: tuple[Any, ...] | None = None
    while result is None:
        batch: list[tuple[str, Any]] = []
        try:
            batch.append(updates.get(timeout=0.25))
            while True:
                try:
                    batch.append(updates.get_nowait())
                except queue.Empty:
                    break
        except queue.Empty:
            pass

        got_message = False
        for kind, payload in batch:
            if kind == "log":
                lines.append(f"[{time.strftime('%H:%M:%S')}] {payload}")
                last_message = payload
                got_message = True
            elif kind == "result":
                result = payload
            elif kind == "done" and "result" not in outcome:
                outcome.setdefault("error", "worker stopped without a result")
        if len(lines) > LIVE_LOG_LINES:
            lines = lines[-LIVE_LOG_LINES:]

        now = time.monotonic()
        if result is None and (got_message or now - last_update >= 1.0):
            yield ([], [], "", "", f"Running — {last_message}", [], "\n".join(lines))
            last_update = now
        if result is None and not worker.is_alive():
            break

    if result is None:
        error = outcome.get("error", "unknown error")
        result = ([], [], "", "", f"Extraction failed: {error}", [])
    yield (*result, "\n".join(lines))


def _run_synthesis(
    files: Any,
    folder: str,
    overrides_path: str,
    max_samples: float | None,
    dry_run: bool,
    stage_output: str,
    provider: str,
    key: str,
    base_url: str,
    synthesis_model: str,
    screening_mode: str = "legal",
    topics_only: bool = False,
    topic_max_calls: float | None = None,
    *advanced_settings: Any,
    progress: Callable[[str], None] | None = None,
) -> tuple[Any, str, list[str]]:
    try:
        uploads = _collect_paths(files, "", {".txt", ".md"})
        paths = uploads or _collect_paths(None, folder, {".txt", ".md"})
        if not paths:
            return None, "Upload cleaned TXT/MD or select the Cleaning output folder.", []
        override = (overrides_path or "").strip() or None
        config = _runtime_config(
            provider, key, base_url, synthesis_model,
            synthesis_model=synthesis_model,
            stage_output=stage_output,
            manual_overrides=override or "",
        )
        config.synthesis_screening_mode = screening_mode
        _apply_stage_settings(config, "synthesis", advanced_settings)
        if topic_max_calls is not None:
            config.topic_max_calls = int(topic_max_calls)
        from corpus_pipeline.synthesis.runner import synthesize
        limit = int(max_samples) if max_samples not in (None, "") else None
        result = synthesize(paths, config, dry_run=bool(dry_run), max_samples=limit,
                            topics_only=bool(topics_only),
                            progress=progress)
        output = _stage_output_path(stage_output) / "synthesis"
        artifacts = sorted(str(path) for path in output.rglob("*") if path.is_file() and
                           "checkpoints" not in path.parts and "cache" not in path.parts)
        if dry_run:
            status = (f"Dry run: {result.get('selected_units', 0)} of "
                      f"{result.get('eligible_units', 0)} eligible units selected; no model calls.")
        elif topics_only:
            status = (f"Discovered {result.get('topic_groups', 0)} topic groups; "
                      f"{result.get('topic_model_calls', 0)} model calls; no QA generation.")
        else:
            status = (f"Generated {result.get('generated', 0)} QA records; "
                      f"{result.get('failed', 0)} failed.")
        if screening_mode == "automatic":
            status += f" Theme details and group members: {output / 'topics.json'}."
            if result.get("topic_pending_documents", 0) or result.get("topic_ungrouped_documents", 0):
                status += (f" {result.get('topic_pending_documents', 0)} themes pending; "
                           f"{result.get('topic_ungrouped_documents', 0)} documents not yet grouped. "
                           "See topic warnings (dry run, model error, or call budget).")
        return result, status, artifacts
    except STAGE_ERRORS as exc:
        return None, f"Synthesis failed: {exc}", []


def _read_stage_inputs(files: Any, input_path: str) -> list[Path]:
    # Explicit uploads win over the prefilled path so a file is never processed twice.
    paths = _collect_paths(files, "", {".jsonl"})
    path_text = (input_path or "").strip()
    if not paths and path_text:
        explicit = Path(path_text).expanduser()
        if not explicit.is_file():
            raise ValueError(f"Input file does not exist: {explicit}")
        if explicit.suffix.lower() != ".jsonl":
            raise ValueError("Governance and review consume JSONL files.")
        paths.append(explicit.resolve())
    return list(dict.fromkeys(paths))


def _topic_group_rows(stage_output: str, mode: str) -> list[list[Any]]:
    """Show discovered group membership without further model requests."""
    if mode != "automatic":
        return []
    from corpus_pipeline.settings import load_json
    try:
        result = load_json(_stage_output_path(stage_output) / "synthesis" / "topics.json")
        return [[group["topic"], len(group["members"]),
                 "\n".join(member["source_file"] for member in group["members"])]
                for group in result.get("groups", [])]
    except STAGE_ERRORS:
        return []


def _run_governance(
    files: Any,
    input_path: str,
    stage_output: str,
    *advanced_settings: Any,
) -> tuple[Any, str, list[str]]:
    try:
        paths = _read_stage_inputs(files, input_path)
        if not paths:
            return None, "Provide at least one QA JSONL file.", []
        from corpus_pipeline.artifacts import read_jsonl
        from corpus_pipeline.governance.runner import process_corpus
        records = [row for path in paths for row in read_jsonl(path)]
        config = PipelineConfig()
        config.stage_output_dir = _stage_output_path(stage_output)
        _apply_stage_settings(config, "governance", advanced_settings)
        result = process_corpus(records, config)
        output = config.stage_output_dir / "governance"
        status = (f"{len(records)} records: {result.get('pass', 0)} pass, "
                  f"{result.get('manual', 0)} manual, {result.get('intercept', 0)} intercept, "
                  f"{result.get('duplicates', 0)} duplicates.")
        return result, status, _stage_files(
            output, ("summary.json", "pass.jsonl", "manual.jsonl", "intercept.jsonl", "duplicates.jsonl"))
    except STAGE_ERRORS as exc:
        return None, f"Governance failed: {exc}", []


def _run_review(
    files: Any,
    input_path: str,
    llm_review: bool,
    stage_output: str,
    provider: str,
    key: str,
    base_url: str,
    synthesis_model: str,
    *advanced_settings: Any,
) -> tuple[Any, str, list[str]]:
    try:
        paths = _read_stage_inputs(files, input_path)
        if not paths:
            return None, "Provide at least one governed JSONL file.", []
        if llm_review and not (synthesis_model or "").strip():
            return None, "Set the text model in the generation settings before enabling LLM review.", []
        from corpus_pipeline.artifacts import read_jsonl
        from corpus_pipeline.review.runner import review_corpus
        records = [row for path in paths for row in read_jsonl(path)]
        config = _runtime_config(
            provider, key, base_url, synthesis_model,
            synthesis_model=synthesis_model,
            stage_output=stage_output,
        )
        config.review_llm_enabled = bool(llm_review)
        _apply_stage_settings(config, "review", advanced_settings)
        result = review_corpus(records, config)
        output = config.stage_output_dir / "review"
        mode = "model review/repair" if llm_review else "offline deterministic review"
        status = (f"{len(records)} records via {mode}: {result.get('accept', 0)} accepted, "
                  f"{result.get('reject', 0)} rejected, {result.get('manual', 0)} manual; "
                  f"{result.get('repair_attempts', 0)} repair attempts.")
        return result, status, _stage_files(
            output, ("summary.json", "accepted.jsonl", "rejected.jsonl", "manual.jsonl", "audit.jsonl"))
    except STAGE_ERRORS as exc:
        return None, f"Review failed: {exc}", []


def _run_metadata(files: Any, folder: str, dry_run: bool, use_model: bool,
                  max_calls: float, stage_output: str, provider: str, key: str,
                  base_url: str, metadata_model: str,
                  semantic_enabled: bool | None = None,
                  embedding_model: str | None = None,
                  *advanced_settings: Any,
                  chunker_on_legal: bool | None = None) -> tuple[Any, str, list, list, list[str]]:
    """Session settings stay in memory; metadata never rewrites earlier stages."""
    try:
        from corpus_pipeline.artifacts import read_jsonl
        from corpus_pipeline.metadata.runner import discover_metadata
        from corpus_pipeline.settings import load_json
        paths = _collect_paths(files, folder, {".txt", ".md"})
        if not paths:
            return None, "Upload cleaned TXT/MD or select a folder.", [], [], []
        config = _runtime_config(provider, key, base_url, "", stage_output=stage_output)
        config.metadata_model = (metadata_model or "").strip()
        config.metadata_llm_enabled = bool(use_model)
        config.metadata_max_calls = int(max_calls)
        if chunker_on_legal is not None:
            config.metadata_chunk_legal_documents = bool(chunker_on_legal)
        if isinstance(semantic_enabled, str):
            config.metadata_chunker = semantic_enabled
            config.metadata_semantic_enabled = config.metadata_chunker == "semantic"
            if len(advanced_settings) < 3:
                raise ValueError("Chunker-specific settings are incomplete.")
            config.metadata_neural_model = str(advanced_settings[0] or "").strip()
            config.metadata_neural_device = str(advanced_settings[1] or "").strip()
            config.metadata_neural_min_chars = int(advanced_settings[2])
            advanced_settings = advanced_settings[3:]
        elif semantic_enabled is not None:
            config.metadata_semantic_enabled = bool(semantic_enabled)
            config.metadata_chunker = "semantic" if semantic_enabled else "recursive"
        if embedding_model is not None or semantic_enabled is not None:
            config.metadata_embedding_model = (embedding_model or "").strip()
        config.metadata_skip_window = 0  # Fixed source-order invariant, not an editable toggle.
        try:
            _apply_stage_settings(config, "metadata", advanced_settings)
            config.validate_metadata()
        except (ValueError, TypeError):
            return None, "Invalid metadata settings: check sizes, thresholds, delimiter policy and request limits.", [], [], []
        result = discover_metadata(paths, config, dry_run=bool(dry_run))
        output = config.stage_output_dir / "metadata"
        registry = load_json(output / "field-registry.json")
        fields = [[row["canonical_label"], row["value_type"], row["scope"], row["occurrence_count"],
                   row["status"], row["min_confidence"], row["field_id"]] for row in registry.get("fields", [])]
        queue_path = output / "review-queue.jsonl"
        queue = read_jsonl(queue_path) if queue_path.is_file() else []
        reviews = [[row.get("source", ""), row.get("observation", {}).get("label", ""),
                    row.get("observation", {}).get("status", row.get("status")),
                    row.get("observation", {}).get("reason", row.get("reason", ""))] for row in queue]
        chunkers = result.get("chunkers", {})
        chonkie_chunks = sum(count for name, count in chunkers.items() if name.startswith("chonkie_"))
        fallback_chunks = sum(count for name, count in chunkers.items()
                              if not name.startswith("chonkie_"))
        if dry_run:
            status = "Dry run: no provider calls or chunking models initialized; boundaries are provisional."
        else:
            status = (f"Metadata: {result['processed']} documents; {result['model_calls']} model calls; "
                      f"{result['review_cases']} review cases. Chonkie: {chonkie_chunks} documents; "
                      f"other chunkers: {fallback_chunks}. Shadow mode: training text is unaffected.")
        names = (("plan.json", "dry-run-summary.json") if dry_run else (
            "documents.jsonl", "observations.jsonl", "field-registry.json", "registry-history.jsonl",
            "summary.json", "review-queue.jsonl", "plan.json"))
        return result, status, fields, reviews, _stage_files(output, names)
    except STAGE_ERRORS:
        return None, ("Metadata failed. Check the input files/output permissions; live extraction requires "
                      "an explicit metadata model and a valid provider key."), [], [], [],


def _run_metadata_evaluation(reference_file: Any, stage_output: str,
                             min_precision: float, min_recall: float,
                             min_examples: float) -> tuple[Any, str]:
    """Evaluate saved metadata against an annotated JSONL file."""
    try:
        reference = _single_path(reference_file)
        if not reference:
            return None, "Upload annotated reference JSONL first."
        config = PipelineConfig()
        config.stage_output_dir = _stage_output_path(stage_output)
        _apply_stage_settings(config, "evaluation", (min_precision, min_recall, min_examples))
        from corpus_pipeline.benchmark import evaluate_metadata
        result = evaluate_metadata(
            config.stage_output_dir / "metadata" / "documents.jsonl", Path(reference),
            config.stage_output_dir / "metadata" / "evaluation.json",
            min_precision=config.metadata_eval_min_precision, min_recall=config.metadata_eval_min_recall,
            min_examples=config.metadata_eval_min_examples)
        precision, recall = result.get("precision"), result.get("recall")
        display = lambda value: "unavailable" if value is None else f"{value:.3f}"
        return result, f"Evaluation complete: precision {display(precision)}, recall {display(recall)}."
    except STAGE_ERRORS as exc:
        return None, f"Metadata evaluation failed: {exc}"


def _run_llm_quality_evaluation(target: str, input_path: str, stage_output: str,
                                provider: str, key: str, base_url: str, model: str,
                                max_calls: float | None, repair_enabled: bool = False,
                                repair_max_calls: float | None = None,
                                chunk_chars: float | None = None,
                                chunk_tokens: float | None = None,
                                judge_mode: str = "heuristic") -> tuple[Any, str, list[str]]:
    """Run an opt-in bounded quality judge and keep its report outside production JSONL."""
    try:
        source = Path((input_path or "").strip()).expanduser()
        if not source.is_file():
            return None, f"Select an existing {target} JSONL file to evaluate.", []
        if max_calls in (None, "") or int(max_calls) != float(max_calls) or int(max_calls) < 0:
            return None, "Judge call budget must be a non-negative integer.", []
        if target == "chunks" and judge_mode not in {"heuristic", "llm"}:
            return None, "Chunk judge mode must be 'heuristic' or 'llm'.", []
        config = _runtime_config(provider, key, base_url, model, synthesis_model=model,
                                 stage_output=stage_output)
        config.chunk_judge_mode = judge_mode
        config.chunk_repair_enabled = bool(repair_enabled) if target == "chunks" else False
        if repair_max_calls not in (None, ""):
            if int(repair_max_calls) != float(repair_max_calls) or int(repair_max_calls) < 0:
                return None, "Repair call budget must be a non-negative integer.", []
            config.chunk_repair_max_calls = int(repair_max_calls)
        if chunk_chars not in (None, ""):
            config.metadata_chunk_chars = int(chunk_chars)
        if chunk_tokens not in (None, ""):
            config.metadata_chunk_tokens = int(chunk_tokens)
        if target == "chunks" and config.chunk_repair_enabled:
            config.validate_chunk_repair()
            if config.metadata_chunk_chars < 1 or config.metadata_chunk_tokens < 1:
                return None, "Chunk character and token limits must be positive integers.", []
        evaluators = {
            "chunks": "evaluate_chunk_quality",
            "metadata": "evaluate_metadata_quality",
            "qa": "evaluate_qa_quality",
            "review": "evaluate_review_quality",
        }
        if target not in evaluators:
            return None, "Unknown quality evaluation target.", []
        from corpus_pipeline import benchmark
        evaluator = getattr(benchmark, evaluators[target])
        output_root = config.stage_output_dir
        output = (output_root / "synthesis" / "chunking" / "evaluation.json" if target == "chunks"
                  else output_root / "evaluation" / f"{target}-quality.json")
        kwargs = {"config": config, "judge_model": model, "max_calls": int(max_calls)}
        if target == "chunks":
            repair_result = benchmark.evaluate_chunks(
                source, output.parent, config=config, judge_model=model, judge_max_calls=int(max_calls),
                repair_enabled=bool(repair_enabled), repair_max_calls=config.chunk_repair_max_calls,
                max_chunk_chars=config.metadata_chunk_chars, max_chunk_tokens=config.metadata_chunk_tokens,
                judge_mode=judge_mode)
            result = repair_result["evaluation"]
            referred_output = Path(repair_result["referred_chunks"])
            referral_summary = repair_result["referral_summary"]
            result["referred_chunks"] = referral_summary
            if repair_result["repair"]:
                result["repair"] = repair_result["repair"]
                artifacts = [str(output), str(referred_output),
                             repair_result["repair"]["outputs"]["chunks"],
                             repair_result["repair"]["outputs"]["report"],
                             repair_result["repair"]["outputs"]["evaluation"]]
            else:
                artifacts = [str(output), str(referred_output)]
        else:
            result = evaluator(source, output, **kwargs)
        status = (f"Evaluation complete ({'offline heuristic' if target == 'chunks' and judge_mode == 'heuristic' else 'LLM'} judge): "
                  f"{result.get('judged_records', result.get('judged_chunks', 0))} judged, "
                  f"{result.get('flagged_records', result.get('flagged_chunks', 0))} flagged, "
                  f"{result.get('judge_calls', 0)} judge calls. Scores are triage signals.")
        if target != "chunks":
            artifacts = [str(output)]
        if target == "chunks":
            status += (f" Derived chunks with referrals: {referral_summary['chunks_with_referrals']}; "
                       "source chunks JSONL remains unchanged.")
            if repair_result.get("repair_skipped"):
                status += " Boundary repair skipped: the offline judge does not produce boundary assessments."
            if repair_result["repair"]:
                repair = repair_result["repair"]
                status += (f" Repair accepted {repair['accepted_regions']} regions; "
                           f"{repair['unresolved_regions']} unresolved, "
                           f"{repair['additional_calls']} additional calls.")
        return result, status, artifacts
    except STAGE_ERRORS:
        return None, f"{target.title()} quality evaluation failed; check input paths, limits, provider and judge model. Provider error details are withheld.", []


def _load_benchmarks(
    benchmark_dir: str,
    reference_dir: str,
) -> tuple[list[list[Any]], str, str, Any, list[str]]:
    try:
        from corpus_pipeline.benchmark import load_comparison
        config = PipelineConfig(
            benchmark_dir=Path((benchmark_dir or "").strip() or BENCHMARK_DIR_DEFAULT),
            benchmark_reference_dir=Path((reference_dir or "").strip() or REFERENCE_DIR_DEFAULT),
        )
        comparison = load_comparison(config)
        rows = [[
            group["provider"],
            group["model"],
            group["documents"],
            group["documents_with_reference"],
            group["ocr_pages"],
            group["ocr_attempted"],
            group["ocr_failure_rate"],
            group["ocr_pages_per_minute"],
            group["mean_document_wall_s"],
            group["mean_valid_character_ratio"],
            group["mean_cer"],
            group["mean_cer_precision"],
            group["mean_cer_recall"],
            group["mean_cer_f1"],
            group["mean_wer"],
            group["mean_raw_cer"],
            group["mean_cer_improvement"],
        ] for group in comparison["groups"]]
        leader = comparison.get("lowest_mean_cer")
        if leader:
            leader_text = (
                f"**Lowest mean CER:** `{leader['provider']} / {leader['model']}` — "
                f"{leader['mean_cer']:.4f}"
            )
        else:
            leader_text = (
                "No reference-based CER yet. Add `data/reference/<source-stem>.txt` "
                "and rerun extraction with `--force`."
            )
        history = Path(comparison["history_path"])
        status = f"{comparison['documents']} saved document rows in {history}."
        if not rows:
            status += " No benchmark rows yet; run extraction first."
        downloads = [str(history)] if history.is_file() else []
        downloads += [str(config.benchmark_dir / name)
                      for name in ("comparison.json", "comparison.csv")
                      if (config.benchmark_dir / name).is_file()]
        return rows, status, leader_text, comparison, downloads
    except (OSError, ValueError) as exc:
        return [], f"Benchmark read failed: {exc}", "", None, []


def _run_ocr_stream(files, folder, provider, key, base_url, model, file_workers, page_workers,
                    ocr_workers, force, preflight, root, force_ocr, *settings):
    """Use the existing streaming worker while exporting raw extraction only."""
    force_ocr = bool(force_ocr)
    config = PipelineConfig()
    count = len(STAGE_SETTINGS["ocr"])
    try:
        _apply_stage_settings(config, "ocr", settings[:count])
        _apply_stage_settings(config, "benchmarks", settings[count:])
    except (ValueError, TypeError) as error:
        yield [], [], "", str(error), [], ""
        return
    config.output_dir = _stage_output_path(root) / "ocr"
    config.semantic_rules_enabled = False
    legacy = tuple(_setting_default(config, name, kind) for name, kind, _ in
                   STAGE_SETTINGS["extract"] + STAGE_SETTINGS["benchmarks"])
    for update in _run_stream(files, folder, provider, key, base_url, model, file_workers, page_workers,
                              ocr_workers, force, preflight, False, *legacy, ocr_only=True,
                              force_ocr=force_ocr):
        yield (*update[:3], *update[4:])


def _run_cleaning(files, folder, root, format_enabled, force, *settings,
                  progress: Callable[[str], None] | None = None):
    try:
        from corpus_pipeline.cleaning import clean_files
        config = PipelineConfig(stage_output_dir=_stage_output_path(root))
        _apply_stage_settings(config, "cleaning", settings)
        paths = _collect_paths(files, "", {".txt", ".md"}) or _collect_paths(None, folder, {".txt", ".md"})
        if not paths:
            return None, "Select OCR text files or an OCR folder.", "", "", []
        result = clean_files(paths, config, format_cleaning=bool(format_enabled), force=bool(force),
                             progress=progress)
        before, after, downloads = [], [], []
        for record in result.pop("results"):
            for key in ("output_path", "report_path"):
                if record.get(key):
                    downloads.append(record[key])
            if record.get("original_text") is not None:
                before.append(record["original_text"])
                after.append(record["cleaned_text"])
        downloads += _stage_files(config.stage_output_dir / "cleaning", ("summary.json", "rules-report.json"))
        return result, f"{result['files_processed']} cleaned, {result['files_skipped']} skipped, {result['files_failed']} failed.", "\n\n".join(before), "\n\n".join(after), downloads
    except STAGE_ERRORS:
        return None, "Cleaning failed; check the input, output folder and correction rules.", "", "", []


def _run_synthesis_agents(files, path, max_samples, dry_run, root, provider, key, base_url, model,
                          questions_only, *settings, progress: Callable[[str], None] | None = None):
    try:
        from corpus_pipeline.synthesis.runner import synthesize_chunks
        from corpus_pipeline.artifacts import read_jsonl
        config = _runtime_config(provider, key, base_url, model, synthesis_model=model, stage_output=root)
        _apply_stage_settings(config, "agents", settings)
        paths = _read_stage_inputs(files, path)
        if not paths:
            return None, "Select saved chunks JSONL from the chunking step.", []
        result = synthesize_chunks([row for source in paths for row in read_jsonl(source)], config,
                                   max_samples=int(max_samples), dry_run=bool(dry_run),
                                   questions_only=bool(questions_only),
                                   progress=progress)
        label = "questions" if questions_only else "QA records"
        status = (f"Dry run: {result['selected_units']} chunks selected; no model calls." if dry_run else
                  f"Generated {result['generated']} {label}; {result['failed']} failed.")
        output = config.stage_output_dir / "synthesis"
        artifacts = sorted(str(p) for p in output.rglob("*") if p.is_file() and
                           "checkpoints" not in p.parts and "cache" not in p.parts)
        return result, status, artifacts
    except STAGE_ERRORS:
        return None, "Synthesis failed; check chunks and settings. Live generation requires a text model and provider key.", []


def _run_synthesis_metadata(files, folder, dry_run, use_model, max_calls, root, provider, key,
                            base_url, model, semantic, embedding, chunk_legal=False, *settings):
    """Keep metadata and the chunks consumed by the agents inside Synthesis."""
    metadata_root = _stage_output_path(root) / "synthesis"
    result = _run_metadata(files, folder, dry_run, use_model, max_calls, str(metadata_root), provider,
                           key, base_url, model, semantic, embedding, *settings,
                           chunker_on_legal=bool(chunk_legal))
    if result[0] is not None and not dry_run:
        try:
            from corpus_pipeline.metadata.runner import export_synthesis_chunks
            paths = _collect_paths(files, "", {".txt", ".md"}) or _collect_paths(None, folder, {".txt", ".md"})
            chunks = export_synthesis_chunks(PipelineConfig(stage_output_dir=_stage_output_path(root)), paths,
                                               metadata_root=metadata_root)
            result[0]["synthesis_chunks"] = chunks
            outputs = [*result[4], chunks["output"], *chunks.get("outputs", {}).values()]
            return result[0], result[1] + f" {chunks['chunks']} chunks ready for the agents.", result[2], result[3], outputs
        except STAGE_ERRORS:
            return result[0], result[1] + " Chunk export failed; rerun before generating questions.", result[2], result[3], result[4]
    return result


def _run_corpus(files, input_path, root):
    try:
        from corpus_pipeline.artifacts import export_corpus, read_jsonl
        paths = _read_stage_inputs(files, input_path)
        if not paths:
            return None, "Select accepted review JSONL first.", []
        result = export_corpus([row for path in paths for row in read_jsonl(path)], _stage_output_path(root) / "corpus")
        return result, f"{result['exported']} accepted QA exported; {result['excluded']} excluded.", _stage_files(
            _stage_output_path(root) / "corpus", ("corpus.jsonl", "provenance.jsonl", "summary.json"))
    except STAGE_ERRORS:
        return None, "Corpus export failed; check the accepted review files and output folder.", []


def _run_chunk(files, folder, stage_output, provider, key, base_url, synthesis_model,
               semantic, contextualize):
    """Chunking tab: structure+semantic chunking of cleaned TXT/MD."""
    try:
        uploads = _collect_paths(files, "", {".txt", ".md"})
        paths = uploads or _collect_paths(None, folder, {".txt", ".md"})
        if not paths:
            return None, "Upload cleaned TXT/MD files or use the folder.", []
        config = _runtime_config(provider, key, base_url, synthesis_model,
                                 synthesis_model=synthesis_model, stage_output=stage_output)
        from corpus_pipeline.chunking.runner import chunk_paths
        result = chunk_paths(paths, config, semantic=bool(semantic),
                             contextualize=bool(contextualize))
        output = _stage_output_path(stage_output) / "chunking"
        status = (f"{result['documents']} documents -> {result['chunks']} chunks "
                  f"({result['tokens']} tokens); embedder: {result['embedder']}.")
        pass_summary = result.get("contextualization")
        if pass_summary:
            status += (f" Contextualized: {pass_summary['contextualized']} new, "
                       f"{pass_summary['cached']} cached, {pass_summary['failed']} failed.")
        return result, status, _stage_files(
            output, ("chunks.jsonl", "chunks.export.jsonl", "judge.jsonl",
                     "judge-summary.json", "chunking-summary.json",
                     *sorted(path.name for path in output.glob("*-chunks.jsonl"))))
    except STAGE_ERRORS as exc:
        return None, f"Chunking failed: {exc}", []


def _run_synthesis_chunking(files, folder, dry_run, max_calls, root, provider, key,
                            base_url, model, semantic, embedding, *settings):
    """Share the metadata preparer, with all metadata API calls explicitly disabled."""
    return _run_synthesis_metadata(files, folder, dry_run, False, max_calls, root, provider, key,
                                   base_url, model, semantic, embedding, *settings)


UPLOAD_DIR = Path(tempfile.gettempdir()) / "corpus-ui-uploads"


def _materialize_uploads(uploads: Any) -> list[str]:
    """Persist Streamlit uploads under a stable directory; plain paths pass through.

    A file is rewritten only when its name or size changed, so reruns never
    rewrite identical uploads and already-processed files stay resumable.
    """
    if not uploads:
        return []
    items = list(uploads) if isinstance(uploads, (list, tuple)) else [uploads]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for item in items:
        if isinstance(item, (str, Path)):
            paths.append(str(item))
            continue
        name = getattr(item, "name", None)
        data = item.getvalue() if hasattr(item, "getvalue") else None
        if not name or data is None:
            raise ValueError("Uploaded file could not be read; re-select it and try again.")
        target = UPLOAD_DIR / Path(name).name
        if not target.is_file() or target.stat().st_size != len(data):
            target.write_bytes(data)
        paths.append(str(target))
    return paths
