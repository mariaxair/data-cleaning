# Corpus Processing Pipeline

## Metadata discovery (opt-in, shadow mode)

Use **Préparer les contenus** in the GUI (chunking and metadata extraction are separate actions
there) or the legacy CLI commands below after extraction.
Legal syntax is recognized deterministically only to preserve document/article boundaries and
route downstream synthesis. Content metadata for all readable document types, including legal
identifiers and types, comes from open-ended, evidence-backed model observations when explicitly
enabled; there is no fixed per-domain metadata inventory. Fields accumulate in a versioned
registry, and ambiguous mappings remain in a review queue. Nothing changes existing training/OCR
exports by default.

```powershell
# Plan only: no provider calls, model initialization, or registry mutation.
.\.venv\Scripts\python.exe cli.py --metadata --dry-run --folder data/ocr-out
# Metadata/chunk processing without model extraction; discovered content metadata remains pending.
.\.venv\Scripts\python.exe cli.py --metadata --folder data/ocr-out
# Optional generic extraction: set METADATA_MODEL and the provider key in .env first.
.\.venv\Scripts\python.exe cli.py --metadata --metadata-llm --metadata-max-calls 100 --folder data/ocr-out
# Evaluate operator-authored annotations (format documented in docs/PIPELINE.md).
.\.venv\Scripts\python.exe cli.py --metadata-evaluate data/metadata-reference.jsonl
# Optional references only; QA generation does not depend on metadata.
.\.venv\Scripts\python.exe cli.py --synthesize --screening-mode automatic --with-metadata --folder data/ocr-out
```

CLI artifacts live under `data/training/metadata/` (GUI: `data/synthesis/metadata/`): `documents.jsonl`, `observations.jsonl`,
`field-registry.json`, append-only `registry-history.jsonl`, `review-queue.jsonl`, and
`summary.json`. Dry runs write only `plan.json`/`dry-run-summary.json`. Reruns reuse
validated request caches and count each content-identical document once per registry field.

Semantic chunking is optional: install `requirements-semantic.txt` only if needed.
Choose the strategy in the GUI's **Préparer les contenus** page, or set `METADATA_CHUNKER=recursive|semantic|neural`.
Every flow (stage 7, agent/metadata chunking, CLI, GUI) goes through one canonical chunking
service (`corpus_pipeline/chunking/service.py`): structure sections (headings, articles, page
markers) are detected as metadata and hard boundaries, Chonkie **1.7.0** `SemanticChunker`
proposes the boundaries per section, and a deterministic integrity fallback (`recursive` plan)
re-splits anything the chunker cannot reproduce exactly. The fallback is named in every artifact —
it is never presented as semantic quality. `METADATA_CHUNKER=neural` is a deprecated alias that
resolves to the integrity fallback; `NeuralChunker` is no longer constructed. Semantic mode
defaults to `Qwen/Qwen3-Embedding-8B` through sentence-transformers
(`METADATA_EMBEDDING_MODEL=local://Qwen/Qwen3-Embedding-8B`): MRL-truncated to 4096 dimensions and
renormalized, prefix-free (qwen3 style), CPU by default. Install `requirements-embedding.txt`
(sentence-transformers + torch); the first live run caches the weights under the Hugging Face hub
cache and never downloads during tests. Other `local://` model IDs, Chonkie-compatible embedding
IDs, and local paths remain selectable. Chonkie **1.7.0** and
`chonkie-core 0.10.2` are installed and import successfully in this Python 3.12.16 venv; its public
constructors were checked. If another environment cannot install the optional native core, keep the
deterministic fallback selected. The optional real Chonkie import/offset tests run when a compatible
installation exists; they skip if Chonkie is absent and fail if an installed package cannot import.
Offline fake adapters cover failure handling and exact reconstruction. No model weights are
downloaded by tests.
Real embeddings and Arabic/French boundary quality have **not** been benchmarked here.
The default integrity fallback preserves exact text and reports degraded mode explicitly.
Legal boundaries always take priority. Skip-window merging is rejected.

See [the metadata engineering guide](docs/PIPELINE.md#metadata-discovery-shadow-stage) and
[implementation status / remaining rollout work](docs/METADATA_DISCOVERY_PLAN.md#implementation-status).
For a user-facing walkthrough of the canonical chunking plan, its inputs and outputs, fallback
validation, and evaluated neighbor referrals, see
[the chunking section of docs/PIPELINE.md](docs/PIPELINE.md#structure-semantic-chunking-stage-7).

### Chunk quality evaluation

After creating chunks, run the chunk-quality benchmark from this directory. The default judge is
offline and needs no API key:

```powershell
.\.venv\Scripts\python.exe cli.py --chunk-evaluate data/synthesis/chunking/chunks.jsonl
```

The offline judge scores structural signals (reference-like openings, connector endings, table
fragments, headings, short/open chunks) and proposes adjacent referrals deterministically. It is
fast enough for a small VM, but it cannot assess factual quality or deep semantics. To use the
optional LLM judge instead, select `llm` and provide a text model:

```powershell
.\.venv\Scripts\python.exe cli.py --chunk-evaluate data/synthesis/chunking/chunks.jsonl `
  --chunk-judge-mode llm --chunk-judge-model YOUR_TEXT_MODEL --chunk-judge-max-calls 100
```

The LLM judge uses the configured OpenAI-compatible provider/key and scores coherence, completeness,
and whether each chunk can stand alone. The report is written to
`data/synthesis/chunking/evaluation.json`; low scores and deterministic size/source-offset problems
are flagged. Increase the call budget to cover more chunks, or set it to `0` for integrity/size
checks only. Scores are triage signals, not ground truth; the source file must still be available at
its saved provenance path for exact offset checks.

When evaluation is run in the GUI, it also creates and exposes `chunks-referred.jsonl`. The judge
may choose only the immediately previous or next chunk, and referrals are kept only for standalone
scores ≤ 4 (score 5 receives no referral). Each derived row preserves its original `text` and offsets and adds only
`referral_chunk_ids`; the raw `chunks.jsonl` is never modified. The referenced source text is not
duplicated: question/answer agents resolve those IDs against neighboring rows in the same JSONL
when the derived file is selected as input, while retaining the original chunk text in QA provenance.

### Optional semantic boundary repair

On **Qualité & paramètres avancés**, select judge mode `llm`, enable **Réparation optionnelle**,
and set the additional **Budget de réparation**. The displayed character/token limits also apply
to repair. Chonkie still performs the initial segmentation; the judge identifies defective boundaries
without assuming Markdown heading levels. A referral or a low score alone never triggers a repair.
The offline heuristic judge does not produce boundary assessments, so repair is skipped when it is
selected.

```powershell
.\.venv\Scripts\python.exe cli.py --chunk-evaluate data/synthesis/chunking/chunks.jsonl `
  --chunk-repair --chunk-judge-model YOUR_TEXT_MODEL `
  --chunk-judge-max-calls 100 --chunk-repair-max-calls 20 --stage-output data

# Entirely offline: integrity reports and unchanged fallback chunks, no model calls.
.\.venv\Scripts\python.exe cli.py --chunk-evaluate data/synthesis/chunking/chunks.jsonl `
  --chunk-repair --chunk-judge-max-calls 0 --chunk-repair-max-calls 0 --stage-output data
```

Environment defaults: `CHUNK_JUDGE_MODE=heuristic`, `CHUNK_REPAIR_ENABLED=false`,
`CHUNK_REPAIR_MAX_CALLS=20`. `--no-chunk-repair` overrides the environment; repair flags require
`--chunk-evaluate`.
The initial judge budget is separate from the shared proposal/rescoring budget. A region
reserves enough budget for its worst-case rescoring before any proposal; failures count,
validated cache hits do not. Provider retries remain governed by the existing client.

Files under `data/synthesis/chunking/`:

- `chunks.jsonl`: untouched original chunks.
- `evaluation.json`, `chunks-referred.jsonl`: original evaluation and original spans with references.
- `chunks-repaired.jsonl`: complete derived corpus, mixing accepted repairs and original fallbacks.
- `evaluation-repaired.json`, `repair-report.json`: score coverage, decisions, provenance and call counts.
- `repair-cache/`: validated initial-judge, proposal and rescoring responses for restart.

Choose **Chunks originaux**, **Chunks avec renvois**, or **Chunks réparés** explicitly in the
**Chunks fournis aux agents** selector. Evaluation never changes that selection automatically. Custom paths/uploads
remain available. Changed spans or referenced context invalidate incompatible generation checkpoints.

Repair selects source offsets only: it cannot rewrite text, delete footers, restore missing chart
values or fix OCR. Without an injected local tokenizer, UTF-8 byte length is a conservative token
upper bound and may reject otherwise usable repairs. Pages become explicitly unknown when no exact
page map exists. Large regions, ambiguous diagnoses, score regressions and insufficient budgets
retain originals. `repair-report.json` is the completion marker; ignore derived artifacts without it.
See [the engineering guide](docs/PIPELINE.md#semantic-chunk-boundary-repair) for checks and limits.

### Structure+semantic chunking (stage 7)

The chunking stage turns cleaned TXT/MD into retrieval-ready chunks with deterministic context
headers and exact source provenance. It shares the canonical chunking plan with the
agent/metadata preparation: structure sections (articles, headings, page markers, notes entries)
are hard boundaries that keep a section's text together, Chonkie `SemanticChunker` proposes the
boundaries inside each section (Arabic/French/English delimiters, abbreviation- and decimal-safe),
and the integrity fallback re-splits anything unrepresentable at safe sentence limits — the
planner used and the reason are recorded in every artifact, never silent. A cut never falls inside
a page-marker line. Within the semantic path, sentence candidates are embedded with
`Qwen/Qwen3-Embedding-8B` @ 4096 dims; the boundary threshold and similarity window come from
`METADATA_SEMANTIC_THRESHOLD` / `METADATA_SIMILARITY_WINDOW`. Every chunk keeps source file, source sha256, char offsets into the
cleaned text, pages, section path, language, boundary kind (`structure|semantic|degraded`), and a
degraded flag. Offsets address the **cleaned** text, not the original PDF.

```powershell
# Chunk, contextualize, judge, and export in one pass:
.\.venv\Scripts\python.exe cli.py --chunk --folder data/corpus --stage-output data
# Judge existing chunk files separately, then export the Qdrant contract:
.\.venv\Scripts\python.exe cli.py --judge-chunks data/chunking/chunks.jsonl --stage-output data
.\.venv\Scripts\python.exe cli.py --export-chunks data/chunking/chunks.jsonl --stage-output data
# Offline: no embedder, no model calls:
.\.venv\Scripts\python.exe cli.py --chunk --folder data/corpus --no-semantic --no-contextualize --stage-output data
```

`--contextualize`/`--no-contextualize` and `--semantic`/`--no-semantic` are tri-state: absent means
"follow the config" (`CHUNK_CONTEXTUALIZE`, `CHUNK_SEMANTIC`). Contextualization rewrites each chunk
with the text model using a deterministic header (title, section path, pages, language, date) plus
at most one preceding-chunk summary line; it resolves anaphora, materializes elided subjects, never
translates, and ends with one scope line (`Portée :`/`Scope:`/`النطاق:`). Results are cached by
content hash + model + prompt version in the SQLite text cache; failures carry a redacted reason and
never kill the run. The judge scores a stratified held-out sample (language × boundary kind) on a
0-5 standalone rubric — raw AND contextual — and reports per-language means and deltas.

Files under `data/chunking/` (or the chosen stage output):

- `chunks.jsonl`: rich records (raw text, contextual text, scope note, header, provenance, boundary,
  segmentation method and reason, embedder description).
- `chunks.export.jsonl`: the Qdrant payload contract (contextual text when present, offsets,
  `primary_category`, pages, provenance).
- `judge.jsonl` / `judge-summary.json`: per-chunk verdicts; overall and per-language raw vs
  contextual means and deltas.
- `chunking-summary.json`: documents, chunks, tokens, embedder description, per-document
  segmentation/semantic diagnostics, and the contextualization pass summary.

The VDB collection embedding of the final text is a downstream concern (ChatBot side); this repo
records model revision, dimension, normalization, and prompt policy in the artifacts so the cutover
contract is explicit. No code here touches the VDB.

## Automatic themes across all domains

Theme discovery (**Découverte de thèmes (optionnelle)** on **Préparer les contenus**) now defaults
to **Thèmes automatiques · tous domaines**. The configured text model
discovers each document's theme and a short thematic summary, then groups documents by meaning.
You do not supply a list of themes, keyword rules, or a manual override for every file.
The legal screening mode remains available for compatibility.

1. Select a folder of cleaned TXT/MD documents in **Préparer les contenus** and the text model/provider.
2. To inspect themes before creating QA, open **Découverte de thèmes (optionnelle)** and click
   **Découvrir les thèmes**.
3. Turn **Dry-run (aucun appel modèle)** off to permit model discovery. Dry run uses cached themes if available;
   otherwise it shows pending themes and plans generic passages without any model calls.
4. Set **Appels thèmes maximum** to your intended budget.
   This limit is separate from **Échantillon maximum**, which caps QA generation only.
5. Run the stage. The theme table displays the groups and member files; topics.json contains
   per-document themes, confidence, warnings, and group membership. No original files are moved.

The shipped 100-call discovery cap is intentionally small. For 4,000 documents, discovery needs
roughly one call per uncached document plus semantic comparison calls and possible retries.
Raise the limit deliberately or rerun incrementally: validated descriptions and comparisons are
cached by content/model/prompt and reused even after an upload is renamed.
Only provider calls initiated by the operator are made; no weights or heavy packages are downloaded.

    .\.venv\Scripts\python.exe cli.py --discover-topics --dry-run --folder data/out
    .\.venv\Scripts\python.exe cli.py --discover-topics --topic-max-calls 100 --folder data/out
    .\.venv\Scripts\python.exe cli.py --synthesize --screening-mode automatic --max-samples 10 --folder data/out

General documents use bounded passages and subject-appropriate QA prompts, rather than being forced
into legal article groups and consultation questions. Recognized laws/rulings can retain their
specialized segmentation. Unknown or failed topic assignments are reported explicitly and do not
make usable general text ineligible. Partial extraction/corrupt-text safeguards still apply.

See [the multidomain engineering notes](docs/PIPELINE.md#automatic-theme-discovery-and-multidomain-synthesis)
for costs, cache behavior, new settings, and limitations of model-based grouping.

This project extracts and cleans PDF, TXT, Markdown, and DOCX files for downstream model training. PDF routing is page by page: good text layers are kept, low text or image dominated pages go to OCR, and corrupted text layers are marked SUSPECT and sent to OCR. OCR results are cached by rendered page hash, provider, model, and endpoint. File completion records make successful runs resumable.

Files and pages are processed concurrently. A batch runs up to `FILE_CONCURRENCY` files at once, each file OCRs up to `PAGE_CONCURRENCY` pages at once, and `OCR_CONCURRENCY` caps simultaneous provider calls across the whole run. Defaults are 4/4/4; lower them if the provider rate-limits the account, or raise them for more throughput. Setting a limit to `0` removes that cap: `PAGE_CONCURRENCY=0` submits every scanned page of a document at once, and `OCR_CONCURRENCY=0` removes the batch-wide provider cap, so it must also be `0` if all pages should run together. `FILE_CONCURRENCY=0` starts every document immediately. These are exposed in the GUI on the **Importer / OCR** page (**Documents à la fois**, **Pages par document**, **Appels OCR au total**). Unlimited bursts can exhaust memory or trigger provider throttling; raise limits gradually. Page order in the output is always the original PDF order, and a failed page never aborts the rest of the document.

The GUI uses Streamlit because it provides a compact local interface for masked settings, file uploads, progress, tables, previews, and downloads without a separate frontend build. Launch it with `streamlit run app.py`.

## Setup

Python 3.10 or newer is required. On Windows, use the working Python executable on PATH (this avoids stale registrations in the py launcher):

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python --version
    python -m pip install -r requirements.txt

Copy `.env.example` to `.env`. The pipeline is local-first: one `ProviderProfile` per transport, and
the pipeline reads only the variable belonging to the selected provider:

| Provider id | GUI label | Key variable | Default base URL | Default model |
| --- | --- | --- | --- | --- |
| `basalt` | Basalt (local, default) | `BASALT_API_KEY` | `http://127.0.0.1:8080/v1` | `qwen4` |
| `openai_compatible` | Other OpenAI-compatible | `OCR_API_KEY` | required | required |

A loopback endpoint (`localhost`, `127.0.0.1`, `::1`, `0.0.0.0`) may be keyless: the key chain
substitutes a placeholder so the OpenAI-compatible client never rejects an empty key. A keyless
placeholder is never fabricated for a remote base URL — there, the provider key variable is
required.

`.env` is git-ignored. The shell environment takes priority over `.env`, and a non-empty key typed in the GUI takes priority for that session only. No key is ever written to logs or reports.

## Run

    python cli.py .\data\raw\law.pdf .\data\raw\memo.docx
    python cli.py
    python cli.py --folder .\incoming
    python cli.py --force .\data\raw\law.pdf
    python cli.py --test-connection
    python cli.py --no-benchmark .\data\raw\law.pdf
    python cli.py --reference-dir data/reference .\data\raw\law.pdf
    python cli.py --compare-benchmarks
    python -m streamlit run app.py

The GUI listens on the local Streamlit address printed at startup. Selecting a provider automatically loads that provider's base URL, model, and API key (from `.env`), so switching providers only requires choosing it from the dropdown. Typed values override `.env` for the current session only. The GUI has one page per pipeline stage (all new GUI outputs default under `data/`):

| Page | Purpose |
| --- | --- |
| **Vue d'ensemble** | Artifact-based state under the output root, suggested next step, resume/restart. An empty folder is never presented as complete. |
| **Importer / OCR** | Per-page routing, extraction/OCR, raw text and page reports in `data/ocr/`. Provider settings, uploads or a folder, optional connection test, progress, and downloads. Benchmarks are a collapsed panel here. |
| **Nettoyer** | Independent format-cleaning and deterministic-correction switches; before/after previews, TXT and rule counters in `data/cleaning/`. |
| **Préparer les contenus** | Chunking → metadata extraction → question agent → answer agent as distinct actions, plus optional theme discovery. One chunking strategy drives both the agent chunks and the stage-7 continuation (headers, contextualization, judge, Qdrant export). Optional Chonkie/embedding controls are here. |
| **Contrôler** | Governance and review: screen/deduplicate `data/synthesis/qa.jsonl` (`data/governance/`), then score/repair governed QA (`data/review/`), with decisions and categories explained in the summaries. |
| **Exporter** | Export accepted QA to `data/corpus/corpus.jsonl`, with separate provenance and summary. |
| **Qualité & paramètres avancés** | Chunk/metadata/QA/review quality evaluations, annotated metadata evaluation, OCR benchmarks, and technical settings behind expanders. |

Synthesis writes `data/synthesis/chunking/chunks.jsonl`, `metadata/`,
`questions/questions.jsonl`, `answers/answers.jsonl`, and `qa.jsonl`. Chunk exports carry source text,
language, source identity, and provenance; open-ended, evidence-backed discoveries are stored in
the `metadata` array rather than forced into legal-only columns. Legal structure is used to preserve
boundaries and route synthesis, not to fabricate `law_number` or `law_type` metadata. Questions add
`uuid`, `instruction`, `prompt_Q`; answers add `output`, `prompt_A`. Technical provenance and quality flags are additive. Review retains its structured dimension scores instead of copying
the example's misspelled `socre` free-text field. The training export contains only
`instruction`, `input` (empty), and `output`; source text/prompts remain in the earlier audit artifacts.

### Automated quality judging

The benchmark module can run deterministic chunk/source-integrity checks and use the configured
OpenAI-compatible text-generation provider as an opt-in LLM judge. Metadata judging checks cited
evidence against source text; QA judging considers the question/answer and source passage; review
judging independently assesses the saved review decision and scores. Reports are separate from
production JSONL and all judge calls are bounded (default 100 records per run; set the budget to 0
for deterministic checks only). LLM scores are triage signals, not ground truth.

```powershell
# Chunk coherence plus source/offset integrity; uses SYNTHESIS_MODEL unless overridden.
.\.venv\Scripts\python.exe cli.py --chunk-evaluate data/synthesis/chunking/chunks.jsonl
# Evaluate one other saved artifact at a time. Reports go under <stage-output>/evaluation/.
.\.venv\Scripts\python.exe cli.py --metadata-quality-evaluate data/training/metadata/documents.jsonl
.\.venv\Scripts\python.exe cli.py --qa-quality-evaluate data/training/synthesis/qa.jsonl
.\.venv\Scripts\python.exe cli.py --review-quality-evaluate data/training/review/audit.jsonl
# Deterministic evidence/source checks without model calls.
.\.venv\Scripts\python.exe cli.py --qa-quality-evaluate data/training/synthesis/qa.jsonl --quality-judge-max-calls 0
```

Run `.\.venv\Scripts\python.exe -m streamlit run app.py`, then follow the pages in order. On
**Préparer les contenus**, **Créer / rafraîchir les chunks** makes no metadata API calls. Use
**Extraire les métadonnées et rafraîchir les chunks** with
**Extraction LLM** enabled for generic extraction. Then choose a text
model/key, run **Générer les questions**, and **Générer les réponses**.
The answer button reuses question checkpoints; it also generates the existing public explanation.
Dry runs create plans only, not usable new chunks/QA. Generic metadata and dialect checks remain
explicitly degraded/pending when no model is enabled. Offline Review can route records to manual;
Corpus never promotes them automatically.

The OCR page keeps uploads/folder selection, per-file and per-page reports, raw text previews, and
TXT/JSON downloads. Operational settings can be changed directly in the GUI: no PowerShell
environment commands or configuration-file edits are needed. Advanced controls stay collapsed.
Edits override only the current session and are never written to `.env` or `config.py`.

- **Metadata / chunking (Préparer les contenus):** select the integrity fallback (deterministic
  recursive), Chonkie SemanticChunker, or the deprecated NeuralChunker alias (resolves to the
  integrity fallback). Semantic mode defaults to the local `local://Qwen/Qwen3-Embedding-8B` embedder
  (sentence-transformers, MRL 4096) and exposes boundary parameters.
  The first live semantic run loads the local embedder. The stage-7 continuation
  (**Découper, contextualiser et exporter**) reuses the same files and strategy and adds headers,
  provenance, contextualization and the Qdrant export. Metadata API extraction has its own checkbox (**Extraction LLM**) and
  model field.
- **OCR (Importer / OCR):** page markers/template, languages (including custom hints), routing
  thresholds, DPI, concurrency, retries, benchmark options, force reprocessing, optional OCR connection
  test are available. **Nettoyer** contains the independent format and semantic switches,
  correction tables and aggregated rule-counter downloads.
- **Synthesis (Préparer les contenus):** screening mode, discovery-only, dry run, budgets, generation limits, segmentation,
  screening/override files and metadata provenance references are available. Overrides default to
  empty, so a missing optional example file cannot block a run.
- **Governance/review (Contrôler):** shared language/dialect controls select lexicon or local MARBERT and their
  paths/thresholds. Review adds a model toggle, repair limit and response token limit.
- **Metadata evaluation (Qualité & paramètres avancés):** upload annotations and set precision/recall/example thresholds in its
  own panel. Benchmark comparison uses the shared history/reference folders.

The GUI output root defaults to `data` and is selected once in the sidebar (**Racine de sortie**); changing it updates
the suggested inputs for Cleaning, preparation, Governance, Review, Corpus and the evaluation paths. Existing files are
not moved. Legacy CLI commands/default paths and `process_file`'s combined extraction/cleaning
behavior remain compatible. Benchmark folders, dialect settings, and text-provider
timeouts/retries also have one shared control group rather than copies in every page. OCR retains
its own transport settings. Text-provider/key/URL settings apply to preparation, metadata and review;
the synthesis/review model and metadata model remain explicit separate choices. Emptying a model or
override field really overrides its environment default. Explicit synthesis/governance/review uploads
take precedence over prefilled input paths.

Stage **Run** buttons replace the CLI stage-selection flags (`SYNTHESIS_ENABLED`, `METADATA_ENABLED`,
`CORPUS_PROCESSING_ENABLED`, `REVIEW_ENABLED`); they need no extra checkboxes. Noncontiguous merging
(`METADATA_SKIP_WINDOW`) stays fixed at zero to preserve source order, rather than offering an invalid
setting. CLI output paths become GUI downloads; no duplicate filename options are required. All other
runtime `PipelineConfig` fields have a control or direct file/model/provider selector.

## OCR providers

`config.py` holds one `ProviderProfile` per provider: its label, key variable, default base URL, default model, and notes. `PipelineConfig.__post_init__` fills an empty base URL or model from the active profile, so switching provider is just:

    OCR_PROVIDER = "basalt"   # default; or "openai_compatible" for any local server

No pipeline code changes are involved. A base URL entered without a path (for example `http://127.0.0.1:8080`) is normalized to `/v1/chat/completions` by the OpenAI-compatible adapter. Loopback hosts accept an empty key (a placeholder is substituted for the client); remote hosts require the provider's key variable.

`--test-connection` sends a small text-bearing PNG (not a 1x1 image) because some gateways reject degenerate images. Authentication failures name the expected environment variable, and provider error messages are redacted before they reach logs or the GUI.

To add a provider:

1. Add a `ProviderProfile` entry to `PROVIDER_PROFILES` in `config.py` (id, label, key variable, defaults).
2. Add an adapter module under `corpus_pipeline/ocr/` implementing `OCRAdapter.ocr_page(image: bytes, language: list[str]) -> OCRResult`.
3. Register the adapter class in `corpus_pipeline/ocr/registry.py`.

An OpenAI-compatible service usually needs only steps 1 and 3, reusing `OpenAICompatibleAdapter`. Never log request objects or credentials.

## Outputs and tests

Each input produces a UTF-8 TXT file and a JSON route report under OUTPUT_DIR; summary.json reports batch totals. Page reports include route, extracted character count, valid-character ratio, estimated image coverage, warnings, cleaning counters, OCR failure status, and OCR latency/cache/confidence fields. OCR failures are recorded per page and do not abort the rest of the PDF. Failed or partial files are retried on the next run; successful page OCR is reused from the cache.

    pytest

## Benchmarking

Benchmarking is on by default. Each processed document writes `<stem>.metrics.json` next to its TXT
and report. It records reference-free quality proxies, OCR operations (pages routed/succeeded/failed,
cache hits, latency percentiles, pages per minute, provider confidence), cleaning before/after sizes
and per-rule hit counts, and a snapshot of the latest optional-stage summaries. These proxies flag
suspicious output; they are not accuracy measurements.

For real accuracy, add a corrected transcription at `data/reference/<source-stem>.txt`, or use
`--reference-dir`. The record then includes character CER, word WER, precision, recall, F1, raw OCR
accuracy, per-page CER when both texts keep `--- Page N ---` markers, and a raw-vs-cleaned CER delta
so you can see whether cleaning helped. A `<stem>.ref.txt` beside the source is also accepted.
Missing references are not an error. To benchmark documents processed before this feature existed,
rerun them with `--force`; cached OCR pages are reused, so no provider calls repeat.

Every completed batch appends one row per document to `data/benchmarks/history.jsonl` and rebuilds
`comparison.json`/`comparison.csv`, grouped by provider and model. Compare models over time with:

    python cli.py --compare-benchmarks --benchmark-report data/benchmarks/report.json

Provider and model are part of the OCR cache identity, so switching either forces fresh OCR. Keep
DPI, languages, concurrency, and cleaning settings fixed when comparing. Comparisons are capped at
`BENCHMARK_MAX_EVAL_CHARS` (100,000 by default) and set `truncated=true` when a document exceeds it.
See [docs/PIPELINE.md](docs/PIPELINE.md#7-benchmarking-ocr-and-pipeline-stages) for definitions,
normalisation, and the full schema.

## Scope and limitations

Stages 2.2–5 are now opt-in. Existing extraction invocations, concurrency, lam-alef repair, TXT bytes, and report fields retain their defaults. Stages 3–5 and benchmarking are available in the Streamlit interface, and the same stages remain available from the CLI for automation. See [docs/PIPELINE.md](docs/PIPELINE.md) for the engineering walkthrough, configuration reference, nine Mermaid diagrams with ASCII fallbacks, and implemented/degraded/specification-only matrix.

ftfy repairs common mojibake in extracted Unicode text, but it does not reconstruct arbitrary Arabic glyph mappings from embedded PDF font programs. Pages that fail the configured text-quality checks are sent to OCR. OCR uses the configured vision provider; the local PaddleOCR engine described in the separate README is not included.

Text-layer extraction repairs one specific PDF quirk: PyMuPDF reverses each Arabic span, so a lam-alef ligature glyph that expands to its two letters in logical order ends up swapped ("أولا" is read as "أوال", "الإدماج" as "اإلدماج"). The extractor uses MuPDF's glyph trace to identify exactly those synthesised ligature halves and swaps only them back; ordinary "ال" sequences are left untouched.

Semantic rules repair article-digit confusions and apply explicit reviewed glyph, date, footer, and word mappings. The shipped domain mappings and screening/dialect lexicons are empty; missing files are no-ops. No legal corrections or classifier quality are invented.

## Optional training stages

Run from the repository root, using the venv. Every optional stage is disabled in config by default; a CLI flag selects it for that invocation, and the equivalent GUI page runs it interactively. Multiple stage selectors in one CLI invocation are rejected. In the GUI, stages run one at a time from their own page.

    .\.venv\Scripts\python.exe cli.py --clean --rules-report data/rules-hits.json data/in/law.pdf
    .\.venv\Scripts\python.exe cli.py --synthesize --dry-run --max-samples 10 --manual-overrides data/overrides.json data/out/law-HASH.txt
    .\.venv\Scripts\python.exe cli.py --synthesize --max-samples 10 --manual-overrides data/overrides.json data/out/law-HASH.txt
    .\.venv\Scripts\python.exe cli.py --process-corpus data/training/synthesis/qa.jsonl
    .\.venv\Scripts\python.exe cli.py --review data/training/governance/pass.jsonl
    .\.venv\Scripts\python.exe cli.py --review --llm-review data/training/governance/pass.jsonl

Live synthesis and LLM review require an explicitly configured SYNTHESIS_MODEL and the selected provider's environment key; the built-in text client supports OpenAI-compatible providers. Dry runs and default governance/review make no provider calls. An example manual override is provided under synthesis/data/overrides.example.json.

Synthesis writes candidates, source evidence, provenance, checkpoints, and failures. Governance writes pass/manual/intercept/duplicate JSONL. Review writes accepted/rejected/manual JSONL, a full audit artifact, and summary counts. Skipped semantic checks and unvalidated dialect classifiers route to manual review, never automatic acceptance.

No model weights or heavy ML packages are installed. MARBERT uses a local fine-tuned classification checkpoint with explicit labels, loaded only when selected. It falls back to lexicon/manual mode if unavailable. Configure validated thresholds only after the specification's annotation acceptance gates.

The specification requests hidden native chain of thought; this implementation stores a public explanatory rationale and sets native_chain_of_thought to null. Semantic grounding and personal names still need model/human review. The specification names eight review dimensions but lists nine; all nine listed dimensions are implemented.

Run the complete offline demonstration (synthetic text and fake scores, not training data), or the tests:

    .\.venv\Scripts\python.exe -m examples.offline_workflow
    .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp data/pytest-run
