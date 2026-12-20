# APS JSONL metadata pilot

The pilot reads a JSONL file with one article object per line. It preserves the
entire original article object in each candidate and never edits the input.
Existing fields such as `uuid`, `title`, `lang`, `source_url`, `published`, and
`category` are passed to the model as existing metadata, then retained as source
data rather than regenerated.

## Plan a sample

The default sample is 100 articles, selected reproducibly with seed 0. Sampling
reserves language coverage where the requested sample is large enough, then
spreads articles across language/category groups. The command scans the JSONL to
build the sample plan but makes no model calls in dry-run mode.

```powershell
.\.venv\Scripts\python.exe cli.py --metadata-aps-jsonl path\to\aps.jsonl `
  --metadata-sample-size 100 --metadata-seed 0 --dry-run --stage-output data\aps-pilot
```

Inspect `data/aps-pilot/metadata/aps-pilot/plan.json` and
`input-errors.jsonl` before live extraction.

## Extract pilot candidates

Set `METADATA_MODEL` and the selected provider's text API key in the existing
configuration. Then explicitly enable model calls:

```powershell
.\.venv\Scripts\python.exe cli.py --metadata-aps-jsonl path\to\aps.jsonl `
  --metadata-sample-size 100 --metadata-llm --metadata-max-calls 100 `
  --stage-output data\aps-pilot
```

For a slow endpoint, `--metadata-timeout 180` changes the HTTP request timeout
for this APS invocation only. Existing per-request retries still apply; it cannot
fix an unreachable service. The summary records the timeout and HTTP attempt cap.

The model proposes open labels so the pilot can reveal candidate concepts.
Every observation must include an exact quote, which is checked by the existing
metadata validator. A quoted value is evidence that the words appear in the
article; it does not prove that the field interpretation is correct. Therefore,
all observations remain candidates requiring review, and the pilot does not
promote fields into the shared registry.

Outputs are under `data/aps-pilot/metadata/aps-pilot/`:

- `plan.json`: input hash, selected line numbers, sample size, language/category distribution, and settings.
- `input-errors.jsonl`: malformed lines and records without text, without raw content.
- `candidates.jsonl`: original sampled article plus evidence-backed metadata candidates.
- `failed.jsonl`: model, validation, credential, or call-budget failures.
- `summary.json`: processing counts and whether the source stayed unchanged.
- `qa_inputs.jsonl`: sources prepared for later QA generation, with exact text,
  original metadata, checked explicit observations, separate inferred labels and provenance.
- `qa_excluded.jsonl`: articles excluded from the QA export, with reasons
  (`no_usable_metadata` when no observation survived the evidence checks).
- `articles_with_metadata.jsonl`: the clean deliverable. One article per line:
  id, title, language, category, published, source_url, the text (LF line endings,
  no trailing spaces, at most one blank line) and `metadata.facts` /
  `metadata.classifications` grouped by label, each value with its role and the
  quote that supports it. No audit fields. Same articles as `qa_inputs.jsonl`.
- `articles_with_metadata.md`: the same content as a readable review document.
- `qa_export_summary.json`: export counts, languages and observation counts.
- `responses/`: per-attempt decoded model responses and validation outcomes, with
  credential redaction. Invalid original citations remain available here.
- `cache/`: original decoded responses without rejected observations, keyed by
  prompt/validation versions, model, and provider settings. Cached responses are
  revalidated. Inferred observations remain uncertain even when cached.

## Run with Qwen on Ollama (remote VM)

`run_aps_pilot.py` takes `--provider ollama`. It calls Ollama's native
`/api/chat` (default `http://localhost:11434`, no API key) with `stream=false`,
`think=false`, `temperature=0`, `num_ctx` from `OLLAMA_NUM_CTX` (default 16384;
Ollama's own default truncates long prompts silently) and `format` set to the APS
response JSON schema, so Ollama enforces the `{"quote": ...}` evidence shape while
decoding. A reply cut off at `num_predict` (`done_reason=length`) fails with an
explicit message; raise `--max-tokens`. Each response audit records `elapsed_s`
and Ollama's `provider_stats` (durations, token counts, tokens/s); `summary.json`
has `elapsed_s`, `model_seconds` and `mean_seconds_per_model_call`.
Only `requests` and `python-dotenv` are needed (Python 3.10+).

The source defaults to `data/aps-articles.jsonl`, the full APS export (44,396
lines, sha256 `cf76cab6...`, the same file as the GPT runs). Set `APS_SOURCE` or
pass a path to use another file. The GPT baseline articles are lines
11571 23335 31472 35508 39255.

```bash
ollama list                                   # exact model tag
python3 run_aps_pilot.py --provider ollama --model <tag> \
  --sample-size 5 --dry-run --stage-output data/aps-qwen
python3 run_aps_pilot.py --provider ollama --model <tag> --sample-size 5 \
  --lines 11571 23335 31472 35508 39255 --max-calls 10 --timeout 900 \
  --stage-output data/aps-qwen-5
```

Changing model or endpoint creates new cache entries; GPT answers are never
reused for Qwen.

## Quote validation and interpretation

The APS prompt requests exact unique quotes without offsets. Python searches the
original decoded text to calculate offsets. Any model-supplied offsets are ignored
by this pilot; text spelling and line endings are preserved. An absent or repeated
quote is rejected instead of guessing its position. Use longer quotes to resolve
repeated names or places.

Explicit values must appear verbatim in their evidence. Each person or entity is
extracted separately. Themes and classifications are marked `inferred`; their
labels may differ from the source wording, but exact supporting quotes are still
required. Their meaning is not automatically validated.

Each candidate preserves `raw_response` as well as the validated observations.
An article can have status `all_observations_rejected`, `partially_rejected`,
`no_observations`, or `needs_review`. All remain pilot artifacts. The summary
separately counts observations with verified evidence, uncertain observations,
rejected observations, and articles with no usable observations. Verified evidence
does not mean human-approved metadata; `human_validated_observations` is zero.

The v2 prompt/cache identity intentionally bypasses v1 cache entries, which lost
invalid original evidence. Existing results are not rewritten automatically.
Use a new stage-output folder to retain old results for comparison. Sampling now
sorts language/category strata before drawing articles, making the same seed
stable across Python processes when the input is identical. Because v1 sampling
was not stable across processes, a v2 sample can differ from a previous v1 sample.

Candidates are an analysis artifact, not approved metadata. Review and consolidate
multilingual labels before defining a reusable field vocabulary. The future
chunked corpus can reuse the evidence validation and candidate envelope, but it
needs its own sample and field review; APS fields are not assumed to exist there.

## Prepare ten articles for QA generation

The APS stage exports `qa_inputs.jsonl` automatically after metadata extraction.
It does not generate questions or answers. Run the following yourself from the
repository root; the example uses a new output folder to preserve earlier runs:

```powershell
.\.venv\Scripts\python.exe cli.py `
  --metadata-aps-jsonl "C:\Users\maria.aireche\Downloads\articles (1).jsonl" `
  --metadata-sample-size 10 `
  --metadata-seed 0 `
  --metadata-model "gpt-6.1-terra" `
  --metadata-llm `
  --metadata-max-calls 20 `
  --metadata-timeout 180 `
  --metadata-reuse-candidates data\aps-gpt61-terra-v2\metadata\aps-pilot\candidates.jsonl `
  --stage-output data\aps-qa10-export
```

Matching previous responses are reused only when the source record, model,
provider, prompt/validation versions and cache identity match. Evidence is checked
again. Previous rejected observations stay rejected and are excluded from the QA
metadata. A sample of ten may not include every article in a previous sample of
five. To choose the exact records, pass `--metadata-lines` with their positive
JSONL line numbers and keep `--metadata-sample-size` at least that large.

The main export is
`data/aps-qa10-export/metadata/aps-pilot/qa_inputs.jsonl`. Each line contains:

- `id`, `text`, `language`: identity, unchanged reference text and declared language.
- `source_metadata`: all original fields except the text, without model rewriting.
- `metadata.explicit`: observations that passed automatic evidence checks.
- `metadata.inferred_classifications`: supported inferred classifications, kept separate.
- `provenance`: original JSONL path/line, source and text hashes, URL and extraction settings.
- `quality`: automatic checks only; completeness and human approval are not asserted.
- `generation_policy`: later QA generation must ground answers in `text`; metadata
  classifications and publication metadata must not introduce unsupported facts.

An article is not blocked solely because some metadata observations were rejected.
Known corrupted/flagged partial sources, unknown languages, duplicate identities
or exact duplicate texts are excluded. The export can contain fewer than ten rows
if extraction fails or source checks exclude records. Check `summary.json`,
`failed.jsonl` and `qa_excluded.jsonl` instead of assuming ten successful exports.

`ready_for_generation` indicates an automatically prepared input, not validated
training data. The existing synthesis stage still needs a reader for this new
JSONL contract; no such integration or QA generation is included in this export.
