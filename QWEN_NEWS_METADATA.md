# Full news catalogues with Qwen and local Ollama

This is a separate implementation. It does not import, edit, or invoke the APS
pilot, `cli.py`, the external-API pipeline, or the two earlier news scripts.
No project `.env`, provider key, or external inference API is used.

## Files to transfer to the Linux VM

Preserve this layout in the project copy on your VM:

```text
run_qwen_news_metadata.py
qwen_news_metadata/
    __init__.py
    pipeline.py
    catalogue_prompt.md
```

Also transfer your articles JSONL. The optional offline test file is
`tests/test_qwen_news_catalogue.py`. Python 3.10+ is required. This implementation
uses only the Python standard library; no pip installation is needed.

The implementation was prepared on Windows. Extraction and tests have not been
executed as part of its preparation. Remote Ollama compatibility, speed, memory
use, and Arabic/French/English extraction quality still require a VM test.

## Prompt and article mapping

`qwen_news_metadata/catalogue_prompt.md` retains the supplied catalogue
instructions, all four levels, Links, Attributed opinions, the six field statuses,
the ten Markdown sections, and the twelve self-check items. The sample law and
its JORADP context are excluded from live input. The miniature table remains
explicitly a format-only example, never article evidence.

For each input line:

- `text` becomes DOCUMENT, encoded as a JSON string without changing its value.
- All other keys, including `uuid`, `title`, `lang`, `source_url`, `article_id`,
  `published`, and `category`, become supplied metadata in CONTEXT.
- The input JSONL filename, format and physical source line are supplied as
  file context. The JSONL is the received file; no original HTML/PDF is assumed.
- Optional `--context` JSON supplies additional known facts, such as owning
  organisation, rights, capture date or confirmed extraction method. Omitting a
  fact does not authorize the model to guess it.
- The original JSON object is retained separately and alongside the result.
  Values are preserved; JSON serialization/whitespace need not be byte-identical
  to the original source line. The input file is never rewritten.

### Explicit news guidance added to the supplied prompt

The separate `NEWS_GUIDANCE` string in `pipeline.py` resolves some news-specific
gaps without replacing the catalogue with a flat news schema:

- A news story about a law is still a news article. In-force period and
  Consolidation are N/A. Missing pages/reference forms remain UNKNOWN; generated
  paragraph numbers are never passed off as publisher citations.
- The provided language does not establish the original language or translation
  authority. Unknown authority stays UNKNOWN. A title with unresolved originality
  can be UNVERIFIED, while an explicitly translation-only input follows the
  original UNKNOWN Title rule. The legal Arabic-title rule is not applied to news.
- The source `published` timestamp is preserved. Under the original prompt's
  strict page-date rule, it does not prove a date is displayed in DOCUMENT.
  Without a displayed date, the catalogue asks for confirmation in section 7.
  This does not discard or overwrite the timestamp in the source record.
- `category` is retained from the source; no topics/categories are generated.
- Public URLs do not establish rights, access level or publisher identity.
- Internal ID and Fingerprint and size retain AUTOMATIC with no model value.
  Existing uuid and program-computed text/record hashes are separate system data.
- Section 0 retains the required document summary; passage summaries are forbidden.
- Section 8 is always emitted, with None found if empty. This reconciles the
  prompt's ten-section requirement with its optional-suggestions label.

The inherited prompt still contains domain assumptions and ambiguous instructions
outside the news case. It is not a general legal verification service. Human
review is required, and the model's self-check is not independent validation.

## Check the VM setup

In the remote VS Code terminal, change to your Linux project path:

```bash
cd /path/to/project
python3 --version
ollama list
curl http://localhost:11434/api/tags
```

Your already-installed model must appear under the exact name:

```text
hf.co/unsloth/Qwen3.5-9B-GGUF:Q5_K_M
```

Ollama must already be running on the same VM. The script never launches Ollama
or downloads/pulls a model. Use the exact model tag from `ollama list` with
`--model` if your installed name differs. Local HTTP roots only are accepted;
redirects and remote hosts are refused. Leave Ollama bound to localhost.

## First preview: no model call

Replace the input path with the JSONL path on the VM, not the Windows path:

```bash
python3 run_qwen_news_metadata.py \
  '/path/to/articles.jsonl' \
  'data/qwen-news-preview-01' \
  --limit 1 \
  --dry-run
```

Inspect `data/qwen-news-preview-01/prompts/line-00000001.json` (or the first
nonblank source line). It contains the exact system prompt, news guidance,
article context, and complete article text. There are no Ollama requests in
dry-run, including no model listing or model loading.

## Extract one complete article

```bash
python3 run_qwen_news_metadata.py \
  '/path/to/articles.jsonl' \
  'data/qwen-news-one-01' \
  --limit 1 \
  --model 'hf.co/unsloth/Qwen3.5-9B-GGUF:Q5_K_M' \
  --ollama-url 'http://localhost:11434' \
  --timeout 600
```

Then inspect the `.md` file in `data/qwen-news-one-01/reports/` and the checks in
`results.jsonl`. A first request may include model-loading latency.

The script uses Ollama's native `POST /api/chat` with `stream: false`,
`think: false`, temperature 0 and seed 42. It requests plain Markdown, not JSON
generation mode. It reads `message.content`, not a reasoning/thinking field.
Installed Ollama and the model template must support these settings. A timeout
does not guarantee an in-flight generation has stopped on the server.

## Process ten articles

```bash
python3 run_qwen_news_metadata.py \
  '/path/to/articles.jsonl' \
  'data/qwen-news-ten-01' \
  --limit 10 \
  --timeout 600
```

The first ten nonblank lines from `--start-line` are attempted sequentially.
Malformed records count toward the limit, are logged, and do not stop other
records. This is a bounded test, not a stratified or randomized benchmark.
The earlier one-article result is not reused; this command calls the model again
for it. No automatic retries or response cache are used.

Output folders must be new. To repeat a run, choose a different output folder;
the script refuses existing ones rather than overwriting results. To continue
with a later physical source line, use e.g. `--start-line 11 --limit 10` and a
new output directory. No automatic resume/merge is performed.

## Optional known context

Use `--context /path/to/context.json` to pass a JSON object of facts you actually
know. For example, this object deliberately asserts no permissions or dates:

```json
{
  "owning_organisation": null,
  "access_level": null,
  "rights_or_licence": null,
  "retrieval_date": null,
  "extraction_method": null
}
```

Fill only established values. A source publication time is not retrieval time;
file modification time and the run's current time are not capture dates.

## Output files

```text
output/
    catalogue_prompt.md          # Snapshot of the catalogue instructions
    news_guidance.txt            # Snapshot of explicit news additions
    prompts/line-00000001.json   # Exact messages and supplied context
    sources/line-00000001.json   # Original article object
    responses/line-00000001.json # Decoded native Ollama response and metrics
    reports/line-00000001.md     # Model catalogue, retained without rewriting
    results.jsonl               # Source + report + review flags + hashes/metrics
    errors.jsonl                # Per-line input/request/incomplete-output errors
    summary.json                # Settings, counts, completion and prompt hash
```

Only requested articles have source records saved. Prompts/source records are
also saved for context-budget failures when the article itself was readable.
Responses and partial reports are retained when generation reaches its output
limit; those partial reports are not included as successful result records.
Model report text is preserved, even when validation finds issues.

Every result remains `needs_human_review`, including reports with no automated
check issues. The summary's timestamps describe execution, not article capture.
`automatic` records text SHA-256, canonical record SHA-256, UTF-8 text size,
elapsed wall time and any available Ollama token/timing metrics. These are not
the fingerprint or size of an original web page or the complete JSONL file.

### Checks and their limits

Checks cover expected sections, table columns and ordered field inventory,
recognized statuses, some controlled values, empty/AUTOMATIC values, news legal
fields, literal SOURCE quotations in sections 1–3, and basic element locators.
Quoted evidence must occur verbatim in the decoded text or context string values.
Locators must occur in the text and have 5–8 whitespace-separated words.

These checks do not prove the quoted passage supports the field, establish
authorship/translation authority, verify identifier issuers, validate every date,
audit all links/opinions, confirm that locators start a unit, or count every
citable element. Literal evidence is not factual verification. The 60-element
continuation marker is flagged as a partial catalogue; automatic continuation is
not implemented. Review section 7 and the model's self-check manually.

Exit codes: 0 = preparation completed or reports passed the limited checks;
1 = per-line failures, report check issues, or no attempted input; 2 = setup/CLI
failure; 130 = interrupted. Check `summary.json`, `errors.jsonl` and report issues
even if the process wrote some results. Check failures do not delete reports.

### Long articles and VM memory

Default context is 32,768 tokens, with up to 8,192 generated tokens. Before making
a request, a deliberately conservative input budget uses one token per UTF-8
byte plus 2,048 chat-template reserve tokens. This is not an exact Qwen tokenizer;
it can reject an article that would actually fit. Rejection is explicit and
never silently slices the input text. This implementation does not chunk articles.

If `errors.jsonl` reports context budget exceeded, consider `--num-ctx 65536`
only if VM memory permits, or reduce `--num-predict` while allowing enough output
for all ten catalogue sections. Increasing context increases model memory needs.
Ollama output-limit responses are saved as incomplete. A complete response with
missing catalogue sections is retained with failed validation. Actual runtime
context/template behavior still needs to be checked on the VM.

## Optional offline tests (no real model)

These tests are prepared but have not been executed. Run them yourself if wanted:

```bash
python3 -m unittest discover -s tests -p 'test_qwen_news_catalogue.py' -v
```

The tests mock model requests and cover native request shape, multilingual input
preservation, evidence mismatches, required report structure, dry-run isolation,
output overwrite protection, malformed lines, budget rejection and truncated
model responses. They do not exercise the APS pilot or any external provider.
