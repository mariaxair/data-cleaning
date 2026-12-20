"""Standalone runner for the APS metadata pilot.

This wrapper avoids the full project CLI so the pilot can be copied to a
machine that only contains this bundle. Any OpenAI-compatible text model can
be used by setting the provider and endpoint in `.env` and passing --model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from config import PipelineConfig
from corpus_pipeline.metadata.aps_jsonl import discover_aps_jsonl

# The full APS export (44,396 articles, sha256 cf76cab6...). Override with
# APS_SOURCE in .env or by passing a path.
DEFAULT_APS_SOURCE = "data/aps-articles.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the evidence-backed APS metadata pilot.")
    parser.add_argument("source", type=Path, nargs="?",
                        default=Path(os.getenv("APS_SOURCE") or DEFAULT_APS_SOURCE),
                        help="JSONL file with one article object per line "
                             f"(default: $APS_SOURCE or {DEFAULT_APS_SOURCE})")
    parser.add_argument("--model", help="Text model name, e.g. gpt-6.1-terra")
    parser.add_argument("--provider", help="Provider id: ollama, heiyu, openai, mistral, openai_compatible")
    parser.add_argument("--base-url", help="Server base URL (overrides the provider profile; ollama default http://localhost:11434)")
    parser.add_argument("--api-key", help="API key for this run (overrides the environment variable)")
    parser.add_argument("--max-tokens", type=int, help="Response token limit")
    parser.add_argument("--sample-size", type=int, default=100, help="Articles to sample (default: 100)")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed (default: 0)")
    parser.add_argument("--lines", type=int, nargs="+", help="Explicit 1-based JSONL line numbers")
    parser.add_argument("--reuse-candidates", type=Path, help="Previous candidates.jsonl to reuse")
    parser.add_argument("--timeout", type=float, help="HTTP timeout in seconds")
    parser.add_argument("--max-calls", type=int, help="Model call budget")
    parser.add_argument("--stage-output", type=Path, default=Path("output"), help="Output root")
    parser.add_argument("--dry-run", action="store_true", help="Plan only; no model calls")
    args = parser.parse_args()

    # Pass provider/base URL at construction so the provider profile's own
    # defaults (e.g. ollama -> http://localhost:11434) are applied, not heiyu's.
    overrides = {}
    if args.provider:
        overrides["ocr_provider"] = args.provider
    if args.base_url:
        overrides["ocr_base_url"] = args.base_url
    config = PipelineConfig(**overrides)
    if args.model:
        config.metadata_model = args.model
    if args.api_key:
        config.ocr_api_key = args.api_key
        config.session_api_key_override = True
    if args.max_tokens is not None:
        config.metadata_max_tokens = args.max_tokens
    if args.max_calls is not None:
        config.metadata_max_calls = args.max_calls
    config.stage_output_dir = args.stage_output
    config.metadata_llm_enabled = not args.dry_run

    result = discover_aps_jsonl(
        args.source,
        config,
        dry_run=args.dry_run,
        max_articles=args.sample_size,
        seed=args.seed,
        timeout_s=args.timeout,
        source_lines=args.lines,
        reuse_candidates=args.reuse_candidates,
        progress=lambda message: print(message, file=sys.stderr),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
