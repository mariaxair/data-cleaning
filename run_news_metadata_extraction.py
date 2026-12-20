#!/usr/bin/env python3
"""Extract reviewable news metadata candidates from JSONL using a local model.

The model endpoint must provide an OpenAI-compatible Chat Completions API.
This file is only a program definition; importing or inspecting it makes no requests.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from build_news_metadata_prompts import make_prompt


FIELDS = (
    "uuid",
    "article_id",
    "title",
    "lang",
    "source_url",
    "published",
    "category",
    "byline",
    "updated",
    "capture_date",
    "rights_or_licence",
    "access_level",
)
SUPPLIED_FIELDS = ("uuid", "article_id", "title", "lang", "source_url", "published", "category")
ALLOWED_STATUSES = {"SOURCE", "UNKNOWN"}


def endpoint_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def parse_json_object(content: str) -> dict[str, Any]:
    """Parse a model response that should contain one JSON object."""
    candidate = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("model response must be one JSON object")
    return parsed


def validate_metadata(raw: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Normalize the response shape and enforce exact preservation of supplied fields."""
    metadata: dict[str, Any] = {}
    for field in FIELDS:
        item = raw.get(field)
        if not isinstance(item, dict):
            item = {"value": None, "status": "UNKNOWN", "evidence": None}

        value = item.get("value")
        status = item.get("status", "UNKNOWN")
        evidence = item.get("evidence")
        if status not in ALLOWED_STATUSES:
            status = "UNKNOWN"
            value = None
            evidence = None

        if field in SUPPLIED_FIELDS:
            if field in record and record[field] is not None:
                value = record[field]
                status = "SOURCE"
                evidence = f"JSONL field: {field}"
            else:
                value = None
                status = "UNKNOWN"
                evidence = None

        if status == "UNKNOWN":
            value = None
            evidence = None
        metadata[field] = {"value": value, "status": status, "evidence": evidence}

    notes = raw.get("quality_notes", [])
    if not isinstance(notes, list):
        notes = []
    metadata["quality_notes"] = notes
    return metadata


def call_model(
    prompt: str,
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    timeout: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": "Follow the metadata extraction task and return exactly one JSON object.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    request = urllib.request.Request(
        endpoint_url(base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"model endpoint returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"could not reach model endpoint: {error.reason}") from error

    envelope = json.loads(response_body)
    content = envelope["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("model response content was not a string")
    return parse_json_object(content)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create news metadata candidates using an OpenAI-compatible local model."
    )
    parser.add_argument("input", type=Path, help="Input articles JSONL file")
    parser.add_argument("output", type=Path, help="Output review-candidates JSONL file")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL"),
        help="Model API base URL (or set OPENAI_BASE_URL)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL"),
        help="Model name required by the local endpoint (or set OPENAI_MODEL)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY"),
        help="Optional endpoint key (or set OPENAI_API_KEY)",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="Request timeout in seconds")
    args = parser.parse_args()

    if not args.base_url or not args.model:
        parser.error("provide --base-url and --model, or set OPENAI_BASE_URL and OPENAI_MODEL")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")

    try:
        with args.input.open("r", encoding="utf-8-sig", newline="") as source, args.output.open(
            "w", encoding="utf-8", newline="\n"
        ) as destination:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("each JSONL line must contain a JSON object")
                    prepared = make_prompt(record, line_number)
                    raw_metadata = call_model(
                        prepared["prompt"],
                        base_url=args.base_url,
                        model=args.model,
                        api_key=args.api_key,
                        timeout=args.timeout,
                    )
                    metadata = validate_metadata(raw_metadata, record)
                except (json.JSONDecodeError, ValueError, RuntimeError, KeyError) as error:
                    raise ValueError(f"line {line_number}: {error}") from error

                candidate = {
                    "uuid": record["uuid"],
                    "source_line": line_number,
                    "metadata": metadata,
                    "review_status": "needs_human_review",
                }
                destination.write(
                    json.dumps(candidate, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
