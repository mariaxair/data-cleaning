"""SQLite OCR cache, generic text cache, and deterministic completion manifest."""

import sqlite3
import threading
from pathlib import Path

from .models import OCRResult

# Serialise schema setup so parallel file workers cannot race on first use.
_SCHEMA_LOCK = threading.Lock()


class PipelineCache:
    """Persist page transcriptions and completed-file fingerprints."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _SCHEMA_LOCK:
            with self._connect() as db:
                # WAL lets readers and the single writer proceed concurrently.
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS ocr_cache "
                    "(cache_key TEXT PRIMARY KEY, text TEXT NOT NULL, confidence REAL, provider TEXT NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS processed_files "
                    "(source_key TEXT PRIMARY KEY, source_hash TEXT NOT NULL, config_hash TEXT NOT NULL, "
                    "output_path TEXT NOT NULL, report_path TEXT NOT NULL, status TEXT NOT NULL)"
                )
                # Generic content-hash cache for paid text passes (chunk contextualization).
                db.execute(
                    "CREATE TABLE IF NOT EXISTS text_cache "
                    "(cache_key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )

    def _connect(self) -> sqlite3.Connection:
        # A generous timeout lets parallel writers wait instead of failing with
        # "database is locked"; each call uses its own connection per thread.
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    def get_ocr(self, cache_key: str) -> OCRResult | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT text, confidence, provider FROM ocr_cache WHERE cache_key=?", (cache_key,)
            ).fetchone()
        if row is None:
            return None
        return OCRResult(text=row[0], confidence=row[1], provider=row[2])

    def put_ocr(self, cache_key: str, result: OCRResult) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO ocr_cache(cache_key, text, confidence, provider) VALUES(?, ?, ?, ?)",
                (cache_key, result.text, result.confidence, result.provider),
            )

    def is_complete(self, source_key: str, source_hash: str, config_hash: str) -> bool:
        with self._connect() as db:
            row = db.execute(
                "SELECT output_path, report_path, status FROM processed_files "
                "WHERE source_key=? AND source_hash=? AND config_hash=?",
                (source_key, source_hash, config_hash),
            ).fetchone()
        return bool(row and row[2] == "complete" and Path(row[0]).exists() and Path(row[1]).exists())

    def get_text(self, cache_key: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT value FROM text_cache WHERE cache_key=?", (cache_key,)
            ).fetchone()
        return row[0] if row else None

    def put_text(self, cache_key: str, value: dict) -> None:
        import json
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO text_cache(cache_key, value) VALUES(?, ?)",
                (cache_key, json.dumps(value, ensure_ascii=False)),
            )

    def mark_processed(
        self, source_key: str, source_hash: str, config_hash: str,
        output_path: Path, report_path: Path, status: str,
    ) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO processed_files"
                "(source_key, source_hash, config_hash, output_path, report_path, status) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                (source_key, source_hash, config_hash, str(output_path), str(report_path), status),
            )
