"""Local Ollama embedding adapter for Chonkie's optional SemanticChunker.

The adapter talks to a running Ollama server over its local HTTP API. It never
sends document text to a remote service and needs no API key. Chonkie is only
imported when this module is loaded, which happens lazily from ``chunking.py``
when an ``ollama://`` embedding identifier is selected.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import requests

try:
    from chonkie.embeddings import BaseEmbeddings
    from chonkie.tokenizer import Tokenizer
except ImportError as error:  # pragma: no cover - exercised only without the optional package
    raise ImportError(
        "Ollama embeddings require the optional Chonkie package. "
        "Install requirements-semantic.txt first."
    ) from error

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_BATCH_SIZE = 32

# A pragmatic approximation of the multilingual BGE tokenizer. Ollama does not
# expose token counts, and downloading XLM-R tokenizer files would defeat the
# local/offline goal. Words are split into short pieces so that Arabic text is
# not severely underestimated; the value is only used for semantic chunk-size
# grouping and is not a billing or context-window guarantee.
_CHARS_PER_TOKEN = 3
_PIECE_PATTERN = re.compile(r"\s+|[^\W_]+|_|[^\w\s]", re.UNICODE)


def _normalize_host(host: str | None) -> str:
    value = (host or os.getenv("METADATA_OLLAMA_HOST") or os.getenv("OLLAMA_HOST") or DEFAULT_HOST).strip()
    if not value:
        value = DEFAULT_HOST
    if "://" not in value:
        value = "http://" + value
    return value.rstrip("/")


class ApproximateTokenizer(Tokenizer):
    """Reversible tokenizer that approximates the BGE multilingual vocabulary."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(vocab_size={len(self.vocab)})"

    def tokenize(self, text: str) -> Sequence[str]:
        pieces: list[str] = []
        for match in _PIECE_PATTERN.finditer(text):
            piece = match.group()
            if len(piece) <= _CHARS_PER_TOKEN or piece.isspace() or not piece[0].isalnum():
                pieces.append(piece)
            else:
                pieces.extend(piece[index:index + _CHARS_PER_TOKEN]
                              for index in range(0, len(piece), _CHARS_PER_TOKEN))
        return pieces

    def encode(self, text: str) -> Sequence[int]:
        ids = []
        for piece in self.tokenize(text):
            if piece not in self.token2id:
                self.token2id[piece] = len(self.vocab)
                self.vocab.append(piece)
            ids.append(self.token2id[piece])
        return ids

    def decode(self, tokens: Sequence[int]) -> str:
        return "".join(self.vocab[index] for index in tokens if 0 <= index < len(self.vocab))


class OllamaEmbeddings(BaseEmbeddings):
    """Chonkie-compatible embedder backed by Ollama's ``/api/embed`` endpoint."""

    def __init__(self, model: str, host: str | None = None, timeout: float | None = None,
                 batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        super().__init__()
        self.model = str(model).strip()
        if not self.model:
            raise ValueError("An Ollama embedding model name is required after 'ollama://'.")
        self.host = _normalize_host(host)
        self.timeout = float(os.getenv("METADATA_OLLAMA_TIMEOUT", DEFAULT_TIMEOUT_S)
                             if timeout is None else timeout)
        self.batch_size = max(1, int(batch_size))
        self._dimension: int | None = None
        self._tokenizer = ApproximateTokenizer()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model!r}, host={self.host!r})"

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = requests.post(f"{self.host}{endpoint}", json=payload, timeout=self.timeout)
            response.raise_for_status()
            body = response.json()
        except requests.RequestException as error:
            raise RuntimeError(
                f"Ollama embedding request failed at {self.host} for model {self.model!r}. "
                "Ensure 'ollama serve' is running and the model is installed."
            ) from error
        except ValueError as error:
            raise RuntimeError(f"Ollama returned an invalid JSON response for model {self.model!r}.") from error
        if not isinstance(body, dict):
            raise RuntimeError(f"Ollama returned an unexpected response for model {self.model!r}.")
        return body

    def _vectors(self, texts: list[str]) -> list[np.ndarray]:
        body = self._post("/api/embed", {"model": self.model, "input": texts})
        raw = body.get("embeddings")
        if not isinstance(raw, list) or len(raw) != len(texts):
            raise RuntimeError(
                f"Ollama returned {len(raw) if isinstance(raw, list) else 'no'} embeddings "
                f"for {len(texts)} inputs."
            )
        vectors = [np.asarray(item, dtype=np.float32) for item in raw]
        if any(vector.ndim != 1 or vector.size == 0 for vector in vectors):
            raise RuntimeError("Ollama returned an empty or malformed embedding vector.")
        if self._dimension is None:
            self._dimension = vectors[0].size
        if any(vector.size != self._dimension for vector in vectors):
            raise RuntimeError("Ollama returned embedding vectors with inconsistent dimensions.")
        return vectors

    def embed(self, text: str) -> np.ndarray:
        return self._vectors([text])[0]

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._vectors(texts[start:start + self.batch_size]))
        return vectors

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            body = self._post("/api/show", {"model": self.model})
            info = body.get("model_info", {})
            if isinstance(info, dict):
                for key, value in info.items():
                    if key.endswith(".embedding_length") and isinstance(value, int) and value > 0:
                        self._dimension = value
                        break
        if self._dimension is None:
            self._dimension = self.embed("dimension probe").size
        return self._dimension

    def get_tokenizer(self) -> Tokenizer:
        return self._tokenizer
