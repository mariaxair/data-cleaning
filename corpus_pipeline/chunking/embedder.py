"""Local sentence-transformer embedder for semantic chunk boundaries.

Policy (fixed, recorded in every chunking artifact via :meth:`EmbeddingModel.describe`):

- Model: ``Qwen/Qwen3-Embedding-8B`` by default, loaded through
  sentence-transformers from local HF cache weights. Optional dependency:
  nothing here imports ``sentence_transformers`` at module scope; tests inject
  a fake resolved model.
- Prefix style: Qwen3-Embedding is prefix-free (e5-style ``query: ``/``passage: ``
  prefixes degrade it). ``LOCAL_EMBEDDING_STYLE`` disambiguates other families;
  ``auto`` detects e5/qwen3 from the model name.
- Dimensions: Matryoshka truncation to ``EMBEDDING_DIMENSIONS`` (default 4096,
  the maximum Qwen3-Embedding-8B supports), then L2 renormalisation.
- Device: CUDA when visible and free VRAM covers the cached weights, else CPU.
  Resolved once; recorded with a reason.

Embeddings drive boundary decisions only; the vector-database collection
embedding of the final text is a downstream concern.
"""

import os
from dataclasses import dataclass
from pathlib import Path

LOCAL_EMBEDDING_SCHEME = "local://"


def resolve_style(model_name: str, configured: str = "auto") -> str:
    """Prefix style: "e5" prefixes queries/passages, "qwen3" sends raw text."""
    configured = (configured or "auto").strip().lower()
    if configured in {"e5", "qwen3"}:
        return configured
    lowered = model_name.strip().lower()
    if "qwen3-embedding" in lowered:
        return "qwen3"
    if "e5" in lowered:
        return "e5"
    raise ValueError(
        f"Cannot detect the embedding prefix style for '{model_name}'; "
        "set LOCAL_EMBEDDING_STYLE to 'e5' or 'qwen3'.")


def prefixed(text: str, style: str, purpose: str = "passage") -> str:
    """Apply the family's prompt policy; qwen3 passes text through unchanged."""
    if style == "e5":
        prefix = "query: " if purpose == "query" else "passage: "
        return prefix + text
    return text


def truncate_to_dimensions(vector, dimensions: int):
    """MRL truncation: keep the first ``dimensions`` components, renormalise."""
    if dimensions <= 0 or len(vector) <= dimensions:
        return vector
    truncated = vector[:dimensions]
    norm = sum(value * value for value in truncated) ** 0.5
    if norm > 0:
        truncated = [value / norm for value in truncated]
    return truncated


def normalize(vector):
    """L2-normalise a plain float list (idempotent; zero vectors pass through)."""
    norm = sum(value * value for value in vector) ** 0.5
    if norm <= 0:
        return list(vector)
    return [value / norm for value in vector]


def _hub_dir() -> Path:
    home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    return home / "hub"


def _cache_dir(model_name: str) -> Path:
    return _hub_dir() / f"models--{model_name.strip().replace('/', '--')}"


def model_revision(model_name: str) -> str:
    """Best-effort revision from the local HF cache (refs/main), else empty."""
    reference = _cache_dir(model_name) / "refs" / "main"
    try:
        return reference.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _cache_footprint_bytes(model_name: str) -> int:
    """Size of the locally cached weights, 0 when absent (download would be needed)."""
    total = 0
    for directory in _cache_dir(model_name).glob("*"):
        for path in directory.rglob("*.safetensors"):
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


def resolve_device(model_name: str, configured: str = "auto"):
    """Return ``(device, reason)``. CPU is always valid; CUDA needs visible GPUs + VRAM."""
    configured = (configured or "auto").strip().lower()
    if configured not in {"auto", "cuda", "cpu"}:
        raise ValueError("EMBEDDING_DEVICE must be auto, cuda, or cpu.")
    try:
        import torch
    except ImportError:
        if configured == "cuda":
            raise RuntimeError(
                "EMBEDDING_DEVICE=cuda requires torch; install requirements-embedding.txt.")
        return "cpu", "torch unavailable; CPU"
    if configured == "cpu":
        return "cpu", "CPU requested"
    if not torch.cuda.is_available():
        if configured == "cuda":
            raise RuntimeError("EMBEDDING_DEVICE=cuda but no CUDA device is visible.")
        return "cpu", "no CUDA device visible"
    free_vram, _total = torch.cuda.mem_get_info()
    footprint = _cache_footprint_bytes(model_name)
    if footprint and free_vram < footprint:
        if configured == "cuda":
            raise RuntimeError(
                f"EMBEDDING_DEVICE=cuda but free VRAM ({free_vram}) < weights ({footprint}).")
        return "cpu", f"free VRAM {free_vram} < weights {footprint}"
    return "cuda", f"cuda visible, free VRAM {free_vram}"


@dataclass
class EmbeddingModel:
    """Lazy sentence-transformers wrapper carrying the recorded embedding policy."""

    model_name: str
    style: str
    device: str
    device_reason: str
    dimensions: int = 4096
    batch_size: int = 8
    _model: object = None

    @property
    def resolved_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def native_dimensions(self) -> int:
        getter = getattr(self.resolved_model, "get_sentence_embedding_dimension", None)
        if getter is None:
            raise ValueError(f"Embedding model '{self.model_name}' exposes no dimension.")
        return int(getter())

    def effective_width(self) -> int:
        """MRL target when it fits the model, else the model's native width."""
        native = self.native_dimensions()
        return self.dimensions if 0 < self.dimensions <= native else native

    def encode(self, texts, *, purpose: str = "passage"):
        """Return unit-norm vectors of exactly ``effective_width`` dimensions."""
        if not texts:
            return []
        expected = self.effective_width()
        prepared = [prefixed(text, self.style, purpose) for text in texts]
        vectors = self.resolved_model.encode(
            prepared, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False)
        result = []
        for vector in vectors:
            values = [float(value) for value in vector]
            if self.dimensions > 0:
                values = truncate_to_dimensions(values, self.dimensions)
            if len(values) != expected:
                raise ValueError(
                    f"Embedding model '{self.model_name}' produced {len(values)}-dimensional "
                    f"vectors; expected {expected} (MRL target {self.dimensions}).")
            result.append(normalize(values))
        return result

    def describe(self) -> dict:
        """Artifact metadata: the VDB cutover contract for boundary vectors."""
        native = self.native_dimensions()
        return {
            "model": self.model_name,
            "revision": model_revision(self.model_name),
            "style": self.style,
            "prefix_policy": "none" if self.style == "qwen3" else f"{self.style} query/passage prefixes",
            "native_dimensions": native,
            "dimensions": self.dimensions,
            "effective_dimensions": self.effective_width(),
            "truncation": "mrl" if 0 < self.dimensions < native else "none",
            "normalization": "l2",
            "device": self.device,
            "device_reason": self.device_reason,
            "batch_size": self.batch_size,
        }


def make_embedder(config, model_name: str | None = None) -> EmbeddingModel:
    """Build the embedder from config; ``model_name`` overrides LOCAL_EMBEDDING_MODEL."""
    name = (model_name or config.local_embedding_model or "").strip()
    if not name:
        raise ValueError(
            "Set LOCAL_EMBEDDING_MODEL (or a local:// identifier) before semantic chunking.")
    style = resolve_style(name, config.local_embedding_style)
    device, reason = resolve_device(name, config.embedding_device)
    return EmbeddingModel(model_name=name, style=style, device=device, device_reason=reason,
                          dimensions=config.embedding_dimensions, batch_size=config.embedding_batch_size)


def cosine(a, b) -> float:
    """Cosine similarity; float() keeps torch/numpy elements JSON-serializable."""
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na <= 0 or nb <= 0:
        return 0.0
    return float(dot / (na * nb))


def chonkie_embeddings(embedder: EmbeddingModel):
    """Wrap an EmbeddingModel as Chonkie's BaseEmbeddings (lazy chonkie import).

    Used by the metadata stage's Chonkie SemanticChunker; the chunking stage
    consumes :meth:`EmbeddingModel.encode` directly.
    """
    from chonkie.embeddings import BaseEmbeddings

    class LocalEmbeddings(BaseEmbeddings):
        """Chonkie adapter: one text per embed() call, character tokenizer."""

        def embed(self, text: str):
            import numpy as np
            return np.array(embedder.encode([text])[0], dtype=np.float32)

        @property
        def dimension(self) -> int:
            return embedder.effective_width()

        def get_tokenizer(self):
            return "character"

    return LocalEmbeddings()