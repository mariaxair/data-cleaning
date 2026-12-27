"""Unit tests for the local sentence-transformer embedder policy.

No live models and no network: a fake resolved model is injected, and the
Chonkie wrapper is exercised through a fake ``chonkie.embeddings`` module.
"""

import math
from types import SimpleNamespace

import pytest

from config import PipelineConfig
from corpus_pipeline.chunking import embedder as module
from corpus_pipeline.chunking.embedder import (
    EmbeddingModel,
    chonkie_embeddings,
    cosine,
    make_embedder,
    model_revision,
    normalize,
    prefixed,
    resolve_device,
    resolve_style,
    truncate_to_dimensions,
)


class FakeSTModel:
    """Deterministic stand-in for sentence_transformers.SentenceTransformer."""

    def __init__(self, width=4096, native=None, vectors=None):
        self.width = width
        self._native = width if native is None else native
        self.vectors = vectors
        self.seen_texts = None
        self.seen_kwargs = None

    def get_sentence_embedding_dimension(self):
        return self._native

    def encode(self, texts, **kwargs):
        self.seen_texts = list(texts)
        self.seen_kwargs = kwargs
        if self.vectors is not None:
            return self.vectors
        return [[float((index + position) % 7) for position in range(self.width)]
                for index in range(len(texts))]


def make_model(**kwargs) -> EmbeddingModel:
    return EmbeddingModel(model_name="Qwen/Qwen3-Embedding-8B", style="qwen3",
                          device="cpu", device_reason="test", **kwargs)


# --- style / prefix policy -------------------------------------------------

def test_resolve_style_detects_qwen3_and_e5():
    assert resolve_style("Qwen/Qwen3-Embedding-8B") == "qwen3"
    assert resolve_style("intfloat/multilingual-e5-large") == "e5"
    assert resolve_style("anything", "e5") == "e5"
    assert resolve_style("anything", "QWEN3") == "qwen3"
    with pytest.raises(ValueError, match="LOCAL_EMBEDDING_STYLE"):
        resolve_style("mystery-model")


def test_prefixed_e5_uses_query_and_passage_prefixes():
    assert prefixed("texte", "e5", "query") == "query: texte"
    assert prefixed("texte", "e5", "passage") == "passage: texte"
    assert prefixed("texte", "e5") == "passage: texte"


def test_prefixed_qwen3_passes_text_through():
    assert prefixed("نص عربي", "qwen3", "query") == "نص عربي"
    assert prefixed("نص عربي", "qwen3") == "نص عربي"


# --- MRL truncation / normalization -----------------------------------------

def test_truncate_to_dimensions_slices_and_renormalizes():
    vector = [3.0, 4.0, 0.0, 0.0]
    truncated = truncate_to_dimensions(vector, 2)
    assert truncated == [0.6, 0.8]
    assert math.isclose(math.hypot(*truncated), 1.0)


def test_truncate_to_dimensions_passes_through_short_and_unlimited():
    assert truncate_to_dimensions([1.0, 2.0], 4) == [1.0, 2.0]
    assert truncate_to_dimensions([1.0, 2.0], 0) == [1.0, 2.0]


def test_normalize_is_idempotent_and_tolerates_zero():
    vector = [3.0, 4.0]
    normalized = normalize(vector)
    assert normalized == [0.6, 0.8]
    assert normalize(normalized) == normalized
    assert normalize([0.0, 0.0]) == [0.0, 0.0]


def test_encode_truncates_to_mrl_target_and_renormalizes():
    model = EmbeddingModel(model_name="Qwen/Qwen3-Embedding-8B", style="qwen3", device="cpu",
                           device_reason="test", dimensions=1024)
    model._model = FakeSTModel(width=4096, native=4096)
    vectors = model.encode(["premier texte"])
    assert len(vectors) == 1 and len(vectors[0]) == 1024
    assert math.isclose(math.hypot(*[value for value in vectors[0]]), 1.0, rel_tol=1e-9)


def test_encode_sends_raw_text_without_prefixes_for_qwen3():
    model = make_model(dimensions=4096)
    model._model = FakeSTModel(width=4096)
    model.encode(["مرحبا", "bonjour"], purpose="query")
    assert model._model.seen_texts == ["مرحبا", "bonjour"]
    assert model._model.seen_kwargs["normalize_embeddings"] is True


def test_encode_normalizes_non_unit_vectors():
    model = EmbeddingModel(model_name="fake", style="qwen3", device="cpu",
                           device_reason="test", dimensions=4)
    model._model = FakeSTModel(width=4, vectors=[[3.0, 0.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0]])
    vectors = model.encode(["a", "b"])
    assert vectors[0] == [0.6, 0.0, 0.0, 0.8]
    assert vectors[1] == [0.0, 0.0, 0.0, 0.0]


def test_encode_rejects_dimension_mismatch():
    model = EmbeddingModel(model_name="fake", style="qwen3", device="cpu",
                           device_reason="test", dimensions=4096)
    model._model = FakeSTModel(width=4096, native=4096, vectors=[[1.0, 2.0]])
    with pytest.raises(ValueError, match="dimensional"):
        model.encode(["a"])


def test_encode_empty_batch():
    model = make_model(dimensions=4096)
    model._model = FakeSTModel(width=4096)
    assert model.encode([]) == []
    assert model._model.seen_texts is None


def test_encode_batches_and_preserves_order():
    model = EmbeddingModel(model_name="fake", style="qwen3", device="cpu", device_reason="test",
                           dimensions=4, batch_size=2)
    model._model = FakeSTModel(width=4, vectors=[[1.0, 0.0, 0.0, 0.0]] * 5)
    vectors = model.encode(["a", "b", "c", "d", "e"])
    assert len(vectors) == 5
    assert model._model.seen_kwargs["batch_size"] == 2


def test_effective_width_uses_native_when_target_exceeds_it():
    model = EmbeddingModel(model_name="fake", style="qwen3", device="cpu", device_reason="test",
                           dimensions=4096)
    model._model = FakeSTModel(width=768, native=768)
    assert model.effective_width() == 768
    vectors = model.encode(["a"])
    assert len(vectors[0]) == 768


def test_describe_records_the_cutover_contract():
    model = EmbeddingModel(model_name="Qwen/Qwen3-Embedding-8B", style="qwen3", device="cpu",
                           device_reason="no CUDA device visible", dimensions=1024)
    model._model = FakeSTModel(width=4096, native=4096)
    described = model.describe()
    assert described["model"] == "Qwen/Qwen3-Embedding-8B"
    assert described["style"] == "qwen3"
    assert described["prefix_policy"] == "none"
    assert described["native_dimensions"] == 4096
    assert described["dimensions"] == 1024
    assert described["effective_dimensions"] == 1024
    assert described["truncation"] == "mrl"
    assert described["normalization"] == "l2"
    assert described["device"] == "cpu"
    assert described["device_reason"] == "no CUDA device visible"


# --- device resolution -------------------------------------------------------

def test_resolve_device_cpu_requested():
    assert resolve_device("Qwen/Qwen3-Embedding-8B", "cpu") == ("cpu", "CPU requested")


def test_resolve_device_auto_falls_back_without_cuda():
    import sys
    if "torch" not in sys.modules and not __import__("importlib").util.find_spec("torch"):
        pytest.skip("torch not installed")
    device, reason = resolve_device("Qwen/Qwen3-Embedding-8B", "auto")
    assert device in {"cuda", "cpu"}
    if device == "cpu":
        assert reason  # explicit reason, never silent


def test_resolve_device_rejects_unknown_and_forced_cuda_without_torch(monkeypatch):
    import builtins
    with pytest.raises(ValueError, match="EMBEDDING_DEVICE"):
        resolve_device("m", "gpu")
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    assert resolve_device("m", "auto") == ("cpu", "torch unavailable; CPU")
    with pytest.raises(RuntimeError, match="requires torch"):
        resolve_device("m", "cuda")


# --- factory / config ----------------------------------------------------------

def test_make_embedder_reads_config(monkeypatch):
    monkeypatch.setattr(module, "resolve_device", lambda name, configured: ("cpu", "test"))
    embedder = make_embedder(PipelineConfig())
    assert embedder.model_name == "Qwen/Qwen3-Embedding-8B"
    assert embedder.style == "qwen3"
    assert embedder.dimensions == 4096
    assert embedder.batch_size == 8
    override = make_embedder(PipelineConfig(), model_name="intfloat/multilingual-e5-large")
    assert override.style == "e5"


def test_make_embedder_requires_a_model_name():
    with pytest.raises(ValueError, match="LOCAL_EMBEDDING_MODEL"):
        make_embedder(PipelineConfig(local_embedding_model="  "))


def test_model_revision_best_effort(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert model_revision("Qwen/Qwen3-Embedding-8B") == ""
    reference = tmp_path / "hub" / "models--Qwen--Qwen3-Embedding-8B" / "refs"
    reference.mkdir(parents=True)
    (reference / "main").write_text("abc123revision\n", encoding="utf-8")
    assert model_revision("Qwen/Qwen3-Embedding-8B") == "abc123revision"


def test_cosine():
    assert math.isclose(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
    assert math.isclose(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)
    assert cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


# --- Chonkie wrapper -------------------------------------------------------------

def test_chonkie_embeddings_wrapper(monkeypatch):
    import sys
    fake_base = type("BaseEmbeddings", (), {"embed": lambda self, text: None,
                                            "get_tokenizer": lambda self: "character"})
    monkeypatch.setitem(sys.modules, "chonkie", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "chonkie.embeddings",
                        SimpleNamespace(BaseEmbeddings=fake_base))
    model = EmbeddingModel(model_name="fake", style="qwen3", device="cpu", device_reason="test",
                           dimensions=4)
    model._model = FakeSTModel(width=4, vectors=[[3.0, 0.0, 0.0, 4.0]])
    wrapper = chonkie_embeddings(model)
    vector = wrapper.embed("bonjour")
    assert [round(float(value), 6) for value in vector.tolist()] == [0.6, 0.0, 0.0, 0.8]
    assert wrapper.dimension == 4
    assert wrapper.get_tokenizer() == "character"


def test_chonkie_wrapper_dimension_tracks_mrl_target(monkeypatch):
    import sys

    class Base:
        pass

    monkeypatch.setitem(sys.modules, "chonkie", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "chonkie.embeddings",
                        SimpleNamespace(BaseEmbeddings=Base))
    model = EmbeddingModel(model_name="fake", style="qwen3", device="cpu",
                           device_reason="test", dimensions=1024)
    model._model = FakeSTModel(width=4096, native=4096)
    wrapper = chonkie_embeddings(model)
    assert wrapper.dimension == 1024


# --- metadata stage integration ----------------------------------------------------

def test_metadata_local_scheme_resolves_through_embedder(monkeypatch):
    import corpus_pipeline.chunking.service as service
    sentinel = object()
    monkeypatch.setattr("corpus_pipeline.chunking.embedder.chonkie_embeddings", lambda model: sentinel)
    resolved = service.resolve_embedding_model("local://Qwen/Qwen3-Embedding-8B", PipelineConfig())
    assert resolved is sentinel


def test_metadata_bare_identifier_passes_through():
    import corpus_pipeline.chunking.service as service
    assert service.resolve_embedding_model("minishlab/potion-base-8M") == "minishlab/potion-base-8M"


def test_metadata_local_scheme_requires_a_model_name():
    import corpus_pipeline.chunking.service as service
    with pytest.raises(ValueError, match="sentence-transformers model"):
        service.resolve_embedding_model("local://")