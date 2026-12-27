"""Sentence segmentation: deterministic spans, SaT alignment, fallbacks, language."""

import sys
from types import SimpleNamespace

import pytest

from corpus_pipeline.chunking.sentences import (
    SentenceSegmenter,
    detect_language,
    estimate_tokens,
    split_sentence_spans,
    split_sentences,
)

FRENCH = ("M. Martin a signé le contrat\u00a0; le taux est de 1.5 pour cent.\r\n"
          "Ensuite, «\u00a0la directive s'applique\u00a0» aux articles visés…\r\n"
          "Voici la suite.")
ARABIC = ("يقضي الفصل الأول بتعديل المادة الخامسة.\u200f\n"
          "وتنص المادة المعدلة على ما يأتي\u061f\r\n"
          "نعم، ذلك صحيح\u061b والقرار نافذ.")
CODE_SWITCH = "Le contrat a été signé. تم التوقيع في تونس."


def assert_span_invariants(text: str) -> None:
    spans = split_sentence_spans(text)
    sentences = split_sentences(text)
    assert len(spans) == len(sentences)
    cursor = 0
    for (start, end), sentence in zip(spans, sentences):
        assert 0 <= start < end <= len(text)
        assert start >= cursor  # monotonic, no overlap
        assert text[start:end] == sentence  # exact source addresses
        assert sentence.strip() == sentence
        cursor = end


def test_deterministic_spans_french_abbreviations_decimal_crlf():
    assert_span_invariants(FRENCH)
    sentences = split_sentences(FRENCH)
    # "M." and the decimal "1.5" never end a sentence; "…»" absorbs closings.
    assert any(s.startswith("M. Martin") for s in sentences)
    assert not any("1." in s and s.endswith("5") for s in sentences)
    assert any(s.startswith("Ensuite") for s in sentences)


def test_deterministic_spans_arabic_punctuation_and_rtl_marks():
    assert_span_invariants(ARABIC)
    sentences = split_sentences(ARABIC)
    # ".", "؟" and "؛" all terminate; the RTL mark after "الخامسة." is skipped.
    assert len(sentences) == 4
    assert sentences[0] == "يقضي الفصل الأول بتعديل المادة الخامسة."
    assert sentences[1] == "وتنص المادة المعدلة على ما يأتي؟"
    assert sentences[2] == "نعم، ذلك صحيح؛"
    assert sentences[3] == "والقرار نافذ."


def test_deterministic_spans_code_switching():
    assert_span_invariants(CODE_SWITCH)
    sentences = split_sentences(CODE_SWITCH)
    assert sentences == ["Le contrat a été signé.", "تم التوقيع في تونس."]


def test_deterministic_spans_e_g_lowercase_continuation():
    text = "Voir e.g. les articles. Puis la suite."
    assert_span_invariants(text)
    assert split_sentences(text) == ["Voir e.g. les articles.", "Puis la suite."]


def test_deterministic_spans_tail_without_terminator():
    text = "Première.\nSeconde sans point final"
    assert_span_invariants(text)
    assert split_sentences(text) == ["Première.", "Seconde sans point final"]


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   \n ") == 0
    assert estimate_tokens("x" * 40) == 10
    assert estimate_tokens("a\n\nb") == 1  # whitespace collapsed


def _fake_wtpsplit(monkeypatch, sentences=None, error=None):
    class FakeSaT:
        calls = []

        @classmethod
        def from_pretrained(cls, name):
            cls.calls.append(name)
            return cls()

        def segment(self, text):
            if error is not None:
                raise error
            return sentences(text) if callable(sentences) else sentences

    monkeypatch.setitem(sys.modules, "wtpsplit", SimpleNamespace(SaT=FakeSaT))
    return FakeSaT


def test_sat_exact_substrings_align_to_source_offsets(monkeypatch):
    text = "Premier.\r\nDeuxième.  Troisième."
    _fake_wtpsplit(monkeypatch, sentences=["Premier.", "  Deuxième. ", "Troisième."])
    spans, method, reason = SentenceSegmenter().split(text)
    assert method == "sat" and reason == ""
    assert [text[start:end] for start, end in spans] == ["Premier.", "Deuxième.", "Troisième."]


def test_sat_model_name_is_passed_to_from_pretrained(monkeypatch):
    fake = _fake_wtpsplit(monkeypatch, sentences=["Un."])
    SentenceSegmenter().split("Un.")
    assert fake.calls == ["segment-any-text/sat-3l-sm"]
    SentenceSegmenter(model_name="other/sat").split("Un.")
    assert fake.calls[-1] == "other/sat"


def test_sat_altered_output_degrades_with_reason(monkeypatch):
    text = "Premier. Deuxième."
    # SaT "fixed" the punctuation: not an exact substring of the source.
    _fake_wtpsplit(monkeypatch, sentences=["Premier!", "Deuxième."])
    spans, method, reason = SentenceSegmenter().split(text)
    assert method == "deterministic"
    assert reason == "sat_alignment_failed"
    assert [text[start:end] for start, end in spans] == split_sentences(text)


def test_sat_runtime_failure_degrades_with_reason(monkeypatch):
    _fake_wtpsplit(monkeypatch, error=RuntimeError("ctranslate2 boom"))
    _, method, reason = SentenceSegmenter().split("Premier. Deuxième.")
    assert method == "deterministic"
    assert reason == "sat_failed: ctranslate2 boom"


def test_sat_empty_output_degrades(monkeypatch):
    _fake_wtpsplit(monkeypatch, sentences=[])
    _, method, reason = SentenceSegmenter().split("Premier. Deuxième.")
    assert method == "deterministic" and reason == "sat_empty_output"


def test_sat_missing_wtpsplit_degrades(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "wtpsplit":
            raise ImportError("no wtpsplit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    monkeypatch.delitem(sys.modules, "wtpsplit", raising=False)
    _, method, reason = SentenceSegmenter().split("Premier. Deuxième.")
    assert method == "deterministic"
    assert reason.startswith("wtpsplit unavailable")


def test_sat_disabled_and_empty_text():
    spans, method, reason = SentenceSegmenter(model_name="").split("Premier. Deuxième.")
    assert method == "deterministic" and reason == "segmenter disabled"
    assert spans == split_sentence_spans("Premier. Deuxième.")
    spans, method, reason = SentenceSegmenter().split("   \n  ")
    assert spans == [] and method == "deterministic" and reason == "empty"


def test_sat_wtpsplit_2x_split_api(monkeypatch):
    """wtpsplit 2.x renamed segment() to split(); both shapes are accepted."""
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "wtpsplit",
                        SimpleNamespace(SaT=type("SaT", (), {"__init__": lambda self, name: None,
                                                              "split": lambda self, text: ["Un.", "Deux."]})))
    spans, method, reason = SentenceSegmenter().split("Un. Deux.")
    assert method == "sat" and reason == ""
    assert spans == [(0, 3), (4, 9)]


def test_sat_without_segment_or_split_degrades(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "wtpsplit",
                        SimpleNamespace(SaT=type("SaT", (), {"__init__": lambda self, name: None})))
    _, method, reason = SentenceSegmenter().split("Premier. Deuxième.")
    assert method == "deterministic"
    assert reason.startswith("sat_failed:")


def test_detect_language():
    assert detect_language("abc") == "unknown"  # fewer than 8 letters
    assert detect_language("يقضي الفصل الأول بتعديل المادة الخامسة وتُنص على ما يأتي") == "ar"
    assert detect_language("Le principe est clair pour toute la directive en français") == "fr"
    assert detect_language("The contract has been signed by the ministry and the board") == "en"
    arabic_mixed = ("يقضي الفصل الأول بتعديل المادة الخامسة وتُنص المادة المعدلة على ما يأتي "
                    "et le principe est appliqué pour toute la directive en français ici")
    assert detect_language(arabic_mixed) == "mixed"
    assert detect_language("الفرنسية والإنجليزية معاً سويا") == "ar"