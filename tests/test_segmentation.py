"""Deterministic sentence spans, language detection, token estimates.

The canonical chunking plan (chunking/service.py) owns the boundaries now;
these helpers stay the offline, dependency-free sentence layer: exact source
addresses, monotonous non-overlapping spans, fr/ar/en code-switching.
"""

import pytest

from corpus_pipeline.chunking.sentences import (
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


def test_deterministic_spans_empty_text():
    assert split_sentence_spans("   \n  ") == []
    assert split_sentences("   \n  ") == []


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   \n ") == 0
    assert estimate_tokens("x" * 40) == 10
    assert estimate_tokens("a\n\nb") == 1  # whitespace collapsed


def test_detect_language():
    assert detect_language("abc") == "unknown"  # fewer than 8 letters
    assert detect_language("يقضي الفصل الأول بتعديل المادة الخامسة وتُنص على ما يأتي") == "ar"
    assert detect_language("Le principe est clair pour toute la directive en français") == "fr"
    assert detect_language("The contract has been signed by the ministry and the board") == "en"
    arabic_mixed = ("يقضي الفصل الأول بتعديل المادة الخامسة وتُنص المادة المعدلة على ما يأتي "
                    "et le principe est appliqué pour toute la directive en français ici")
    assert detect_language(arabic_mixed) == "mixed"
    assert detect_language("الفرنسية والإنجليزية معاً سويا") == "ar"