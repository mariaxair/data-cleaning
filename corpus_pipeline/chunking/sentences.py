"""Sentence segmentation for chunking: SaT-aligned spans + deterministic fallback.

Primary segmenter: wtpsplit SaT (``segment-any-text/sat-3l-sm``), universal
segmentation over 85 languages including ar/fr/en. SaT output is mapped back
monotonically onto exact cleaned-source offsets — the source is never
normalized, only whole adjacent sentences are grouped. When SaT is unavailable,
fails, or produces text that is not an exact substring of the source, the
deterministic Arabic-aware splitter takes over and the reason is recorded
(never silent).
"""

import re
import unicodedata
from dataclasses import dataclass

# Sentence-final punctuation, Latin and Arabic (؟ question mark، ؛ semicolon).
# The split only happens when the next non-space character starts a new
# sentence, so decimals and abbreviations such as "1.5" or "Art." do not end
# a sentence. Closing quotes/brackets are absorbed after a terminator run.
_SENTENCE_END = ".!?؟؛"
_CONTINUATION = ".!?…"
_CLOSING = "»\"'）)】"
# Whitespace plus directional format marks (RTL/LTR/ALM): they never start a
# sentence and never belong to one, so the splitter skips and strips them.
_GAP = " \t\n\r\u200f\u200e\u061c"

# Short tokens immediately before a period that do not end a sentence.
_ABBREVIATIONS = {
    "art", "art.", "m", "m.", "mr", "mme", "mlle", "dr", "prof", "st", "nr",
    "n", "no", "vol", "p", "pp", "cf", "etc", "suir", "seq", "algmé",
}

_ARABIC_RANGE = re.compile(r"[\u0621-\u064a\u0660-\u06d5]")

_FR_STOPWORDS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "en", "au", "aux",
    "pour", "par", "sur", "dans", "que", "qui", "est", "sont", "a", "ou", "ce",
    "cette", "cet", "ses", "son", "sa", "leur", "ils", "elle", "nous", "vous",
    "etre", "avoir", "fait", "tout", "tous", "toute", "toutes", "plus", "sans",
}
_EN_STOPWORDS = {
    "the", "of", "and", "a", "an", "is", "are", "was", "were", "be", "been",
    "to", "in", "on", "for", "with", "as", "by", "that", "this", "these",
    "those", "it", "its", "from", "not", "has", "have", "had", "which", "or",
}

SAT_MODEL = "segment-any-text/sat-3l-sm"


def estimate_tokens(text: str) -> int:
    """Cheap language-agnostic token estimate (~4 characters per token).

    Bounds are heuristic on purpose: a real tokenizer would need the embedding
    or generation model loaded. Good enough to bound chunk sizes uniformly.
    """
    stripped = re.sub(r"\s+", " ", text).strip()
    return max(1, round(len(stripped) / 4)) if stripped else 0


def _is_word_start(char: str) -> bool:
    if char.isspace():
        return False
    category = unicodedata.category(char)
    return category.startswith("L") or category == "Nd"


def _iter_terminator_spans(text: str):
    """Yield (start, end) spans of deterministic sentences, stripped."""
    start = 0
    length = len(text)
    index = 0
    while index < length:
        char = text[index]
        if char not in _SENTENCE_END:
            index += 1
            continue
        # Consume a run of sentence punctuation, then closing quotes/brackets.
        end = index + 1
        while end < length and text[end] in _CONTINUATION:
            end += 1
        while end < length and text[end] in _CLOSING:
            end += 1
        # Find the next non-space character after the punctuation run.
        cursor = end
        while cursor < length and text[cursor] in _GAP:
            cursor += 1
        if cursor >= length:
            index = end
            continue
        if not _is_word_start(text[cursor]):
            index = end
            continue
        # Decimal point between digits: "1.5" never ends a sentence.
        if char == "." and text[index - 1:index].isdigit() and text[cursor].isdigit():
            index = end
            continue
        # Abbreviation guard: a very short token right before the period.
        if char in ".؟":
            token_start = index - 1
            while token_start >= 0 and (text[token_start].isalnum() or text[token_start] == "'"):
                token_start -= 1
            token = text[token_start + 1:index].lower()
            if len(token) <= 4 and token in _ABBREVIATIONS:
                index = end
                continue
        # Arabic semicolon and question mark always end a sentence; Latin
        # terminators only when the next sentence starts with an uppercase
        # letter, a digit, or an Arabic letter (avoids splitting "e.x." style).
        if char == "." and text[cursor].isalpha() and not text[cursor].isupper() \
                and not _ARABIC_RANGE.match(text[cursor]) and ord(text[cursor]) < 0x600:
            index = end
            continue
        piece = text[start:end]
        lead = len(piece) - len(piece.lstrip(_GAP))
        trail = len(piece) - len(piece.rstrip(_GAP))
        if piece.strip(_GAP):
            yield start + lead, end - trail
        start = end
        index = end
    tail = text[start:]
    lead = len(tail) - len(tail.lstrip(_GAP))
    trail = len(tail) - len(tail.rstrip(_GAP))
    if tail.strip(_GAP):
        yield start + lead, len(tail.rstrip(_GAP)) + start


def split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Deterministic splitter: (start, end) spans addressing the exact source."""
    return list(_iter_terminator_spans(text))


def split_sentences(text: str) -> list[str]:
    """Split into sentences with Arabic-aware terminators (؟ ؛) and abbreviation guards.

    Returns the sentence strings with their trailing punctuation preserved.
    A lam-alef ligature (ﻻ) is a single character and never a split point.
    """
    return [text[start:end] for start, end in _iter_terminator_spans(text)]


@dataclass
class SentenceSegmenter:
    """Lazy SaT wrapper with monotonic offset alignment and deterministic fallback.

    ``split`` returns ``(spans, method, reason)``: method is ``"sat"`` or
    ``"deterministic"``; reason is empty on success and explicit otherwise.
    An empty ``model_name`` forces the deterministic splitter.
    """

    model_name: str = SAT_MODEL
    _sat: object = None

    @property
    def model(self):
        if self._sat is None:
            from wtpsplit import SaT
            # wtpsplit 1.x: SaT.from_pretrained(name); 2.x: SaT(name) directly,
            # re-prepending its default hub_prefix ("segment-any-text") to the
            # model name, so a full HF ID must arrive without that prefix.
            loader = getattr(SaT, "from_pretrained", None)
            if callable(loader):
                self._sat = loader(self.model_name)
            else:
                name = self.model_name
                if name.startswith("segment-any-text/"):
                    name = name[len("segment-any-text/"):]
                self._sat = SaT(name)
        return self._sat

    @staticmethod
    def _sentences(sat, text: str) -> list[str]:
        """1.x exposes segment(), 2.x exposes split(); both return sentence strings."""
        segment = getattr(sat, "segment", None)
        if callable(segment):
            return segment(text)
        split = getattr(sat, "split", None)
        if callable(split):
            return split(text)
        raise AttributeError("wtpsplit SaT exposes neither segment() nor split()")

    def split(self, text: str) -> tuple[list[tuple[int, int]], str, str]:
        if not text.strip():
            return [], "deterministic", "empty"
        if not self.model_name.strip():
            return split_sentence_spans(text), "deterministic", "segmenter disabled"
        try:
            sentences = self._sentences(self.model, text)
        except ImportError as exc:
            return split_sentence_spans(text), "deterministic", f"wtpsplit unavailable: {exc}"
        except Exception as exc:  # native failure degrades the document, never kills the run
            return split_sentence_spans(text), "deterministic", f"sat_failed: {exc}"
        spans: list[tuple[int, int]] = []
        cursor = 0
        for sentence in sentences:
            stripped = sentence.strip()
            if not stripped:
                continue
            found = text.find(stripped, cursor)
            if found < 0:
                # SaT altered the source somewhere: never normalize; degrade
                # the whole document so every span keeps exact provenance.
                return split_sentence_spans(text), "deterministic", "sat_alignment_failed"
            spans.append((found, found + len(stripped)))
            cursor = found + len(stripped)
        if not spans:
            return split_sentence_spans(text), "deterministic", "sat_empty_output"
        return spans, "sat", ""


def latin_language(text: str) -> str:
    """Conservative fr/en discriminator over Latin-script text; unknown on a tie.

    Latin script alone proves nothing; a stopword count decides between French
    and English, and a tie (or no signal) stays unknown. Deterministic, offline.
    """
    words = re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE)
    if not words:
        return "unknown"
    fr = sum(1 for word in words if word in _FR_STOPWORDS)
    en = sum(1 for word in words if word in _EN_STOPWORDS)
    if fr > en:
        return "fr"
    if en > fr:
        return "en"
    return "unknown"


def detect_language(text: str) -> str:
    """Script + stopword language guess: ar, fr, en, mixed, other, or unknown.

    Latin script alone cannot prove French; a small stopword count decides
    between fr and en. Deterministic and offline by construction.
    """
    scripts = {"arabic": 0, "latin": 0}
    for char in text:
        if not unicodedata.category(char).startswith("L"):
            continue
        name = unicodedata.name(char, "")
        if "ARABIC" in name:
            scripts["arabic"] += 1
        elif "LATIN" in name:
            scripts["latin"] += 1
    total = scripts["arabic"] + scripts["latin"]
    if total < 8:
        return "unknown"
    if scripts["arabic"] / total > 0.3:
        if scripts["latin"] / total > 0.2:
            return "mixed"
        return "ar"
    return latin_language(text)