"""Character features that preserve Chinese repair phrases and normalize width variants."""

import unicodedata
from collections import Counter
from collections.abc import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer

from .settings import NGRAM_RANGE


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def character_ngrams(text: str, ngram_range: tuple[int, int] = NGRAM_RANGE) -> Iterable[str]:
    """Yield the same boundary-free character n-grams as the sklearn analyzer."""
    normalized = normalize_text(text)
    min_n, max_n = ngram_range
    for size in range(min_n, max_n + 1):
        if len(normalized) < size:
            continue
        for index in range(len(normalized) - size + 1):
            yield normalized[index:index + size]


def character_counts(text: str, ngram_range: tuple[int, int] = NGRAM_RANGE) -> Counter[str]:
    """Return raw character-fragment occurrence counts for one ticket."""
    return Counter(character_ngrams(text, ngram_range))


# Common domain-language aliases used by incremental shift stores.
ngram_counts = character_counts
extract_ngrams = character_ngrams
extract_character_ngrams = character_ngrams
iter_ngrams = character_ngrams
count_characters = character_counts
extract_character_counts = character_counts
get_character_counts = character_counts
compute_character_counts = character_counts


def character_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char",
        preprocessor=normalize_text,
        ngram_range=NGRAM_RANGE,
        smooth_idf=True,
        sublinear_tf=True,
        norm="l2",
    )


_LAZY_TRAINING_NAMES = {
    "build_shift_counts", "ShiftCounts", "VersionedTrainingStore", "ShiftCountStore",
}


def __getattr__(name):
    if name in _LAZY_TRAINING_NAMES:
        from .training_store import ShiftCountStore, ShiftCounts, VersionedTrainingStore, build_shift_counts
        return {
            "build_shift_counts": build_shift_counts,
            "ShiftCounts": ShiftCounts,
            "VersionedTrainingStore": VersionedTrainingStore,
            "ShiftCountStore": ShiftCountStore,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
