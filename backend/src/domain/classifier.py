"""Fit a frozen historical ComplementNB model and produce per-ticket routing evidence."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import ComplementNB

from .features import character_counts
from .settings import NGRAM_RANGE, STATIONS


@dataclass(frozen=True)
class Prediction:
    ticket: dict
    label: str
    probabilities: dict[str, float]
    gap: float
    matched_ngrams: int
    manual_reason: str | None

    @property
    def confidence(self) -> float:
        return self.probabilities[self.label]

    @property
    def station(self) -> str:
        from .settings import MANUAL_STATION

        return MANUAL_STATION if self.manual_reason else STATIONS[self.label]

    @property
    def character_hits(self) -> int:
        return self.matched_ngrams

    @property
    def hit_count(self) -> int:
        return self.matched_ngrams

    @property
    def matches(self) -> int:
        return self.matched_ngrams

    @property
    def matched_count(self) -> int:
        return self.matched_ngrams

    @property
    def ngram_hits(self) -> int:
        return self.matched_ngrams

    @property
    def scores(self) -> dict[str, float]:
        return self.probabilities


class CountFeatureVectorizer:
    """TF-IDF pipeline backed by a fixed vocabulary and stored n-gram counts."""

    def __init__(
        self,
        vocabulary: Mapping[str, int],
        transformer: TfidfTransformer,
        *,
        ngram_range: tuple[int, int] = NGRAM_RANGE,
    ) -> None:
        # Store a plain dict so JSON/introspection consumers see the usual sklearn shape.
        self.vocabulary_ = dict(vocabulary)
        self.transformer = transformer
        self.ngram_range = ngram_range

    @property
    def idf_(self) -> np.ndarray:
        return self.transformer.idf_

    def count_matrix(self, messages: Sequence[str | Mapping]) -> csr_matrix:
        rows: list[int] = []
        columns: list[int] = []
        values: list[int] = []
        for row_index, message in enumerate(messages):
            if isinstance(message, Mapping):
                counts_value = None
                for key in ("counts", "character_counts", "ngram_counts", "char_counts", "token_counts"):
                    if message.get(key) is not None:
                        counts_value = message[key]
                        break
                if counts_value is None and "message" in message:
                    counts = character_counts(message["message"], self.ngram_range)
                else:
                    counts = counts_value if counts_value is not None else message
            else:
                counts = character_counts(message, self.ngram_range)
            for ngram, count in counts.items():
                column = self.vocabulary_.get(ngram)
                if column is not None and count:
                    rows.append(row_index)
                    columns.append(column)
                    values.append(int(count))
        return csr_matrix(
            (np.asarray(values, dtype=np.float64), (rows, columns)),
            shape=(len(messages), len(self.vocabulary_)),
            dtype=np.float64,
        )

    def transform(self, raw_documents: Sequence[str | Mapping]):
        return self.transformer.transform(self.count_matrix(raw_documents))

    def get_feature_names_out(self) -> np.ndarray:
        names = np.empty(len(self.vocabulary_), dtype=object)
        for term, index in self.vocabulary_.items():
            names[index] = term
        return names


@dataclass(frozen=True)
class RoutingModel:
    vectorizer: CountFeatureVectorizer | object
    classifier: ComplementNB
    training_counts: Counter
    baseline_label: str
    training_shift_ids: tuple[str, ...] = ()
    version_id: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def vocabulary_size(self) -> int:
        return len(self.vectorizer.vocabulary_)

    @property
    def shift_ids(self) -> tuple[str, ...]:
        return tuple(self.training_shift_ids)

    def score(self, rows: list[dict], threshold: float) -> list[Prediction]:
        if not rows:
            return []
        matrix = self.vectorizer.transform([ticket["message"] for ticket in rows])
        predictions = []
        for ticket, values, matches in zip(
            rows, self.classifier.predict_proba(matrix), matrix.getnnz(axis=1), strict=True,
        ):
            scores = {str(label): float(value) for label, value in zip(self.classifier.classes_, values, strict=True)}
            predictions.append(build_prediction(ticket, scores, int(matches), self.baseline_label, threshold))
        return predictions

    def predict_proba(self, rows: Sequence[str | dict]):
        matrix = self.vectorizer.transform(rows)
        return self.classifier.predict_proba(matrix)

    def predict(self, rows: list[dict], threshold: float = 0.70) -> list[Prediction]:
        return self.score(rows, threshold)


def build_prediction(
    ticket: dict,
    scores: Mapping[str, float],
    matched_ngrams: int,
    baseline_label: str,
    threshold: float,
) -> Prediction:
    scores = {str(label): float(score) for label, score in scores.items()}
    ranked = sorted(scores, key=lambda label: (-scores[label], label))
    gap = scores[ranked[0]] - scores[ranked[1]] if len(ranked) > 1 else 0.0
    label = ranked[0] if matched_ngrams else baseline_label
    reason = None
    if matched_ngrams == 0:
        reason = "未命中历史字符片段"
    elif gap <= 1e-12:
        reason = "最高两类分数并列"
    elif scores[label] < threshold:
        reason = "未达到自动分站置信线"
    return Prediction(ticket, label, dict(scores), gap, matched_ngrams, reason)


def normalise_ticket_counts(tickets: Sequence[Mapping]) -> list[dict]:
    """Accept raw rows or previously stored per-ticket character counts."""
    normalised = []
    for position, ticket in enumerate(tickets):
        if not isinstance(ticket, Mapping):
            raise TypeError("训练工单的字符计数须为对象。")
        counts_value = None
        for key in (
            "character_counts", "ngram_counts", "char_counts", "token_counts",
            "term_counts", "character_count", "ngram_count", "counts", "fragments",
        ):
            if key in ticket and ticket[key] is not None:
                counts_value = ticket[key]
                break
        if counts_value is None:
            if "message" not in ticket:
                raise ValueError("保留训练班缺少已存字符计数。")
            counts_value = character_counts(ticket["message"])
        if isinstance(counts_value, Counter):
            counts = dict(counts_value)
        elif isinstance(counts_value, Mapping):
            counts = dict(counts_value)
        else:
            raise TypeError("字符计数须为片段到次数的映射。")
        shift_id = ticket.get("shift_id") or ticket.get("shift") or ticket.get("batch_id") or ""
        ticket_id = (ticket.get("id") or ticket.get("ticket_id") or ticket.get("uuid")
                     or ticket.get("name") or f"count-{position}")
        label = (ticket.get("fault_label") or ticket.get("label") or ticket.get("category")
                 or ticket.get("target") or ticket.get("true_label"))
        normalised.append({
            "id": str(ticket_id),
            "shift_id": str(shift_id),
            "fault_label": str(label) if label is not None else None,
            "counts": {str(ngram): int(count) for ngram, count in counts.items() if int(count) != 0},
        })
    return normalised


def fit_routing_model_from_counts(
    tickets: Sequence[Mapping],
    alpha: float,
    *,
    training_shift_ids: Sequence[str] | None = None,
    version_id: str | None = None,
    metadata: Mapping | None = None,
) -> RoutingModel:
    stored_tickets = normalise_ticket_counts(tickets)
    # Stable ID order mirrors project.analyze's from-scratch sorted-row path.
    stored_tickets.sort(key=lambda ticket: ticket["id"])
    vocabulary_terms = sorted({
        ngram for ticket in stored_tickets for ngram in ticket["counts"]
    })
    vocabulary = {term: index for index, term in enumerate(vocabulary_terms)}

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    labels: list[str] = []
    for row_index, ticket in enumerate(stored_tickets):
        labels.append(ticket["fault_label"])
        for ngram, count in ticket["counts"].items():
            column = vocabulary.get(ngram)
            if column is not None:
                rows.append(row_index)
                columns.append(column)
                values.append(float(count))
    count_matrix = csr_matrix(
        (np.asarray(values, dtype=np.float64), (rows, columns)),
        shape=(len(stored_tickets), len(vocabulary)),
        dtype=np.float64,
    )
    transformer = TfidfTransformer(norm="l2", smooth_idf=True, sublinear_tf=True)
    matrix = transformer.fit_transform(count_matrix)
    classifier = ComplementNB(alpha=alpha, norm=False).fit(matrix, labels)
    training_counts = Counter(labels)
    baseline_label = min(training_counts, key=lambda label: (-training_counts[label], label))
    if training_shift_ids is None:
        shift_ids = tuple(sorted({ticket["shift_id"] for ticket in stored_tickets if ticket["shift_id"]}))
    else:
        shift_ids = tuple(sorted(str(shift_id) for shift_id in training_shift_ids))
    vectorizer = CountFeatureVectorizer(vocabulary, transformer)
    return RoutingModel(
        vectorizer=vectorizer,
        classifier=classifier,
        training_counts=training_counts,
        baseline_label=baseline_label,
        training_shift_ids=shift_ids,
        version_id=version_id,
        metadata=dict(metadata or {}),
    )


def fit_routing_model(train: list[dict], alpha: float) -> RoutingModel:
    shift_ids = sorted({ticket["shift_id"] for ticket in train if ticket.get("shift_id")})
    # normalise_ticket_counts uses previously stored counts when present, otherwise
    # derives the same raw n-gram counts from message.
    return fit_routing_model_from_counts(train, alpha, training_shift_ids=shift_ids)


fit_incremental = fit_routing_model_from_counts
fit_from_character_counts = fit_routing_model_from_counts
build_model_from_counts = fit_routing_model_from_counts
incremental_fit = fit_routing_model_from_counts
