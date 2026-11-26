"""Compatibility import path for incremental training-shift storage."""

from .training_store import (  # noqa: F401
    CharacterCountStore,
    IncrementalTrainingStore,
    ModelVersion,
    ModelVersionStore,
    ShiftCountStore,
    ShiftCounts,
    ShiftStore,
    TrainingRegistry,
    TrainingStore,
    TrainingUpdater,
    VersionedTrainingStore,
    build_shift_counts,
    character_counts,
    create_shift_counts,
    model_version_record,
    stable_fingerprint,
)


def fit_incremental_model(shifts, alpha: float = 1.0, **kwargs):
    """Build a model from shift records without reading original messages."""
    tickets = []
    shift_ids = []
    for shift in shifts:
        record = shift.record if isinstance(shift, ShiftCounts) else build_shift_counts(shift)
        shift_ids.append(record["shift_id"])
        tickets.extend(record["tickets"])
    from .classifier import fit_routing_model_from_counts

    return fit_routing_model_from_counts(tickets, alpha, training_shift_ids=shift_ids, **kwargs)


fit_model_from_shift_counts = fit_incremental_model
incremental_fit = fit_incremental_model


def __getattr__(name):
    from . import training_store

    return training_store.__getattr__(name)
