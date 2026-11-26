"""Persist count-only training shifts and pin each run to one model version."""

from __future__ import annotations

from collections.abc import Mapping

from sqlalchemy import select

from src.domain.classifier import fit_routing_model_from_counts
from src.domain.project import parse_settings
from src.domain.records import normalize_rows
from src.domain.training_store import ModelVersion, build_shift_counts, model_version_record
from src.models.training import TrainingModelVersionRecord, TrainingShiftCount
from src.utils.time import utc_stamp


def run_version_id(run_id: int | str, alpha: float) -> str:
    return f"run-{run_id}-alpha-{float(alpha):g}"


def build_run_version(session, run_id, rows, settings) -> ModelVersion:
    """Return the idempotent pinned version for a run, creating it once."""
    options = parse_settings(settings or {})
    alpha = options["alpha"]
    version_id = run_version_id(run_id, alpha)
    existing = session.get(TrainingModelVersionRecord, version_id)
    existing_record = getattr(existing, "record", None) if existing is not None else None
    if isinstance(existing_record, Mapping):
        return ModelVersion(existing_record)

    normalized = normalize_rows(rows)
    shifts: dict[str, list[dict]] = {}
    for row in normalized:
        if row["split"] == "train":
            shifts.setdefault(row["shift_id"], []).append(row)

    shift_records = []
    revisions = {}
    for shift_id in sorted(shifts):
        record = build_shift_counts(shifts[shift_id], shift_id=shift_id)
        shift_records.append(record)
        revisions[shift_id] = record["revision"]
        session.merge(TrainingShiftCount(
            shift_id=shift_id,
            revision=record["revision"],
            record=record,
            updated_at=utc_stamp(),
        ))

    tickets = [ticket for record in shift_records for ticket in record["tickets"]]
    model = fit_routing_model_from_counts(
        tickets,
        alpha,
        training_shift_ids=[record["shift_id"] for record in shift_records],
        version_id=version_id,
        metadata={"alpha": alpha, "run_id": run_id},
    )
    record = model_version_record(
        model, alpha=alpha, shift_revisions=revisions, version_id=version_id,
    )
    record["run_id"] = run_id
    session.merge(TrainingModelVersionRecord(
        version_id=version_id,
        alpha=alpha,
        training_shift_ids=record["shift_ids"],
        record=record,
        created_at=utc_stamp(),
    ))

    # If the run row is already available in this session, pin provenance there too.
    try:
        from src.models.run import Run

        run = session.get(Run, run_id)
        if run is not None:
            run.model_version_id = version_id
            run.training_shift_ids = record["shift_ids"]
    except Exception:
        # The version row remains the source of truth when callers use fake run IDs.
        pass
    return ModelVersion(record)


def get_run_version(session, run_id, settings) -> ModelVersion | None:
    alpha = parse_settings(settings or {})["alpha"]
    row = session.get(TrainingModelVersionRecord, run_version_id(run_id, alpha))
    return ModelVersion(row.record) if row is not None else None


def latest_stored_shifts(session) -> list[dict]:
    rows = session.scalars(select(TrainingShiftCount).order_by(TrainingShiftCount.shift_id)).all()
    return [row.record for row in rows]
