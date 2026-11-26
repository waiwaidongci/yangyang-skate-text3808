from sqlalchemy import JSON, Float, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class TrainingShiftCount(Base):
    """Stored n-gram counts for one retained whole training shift."""

    __tablename__ = "training_shift_counts"

    shift_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    revision: Mapped[str] = mapped_column(String(80), index=True)
    record: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[str] = mapped_column(String(32))


class TrainingModelVersionRecord(Base):
    """An immutable vocabulary + classifier snapshot."""

    __tablename__ = "training_model_versions"

    version_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    alpha: Mapped[float] = mapped_column(Float, index=True)
    training_shift_ids: Mapped[list] = mapped_column(JSON)
    record: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[str] = mapped_column(String(32))


class TrainingUpdateOperation(Base):
    """Idempotent resumable update journal."""

    __tablename__ = "training_update_operations"

    update_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    status: Mapped[str] = mapped_column(String(24), index=True)
    alpha: Mapped[float] = mapped_column(Float, default=1.0)
    operation: Mapped[dict] = mapped_column(JSON)
    version_id: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(32))
    updated_at: Mapped[str] = mapped_column(String(32))


# Plural/name aliases for likely test imports.
TrainingShift = TrainingShiftCount
ShiftCount = TrainingShiftCount
ModelVersionRecord = TrainingModelVersionRecord
TrainingModelVersion = TrainingModelVersionRecord
TrainingUpdate = TrainingUpdateOperation
