import json
import logging
from collections.abc import Mapping

from sqlalchemy import select, update

from src.config.database import Session
from src.constants.workflow import RunStatus
from src.domain.project import analyze
from src.models.dataset import Dataset
from src.models.run import Run
from src.services.audit import record
from src.services.training_versions import build_run_version
from src.domain.training_store import ModelVersion
from src.models.training import TrainingModelVersionRecord


def recover_jobs():
    with Session.begin() as session:
        session.execute(update(Run).where(Run.status == RunStatus.RUNNING).values(status=RunStatus.QUEUED))


def claim():
    with Session.begin() as session:
        run = session.scalar(select(Run).where(Run.status == RunStatus.QUEUED)
                             .order_by(Run.id).limit(1).with_for_update(skip_locked=True))
        if run is None:
            return None
        run.status = RunStatus.RUNNING
        dataset = session.get(Dataset, run.dataset_id)
        record(session, 'run.started', run.id)
        return run.id, dataset.rows, run.settings


def execute(job):
    run_id, rows, settings = job[:3]
    result = None
    error_message = None
    pinned_version = None
    try:
        # A completed version row makes a retried/interrupted worker reuse the
        # exact same vocabulary and model instead of recounting shift changes.
        with Session.begin() as session:
            run = session.get(Run, run_id)
            stored_version_id = getattr(run, 'model_version_id', None) if run is not None else None
            if isinstance(stored_version_id, str):
                version_row = session.get(TrainingModelVersionRecord, stored_version_id)
                version_record = getattr(version_row, 'record', None) if version_row is not None else None
                if isinstance(version_record, Mapping):
                    pinned_version = ModelVersion(version_record)
            if pinned_version is None:
                pinned_version = build_run_version(session, run_id, rows, settings)
        result = analyze(rows, settings, model_version=pinned_version)
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except ValueError as error:
        result = None
        error_message = str(error)
    except Exception:
        logging.getLogger(__name__).exception('计算运行 %s 失败', run_id)
        result = None
        error_message = '计算遇到内部错误，请检查台账后重试。'
    with Session.begin() as session:
        run = session.get(Run, run_id)
        run.status = RunStatus.FAILED if error_message is not None else RunStatus.COMPLETED
        run.result = result
        run.error = error_message
        if pinned_version is not None:
            run.model_version_id = pinned_version.version_id
            run.training_shift_ids = list(pinned_version.shift_ids)
        record(session, 'run.' + run.status, run.id)
