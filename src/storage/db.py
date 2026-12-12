"""Persistence of experiment runs and prediction requests (SQLAlchemy).

Defaults to a local SQLite file; set ``DATABASE_URL`` to a PostgreSQL URL
(e.g. ``postgresql+psycopg://user:pass@db:5432/dfai``) to use PostgreSQL.

Experiment runs are written by ``scripts/run_experiments.py``. A fresh database
(e.g. a new PostgreSQL container) is filled from the versioned result files
with ``sync_runs_from_results`` (``scripts/sync_runs_to_db.py``; the API also
calls it at start-up), so Experiment Tracking is never empty (ISSUE-017).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, delete, func, inspect, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.utils.config import artifacts_dir


class Base(DeclarativeBase):
    pass


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_group: Mapped[str] = mapped_column(String(64), index=True)
    model: Mapped[str] = mapped_column(String(64), index=True)
    origin: Mapped[int] = mapped_column(Integer)
    origin_date: Mapped[str] = mapped_column(String(10))
    split: Mapped[str | None] = mapped_column(String(16), nullable=True)  # validation | test
    horizon: Mapped[int] = mapped_column(Integer)
    n_skus: Mapped[int] = mapped_column(Integer)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    train_time_s: Mapped[float] = mapped_column(Float)
    infer_time_s: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class PredictionRequest(Base):
    __tablename__ = "prediction_requests"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))  # forecast | inventory
    sku: Mapped[str] = mapped_column(String(32), index=True)
    model: Mapped[str] = mapped_column(String(64))
    request: Mapped[dict] = mapped_column(JSON, default=dict)
    result_summary: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def database_url() -> str:
    return os.getenv("DATABASE_URL") or f"sqlite:///{artifacts_dir() / 'dfai.db'}"


_engines: dict[str, Any] = {}


def get_sessionmaker() -> sessionmaker:
    url = database_url()
    if url not in _engines:
        if url.startswith("sqlite:///"):
            from pathlib import Path

            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, future=True, pool_pre_ping=True)
        Base.metadata.create_all(engine)
        _migrate(engine)
        _engines[url] = sessionmaker(bind=engine, expire_on_commit=False)
    return _engines[url]


def _migrate(engine) -> None:
    """Additive schema migrations for databases created by older versions."""
    cols = {c["name"] for c in inspect(engine).get_columns("experiment_runs")}
    if "split" not in cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE experiment_runs ADD COLUMN split VARCHAR(16)"))


def _jsonable(d: dict) -> dict:
    return json.loads(json.dumps(d, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))


def add_experiment_run(**fields: Any) -> int:
    fields["params"] = _jsonable(fields.get("params", {}))
    fields["metrics"] = _jsonable(fields.get("metrics", {}))
    with get_sessionmaker()() as s:
        run = ExperimentRun(**fields)
        s.add(run); s.commit()
        return run.id


def list_experiment_runs(limit: int = 500, run_group: str | None = None) -> list[ExperimentRun]:
    with get_sessionmaker()() as s:
        q = select(ExperimentRun)
        if run_group:
            q = q.where(ExperimentRun.run_group == run_group)
        return list(s.scalars(q.order_by(ExperimentRun.id.desc()).limit(limit)))


def count_runs(run_group: str | None = None) -> int:
    with get_sessionmaker()() as s:
        q = select(func.count(ExperimentRun.id))
        if run_group:
            q = q.where(ExperimentRun.run_group == run_group)
        return int(s.scalar(q) or 0)


def sync_runs_from_results(results_dir, run_group: str, test_origins: list[int] | None = None) -> int:
    """Insert the runs stored in ``results_dir/runs_*.json`` that are not yet in the database.

    Idempotent: a run is identified by (run_group, model, origin). Returns the
    number of inserted rows.
    """
    from pathlib import Path

    files = sorted(Path(results_dir).glob("runs_*.json"))
    if not files:
        return 0
    with get_sessionmaker()() as s:
        existing = set(s.execute(select(ExperimentRun.model, ExperimentRun.origin)
                                 .where(ExperimentRun.run_group == run_group)).all())
        n = 0
        for f in files:
            for r in json.loads(f.read_text()):
                if (r["model"], int(r["origin"])) in existing:
                    continue
                split = r.get("split") or (("test" if int(r["origin"]) in test_origins else "validation") if test_origins else None)
                s.add(ExperimentRun(run_group=run_group, model=r["model"], origin=int(r["origin"]), origin_date=r["origin_date"],
                                    split=split, horizon=int(r["horizon"]), n_skus=int(r["n_skus"]),
                                    params=_jsonable(r.get("params", {})), metrics=_jsonable(r.get("metrics", {})),
                                    train_time_s=float(r["train_time_s"]), infer_time_s=float(r["infer_time_s"])))
                n += 1
        s.commit()
    return n


MAX_PREDICTION_LOGS = int(os.getenv("DFAI_MAX_PREDICTION_LOGS", "5000"))


def log_prediction(kind: str, sku: str, model: str, request: dict, result_summary: dict) -> int:
    """Store a prediction request; keeps at most ``DFAI_MAX_PREDICTION_LOGS`` rows (oldest removed)."""
    with get_sessionmaker()() as s:
        rec = PredictionRequest(kind=kind, sku=sku, model=model, request=_jsonable(request), result_summary=_jsonable(result_summary))
        s.add(rec); s.commit()
        if rec.id % 100 == 0:  # cheap periodic retention
            cutoff = rec.id - MAX_PREDICTION_LOGS
            if cutoff > 0:
                s.execute(delete(PredictionRequest).where(PredictionRequest.id <= cutoff)); s.commit()
        return rec.id


def list_predictions(limit: int = 100) -> list[PredictionRequest]:
    with get_sessionmaker()() as s:
        return list(s.scalars(select(PredictionRequest).order_by(PredictionRequest.id.desc()).limit(limit)))


def session() -> Session:
    return get_sessionmaker()()
