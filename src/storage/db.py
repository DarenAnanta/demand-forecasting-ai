"""Persistence of experiment runs and prediction requests (SQLAlchemy).

Defaults to a local SQLite file; set ``DATABASE_URL`` to a PostgreSQL URL
(e.g. ``postgresql+psycopg://user:pass@db:5432/dfai``) to use PostgreSQL.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, select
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
        engine = create_engine(url, future=True)
        Base.metadata.create_all(engine)
        _engines[url] = sessionmaker(bind=engine, expire_on_commit=False)
    return _engines[url]


def _jsonable(d: dict) -> dict:
    return json.loads(json.dumps(d, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))


def add_experiment_run(**fields: Any) -> int:
    fields["params"] = _jsonable(fields.get("params", {}))
    fields["metrics"] = _jsonable(fields.get("metrics", {}))
    with get_sessionmaker()() as s:
        run = ExperimentRun(**fields)
        s.add(run); s.commit()
        return run.id


def list_experiment_runs(limit: int = 500) -> list[ExperimentRun]:
    with get_sessionmaker()() as s:
        return list(s.scalars(select(ExperimentRun).order_by(ExperimentRun.id.desc()).limit(limit)))


def log_prediction(kind: str, sku: str, model: str, request: dict, result_summary: dict) -> int:
    with get_sessionmaker()() as s:
        rec = PredictionRequest(kind=kind, sku=sku, model=model, request=_jsonable(request), result_summary=_jsonable(result_summary))
        s.add(rec); s.commit()
        return rec.id


def list_predictions(limit: int = 100) -> list[PredictionRequest]:
    with get_sessionmaker()() as s:
        return list(s.scalars(select(PredictionRequest).order_by(PredictionRequest.id.desc()).limit(limit)))


def session() -> Session:
    return get_sessionmaker()()
