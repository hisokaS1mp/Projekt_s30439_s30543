from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import JSON, DateTime, Engine, create_engine, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from asi_project.api.schemas import PersistenceMode, PredictionResponse


class PredictionRepository(Protocol):
    def save(self, payload: dict[str, Any], result: PredictionResponse) -> None: ...


class DisabledPredictionRepository:
    def save(self, payload: dict[str, Any], result: PredictionResponse) -> None:
        pass


class Base(DeclarativeBase):
    pass


class PredictionRow(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    label: Mapped[int]
    positive_probability: Mapped[float]
    model_version: Mapped[str]


class SqlPredictionRepository:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def save(self, payload: dict[str, Any], result: PredictionResponse) -> None:
        with Session(self.engine) as session, session.begin():
            session.add(
                PredictionRow(
                    created_at=datetime.now(UTC),
                    payload=payload,
                    label=result.label,
                    positive_probability=result.positive_probability,
                    model_version=result.model_version,
                )
            )


@contextmanager
def open_repository(mode: PersistenceMode, database_url: str) -> Iterator[PredictionRepository]:
    if mode == "disabled":
        yield DisabledPredictionRepository()
        return

    url = make_url(database_url)
    connect_args = {}
    if url.get_backend_name() == "sqlite":
        database = url.database
        if not database or database == ":memory:" or url.query.get("mode") == "memory":
            raise ValueError("Tryb sql wymaga adresu pliku SQLite w DATABASE_URL.")

        # Adres file: jest interpretowany przez SQLite, a nie przez pathlib.
        if not database.startswith("file:"):
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        connect_args["check_same_thread"] = False

    engine = create_engine(url, connect_args=connect_args)
    try:
        Base.metadata.create_all(engine)
        yield SqlPredictionRepository(engine)
    finally:
        engine.dispose()
