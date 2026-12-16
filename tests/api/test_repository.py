import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from asi_project.api.repository import open_repository
from asi_project.api.schemas import PredictionResponse


def test_sqlite_creates_missing_directory_and_saves_from_worker_threads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database_path = tmp_path / "data" / "predictions.sqlite3"
    result = PredictionResponse(label=1, positive_probability=0.8, model_version="v0")

    with (
        open_repository("sql", "sqlite:///data/predictions.sqlite3") as repository,
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        saves = [
            executor.submit(repository.save, {"Administrative": count}, result)
            for count in range(4)
        ]
        for save in saves:
            save.result()

    assert database_path.is_file()
    with closing(sqlite3.connect(database_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone() == (4,)
