"""Журнал запросов Flask в logs/requests.db."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = (
    "created_at",
    "request_id",
    "features_json",
    "model_name",
    "model_version",
    "stage",
    "prediction",
    "probability",
    "model_slot",
    "request_kind",
)


class RequestLogger:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    prediction INTEGER NOT NULL,
                    probability REAL NOT NULL
                )
                """
            )
            existing = {
                row[1]
                for row in connection.execute("PRAGMA table_info(requests)").fetchall()
            }
            if "model_slot" not in existing:
                connection.execute("ALTER TABLE requests ADD COLUMN model_slot TEXT")
            if "request_kind" not in existing:
                connection.execute("ALTER TABLE requests ADD COLUMN request_kind TEXT")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def write(self, record: dict) -> None:
        features = json.dumps(record["features"], ensure_ascii=False, sort_keys=True)
        created_at = record.get("created_at") or datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO requests (
                    created_at, request_id, features_json, model_name,
                    model_version, stage, prediction, probability,
                    model_slot, request_kind
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    record["request_id"],
                    features,
                    record["model_name"],
                    str(record["model_version"]),
                    record["stage"],
                    int(record["prediction"]),
                    float(record["probability"]),
                    record.get("model_slot"),
                    record.get("request_kind") or "unspecified",
                ),
            )

    def rows(self) -> list[dict]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            available = {
                row[1]
                for row in connection.execute("PRAGMA table_info(requests)").fetchall()
            }
            selected = [column for column in COLUMNS if column in available]
            fetched = connection.execute(
                f"SELECT {', '.join(selected)} FROM requests ORDER BY id"
            ).fetchall()
        result = []
        for row in fetched:
            item = {column: row[column] for column in selected}
            item["features"] = json.loads(item.pop("features_json"))
            result.append(item)
        return result
