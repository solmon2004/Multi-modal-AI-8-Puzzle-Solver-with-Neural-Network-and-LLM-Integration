"""SQLite disk cache for Gemini calls keyed by prompt and media hashes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class GeminiCache:
    """Thread-safe lightweight SQLite response cache avoiding redundant API usage."""

    def __init__(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = cache_dir / "responses.sqlite3"
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    operation TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def build_key(operation: str, model: str, prompt: str, media_bytes: bytes = b"") -> str:
        digest = hashlib.sha256()
        digest.update(operation.encode("utf-8"))
        digest.update(b"|")
        digest.update(model.encode("utf-8"))
        digest.update(b"|")
        digest.update(prompt.encode("utf-8"))
        if media_bytes:
            digest.update(b"|")
            digest.update(hashlib.sha256(media_bytes).digest())
        return digest.hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT payload FROM cache WHERE key = ?", (key,)).fetchone()
        if not row:
            return None
        try:
            data = json.loads(row[0])
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def set(self, key: str, operation: str, payload: dict[str, Any]) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache (key, operation, payload, created_at) VALUES (?, ?, ?, ?)",
                (key, operation, json.dumps(payload), time.time()),
            )
            conn.commit()
