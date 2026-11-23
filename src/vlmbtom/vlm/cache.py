"""Disk cache for VLM responses: one SQLite file, keyed by a request hash."""

import hashlib
import json
import sqlite3
import time
from pathlib import Path


def request_key(model_id: str, body: dict) -> str:
    """Return the SHA-256 hex digest of model_id and request body.

    Raises TypeError or ValueError if the inputs cannot be serialized as JSON.

    The body includes base64 image data, so a changed image changes the key.
    """
    blob = json.dumps([model_id, body], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class ResponseCache:
    """Open the SQLite response store at path. readonly requires an existing database.

    Returns a cache handle. Raises OSError creating directories or sqlite3.Error
    opening the database or initializing its table.
    """
    def __init__(self, path: Path, readonly: bool):
        if readonly:
            self._db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses ("
            "key TEXT PRIMARY KEY, model TEXT, "
            "response TEXT NOT NULL, created REAL)"
        )
        self._db.commit()

    def get(self, key: str) -> dict | None:
        """Return the decoded response for key or None on a miss. Raises sqlite3.Error on lookup failure or ValueError for invalid JSON."""
        row = self._db.execute(
            "SELECT response FROM responses WHERE key = ?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, model_id: str, response: dict) -> None:
        """Store response under request key with model_id, preserving the first reply.

        Returns None. Raises sqlite3.Error on write failure or TypeError or
        ValueError if response cannot be serialized.
        """
        self._db.execute(
            "INSERT OR IGNORE INTO responses VALUES (?, ?, ?, ?)",
            (key, model_id, json.dumps(response, ensure_ascii=False), time.time()),
        )
        self._db.commit()
