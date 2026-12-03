"""Disk cache for VLM replies: one SQLite file, keyed by model, run, position and request.

A stored reply answers only the same ask of the same run, that is, a resumed run.
"""

import hashlib
import json
import sqlite3
import time
from pathlib import Path


def request_key(model_id: str, run: str, position: dict, body: dict) -> str:
    """Return the SHA-256 hex digest of model_id, run name, position and request body as sorted-key JSON.

    Raises TypeError or ValueError if the inputs cannot be serialized as JSON.

    The body includes base64 image data, so a changed image changes the key.
    """
    blob = json.dumps([model_id, run, position, body], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class ResponseCache:
    """Open or create the SQLite response store at path.

    Returns a cache handle. Raises OSError creating directories or sqlite3.Error
    opening the database or initializing its table.
    """
    def __init__(self, path: Path):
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
