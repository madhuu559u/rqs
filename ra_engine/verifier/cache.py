"""SQLite-backed cache for LLM verifier responses.

Keyed by note_hash (SHA-256 of note text + candidate codes).
Thread-safe, lightweight, with hit/miss statistics.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ra_engine.verifier.schemas import LLMVerifierResponse

logger = logging.getLogger(__name__)


class VerifierCache:
    """Persistent cache for LLM verifier responses backed by SQLite."""

    def __init__(self, cache_dir: str = "data/cache") -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._cache_dir / "verifier_cache.db"
        self._hit_count = 0
        self._miss_count = 0
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()
        logger.info("VerifierCache initialized at %s", self._db_path)

    # ── public API ───────────────────────────────────────────────

    def get(self, note_hash: str) -> LLMVerifierResponse | None:
        """Retrieve a cached response by note hash.

        Returns None on cache miss.
        """
        cursor = self._conn.execute(
            "SELECT response_json FROM verifier_cache WHERE note_hash = ?",
            (note_hash,),
        )
        row = cursor.fetchone()
        if row is None:
            self._miss_count += 1
            logger.debug("Cache MISS for hash %s", note_hash[:16])
            return None

        self._hit_count += 1
        logger.debug("Cache HIT for hash %s", note_hash[:16])
        try:
            payload = json.loads(row[0])
            response = LLMVerifierResponse.model_validate(payload)
            response.cached = True
            return response
        except (json.JSONDecodeError, Exception) as exc:
            logger.warning(
                "Corrupt cache entry for hash %s, evicting: %s",
                note_hash[:16],
                exc,
            )
            self._conn.execute(
                "DELETE FROM verifier_cache WHERE note_hash = ?",
                (note_hash,),
            )
            self._conn.commit()
            return None

    def put(
        self,
        note_hash: str,
        response: LLMVerifierResponse,
    ) -> None:
        """Store a verifier response in the cache."""
        response_json = response.model_dump_json()
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO verifier_cache
                (note_hash, response_json, created_at, model)
            VALUES (?, ?, ?, ?)
            """,
            (note_hash, response_json, now, response.model_used),
        )
        self._conn.commit()
        logger.debug("Cached response for hash %s", note_hash[:16])

    def clear(self) -> None:
        """Delete all cached entries."""
        self._conn.execute("DELETE FROM verifier_cache")
        self._conn.commit()
        self._hit_count = 0
        self._miss_count = 0
        logger.info("Cache cleared")

    def stats(self) -> dict:
        """Return cache statistics."""
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM verifier_cache",
        )
        total_entries = cursor.fetchone()[0]
        return {
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "total_entries": total_entries,
            "hit_rate": (
                self._hit_count / (self._hit_count + self._miss_count)
                if (self._hit_count + self._miss_count) > 0
                else 0.0
            ),
            "db_path": str(self._db_path),
        }

    # ── internals ────────────────────────────────────────────────

    def _init_db(self) -> None:
        """Create the cache table if it does not exist."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS verifier_cache (
                note_hash  TEXT PRIMARY KEY,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                model      TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()

    def __del__(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
