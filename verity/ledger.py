"""Persistent record of every strategy tried and every look at the holdout.

Selection bias comes from forgetting failures. Trials are keyed on the dataset's
content hash, so renaming a dataset or restarting the process does not reset the
count.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    dataset TEXT NOT NULL, trial_id TEXT NOT NULL, signal TEXT NOT NULL, config TEXT NOT NULL,
    source TEXT NOT NULL, created TEXT NOT NULL, sharpe REAL NOT NULL, metrics TEXT NOT NULL,
    returns BLOB NOT NULL, PRIMARY KEY (dataset, trial_id));
CREATE TABLE IF NOT EXISTS holdout (
    dataset TEXT NOT NULL, trial_id TEXT NOT NULL, look INTEGER NOT NULL, created TEXT NOT NULL,
    result TEXT NOT NULL, PRIMARY KEY (dataset, trial_id));
"""


def trial_key(signal: str, config: dict) -> str:
    return hashlib.sha256(json.dumps([signal, config], sort_keys=True).encode()).hexdigest()[:12]


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def record(self, dataset: str, signal: str, config: dict, sharpe: float, metrics: dict,
               returns: np.ndarray, source: str) -> tuple[str, bool]:
        """Returns (trial_id, is_new). Repeating an identical trial is not a new trial."""
        tid = trial_key(signal, config)
        with self._db() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO trials VALUES (?,?,?,?,?,?,?,?,?)",
                (dataset, tid, signal, json.dumps(config, sort_keys=True), source,
                 datetime.now(timezone.utc).isoformat(timespec="seconds"), sharpe, json.dumps(metrics),
                 zlib.compress(np.asarray(returns, dtype="<f8").tobytes())))
            return tid, cur.rowcount == 1

    def trials(self, dataset: str) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT trial_id, signal, config, source, created, sharpe, metrics FROM trials "
                              "WHERE dataset=? ORDER BY sharpe DESC, trial_id", (dataset,)).fetchall()
        return [{**dict(r), "config": json.loads(r["config"]), "metrics": json.loads(r["metrics"])} for r in rows]

    def get(self, dataset: str, trial_id: str) -> Optional[dict]:
        with self._db() as db:
            r = db.execute("SELECT trial_id, signal, config, source FROM trials WHERE dataset=? AND trial_id=?",
                           (dataset, trial_id)).fetchone()
        return {**dict(r), "config": json.loads(r["config"])} if r else None

    def count(self, dataset: str) -> int:
        with self._db() as db:
            return int(db.execute("SELECT COUNT(*) FROM trials WHERE dataset=?", (dataset,)).fetchone()[0])

    def matrix(self, dataset: str) -> tuple[list[str], np.ndarray]:
        """(trial ids, development returns with one column per trial)."""
        with self._db() as db:
            rows = db.execute("SELECT trial_id, returns FROM trials WHERE dataset=? ORDER BY trial_id",
                              (dataset,)).fetchall()
        if not rows:
            return [], np.empty((0, 0))
        return [r[0] for r in rows], np.column_stack(
            [np.frombuffer(zlib.decompress(r[1]), dtype="<f8") for r in rows])

    def looks(self, dataset: str) -> int:
        with self._db() as db:
            return int(db.execute("SELECT COUNT(*) FROM holdout WHERE dataset=?", (dataset,)).fetchone()[0])

    def holdout_result(self, dataset: str, trial_id: str) -> Optional[dict]:
        with self._db() as db:
            r = db.execute("SELECT look, result FROM holdout WHERE dataset=? AND trial_id=?",
                           (dataset, trial_id)).fetchone()
        return {**json.loads(r["result"]), "look": r["look"]} if r else None

    def open_holdout(self, dataset: str, trial_id: str, result: dict) -> dict:
        """Spend one look. The first look at a strategy is the only one that counts."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            look = db.execute("SELECT COUNT(*) FROM holdout WHERE dataset=?", (dataset,)).fetchone()[0] + 1
            db.execute("INSERT OR IGNORE INTO holdout VALUES (?,?,?,?,?)",
                       (dataset, trial_id, look, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        json.dumps(result)))
        return self.holdout_result(dataset, trial_id)  # type: ignore[return-value]
