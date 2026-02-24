from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class TraceEvent:
    ts: float
    epoch: int
    user_id: str
    qid: str
    question: str
    retrieved_docs: List[str]
    answer: str
    reference: str
    metrics: Dict[str, float]
    meta: Dict[str, Any]


class SqliteTraceStore:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS traces(
              ts REAL,
              epoch INTEGER,
              user_id TEXT,
              qid TEXT,
              question TEXT,
              retrieved_docs_json TEXT,
              answer TEXT,
              reference TEXT,
              metrics_json TEXT,
              meta_json TEXT
            )
            """
        )
        self.conn.commit()

    def append(self, ev: TraceEvent) -> None:
        self.conn.execute(
            "INSERT INTO traces VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                ev.ts,
                ev.epoch,
                ev.user_id,
                ev.qid,
                ev.question,
                json.dumps(ev.retrieved_docs),
                ev.answer,
                ev.reference,
                json.dumps(ev.metrics),
                json.dumps(ev.meta),
            ),
        )
        self.conn.commit()

    def fetch_recent(self, user_id: str, limit: int) -> List[TraceEvent]:
        cur = self.conn.execute(
            """
            SELECT ts, epoch, user_id, qid, question, retrieved_docs_json, answer, reference, metrics_json, meta_json
            FROM traces
            WHERE user_id=?
            ORDER BY ts DESC
            LIMIT ?
            """,
            (user_id, limit),
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def list_users(self) -> List[str]:
        cur = self.conn.execute("SELECT DISTINCT user_id FROM traces")
        return [row[0] for row in cur.fetchall()]

    def _row_to_event(self, row: tuple[Any, ...]) -> TraceEvent:
        return TraceEvent(
            ts=row[0],
            epoch=row[1],
            user_id=row[2],
            qid=row[3],
            question=row[4],
            retrieved_docs=json.loads(row[5]),
            answer=row[6],
            reference=row[7],
            metrics=json.loads(row[8]),
            meta=json.loads(row[9]),
        )


class MemoryStore:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory(
              user_id TEXT,
              mem_type TEXT,
              ts REAL,
              epoch INTEGER,
              content TEXT
            )
            """
        )
        self.conn.commit()

    def put(self, user_id: str, mem_type: str, content: str, epoch: int) -> None:
        self.conn.execute(
            "INSERT INTO memory VALUES (?,?,?,?,?)",
            (user_id, mem_type, time.time(), epoch, content),
        )
        self.conn.commit()

    def get_latest(self, user_id: str, mem_type: str, limit: int = 1) -> List[str]:
        cur = self.conn.execute(
            """
            SELECT content FROM memory
            WHERE user_id=? AND mem_type=?
            ORDER BY ts DESC
            LIMIT ?
            """,
            (user_id, mem_type, limit),
        )
        return [row[0] for row in cur.fetchall()]

