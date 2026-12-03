"""Long-term memory, conversation history and long-running tasks.

Everything stored here is evidence-backed: a memory entry keeps the document and
the location it came from, so a later answer can cite the original text instead
of repeating an unverifiable paraphrase. Facts are extracted from claims that
already passed the citation check, so memory inherits that guarantee.

The store lives in its own SQLite file next to the library so that the (large)
document index is never bloated or vacuumed by conversation data.
"""

import json
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL,
    created INTEGER NOT NULL, updated INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS memory_docs (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,                  -- 'message' (a turn) or 'fact' (a verified statement)
    conversation_id INTEGER,
    role TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    citations TEXT NOT NULL DEFAULT '[]',-- JSON: [{path, location, snippet}]
    source_path TEXT NOT NULL DEFAULT '',
    source_location TEXT NOT NULL DEFAULT '',
    quote TEXT NOT NULL DEFAULT '',
    vector BLOB,
    created INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS memory_by_conversation ON memory_docs(conversation_id);
CREATE INDEX IF NOT EXISTS memory_by_kind ON memory_docs(kind);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(content, content_rowid UNINDEXED);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, goal TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',   -- running | paused | done
    steps TEXT NOT NULL DEFAULT '[]',          -- JSON: [{question, status, answer, citations}]
    findings TEXT NOT NULL DEFAULT '[]',       -- JSON: [{text, path, location, quote}]
    created INTEGER NOT NULL, updated INTEGER NOT NULL);
"""


def _terms(text):
    """The same tokenisation the document index uses, so both can be searched alike."""
    from library import _terms as library_terms
    return library_terms(text)


def _indexed(text):
    """The tokens written into the FTS table: one column, space separated."""
    return " ".join(dict.fromkeys(_terms(text)))


class Memory:
    """Conversations, facts and tasks. Safe to use from several threads."""

    def __init__(self, db_path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    # ---- conversations ----------------------------------------------------

    def start_conversation(self, title=""):
        now = int(time.time())
        with self.lock, closing(self._connect()) as db:
            with db:
                cursor = db.execute("INSERT INTO conversations(title,created,updated) VALUES (?,?,?)",
                                    (title or "新对话", now, now))
                return cursor.lastrowid

    def conversations(self, limit=50):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id,title,created,updated FROM conversations "
                              "ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()
            counts = dict(db.execute("SELECT conversation_id, count(*) FROM memory_docs "
                                     "WHERE kind='message' GROUP BY conversation_id").fetchall())
        return [{"id": row[0], "title": row[1], "created": row[2], "updated": row[3],
                 "messages": counts.get(row[0], 0)} for row in rows]

    def rename_conversation(self, conversation_id, title):
        with self.lock, closing(self._connect()) as db:
            with db:
                db.execute("UPDATE conversations SET title=?, updated=? WHERE id=?",
                           (title, int(time.time()), conversation_id))

    def delete_conversation(self, conversation_id):
        with self.lock, closing(self._connect()) as db:
            with db:
                ids = [row[0] for row in db.execute(
                    "SELECT id FROM memory_docs WHERE conversation_id=?", (conversation_id,))]
                db.executemany("DELETE FROM memory_fts WHERE content_rowid=?", ((i,) for i in ids))
                db.execute("DELETE FROM memory_docs WHERE conversation_id=?", (conversation_id,))
                db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))

    def add_message(self, conversation_id, role, content, citations=None):
        now = int(time.time())
        payload = json.dumps(citations or [], ensure_ascii=False)
        with self.lock, closing(self._connect()) as db:
            with db:
                cursor = db.execute(
                    "INSERT INTO memory_docs(kind,conversation_id,role,content,citations,created) "
                    "VALUES ('message',?,?,?,?,?)", (conversation_id, role, content, payload, now))
                db.execute("INSERT INTO memory_fts(content,content_rowid) VALUES (?,?)",
                           (_indexed(content), cursor.lastrowid))
                db.execute("UPDATE conversations SET updated=? WHERE id=?", (now, conversation_id))
                return cursor.lastrowid

    def messages(self, conversation_id, limit=100):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id,role,content,citations,created FROM memory_docs "
                              "WHERE conversation_id=? AND kind='message' ORDER BY id LIMIT ?",
                              (conversation_id, limit)).fetchall()
        return [{"id": row[0], "role": row[1], "content": row[2],
                 "citations": json.loads(row[3]), "created": row[4]} for row in rows]

    def recent_context(self, conversation_id, limit=6):
        """The last turns, oldest first: used to resolve follow-up questions."""
        with closing(self._connect()) as db:
            rows = db.execute("SELECT role,content FROM memory_docs WHERE conversation_id=? "
                              "AND kind='message' ORDER BY id DESC LIMIT ?",
                              (conversation_id, limit)).fetchall()
        return [{"role": row[0], "content": row[1]} for row in reversed(rows)]

    # ---- long-term facts --------------------------------------------------

    def remember(self, conversation_id, claims, hits, embed=None):
        """Store verified claims as facts. Returns the number of new facts."""
        if not claims:
            return 0
        now = int(time.time())
        rows = []
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            number, quote, answer = (claim.get(key) for key in ("source", "quote", "answer"))
            if type(number) is not int or not 1 <= number <= len(hits):
                continue
            if not isinstance(quote, str) or not isinstance(answer, str) or not answer.strip():
                continue
            hit = hits[number - 1]
            rows.append((conversation_id, answer.strip(), json.dumps(
                [{"path": hit["path"], "location": hit["location"], "snippet": hit["text"][:200]}],
                ensure_ascii=False), hit["path"], hit["location"], quote, now))
        if not rows:
            return 0
        vectors = []
        if embed is not None:
            try:
                raw = np.asarray(embed([row[1] for row in rows]), dtype="float32")
                if raw.ndim == 2 and raw.shape[0] == len(rows):
                    norms = np.linalg.norm(raw, axis=1, keepdims=True)
                    norms[norms == 0] = 1
                    vectors = [row.astype("<f4").tobytes() for row in raw / norms]
            except Exception:
                vectors = []
        with self.lock, closing(self._connect()) as db:
            with db:
                for index, row in enumerate(rows):
                    vector = vectors[index] if index < len(vectors) else None
                    cursor = db.execute(
                        "INSERT INTO memory_docs(kind,conversation_id,role,content,citations,"
                        "source_path,source_location,quote,created,vector) "
                        "VALUES ('fact',?,'',?,?,?,?,?,?,?)",
                        (row[0], row[1], row[2], row[3], row[4], row[5], row[6], vector))
                    db.execute("INSERT INTO memory_fts(content,content_rowid) VALUES (?,?)",
                               (_indexed(row[1]), cursor.lastrowid))
        return len(rows)

    def facts(self, limit=100):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id,content,citations,source_path,source_location,quote,created "
                              "FROM memory_docs WHERE kind='fact' ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": row[0], "content": row[1], "citations": json.loads(row[2]),
                 "path": row[3], "location": row[4], "quote": row[5], "created": row[6]} for row in rows]

    def count_facts(self):
        with closing(self._connect()) as db:
            return db.execute("SELECT count(*) FROM memory_docs WHERE kind='fact'").fetchone()[0]

    def clear_facts(self):
        """Forget every stored fact (conversations are kept)."""
        with self.lock, closing(self._connect()) as db:
            with db:
                ids = [row[0] for row in db.execute("SELECT id FROM memory_docs WHERE kind='fact'")]
                db.executemany("DELETE FROM memory_fts WHERE content_rowid=?", ((i,) for i in ids))
                db.execute("DELETE FROM memory_docs WHERE kind='fact'")

    # ---- retrieval --------------------------------------------------------

    def search(self, question, limit=6, embed=None):
        """Hybrid search over messages and facts.

        A fact is a conclusion, so its wording rarely matches the question; the
        keyword index alone would miss it. The vector index (filled in by the
        caller with the local embedding model) covers that case.
        """
        if not question.strip():
            return []
        terms = list(dict.fromkeys(_terms(question)))[:64]
        results = []
        seen = set()
        if terms:
            query = " OR ".join(f'"{term}"' for term in terms)
            with closing(self._connect()) as db:
                rows = db.execute(
                    "SELECT d.id, d.kind, d.role, d.content, d.citations, d.source_path, "
                    "       d.source_location, d.created, d.vector FROM memory_fts f "
                    "       JOIN memory_docs d ON d.id=f.content_rowid "
                    "       WHERE memory_fts MATCH ? ORDER BY bm25(memory_fts), d.id LIMIT ?",
                    (query, max(limit * 4, 24))).fetchall()
            for row in rows:
                seen.add(row[0])
                results.append({"id": row[0], "kind": row[1], "role": row[2], "content": row[3],
                                "citations": json.loads(row[4]), "path": row[5], "location": row[6],
                                "created": row[7], "score": 0.0})
        if embed is not None:
            try:
                raw = np.asarray(embed([question]), dtype="float32")
            except Exception:
                raw = np.empty(0, dtype="float32")
            if raw.ndim == 2 and raw.size:
                query_vector = raw[0]          # embed() returns one row per text
                norm = np.linalg.norm(query_vector)
                if norm > 0 and np.isfinite(norm):
                    query_vector = query_vector / norm
                    with closing(self._connect()) as db:
                        rows = db.execute("SELECT id, kind, role, content, citations, source_path, "
                                          "source_location, created, vector FROM memory_docs "
                                          "WHERE vector IS NOT NULL AND kind='fact'").fetchall()
                    for row in rows:
                        if row[0] in seen:
                            continue
                        vector = np.frombuffer(row[8], dtype="<f4")
                        if vector.shape != query_vector.shape:
                            continue
                        similarity = float(vector @ query_vector)
                        if similarity > 0.2:
                            results.append({"id": row[0], "kind": row[1], "role": row[2],
                                            "content": row[3], "citations": json.loads(row[4]),
                                            "path": row[5], "location": row[6], "created": row[7],
                                            "score": similarity})
        results.sort(key=lambda entry: -entry["score"])
        return results[:limit]

    # ---- long-running tasks -----------------------------------------------

    def create_task(self, goal, steps=None, title=""):
        now = int(time.time())
        payload = json.dumps([{"question": step, "status": "pending", "answer": "", "citations": []}
                              for step in (steps or [])], ensure_ascii=False)
        with self.lock, closing(self._connect()) as db:
            with db:
                cursor = db.execute("INSERT INTO tasks(title,goal,status,steps,created,updated) "
                                    "VALUES (?,?,'running',?,?,?)",
                                    (title or goal[:24], goal, payload, now, now))
                return cursor.lastrowid

    def update_task(self, task_id, steps=None, findings=None, status=None):
        now = int(time.time())
        with self.lock, closing(self._connect()) as db:
            with db:
                if steps is not None:
                    db.execute("UPDATE tasks SET steps=?, updated=? WHERE id=?",
                               (json.dumps(steps, ensure_ascii=False), now, task_id))
                if findings is not None:
                    db.execute("UPDATE tasks SET findings=?, updated=? WHERE id=?",
                               (json.dumps(findings, ensure_ascii=False), now, task_id))
                if status is not None:
                    db.execute("UPDATE tasks SET status=?, updated=? WHERE id=?", (status, now, task_id))

    def task(self, task_id):
        with closing(self._connect()) as db:
            row = db.execute("SELECT id,title,goal,status,steps,findings,created,updated "
                             "FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not row:
            return None
        return {"id": row[0], "title": row[1], "goal": row[2], "status": row[3],
                "steps": json.loads(row[4]), "findings": json.loads(row[5]),
                "created": row[6], "updated": row[7]}

    def tasks(self, limit=50):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id,title,goal,status,steps,created,updated FROM tasks "
                              "ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()
        result = []
        for row in rows:
            steps = json.loads(row[4])
            done = sum(1 for step in steps if step.get("status") == "done")
            result.append({"id": row[0], "title": row[1], "goal": row[2], "status": row[3],
                           "steps": steps, "done": done, "total": len(steps),
                           "created": row[5], "updated": row[6]})
        return result

    def delete_task(self, task_id):
        with self.lock, closing(self._connect()) as db:
            with db:
                db.execute("DELETE FROM tasks WHERE id=?", (task_id,))

    def close(self):
        pass
