"""SQLite ownership, transactional updates and restart-safe run/event storage."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

class Problem(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (revision INTEGER NOT NULL);
INSERT INTO meta SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM meta);
CREATE TABLE IF NOT EXISTS docs (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL, filename TEXT NOT NULL,
  digest TEXT NOT NULL, updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc TEXT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  page INTEGER, start INTEGER NOT NULL, end INTEGER NOT NULL, content TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sentences (
  chunk INTEGER REFERENCES chunks(id) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL,
  PRIMARY KEY(chunk, ordinal)
);
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions(id), question TEXT NOT NULL,
  policy TEXT NOT NULL, state TEXT NOT NULL, created TEXT NOT NULL, output TEXT
);
CREATE INDEX IF NOT EXISTS session_runs ON runs(session, created);
CREATE UNIQUE INDEX IF NOT EXISTS in_flight ON runs(session) WHERE state='running';
CREATE TABLE IF NOT EXISTS events (
  run TEXT REFERENCES runs(id), seq INTEGER, kind TEXT NOT NULL, payload TEXT NOT NULL,
  PRIMARY KEY(run, seq)
);
CREATE TABLE IF NOT EXISTS charges (
  id TEXT PRIMARY KEY, run TEXT REFERENCES runs(id), estimate INTEGER NOT NULL,
  peak INTEGER NOT NULL, actual TEXT
);
"""

class Storage:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect(transaction=False) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript("BEGIN IMMEDIATE;"+SCHEMA+"COMMIT;")

    @contextmanager
    def connect(self, write=False, transaction=True):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if transaction:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def recover(self):
        with self.connect(write=True) as db:
            db.execute("UPDATE runs SET state='interrupted' WHERE state='running'")

    def session(self, sid=None):
        with self.connect(write=sid is None) as db:
            if sid is None:
                sid = uuid.uuid4().hex
                db.execute("INSERT INTO sessions VALUES (?, ?)", (sid, timestamp()))
            r = db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            if r is None:
                raise Problem(404, "session_missing", "Session does not exist")
            out = dict(r)
            out["turns"] = [self.decode(x) for x in db.execute(
                "SELECT * FROM runs WHERE session=? ORDER BY created,id", (sid,))]
            return out

    @staticmethod
    def decode(row):
        data = dict(row)
        data["output"] = json.loads(data["output"]) if data["output"] else None
        return data

    def begin(self, sid, question, policy):
        rid = uuid.uuid4().hex
        with self.connect(write=True) as db:
            if not db.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
                raise Problem(404, "session_missing", "Session does not exist")
            if db.execute("SELECT 1 FROM runs WHERE session=? AND state='running'", (sid,)).fetchone():
                raise Problem(409, "session_busy", "Session already has an active run")
            db.execute("INSERT INTO runs VALUES (?, ?, ?, ?, 'running', ?, NULL)",
                       (rid, sid, question, policy, timestamp()))
        return rid

    def finish(self, rid, state, output):
        with self.connect(write=True) as db:
            db.execute("UPDATE runs SET state=?, output=? WHERE id=?", (state, pack(output), rid))

    def run(self, sid, rid):
        with self.connect() as db:
            r = db.execute("SELECT * FROM runs WHERE session=? AND id=?", (sid, rid)).fetchone()
            if not r:
                raise Problem(404, "run_missing", "Run does not exist in this session")
            return self.decode(r)

    def event(self, rid, kind, payload):
        with self.connect(write=True) as db:
            seq = db.execute("SELECT coalesce(max(seq), 0) + 1 FROM events WHERE run=?", (rid,)).fetchone()[0]
            db.execute("INSERT INTO events VALUES (?, ?, ?, ?)", (rid, seq, kind, pack(payload)))
        return seq

    def trace(self, sid, rid):
        self.run(sid, rid)
        with self.connect() as db:
            return [dict(seq=r["seq"], kind=r["kind"], **json.loads(r["payload"])) for r in
                    db.execute("SELECT * FROM events WHERE run=? ORDER BY seq", (rid,))]

    def reserve(self, rid, charge, amount, run_limit):
        with self.connect(write=True) as db:
            total, spent = db.execute(
                "SELECT coalesce(sum(peak), 0), coalesce(sum(CASE WHEN run=? THEN peak ELSE 0 END), 0) FROM charges",
                (rid,)).fetchone()
            if total + amount > 5_000_000 or spent + amount > run_limit:
                return False
            db.execute("INSERT INTO charges VALUES (?, ?, ?, ?, NULL)", (charge, rid, amount, amount))
        return True

    def settle(self, charge, peak, actual):
        with self.connect(write=True) as db:
            db.execute("UPDATE charges SET peak=?, actual=? WHERE id=?", (peak, actual, charge))
