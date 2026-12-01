import json
import sqlite3
from pathlib import Path


class Store:
    def __init__(self, runtime):
        self.root = Path(runtime).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "calls.sqlite3"
        with self.connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, created TEXT, status TEXT, filename TEXT, result TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    def connect(self):
        return sqlite3.connect(self.db, timeout=30)

    def save(self, result):
        with self.connect() as conn:
            conn.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?)", (
                result["call_id"], result["created_at"], result["status"], result["filename"], json.dumps(result)))

    def get(self, call_id):
        with self.connect() as conn:
            row = conn.execute("SELECT result FROM calls WHERE id=?", (call_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list_calls(self):
        with self.connect() as conn:
            rows = conn.execute("SELECT id,created,status,filename FROM calls ORDER BY created DESC").fetchall()
        return [dict(zip(("call_id", "created_at", "status", "filename"), r)) for r in rows]

    def review(self, call_id, payload=None):
        with self.connect() as conn:
            if payload is not None:
                if not self.get(call_id):
                    raise KeyError("Call not found")
                conn.execute("INSERT OR REPLACE INTO reviews VALUES (?,?)", (call_id, json.dumps(payload)))
                return payload
            row = conn.execute("SELECT payload FROM reviews WHERE id=?", (call_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    def delete(self, call_id):
        """Delete only paths owned by this record beneath this runtime root."""
        result = self.get(call_id)
        if result is None:
            return False
        for value in result.get("artifacts", {}).values():
            path = Path(value).resolve()
            if self.root in path.parents and path.is_file():
                path.unlink()
        with self.connect() as conn:
            conn.execute("DELETE FROM reviews WHERE id=?", (call_id,))
            conn.execute("DELETE FROM calls WHERE id=?", (call_id,))
        return True
