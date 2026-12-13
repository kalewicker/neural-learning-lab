"""One SQLite transaction per logical event, with deterministic prefix replay."""
import json
import sqlite3
from contextlib import closing, contextmanager


@contextmanager
def journal(path, manifest, resume):
    mode = "rw" if resume else "rwc"
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode="+mode, uri=True)) as db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("BEGIN EXCLUSIVE")
        if not resume:
            db.execute("CREATE TABLE meta(config TEXT, total INTEGER)")
            db.execute("INSERT INTO meta VALUES (?,0)", (manifest,))
            db.execute("CREATE TABLE events(id INTEGER PRIMARY KEY, data TEXT)")
        config, total = db.execute("SELECT * FROM meta").fetchone()
        if config != manifest:
            raise ValueError("manifest mismatch")
        db.commit()
        ledger = Ledger(db, total)
        yield ledger
        if ledger.offset != ledger.total:
            raise ValueError("unused events")


class Ledger:
    def __init__(self, db, total):
        self.db = db
        self.total = total
        self.offset = 0
        count, last = db.execute("SELECT count(*),coalesce(max(id),0) FROM events").fetchone()
        if count != total or last != total:
            raise ValueError("journal length mismatch")

    def peek(self):
        if self.offset == self.total:
            return None
        return self.db.execute("SELECT data FROM events WHERE id=?", (self.offset+1,)).fetchone()[0]

    def record(self, event):
        data = json.dumps(event)
        if self.offset < self.total:
            if self.peek() != data:
                raise ValueError("replay divergence")
        else:
            with self.db:
                self.db.execute("INSERT INTO events VALUES (?,?)", (self.offset+1, data))
                self.db.execute("UPDATE meta SET total=total+1")
            self.total += 1
        self.offset += 1
