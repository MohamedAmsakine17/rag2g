"""Explicit, collection-local agent records. Only current records enter memory search."""
import re
import time
import uuid
from contextlib import contextmanager


class RevisionConflict(ValueError):
    pass


def _valid(value, size):
    if not isinstance(value, str) or not value.strip() or len(value) > size or "\0" in value:
        raise ValueError(f"expected nonblank text of at most {size} characters")
    return value


class AgentMemory:
    def __init__(self, collection):
        self.col = collection

    @contextmanager
    def _write(self):
        if self.col.read_only:
            raise PermissionError("collection is read-only")
        with self.col.write_lock, self.col._db_lock, self.col.db as db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def remember(self, agent, value, source, key=None, ttl=None, expected_revision=None):
        """A missing key creates an independent episode. Revision zero requires a new key."""
        _valid(agent, 128)
        _valid(value, 8192)
        _valid(source, 512)
        if ttl is not None and (type(ttl) is not int or not 1 <= ttl <= 315360000):
            raise ValueError("invalid lifetime in seconds")
        kind = "episode" if key is None else "fact"
        key = uuid.uuid4().hex if key is None else _valid(key, 256)
        with self._write() as db:
            now = time.time()
            row = db.execute("SELECT id,kind FROM agent_memory WHERE agent=? AND key=? AND active=1",
                             (agent, key)).fetchone()
            if expected_revision is not None and expected_revision != (row[0] if row else 0):
                raise RevisionConflict("memory revision changed")
            if row:
                if row[1] == "episode":
                    raise RevisionConflict("episodes cannot be overwritten")
                db.execute("UPDATE agent_memory SET active=0 WHERE id=?", (row[0],))
                db.execute("DELETE FROM memory_fts WHERE rowid=?", (row[0],))
            expires = now + ttl if ttl else None
            revision = db.execute("INSERT INTO agent_memory(agent,key,kind,value,source,created,expires,active)"
                                  " VALUES(?,?,?,?,?,?,?,1)",
                                  (agent, key, kind, value, source, now, expires)).lastrowid
            db.execute("INSERT INTO memory_fts(rowid,key,value) VALUES(?,?,?)", (revision, key, value))
        return dict(key=key, revision=revision, kind=kind, expires=expires)

    def recall(self, agent, query="", key=None, history=False, limit=10):
        _valid(agent, 128)
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("limit must be 1 to 50")
        if history and (key is None or query):
            raise ValueError("history requires a key and no search terms")
        sql = ("SELECT m.id,m.key,m.kind,m.value,m.source,m.created,m.expires,m.active "
               "FROM agent_memory m ")
        params = [agent, time.time()]
        order = "m.id DESC"
        if query:
            terms = re.findall(r"\w+", _valid(query, 512))[:32]
            if not terms:
                return []
            sql += "JOIN memory_fts ON memory_fts.rowid=m.id "
            order = "rank,m.id DESC"
        sql += "WHERE m.agent=? AND (m.expires IS NULL OR m.expires>?)"
        if not history:
            sql += " AND m.active=1"
        if key is not None:
            sql += " AND m.key=?"
            params.append(_valid(key, 256))
        if query:
            sql += " AND memory_fts MATCH ?"
            params.append(" AND ".join('"' + t + '"' for t in terms))
        fields = ("revision", "key", "kind", "value", "source", "created", "expires", "active")
        with self.col._db_lock:
            db = self.col.db
            if self.col.read_only and not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='agent_memory'").fetchone():
                return []
            return [dict(zip(fields, row)) for row in db.execute(
                sql + " ORDER BY " + order + " LIMIT ?", [*params, limit])]

    def forget(self, agent, key):
        args = (_valid(agent, 128), _valid(key, 256))
        with self._write() as db:
            db.execute("DELETE FROM memory_fts WHERE rowid IN "
                       "(SELECT id FROM agent_memory WHERE agent=? AND key=? AND active=1)", args)
            return db.execute("DELETE FROM agent_memory WHERE agent=? AND key=?", args).rowcount
