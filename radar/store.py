"""All SQL and transactions (ARCHITECTURE section 6)."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import date

import numpy as np

from .topics import TopicMap

COLD_WEEKS = 12

SCHEMA = """
create table if not exists followed(category text primary key, since text, cursor text, last_ok text, last_error text);
create table if not exists topic(id integer primary key, parent_id integer references topic, name text, label text,
  born_rev integer not null, gone_rev integer, start_centroid blob not null);
create table if not exists paper(id integer primary key autoincrement, arxiv_id text unique not null, version integer,
  title text, abstract text, authors text, created text not null, text_hash text, embedding blob,
  topic_id integer references topic, saved_at text);
create index if not exists paper_topic on paper(topic_id);
create index if not exists paper_unplaced on paper(created, arxiv_id)
  where topic_id is null and embedding is not null;
create index if not exists topic_live on topic(id) where gone_rev is null;
create table if not exists paper_category(paper_id integer references paper on delete cascade, category text,
  primary key(paper_id, category));
create table if not exists meta(key text primary key, value);
create table if not exists revision(id integer primary key autoincrement, at text, kind text);
create table if not exists placement(paper_id integer, revision integer, topic_id integer,
  primary key(paper_id, revision));
create table if not exists topic_event(revision integer, kind text, source_id integer, target_id integer,
  papers integer, detail text);
create table if not exists topic_history(topic_id integer, revision integer, papers integer, label text,
  centroid blob);
"""

# Keyword index over paper, kept in step by triggers. porter stemming, as measured (ARCHITECTURE 3.6).
FTS_TABLE = ("CREATE VIRTUAL TABLE paper_fts using fts5(title, abstract, content='paper', content_rowid='id',"
             " tokenize='porter unicode61')")
FTS_TRIGGERS = (
    """create trigger if not exists paper_ai after insert on paper begin
  insert into paper_fts(rowid, title, abstract) values (new.id, new.title, new.abstract); end""",
    """create trigger if not exists paper_ad after delete on paper begin
  insert into paper_fts(paper_fts, rowid, title, abstract) values ('delete', old.id, old.title, old.abstract); end""",
    """create trigger if not exists paper_au after update of title, abstract on paper begin
  insert into paper_fts(paper_fts, rowid, title, abstract) values ('delete', old.id, old.title, old.abstract);
  insert into paper_fts(rowid, title, abstract) values (new.id, new.title, new.abstract); end""")


def week_of(created):
    """Monday-based week number of an ISO date or timestamp."""
    return (date.fromisoformat(created[:10]).toordinal() - 1) // 7


def _blob(v):
    return None if v is None else np.asarray(v, np.float32).tobytes()


def _vector(b):
    return np.frombuffer(b, np.float32)


class Store:
    def __init__(self, path, budget=150, **connect):
        """budget is fixed when the database is created. connect goes to sqlite3.connect."""
        self.db = sqlite3.connect(path, isolation_level=None, **connect)
        self.db.execute("pragma journal_mode=wal")
        self.db.execute("pragma foreign_keys=on")
        self.db.executescript(SCHEMA)
        self._keyword_index()
        self.db.executemany("insert or ignore into meta values (?, ?)", [("schema", 1), ("budget", budget)])

    @contextmanager
    def _tx(self):
        self.db.execute("begin immediate")
        try:
            yield
            self.db.execute("commit")
        except BaseException:
            self.db.execute("rollback")
            raise

    def _keyword_index(self):
        """Create the index, or rebuild one that is missing or was made with another definition."""
        current = "select 1 from sqlite_master where name='paper_fts' and sql=?"
        if self.db.execute(current, (FTS_TABLE,)).fetchone():
            return
        with self._tx():
            if self.db.execute(current, (FTS_TABLE,)).fetchone():     # another process was first
                return
            self.db.execute("drop table if exists paper_fts")
            self.db.execute(FTS_TABLE)
            for trigger in FTS_TRIGGERS:
                self.db.execute(trigger)
            self.db.execute("insert into paper_fts(paper_fts) values ('rebuild')")

    def _meta(self, key):
        row = self.db.execute("select value from meta where key=?", (key,)).fetchone()
        return row and row[0]

    @property
    def week(self):
        """Week of the last weekly run (or of the cold start)."""
        return self._meta("week")

    def _revision(self, kind):
        # `at` is for display only; nothing reads it back
        return self.db.execute("insert into revision(at, kind) values (datetime('now'), ?)", (kind,)).lastrowid

    # -- papers ----------------------------------------------------------
    def follow(self, category, since):
        self.db.execute("insert or ignore into followed(category, since) values (?, ?)", (category, since))

    def add_paper(self, arxiv_id, title, abstract, created, categories, version=1, authors="", embedding=None):
        """Insert once; a known arxiv_id only gains categories. Revisions belong to sync (stage 2)."""
        with self._tx():
            self.db.execute(
                "insert or ignore into paper(arxiv_id, version, title, abstract, authors, created, embedding)"
                " values (?,?,?,?,?,?,?)",
                (arxiv_id, version, title, abstract, authors, created, _blob(embedding)))
            pid = self.db.execute("select id from paper where arxiv_id=?", (arxiv_id,)).fetchone()[0]
            self.db.executemany("insert or ignore into paper_category values (?,?)",
                                [(pid, c) for c in categories])
        return pid

    def set_embedding(self, paper_id, vector):
        self.db.execute("update paper set embedding=? where id=?", (_blob(vector), paper_id))

    # -- sync ------------------------------------------------------------
    def followed(self):
        """[(category, since, cursor)]"""
        return self.db.execute("select category, since, cursor from followed order by category").fetchall()

    def save_page(self, category, since, papers, cursor):
        """One fetched page and the category's cursor, all or nothing. A changed title or abstract takes the
        paper off the map and clears its vector. Papers first submitted before `since` are only updated, never
        added. Returns how many papers need a new vector."""
        fresh, tm = 0, None
        with self._tx():
            db = self.db
            before = db.total_changes
            for p in papers:
                digest = hashlib.sha256(f"{p.title}\n{p.abstract}".encode()).hexdigest()
                row = db.execute("select id, version, text_hash, topic_id, authors from paper where arxiv_id=?",
                                 (p.arxiv_id,)).fetchone()
                if row is None:
                    if p.created[:10] < since:
                        continue
                    pid = db.execute(
                        "insert into paper(arxiv_id, version, title, abstract, authors, created, text_hash)"
                        " values (?,?,?,?,?,?,?)",
                        (p.arxiv_id, p.version, p.title, p.abstract, p.authors, p.created, digest)).lastrowid
                    fresh += 1
                else:
                    pid, version, old, topic, authors = row
                    if p.version < version:
                        continue
                    if digest != old:
                        if topic is not None:   # one paper at a time: page borders must not change the map
                            tm = tm or self.load_map()
                            self._apply(tm.remove([pid]))
                        db.execute("update paper set version=?, title=?, abstract=?, authors=?, text_hash=?,"
                                   " embedding=null where id=?",
                                   (p.version, p.title, p.abstract, p.authors, digest, pid))
                        fresh += 1
                    elif (p.version, p.authors) != (version, authors):
                        db.execute("update paper set version=?, authors=? where id=?", (p.version, p.authors, pid))
                for c in p.categories + [category]:
                    db.execute("insert or ignore into paper_category values (?,?)", (pid, c))
            moved = db.execute("update followed set cursor=:c where category=:k and (cursor is null or cursor<:c)",
                               {"c": cursor, "k": category}).rowcount
            # written only when something changed, so a sync with no news changes no row
            if moved or db.total_changes != before:
                db.execute("update followed set last_ok=datetime('now'), last_error=null where category=?",
                           (category,))
        return fresh

    def fetch_failed(self, category, error):
        self.db.execute("update followed set last_error=? where category=?", (error[:500], category))

    def fetch_ok(self, category):
        self.db.execute("update followed set last_error=null, last_ok=datetime('now')"
                        " where category=? and (last_error is not null or last_ok is null)", (category,))

    def unplaced_fetch(self):
        """True while a complete fetch is waiting to be embedded and placed."""
        return (self._meta("fetched") or 0) > (self._meta("placed") or 0)

    def mark_fetched(self):
        if self.db.execute("select 1 from paper where topic_id is null limit 1").fetchone():
            self.db.execute("insert or replace into meta values ('fetched', ?)", ((self._meta("placed") or 0) + 1,))

    def mark_placed(self):
        with self._tx():
            self.check(complete=True)
            self.db.execute("insert or replace into meta values ('placed', ?)", (self._meta("fetched"),))

    def check_model(self, model):
        stored = self._meta("model")
        if stored not in (None, model):
            raise ValueError(f"database was embedded with {stored}, not {model}: refusing to mix models")

    def to_embed(self, limit):
        return self.db.execute("select id, title, abstract from paper where embedding is null order by id limit ?",
                               (limit,)).fetchall()

    def save_vectors(self, model, rows):
        """rows: [(paper_id, vector)]; one transaction, together with the model identity."""
        with self._tx():
            self.check_model(model)
            self.db.execute("insert or ignore into meta values ('model', ?)", (model,))
            for pid, v in rows:
                self.set_embedding(pid, v)

    def unplaced(self):
        return [r[0] for r in self.db.execute(
            "select id from paper where topic_id is null and embedding is not null")]

    # -- map -------------------------------------------------------------
    def load_map(self):
        q = self.db.execute
        return TopicMap(
            {p: _vector(b) for p, b in q("select id, embedding from paper where embedding is not null")},
            dict(q("select id, topic_id from paper where topic_id is not null")),
            {t: _vector(b) for t, b in q("select id, start_centroid from topic where gone_rev is null")},
            budget=self._meta("budget"),
            next_id=q("select coalesce(max(id), 0) + 1 from topic").fetchone()[0])

    def commit(self, changes, week=None, unfollow=None):
        """Save a Changes, all or nothing. Returns the revision, or None if there was nothing to save.
        unfollow=(category, paper ids) also deletes those papers, their placements and the category.
        On an error the database is unchanged but the TopicMap is ahead of it: reload it."""
        ch = changes
        if not (ch.moved or ch.events or ch.born or ch.gone or ch.history or unfollow) and week is None:
            return None
        with self._tx():
            return self._apply(ch, week, unfollow)

    def _apply(self, ch, week=None, unfollow=None):
        """The body of commit; the caller holds the transaction."""
        category, delete = unfollow or (None, ())
        delete = set(delete)
        kept = [(p, t) for p, t in ch.moved.items() if p not in delete]
        rev = self._revision("unfollow" if unfollow else "map")
        db = self.db
        db.executemany("insert into topic(id, born_rev, start_centroid) values (?,?,?)",
                       [(t, rev, _blob(v)) for t, v in ch.born.items()])
        db.executemany("update topic set gone_rev=? where id=?", [(rev, t) for t in ch.gone])
        db.executemany("update paper set topic_id=? where id=?", [(t, p) for p, t in kept])
        db.executemany("insert into placement values (?,?,?)", [(p, rev, t) for p, t in kept])
        db.executemany("insert into topic_event values (?,?,?,?,?,?)", [(rev, *e) for e in ch.events])
        db.executemany("insert into topic_history(topic_id, revision, papers, centroid) values (?,?,?,?)",
                       [(t, rev, n, _blob(c)) for t, n, c in ch.history])
        if unfollow:
            gone = [(p,) for p in delete]
            db.executemany("delete from placement where paper_id=?", gone)
            db.executemany("delete from paper where id=?", gone)
            db.execute("delete from followed where category=?", (category,))
            db.execute("insert into topic_event values (?, 'unfollow', null, null, ?, ?)",
                       (rev, len(delete), category))
        if week is not None:
            db.execute("insert or replace into meta values ('week', ?)", (week,))
        self.check()
        return rev

    def place(self, tm, paper_ids):
        """Place embedded papers in (date, arxiv_id) order, running the weekly work when paper dates
        enter a new week. An empty map is built from the first COLD_WEEKS weeks. One transaction per step."""
        want = set(paper_ids) - set(tm.of)
        rows = [(week_of(c), p) for p, c in self.db.execute(
            "select id, created from paper where topic_id is null and embedding is not null"
            " order by created, arxiv_id") if p in want]
        if rows and not tm.ids:
            first = [(w, p) for w, p in rows if w < rows[0][0] + COLD_WEEKS]
            self.commit(tm.place([p for _, p in first]), week=first[-1][0])
            rows = rows[len(first):]
        while rows:
            w = rows[0][0]
            if self.week is None or w > self.week:
                self.commit(tm.weekly(), week=w)
            n = next((i for i, r in enumerate(rows) if r[0] != w), len(rows))
            self.commit(tm.place([p for _, p in rows[:n]]))
            rows = rows[n:]

    def unfollow(self, tm, category):
        """Delete the papers that no other followed category holds. Returns how many."""
        ids = [r[0] for r in self.db.execute(
            "select paper_id from paper_category where category=:c and paper_id not in"
            " (select paper_id from paper_category join followed using(category) where category<>:c)"
            " order by paper_id", {"c": category})]
        self.commit(tm.remove(ids), unfollow=(category, ids))
        for p in ids:
            tm.vec.pop(p, None)
        return len(ids)

    def rename(self, topic_id, name):
        with self._tx():
            row = self.db.execute("select name from topic where id=? and gone_rev is null", (topic_id,)).fetchone()
            if row is None:
                raise ValueError(f"no live topic {topic_id}")
            if row[0] == name:
                return
            rev = self._revision("rename")
            self.db.execute("update topic set name=? where id=?", (name, topic_id))
            self.db.execute("insert into topic_event values (?, 'rename', ?, null, 0, ?)", (rev, topic_id, name))

    # -- reading ---------------------------------------------------------
    def current(self):
        return dict(self.db.execute("select id, topic_id from paper where topic_id is not null"))

    def replay(self, revision=None):
        """paper -> topic at a revision, from the placement log alone."""
        rows = self.db.execute(
            "select paper_id, topic_id, max(revision) from placement where revision <= ? group by paper_id",
            (revision if revision is not None else 2 ** 62,))
        return {p: t for p, t, _ in rows if t is not None}

    def check(self, complete=False):
        """Rules of section 6. complete: no embedded paper still waits for placement."""
        one = lambda sql: self.db.execute(sql).fetchone()[0]
        if one("select count(*) from paper p left join topic t on t.id=p.topic_id where p.topic_id is not null"
               " and (t.id is null or t.gone_rev is not null or p.embedding is null)"):
            raise ValueError("a placed paper has a dead topic or no vector")
        if one("select count(*) from topic where gone_rev is null") > self._meta("budget"):
            raise ValueError("more topics than the budget")
        if complete and one("select count(*) from paper where embedding is not null and topic_id is null"):
            raise ValueError("an embedded paper has no topic")

    # -- labels and areas (stage 4) --------------------------------------
    def meta(self, key):
        return self._meta(key)

    def placed_titles(self):
        """[(paper_id, topic_id, title, vector)] of every paper on the map, in id order."""
        return [(p, t, title, _vector(b)) for p, t, title, b in self.db.execute(
            "select id, topic_id, title, embedding from paper where topic_id is not null order by id")]

    def dated_papers(self):
        """[(topic_id, created, title, abstract, vector)] of every paper on the map, in id order."""
        return [(t, c, title, abstract, _vector(b)) for t, c, title, abstract, b in self.db.execute(
            "select topic_id, created, title, abstract, embedding from paper where topic_id is not null order by id")]

    def save_description(self, labels, areas=None, week=None):
        """labels: {topic_id: text}. Writes only what changed; never touches topic.name."""
        with self._tx():
            self.db.executemany("update topic set label=? where id=? and label is not ?",
                                [(text, t, text) for t, text in labels.items()])
            if areas is not None:
                self.db.executemany("insert or replace into meta values (?, ?)",
                                    [("areas", _blob(areas)), ("areas_week", week)])

    # -- web -------------------------------------------------------------
    @contextmanager
    def snapshot(self):
        """Several reads that see one state of the database, even while a sync is writing."""
        self.db.execute("begin")
        try:
            yield
        finally:
            self.db.execute("commit")

    def topics(self):
        """{id: (name, label, gone_rev)}, dissolved and merged ones too."""
        return {t: (n, l, g) for t, n, l, g in self.db.execute("select id, name, label, gone_rev from topic")}

    def latest_revision(self):
        return self.db.execute("select coalesce(max(id), 0) from revision").fetchone()[0]

    def new_since(self, revision):
        """Ids of papers first put on the map after `revision` (a revised paper is not new again)."""
        return {r[0] for r in self.db.execute(
            "select paper_id from placement group by paper_id having min(revision) > ?", (revision,))}

    def events(self, since=0):
        """[(revision, kind, source, target, papers)] of splits, merges and dissolves."""
        return self.db.execute(
            "select revision, kind, source_id, target_id, papers from topic_event where revision > ?"
            " and kind in ('split', 'merge', 'dissolve') order by revision, rowid", (since,)).fetchall()

    def papers(self, ids):
        """{id: row dict} for those that exist."""
        columns = ("id", "arxiv_id", "title", "abstract", "authors", "created", "topic_id", "saved_at")
        rows = self.db.execute(
            f"select {', '.join(columns)}, (select group_concat(category, ', ') from paper_category where paper_id=paper.id)"
            " from paper where id in (select value from json_each(?))", (json.dumps([int(i) for i in ids]),))
        columns += ("categories",)
        return {r[0]: dict(zip(columns, r)) for r in rows}

    def topic_paper_ids(self, topic_id, limit, offset):
        return [r[0] for r in self.db.execute(
            "select id from paper where topic_id=? order by created desc, id desc limit ? offset ?",
            (topic_id, limit, offset))]

    def saved_ids(self):
        return [r[0] for r in self.db.execute("select id from paper where saved_at is not null"
                                              " order by saved_at desc, id desc")]

    def recent_unsaved_ids(self, days):
        """Unsaved embedded papers of the last `days` days up to the newest embedded paper, newest first: during a
        sync the newest papers have no vector yet."""
        return [r[0] for r in self.db.execute(
            "select id from paper where saved_at is null and embedding is not null and substr(created, 1, 10) >"
            " (select date(max(substr(created, 1, 10)), ?) from paper where embedding is not null)"
            " order by created desc, id desc",
            (f"-{int(days)} days",))]

    def set_saved(self, paper_id, saved):
        """Safe to repeat: an already saved paper keeps its date."""
        value = "coalesce(saved_at, datetime('now'))" if saved else "null"
        if not self.db.execute(f"update paper set saved_at={value} where id=?", (paper_id,)).rowcount:
            raise LookupError(f"no paper {paper_id}")

    def set_seen(self, revision):
        """The marker only moves forward, and never past what exists."""
        with self._tx():
            seen = max(self._meta("seen_rev") or 0, min(revision, self.latest_revision()))
            self.db.execute("insert or replace into meta values ('seen_rev', ?)", (seen,))

    def follow_status(self):
        return self.db.execute("select category, since, last_ok, last_error from followed order by category").fetchall()

    def progress(self):
        """Counts a running sync changes. fetching: no complete fetch is waiting to be embedded and placed."""
        one = lambda sql: self.db.execute(sql).fetchone()[0]
        return {"papers": one("select count(*) from paper"), "fetching": not self.unplaced_fetch(),
                "unembedded": one("select count(*) from paper where embedding is null"),
                "unplaced": one("select count(*) from paper where topic_id is null and embedding is not null")}

    def sources(self):
        """Followed categories. only and saved count what unfollow would delete (same rule as unfollow)."""
        columns = ("category", "since", "last_ok", "last_error", "papers", "only", "saved")
        only = ("p.id is not null and not exists(select 1 from paper_category o join followed using(category)"
                " where o.paper_id=p.id and o.category<>f.category)")
        return [dict(zip(columns, r)) for r in self.db.execute(
            "select f.category, f.since, f.last_ok, f.last_error, count(p.id),"
            f" count(case when {only} then 1 end), count(case when {only} and p.saved_at is not null then 1 end)"
            " from followed f left join paper_category c on c.category=f.category left join paper p on p.id=c.paper_id"
            " group by f.category order by f.category")]
