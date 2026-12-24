"""Search (vectors and keywords merged) and related papers (vectors only). Read-only.

Recipe of research/iteration-3/ret.py, which produced the numbers in research/ARCHITECTURE.md, table 3.6."""
import re

import numpy as np

PREFIX = "Represent this sentence for searching relevant passages: "  # bge: for questions, not documents
MAX_QUERY = 500
DEPTH = 50          # results taken from each list before merging
RRF_K = 60
STOPWORDS = frozenset(
    "a an the of and or in on for to with by from at as is are was were be been do does did can could that this "
    "these those it its what which who how why when where not no".split())


def merge(a, b):
    """Reciprocal rank fusion of two ranked id lists -> [(id, score)]; ties keep the order of first appearance."""
    score = {}
    for ranked in (a, b):
        for i, x in enumerate(ranked):
            score[x] = score.get(x, 0) + 1 / (RRF_K + i)
    return sorted(score.items(), key=lambda kv: -kv[1])


class Search:
    """Holds all vectors in memory and reloads them after any database change. Every result is a paper id."""

    def __init__(self, store, embedder):
        self.db, self.embedder = store.db, embedder
        self._stamp = None

    def _vectors(self):
        # data_version sees other connections' commits, total_changes this one's
        stamp = (self.db.execute("pragma data_version").fetchone()[0], self.db.total_changes)
        if stamp != self._stamp:
            # the stored model is checked here because a rebuild may have changed it since the last load
            row = self.db.execute("select value from meta where key='model'").fetchone()
            if row and row[0] != self.embedder.id:
                raise ValueError(f"database was embedded with {row[0]}, not {self.embedder.id}: "
                                 "refusing to mix models")
            ids, blobs = [], []
            for pid, blob in self.db.execute("select id, embedding from paper where embedding is not null"
                                             " order by id"):
                ids.append(pid)
                blobs.append(blob)
            self._ids = np.array(ids, np.int64)
            self._matrix = np.frombuffer(b"".join(blobs), np.float32).reshape(len(ids), -1 if ids else 0)
            self._stamp = stamp
        return self._ids, self._matrix

    def nearest(self, vector, k=10, skip=None):
        """[(paper_id, cosine)], best first. Exact scan."""
        ids, matrix = self._vectors()
        if not len(ids):
            return []
        score = matrix @ vector
        top = np.argsort(-score, kind="stable")[:k + (skip is not None)]
        return [(int(ids[i]), float(score[i])) for i in top if ids[i] != skip][:k]

    def keywords(self, query, k=DEPTH):
        """[paper_id] by BM25. Only the query's words reach FTS5, each quoted, so no input is query syntax."""
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOPWORDS] or re.findall(r"\w+", query)
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        return [r[0] for r in self.db.execute(
            "select rowid from paper_fts where paper_fts match ? order by rank limit ?", (match, k))]

    def search(self, query, k=10):
        """[(paper_id, merged score)], best first; at most 2 * DEPTH. ValueError above MAX_QUERY characters."""
        if len(query) > MAX_QUERY:
            raise ValueError(f"query longer than {MAX_QUERY} characters")
        query = query.encode("utf-8", "replace").decode()       # lone surrogates break sqlite and the tokenizer
        if not query.strip():
            return []
        near = self.nearest(self.embedder([PREFIX + query])[0], DEPTH)
        return merge([p for p, _ in near], self.keywords(query))[:k]

    def related(self, paper_id, k=10):
        """[(paper_id, cosine)] nearest to a paper. Empty while the paper has no vector."""
        row = self.db.execute("select embedding from paper where id=?", (paper_id,)).fetchone()
        if row is None:
            raise ValueError(f"no paper {paper_id}")
        if row[0] is None:
            return []
        return self.nearest(np.frombuffer(row[0], np.float32), k, skip=paper_id)
