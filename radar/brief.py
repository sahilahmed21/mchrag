"""Growing topics and emerging phrases (ARCHITECTURE section 7). Reads only; nothing is stored.

Weeks are 7-day steps back from the newest date, so the recent window is always 4 whole weeks."""
import math
import re
from array import array
from datetime import date

import numpy as np

from .describe import phrases

RECENT = 28         # days: the last 4 weeks
BEFORE = 56         # days: the 8 weeks a topic is compared with
ENOUGH = 84         # days: 12 weeks of data
TOPIC_FDR, TOPIC_GROWTH = 0.10, 1.25
PHRASE_FDR, PHRASE_GROWTH, PHRASE_PAPERS, PHRASE_TITLES = 0.01, 2, 8, 3
# mean cosine, after removing the common direction, of the recent papers using a phrase; style words are near 0.
# shortcut: the prototype chose it by eye (on other vectors), retune if real phrases look unfocused or too few
FOCUS = 0.12
SAME = 0.4          # two phrases sharing this much of the smaller one's recent papers are one idea
CLAUSE = re.compile(r"[.!?;:,()]\s")


def tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p). Returns 1.0 at or below the mean, where nothing is ever flagged."""
    if k <= n * p:
        return 1.0
    term = math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log1p(-p))
    total = term
    while k < n and term > total * 1e-12:
        term *= (n - k) / (k + 1) * p / (1 - p)
        total += term
        k += 1
    return min(total, 1.0)


def discoveries(pvalues, q):
    """Benjamini-Hochberg: which hypotheses pass at false discovery rate q."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    passed = np.nonzero(p[order] <= q * np.arange(1, len(p) + 1) / max(len(p), 1))[0]
    found = np.zeros(len(p), bool)
    if len(passed):
        found[order[:passed[-1] + 1]] = True
    return found


def _test(a, b, share, q):
    """Which counts a (recent) out of a+b are more than `share` of them, over all of them at once."""
    return discoveries([tail(x, x + y, share) for x, y in zip(a.tolist(), b.tolist())], q)


def growing(topic_of, day, end):
    """[{topic, recent, before, growth}] by growth. topic_of and day (date ordinals) have one entry per paper.
    growth is None for a topic with no earlier paper."""
    recent = (day > end - RECENT) & (day <= end)
    before = (day > end - RECENT - BEFORE) & (day <= end - RECENT)
    A, B = int(recent.sum()), int(before.sum())
    if not A or not B:
        return []
    ids, row = np.unique(topic_of, return_inverse=True)
    a, b = np.bincount(row[recent], minlength=len(ids)), np.bincount(row[before], minlength=len(ids))
    ids, a, b = ids[a + b > 0], a[a + b > 0], b[a + b > 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        growth = (a / A) / (b / B)
    keep = _test(a, b, A / (A + B), TOPIC_FDR) & (growth > TOPIC_GROWTH)
    return [{"topic": int(ids[i]), "recent": int(a[i]), "before": int(b[i]),
             "growth": float(growth[i]) if b[i] else None}
            for i in sorted(np.nonzero(keep)[0], key=lambda i: (-growth[i], ids[i]))]


def _in_paper(title, abstract):
    """(phrases of the title, phrases of the title and abstract)."""
    head = phrases(title)
    return head, head.union(*(phrases(c) for c in CLAUSE.split(abstract)))


def index(titles, abstracts):
    """Which paper uses which phrase, for phrases used by at least PHRASE_PAPERS papers. Takes two passes, the
    first over hashes only: most phrases occur once and would take most of the memory."""
    hashes = array("q")
    for title, abstract in zip(titles, abstracts):
        hashes.extend(map(hash, _in_paper(title, abstract)[1]))
    found, n = np.unique(np.frombuffer(hashes, np.int64), return_counts=True)
    common = set(found[n >= PHRASE_PAPERS].tolist())
    del hashes, found, n

    vocabulary, paper, word, titled = {}, array("i"), array("i"), array("b")
    for i, (title, abstract) in enumerate(zip(titles, abstracts)):
        head, every = _in_paper(title, abstract)
        for p in every:
            if hash(p) in common:
                paper.append(i)
                word.append(vocabulary.setdefault(p, len(vocabulary)))
                titled.append(p in head)
    return (list(vocabulary), np.frombuffer(paper, np.int32), np.frombuffer(word, np.int32),
            np.frombuffer(titled, np.int8).astype(bool))


def emerging(indexed, vectors, day, end):
    """[{phrase, recent, before, growth, rows}], strongest first. indexed is index(); vectors and day have one
    entry per paper; rows are the recent papers using the phrase. growth is None if it was never used before."""
    vocabulary, paper, word, titled = indexed
    recent, before = (day > end - RECENT) & (day <= end), day <= end - RECENT
    R, P = int(recent.sum()), int(before.sum())
    if not R or not P:
        return []
    in_recent = recent[paper]
    a = np.bincount(word[in_recent], minlength=len(vocabulary))
    b = np.bincount(word[before[paper]], minlength=len(vocabulary))
    heads = np.bincount(word[in_recent & titled], minlength=len(vocabulary))
    tested = np.nonzero(a + b >= PHRASE_PAPERS)[0]
    ok = _test(a[tested], b[tested], R / (R + P), PHRASE_FDR)
    ok &= (a[tested] / R >= PHRASE_GROWTH * b[tested] / P) & (a[tested] >= PHRASE_PAPERS)
    ok &= heads[tested] >= PHRASE_TITLES
    candidates = tested[ok]
    if not len(candidates):
        return []

    centred = vectors[recent | before]
    mean = centred.mean(0)
    users = {int(w): [] for w in candidates}
    wanted = in_recent & np.isin(word, candidates)
    for w, i in zip(word[wanted].tolist(), paper[wanted].tolist()):
        users[w].append(i)
    found = []
    for w, rows in users.items():
        v = vectors[rows] - mean
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        total = v.sum(0)
        n = len(rows)
        if (total @ total - n) / (n * (n - 1)) > FOCUS:
            found.append((w, rows))

    # strongest first (half a paper stands in for "none before"), then one entry per idea
    found.sort(key=lambda f: (-(a[f[0]] / R) / ((b[f[0]] + 0.5) / P) * math.log(a[f[0]]),
                              -vocabulary[f[0]].count(" "), vocabulary[f[0]]))
    kept = []
    for w, rows in found:
        mine = set(rows)
        if all(len(mine & other) < SAME * min(len(mine), len(other)) for *_, other in kept):
            kept.append((w, rows, mine))
    return [{"phrase": vocabulary[w], "recent": int(a[w]), "before": int(b[w]),
             "growth": float((a[w] / R) / (b[w] / P)) if b[w] else None, "rows": rows}
            for w, rows, _ in kept]


def brief(store):
    """{reason, growing, emerging}. reason says why there is nothing to compute, else None."""
    def no(reason):
        return {"reason": "Not enough data: " + reason, "growing": [], "emerging": []}

    followed = store.followed()
    # a category that synced fine and holds no paper has no cursor; it must not block the others
    synced = {c for c, _, last_ok, _ in store.follow_status() if last_ok}
    if waiting := [c for c, _, cursor in followed if cursor is None and c not in synced]:
        return no(f"{', '.join(waiting)} not synced yet.")
    rows = store.dated_papers()
    if not rows:
        return no("no papers on the map.")
    day = np.array([date.fromisoformat(r[1][:10]).toordinal() for r in rows])
    # only the dates every followed category covers: otherwise a newly followed one looks like growth
    start = max([date.fromisoformat(since).toordinal() for _, since, _ in followed], default=int(day.min()))
    end = min([date.fromisoformat(cursor[:10]).toordinal() for *_, cursor in followed if cursor] + [int(day.max())])
    if end - start + 1 < ENOUGH:
        return no(f"trends need 12 weeks, the followed categories share {max(0, end - start + 1) // 7}.")
    keep = np.nonzero((day >= start) & (day <= end))[0]
    rows, day = [rows[i] for i in keep], day[keep]
    vectors = np.stack([r[4] for r in rows])
    found = emerging(index([r[2] for r in rows], [r[3] for r in rows]), vectors, day, end)
    for f in found:
        del f["rows"]
    return {"reason": None, "growing": growing(np.array([r[0] for r in rows]), day, end), "emerging": found}


BACKGROUND, RIDGE = 5000, 0.01


def _scaled(s):
    return (s - s.mean()) / (s.std() or 1)


def feed(ids, matrix, candidates, saved, limit=None):
    """[(paper_id, score, nearest saved id)], best first. The score blends, equally, the average cosine to the
    saved papers with a linear classifier that tells them from all papers (research/iteration-4). The nearest saved
    paper is only the reason shown. No topic boost. matrix holds the unit vector of each id in ids; candidates and
    saved without a vector are left out; ties keep candidate order."""
    row = {p: i for i, p in enumerate(np.asarray(ids).tolist())}
    candidates = [p for p in candidates if p in row]
    saved = [p for p in saved if p in row]
    if not candidates or not saved:
        return []
    near = matrix[[row[p] for p in candidates]] @ matrix[[row[p] for p in saved]].T
    # shortcut: the background is every k-th paper, at most 2 * BACKGROUND; cache it if the briefing gets slow
    past = matrix[::max(1, len(matrix) // BACKGROUND)].astype(np.float64)
    mean = past.mean(0)
    scatter = (past - mean).T @ (past - mean) / len(past)
    weights = np.linalg.solve(scatter + RIDGE * np.eye(len(mean)), matrix[[row[p] for p in saved]].mean(0) - mean)
    score = _scaled(near.mean(1)) + _scaled(matrix[[row[p] for p in candidates]] @ weights)
    reason = near.argmax(1)
    best = np.argsort(-score, kind="stable")[:limit]
    return [(candidates[i], float(score[i]), saved[reason[i]]) for i in best]
