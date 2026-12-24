"""What the map page shows: topic labels and areas (ARCHITECTURE section 4). Run after the map changes.

A label is "distinctive phrases\ntitle of the most central paper" in topic.label. A name the user typed lives
in topic.name, which nothing here writes. Areas are stored as their centres, so next week's grouping starts
from this week's and topics keep their area."""
import math
import re
from collections import Counter

import numpy as np

from .search import STOPWORDS
from .topics import kmeans

AREAS = 15
PHRASES = 3
# too common in these fields to name a topic by themselves; fine next to another word ("unlearning models")
GENERIC = frozenset("language languages model models llm llms large learning data ai systems system".split())
WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# words that say nothing at the start or end of a phrase
FILLER = STOPWORDS | frozenset(
    "via using based towards toward new novel approach framework study analysis into over under between through "
    "without against we our their your can more beyond case method".split())


def phrases(title):
    """The 1 to 3 word phrases of a title that neither start nor end with a filler word."""
    words = WORD.findall(title.lower())
    return {" ".join(words[i:i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)
            if words[i] not in FILLER and words[i + n - 1] not in FILLER
            and not words[i].isdigit() and len(words[i]) > 1}


def distinctive(inside, overall, n, total):
    """The phrases much more common in this topic's n titles than in all `total` titles."""
    least = max(2, math.ceil(0.05 * n))
    # longer phrases say more, so they get a small lead over their own words
    scored = sorted((-(c / n) * math.log(c * total / (n * overall[p])) * (1 + p.count(" ")) ** 0.5, -p.count(" "), p)
                    for p, c in inside.items() if c >= least and not GENERIC.issuperset(p.split()))
    chosen, used = [], set()
    for score, _, phrase in scored:
        stems = {w.rstrip("s") for w in phrase.split()}
        if score <= 0 and not stems & used:     # 0: a map of one topic
            chosen.append(phrase)
            used |= stems
            if len(chosen) == PHRASES:
                break
    return chosen


def centres(topic_of, vectors):
    """(topic ids, unit centre per topic) from one row per paper."""
    ids, row = np.unique(topic_of, return_inverse=True)
    total = np.zeros((len(ids), vectors.shape[1]))
    np.add.at(total, row, vectors)
    return ids, total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


def group(C, previous):
    """Area centres for topic centres C: k-means the first time, then one step from the previous centres."""
    if previous is None:
        lab = kmeans(C, min(AREAS, len(C)), iters=50)
    else:
        lab = (C @ previous.T).argmax(1)
    A = previous.copy() if previous is not None else np.zeros((lab.max() + 1, C.shape[1]))
    for a in np.unique(lab):
        v = C[lab == a].sum(0)
        A[a] = v / max(np.linalg.norm(v), 1e-12)
    return A if previous is not None else A[np.unique(lab)]


def stored_areas(store, dim):
    blob = store.meta("areas")
    return None if blob is None else np.frombuffer(blob, np.float32).reshape(-1, dim).astype(float)


def describe(store):
    rows = store.placed_titles()
    if not rows:
        return
    topic_of = np.array([r[1] for r in rows])
    vectors = np.stack([r[3] for r in rows])
    ids, C = centres(topic_of, vectors)

    found = [phrases(r[2]) for r in rows]
    overall = Counter(p for f in found for p in f)
    inside = {int(t): Counter() for t in ids}
    members = {int(t): [] for t in ids}
    for i, (_, t, _, _) in enumerate(rows):
        inside[t].update(found[i])
        members[t].append(i)
    labels = {}
    for k, t in enumerate(ids.tolist()):
        m = members[t]
        central = rows[m[int(np.argmax(vectors[m] @ C[k]))]][2]
        best = distinctive(inside[t], overall, len(m), len(rows))
        labels[t] = ", ".join(best) + "\n" + " ".join(central.split())

    # areas move once per map week; they are rebuilt while the map has not yet enough topics to fill them
    week, previous = store.meta("week"), stored_areas(store, vectors.shape[1])
    if previous is not None and len(previous) < min(AREAS, len(ids)):
        previous = None
    elif previous is not None and store.meta("areas_week") == week:
        store.save_description(labels)
        return
    store.save_description(labels, group(C, previous), week)
