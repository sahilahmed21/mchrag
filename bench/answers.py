"""The answers a local model gives with no passages, and with those of exact search, the tree and the grown tree.

python -m bench.answers hotpotqa [--questions 300] [--compare 1000]   A stopped run continues where it was.
The first --questions are asked in every arm. Of the first --compare (default: all), those where a tree's prompt differs
from exact search's are asked too: with the same prompt the answer is the same.
python -m bench.answers hotpotqa --report             Print the results so far; the model is not asked."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from bench import data
from bench.score import choice, score
from radar import llm

ARMS = ("closed", "exact", "tree", "grown")
PAIRS = (("tree", "exact"), ("grown", "exact"), ("exact", "closed"))
RUNS = data.OUT / "runs"
RESULTS = Path(__file__).resolve().parent / "results"
TOP_K = 8
MODEL = "qwen3-4b"      # the answers in the files are this one's
QUESTIONS = 300
MAX_TOKENS = 32
TIMEOUT = 600           # seconds; a long prompt took over 180 on a busy laptop


def messages(name, question, passages=None):
    """The request of every arm; `closed` has no passages."""
    system = "You answer questions."
    if passages is not None:
        system += " Use the passages if they help."
    if name == "quality":
        system += " Reply with the letter of the right option only."
    else:
        system += " Reply with the answer only, in as few words as possible, with no explanation."
    user = "".join(f"[{i}] {p}\n\n" for i, p in enumerate(passages or [], 1))
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{user}Question: {question}\nAnswer:"}]


def requests(name, dataset):
    """For each question, the messages of each arm."""
    path = RUNS / f"{name}_top.npz"
    if not path.exists():
        sys.exit(f"no chunk lists at {path}; run: python -m bench.retrieval {name}")
    with np.load(path) as lists:
        top = {arm: lists[arm] for arm in ARMS[1:]}
    for arm, rows in top.items():
        # a negative number would silently pick a chunk from the end
        if rows.ndim != 2 or len(rows) != len(dataset.questions) or rows.min() < 0 or rows.max() >= len(dataset.chunks):
            sys.exit(f"{path}: `{arm}` does not fit the dataset; run: python -m bench.retrieval {name}")
    out = []
    for i, q in enumerate(dataset.questions):
        out.append({"closed": messages(name, q["question"])})
        for arm, rows in top.items():
            out[i][arm] = messages(name, q["question"], [dataset.chunks[c] for c in rows[i, :TOP_K]])
    return out


def key(model, request):
    return hashlib.sha256(json.dumps([model, MAX_TOKENS, request]).encode()).hexdigest()


def saved(path):
    """The kept answers by key, in the order written. A line cut off by a kill is skipped."""
    out = {}
    for line in path.read_bytes().split(b"\n") if path.exists() else []:
        try:
            row = json.loads(line)
            out[row["key"]] = row
        except (ValueError, KeyError, TypeError):
            pass
    return out


def ask(name, model, asked, first, compare, path):
    """Send each request that has no kept answer: the first questions through all arms, then those a tree changes."""
    have = saved(path)
    todo = [q[arm] for q in asked[:first] for arm in ARMS]
    todo += [q[arm] for q in asked[:compare] if not q["exact"] == q["tree"] == q["grown"] for arm in ARMS[1:]]
    todo = {key(model, request): request for request in todo}
    todo = {k: request for k, request in todo.items() if k not in have}
    print(f"{name}: {len(todo)} requests to send", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        if f.tell():
            f.seek(-1, 2)
            if f.read(1) != b"\n":      # close a torn line, or the next answer would be lost with it
                f.write(b"\n")
        start = last = time.monotonic()
        failed, kept = [], 0      # failed rows are held until a success shows that the server is not what is broken
        for done, (k, request) in enumerate(todo.items(), 1):
            for _ in range(2):
                try:
                    got = llm.complete(request, MAX_TOKENS, TIMEOUT)
                    break
                except llm.Unavailable as e:
                    sys.exit(f"stopped: {e}. {kept} of {len(todo)} requests kept; run again to go on.")
                except (llm.Failed, llm.TimedOut) as e:
                    got, reason = None, str(e)
            if got is None:
                failed.append({"key": k, "model": model, "text": "", "failed": reason, "seconds": None,
                               "prompt_tokens": None})
                if len(failed) == 3:
                    sys.exit(f"stopped: three requests in a row failed twice each ({reason}). None of them is kept; "
                             f"{kept} of {len(todo)} requests kept.")
            else:
                if got["model"] != model:
                    sys.exit(f"stopped: the server now runs {got['model']}, not {model}")
                row = {"key": k, "model": model, **{x: got[x] for x in ("text", "seconds", "prompt_tokens")}}
                for r in [*failed, row]:
                    f.write(json.dumps(r).encode() + b"\n")
                f.flush()
                kept, failed = kept + len(failed) + 1, []
            now = time.monotonic()
            if now - last >= 60 or done == len(todo):
                left = (now - start) / done * (len(todo) - done)
                print(f"{name}: {done}/{len(todo)} requests, about {left / 60:.0f} min left", flush=True)
                last = now
        if failed:
            print(f"{name}: the last {len(failed)} requests failed and are not kept; run again to retry them")


def sign_test(better, worse):
    """The exact two-sided p of this split if a moved question were as likely to move either way."""
    moved = better + worse
    return min(1.0, 2 * sum(math.comb(moved, i) for i in range(min(better, worse) + 1)) / 2 ** moved)


def grade(name, question, row):
    if name == "quality":       # multiple choice: score() would give nothing for the letter "A"
        return {"accuracy": int(choice(row["text"]) == question["answers"][0]), "recall": None, "recall_best": None}
    return score(row["text"], question["answers"])


def compare_arms(name, model, dataset, asked, have, a, b):
    """Arm a minus arm b, per metric, over the questions in order up to the first one that lacks an answer."""
    metrics = ["accuracy"] if name == "quality" else ["accuracy", "recall"]
    moved, questions, differ, failed = {m: [] for m in metrics}, 0, 0, 0
    for question, request in zip(dataset.questions, asked):
        if request[a] != request[b]:
            rows = [have.get(key(model, request[arm])) for arm in (a, b)]
            if None in rows:        # going past it would keep only the questions that needed no answer
                break
            one, other = (grade(name, question, row) for row in rows)
            differ += 1
            failed += any("failed" in row for row in rows)     # graded as wrong, so it must show
            for m in metrics:
                moved[m].append(one[m] - other[m])
        questions += 1
    out = {}
    for m, values in moved.items():
        better, worse = sum(v > 0 for v in values), sum(v < 0 for v in values)
        out[m] = {"questions": questions, "differ": differ, "failed": failed,
                  "mean": sum(values) / questions if questions else None,
                  "better": better, "worse": worse, "p": sign_test(better, worse)}
    return out


def report(name, model, dataset, asked, path):
    """Arm levels over the questions where every arm has an answer; differences as compare_arms says."""
    have = saved(path)
    rows, scores, answered = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}, []
    for i, (question, request) in enumerate(zip(dataset.questions, asked)):
        got = {arm: have.get(key(model, request[arm])) for arm in ARMS}
        if None in got.values():
            continue
        answered.append(i)
        for arm, row in got.items():
            rows[arm].append(row)
            scores[arm].append(grade(name, question, row))

    n, planned = len(answered), len(dataset.questions)
    note = f"All {planned} planned questions were answered in every arm."
    if n < planned:
        which = "the first" if answered == list(range(n)) else "some"
        note = (f"The arm figures cover {which} {n} of the {planned} planned questions, those answered in every arm. "
                "Each difference says how many questions it covers.")
    out = {"dataset": name, "model": model, "planned": planned, "answered": n, "note": note}
    if n:
        def mean(values):       # None: recall of multiple choice, and prompt tokens of a failed request
            values = [v for v in values if v is not None]
            return float(np.mean(values)) if values else None

        out["arms"] = {arm: {**{m: mean([s[m] for s in scores[arm]]) for m in scores[arm][0]},
                             "prompt_tokens": mean([r["prompt_tokens"] for r in rows[arm]]),
                             "failed": sum("failed" in r for r in rows[arm])} for arm in ARMS}
    out["differences"] = {}
    for a, b in PAIRS:
        for metric, result in compare_arms(name, model, dataset, asked, have, a, b).items():
            out["differences"].setdefault(metric, {})[f"{a}_minus_{b}"] = result
    # the levels need not cover every question, the comparison with exact search does
    pairs = out["differences"]["accuracy"]
    out["complete"] = all(pairs[f"{arm}_minus_exact"]["questions"] == planned for arm in ("tree", "grown"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / f"answers_{name}.json"
    part = target.with_name(target.name + ".part")
    part.write_text(json.dumps(out, indent=1) + "\n")
    part.replace(target)
    print(json.dumps(out, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.answers")
    parser.add_argument("name", choices=data.FOLDERS)
    parser.add_argument("--questions", type=int, default=QUESTIONS, help="ask the first of them in every arm")
    parser.add_argument("--compare", type=int, help="of the first M, ask those a tree changes (default: all)")
    parser.add_argument("--report", action="store_true", help="print the results without asking the model")
    args = parser.parse_args(argv)
    if args.questions < 1 or (args.compare is not None and args.compare < 0):
        parser.error("--questions must be at least 1 and --compare at least 0")
    dataset = data.load(args.name)
    asked = requests(args.name, dataset)
    path = RUNS / f"{args.name}.jsonl"
    if args.report:     # no server needed
        if not saved(path):
            sys.exit(f"no answers yet at {path}")
    else:
        if (found := llm.ready()) != MODEL:
            sys.exit(f"the model server has {found or 'no model'}, not {MODEL}; "
                     f"start it with: python -m radar llm --model {MODEL}")
        ask(args.name, MODEL, asked, args.questions, args.compare, path)
    report(args.name, MODEL, dataset, asked, path)


if __name__ == "__main__":
    main()
