import json
from types import SimpleNamespace

import numpy as np
import pytest

from bench import answers
from radar import llm


def right(messages):
    return "Paris."


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """Three questions over 20 chunks. tree = exact in the first, grown = tree in the second."""
    dataset = SimpleNamespace(chunks=[f"Title {i}\ntext {i}" for i in range(20)],
                              questions=[{"question": f"q{i}?", "answers": ["Paris"]} for i in range(3)])
    top = np.arange(8)
    rows = {"exact": [top, top, top], "tree": [top, top + 1, top + 2], "grown": [top + 3, top + 1, top[::-1]]}
    monkeypatch.setattr(answers, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(answers, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(answers.data, "load", lambda name: dataset)
    (tmp_path / "runs").mkdir()
    for name in ("hotpotqa", "quality"):
        np.savez(tmp_path / "runs" / f"{name}_top.npz", **rows)

    fake = SimpleNamespace(dataset=dataset, asked=[], reply=right, path=tmp_path, model="qwen3-4b")

    def complete(messages, max_tokens, timeout=180):
        assert max_tokens == 32
        fake.asked.append(messages)
        return {"text": fake.reply(messages), "model": fake.model, "cut": False, "prompt_tokens": 10, "seconds": 0.5}

    monkeypatch.setattr(llm, "complete", complete)
    monkeypatch.setattr(llm, "ready", lambda: fake.model)
    return fake


def result(bench, name="hotpotqa"):
    return json.loads((bench.path / "results" / f"answers_{name}.json").read_text())


def pair(questions=3, differ=0, mean=0, better=0, worse=0, p=1.0, failed=0):
    return {"questions": questions, "differ": differ, "failed": failed, "mean": pytest.approx(mean), "better": better,
            "worse": worse, "p": p}


def lines(bench):
    return (bench.path / "runs" / "hotpotqa.jsonl").read_bytes().splitlines()


def test_one_request_per_distinct_prompt(bench):
    answers.main(["hotpotqa"])
    # 4 arms x 3 questions, less tree = exact in the first and grown = tree in the second
    assert len(bench.asked) == len(lines(bench)) == 10
    assert len({json.dumps(m) for m in bench.asked}) == 10
    out = result(bench)
    assert out["answered"] == out["planned"] == 3 and out["complete"]
    assert out["arms"]["tree"] == {"accuracy": 1, "recall": 1, "recall_best": 1, "prompt_tokens": 10, "failed": 0}
    for metric in ("accuracy", "recall"):
        assert out["differences"][metric]["tree_minus_exact"] == pair(differ=2)
        assert set(out["differences"][metric]) == {"tree_minus_exact", "grown_minus_exact", "exact_minus_closed"}


def test_resume_after_a_stop(bench, monkeypatch):
    def down(messages):
        if len(bench.asked) > 5:        # the last request of the second question
            raise llm.Unavailable("no model server is listening")
        return "Paris"

    bench.reply = down
    with pytest.raises(SystemExit, match="no model server"):
        answers.main(["hotpotqa"])
    assert len(lines(bench)) == 5
    answers.main(["hotpotqa", "--report"])
    out = result(bench)
    assert out["answered"] == 1 and not out["complete"] and "the first 1 of the 3" in out["note"]

    bench.reply, bench.asked = right, []
    answers.main(["hotpotqa"])
    assert len(bench.asked) == 5 and len(lines(bench)) == 10


def test_torn_last_line(bench):
    answers.main(["hotpotqa"])
    path = bench.path / "runs" / "hotpotqa.jsonl"
    path.write_bytes(path.read_bytes()[:-20])
    bench.asked = []
    answers.main(["hotpotqa"])
    assert len(bench.asked) == 1 and result(bench)["answered"] == 3
    bench.asked = []
    answers.main(["hotpotqa"])      # the new line was not glued to the torn one
    assert not bench.asked


@pytest.mark.parametrize("model", ["qwen3.5-4b", None])
def test_only_the_benchmark_model(bench, model):
    answers.main(["hotpotqa"])
    before = result(bench)
    bench.model, bench.asked = model, []
    with pytest.raises(SystemExit, match="python -m radar llm --model qwen3-4b"):
        answers.main(["hotpotqa", "--questions", "1", "--compare", "0"])
    assert not bench.asked and result(bench) == before
    answers.main(["hotpotqa", "--report"])
    assert result(bench) == before and before["model"] == "qwen3-4b"


def test_report_asks_nothing(bench, monkeypatch):
    answers.main(["hotpotqa", "--questions", "2", "--compare", "0"])
    monkeypatch.setattr(llm, "ready", lambda: pytest.fail("asked the server"))
    bench.asked = []
    answers.main(["hotpotqa", "--report"])
    out = result(bench)
    assert not bench.asked and out["answered"] == 2 and out["planned"] == 3 and not out["complete"]


@pytest.mark.parametrize("error", [llm.Failed, llm.TimedOut])
def test_a_failure_is_retried_once(bench, error):
    def once(messages):
        if len(bench.asked) == 1:
            raise error("broke")
        return "Paris"

    bench.reply = once
    answers.main(["hotpotqa"])
    assert len(bench.asked) == 11 and len(lines(bench)) == 10

    def always(messages):
        raise error("broke")

    (bench.path / "runs" / "hotpotqa.jsonl").unlink()
    bench.reply, bench.asked = always, []
    with pytest.raises(SystemExit, match="stopped: three requests in a row.*broke"):
        answers.main(["hotpotqa"])
    assert len(bench.asked) == 6 and not lines(bench)      # none of the three is written


def test_a_request_that_always_fails_is_kept_as_failed(bench):
    def empty(messages):
        if "[1]" not in messages[1]["content"]:       # every closed request, never two in a row
            raise llm.Failed("the model gave an empty answer")
        return "Paris"

    bench.reply = empty
    answers.main(["hotpotqa"])
    rows = [json.loads(line) for line in lines(bench)]
    assert len(rows) == 10 and len(bench.asked) == 13
    assert [(r["text"], r["failed"]) for r in rows if "failed" in r] == [("", "the model gave an empty answer")] * 3
    out = result(bench)
    assert out["answered"] == 3
    assert out["arms"]["closed"] == {"accuracy": 0, "recall": 0, "recall_best": 0, "prompt_tokens": None, "failed": 3}
    assert out["arms"]["exact"]["failed"] == 0
    assert out["differences"]["recall"]["exact_minus_closed"] == pair(differ=3, mean=1, better=3, p=0.25, failed=3)

    bench.asked = []
    answers.main(["hotpotqa"])      # kept, so not sent again
    assert not bench.asked


def test_failures_with_no_later_success_are_not_written(bench):
    def last_two(messages):
        if len(bench.asked) > 9:
            raise llm.TimedOut("too slow")
        return "Paris"

    bench.reply = last_two
    answers.main(["hotpotqa", "--questions", "3"])
    assert len(lines(bench)) == 9 and result(bench)["answered"] == 2


def test_no_chunk_lists(bench):
    with pytest.raises(SystemExit, match="python -m bench.retrieval popqa"):
        answers.main(["popqa"])


def test_prompts(bench):
    chunks = ["T\none", "U\ntwo"]
    system, user = answers.messages("hotpotqa", "Why?", chunks)
    assert system == {"role": "system", "content": "You answer questions. Use the passages if they help. Reply with "
                      "the answer only, in as few words as possible, with no explanation."}
    assert user == {"role": "user", "content": "[1] T\none\n\n[2] U\ntwo\n\nQuestion: Why?\nAnswer:"}
    system, user = answers.messages("hotpotqa", "Why?")
    assert system["content"] == ("You answer questions. Reply with the answer only, in as few words as possible, "
                                 "with no explanation.")
    assert user["content"] == "Question: Why?\nAnswer:"
    assert answers.messages("quality", "Why?", chunks)[0]["content"] == (
        "You answer questions. Use the passages if they help. Reply with the letter of the right option only.")
    assert answers.messages("quality", "Why?")[0]["content"] == (
        "You answer questions. Reply with the letter of the right option only.")

    answers.main(["hotpotqa", "--questions", "1", "--compare", "0"])
    assert [m[1]["content"].count("\n\n[") for m in bench.asked] == [0, 7, 7]     # closed, exact = tree, grown


def test_quality_scores_the_letter(bench):
    for question in bench.dataset.questions:
        question["answers"] = ["A"]
    bench.reply = lambda messages: "A" if "[1]" in messages[1]["content"] else "B"
    answers.main(["quality"])
    out = result(bench, "quality")
    assert out["arms"]["exact"] == {"accuracy": 1, "recall": None, "recall_best": None, "prompt_tokens": 10,
                                    "failed": 0}
    assert out["arms"]["closed"]["accuracy"] == 0
    assert out["differences"] == {"accuracy": {"tree_minus_exact": pair(differ=2), "grown_minus_exact": pair(differ=3),
                                               "exact_minus_closed": pair(differ=3, mean=1, better=3, p=0.25)}}


def test_compare_asks_only_where_the_prompts_differ(bench):
    top = np.arange(8)
    np.savez(bench.path / "runs" / "hotpotqa_top.npz", exact=[top] * 3, tree=[top, top, top + 2],
             grown=[top + 3, top, top])
    answers.main(["hotpotqa", "--questions", "1", "--compare", "3"])
    # q0 in every arm (tree = exact); q1 has one prompt in all three arms, so nothing; q2 exact = grown, and tree
    asked = [(m[1]["content"].split("Question: ")[1][:2], m[1]["content"][:11]) for m in bench.asked]
    assert asked == [("q0", "Question: q"), ("q0", "[1] Title 0"), ("q0", "[1] Title 3"),
                     ("q2", "[1] Title 0"), ("q2", "[1] Title 2")]
    out = result(bench)
    assert out["answered"] == 1 and "the first 1 of the 3" in out["note"]
    differences = out["differences"]["accuracy"]
    assert differences["tree_minus_exact"] == pair(differ=1)
    assert differences["grown_minus_exact"] == pair(differ=1)
    assert differences["exact_minus_closed"] == pair(questions=1, differ=1)


def test_a_pair_stops_at_the_first_missing_answer(bench):
    top = np.arange(8)
    np.savez(bench.path / "runs" / "hotpotqa_top.npz", exact=[top] * 3, tree=[top, top + 1, top],
             grown=[top + 3, top + 1, top])      # q2 needs no answer either, but comes after the gap
    answers.main(["hotpotqa", "--questions", "1", "--compare", "0"])
    assert len(bench.asked) == 3 and not result(bench)["complete"]
    differences = result(bench)["differences"]["recall"]
    assert differences["tree_minus_exact"] == pair(questions=1)      # q0 needs no answer, q1 does
    assert differences["grown_minus_exact"] == pair(questions=1, differ=1)


def test_a_failure_beyond_the_levels_shows_in_the_pair(bench):
    def reply(messages):        # the tree's passages of q1, which only the comparison asks for
        user = messages[1]["content"]
        if user.startswith("[1] Title 1\n") and "q1?" in user:
            raise llm.TimedOut("too slow")
        return "Paris"

    bench.reply = reply
    answers.main(["hotpotqa", "--questions", "1"])
    out = result(bench)
    assert all(arm["failed"] == 0 for arm in out["arms"].values())
    assert out["differences"]["accuracy"]["tree_minus_exact"] == pair(differ=2, mean=-1 / 3, worse=1, failed=1)


def test_by_default_300_are_asked_and_all_compared(bench):
    bench.dataset.questions = [{"question": f"q{i}?", "answers": ["Paris"]} for i in range(302)]
    top = np.arange(8)
    np.savez(bench.path / "runs" / "hotpotqa_top.npz", exact=[top] * 302, tree=[top + 1] * 302, grown=[top] * 302)
    answers.main(["hotpotqa"])
    out = result(bench)
    assert len(bench.asked) == 300 * 3 + 2 * 2 and out["answered"] == 300 and out["complete"]
    assert out["differences"]["accuracy"]["tree_minus_exact"] == pair(questions=302, differ=302)


def test_pairs_stay_with_their_question(bench):
    """Which questions each arm gets right is chosen so that any shift of one arm against the other shows."""
    bench.dataset.questions = [{"question": f"q{i}?", "answers": ["Paris"]} for i in range(6)]
    top = np.arange(8)
    np.savez(bench.path / "runs" / "hotpotqa_top.npz", exact=[top] * 6, tree=[top + 1] * 6, grown=[top + 2] * 6)
    right_on = {"Title 0": {0, 1, 3}, "Title 1": {0, 1}, "Title 2": {0, 1, 2, 3}}      # exact, tree, grown

    def reply(messages):
        user = messages[1]["content"]
        question = int(user.split("Question: q")[1].split("?")[0])
        return "Paris" if question in right_on.get(user[4:11], ()) else "Rome"

    bench.reply = reply
    answers.main(["hotpotqa"])
    for metric in ("accuracy", "recall"):
        differences = result(bench)["differences"][metric]
        assert differences["tree_minus_exact"] == pair(6, 6, -1 / 6, worse=1)
        assert differences["grown_minus_exact"] == pair(6, 6, 1 / 6, better=1)
        assert differences["exact_minus_closed"] == pair(6, 6, 3 / 6, better=3, p=0.25)


def test_sign_test():
    assert answers.sign_test(0, 0) == 1.0
    assert answers.sign_test(0, 4) == answers.sign_test(4, 0) == 0.125
    assert answers.sign_test(5, 5) == 1.0
    assert answers.sign_test(1, 9) == pytest.approx(22 / 1024)
