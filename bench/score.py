"""DIGIMON's answer scoring (Core/Utils/Evaluation.py, commit 4e87938), which the MCHRAG paper follows."""
import re
import string
from collections import Counter

PUNCTUATION = str.maketrans("", "", string.punctuation)
CLOSED = ("yes", "no", "noanswer")


def normalize(text):
    text = text.lower().translate(PUNCTUATION)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _recall(prediction, answer):
    """Both normalised. The share of the answer's tokens that the prediction has."""
    if prediction != answer and (prediction in CLOSED or answer in CLOSED):
        return 0
    want = Counter(answer.split())
    same = sum((want & Counter(prediction.split())).values())
    return same / sum(want.values()) if same else 0


def score(prediction, answers):
    """answers: every accepted form of the one right answer."""
    said = normalize(prediction.replace("|", " "))  # split() in normalize already takes line breaks
    wanted = [normalize(a) for a in answers]
    # Differs from DIGIMON's published function on purpose: that one needs all aliases joined together to appear
    # in the prediction, which no PopQA answer does. An answer that normalises to nothing matches nothing.
    return {"accuracy": int(any(a and a in said for a in wanted)),
            "recall": _recall(said, normalize(" ".join(answers))),
            "recall_best": max((_recall(said, a) for a in wanted), default=0)}


def choice(prediction):
    """The option letter of a multiple-choice answer."""
    found = re.search(r"\b[ABCD]\b", prediction)
    return found[0] if found else None
