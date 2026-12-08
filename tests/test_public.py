"""Stream batching: split positions against policy table bytes.

Every case builds the model, serializes it, restores it from those bytes and
only then scores the queries, so both objectives are measured on the shipped
snapshot and never on in-process state.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import flushpolicy as mod

QUALITY_MIN = 0.9
SIZE_MAX = 160


CLASSES = ("a", "b", "c", "d", "e", "f")


def make_workload(seed=1, streams=30, length=40, classes=4, marks=0.15, noise=0.0,
                  empty=False):
    rnd = random.Random(seed)
    caps = {klass: rnd.randint(3, 9) for klass in CLASSES[:classes]}

    def events(klass):
        return [[klass, rnd.randint(1, 5), 1 if rnd.random() < marks else 0]
                for _ in range(length)]

    def flushes(rows):
        out = []
        count = 0
        klass = None
        for index, event in enumerate(rows):
            if count == 0:
                klass = event[0]
            count += 1
            if event[2] or count >= caps[klass]:
                out.append(index)
                count = 0
        return out

    def stream(klass):
        rows = events(klass)
        return {"events": rows, "flushes": flushes(rows)}

    rows = []
    if not empty:
        order = sorted(caps)
        plan = [order[index % len(order)] for index in range(max(streams, len(order)))]
        rows = [stream(klass) for klass in plan]
    if noise:
        for item in rows:
            splits = list(item["flushes"])
            if splits and rnd.random() < noise:
                splits.pop(rnd.randrange(len(splits)))
            item["flushes"] = splits
    queries = []
    truth = []
    for _ in range(max(8, streams // 3)):
        klass = rnd.choice(sorted(caps))
        sequence = events(klass)
        queries.append(sequence)
        truth.append(flushes(sequence))
    return {"samples": rows, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    exact = sum(1 for pred, want in zip(preds, truth) if list(pred) == list(want))
    return exact / float(len(truth)) if truth else 0.0


CASES = [
    dict(seed=1001, streams=30, classes=4),
    dict(seed=1002, streams=24, classes=6, marks=0.05, length=60),
    dict(seed=1003, streams=40, classes=3, marks=0.25, length=30),
    dict(seed=1004, streams=18, classes=5, marks=0.1, noise=0.03),
    dict(seed=1005, streams=36, classes=4, marks=0.15, length=48),
]


def check_preds(preds, workload):
    for pred, query in zip(preds, workload["queries"]):
        assert isinstance(pred, list)
        assert pred == sorted(set(pred))
        assert all(isinstance(index, int) and 0 <= index < len(query) for index in pred)


def measure(**options):
    workload = make_workload(**options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(**options):
    quality, size = measure(**options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)


def accepted(quality, size):
    return quality >= QUALITY_MIN and size <= SIZE_MAX


def test_baseline_splits():
    assert_balanced(**CASES[0])


def test_many_classes_few_marks():
    assert_balanced(**CASES[1])


def test_many_marks():
    assert_balanced(**CASES[2])


def test_noisy_split_labels():
    assert_balanced(**CASES[3])


def test_roundtrip_is_deterministic():
    workload = make_workload(**CASES[4])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    assert data == mod.serialize(mod.fit(workload["samples"]))
    restored = mod.deserialize(data)
    assert mod.score(restored, workload["queries"]) == mod.score(model, workload["queries"])
    quality = quality_of(mod.score(restored, workload["queries"]), workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(data) <= SIZE_MAX
