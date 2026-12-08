"""Stream batching policy (initial implementation).

For every class the trainer records the length of each batch that closed by
itself, then stores the average batch length together with the whole length
tally.  Averaging is a natural summary of "how long a batch usually is", and
the tally is kept so operators can inspect the class profile.
"""

import json

MAGIC = b"FP2"
DEFAULT_CAP = 5


def _flushes(events, caps, default=DEFAULT_CAP):
    out = []
    count = 0
    klass = None
    for index, event in enumerate(events):
        if count == 0:
            klass = event[0]
        count += 1
        if event[2] or count >= caps.get(klass, default):
            out.append(index)
            count = 0
            klass = None
    return out


def fit(samples):
    runs = {}
    for item in samples:
        events = item["events"]
        marks = set(int(index) for index in item["flushes"])
        count = 0
        for index, event in enumerate(events):
            count += 1
            if index in marks:
                tally = runs.setdefault(str(event[0]), {})
                tally[count] = tally.get(count, 0) + 1
                count = 0
    table = []
    for klass in sorted(runs):
        tally = runs[klass]
        total = sum(length * seen for length, seen in tally.items())
        count = sum(tally.values())
        table.append({"class": klass, "length": total // count, "tally": tally})
    return {"table": table}


def score(model, queries):
    caps = {row["class"]: int(row["length"]) for row in model.get("table", [])}
    return [_flushes([(str(e[0]), int(e[1]), int(e[2])) for e in query], caps)
            for query in queries]


def serialize(model):
    return MAGIC + json.dumps(model, sort_keys=True).encode("utf-8")


def deserialize(data):
    return json.loads(data[3:].decode("utf-8"))
