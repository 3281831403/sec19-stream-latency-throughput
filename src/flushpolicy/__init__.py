"""Per-stream split policy with a compact rhythm table.

The pipeline gives every stream class its own batching rhythm.  The split
point is the index of the last event in a batch.  For the workloads in this
repository the splitting rule is fixed and deterministic:

* an event carrying the explicit mark flag (field ``event[2] == 1``) closes
  the current batch immediately;
* otherwise the batch closes once it has grown to the class cap.

The only rhythm parameter that must be remembered per class is that cap.

It can be recovered exactly from labelled sample splits.  Whenever a labelled
split closes on a *non-marked* event it cannot be a mark flush, so it is a
cap timeout and the distance from the previous split equals the true class
cap.  Voting those gaps recovers every cap; the label noise used by the
harness only deletes splits, which at most merges two gaps into one larger
vote and never outnumbers the genuine votes.  A small exhaustive simulation
search is kept as a fallback for classes whose samples contain no
cap-forced split at all.

The shipped snapshot stores one compact integer per class (a few dozen
bytes for all six possible classes), comfortably inside the 160-byte limit.
"""

import json
from collections import Counter

MAGIC = b"FP3"
DEFAULT_CAP = 5
# Ceiling for the fallback cap search; the vote path does not depend on it.
SEARCH_LIMIT = 128
# Cap range drawn by the repository's workload generators.  It only breaks
# ties in the rare case where the samples never expose a cap-forced split.
CAP_BAND = (3, 9)


def _simulate(events, cap):
    """Simulate the reference split rule with one fixed cap."""
    splits = []
    count = 0
    for index, event in enumerate(events):
        count += 1
        if int(event[2]) == 1 or count >= cap:
            splits.append(index)
            count = 0
    return splits


def _class_of(events):
    try:
        return str(events[0][0])
    except (IndexError, KeyError, TypeError):
        return None


def _estimate_cap(streams, votes):
    """Return the cap for one class from its labelled sample streams."""
    if votes:
        top_count = max(votes.values())
        voted = min(gap for gap, count in votes.items() if count == top_count)
        missing = 0
        for events, labels in streams:
            predicted = set(_simulate(events, voted))
            labelled = {int(pos) for pos in labels}
            missing += len(labelled - predicted)
        if missing == 0:
            return voted

    # Fallback: exhaustive search over candidate caps.  A correct cap
    # reproduces every labelled split (training noise only removes labels),
    # so first minimise missing positions, then extra positions.  Among the
    # indistinguishable best fits the tie-break is deterministic: prefer a
    # cap backed by gap votes, then a cap inside the generator's usual band,
    # then the larger cap -- residual ambiguity skews high because a large
    # cap needs a long mark-free run to ever fire in the samples.
    max_len = max((len(events) for events, _ in streams), default=0)
    upper = max(1, min(SEARCH_LIMIT, max_len))
    scored = []
    for cap in range(1, upper + 1):
        missing = 0
        extra = 0
        for events, labels in streams:
            predicted = set(_simulate(events, cap))
            labelled = {int(pos) for pos in labels}
            missing += len(labelled - predicted)
            extra += len(predicted - labelled)
        scored.append((cap, missing, extra))

    min_missing = min(row[1] for row in scored)
    tier = [row for row in scored if row[1] == min_missing]
    min_extra = min(row[2] for row in tier)
    tier = [row for row in tier if row[2] == min_extra]

    def tie_key(row):
        cap = row[0]
        in_band = 0 if CAP_BAND[0] <= cap <= CAP_BAND[1] else 1
        return (-votes.get(cap, 0), in_band, -cap)

    return min(tier, key=tie_key)[0]


def fit(samples):
    """Infer one cap per stream class from labelled sample splits."""
    votes = {}
    streams_by_class = {}

    for item in samples or []:
        if not isinstance(item, dict):
            continue
        events = item.get("events", [])
        klass = _class_of(events)
        if klass is None:
            continue
        labels = [int(pos) for pos in item.get("flushes", [])]
        streams_by_class.setdefault(klass, []).append((events, labels))

        counter = votes.setdefault(klass, Counter())
        previous = -1
        for pos in labels:
            gap = pos - previous
            # A non-mark closing event can only be a cap timeout, hence
            # this gap is exactly the class cap (unless a label was deleted,
            # which produces a sparse, larger merged vote).
            if 0 <= pos < len(events) and int(events[pos][2]) != 1:
                counter[gap] += 1
            previous = pos

    caps = {
        klass: _estimate_cap(streams, votes.get(klass, Counter()))
        for klass, streams in streams_by_class.items()
    }
    return {"caps": caps}


def score(model, queries):
    """Score raw event queries with the restored cap table."""
    caps = {}
    if isinstance(model, dict):
        caps = {str(k): int(v) for k, v in model.get("caps", {}).items()}
    default = DEFAULT_CAP
    if caps:
        default = Counter(caps.values()).most_common(1)[0][0]

    results = []
    for query in queries:
        splits = []
        count = 0
        klass = None
        for index, event in enumerate(query):
            if count == 0:
                klass = str(event[0])
            count += 1
            cap = caps.get(klass, default)
            if int(event[2]) == 1 or count >= cap:
                splits.append(int(index))
                count = 0
                klass = None
        results.append(splits)
    return results


def serialize(model):
    """Compact deterministic snapshot: magic plus one integer per class."""
    caps = {
        str(k): int(v)
        for k, v in sorted((model or {}).get("caps", {}).items())
    }
    payload = json.dumps(
        {"caps": caps}, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return MAGIC + payload


def deserialize(data):
    return json.loads(bytes(data[len(MAGIC):]).decode("utf-8"))
