"""Benchmark for the stream batching policy."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import flushpolicy as mod

QUALITY_MIN = 0.90
SIZE_MAX = 160

CLASSES = ("a", "b", "c", "d", "e", "f")


def build(scale):
    if scale == "small":
        seed, streams, length, classes, marks = 951, 16, 32, 3, 0.1
    else:
        seed, streams, length, classes, marks = 952, 36, 60, 5, 0.2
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

    rows = []
    order = sorted(caps)
    for index in range(max(streams, len(order))):
        klass = order[index % len(order)]
        sequence = events(klass)
        rows.append({"events": sequence, "flushes": flushes(sequence)})
    asked = []
    truth = []
    for _ in range(max(8, streams // 3)):
        klass = rnd.choice(order)
        sequence = events(klass)
        asked.append(sequence)
        truth.append(flushes(sequence))
    return rows, asked, truth


def quality_of(preds, truth):
    exact = sum(1 for pred, want in zip(preds, truth) if list(pred) == list(want))
    return exact / float(len(truth)) if truth else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    for scale in scales:
        samples, queries, truth = build(scale)
        model = mod.fit(samples)
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, queries)
        quality = quality_of(preds, truth)
        status = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
        print("scale=%-5s samples=%-4d queries=%-3d quality=%.4f size=%d "
              "quality_min=%.2f size_max=%d -> %s"
              % (scale, len(samples), len(queries), quality, len(data),
                 QUALITY_MIN, SIZE_MAX, status))


if __name__ == "__main__":
    main()
