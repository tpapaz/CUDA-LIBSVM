"""Prepare the two fixed-feature pilots. Row numbers and folds are zero based."""
import argparse
import hashlib
import random
import zipfile
from collections import defaultdict
from pathlib import Path

SEED = 42
GISETTE_SHA = "430bb631b3e494659f13763c117f06f5aa8a269b0d8e13ccf5b71d95303f3808"


def split(labels, train_fraction, held_fraction):
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    rng = random.Random(SEED)
    selected = {}
    for group in groups.values():
        rng.shuffle(group)
        n = round(len(group) * train_fraction)
        for k, i in enumerate(group[:n]):
            selected[i] = k % 5
        for i in group[n:n + round(len(group) * held_fraction)]:
            selected[i] = -1
    return selected


def prepare(source, name, rows, selected):
    with open(name + ".svm", "w", newline="\n") as data, open(name + ".folds", "w", newline="\n") as folds:
        for i, row in enumerate(rows):
            if i in selected:
                print(row.strip(), file=data)
                print(i, selected[i], file=folds)
    print(source, "seed", SEED, "selected", len(selected), "rows")


def gisette_rows(archive, labels, selected):
    with archive.open("GISETTE/gisette_train.data") as data:
        for i, line in enumerate(data):
            if i not in selected:
                yield ""
                continue
            fields = line.split()
            if len(fields) != 5000:
                raise ValueError("unexpected Gisette width")
            # Fixed unit conversion. No fitted statistic or validation data.
            features = (f"{j}:{int(v)/1000:g}" for j, v in enumerate(fields, 1) if v != b"0")
            yield labels[i] + " " + " ".join(features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path)
    parser.add_argument("--gisette", type=Path, help="original UCI gisette.zip")
    args = parser.parse_args()
    rows = args.sample.read_text().splitlines()
    labels = [r.split(maxsplit=1)[0] for r in rows]
    prepare(args.sample, "sample", rows, split(labels, .2, .1))
    if args.gisette:
        if hashlib.sha256(args.gisette.read_bytes()).hexdigest() != GISETTE_SHA:
            raise ValueError("unexpected UCI archive checksum")
        with zipfile.ZipFile(args.gisette) as archive:
            labels = archive.read("GISETTE/gisette_train.labels").decode().split()
            for name, count in (("check", 200), ("gisette", 4000)):
                selected = split(labels, count / len(labels), 0)
                prepare(args.gisette, name, gisette_rows(archive, labels, selected), selected)
