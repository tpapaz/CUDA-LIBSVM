"""Prepare pilot data. Row numbers and folds are zero based."""
import argparse
import hashlib
import random
import zipfile
from collections import defaultdict
from pathlib import Path

SEED = 42
CURVE_SIZES = (500, 1000, 1500, 2000, 3000, 4000, 5000, 6000)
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


def gisette_rows(archive, labels, selected, partition="train", raw=False):
    with archive.open(f"GISETTE/gisette_{partition}.data") as data:
        for i, line in enumerate(data):
            if i not in selected:
                yield ""
                continue
            fields = line.split()
            if len(fields) != 5000:
                raise ValueError("unexpected Gisette width")
            # Fixed unit conversion. No fitted statistic or validation data.
            features = (f"{j}:{v.decode() if raw else format(int(v)/1000, 'g')}"
                        for j, v in enumerate(fields, 1) if v != b"0")
            yield labels[i] + " " + " ".join(features)


def training_sets(archive, labels, mode):
    held = archive.read("gisette_valid.labels").decode().split()
    if len(labels) != 6000 or len(held) != 1000:
        raise ValueError("unexpected Gisette split")
    for name, count, raw in (("prepared", 4000, False), ("automatic", 6000, True)):
        for n in (CURVE_SIZES if mode == "crossover" else (count,)):
            selected = split(labels, n / len(labels), 0)
            prefix = f"{name}-{n}" if mode == "crossover" else name
            prepare("Gisette", prefix, gisette_rows(archive, labels, selected, raw=raw), selected)
        with open(name + ".held", "w", newline="\n") as valid:
            for row in gisette_rows(archive, held, range(len(held)), "valid", raw):
                print(row, file=valid)
        # Only the Phase 3 pilot reads validation rows from the training file.
        if mode != "training":
            continue
        with open(name + ".svm", "a", newline="\n") as data, open(name + ".folds", "a", newline="\n") as folds, \
                open(name + ".held") as valid:
            for i, row in enumerate(valid):
                data.write(row)
                print(len(labels) + i, -1, file=folds)


def pilot_sample(path, larger):
    rows = path.read_text().splitlines()
    labels = [r.split(maxsplit=1)[0] for r in rows]
    sample = split(labels, .2, .1)
    prepare(path, "sample", rows, sample)
    if larger:
        # Preserve the pilot's held-out set and existing training assignments.
        extra = [i for i in range(len(rows)) if i not in sample]
        more = split([labels[i] for i in extra], 1, 0)
        expanded = {i: f for i, f in sample.items() if f >= 0}
        expanded.update({extra[i]: f for i, f in more.items()})
        prepare(path, "sample9k", rows, expanded)


def gisette_sets(path, mode):
    if hashlib.sha256(path.read_bytes()).hexdigest() != GISETTE_SHA:
        raise ValueError("unexpected UCI archive checksum")
    with zipfile.ZipFile(path) as archive:
        labels = archive.read("GISETTE/gisette_train.labels").decode().split()
        if mode in ("training", "crossover", "release"):
            return training_sets(archive, labels, mode)
        sets = [("check", 200), ("gisette", 4000)]
        if mode == "larger":
            sets.append(("gisette6k", len(labels)))
        for name, count in sets:
            selected = split(labels, count / len(labels), 0)
            prepare(path, name, gisette_rows(archive, labels, selected), selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", nargs="?", type=Path, help="historical train_set for the original pilots")
    parser.add_argument("--gisette", type=Path, help="original UCI gisette.zip")
    study = parser.add_mutually_exclusive_group()
    for mode, help_text in (
        ("larger", "also prepare the larger Phase 2 searches"),
        ("training", "prepare Phase 3 Gisette inputs with held-out rows"),
        ("crossover", "prepare matched training sizes and separate holdouts"),
        ("release", "prepare the two release workloads and separate holdouts"),
    ):
        study.add_argument("--" + mode, dest="mode", action="store_const", const=mode, help=help_text)
    args = parser.parse_args()
    if not args.gisette and (not args.sample or args.mode not in (None, "larger")):
        parser.error("supply a pilot sample or use --gisette for Gisette studies")
    if args.sample:
        pilot_sample(args.sample, args.mode == "larger")
    if args.gisette:
        gisette_sets(args.gisette, args.mode)
