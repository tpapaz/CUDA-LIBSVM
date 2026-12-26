"""Independently reproduce each fold and the final inference with LIBSVM tools."""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

pilot, backend, scale, train, predict = sys.argv[1:]


def run(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True).stdout


def write_split(path, ids):
    path.write_text("".join(rows[i] for i in ids))


def external_cv(directory, automatic):
    labels = [[] for _ in range(9)]
    for f in range(5):
        training = [i for i in cv if folds[i] != f]
        validation = [i for i in cv if folds[i] == f]
        fit, valid = directory / "fit", directory / "valid"
        write_split(fit, training)
        write_split(valid, validation)
        if automatic:
            local = directory / "local.range"
            fit.write_text(run(scale, "-s", local, fit))
            valid.write_text(run(scale, "-r", local, valid))
            if f == 0:
                # The only occurrence of 128 is in this validation fold.
                assert "1 -4 4" in local.read_text().splitlines()
                assert "1:32 " in valid.read_text()
        for g, exponent in enumerate((-15, -13, -11)):
            for k, cost in enumerate((0.5, 2, 8)):
                model = directory / "fold.model"
                result = directory / "fold.out"
                run(train, "-q", "-c", str(cost), "-g", str(2**exponent), fit, model)
                run(predict, "-q", valid, model, result)
                labels[3*g+k].extend(zip(validation, result.read_text().split()))
    return [label for candidate in labels for _, label in sorted(candidate)]


# Constant column 3, missing entries in column 2 and a column present only
# in held-out data. Deliberately interleave the held-out and training rows.
rows, folds = [], []
for f in range(5):
    for x in (-4, -2, -1, 1, 2, 4):
        value = 128 if f == 0 and x == 4 else x
        sparse = " 2:8" if x in (-1, 2, 4) or (f == 0 and x == -4) else ""
        rows.append(f"{1 if x > 0 else -1} 1:{value}{sparse} 3:7\n")
        folds.append(f)
    rows.append(f"1 1:{256 + f} 3:99 4:{f}\n")
    folds.append(-1)
    rows.append("-1 1:-3 2:4 3:7\n")
    folds.append(-1)
cv = [i for i, f in enumerate(folds) if f >= 0]
held = [i for i, f in enumerate(folds) if f < 0]

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    base = root / "case"
    write_split(base.with_suffix(".svm"), range(len(rows)))
    base.with_suffix(".folds").write_text("".join(f"{i} {f}\n" for i, f in enumerate(folds)))
    for automatic in (False, True):
        dest = root / ("automatic" if automatic else "prepared")
        flags = ["--minmax"] if automatic else []
        report = list(csv.reader(run(pilot, backend, base, "--parallel", "--verify",
                                     "--export", dest, *flags).splitlines()))
        model = dest / "classifier.model"
        ranges = dest / "classifier.range"
        assert "kernel_type rbf" in model.read_text().splitlines()
        assert ranges.exists() == automatic
        assert ["counts", *(["5", "15"] if automatic else ["1", "3"]), "45"] in report
        assert next(r[1] for r in report if r[0] == "refit") == str(len(cv))
        actual = next(r[2:] for r in report if r[0] == "predictions")
        expected = external_cv(root, automatic)
        assert actual == expected, [(i, a, b) for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
        # Independently determine the winning pair and train the upstream model.
        candidates = [r for r in report if r[0] == "candidate"]
        for k, row in enumerate(candidates):
            assert int(row[3]) == sum(expected[k*len(cv)+j] == rows[i].split()[0] for j, i in enumerate(cv))
        best = min(candidates, key=lambda r: (-int(r[3]), float(r[1]), float(r[2])))
        assert ["best", *best[1:]] in report
        fit, test = root / "training", root / "held"
        write_split(fit, cv)
        write_split(test, held)
        if automatic:
            reference = root / "expected.range"
            fit.write_text(run(scale, "-s", reference, fit))
            assert ranges.read_text() == reference.read_text()
            assert ranges.read_text().splitlines()[2:] == ["1 -4 128", "2 0 8"]
            # Negative control: fitting once before CV must change predictions
            # on this fixture, or it would not detect a leaking implementation.
            leaked = root / "global"
            leaked.with_suffix(".svm").write_text(fit.read_text())
            leaked.with_suffix(".folds").write_text("".join(f"{i} {folds[i]}\n" for i in cv))
            wrong = csv.reader(run(pilot, "reference", leaked, "--verify").splitlines())
            assert next(r[2:] for r in wrong if r[0] == "predictions") != expected
            test.write_text(run(scale, "-r", ranges, test))
        other = root / "expected.model"
        run(train, "-q", "-c", best[1], "-g", best[2], fit, other)
        for saved in (model, other):
            result = root / "predicted"
            run(predict, "-q", test, saved, result)
            assert result.read_text().split() == [r[3] for r in report if r[0] == "held"]
        original = model.read_bytes()
        for strategy in ("serial", "omp", "kernel"):
            export = root / (dest.name + "-" + strategy)
            lines = run(pilot, backend, base, "--parallel", "--verify", "--refit", strategy,
                        "--export", export, *flags)
            rows_out = list(csv.reader(lines.splitlines()))
            for kind in ("candidate", "best", "held", "predictions"):
                assert [r for r in rows_out if r[0] == kind] == [r for r in report if r[0] == kind]
            extra = next(r[1:3] for r in rows_out if r[0] == "final_kernel")
            rebuild = strategy == "kernel" and (automatic or float(best[2]) != 2**-11)
            assert extra == [str(int(strategy == "kernel" and automatic)), str(int(rebuild))]
            if strategy == "kernel":
                assert next(r[1:3] for r in report if r[0] == "final_kernel") == extra
            assert (export / "classifier.model").read_bytes() == original
            if automatic:
                assert (export / "classifier.range").read_bytes() == ranges.read_bytes()
        repeat = subprocess.run([pilot, backend, base, "--export", dest], capture_output=True)
        assert repeat.returncode and model.read_bytes() == original

    # Class grouping changes support-vector order. Compare every serialized
    # coefficient and feature against an ordinary multiclass LIBSVM fit.
    multi = root / "multi"
    records, assignments = [], []
    for f in range(5):
        for label, x, y in ((7, 80, 0), (-3, 0, 80), (2, -80, -80)):
            fields = (f"{j}:{v}" for j, v in enumerate((x + f, y - f), 1) if v)
            records.append(f"{label} " + " ".join(fields) + "\n")
            assignments.append(f"{len(assignments)} {f}\n")
        records.append("7 1:80\n")
        assignments.append(f"{len(assignments)} -1\n")
    multi.with_suffix(".svm").write_text("".join(records))
    multi.with_suffix(".folds").write_text("".join(assignments))
    rebuilt = root / "rebuilt"
    report = list(csv.reader(run(pilot, backend, multi,
                                 "--export", rebuilt).splitlines()))
    best = next(r for r in report if r[0] == "best")
    training = root / "multi.train"
    expected_model = root / "multi.model"
    training.write_text("".join(row for i, row in enumerate(records) if i % 4 != 3))
    run(train, "-q", "-c", best[1], "-g", best[2], training, expected_model)
    assert (rebuilt / "classifier.model").read_bytes() == expected_model.read_bytes()
    assert [r[3] for r in report if r[0] == "held"] == ["7"] * 5
