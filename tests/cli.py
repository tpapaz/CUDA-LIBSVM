"""Verify the documented workflow, error behavior and split reproducibility."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

cli, scale, predict, example, backend = sys.argv[1:]
example = Path(example)


def invoke(*args, fail=False, env=None):
    run = subprocess.run(args, text=True, capture_output=True, env=env)
    if fail:
        assert run.returncode != 0 and run.stderr and "model=" not in run.stdout, run
        return run.stderr
    assert run.returncode == 0, run
    return run.stdout


def scores(path):
    with open(str(path) + ".scores.csv") as f:
        rows = list(csv.DictReader(f))
    selected = min(rows, key=lambda r: (-int(r["correct"]), float(r["C"]), float(r["gamma"])))
    assert [r for r in rows if r["selected"] == "1"] == [selected]
    return rows


with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    train = [cli, "train", example / "train.svm"]
    model = root / "digits.model"
    test = example / "test.svm"
    result = root / "predictions"
    assert "--preset" in invoke(cli, "--help")
    # Windows can treat an empty variable as unset. An invalid first ordinal hides every GPU.
    hidden = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    if backend == "cuda":
        version = invoke(cli, "--version", env=hidden)
        assert version.startswith("CUDA-LIBSVM ") and "nvcc " in version and "LIBSVM 3.37" in version
    cmd = [*train, "--folds", "5", "--seed", "42", "--scale", "minmax", "--output", model]
    # Uneven fold sizes exercise aggregation by validation row.
    assert "correct=8/12" in invoke(*cmd)
    assert len(scores(model)) == 9
    ranges = Path(str(model) + ".range")
    assert ranges.read_text().splitlines() == ["x", "-1 1", "1 -5 5", "2 -2 2"]
    scaled = root / "scaled"
    scaled.write_text(invoke(scale, "-r", ranges, test))
    invoke(predict, "-q", scaled, model, result)
    assert result.read_text().split() == ["1", "-1"]

    # Six significant digits collapse both second features to -0.342859.
    # Keep the two sides of the decision boundary distinct after scaling.
    boundary = root / "boundary.svm"
    boundary.write_text("1 1:1.5 2:-0.6857172\n-1 1:1.5 2:-0.6857174\n")
    scaled.write_text(invoke(scale, "-r", ranges, boundary))
    invoke(predict, "-q", scaled, model, result)
    labels = result.read_text().split()
    assert labels == ["1", "-1"], (labels, scaled.read_text())
    # The first feature needs all 17 digits to round-trip through text.
    for row in scaled.read_text().splitlines():
        assert float(row.split()[1].split(":")[1]) == -1.0 + 2.0 * 6.5 / 10.0

    original = model.read_bytes()
    invoke(*cmd, fail=True)
    assert model.read_bytes() == original
    custom = root / "custom"
    invoke(*train, "--output", custom, "--c", "4,1", "--gamma", "0.5,0.125")
    assert len(scores(custom)) == 4 and not (root / "custom.range").exists()
    assert (root / "custom.folds").read_bytes() == (root / "digits.model.folds").read_bytes()
    invoke(predict, "-q", test, custom, result)
    assert result.read_text().split() == ["1", "-1"]
    preset = root / "original"
    invoke(*train, "--output", preset, "--preset", "original", "--folds", "3", "--seed", "17")
    rows = scores(preset)
    assert len(rows) == 110
    assert {float(r["C"]) for r in rows} == {2**i for i in range(-5, 16, 2)}
    assert {float(r["gamma"]) for r in rows} == {2**i for i in range(3, -16, -2)}
    folds = [int(s.split()[1]) for s in (root / "original.folds").read_text().splitlines()]
    assert all(folds[k::2].count(f) == 2 for k in (0, 1) for f in range(3))

    # Each fold contains both labels. A large shared coordinate must not
    # hide the unit gap, and distinct support vectors must survive export.
    for name, negative, positive, gamma in (
        ("control", "1:1", "1:1 2:1", 1),
        ("offset", "1:100000000", "1:100000000 2:1", 1),
        ("roundtrip", "1:100000000", "1:100000004", 1),
        # Adjacent doubles at 1 are 2^-52 apart. Set gamma * distance² to 1.
        ("adjacent", "1:1", "1:1.0000000000000002", 2**104),
    ):
        data = root / (name + ".svm")
        saved = root / (name + ".model")
        data.write_text(f"-1 {negative}\n1 {positive}\n" * 5)
        report = invoke(cli, "train", data, "--c", "8", "--gamma", str(gamma), "--output", saved)
        assert "correct=10/10" in report, (name, report)
        invoke(predict, "-q", data, saved, result)
        assert result.read_text().split() == ["-1", "1"] * 5, name

    bad = root / "failed"
    for flags in (["--folds", "1"], ["--folds", "7"], ["--seed", "-1"],
                  ["--c", "1,1"], ["--c", "1,"], ["--gamma", "nan"], ["--gamma", "0"],
                  ["--preset", "original", "--c", "1"], ["--scale", "other"]):
        invoke(*train, "--output", bad, *flags, fail=True)
    # Reader errors take precedence even when the first CUDA call also fails.
    invalid = root / "invalid.svm"
    read = [cli, "train", invalid, "--output", bad]
    assert "cannot open input" in invoke(*read, fail=True, env=hidden)
    invalid.write_text("1 2:1 1:0\n")
    assert "increasing positive feature indices" in invoke(*read, fail=True, env=hidden)
    if backend == "cuda":
        invoke(*train, "--output", bad, fail=True, env=hidden)
    assert not list(root.glob("failed*"))
    (root / "failed.range").write_text("preserve")
    invoke(*train, "--output", bad, fail=True)
    assert (root / "failed.range").read_text() == "preserve" and not bad.exists()
    assert not list(root.glob("*.partial"))
