"""Exercise the actual executable and unmodified LIBSVM on identical splits."""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

exe, backend = sys.argv[1:]


def run(mode, path, error=None, *, twice=False, parallel=False, verify=False, overlap=False):
    command = [exe, mode, str(path)]
    if twice:
        command.append("--twice")
    if parallel:
        command.append("--parallel")
    if verify:
        command.append("--verify")
    if overlap:
        command.append("--overlap-init")
    result = subprocess.run(command, text=True, capture_output=True)
    if error:
        assert result.returncode and error in result.stderr, result
        return
    assert result.returncode == 0, result.stderr
    return list(csv.reader(result.stdout.splitlines()))


with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp) / "fixture"
    data = base.with_suffix(".svm")
    folds = base.with_suffix(".folds")
    run(backend, "--check")
    # Interleave holdout rows with training rows and use nonconsecutive IDs
    # plus an implicit zero in column two.
    data.write_text("".join(f"{sign} 1:{sign * (20 + i)} 3:2\n"
                            for i in range(12) for sign in (-1, 1)))
    assignments = "".join(f"{i * 3} {i // 2 % 6 - 1}\n" for i in range(24))
    folds.write_text(assignments)
    reference = run("reference", base)
    repeated = run("reference", base)
    assert [r for r in reference if r[0] != "timing"] == [r for r in repeated if r[0] != "timing"]
    assert sum(r[0] == "held" and r[2] == r[3] for r in reference) == 4
    expected = [r for r in reference if r[0] in ("candidate", "best")]
    assert len(expected) == 10 and expected[-1][-1] == "20"
    assert expected[-1][1:] == expected[0][1:]  # tied, smallest C then gamma
    # The last cached gamma lost the tie. Rebuild only the kernel from distances.
    dest = Path(tmp) / "tied"
    tied = subprocess.run([exe, backend, base, "--twice", "--export", dest],
                          text=True, capture_output=True, check=True)
    assert tied.stdout.count("final_kernel,0,1,") == 2
    cold = dest / "cold" / "classifier.model"
    assert "gamma 3.0517578125e-05" in cold.read_text().splitlines()
    assert cold.read_bytes() == (dest / "warm" / "classifier.model").read_bytes()
    assert [r for r in csv.reader(tied.stdout.splitlines()) if r[0] == "held"] == [
        r for r in reference if r[0] == "held"] * 2
    pair = run(backend, base, twice=True)
    assert [r for r in pair if r[0] in ("candidate", "best")] == expected * 2
    assert pair.count(["counts", "1", "3", "45"]) == 2
    assert sum(r[0] == "timing" for r in pair) == 2
    assert pair[-1][0] == "threads"
    serial = run(backend, base, verify=True)
    concurrent = run(backend, base, twice=True, parallel=True, verify=True)
    assert [r for r in concurrent if r[0] in ("candidate", "best")] == expected * 2
    labels = next(r[2:] for r in serial if r[0] == "predictions")
    assert len(labels) == 9 * 20
    if backend == "cpu":
        for mode in ("reference", "cpu-repeat"):
            other = run(mode, base, parallel=True, verify=True)
            assert [r for r in other if r[0] in ("candidate", "best")] == expected
            assert next(r[2:] for r in other if r[0] == "predictions") == labels
    assert [r[2:] for r in concurrent if r[0] == "predictions"] == [labels, labels]
    assert concurrent.count(["counts", "1", "3", "45"]) == 2
    if backend == "cuda":
        overlapped = run(backend, base, twice=True, parallel=True, verify=True, overlap=True)
        assert [r for r in overlapped if r[0] not in ("overlap", "timing")] == [
            r for r in concurrent if r[0] != "timing"]
        assert len([r for r in overlapped if r[0] == "overlap"]) == 2
        run(backend, base.with_name("missing"), "open input", overlap=True)
    else:
        run(backend, base, "invalid flag", overlap=True)
    for mode in ([backend, "cpu-repeat"] if backend == "cpu" else [backend]):
        result = run(mode, base)
        assert [r for r in result if r[0] in ("candidate", "best")] == expected
        counts = ["9", "9"] if mode == "cpu-repeat" else ["1", "3"]
        assert ["counts", *counts, "45"] in result
    folds.write_text(assignments.replace("6 0\n", "6 -1\n").replace("42 0\n", "42 -1\n"))
    run(backend, base, "each fold")
    folds.write_text(assignments)
    data.write_text(data.read_text().replace("3:2", "1:2"))
    run(backend, base, "increasing")
    # A sparse input with an extreme column index would need over 30 TiB.
    # Reject it before dense expansion, including when CUDA is selected.
    data.write_text("1 2147483646:1\n-1 1:1\n" * 1000)
    folds.write_text("".join(f"{i} {i // 2 % 5}\n" for i in range(2000)))
    run(backend, base, "RAM required")
