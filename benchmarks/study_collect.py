"""Convert private worker logs into portable CSV and verify exported classifiers."""
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from exports import checksum, upstream_predictions

TOOLS = Path("out")


def write(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def labels(path):
    with path.open() as stream:
        return [row.split(maxsplit=1)[0] for row in stream]


def check_api(name, best, hashes, prefix, tools=TOOLS):
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "check.model"
        result = subprocess.check_output([*prefix, tools / "check_export", name, *best[:2], output],
                                         text=True)
        ranges = Path(str(output) + ".range")
        if (checksum(output), checksum(ranges) if ranges.exists() else "") != hashes:
            raise ValueError(f"{name} API export differs from timed model")
        return result.split()


def column(columns, values):
    key = tuple(values)
    return columns.setdefault(key, f"p{len(columns)+1}")


def collect(args, schedule):
    dest = Path("results")
    dest.mkdir(exist_ok=True)
    timings, scores, inputs = [], [], []
    for name in ("small", "prepared", "automatic"):
        print("Checking", name, flush=True)
        for ext in ("svm", "folds", "held"):
            path = Path(name + "." + ext)
            inputs.append([path.name, checksum(path)])
        train, held = labels(Path(name + ".svm")), labels(Path(name + ".held"))
        folds = [line.split() for line in Path(name + ".folds").read_text().splitlines()]
        n = len(train)
        if len(folds) != n or len(held) != (20 if name == "small" else 1000):
            raise ValueError("unexpected data length")
        predictions, validation, exports, native = {}, {}, {}, {}
        for case, method, trial in schedule(name == "small"):
            if case != name:
                continue
            run = Path("runs") / f"{name}-{method}-{trial}"
            if not (run / "done").exists():
                raise ValueError(f"incomplete run {run}")
            mem = json.loads((run / "memory.json").read_text())
            with (run / "log").open() as stream:
                rows = list(csv.reader(stream))
            fields = {r[0]: r[1:] for r in rows if r}
            grid = [r[1:] for r in rows if r[:1] == ["candidate"]]
            best = fields["best"]
            winner = min(grid, key=lambda r: (-int(r[2]), float(r[0]), float(r[1])))
            team, *cv = fields["predictions"]
            if best != winner or len(cv) != n * 9 or fields["timing"][:2] != [method, str(n)]:
                raise ValueError(f"invalid scores or predictions in {run}")
            key = [name, method, trial]
            for i, candidate in enumerate(grid):
                values = cv[i*n:(i+1)*n]
                scores.append([*key, *candidate, column(predictions, values)])
            directory = run / "model"
            model = directory / "classifier.model"
            external = method in ("thunder", "cuml")
            ranges = directory / ("bounds.npy" if external else "classifier.range")
            hashes = checksum(model), checksum(ranges) if name == "automatic" else ""
            if external:
                pairs = [r[2:] for r in rows if r[:1] == ["held"]]
                if [r[0] for r in pairs] != held:
                    raise ValueError("inconsistent validation split")
                predicted = [r[1] for r in pairs]
            else:
                if hashes not in exports:
                    exports[hashes] = upstream_predictions(TOOLS, directory, name, args.prefix)
                predicted = exports[hashes]
            api = ""
            if method == "cuda":
                if hashes not in native:
                    native[hashes] = check_api(name, best, hashes, args.prefix)
                api = column(validation, native[hashes])
            if len(predicted) != len(held) or any(len(v) != len(held) for v in native.values()):
                raise ValueError("missing held-out predictions")
            correct = sum(a == b for a, b in zip(predicted, held))
            timings.append([*key, team, *fields["timing"][1:], *fields.get("counts", ["", "", 45]),
                            *fields.get("final_kernel", [""]*3), *fields["refit"][1:],
                            mem["ram_kib"], mem["gpu_kib"], *best, correct,
                            column(validation, predicted), api, *hashes])
        write(dest / f"{name}-cv.csv", ["row", "fold", "label", *predictions.values()],
              zip(*zip(*folds), train, *predictions, strict=True))
        write(dest / f"{name}-held.csv", ["label", *validation.values()],
              zip(held, *validation, strict=True))
    write(dest / "inputs.csv", ["file", "sha256"], inputs)
    write(dest / "scores.csv", "dataset method trial C gamma correct cv".split(), scores)
    write(dest / "timings.csv",
          ("dataset method trial team n d load init upload distance rbf download pack solver search "
           "distances kernels fits extra_distances extra_kernels final_kernel fit save total ram_kib gpu_kib "
           "C gamma cv_correct held_correct held api model_sha256 range_sha256").split(), timings)
    (dest / "original-grid.csv").write_bytes(Path("original.model.scores.csv").read_bytes())
    write(dest / "original-folds.csv", ["row", "fold"],
          [line.split() for line in Path("original.model.folds").read_text().splitlines()])
