"""Check Phase 3 exports with upstream commands and summarize timed runs."""
import argparse
import csv
import hashlib
from pathlib import Path
from exports import checksum, upstream_predictions

parser = argparse.ArgumentParser()
parser.add_argument("tools", type=Path, help="directory with svm-scale and svm-predict")
parser.add_argument("results", type=Path, help="directory containing export folders and .log files")
parser.add_argument("--refits", action="store_true", help="compare serial, OpenMP and kernel refits")
args = parser.parse_args()
results = args.results
times, scores, heldout = [], [], []


def configurations():
    for backend in ("cpu", "cuda"):
        if not args.refits:
            yield backend, results, "", 0
            continue
        yield backend, results / "serial", "serial", 0
        for i in range(1, 4):
            for strategy in ("omp", "kernel"):
                yield backend, results / f"{strategy}-{i}", strategy, i


for name, n, counts in [("prepared", 4000, ["1", "3"]), ("automatic", 6000, ["5", "15"])]:
    baseline = None
    verified = {}
    truth = [line.split(maxsplit=1)[0] for line in Path(name + ".held").read_text().splitlines()]
    for backend, folder, strategy, repeat in configurations():
        directory = folder / f"{name}-{backend}"
        with directory.with_suffix(".log").open() as f:
            log = list(csv.reader(f))
        candidates = [r for r in log if r[0] in ("candidate", "best")]
        held = [r for r in log if r[0] == "held"]
        cv = next(r[2:] for r in log if r[0] == "predictions")
        timing = next(r for r in log if r[0] == "timing")
        refit = next(r for r in log if r[0] == "refit")
        if (len(candidates) != 10 or len(cv) != n * 9 or len(held) != 1000 or
                [r[2] for r in held] != truth or refit[1] != str(n) or
                timing[1:3] != [backend, str(n)] or ["counts", *counts, "45"] not in log):
            raise ValueError(f"{directory}: unexpected inputs, work counts or outputs")
        model = checksum(directory / "classifier.model")
        ranges = checksum(directory / "classifier.range") if name == "automatic" else ""
        key = (model, ranges)
        if key not in verified:
            verified[key] = upstream_predictions(args.tools, directory, name)
        if [r[3] for r in held] != verified[key]:
            raise ValueError(f"{directory}: exported predictions differ from in-memory predictions")
        extra = []
        if args.refits:
            workers = next(r[1] for r in log if r[0] == "predictions")
            if workers != ("15" if name == "prepared" else "3"):
                raise ValueError(f"{directory}: unexpected search team")
            work = next((r[1:] for r in log if r[0] == "final_kernel"), None)
            expected = ["1", "1"] if strategy == "kernel" and name == "automatic" else ["0", "0"]
            if not work or work[:2] != expected:
                raise ValueError(f"{directory}: unexpected final kernel counts")
            digest = hashlib.sha256(",".join(cv).encode("ascii")).hexdigest()
            extra = [strategy, repeat, workers, *work, digest]
        if baseline is None:
            baseline = candidates, cv, held, ranges
            scores.extend([name, *r] for r in candidates)
            heldout.extend([name, *r[1:]] for r in held)
        elif baseline != (candidates, cv, held, ranges) or len(verified) != 1:
            raise ValueError(f"{directory}: predictions, scores or artifacts differ from serial CPU")
        correct = sum(r[2] == r[3] for r in held)
        times.append([name, *timing[1:], *refit[2:], correct, model, ranges, *extra])
        print(directory, "held-out correct", correct, "of", len(held), flush=True)


def write(name, header, rows):
    with (results / name).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header.split(","))
        writer.writerows(rows)


columns = ("dataset,backend,n,d,load,init,upload,distance,rbf,download,pack,solver,"
           "search,fit,save,input_to_model,held_correct,model_sha256,range_sha256")
if args.refits:
    columns += ",refit,round,cv_workers,extra_distances,extra_kernels,final_kernel_seconds,cv_sha256"
write("timings.csv", columns, times)
write("scores.csv", "dataset,result,C,gamma,correct", scores)
write("heldout.csv", "dataset,source_row,label,prediction", heldout)
