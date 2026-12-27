"""Validate matched trials and score each distinct export with upstream LIBSVM."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median

from exports import checksum, upstream_predictions
from measure_crossover import MODES, RELEASE_METHODS, SIZES, THREADS, schedule
from prepare import CURVE_SIZES

parser = argparse.ArgumentParser()
parser.add_argument("tools", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--release", action="store_true", help="validate all three methods in fresh processes")
parser.add_argument("--prefix", nargs=argparse.REMAINDER, default=[])
args = parser.parse_args()
results = args.results
sizes = CURVE_SIZES if args.release else SIZES
baseline, artifacts, samples, models = {}, {}, {}, {}
timings, scores, accuracy = [], [], []


def write(filename, columns, rows):
    with (results / filename).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns.split(","))
        writer.writerows(rows)


states = ("cold",) if args.release else ("cold", "warm")
for repeat, n, mode, backend in schedule(args.release):
    path = results / f"{repeat}-{mode}-{n}-{backend}"
    with path.with_suffix(".log").open() as source:
        log = list(csv.reader(source))
    if args.release and backend == "cuda":
        tag, duration = log.pop(0)
        if tag != "overlap" or not 0 < float(duration) < float("inf"):
            raise ValueError(f"{path}: missing concurrent CUDA start")
    if not args.release and log.pop() != ["threads", str(THREADS), str(THREADS)]:
        raise ValueError(f"{path}: unexpected thread budget")
    if len(log) != 15 * len(states):
        raise ValueError(f"{path}: incomplete or unexpected export")
    automatic = mode == "automatic"
    direct = backend == "reference"
    fold_kernels = automatic and not direct
    key = mode, n
    for index, state in enumerate(states):
        start = 15 * index
        grid = log[start:start+9]
        best, counts, timing, extra, fit, predictions = log[start+9:start+15]
        if any(len(r) != 4 or r[0] != "candidate" for r in grid):
            raise ValueError(f"{path}/{state}: incomplete grid")
        winner = min(grid, key=lambda r: (-int(r[3]), float(r[1]), float(r[2])))
        passes = 0 if direct else (5 if automatic else 1)
        rebuild = not direct and (automatic or float(winner[2]) != 2**-11)
        workers = 3 if fold_kernels else THREADS
        if (best != ["best", *winner[1:]]
                or counts != ["counts", str(passes), str(3 * passes), "45"]
                or len(timing) != 13 or timing[:4] != ["timing", backend, str(n), "5000"]
                or len(extra) != 4 or extra[:3] != ["final_kernel", str(int(fold_kernels)), str(int(rebuild))]
                or len(fit) != 5 or fit[:2] != ["refit", str(n)] or not 0 < float(fit[-1]) < float("inf")
                or predictions[:2] != ["predictions", str(workers)]
                or len(predictions) != 2 + n * 9):
            raise ValueError(f"{path}/{state}: incorrect winner or work counts")
        dest = path if args.release else path / state
        if (dest / "classifier.range").is_file() != automatic:
            raise ValueError(f"{dest}: unexpected or missing scale range")
        model = checksum(dest / "classifier.model")
        if args.release and models.setdefault((mode, n, backend), model) != model:
            raise ValueError(f"{dest}: this method produced a different model across rounds")
        ranges = checksum(dest / "classifier.range") if automatic else ""
        cv = ",".join(predictions[2:]).encode("ascii")
        if key not in baseline:
            with Path(f"{mode}-{n}.svm").open() as source:
                truth = [line.split(maxsplit=1)[0] for line in source]
            for i, candidate in enumerate(grid):
                labels = predictions[2+i*n:2+(i+1)*n]
                if sum(a == b for a, b in zip(labels, truth, strict=True)) != int(candidate[3]):
                    raise ValueError(f"{dest}: inconsistent validation score")
            baseline[key] = grid, cv, ranges
            scores.extend([mode, n, *r] for r in [*grid, best])
        elif baseline[key] != (grid, cv, ranges):
            raise ValueError(f"{dest}: inconsistent scores, CV labels or range")
        artifacts.setdefault((mode, n, model), dest)
        samples[mode, n, state, repeat, backend] = float(fit[-1])
        timings.append([mode, repeat, state, THREADS, *timing[1:], *extra[1:], *fit[2:],
                        model, ranges, hashlib.sha256(cv).hexdigest()])

held = {}
for (mode, n, model), dest in artifacts.items():
    truth = [line.split(maxsplit=1)[0] for line in Path(mode + ".held").read_text().splitlines()]
    labels = upstream_predictions(args.tools, dest, mode, args.prefix)
    if len(labels) != 1000 or len(truth) != 1000 or labels != held.setdefault((mode, n), labels):
        raise ValueError(f"{dest}: held-out label mismatch")
    correct = sum(a == b for a, b in zip(labels, truth))
    accuracy.append([mode, n, correct, model, hashlib.sha256(",".join(labels).encode()).hexdigest()])
    print(mode, n, correct, "of 1000", flush=True)

# Keep the evidence for every distinct model, including any byte-level differences.
write("timings.csv", "dataset,round,state,threads,backend,n,d,load,init,upload,distance,rbf,download,pack,"
      "solver,search,extra_distances,extra_kernels,final_kernel_seconds,fit,save,input_to_model,"
      "model_sha256,range_sha256,cv_sha256", timings)
write("scores.csv", "dataset,n,result,C,gamma,correct", scores)
write("accuracy.csv", "dataset,n,held_correct,model_sha256,held_sha256", accuracy)

if args.release:
    differences = [f"{mode} {n}" for mode, n in baseline
                   if len({models[mode, n, b] for b in RELEASE_METHODS}) > 1]
    if differences:
        raise ValueError(f"model bytes differ across methods for {', '.join(differences)}. "
                         "Predictions match. See timings.csv and accuracy.csv.")

else:
    summary = []
    for mode in MODES:
        for n in sizes:
            for state in states:
                cpu, cuda = ([samples[mode, n, state, i, b] for i in range(1, 4)] for b in ("cpu", "cuda"))
                ratios = [a / b for a, b in zip(cpu, cuda)]
                summary.append([mode, n, state, median(cpu), median(cuda), median(ratios),
                                min(ratios), max(ratios), sum(x > 1 for x in ratios)])
    write("summary.csv", "dataset,n,state,cpu_seconds,cuda_seconds,median_ratio,min_ratio,max_ratio,cuda_wins", summary)
