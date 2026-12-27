"""Validate all paired exports and score each distinct model with upstream LIBSVM."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median

from exports import checksum, upstream_predictions
from measure_crossover import MODES, SIZES, THREADS, pairs
from prepare import CURVE_SIZES

parser = argparse.ArgumentParser()
parser.add_argument("tools", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--release", action="store_true", help="validate production startup and write curve.csv")
parser.add_argument("--prefix", nargs=argparse.REMAINDER, default=[])
args = parser.parse_args()
results = args.results
sizes = CURVE_SIZES if args.release else SIZES
baseline, artifacts, samples = {}, {}, {}
timings, scores, accuracy = [], [], []


def write(filename, columns, rows):
    with (results / filename).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns.split(","))
        writer.writerows(rows)


for repeat, n, mode, backend in pairs(sizes):
    path = results / f"{repeat}-{mode}-{n}-{backend}"
    with path.with_suffix(".log").open() as source:
        log = list(csv.reader(source))
    if args.release and backend == "cuda":
        for offset in (16, 0):
            tag, duration = log.pop(offset)
            if tag != "overlap" or not float(duration) > 0:
                raise ValueError(f"{path}: missing concurrent CUDA start")
    if log.pop() != ["threads", str(THREADS), str(THREADS)] or len(log) != 30:
        raise ValueError(f"{path}: unexpected budget or incomplete pair")
    automatic = mode == "automatic"
    key = mode, n
    for state, start in (("cold", 0), ("warm", 15)):
        grid = log[start:start+9]
        best, counts, timing, extra, fit, predictions = log[start+9:start+15]
        winner = min(grid, key=lambda r: (-int(r[3]), float(r[1]), float(r[2])))
        passes = 5 if automatic else 1
        rebuild = automatic or float(winner[2]) != 2**-11
        if (any(r[0] != "candidate" for r in grid) or best != ["best", *winner[1:]]
                or counts != ["counts", str(passes), str(3 * passes), "45"]
                or timing[:4] != ["timing", backend, str(n), "5000"]
                or extra[:3] != ["final_kernel", str(int(automatic)), str(int(rebuild))]
                or fit[:2] != ["refit", str(n)]
                or predictions[:2] != ["predictions", str(min(THREADS, 15 // passes))]
                or len(predictions) != 2 + n * 9):
            raise ValueError(f"{path}/{state}: incorrect winner or work counts")
        dest = path / state
        model = checksum(dest / "classifier.model")
        ranges = checksum(dest / "classifier.range") if automatic else ""
        cv = ",".join(predictions[2:]).encode("ascii")
        if key not in baseline:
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

summary = []
for mode in MODES:
    for n in sizes:
        for state in ("cold", "warm"):
            cpu, cuda = ([samples[mode, n, state, i, b] for i in range(1, 4)] for b in ("cpu", "cuda"))
            ratios = [a / b for a, b in zip(cpu, cuda)]
            summary.append([mode, n, state, median(cpu), median(cuda), median(ratios),
                            min(ratios), max(ratios), sum(x > 1 for x in ratios)])

if args.release:
    if len(artifacts) != len(MODES) * len(sizes):
        raise ValueError("model hashes differ within a workload")
    write("curve.csv", "dataset,n,round,backend,input_to_model",
          ([mode, n, i, b, samples[mode, n, "cold", i, b]] for i, n, mode, b in pairs(sizes)))
    raise SystemExit

write("timings.csv", "dataset,round,state,threads,backend,n,d,load,init,upload,distance,rbf,download,pack,"
      "solver,search,extra_distances,extra_kernels,final_kernel_seconds,fit,save,input_to_model,"
      "model_sha256,range_sha256,cv_sha256", timings)
write("summary.csv", "dataset,n,state,cpu_seconds,cuda_seconds,median_ratio,min_ratio,max_ratio,cuda_wins", summary)
write("scores.csv", "dataset,n,result,C,gamma,correct", scores)
write("accuracy.csv", "dataset,n,held_correct,model_sha256,held_sha256", accuracy)
