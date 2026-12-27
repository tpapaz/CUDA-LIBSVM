"""Run from a private working directory. Publish only the offline report inputs."""
import argparse
import csv
import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

from exports import checksum
from prepare import prepare

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BASE = HERE / "archive" / "phase-05"
FIVE_WAY = RESULTS / "five-way" / "timings.csv"
PRIMARY = ("prepared", "automatic")
GPU = ("cuda", "thunder", "cuml")
METHODS = ("reference", "cpu-repeat", "cpu", *GPU)
RUNS = Path("runs")


def smoke_data():
    rows = Path("train_set").read_text().splitlines()
    counts = {-1: 0, 1: 0}
    selected, held = {}, []
    for i, row in enumerate(rows):
        label = int(row.split(maxsplit=1)[0])
        n = counts[label]
        counts[label] += 1
        if n < 50:
            selected[i] = n % 5
        elif n < 60:
            held.append(row)
    if len(held) != 20:
        raise ValueError("unexpected sample")
    prepare("train_set", "small", rows, selected)
    Path("small.held").write_text("\n".join(held) + "\n", newline="\n")


def schedule(small):
    if small:
        for method in METHODS:
            yield "small", method, 1
        return
    for name in PRIMARY:
        for trial in range(1, 13):
            for method in (("cpu", "cuda") if trial % 2 else ("cuda", "cpu")):
                yield name, method, trial
        for method in ("cpu-repeat", "reference", "thunder", "cuml"):
            for trial in range(1, 4 if method in ("thunder", "cuml") else 2):
                yield name, method, trial


def observe(command, prefix, dest, device):
    import pynvml as nv
    # Replace the lightweight launcher in place so the PID survives a scheduler wrapper.
    pidfile = dest / "pid"
    launcher = ["sh", "-c", 'echo $$ > "$1"; shift; exec "$@"', "study", pidfile]
    ram = vram = 0
    with (dest / "log").open("w") as out, (dest / "err").open("w") as err:
        with sp.Popen([*prefix, *launcher, *command], stdout=out, stderr=err) as proc:
            pid = None
            while proc.poll() is None:
                if pid is None and pidfile.exists():
                    pid = int(pidfile.read_text() or 0) or None
                if pid:
                    try:
                        status = Path(f"/proc/{pid}/status").read_text()
                        for line in status.splitlines():
                            if line.startswith("VmHWM:"):
                                ram = max(ram, int(line.split()[1]))
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                    for task in nv.nvmlDeviceGetComputeRunningProcesses(device):
                        if task.pid == pid:
                            vram = max(vram, task.usedGpuMemory or 0)
                time.sleep(.001 if dest.name.startswith("small-") else .025)
    result = dict(exit=proc.returncode, ram_kib=ram, gpu_kib=vram // 1024)
    (dest / "memory.json").write_text(json.dumps(result))
    if proc.returncode:
        raise RuntimeError(f"{dest} failed, inspect private err and log files")
    return result


def command_for(name, method, dest):
    if method in ("thunder", "cuml"):
        return [sys.executable, HERE / "external.py", method, name, dest]
    command = ["out/pilot", method, name, "--parallel", "--verify", "--export", dest]
    if method == "cuda":
        command.append("--overlap-init")
    if name == "automatic":
        command.append("--minmax")
    return command


def run(args):
    import pynvml as nv
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(args.device)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS="8",
                      OPENBLAS_NUM_THREADS="8", OMP_WAIT_POLICY="PASSIVE", OMP_DYNAMIC="FALSE")
    if args.mode == "check":
        from importlib.metadata import version
        print(nv.nvmlDeviceGetName(device), nv.nvmlSystemGetDriverVersion())
        print("Free GPU MiB", nv.nvmlDeviceGetMemoryInfo(device).free // 2**20)
        print(next(line for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemAvailable:")))
        for package in ("cuml-cu12", "numpy", "cupy-cuda12x", "scikit-learn", "nvidia-ml-py"):
            print(package, version(package))
        for tool in ("pilot", "svm-predict", "svm-scale", "cuda-libsvm", "check_export"):
            print(tool, checksum(Path("out") / tool))
        sp.run([*args.prefix, sys.executable, "-c", "import thundersvm, cuml.svm"], check=True)
        return
    if args.mode == "collect":
        from study_collect import collect
        return collect(args, schedule)
    if args.mode == "small":
        smoke_data()
    elif not all((RUNS / f"small-{m}-1/done").exists() for m in METHODS):
        raise ValueError("complete the small study first")
    for name, method, trial in schedule(args.mode == "small"):
        dest = RUNS / f"{name}-{method}-{trial}"
        if (dest / "done").exists():
            continue
        if dest.exists():
            dest.rename(dest.with_name(f"{dest.name}-failed-{time.time_ns()}"))
        dest.mkdir(parents=True)
        print(dest, flush=True)
        result = observe(command_for(name, method, dest / "model"), args.prefix, dest, device)
        with (dest / "log").open() as file:
            rows = list(csv.reader(file))
        if (not result["ram_kib"] or (method in GPU) != bool(result["gpu_kib"])
                or sum(r[:1] == ["candidate"] for r in rows) != 9
                or not any(r[:1] == ["refit"] for r in rows)
                or not (dest / "model/classifier.model").stat().st_size):
            raise ValueError(f"{dest} incomplete or unexpected device usage")
        (dest / "done").touch()
    if args.mode == "small" and not Path("original.model").exists():
        sp.run([*args.prefix, "out/cuda-libsvm", "train", "small.svm", "--preset", "original",
                "--output", "original.model"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "small", "full", "collect", "figures", "gallery"])
    parser.add_argument("--output", type=Path, default=HERE.parent / "build" / "figures",
                        help="output directory for tables and figures")
    parser.add_argument("--results", type=Path, help="analyze a complete collection instead of the recorded trials")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--prefix", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if args.mode == "gallery":
        from figures import render
        render(args.output)
    elif args.mode == "figures":
        from figures import paired_plot
        from study_report import report
        # Both recorded studies share the same scores and predictions.
        timings = args.results / "timings.csv" if args.results else FIVE_WAY
        pairs, gates = report(timings, args.results or BASE, args.output)
        paired_plot(args.output, pairs, gates)
    else:
        run(args)
