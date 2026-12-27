"""Assemble review archives from source files and fresh CMake install trees."""
import argparse
import gzip
import hashlib
from pathlib import Path
import platform
import re
import subprocess
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text().strip()
BASE = f"cuda-libsvm-{VERSION}"
FIGURES = ("workflow", "overall", "runtime", "comparison", "reuse", "grid", "memory", "accuracy")
EXAMPLES = ("examples/CMakeLists.txt", "examples/train.cpp", "examples/train.svm", "examples/test.svm")


def select(root, names):
    root = root.resolve()
    files = {}
    for name in names:
        path = root / name
        if not path.is_file() or path.resolve() != path or not path.is_relative_to(root):
            raise ValueError(f"missing or linked package input {name}")
        files[name] = path
    return files


def source():
    # Name each input so local notes, extra datasets and experiments stay private.
    groups = {
        "src/v2": "data.hpp kernel.cpp kernel.cu kernel.hpp main.cpp scaling.hpp search.cpp search.hpp train.cpp",
        "tests": "api.cpp cli.py pilot.py training.py",
        "docs": "figures.md package.md release.md training.md",
        "benchmarks": ("README.md five-way-protocol.md requirements-study.txt check_export.cpp kernel.cpp pilot.cpp "
                       "refit_omp.cpp crossover_report.py exports.py external.py figures.py measure.py "
                       "measure_crossover.py measure_refits.py plot_crossover.py plot_refits.py plot_solvers.py "
                       "prepare.py startup.py study.py study_collect.py study_report.py summarize_scaling.py "
                       "training_report.py"),
    }
    results = {
        "five-way": "",
        "scaling": "scores.csv accuracy.csv",
        "release": "curve.csv cli.csv",
    }
    archive = {
        "pilot-01": "scores.csv heldout.csv",
        "pilot-02": "scores.csv",
        "pilot-03": "scores.csv search-times.png",
        "phase-03": "scores.csv heldout.csv",
        "refits": "refits.png",
        "crossover": "accuracy.csv scores.csv summary.csv crossover.png",
        "phase-05": ("attempts.csv inputs.csv manifest.json original-folds.csv original-grid.csv "
                     "pairs.csv release.csv scores.csv summary.csv paired.png "
                     "prepared-cv.csv prepared-held.csv automatic-cv.csv automatic-held.csv small-cv.csv small-held.csv"),
        "startup": "",
    }
    return select(ROOT, [
        "CMakeLists.txt", "VERSION", "CITATION.cff", "README.md", "NOTICE.md", "CHANGELOG.md",
        ".github/workflows/cpu.yml", ".node-version", ".gitignore", ".gitattributes", "LICENSE", "tools/package.py",
        "include/cuda_libsvm.hpp", "cmake/cuda_libsvmConfig.cmake", *EXAMPLES,
        *[f"{folder}/{file}" for folder, data in groups.items() for file in data.split()],
        *[f"docs/figures/{name}.svg" for name in FIGURES],
        *[f"benchmarks/results/{folder}/{file}" for folder, data in results.items()
          for file in ("README.md", "timings.csv", *data.split())],
        "benchmarks/archive/README.md", "benchmarks/archive/phase-04.md",
        *[f"benchmarks/archive/{folder}/{file}" for folder, data in archive.items()
          for file in ("README.md", "timings.csv", *data.split())],
    ])


def binary(prefix):
    if platform.machine().lower() not in ("x86_64", "amd64"):
        raise ValueError("use a native x86-64 build")
    win = platform.system() == "Windows"
    if not win and platform.system() != "Linux":
        raise ValueError("expected Windows or Linux")
    suffix = ".exe" if win else ""
    files = select(prefix, [
        *(f"bin/{tool}{suffix}" for tool in ("cuda-libsvm", "svm-scale", "svm-predict")),
        "include/cuda_libsvm.hpp", "lib/cuda_libsvm.lib" if win else "lib/libcuda_libsvm.a",
        *(f"lib/cmake/cuda_libsvm/cuda_libsvm{s}.cmake" for s in ("Config", "Targets", "Targets-release")),
        "share/cuda_libsvm/LIBSVM-COPYRIGHT", "share/cuda_libsvm/LICENSE",
        "share/cuda_libsvm/NOTICE.md", "share/cuda_libsvm/CHANGELOG.md", "share/cuda_libsvm/CITATION.cff",
    ])
    for rel, path in files.items():
        if rel.startswith(("lib/", "bin/")) and re.search(
                rb"(?:[A-Za-z]:[\\/]|/(?:home|tmp|mnt)/)[\w. -]+[\\/]", path.read_bytes()):
            raise ValueError(f"absolute build path in {rel}")
    build = subprocess.check_output([files["bin/cuda-libsvm"+suffix], "--version"], text=True).strip()
    match = re.fullmatch(rf"CUDA-LIBSVM {re.escape(VERSION)} \(nvcc (\d+\.\d+)\.\d+, LIBSVM 3\.37\)", build)
    if not match:
        raise ValueError(f"unexpected version {build}")
    files["README.md"] = select(ROOT, ["docs/package.md"])["docs/package.md"]
    files.update(select(ROOT, EXAMPLES))
    name = f"{BASE}-{'windows' if win else 'linux'}-x86_64-cuda{match[1]}"
    return name, files, ".zip" if win else ".tar.gz"


def archive(output, name, files, ext=".zip"):
    path = output / (name + ext)
    # Fixed timestamps, ordering and anonymous archive ownership.
    if ext == ".zip":
        with zipfile.ZipFile(path, "x") as package:
            for rel, src in sorted(files.items()):
                entry = zipfile.ZipInfo(f"{name}/{rel}")
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, src.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    else:
        with path.open("xb") as file, gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as data:
            with tarfile.open(fileobj=data, mode="w") as package:
                for rel, src in sorted(files.items()):
                    entry = tarfile.TarInfo(f"{name}/{rel}")
                    entry.size = src.stat().st_size
                    entry.mode = 0o755 if rel.startswith("bin/") else 0o644
                    with src.open("rb") as stream:
                        package.addfile(entry, stream)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for packages and SHA256SUMS")
    parser.add_argument("--install", type=Path, action="append", default=[], help="one native install tree per toolkit")
    parser.add_argument("--figures", type=Path, help="gallery directory with SVG, PNG and PDF exports")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    packages = [archive(args.output, BASE+"-source", source())]
    for prefix in args.install:
        packages.append(archive(args.output, *binary(prefix)))
    if args.figures:
        gallery = select(args.figures, [f"{n}.{e}" for n in FIGURES for e in ("svg", "pdf", "png")])
        for name in FIGURES:
            if gallery[name+".svg"].read_bytes() != (ROOT / "docs" / "figures" / (name+".svg")).read_bytes():
                raise ValueError(f"refresh docs/figures/{name}.svg before packaging")
        gallery.update(select(ROOT, ["NOTICE.md", "LICENSE"]))
        packages.append(archive(args.output, BASE+"-figures", gallery))
    with (args.output / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as sums:
        for path in sorted(packages):
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, sep="  ", file=sums)


if __name__ == "__main__":
    main()
