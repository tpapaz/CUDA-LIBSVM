"""Shared file checks and ordinary LIBSVM inference for Phase 3 studies."""
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upstream_predictions(tools, directory, name, prefix=()):
    model = directory / "classifier.model"
    test = Path(name + ".held")
    ranges = directory / "classifier.range"
    with TemporaryDirectory() as tmp:
        if name == "automatic":
            scaled = Path(tmp) / "scaled"
            with scaled.open("wb") as out:
                subprocess.run([*prefix, tools / "svm-scale", "-r", ranges, test], stdout=out, check=True)
            test = scaled
        elif ranges.exists():
            raise ValueError("unexpected scaler for prepared features")
        predictions = Path(tmp) / "predictions"
        subprocess.run([*prefix, tools / "svm-predict", "-q", test, model, predictions], check=True)
        return predictions.read_text().split()
