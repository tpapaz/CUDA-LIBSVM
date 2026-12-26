"""One fresh Python solver process. Emit the same candidate order as pilot."""
import pickle
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from sklearn.datasets import load_svmlight_file


def scale(x, bounds):
    low, high = bounds
    span = high - low
    result = np.zeros_like(x)
    np.divide(2 * (x - low), span, out=result, where=span != 0)
    result[:, span != 0] -= 1
    return result


def run(mode, name, output):
    if mode == "cuml":
        from cuml.svm import SVC
        options = dict(output_type="numpy", cache_size=256)
    else:
        from thundersvm import SVC
        options = dict(gpu_id=0, n_jobs=8, max_mem_size=1024)

    def fit(x, y, params):
        c, gamma = params
        return SVC(C=c, gamma=gamma, kernel="rbf", tol=.001, **options).fit(x, y)

    start = clock()
    features, y = load_svmlight_file(name + ".svm", zero_based=False)
    x = features.toarray()
    del features
    folds = np.loadtxt(name + ".folds", dtype=int)[:, 1]
    loaded = clock()
    automatic = name == "automatic"
    grid = [(c, 2.**g) for g in (-15, -13, -11) for c in (.5, 2, 8)]
    predictions = np.empty((len(grid), len(y)), dtype=int)
    solver = 0.
    for fold in range(5):
        val = folds == fold
        train = x[~val]
        test = x[val]
        if automatic:
            bounds = train.min(axis=0), train.max(axis=0)
            train, test = scale(train, bounds), scale(test, bounds)
        begin = clock()
        for row, params in zip(predictions, grid):
            model = fit(train, y[~val], params)
            row[val] = model.predict(test).ravel()
            del model
        solver += clock() - begin
    scores = (predictions == y).sum(axis=1)
    best = min(range(len(grid)), key=lambda i: (-scores[i], grid[i]))
    searched = clock()
    if automatic:
        bounds = x.min(axis=0), x.max(axis=0)
        x = scale(x, bounds)
    before_fit = clock()
    model = fit(x, y, grid[best])
    before_save = clock()
    output.mkdir()
    if automatic:
        np.save(output / "bounds", bounds)
    path = output / "classifier.model"
    if mode == "cuml":
        with path.open("wb") as file:
            pickle.dump(model, file, protocol=5)
    else:
        model.save_to_file(str(path))
    saved = clock()
    for params, score in zip(grid, scores):
        print("candidate", *params, score, sep=",")
    print("best", *grid[best], scores[best], sep=",")
    print("timing", mode, *x.shape, loaded-start, *[""]*6, solver, searched-loaded, sep=",")
    print("refit", len(y), before_save-before_fit, saved-before_save, saved-start, sep=",")
    print("predictions", "", *predictions.ravel(), sep=",")
    held, truth = load_svmlight_file(name + ".held", n_features=x.shape[1], zero_based=False)
    test = held.toarray()
    if automatic:
        test = scale(test, bounds)
    for i, (label, pred) in enumerate(zip(truth, model.predict(test).ravel())):
        print("held", i, int(label), int(pred), sep=",")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
