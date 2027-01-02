"""One ``fit`` (and ``transform``) of each tool on a benchmark case: min_freq 2%, at most 5 bins for both."""

import contextlib
import io
import time
import warnings

import numpy as np
import pandas as pd

MIN_FREQ, MAX_BINS = 0.02, 5


def quiet(function, *args, **kwargs):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def make_carver(case: dict, evaluator=None, **config):
    """Default carver of the target type of ``case``."""
    from AutoCarver import BinaryCarver, ContinuousCarver, Features, MulticlassCarver, OrdinalCarver

    carvers = {
        "binary": BinaryCarver,
        "multiclass": MulticlassCarver,
        "ordinal": OrdinalCarver,
        "continuous": ContinuousCarver,
    }
    features = Features(
        numericals=case["numericals"],
        categoricals=case["categoricals"],
        ordinals=case.get("ordinals"),
        datetimes=case.get("datetimes"),
        nested=case.get("nested"),
    )
    return carvers[case["target"]](
        features, min_freq=MIN_FREQ, max_n_mod=MAX_BINS, combination_evaluator=evaluator, config=config or None
    )


def time_autocarver(case: dict, dev: bool, evaluator=None, n_jobs: int = 1) -> dict:
    validation = {"X_dev": case["X_dev"], "y_dev": case["y_dev"]} if dev else {}
    start = time.perf_counter()
    carver = quiet(make_carver, case, evaluator, n_jobs=n_jobs)
    quiet(carver.fit, case["X"], case["y"], **validation)
    fitted = time.perf_counter()
    quiet(carver.transform, case["X"])
    columns = len(carver.features) + len(carver.dropped_features)
    return {"fit": fitted - start, "transform": time.perf_counter() - fitted, "columns": columns}


def time_optbinning(case: dict, n_jobs: int = 1, repeats: int = 1) -> dict:
    """Settings of the binning study (model_eval_fair.py). There is no dev sample in optbinning.

    Ordinal and datetime features are given as numbers, a nested one as its finest column, an ordinal target as a
    continuous one. optbinning has no categorical features for multiclass targets: they are left out.
    """
    from optbinning import BinningProcess

    X, y = case["X"].copy(), case["y"]
    numbers, categoricals = list(case["numericals"]), [*case["categoricals"], *case.get("nested", {})]
    for name, order in case.get("ordinals", {}).items():
        X[name] = X[name].map({value: i for i, value in enumerate(order)}).astype(float)
        numbers.append(name)
    for name, reference in case.get("datetimes", []):
        X[name] = (X[name] - pd.Timestamp(reference)).dt.total_seconds()
        numbers.append(name)
    categoricals = [c for c in categoricals if (X[c].value_counts(normalize=True) >= MIN_FREQ).any()]
    if case["target"] == "multiclass":
        categoricals = []
    if case["target"] in ("continuous", "ordinal"):
        # whole numbers would be read as classes; a constant shift does not change the bins
        y = y + 0.5 * bool((y % 1 == 0).all())
    if case["target"] == "multiclass":
        y = pd.Series(np.unique(y.astype(str), return_inverse=True)[1], index=y.index)
        params = {}
    else:
        params = {c: {"cat_cutoff": MIN_FREQ} for c in categoricals} | {c: {"monotonic_trend": None} for c in numbers}
    names = categoricals + numbers
    X = X[names]

    start = time.perf_counter()
    process = BinningProcess(
        variable_names=names,
        categorical_variables=categoricals,
        min_prebin_size=MIN_FREQ,
        max_n_bins=MAX_BINS,
        binning_fit_params=params,
        n_jobs=n_jobs,
    )
    quiet(process.fit, X, y)
    fitted = time.perf_counter()
    transforms = []
    for _ in range(repeats):
        begun = time.perf_counter()
        quiet(process.transform, X, metric="indices")
        transforms.append(time.perf_counter() - begun)
    return {"fit": fitted - start, "transform": transforms[0], "transforms": transforms, "columns": len(names)}
