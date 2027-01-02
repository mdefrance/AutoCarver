"""Transform: outputs of two versions compared, and time against optbinning. Carvers are fitted once.

    python transform.py fit DIR                                    # fits the carvers, saves them to DIR
    python transform.py freeze DIR --code PATH_TO_THE_OLD_VERSION  # transforms with them, saves the outputs
    python transform.py compare DIR
    python transform.py time DIR OUT.json [--code PATH] [--repeats 7] [--optbinning]

Outputs cover the train and dev samples of every dataset, and awkward variants of them: missing values of several kinds,
unseen values, empty samples, other dtypes, ``copy=False``. Dtypes, values, errors, warnings, and what happened to the
input are compared.
"""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import cases  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tools  # noqa: E402

CONFIGS = {
    "default": {},
    "labels": {"ordinal_encoding": False},
    "keep_nan": {"dropna": False},
    "keep_nan_labels": {"dropna": False, "ordinal_encoding": False},
}


def names(timed: bool = False) -> list[str]:
    large = [f"large/{path.stem}" for path in sorted((cases.DATA / "large").glob("*.pkl"))]
    return [name for name in cases.names() if not (timed and name.startswith("synthetic"))] + large


def files(folder: Path, timed: bool = False):
    """``(case name, configuration, file)`` of every fitted carver."""
    for name in names(timed):
        for config in CONFIGS if name.endswith("-1000") and not timed else ("default",):
            file = folder / f"{name.replace('/', '__')}-{config}.json"
            # a carver that kept no feature cannot be loaded back
            if not file.exists() or len(json.loads(file.read_text())["features"]) > 1:
                yield name, config, file


def load(name: str, file: Path):
    import AutoCarver

    target = cases.load(name)["target"]
    return getattr(AutoCarver, f"{target.capitalize()}Carver").load(file)


def variants(case: dict):
    """Awkward versions of a dataset, by name."""
    X = case["X"].iloc[:1000]
    words = [*case["categoricals"], *case.get("ordinals", {}), *case.get("nested", {})]
    numbers = list(case["numericals"])
    yield "train", case["X"]
    yield "dev", case["X_dev"]
    yield "empty", X.iloc[:0]
    yield "one row", X.iloc[[3]]
    yield "shuffled index", X.iloc[::-1].set_axis(np.arange(len(X)) // 2)
    for missing in (np.nan, None):
        some, every = X.copy(), X.copy()
        for i, column in enumerate(X.columns):
            if missing is not None or column in words:
                some[column] = some[column].where(np.arange(len(X)) % 7 != i % 7, missing)
                every[column] = pd.Series(missing, index=X.index, dtype=object if column in words else None)
        yield f"some {missing}", some
        yield f"only {missing}", every
        for column in X.columns:
            yield f"some {missing} in {column}", X.assign(**{column: some[column]})
    for column in words:
        yield f"unseen in {column}", X.assign(**{column: X[column].where(np.arange(len(X)) % 5 != 0, "never seen")})
        yield f"numbers in {column}", X.assign(**{column: np.arange(len(X)) % 3})
        yield f"sentinel in {column}", X.assign(**{column: X[column].where(np.arange(len(X)) % 5 != 0, "__NAN__")})
    for kind in ("category", "string", "str"):
        yield f"{kind} words", X.astype(dict.fromkeys(words, kind))
    for kind in ("float32", "Float64", "object"):
        yield f"{kind} numbers", X.astype(dict.fromkeys(numbers, kind))
        yield (
            f"{kind} numbers without missing",
            X.fillna(dict.fromkeys(numbers, 0)).astype(dict.fromkeys(numbers, kind)),
        )
    yield "int numbers", X.fillna(dict.fromkeys(numbers, 0)).astype(dict.fromkeys(numbers, "int64"))
    yield "sentinel numbers", X.assign(**{c: X[c].astype(object).where(X[c].notna(), "__NAN__") for c in numbers})
    yield "infinite numbers", X.assign(**{c: np.resize([np.inf, -np.inf, 0.0], len(X)) for c in numbers})
    yield "other columns", X.assign(more=1, words="a")[["words", *X.columns[::-1], "more"]]


def described(X: pd.DataFrame) -> list:
    """Every cell with its type, and the dtypes."""
    out: list = [hashlib.sha1(repr(list(X.index)).encode()).hexdigest()]
    for column in X:
        values = X[column]
        distinct = {f"{type(value).__name__} {value!r}" for value in (values if len(X) < 5000 else pd.unique(values))}
        cells = hashlib.sha1(pd.util.hash_pandas_object(values.astype(object), index=False).to_numpy().tobytes())
        out.append((column, str(values.dtype), sorted(distinct)[:50], cells.hexdigest()))
    return out


def outcome(name: str, file: Path) -> dict:
    out = {}
    for variant, X in variants(cases.load(name)):
        for copy in (True, False):
            carver, given = load(name, file), X.copy()
            carver.config["copy"] = copy
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    moved = carver.transform(given)
                    found = [described(moved), copy or moved is given, not copy or described(given) == described(X)]
                except Exception as error:  # noqa: BLE001 - errors are part of the behaviour
                    found = f"{type(error).__name__}: {error}"
            values = [(feature.version, feature.content, feature.labels) for feature in carver.features]
            out[variant, copy] = found, sorted({str(w.message) for w in caught}), repr(values)
    return out


def timings(folder: Path, repeats: int, optbinning: bool) -> list[dict]:
    out = []
    for name, _, file in files(folder, timed=True):
        case, carver = cases.load(name), load(name, file)
        tools.quiet(carver.transform, case["X"])
        spent = []
        for _ in range(repeats):
            start = time.perf_counter()
            carver.transform(case["X"])
            spent.append(time.perf_counter() - start)
        entry = {"case": name, "target": case["target"], "rows": len(case["X"]), "autocarver": spent}
        if optbinning:
            entry["optbinning"] = tools.time_optbinning(case, repeats=repeats)["transforms"]
        out.append(entry)
        medians = {
            tool: round(statistics.median(entry[tool]) * 1000, 1) for tool in entry if "arv" in tool or "opt" in tool
        }
        print(f"{name:32}{medians} ms", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "freeze", "compare", "time"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--code", type=Path, default=Path(__file__).parent.parent)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--optbinning", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    if args.action == "time":
        args.out.write_text(json.dumps(timings(args.folder, args.repeats, args.optbinning), indent=1))
        sys.exit()
    args.folder.mkdir(exist_ok=True, parents=True)
    checked = changed = 0
    for name, config, file in files(args.folder):
        if args.action == "fit":
            case = cases.load(name)
            carver = tools.quiet(tools.make_carver, case, **CONFIGS[config])
            tools.quiet(carver.fit, case["X"], case["y"], X_dev=case["X_dev"], y_dev=case["y_dev"])
            carver.save(file)
            continue
        found, frozen = outcome(name, file), file.with_suffix(".pkl")
        if args.action == "freeze":
            frozen.write_bytes(pickle.dumps(found))
            checked += len(found)
            continue
        for key, before in pickle.loads(frozen.read_bytes()).items():
            checked += 1
            if before != found[key]:
                changed += 1
                parts = [(a, b) for a, b in zip(before, found[key]) if a != b]
                print(name, config, key, *(f"\n   {str(a)[:600]}\n   became {str(b)[:600]}" for a, b in parts[:2]))
    if args.action != "fit":
        print(f"{checked} transforms" + (f", {changed} with differences" if args.action == "compare" else " frozen"))
    sys.exit(bool(changed))
