"""Freezes the outputs of a version of AutoCarver, or compares another version with them.

    python reference.py freeze DIR --code PATH_TO_BASELINE [--jobs 4] [--only TEXT]
    python reference.py compare DIR [--code PATH] [--jobs 4] [--only TEXT]

Kept for each fit: kept and dropped features, the serialized carver (values, statistics, full history), the summary, the
transformed train and dev samples, warnings and prints. Floats may differ by 1e-9, the rest must be equal.
"""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import cases  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EVALUATORS = {
    "binary": ["TschuprowtCombinations", "CramervCombinations", "BicCombinations"],
    "multiclass": ["TschuprowtMulticlassCombinations", "CramervMulticlassCombinations"],
    "ordinal": ["KendallTauCCombinations", "KendallTauBCombinations", "SomersDCombinations"],
    "continuous": ["KruskalCombinations"],
}
RATES = {
    "binary": ["OddsRatio", "Woe"],
    "multiclass": [],
    "ordinal": ["TargetMeanLevel"],
    "continuous": ["TargetMedian"],
}
CONFIGS = {
    "default": {},
    "no_dropna": {"config": {"dropna": False}},
    "no_signal_test": {"config": {"signal_alpha": None}},
    "no_rescue": {"config": {"rescue_rare": False}},
    "escalate": {"config": {"dp_escalate": True, "signal_alpha": 0.5}, "min_freq": 0.08, "max_n_mod": 4},
    "labels": {"config": {"ordinal_encoding": False}},
    "verbose": {"config": {"verbose": True}},
    "cv": {"cv": 3},
    "two_bins": {"max_n_mod": 2},
    "seven_bins": {"max_n_mod": 7, "min_freq": 0.1},
    "alpha": {"config": {"min_freq_alpha": 1.0}},
}


def fuzz(seed: int) -> dict:
    """Small awkward samples: ties, rare or empty modalities, constant targets by group, dev unlike train."""
    rng = np.random.default_rng([seed, 99])
    target = cases.TARGETS[seed % 4]
    case = cases.synthetic(target, int(rng.choice([80, 150, 300, 600])))
    rounding = int(rng.integers(0, 3))
    for part in ("X", "X_dev"):
        X = case[part].copy()
        for column in ("num", "num_nan", "num_u"):
            X[column] = X[column].round(rounding)
        if rng.random() < 0.3:
            X["num_noise"] = np.where(X["num_noise"] > 1.5, 1.0, np.where(X["num_noise"] > -0.5, 0.0, np.nan))
        case[part] = X
    if target == "continuous" and rng.random() < 0.5:
        case["y"], case["y_dev"] = case["y"].round(), case["y_dev"].round()
    if rng.random() < 0.3:  # dev sample drawn from elsewhere: rank inversions
        case["y_dev"] = pd.Series(rng.permutation(case["y_dev"].to_numpy()), name="target")
    if not case["X"]["num_noise"].isna().any():
        case["X_dev"]["num_noise"] = case["X_dev"]["num_noise"].fillna(0.0)
    # categories unseen on train are refused by the library
    for column in ("cat", "cat_nan", "cat_noise", "town"):
        seen = case["X"][column].dropna().unique()
        dev = case["X_dev"][column]
        case["X_dev"][column] = dev.where(dev.isin(seen) | dev.isna(), seen[0])
    for column in case["X"]:
        if not case["X"][column].isna().any():
            case["X_dev"][column] = case["X_dev"][column].fillna(case["X"][column].iloc[0])
    return case


def jobs() -> dict[str, dict]:
    """``name -> settings`` of every reference fit."""
    out = {}
    for name in cases.names():
        rows = int(name.rsplit("-", 1)[1])
        if rows <= 5000:
            out[f"{name}/dev"] = {"case": name, "dev": True}
    for target in cases.TARGETS:
        case = f"synthetic_{target}-1000"
        out[f"{case}/train_only"] = {"case": case, "dev": False}
        for evaluator in EVALUATORS[target]:
            out[f"{case}/{evaluator}"] = {"case": case, "dev": True, "evaluator": evaluator}
            out[f"{case}/{evaluator}/no_signal_test"] = {
                "case": case, "dev": True, "evaluator": evaluator, "min_freq": 0.05, "config": {"signal_alpha": None},
            }  # fmt: skip
        for rate in RATES[target]:
            out[f"{case}/{rate}"] = {"case": case, "dev": True, "rate": rate, "min_freq": 0.05}
        for name, settings in CONFIGS.items():
            if name != "default":
                out[f"{case}/{name}"] = {"case": case, "dev": name != "cv", "min_freq": 0.05, **settings}
    for path in sorted((cases.DATA / "large").glob("*.pkl")):
        out[f"large/{path.stem}"] = {"case": f"large/{path.stem}", "dev": True}
    for seed in range(240):
        target = cases.TARGETS[seed % 4]
        evaluators = [None, None, *EVALUATORS[target]]
        config = list(CONFIGS)[seed // 4 % len(CONFIGS)]
        settings = {"min_freq": 0.1 if seed % 3 else 0.06, **CONFIGS[config]}
        evaluator = evaluators[seed // 4 % len(evaluators)]
        out[f"fuzz-{seed}/{target}/{config}/{evaluator}"] = {
            "case": seed, "dev": seed % 5 != 0, "evaluator": evaluator, **settings,
        }  # fmt: skip
    return out


def outputs(settings: dict) -> dict:
    """Everything a user can read from one fit."""
    import AutoCarver.combinations as combinations
    from AutoCarver import BinaryCarver, ContinuousCarver, Features, MulticlassCarver, OrdinalCarver
    from AutoCarver.combinations.binary import binary_target_rates
    from AutoCarver.combinations.continuous import continuous_target_rates
    from AutoCarver.combinations.ordinal import ordinal_target_rates

    case = fuzz(settings["case"]) if isinstance(settings["case"], int) else cases.load(settings["case"])
    target = case["target"]
    carver_class, default = {
        "binary": (BinaryCarver, "BicCombinations"),
        "multiclass": (MulticlassCarver, "BicMulticlassCombinations"),
        "ordinal": (OrdinalCarver, "BicOrdinalCombinations"),
        "continuous": (ContinuousCarver, "BicContinuousCombinations"),
    }[target]
    evaluator = getattr(combinations, settings["evaluator"])() if settings.get("evaluator") else None
    if settings.get("rate"):
        module = {"binary": binary_target_rates, "ordinal": ordinal_target_rates, "continuous": continuous_target_rates}
        evaluator = getattr(combinations, default)(target_rate=getattr(module[target], settings["rate"])())
    features = Features(
        numericals=case["numericals"],
        categoricals=case["categoricals"],
        ordinals=case.get("ordinals"),
        datetimes=case.get("datetimes"),
        nested=case.get("nested"),
    )
    out: dict = {}
    printed = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(printed):
        warnings.simplefilter("always")
        carver = carver_class(
            features,
            min_freq=settings.get("min_freq", 0.02),
            max_n_mod=settings.get("max_n_mod", 5),
            combination_evaluator=evaluator,
            config=settings.get("config"),
        )
        validation = {"X_dev": case["X_dev"], "y_dev": case["y_dev"]} if settings["dev"] else {}
        try:
            carver.fit(case["X"], case["y"], **validation, cv=settings.get("cv", 0))
            out["kept"] = [feature.version for feature in carver.features]
            out["dropped"] = [feature.version for feature in carver.dropped_features]
            out["json"] = carver.to_json()
            out["summary"] = carver.summary.reset_index().to_dict("list")
            out["history_columns"] = list(carver.history.columns)
            for part in ("X", "X_dev"):
                moved = carver.transform(case[part])
                if len(moved) > 100_000:  # hashes of the rows are enough
                    moved_rows = moved.astype(object).apply(pd.util.hash_pandas_object, index=False)
                    out[f"transform_{part}"] = {
                        column: moved_rows[column].to_numpy().tobytes() for column in moved_rows
                    }
                else:
                    out[f"transform_{part}"] = moved.to_dict("list")
                out[f"dtypes_{part}"] = [str(kind) for kind in moved.dtypes]
        except Exception as error:  # noqa: BLE001 - errors are part of the behaviour
            out["error"] = f"{type(error).__name__}: {error}"
    out["warnings"] = sorted(
        {
            f"{w.category.__name__}: {w.message}"
            for w in caught
            if "AutoCarver" in str(w.filename) or w.category is UserWarning
        }
    )
    out["printed"] = printed.getvalue()
    return out


def differences(a, b, path: str = "") -> list[str]:
    """Paths where ``b`` is not ``a``, up to floating-point noise."""
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} {a!r:.80} became {type(b).__name__} {b!r:.80}"]
    if isinstance(a, dict):
        if list(a) != list(b):
            return [f"{path}: keys {list(a)!r:.150} became {list(b)!r:.150}"]
        return [line for key in a for line in differences(a[key], b[key], f"{path}/{key}")]
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} became {len(b)}"]
        return [line for i, (x, y) in enumerate(zip(a, b)) for line in differences(x, y, f"{path}/{i}")]
    if isinstance(a, float):
        same = a == b or (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
        return [] if same else [f"{path}: {a!r} became {b!r}"]
    if a is pd.NaT and b is pd.NaT:
        return []
    return [] if a == b else [f"{path}: {a!r:.200} became {b!r:.200}"]


def run(job: tuple) -> tuple[str, float, list[str]]:
    name, settings, action, folder, code = job
    sys.path.insert(0, str(code))
    file = folder / (name.replace("/", "__") + ".pkl")
    start = time.perf_counter()
    found = outputs(settings)
    spent = time.perf_counter() - start
    if action == "freeze":
        file.write_bytes(zlib.compress(pickle.dumps(found), 1))
        return name, spent, [found["error"]] if "error" in found else []
    return name, spent, differences(pickle.loads(zlib.decompress(file.read_bytes())), found)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "compare"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--code", type=Path, default=Path(__file__).parent.parent)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    todo = [
        (name, settings, args.action, args.folder.resolve(), args.code.resolve())
        for name, settings in jobs().items()
        if (args.only in name if args.only else not name.startswith("large/"))
    ]
    changed = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, spent, lines in pool.map(run, todo):
            if args.action == "compare" and lines:
                changed += 1
            if lines or spent > 60:
                print(f"{name} ({spent:.0f} s)", *lines[:4], sep="\n    ", flush=True)
    print(f"{len(todo)} fits" + (f", {changed} with differences" if args.action == "compare" else " frozen"))
    sys.exit(bool(changed))
