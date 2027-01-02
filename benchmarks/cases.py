"""Benchmark cases: real datasets exported by prepare_data.py, and synthetic ones, kept for the output comparison."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
SIZES = (1000, 5000, 10000)
TARGETS = ("binary", "multiclass", "ordinal", "continuous")
REAL = {
    "magic": "binary",
    "mozilla4": "binary",
    "miniboone": "binary",
    "porto_seguro": "binary",
    "compas": "binary",
    "click_prediction": "binary",
    "sulfur": "continuous",
    "year": "continuous",
    "yolanda": "continuous",
    "colleges": "continuous",
    "black_friday": "continuous",
    "bike_sharing": "continuous",
    # with ordinal, datetime or nested features too
    "kick": "binary",
    "okcupid": "multiclass",
    "traffic": "multiclass",
    "house_sales": "continuous",
    "diabetes": "ordinal",
    "road_safety": "ordinal",
}


def synthetic(target: str, n: int) -> dict:
    """Every feature type (numerical, categorical, ordinal, datetime, nested), with and without missing values."""
    rng = np.random.default_rng([n, 7])
    total = n + n // 2
    signal = rng.normal(size=total)
    noisy = {
        name: signal + rng.normal(size=total) * scale for name, scale in (("a", 1), ("b", 2), ("c", 3), ("d", 1.5))
    }

    def cut(values: np.ndarray, names: list[str]) -> np.ndarray:
        edges = np.quantile(values, np.linspace(0, 1, len(names) + 1)[1:-1])
        return np.array(names, dtype=object)[np.searchsorted(edges, values)]

    towns = cut(noisy["b"], [f"town{i:02d}" for i in rng.permutation(24)])
    frame = {
        "num": noisy["a"],
        "num_nan": np.where(rng.random(total) < 0.1, np.nan, noisy["b"]),
        "num_u": np.abs(noisy["d"]) + rng.normal(size=total) * 0.1,
        "num_mass": np.where(rng.random(total) < 0.4, 0.0, np.round(np.exp(noisy["c"] / 2), 1)),
        "num_noise": rng.normal(size=total),
        "cat": cut(noisy["c"], [f"m{i:02d}" for i in rng.permutation(15)]),
        "cat_nan": cut(noisy["a"], [f"k{i}" for i in rng.permutation(8)]),
        "cat_noise": rng.choice([f"n{i}" for i in range(10)], total),
        "ord": cut(noisy["d"], [f"o{i:02d}" for i in range(12)]),
        "ord_nan": cut(noisy["b"], [f"p{i}" for i in range(6)]),
        "date": pd.Timestamp("2020-01-01") + pd.to_timedelta((noisy["a"] * 100 + 500).round(), unit="D"),
        "town": towns,
        "region": np.array([f"region{int(t[4:]) // 6}" for t in towns], dtype=object),
    }
    X = pd.DataFrame(frame)
    for column in ("cat_nan", "ord_nan"):
        X.loc[rng.random(total) < 0.08, column] = np.nan
        X[column] = X[column].astype(object)
    if target == "binary":
        y = (rng.random(total) < 1 / (1 + np.exp(1.0 - signal))).astype(int)
    elif target == "continuous":
        y = np.exp(signal / 2) + rng.gamma(2, 0.5, size=total)
    else:
        level = np.searchsorted([-1, 0, 1], signal + rng.normal(size=total) * 0.8)
        y = level + 1 if target == "ordinal" else np.array(["green", "red", "blue", "gold"], dtype=object)[level]
    y = pd.Series(y, name="target")
    return {
        "dataset": f"synthetic_{target}",
        "target": target,
        "rows": n,
        "numericals": [c for c in frame if c.startswith("num")],
        "categoricals": [c for c in frame if c.startswith("cat")],
        "ordinals": {"ord": [f"o{i:02d}" for i in range(12)], "ord_nan": [f"p{i}" for i in range(6)]},
        "datetimes": [("date", "2020-01-01")],
        "nested": {"town": ["region"]},
        "X": X.iloc[:n],
        "y": y.iloc[:n],
        "X_dev": X.iloc[n:].reset_index(drop=True),
        "y_dev": y.iloc[n:].reset_index(drop=True),
    }


def names() -> list[str]:
    """``dataset-rows`` identifiers of every case, small ones first."""
    real = [f"{name}-{n}" for n in SIZES for name in REAL if (DATA / f"{name}-{n}.pkl").exists()]
    return real + [f"synthetic_{target}-{n}" for n in SIZES for target in TARGETS]


def load(case: str) -> dict:
    dataset, rows = case.rsplit("-", 1)
    if not case.startswith("large/") and dataset.startswith("synthetic_"):
        return synthetic(dataset.removeprefix("synthetic_"), int(rows))
    with (DATA / f"{case}.pkl").open("rb") as file:
        return pickle.load(file)
