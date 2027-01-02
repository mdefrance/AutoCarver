"""Exports real datasets of more than 500,000 rows to data/large/*.pkl, for scale.py.

Run from the study's folder with its own environment (nothing is written there):
    cd ../binning-study && PYTHONUTF8=1 .venv/Scripts/python -B ../AutoCarver-speed/benchmarks/prepare_large.py
"""

import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path.cwd()))

import fresh  # noqa: E402 - registers the datasets
import more_data  # noqa: E402

fresh.ROWS = 10**9  # the study draws its files down to 60,000 rows
ROWS, DEV_ROWS, MIN_DEV_ROWS, MAX_COLUMNS = 500_000, 250_000, 15_000, 12
# dataset: other real column used as a target, with its type (no multiclass nor ordinal dataset is that large)
CASES = [
    ("airlines", None, None),
    ("porto_seguro", None, None),
    ("sf_police", None, None),
    ("sf_police", "PdDistrict", "multiclass"),
    ("nyc_taxi", "passenger_count", "ordinal"),
    ("nyc_taxi", None, None),
    ("year", None, None),
    ("buzz_twitter", None, None),
]

if __name__ == "__main__":
    out = Path(__file__).parent / "data" / "large"
    out.mkdir(parents=True, exist_ok=True)
    for name, column, kind in CASES:
        task = more_data.load(name)
        X, y, target = task.X, task.y, kind or task.target
        if column:
            y = X[column]
            keep = y.notna().to_numpy()
            X, y = X.loc[keep].drop(columns=column), y[keep]
            y = y.astype(int) if target == "ordinal" else y.astype(str)
        columns = [c for c in X if c in task.numericals or c in task.categoricals]
        kept = columns if len(columns) <= MAX_COLUMNS else columns[:: -(-len(columns) // MAX_COLUMNS)]
        order = pd.Series(range(len(y))).sample(frac=1, random_state=0).to_numpy()
        n = min(ROWS, len(y) - MIN_DEV_ROWS)
        train, dev = order[:n], order[n : n + DEV_ROWS]
        payload = {
            "dataset": name,
            "target": target,
            "numericals": [c for c in kept if c in task.numericals],
            "categoricals": [c for c in kept if c in task.categoricals],
            "X": X[kept].iloc[train].reset_index(drop=True),
            "y": y.iloc[train].reset_index(drop=True),
            "X_dev": X[kept].iloc[dev].reset_index(drop=True),
            "y_dev": y.iloc[dev].reset_index(drop=True),
        }
        with (out / f"{name}-{target}.pkl").open("wb") as file:
            pickle.dump(payload, file)
        most = max([int(payload["X"][c].nunique()) for c in payload["categoricals"]], default=0)
        print(
            f"{name}-{target}: {len(train)} train and {len(dev)} dev rows, {len(payload['numericals'])} numerical and "
            f"{len(payload['categoricals'])} categorical features (up to {most} values), {y.nunique()} target values",
            flush=True,
        )
