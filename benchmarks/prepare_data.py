"""Exports the real datasets of the benchmark to data/*.pkl, with the splits of the binning study.

Run from the study's folder with its own environment (nothing is written there):
    cd ../binning-study && PYTHONUTF8=1 .venv/Scripts/python -B ../AutoCarver-speed/benchmarks/prepare_data.py
"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import data  # noqa: E402
import fresh  # noqa: E402, F401 - registers the datasets
import more_data  # noqa: E402

# slow and fast datasets; the widest ones are cut to their first columns to keep runs short
BINARY = ["magic", "mozilla4", "miniboone", "porto_seguro", "compas", "click_prediction"]
CONTINUOUS = ["sulfur", "year", "yolanda", "colleges", "black_friday", "bike_sharing"]
# datasets with ordinal, datetime or nested features too
MIXED = ["kick", "okcupid", "traffic", "house_sales", "diabetes", "road_safety"]
SIZES, MIXED_SIZES, MAX_COLUMNS = (1000, 5000, 10000), (1000, 10000), 12

out = Path(__file__).parent / "data"
out.mkdir(exist_ok=True)
for name in BINARY + CONTINUOUS + MIXED:
    task = more_data.load(name)
    columns = list(task.X.columns)
    # evenly spread over the frame, so that numerical and categorical columns are both kept
    kept = columns if len(columns) <= MAX_COLUMNS else columns[:: -(-len(columns) // MAX_COLUMNS)]
    nested, parents = {}, []
    if name in MIXED:  # a share of each type of feature
        some = [*task.numericals[::3][:4], *task.categoricals[::3][:4]]
        nested = dict(list(task.nested.items())[:2])
        parents = [parent for column in nested.values() for parent in column]
        kept = list(
            dict.fromkeys([*some, *list(task.ordinals)[:3], *[c for c, _ in task.datetimes], *nested, *parents])
        )
    for n in MIXED_SIZES if name in MIXED else SIZES:
        if len(task.y) < 1.5 * n + 1000:
            continue
        splits = data.split(task, n, 0, 5000)
        payload = {
            "dataset": name,
            "target": task.target,
            "rows": n,
            "numericals": [c for c in task.numericals if c in kept],
            "categoricals": [c for c in task.categoricals if c in kept and c not in parents],
            "ordinals": {c: order for c, order in task.ordinals.items() if c in kept},
            "datetimes": [(c, reference) for c, reference in task.datetimes if c in kept],
            "nested": nested,
            "X": splits["train"][0][kept],
            "y": splits["train"][1],
            "X_dev": splits["dev"][0][kept],
            "y_dev": splits["dev"][1],
        }
        with (out / f"{name}-{n}.pkl").open("wb") as file:
            pickle.dump(payload, file)
        print(name, task.target, n, len(kept), "columns", int(payload["X"].isna().any().sum()), "with missing values")
