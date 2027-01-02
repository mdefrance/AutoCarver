"""Test score and size of a model built on the bins of each tool, for multiclass and ordinal targets.

    python scores.py run results/scores.json [--code PATH] [--datasets a,b] [--seeds 5] [--jobs 8]
    python scores.py report results/scores.json     # tables of the comparison page of the documentation

The same logistic regression is fitted on the one-hot encoded bins. Its penalty is chosen on dev, then it is fitted
again on train and dev. Groups hold at least 2% of the rows. optbinning is used without its monotonic constraint. It has
no ordinal target: it gets the levels as a continuous one, and ordinal features as numbers.
"""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scores_data  # noqa: E402
from tools import MIN_FREQ, quiet  # noqa: E402

PARTS, PENALTIES = ("train", "dev", "test"), (0.01, 0.1, 1.0, 10.0)
OPTBINNING = (2, 3, 5, 7, 10)  # maximum numbers of bins
MIN_ROWS = 10  # classes, or cuts between levels, with fewer test rows on a side are left out of the score
MIN_GAP = 0.002  # a smaller gap is a tie


def autocarver(case: dict, samples: dict, bins: int) -> list[pd.DataFrame]:
    from AutoCarver import Features, MulticlassCarver, OrdinalCarver

    carver = (MulticlassCarver if case["target"] == "multiclass" else OrdinalCarver)(
        Features(numericals=case["numericals"], categoricals=case["categoricals"], ordinals=case["ordinals"]),
        min_freq=MIN_FREQ,
        max_n_mod=bins,
    )
    quiet(carver.fit, *samples["train"], X_dev=samples["dev"][0], y_dev=samples["dev"][1])
    return [carver.transform(samples[part][0].copy())[carver.features.versions] for part in PARTS]


def as_numbers(case: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Ordinal features as the rank of their level."""
    ranks = {c: {level: i for i, level in enumerate(levels)} for c, levels in case["ordinals"].items()}
    return X.assign(**{c: X[c].map(rank).astype(float) for c, rank in ranks.items()})


def optbinning(case: dict, samples: dict, bins: int) -> list[pd.DataFrame]:
    from optbinning import BinningProcess

    X, y = as_numbers(case, samples["train"][0]), samples["train"][1]
    numbers = [*case["numericals"], *case["ordinals"]]
    words = [c for c in case["categoricals"] if (X[c].value_counts(normalize=True) >= MIN_FREQ).any()]
    process = BinningProcess(
        variable_names=words + numbers,
        categorical_variables=words,
        min_prebin_size=MIN_FREQ,
        max_n_bins=bins,
        binning_fit_params={c: {"cat_cutoff": MIN_FREQ} for c in words}
        | {c: {"monotonic_trend": None} for c in numbers},
    )
    # whole numbers would be read as classes
    quiet(process.fit, X[words + numbers], y + 0.5 if case["target"] == "ordinal" else y)
    return [
        quiet(process.transform, as_numbers(case, samples[part][0])[words + numbers], metric="bins") for part in PARTS
    ]


def equal_frequency(case: dict, samples: dict) -> list[pd.DataFrame]:
    """Five groups of the same size for numbers; categories under 2% of the rows together."""
    X = [as_numbers(case, samples[part][0]) for part in PARTS]
    out = [pd.DataFrame(index=x.index) for x in X]
    for c in X[0]:
        if c in case["categoricals"]:
            share = X[0][c].value_counts(normalize=True)
            groups = [x[c].where(x[c].isin(share[share >= MIN_FREQ].index) | x[c].isna(), "rare") for x in X]
        else:
            edges = np.unique(np.nanquantile(X[0][c], [0.2, 0.4, 0.6, 0.8]))
            groups = [np.where(x[c].isna(), -1, np.searchsorted(edges, x[c])) for x in X]
        for frame, group in zip(out, groups):
            frame[c] = group
    return out


def one_hot(frames: list[pd.DataFrame]) -> tuple[list, int]:
    """Encoded bins of each part. The size does not count one bin per feature: it is given by the others."""
    from sklearn.preprocessing import OneHotEncoder

    words = [f.astype(object).where(f.notna(), "missing").astype(str) for f in frames]
    words = [w[[c for c in w if words[0][c].nunique() > 1]] for w in words]
    encoder = OneHotEncoder(handle_unknown="ignore").fit(words[0])
    return [encoder.transform(w) for w in words], sum(len(bins) - 1 for bins in encoder.categories_)


def auc(target: str, y: np.ndarray, p: np.ndarray) -> float:
    """Mean over classes (one against the others), or over the cuts between two levels."""
    from sklearn.metrics import roc_auc_score

    k = p.shape[1]
    pairs = [(y == i, p[:, i]) for i in range(k)]
    if target == "ordinal":
        pairs = [(y > i, p[:, i + 1 :].sum(axis=1)) for i in range(k - 1)]
    return float(np.mean([roc_auc_score(a, b) for a, b in pairs if MIN_ROWS <= a.sum() <= len(a) - MIN_ROWS]))


def score(target: str, X: list, y: list[np.ndarray]) -> float:
    from scipy.sparse import vstack
    from sklearn.linear_model import LogisticRegression

    def predict(penalty, A, labels, B):
        model, p = LogisticRegression(C=penalty, max_iter=1000).fit(A, labels), np.zeros((B.shape[0], classes))
        p[:, model.classes_] = model.predict_proba(B)
        return p

    def loss(penalty):
        p = np.clip(predict(penalty, X[0], y[0], X[1]), 1e-6, None)
        return -np.log((p / p.sum(axis=1, keepdims=True))[np.arange(len(p)), y[1]]).mean()

    classes = max(part.max() for part in y) + 1
    return auc(target, y[2], predict(min(PENALTIES, key=loss), vstack(X[:2]), np.concatenate(y[:2]), X[2]))


def one(name: str, seed: int, code: str) -> list[dict]:
    sys.path.insert(0, code)
    warnings.filterwarnings("ignore")
    case = scores_data.load(name)
    rows = min(10000, int((len(case["y"]) - 1000) / 1.5) // 500 * 500)
    samples = scores_data.split(case, rows, seed)
    y, out = [samples[part][1].to_numpy() for part in PARTS], []
    tools = {
        "AutoCarver 5": lambda: autocarver(case, samples, 5),
        "equal frequency": lambda: equal_frequency(case, samples),
    }
    for tool, bins in (
        tools | {f"optbinning {n}": lambda n=n: optbinning(case, samples, n) for n in OPTBINNING}
    ).items():
        X, columns = one_hot(bins())
        found = {"auc": round(score(case["target"], X, y), 6), "columns": columns}
        out.append({"dataset": name, "target": case["target"], "rows": rows, "seed": seed, "tool": tool, **found})
    return out


def same_size(d: pd.DataFrame) -> float:
    """Gap between AutoCarver and optbinning, whose score is interpolated at the number of columns of AutoCarver."""
    mine = d[d["tool"] == "AutoCarver 5"].iloc[0]
    others = d[d["tool"].str.startswith("optbinning")].groupby("columns")["auc"].max()
    return mine["auc"] - np.interp(mine["columns"], others.index, others)


def report(d: pd.DataFrame) -> None:
    from scipy.stats import wilcoxon

    for target, x in d.groupby("target"):
        print(f"\n{target}: {x['dataset'].nunique()} datasets\n", x.groupby("tool")[["auc", "columns"]].mean().round(3))
        scores = x.pivot(index=["dataset", "seed"], columns="tool", values="auc")
        sized = pd.Series({key: same_size(part) for key, part in x.groupby(["dataset", "seed"])})
        for name, gaps in (("5 bins", scores["AutoCarver 5"] - scores["optbinning 5"]), ("same size", sized)):
            gaps = gaps.unstack()
            mean = gaps.mean(axis=1)
            sure = np.sign(gaps).eq(np.sign(mean), axis=0).sum(axis=1) >= 0.8 * gaps.shape[1]
            won, lost = (sure & (mean >= MIN_GAP)).sum(), (sure & (mean <= -MIN_GAP)).sum()
            print(f"{name}: won {won}, tied {len(mean) - won - lost}, lost {lost}, p = {wilcoxon(mean).pvalue:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "report"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--code", default=str(Path(__file__).parent.parent))
    parser.add_argument("--datasets", default=",".join(scores_data.MULTICLASS | scores_data.ORDINAL))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.action == "run":
        jobs = [(name, seed, args.code) for name in args.datasets.split(",") for seed in range(args.seeds)]
        with ProcessPoolExecutor(args.jobs) as pool:
            found = [row for rows in pool.map(one, *zip(*jobs)) for row in rows]
        args.file.write_text("[\n" + ",\n".join(json.dumps(row) for row in found) + "\n]\n")
    report(pd.DataFrame(json.loads(args.file.read_text())))
