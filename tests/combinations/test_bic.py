"""BIC-based evaluators."""

import math

import numpy as np
import pandas as pd
import pytest

from AutoCarver import BinaryCarver, ContinuousCarver, MulticlassCarver, OrdinalCarver
from AutoCarver.combinations import (
    BicCombinations,
    BicContinuousCombinations,
    BicMulticlassCombinations,
    BicOrdinalCombinations,
)

CASES = {
    "binary": (BinaryCarver, BicCombinations),
    "multiclass": (MulticlassCarver, BicMulticlassCombinations),
    "ordinal": (OrdinalCarver, BicOrdinalCombinations),
    "continuous": (ContinuousCarver, BicContinuousCombinations),
}


def _sample(target: str, seed: int, n: int = 1500, nan: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    signal = np.sin(2 * x) + rng.normal(size=n)
    levels = np.digitize(signal, [-0.5, 0.7])
    y = {
        "binary": (signal > 0.5).astype(int),
        "multiclass": np.array(["a", "b", "c"])[levels],
        "ordinal": levels + 1,
        "continuous": signal + 1000,  # far from 0: sums of squares must not lose precision
    }[target]
    if nan:
        x = np.where(rng.random(n) < 0.1, np.nan, x)
    return pd.DataFrame({"x": x}), pd.Series(y, name="target")


def _bic_gain(y: np.ndarray, groups: np.ndarray, target: str) -> float:
    """Textbook BIC of one group minus BIC of ``groups`` (continuous target capped at its 1% and 99% quantiles)."""
    n, k = len(y), len(np.unique(groups))
    if target == "continuous":
        y = np.clip(y, np.quantile(y, 0.01, method="higher"), np.quantile(y, 0.99, method="lower"))
        sse = sum(((y[groups == g] - y[groups == g].mean()) ** 2).sum() for g in np.unique(groups))
        return n * math.log(((y - y.mean()) ** 2).sum() / sse) - math.log(n) * (k - 1)

    def deviance(values: np.ndarray) -> float:
        _, counts = np.unique(values, return_counts=True)
        return -2 * float((counts * np.log(counts / counts.sum())).sum())

    n_classes = len(np.unique(y))
    fit = sum(deviance(y[groups == g]) for g in np.unique(groups))
    return deviance(y) - fit - math.log(n) * (k - 1) * (n_classes - 1)


def _evaluator_on(target: str, x: np.ndarray, y: np.ndarray):
    evaluator = CASES[target][1]()
    if target == "continuous":
        xagg = pd.Series({m: list(y[x == m]) for m in np.unique(x)})
    else:
        xagg = pd.crosstab(x, y)
    evaluator.samples.set(train=xagg)
    evaluator.max_n_mod = 4
    return evaluator


@pytest.mark.parametrize("target", CASES)
def test_association_is_the_textbook_bic(target: str) -> None:
    x = np.random.default_rng(3).integers(0, 4, 400)
    y = _sample(target, 4, n=400)[1].to_numpy()
    evaluator = _evaluator_on(target, x, y)
    bic = evaluator._association_measure(evaluator.samples.train)["bic"]
    assert bic == pytest.approx(_bic_gain(y, x, target), rel=1e-6)


@pytest.mark.parametrize("target", CASES)
def test_degenerate_samples_have_no_gain(target: str) -> None:
    y = np.array([1.0, 1.0, 1.0, 1.0]) if target == "continuous" else np.array([0, 1, 0, 1])
    evaluator = _evaluator_on(target, np.zeros(4, dtype=int), y)
    assert evaluator._association_measure(evaluator.samples.train)["bic"] is None


def test_target_almost_always_equal_to_one_value_is_not_erased() -> None:
    """Under 1% of non-zero amounts, both quantiles are 0: nothing is capped."""
    x, y = np.repeat([0, 1], 1000), np.zeros(2000)
    y[1000:1012] = 50.0
    evaluator = _evaluator_on("continuous", x, y)
    plain = 2000 * math.log(((y - y.mean()) ** 2).sum() / ((y[1000:] - y[1000:].mean()) ** 2).sum())
    assert evaluator._association_measure(evaluator.samples.train)["bic"] == pytest.approx(plain - math.log(2000))
