"""Missing values are placed around the best partitions when no grouping of the other modalities is viable."""

import numpy as np
import pandas as pd
import pytest

from AutoCarver import BinaryCarver, ContinuousCarver, MulticlassCarver, OrdinalCarver
from AutoCarver.combinations import (
    BicCombinations,
    BicContinuousCombinations,
    BicMulticlassCombinations,
    BicOrdinalCombinations,
    CombinationEvaluator,
    KendallTauCCombinations,
    TschuprowtMulticlassCombinations,
)
from AutoCarver.features import Features

CARVERS = {
    "binary": BinaryCarver,
    "multiclass": MulticlassCarver,
    "ordinal": OrdinalCarver,
    "continuous": ContinuousCarver,
}

BIC = {
    "binary": BicCombinations,
    "multiclass": BicMulticlassCombinations,
    "ordinal": BicOrdinalCombinations,
    "continuous": BicContinuousCombinations,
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


def _fit(target: str, evaluator, *, nan: bool = False, dev: bool = False, min_freq: float = 0.1):
    X, y = _sample(target, 1, nan=nan)
    carver = CARVERS[target](Features(numericals=["x"]), min_freq=min_freq, combination_evaluator=evaluator)
    kwargs = {}
    if dev:
        kwargs["X_dev"], kwargs["y_dev"] = _sample(target, 2, n=900, nan=nan)
    return carver.fit(X.copy(), y, **kwargs), X, y


@pytest.mark.parametrize(
    "target, evaluator_cls",
    [
        *BIC.items(),
        ("multiclass", TschuprowtMulticlassCombinations),
        ("ordinal", KendallTauCCombinations),
    ],
)
def test_nan_fanout_after_failure_matches_the_full_enumeration(target: str, evaluator_cls, monkeypatch) -> None:
    """When no non-missing grouping is viable, the fan-out finds what listing every combination finds."""
    monkeypatch.setattr(CombinationEvaluator, "_search_escalating", lambda self, run_dp: None)

    def enumerate_all(self, best_combination):
        return CombinationEvaluator._get_best_combination_with_nan(self, best_combination)

    fast, X, _ = _fit(target, evaluator_cls(), nan=True, dev=True, min_freq=0.15)
    slow_cls = type("Slow", (evaluator_cls,), {"_get_best_combination_with_nan": enumerate_all})
    slow, _, _ = _fit(target, slow_cls(), nan=True, dev=True, min_freq=0.15)
    codes = fast.transform(X)["x"]
    assert codes.nunique() > 1
    pd.testing.assert_series_equal(codes, slow.transform(X)["x"])


@pytest.mark.parametrize(
    "evaluator_cls, target", [(TschuprowtMulticlassCombinations, "multiclass"), (KendallTauCCombinations, "ordinal")]
)
def test_nan_fanout_after_failure_does_not_list_every_combination(evaluator_cls, target: str, monkeypatch) -> None:
    monkeypatch.setattr(CombinationEvaluator, "_search_escalating", lambda self, run_dp: None)
    monkeypatch.setattr(
        "AutoCarver.combinations.utils.combination_evaluator.nan_combinations",
        lambda *_: pytest.fail("every combination was listed"),
    )
    _fit(target, evaluator_cls(), nan=True, min_freq=0.15)
