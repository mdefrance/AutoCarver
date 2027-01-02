"""Target means are compared with the target capped at its 1% and 99% train quantiles."""

import numpy as np
import pandas as pd
import pytest

from AutoCarver import ContinuousCarver
from AutoCarver.combinations import BicContinuousCombinations, KruskalCombinations
from AutoCarver.combinations.utils.combinations import combination_formatter, consecutive_combinations
from AutoCarver.features import Features

EVALUATORS = [BicContinuousCombinations, KruskalCombinations]


def _sample(seed: int, n: int = 1500, nan: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.sin(2 * x) + rng.normal(size=n) + 1000
    if nan:
        x = np.where(rng.random(n) < 0.1, np.nan, x)
    return pd.DataFrame({"x": x}), pd.Series(y, name="target")


@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("evaluator_cls", EVALUATORS)
def test_one_extreme_target_value_does_not_drop_the_feature(evaluator_cls, nan: bool) -> None:
    """Same bins as with the clean target, with a dev sample, missing values included."""
    X, y = _sample(1, nan=nan)
    dev = dict(zip(("X_dev", "y_dev"), _sample(2, n=900, nan=nan), strict=True))
    codes = []
    for value in (y.min(), 1e9):
        y.iloc[int(y.argmin())] = value
        carver = ContinuousCarver(Features(numericals=["x"]), min_freq=0.1, combination_evaluator=evaluator_cls())
        codes.append(carver.fit(X.copy(), y, **dev).transform(X)["x"])
    assert codes[0].nunique() > 2
    pd.testing.assert_series_equal(*codes)


@pytest.mark.parametrize("evaluator_cls", EVALUATORS)
@pytest.mark.parametrize("dirty_sample", ["train", "dev", "fold"])
def test_one_extreme_target_value_does_not_break_the_robustness_checks(dirty_sample: str, evaluator_cls) -> None:
    """Target means are compared between samples with the target capped at the limits read on train."""
    samples = {name: _sample(seed) for seed, name in enumerate(("train", "dev", "fold"), start=1)}
    codes = []
    for dirty in (False, True):
        if dirty:
            y = samples[dirty_sample][1]
            y.iloc[int(samples[dirty_sample][0]["x"].argmin())] = 1e6 * y.abs().max()
        evaluator = evaluator_cls()
        xaggs = [y.groupby(pd.qcut(X["x"], 6, labels=False)).apply(list) for X, y in samples.values()]
        evaluator.samples.set(train=xaggs[0], dev=xaggs[1], folds=xaggs[2:])
        evaluator.min_freq, evaluator.max_n_mod = 0.1, 4
        evaluator._cache_modality_stats()
        viable = []
        for combination in consecutive_combinations(list(range(6)), 4):
            entry = {"combination": combination, "index_to_groupby": combination_formatter(combination)}
            results = evaluator._test_robustness(evaluator._test_viability_train(entry), entry)
            viable.append((combination, results["viable"]))
        codes.append(sorted(viable))
    assert any(ok for _, ok in codes[0])
    assert codes[0] == codes[1]


@pytest.mark.parametrize("evaluator_cls", EVALUATORS)
def test_dev_and_folds_are_capped_at_the_train_limits(evaluator_cls) -> None:
    """Nothing is learned on the samples used for validation."""
    train = pd.Series({"a": [float(v) for v in range(100)], "b": [float(v) for v in range(100, 200)]})
    other = pd.Series({"a": [-1e6, 50.0], "b": [150.0, 1e6]})
    evaluator = evaluator_cls()
    evaluator.samples.set(train=train, dev=other)
    evaluator._cache_modality_stats()
    low, high = evaluator._limits(np.arange(200.0))
    assert 0 < low < high < 199
    np.testing.assert_allclose(evaluator._get_dev_modality_stats()["sum_y_per_mod"], [low + 50, 150 + high])
    # folds are tested by taking the place of dev
    evaluator.samples.set(train=train, folds=[other * 1])
    evaluator.samples.dev = evaluator.samples.folds[0]
    np.testing.assert_allclose(evaluator._get_dev_modality_stats()["sum_y_per_mod"], [low + 50, 150 + high])


@pytest.mark.parametrize("evaluator_cls", EVALUATORS)
def test_a_dev_target_outside_of_the_train_limits_drops_the_feature(evaluator_cls) -> None:
    """The train limits no longer apply to dev: the groups can not be validated."""
    X, y = _sample(1)
    X_dev, y_dev = _sample(2, n=900)
    kept = []
    for shift in (0, 1000):
        features = Features(numericals=["x"])
        carver = ContinuousCarver(features, min_freq=0.1, combination_evaluator=evaluator_cls())
        carver.fit(X.copy(), y, X_dev=X_dev.copy(), y_dev=y_dev + shift)
        kept.append(len(carver.features))
    assert kept == [1, 0]
