"""Lazy search of the best partitions, batched viability tests and what they rely on."""

import itertools
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.stats import random_table

from AutoCarver import BinaryCarver, Features
from AutoCarver.combinations import BicCombinations, TschuprowtCombinations
from AutoCarver.combinations.binary.binary_target_rates import TargetMean
from AutoCarver.combinations.utils.dp import BestPartitions, exclude_empty_segments
from AutoCarver.combinations.utils.significance import _level_codes, _shuffled_stat_tail


def _costs(rng: np.random.Generator, n_mod: int) -> np.ndarray:
    # few distinct costs: many ties
    return exclude_empty_segments(rng.integers(0, 4, size=(n_mod, n_mod + 1)).astype(float))


def _all_splits(n_mod: int, n_groups: int) -> list[tuple[int, ...]]:
    return [(0, *cuts, n_mod) for cuts in itertools.combinations(range(1, n_mod), n_groups - 1)]


@pytest.mark.parametrize("seed", range(5))
def test_partitions_come_best_first_and_none_is_missing(seed: int) -> None:
    costs = _costs(np.random.default_rng(seed), 8)
    search = BestPartitions(costs, 5)
    for n_groups in range(2, 6):
        found = list(search.of_size(n_groups))
        totals = [cost for cost, _, _ in found]
        assert totals == sorted(totals, reverse=True)
        assert {splits for _, splits, _ in found} == set(_all_splits(8, n_groups))
        assert len(found) == len(_all_splits(8, n_groups))
        assert all(cost == sum(costs[i, j] for i, j in zip(splits, splits[1:])) for cost, splits, _ in found)


@pytest.mark.parametrize("seed", range(5))
def test_missing_values_are_tried_in_each_group_and_alone(seed: int) -> None:
    rng = np.random.default_rng(seed)
    costs, nan_costs = _costs(rng, 6), _costs(rng, 6)
    search = BestPartitions(costs, 4, nan_costs=nan_costs, nan_cost=2.0)
    for n_groups in range(2, 5):
        expected = {}
        for splits in _all_splits(6, n_groups):
            for nan_group in range(n_groups):
                segments = enumerate(zip(splits, splits[1:]))
                expected[splits, nan_group] = sum((nan_costs if g == nan_group else costs)[s] for g, s in segments)
        for splits in _all_splits(6, n_groups - 1):
            expected[splits, n_groups - 1] = 2.0 + sum(costs[s] for s in zip(splits, splits[1:]))
        found = list(search.of_size_with_nan(n_groups))
        assert {(splits, nan_group): cost for cost, splits, nan_group in found} == expected
        totals = [cost for cost, _, _ in found]
        assert len(found) == len(expected) and totals == sorted(totals, reverse=True)


def _sample(seed: int, n: int = 600) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = pd.Series((x + rng.normal(size=n) * 3 > 0).astype(int), name="y")
    return pd.DataFrame({"x": np.where(rng.random(n) < 0.1, np.nan, x)}), y


@pytest.mark.parametrize("evaluator", [BicCombinations, TschuprowtCombinations])
@pytest.mark.parametrize("cv", [0, 3])
def test_batched_viability_tests_give_the_history_of_one_by_one_tests(evaluator, cv: int) -> None:
    class SameRate(TargetMean):
        """Unknown to the library: its partitions are tested one by one."""

    (X, y), (X_dev, y_dev) = _sample(0), _sample(1)
    y_dev = 1 - y_dev  # opposite signal: most partitions are rejected
    histories = []
    for rate in (TargetMean, SameRate):
        config = {"signal_alpha": None}
        carver = BinaryCarver(
            Features(numericals=["x"]), 0.2, combination_evaluator=evaluator(target_rate=rate()), config=config
        )
        carver.fit(X, y, X_dev=X_dev, y_dev=y_dev, cv=cv)
        histories.append([feature._history for feature in [*carver.features, *carver.dropped_features]])
    assert len(histories[0][0]) > 20
    assert repr(histories[0]) == repr(histories[1])


def test_history_not_read_yet_survives_pickling() -> None:
    X, y = _sample(0)
    carver = BinaryCarver(Features(numericals=["x"]), 0.1, config={"signal_alpha": None})
    carver.fit(X, y, X_dev=_sample(1)[0], y_dev=_sample(1)[1])
    feature = [*carver.features, *carver.dropped_features][0]
    copied = pickle.loads(pickle.dumps(feature))
    assert repr(copied._history) == repr(feature._history)


@pytest.mark.parametrize("ordered", [False, True])
def test_shuffles_above_a_statistic_are_not_more_than_the_bound(ordered: bool) -> None:
    sizes, levels = np.array([5.0, 20, 3, 42]), np.array([40.0, 20, 10])
    codes = _level_codes(levels, ordered)
    tables = random_table(sizes.astype(int), levels.astype(int), seed=0).rvs(20000)
    stats = (((tables @ codes) ** 2).sum(axis=2) / sizes).sum(axis=1)
    for stat in np.quantile(stats, [0.1, 0.5, 0.9, 0.99, 1]):
        assert (stats >= stat).mean() <= _shuffled_stat_tail(sizes, levels, codes, stat) + 0.01
