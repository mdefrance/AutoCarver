"""Lazy search of the best partitions, batched viability tests and what they rely on."""

import itertools

import numpy as np
import pytest

from AutoCarver.combinations.utils.dp import BestPartitions, exclude_empty_segments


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
