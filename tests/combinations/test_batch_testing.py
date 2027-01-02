"""Viability tests run on many partitions at once, against the ones run on a single partition."""

import itertools

import numpy as np
import pandas as pd
import pytest

from AutoCarver.combinations.utils.batch_testing import BatchTester, GroupedSample, RejectedPartitions
from AutoCarver.combinations.utils.dp import Partition
from AutoCarver.combinations.utils.testing import test_viability as viability

LABELS = list("abcde")


def _rates_and_counts(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return sums[:, 1] / sums.sum(axis=1), sums.sum(axis=1)


def _partitions(with_nan: bool) -> list[Partition]:
    """Every partition into 2 to 4 groups, missing values in each of them or alone."""
    found = []
    for n_groups in range(2, 5):
        for cuts in itertools.combinations(range(1, len(LABELS)), n_groups - 1):
            bounds = (0, *cuts, len(LABELS))
            places = [None] if not with_nan else range(n_groups + 1)
            found += [Partition(LABELS, bounds, {}, "nan" if with_nan else None, place) for place in places]
    return found


def _one_by_one(partition: Partition, tables: list[np.ndarray], min_freq: float) -> tuple[dict, dict]:
    """Results on train, then on the last validation sample tested."""
    rows, rates = [*LABELS, "nan"], []
    for table in tables:
        sums = np.array([table[[rows.index(label) for label in group]].sum(axis=0) for group in partition.combination])
        rate, count = _rates_and_counts(sums)
        rates.append(pd.DataFrame({"rate": rate, "count": count}))
    train = viability(rates[0], min_freq, "rate", 0.05)["train"]
    dev: dict = {"viable": None}
    for number, view in enumerate(rates[1:]):
        if not train["viable"] or dev["viable"] is False:
            break
        dev = viability(view, min_freq, "rate", 0.05, rates[0]["rate"])["dev"]
        if number:
            dev["info"] = f"[fold {number}/{len(rates) - 2}] {dev['info']}"
    return train, dev


@pytest.mark.parametrize("with_nan", [False, True])
@pytest.mark.parametrize("seed", [0, 2, 3, 4, 5])
def test_same_results_as_one_by_one(seed: int, with_nan: bool) -> None:
    rng = np.random.default_rng(seed)
    shares = rng.uniform(0.2, 0.8, size=6)
    sizes = [rng.integers(5, 80, size=6) * scale for scale in (20, 10, 10)]
    tables = [np.column_stack([size - hits, hits]) for size in sizes for hits in [rng.binomial(size, shares)]]
    samples = [GroupedSample(t if with_nan else t[:-1], with_nan, _rates_and_counts) for t in tables]
    partitions = _partitions(with_nan)
    outcomes = BatchTester(samples[0], samples[1], samples[2:], 0.1, 0.05)(partitions)

    history = list(RejectedPartitions(partitions, outcomes, 0, 0.1, 1, "nan"))
    assert 0 < outcomes.viable.sum() < len(partitions)
    for partition, viable, entry in zip(partitions, outcomes.viable, history, strict=True):
        train, dev = _one_by_one(partition, tables, 0.1)
        assert viable == (train["viable"] and dev["viable"])
        assert (entry["train"], entry["dev"]) == (train, dev)
