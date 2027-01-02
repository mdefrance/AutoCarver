"""Viability tests of many partitions at once, and the compact history of those that failed.

Same tests as :mod:`AutoCarver.combinations.utils.testing`, on arrays instead of one ``DataFrame`` per
partition: when no robust grouping exists, thousands of partitions are tested for a single feature.
"""

from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass

import numpy as np

from AutoCarver.combinations.utils.dp import Partition, segment_table
from AutoCarver.combinations.utils.testing import Keys, add_info
from AutoCarver.stats.frequency_ci import is_significantly_below


class GroupedSample:
    """Target rate and number of observations of the groups of any partition, for one sample.

    Parameters
    ----------
    table : np.ndarray
        Additive statistics per modality, in the order of the labels searched; missing values last if any.
    has_nan_row : bool
        Whether the last row of ``table`` holds missing values.
    rates_and_counts : Callable
        Computes ``(rates, counts)``, one value per row, from rows of summed statistics.
    """

    def __init__(self, table: np.ndarray, has_nan_row: bool, rates_and_counts: Callable) -> None:
        table = np.asarray(table, dtype=float)
        self._nan_row = table[-1] if has_nan_row else None
        self._segments = segment_table(table[:-1] if has_nan_row else table)
        self._rates_and_counts = rates_and_counts

    def sums(self, bounds: np.ndarray, nan_groups: np.ndarray | None) -> np.ndarray:
        """Summed statistics, of shape ``(n_partitions, n_groups, n_statistics)``."""
        sums = self._segments[bounds[:, :-1], bounds[:, 1:]]
        if nan_groups is not None:
            if nan_groups[0] == sums.shape[1]:  # missing values alone, for all the partitions given
                alone = np.broadcast_to(self._nan_row, (len(sums), 1, sums.shape[2]))  # type: ignore
                return np.concatenate([sums, alone], axis=1)
            sums[np.arange(len(sums)), nan_groups] += self._nan_row
        return sums

    def __call__(self, bounds: np.ndarray, nan_groups: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """``(rates, counts)``, each of shape ``(n_partitions, n_groups)``."""
        sums = self.sums(bounds, nan_groups)
        rates, counts = self._rates_and_counts(sums.reshape(-1, sums.shape[2]))
        return rates.reshape(sums.shape[:2]), counts.reshape(sums.shape[:2])


def by_shape(partitions: list[Partition]) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Splits partitions into ``(positions, bounds, nan_groups)`` that fit in arrays.

    One item per number of groups, and per way missing values are used (left out, in a group, alone).
    """
    shapes: dict[tuple, list[int]] = {}
    for position, partition in enumerate(partitions):
        n_groups, nan_group = len(partition.bounds) - 1, partition.nan_group
        shapes.setdefault((n_groups, nan_group is None, nan_group == n_groups), []).append(position)
    for (_, without_nan, _), positions in shapes.items():
        bounds = np.array([partitions[position].bounds for position in positions])
        nan_groups = None if without_nan else np.array([partitions[position].nan_group for position in positions])
        yield np.array(positions), bounds, nan_groups


@dataclass
class BatchTester:
    """Tests partitions on train, then on each validation sample while they pass.

    ``dev`` and ``folds`` are as in :class:`~AutoCarver.combinations.utils.combination_evaluator.AggregatedSamples`.
    """

    train: GroupedSample
    dev: GroupedSample | None
    folds: list[GroupedSample]
    min_freq: float | None
    alpha: float

    def _tests(self, rates: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Results of the ``min_freq`` and distinct target rates tests."""
        frequent = np.ones(len(rates), dtype=bool)
        if self.min_freq is not None:
            nobs = int(counts[0].sum())  # all the partitions hold the same observations
            frequent = ~np.any(is_significantly_below(counts, nobs, float(self.min_freq), self.alpha), axis=1)
        return frequent, ~np.any(np.isclose(rates[:, 1:], rates[:, :-1]), axis=1)

    def __call__(self, partitions: list[Partition]) -> "Outcomes":
        """Tests all of ``partitions``."""
        outcomes = Outcomes(len(partitions))
        views = [] if self.dev is None else [(0, self.dev)]
        views += [(number, fold) for number, fold in enumerate(self.folds, start=1)]
        with np.errstate(all="ignore"):
            for positions, bounds, nan_groups in by_shape(partitions):
                rates, counts = self.train(bounds, nan_groups)
                frequent, distinct = self._tests(rates, counts)
                outcomes.train[positions] = np.column_stack([frequent, distinct])
                passed = np.flatnonzero(frequent & distinct)
                for number, sample in views:
                    if not len(passed):
                        break
                    dev_rates, dev_counts = sample(bounds[passed], None if nan_groups is None else nan_groups[passed])
                    frequent, distinct = self._tests(dev_rates, dev_counts)
                    # same order of the groups, ties being broken by position
                    ordered = (
                        np.argsort(rates[passed], axis=1, kind="stable") == np.argsort(dev_rates, axis=1, kind="stable")
                    ).all(axis=1)
                    outcomes.dev[positions[passed]] = np.column_stack([frequent, distinct, ordered])
                    outcomes.view[positions[passed]] = number
                    passed = passed[frequent & distinct & ordered]
                outcomes.viable[positions[passed]] = True
        return outcomes


class Outcomes:
    """Test results of a batch of partitions."""

    def __init__(self, size: int) -> None:
        self.viable = np.zeros(size, dtype=bool)
        self.train = np.zeros((size, 2), dtype=bool)  # min_freq, distinct rates
        self.dev = np.zeros((size, 3), dtype=bool)  # min_freq, distinct rates, same ranks as train
        # last validation sample tested: -1 when there was none, 0 for dev, then the number of the fold
        self.view = np.full(size, -1)

    @classmethod
    def to_test(cls, size: int) -> "Outcomes":
        """Outcomes of partitions that all have to be tested one by one."""
        outcomes = cls(size)
        outcomes.viable[:] = True
        return outcomes


@dataclass
class RejectedPartitions:
    """History of consecutive partitions that failed the tests, written out only when it is read."""

    partitions: list[Partition]
    outcomes: Outcomes
    start: int
    min_freq: float | None
    n_folds: int
    nan: Hashable

    def __iter__(self) -> Iterator[dict]:
        """History entries, as :meth:`CombinationEvaluator._historize_combination` writes them."""
        outcomes = self.outcomes
        for position, partition in enumerate(self.partitions, start=self.start):
            combination = partition.to_dict()
            groups, index_to_groupby = combination.pop("combination"), combination.pop("index_to_groupby")
            yield {
                "train": self._block(outcomes.train[position]),
                Keys.VIABLE.value: False,
                "dev": self._dev_block(position),
                **combination,
                "n_mod": len(groups),
                "dropna": self.nan in index_to_groupby,
                "combination": index_to_groupby,
                Keys.INFO.value: "Not viable",
            }

    def _block(self, passed: np.ndarray) -> dict:
        keys = (Keys.MIN_FREQ.value, Keys.DISTINCT_RATES.value, Keys.RANKS_TRAIN_DEV.value)
        tests = {key: bool(test) for key, test in zip(keys, passed)}
        return add_info({Keys.VIABLE.value: all(tests.values()), **tests}, self.min_freq)

    def _dev_block(self, position: int) -> dict:
        view = int(self.outcomes.view[position])
        if view < 0:
            return {Keys.VIABLE.value: None}
        block = self._block(self.outcomes.dev[position])
        if view > 0:
            block[Keys.INFO.value] = f"[fold {view}/{self.n_folds}] {block[Keys.INFO.value]}"
        return block
