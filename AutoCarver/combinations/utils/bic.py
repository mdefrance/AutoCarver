"""BIC-based ranking of combinations, shared by the four combination-evaluator families."""

import heapq
import itertools
import math
from abc import ABC
from collections.abc import Callable, Hashable, Iterator

import numpy as np
import pandas as pd

from AutoCarver.combinations.utils.combination_evaluator import AggregatedSample, CombinationEvaluator, not_seen
from AutoCarver.combinations.utils.dp import (
    BestPartitions,
    Partition,
    exclude_empty_segments,
    raw_bounds,
    segment_differences,
)


class BicCombinationEvaluator(CombinationEvaluator, ABC):
    """Ranks combinations by the BIC they gain over not using the feature at all.

    The gain is ``deviance removed - log(n) * parameters added``: the first term
    is additive over groups, the second only depends on the number of groups, so
    the interval DP is exact. Combined with one evaluator family, which brings the
    target rate, the grouper and the viability tests.
    """

    sort_by = "bic"
    # the gain is signed: a negative one is worse than no split
    rank_by_magnitude = False

    def _fit_target_rate(self) -> None:
        """Fixes what the target rate needs before any combination is tested."""

    def _cache_modality_stats(self) -> None:
        """Refreshes the per-modality statistics used by faster viability tests."""

    def _bounded(
        self, xagg: AggregatedSample | pd.Series | pd.DataFrame, labels: list
    ) -> AggregatedSample | pd.Series | pd.DataFrame:
        """Limits the weight of extreme target values before scoring (continuous targets only)."""
        _ = labels
        return xagg

    def _modality_table(self, xagg: AggregatedSample | pd.Series | pd.DataFrame, labels: list) -> np.ndarray:
        """Target counts per modality, or ``(n, sum of y - mean(y))`` for a continuous target.

        Labels missing from ``xagg`` get a row of zeros.
        """
        position = {label: i for i, label in enumerate(xagg.index)}
        if self.is_y_continuous:
            values = [np.asarray(v if isinstance(v, (list, np.ndarray)) else [], dtype=float) for v in xagg.values]
            mean = float(np.concatenate(values).mean()) if any(v.size for v in values) else 0.0
            rows = np.array([[v.size, (v - mean).sum()] for v in values])
        else:
            rows = np.asarray(xagg.values, dtype=float)
        table = np.zeros((len(labels), rows.shape[1]))
        for i, label in enumerate(labels):
            if label in position:
                table[i] = rows[position[label]]
        return table

    def _total_deviation(self, xagg: AggregatedSample | pd.Series | pd.DataFrame, labels: list) -> float:
        """Sum of squares of a continuous target around its mean (unused for the other targets)."""
        if not self.is_y_continuous:
            return 0.0
        wanted = set(labels)
        kept = [
            v
            for label, v in zip(xagg.index, xagg.values, strict=True)
            if label in wanted and isinstance(v, (list, np.ndarray))
        ]
        y = np.concatenate([np.asarray(v, dtype=float) for v in kept]) if kept else np.zeros(1)
        return float(((y - y.mean()) ** 2).sum()) if y.size else 0.0

    def _group_fit(self, group: np.ndarray) -> float:
        """Additive part of the fit brought by one group."""
        if self.is_y_continuous:
            return float(group[1] ** 2 / group[0]) if group[0] else 0.0
        counts = group[group > 0]
        return float((counts * np.log(counts / counts.sum())).sum())

    def _group_fits(self, groups: np.ndarray) -> np.ndarray:
        """:meth:`_group_fit` of each group of an array, target statistics being on its last axis."""
        with np.errstate(all="ignore"):
            if self.is_y_continuous:
                return np.where(groups[..., 0] != 0, groups[..., 1] ** 2 / groups[..., 0], 0.0)
            shares = np.log(groups / groups.sum(axis=-1, keepdims=True))
            return np.where(groups > 0, groups * shares, 0.0).sum(axis=-1)

    def _gain(self, fit: float, n_groups: int, total: np.ndarray, deviation: float) -> float | None:
        """BIC gained over a single group, from the summed :meth:`_group_fit`."""
        n_obs = float(total[0] if self.is_y_continuous else total.sum())
        if n_groups < 2 or n_obs < 2:
            return None
        if self.is_y_continuous:
            if deviation <= 0:
                return None
            # a perfect fit has an infinite likelihood: floored
            removed = -n_obs * math.log(max(1 - fit / deviation, 1e-12))
            return removed - math.log(n_obs) * (n_groups - 1)
        removed = 2 * (fit - self._group_fit(total))
        return removed - math.log(n_obs) * (n_groups - 1) * (int((total > 0).sum()) - 1)

    def _association_measure(
        self,
        xagg: AggregatedSample | pd.Series | pd.DataFrame,
        n_obs: int | None = None,
        tol: float = 1e-10,
    ) -> dict[str, float | None]:
        """Computes the BIC gained by the groups of ``xagg`` (``n_obs`` and ``tol`` are unused)."""
        _, _ = n_obs, tol
        labels = list(xagg.index)
        xagg = self._bounded(xagg, labels)
        table = self._modality_table(xagg, labels)
        fit = sum(self._group_fit(group) for group in table)
        return {"bic": self._gain(fit, len(table), table.sum(axis=0), self._total_deviation(xagg, labels))}

    def _partitions_by_size(self, labels: list, nan: Hashable | None = None) -> Callable[[int], Iterator[Partition]]:
        """Function giving the top-K consecutive partitions of ``labels`` of each size, best BIC gain first.

        With ``nan``, its modality is tried in each group, or alone. The best partitions of each
        size are all kept: the largest ones have the best gains but often fail the viability tests.
        Partitions are found as they are asked for, and remembered from one call to the next.
        """
        rows = labels if nan is None else [*labels, nan]
        xagg = self._bounded(self.samples.train.xagg, rows)
        table = self._modality_table(xagg, rows)
        # empty modalities never form their own group: they are folded into a neighbour
        sizes = (table[:, 0] if self.is_y_continuous else table.sum(axis=1))[: len(labels)]
        keep = np.flatnonzero(sizes > 0)
        cap = min(self.max_n_mod, len(keep) + (nan is not None))
        if cap < 2 or not len(keep):
            return lambda top_k: iter(())
        total, deviation = table.sum(axis=0), self._total_deviation(xagg, rows)
        if self.is_y_continuous:  # centering on the labels searched (the sample may hold missing values too)
            table[:, 1] -= table[:, 0] * total[1] / total[0]

        segments = segment_differences(table[keep])
        costs = exclude_empty_segments(self._group_fits(segments))
        if nan is None:
            search = BestPartitions(costs, cap)
            of_size = search.of_size
        else:
            nan_costs = exclude_empty_segments(self._group_fits(segments + table[-1]))
            search = BestPartitions(costs, cap, nan_costs=nan_costs, nan_cost=self._group_fit(table[-1]))
            of_size = search.of_size_with_nan

        def ranked(n_groups: int, top_k: int) -> Iterator[Partition]:
            for fit, splits, nan_group in itertools.islice(of_size(n_groups), top_k):
                metrics = {"bic": self._gain(fit, n_groups, total, deviation)}
                yield Partition(labels, raw_bounds(splits, keep, len(labels)), metrics, nan, nan_group)

        return lambda top_k: heapq.merge(
            *(ranked(n_groups, top_k) for n_groups in range(2, cap + 1)),
            key=lambda partition: self._rank_key(partition.metrics["bic"]),
            reverse=True,
        )

    def _top_k_partitions(self, labels: list, top_k: int, nan: Hashable | None = None) -> list[dict]:
        """Top-K consecutive partitions of ``labels`` for each number of groups, ranked by BIC gain."""
        return [partition.to_dict() for partition in self._partitions_by_size(labels, nan)(top_k)]

    def _search(self, labels: list, nan: Hashable | None = None) -> dict | None:
        """First viable partition, best BIC gain first."""
        partitions = self._partitions_by_size(labels, nan)
        historized: set[tuple] = set()
        top_k = self.dp_top_k_initial
        while True:
            # gain of the last partition kept, for the sizes that have more of them
            left_out: list[float] = []
            viable, _ = self._walk_partitions(not_seen(self._until_left_out(partitions, top_k, left_out), historized))
            if viable is not None or not left_out or not self._escalation_allowed():
                break
            top_k *= 4
        self._rebuild_winner_xagg(viable)
        self._apply_best_combination(viable)
        return viable

    def _until_left_out(
        self, partitions: Callable[[int], Iterator[Partition]], top_k: int, left_out: list[float]
    ) -> Iterator[Partition]:
        """The top-K partitions of each size. ``left_out`` receives the last gain of the sizes cut at ``top_k``.

        When the search can go on with a larger ``top_k``, stops below the first of these gains:
        the next round tells whether the partitions left out beat what is below.
        """
        n_found: dict[int, int] = {}
        for partition in partitions(top_k):
            gain = self._rank_key(partition.metrics["bic"])
            if left_out and self.dp_escalate and gain < left_out[0]:
                return
            yield partition
            n_groups = len(partition.bounds) - 1 + (partition.nan_group == len(partition.bounds) - 1)
            n_found[n_groups] = n_found.get(n_groups, 0) + 1
            if n_found[n_groups] == top_k:
                left_out.append(gain)

    def _get_best_combination_non_nan(self) -> dict | None:
        """Interval DP over the non-missing modalities, best BIC gain first."""
        if self.feature.labels is None:
            raise RuntimeError(f"[{self.__name__}] feature labels are not populated")
        labels = list(self.feature.labels)
        if self.feature.has_nan:
            if self.feature.dropna:
                labels.remove(self.feature.nan)
            self.samples.dropna(self.feature.nan)

        self._fit_target_rate()
        self._historize_raw_combination()
        if self.samples.train.shape[0] <= 1:
            return None

        self._cache_modality_stats()
        return self._search(labels)

    def _get_best_combination_with_nan(self, best_combination: dict | None) -> dict | None:
        """Tries missing values in each group, or alone."""
        if not (self.dropna and self.feature.has_nan):
            return super()._get_best_combination_with_nan(best_combination)
        if self.feature.labels is None:
            raise RuntimeError(f"[{self.__name__}] feature labels are not populated")
        if best_combination is None:
            self.samples.restore_raw()
        self._cache_modality_stats()
        nan = self.feature.nan
        return self._search([label for label in self.feature.labels if label != nan], nan)
