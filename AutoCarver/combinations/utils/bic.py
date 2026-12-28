"""BIC-based ranking of combinations, shared by the four combination-evaluator families."""

import math
from abc import ABC
from collections.abc import Hashable

import numpy as np
import pandas as pd

from AutoCarver.combinations.utils.combination_evaluator import AggregatedSample, CombinationEvaluator
from AutoCarver.combinations.utils.combinations import combination_formatter
from AutoCarver.combinations.utils.dp import (
    splits_to_combination,
    top_k_partitions,
    top_k_partitions_with_nan,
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
            values = [np.asarray(v if isinstance(v, list) else [], dtype=float) for v in xagg.values]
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
        kept = [v for label, v in zip(xagg.index, xagg.values, strict=True) if label in wanted and isinstance(v, list)]
        y = np.concatenate([np.asarray(v, dtype=float) for v in kept]) if kept else np.zeros(1)
        return float(((y - y.mean()) ** 2).sum()) if y.size else 0.0

    def _group_fit(self, group: np.ndarray) -> float:
        """Additive part of the fit brought by one group."""
        if self.is_y_continuous:
            return float(group[1] ** 2 / group[0]) if group[0] else 0.0
        counts = group[group > 0]
        return float((counts * np.log(counts / counts.sum())).sum())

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

    def _top_k_partitions(self, labels: list, top_k: int, nan: Hashable | None = None) -> list[dict]:
        """Top-K consecutive partitions of ``labels`` for each number of groups, ranked by BIC gain.

        With ``nan``, its modality is tried in each group, or alone. The best partitions of each
        size are all kept: the largest ones have the best gains but often fail the viability tests.
        """
        rows = labels if nan is None else [*labels, nan]
        xagg = self._bounded(self.samples.train.xagg, rows)
        table = self._modality_table(xagg, rows)
        # empty modalities never form their own group: they are folded into a neighbour
        sizes = (table[:, 0] if self.is_y_continuous else table.sum(axis=1))[: len(labels)]
        keep = np.flatnonzero(sizes > 0)
        cap = min(self.max_n_mod, len(keep) + (nan is not None))
        if cap < 2 or not len(keep):
            return []
        total, deviation = table.sum(axis=0), self._total_deviation(xagg, rows)
        if self.is_y_continuous:  # centering on the labels searched (the sample may hold missing values too)
            table[:, 1] -= table[:, 0] * total[1] / total[0]
        prefix = np.vstack([np.zeros(table.shape[1]), table[keep].cumsum(axis=0)])
        n_kept = len(keep)

        def costs(extra: np.ndarray | float) -> dict[tuple[int, int], float]:
            return {
                (i, j): self._group_fit(prefix[j] - prefix[i] + extra)
                for i in range(n_kept)
                for j in range(i + 1, n_kept + 1)
            }

        seg_costs = costs(0.0)
        if nan is None:
            entries = [
                (*entry, None)
                for entry in top_k_partitions(n_mod=n_kept, cap=cap, seg_cost=lambda i, j: seg_costs[i, j], top_k=top_k)
            ]
        else:
            nan_costs = costs(table[-1])
            entries = top_k_partitions_with_nan(
                n_mod=n_kept,
                max_n_mod=cap,
                seg_cost=lambda i, j: seg_costs[i, j],
                nan_seg_cost=lambda i, j: nan_costs[i, j],
                nan_cost=self._group_fit(table[-1]),
                top_k=top_k,
            )

        out = []
        for n_groups, fit, splits, nan_group in entries:
            combination = splits_to_combination(splits, labels, keep=keep)
            if nan_group == len(combination):
                combination.append([nan])
            elif nan_group is not None:
                combination[nan_group].append(nan)
            gain = self._gain(fit, n_groups, total, deviation)
            out.append(
                {"combination": combination, "index_to_groupby": combination_formatter(combination), "bic": gain}
            )
        out.sort(key=lambda entry: self._rank_key(entry["bic"]), reverse=True)
        return out

    def _search(self, labels: list, nan: Hashable | None = None) -> dict | None:
        """First viable partition, best BIC gain first."""

        def run_round(top_k: int) -> tuple[list[dict], int]:
            found = self._top_k_partitions(labels, top_k, nan)
            gains: dict[int, list[float]] = {}
            for entry in found:
                gains.setdefault(len(entry["combination"]), []).append(self._rank_key(entry["bic"]))
            # sizes with partitions left out, all of them below the last one kept
            left_out = [of_size[-1] for of_size in gains.values() if len(of_size) >= top_k]
            if left_out and self.dp_escalate:  # the next round tells whether they beat what is below
                found = [entry for entry in found if self._rank_key(entry["bic"]) >= max(left_out)]
            return found, top_k if left_out else 0

        viable = self._search_escalating_nan(run_round)
        self._rebuild_winner_xagg(viable)
        self._apply_best_combination(viable)
        return viable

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
