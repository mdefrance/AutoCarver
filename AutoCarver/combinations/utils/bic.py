"""BIC-based ranking of combinations, shared by the four combination-evaluator families."""

import math
from abc import ABC

import numpy as np
import pandas as pd

from AutoCarver.combinations.utils.combination_evaluator import AggregatedSample, CombinationEvaluator
from AutoCarver.combinations.utils.combinations import combination_formatter
from AutoCarver.combinations.utils.dp import build_group_assignment, splits_to_combination, top_k_partitions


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

    def _top_k_partitions(self, labels: list, top_k: int) -> list[dict]:
        """Top-K consecutive partitions of ``labels`` ranked by BIC gain."""
        xagg = self._bounded(self.samples.train.xagg, labels)
        table = self._modality_table(xagg, labels)
        # empty modalities never form their own group: they are folded into a neighbour
        keep = np.flatnonzero((table[:, 0] if self.is_y_continuous else table.sum(axis=1)) > 0)
        cap = min(self.max_n_mod, len(keep))
        if cap < 2:
            return []
        total, deviation = table.sum(axis=0), self._total_deviation(xagg, labels)
        if self.is_y_continuous:  # centering on the labels searched (the table may hold missing values too)
            table[:, 1] -= table[:, 0] * total[1] / total[0]
        prefix = np.vstack([np.zeros(table.shape[1]), table[keep].cumsum(axis=0)])
        n_kept = len(keep)
        costs = {
            (i, j): self._group_fit(prefix[j] - prefix[i]) for i in range(n_kept) for j in range(i + 1, n_kept + 1)
        }

        scored = []
        for n_groups, fit, splits in top_k_partitions(
            n_mod=n_kept, cap=cap, seg_cost=lambda i, j: costs[i, j], top_k=top_k
        ):
            scored.append((self._gain(fit, n_groups, total, deviation), splits))
        scored.sort(key=lambda entry: self._rank_key(entry[0]), reverse=True)

        out = []
        for gain, splits in scored[:top_k]:
            combination = splits_to_combination(splits, labels, keep=keep)
            out.append(
                {"combination": combination, "index_to_groupby": combination_formatter(combination), "bic": gain}
            )
        return out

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
        viable = self._search_escalating(lambda top_k: self._top_k_partitions(labels, top_k))
        self._rebuild_winner_xagg(viable)
        self._apply_best_combination(viable)
        return viable

    def _get_best_combination_with_nan(self, best_combination: dict | None) -> dict | None:
        """Tries missing values in each group, or alone, around the best partitions."""
        if not (self.dropna and self.feature.has_nan):
            return super()._get_best_combination_with_nan(best_combination)
        if best_combination is None:
            self.samples.restore_raw()
        self._cache_modality_stats()

        modalities = list(self.samples.train.xagg.index)
        xagg = self._bounded(self.samples.train.xagg, modalities)
        table, deviation = self._modality_table(xagg, modalities), self._total_deviation(xagg, modalities)
        total, position = table.sum(axis=0), {label: i for i, label in enumerate(modalities)}

        def scorer(index_to_groupby: dict) -> dict:
            assign, n_groups = build_group_assignment(index_to_groupby, position, len(modalities))
            groups = np.zeros((n_groups, table.shape[1]))
            np.add.at(groups, assign, table)
            return {"bic": self._gain(sum(self._group_fit(group) for group in groups), n_groups, total, deviation)}

        return self._search_nan_fanout(self._top_k_partitions, scorer)
