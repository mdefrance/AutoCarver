"""BIC-based ranking of combinations, shared by the four combination-evaluator families."""

import math
from abc import ABC

import numpy as np
import pandas as pd

from AutoCarver.combinations.utils.combination_evaluator import AggregatedSample, CombinationEvaluator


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
