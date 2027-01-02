"""Module for multiclass combination evaluators."""

from abc import ABC
from collections.abc import Iterator

import numpy as np
import pandas as pd

from AutoCarver.combinations.multiclass.multiclass_target_rates import CAScoreRate, MulticlassTargetRate
from AutoCarver.combinations.utils.bic import BicCombinationEvaluator
from AutoCarver.combinations.utils.combination_evaluator import AggregatedSample, CombinationEvaluator
from AutoCarver.combinations.utils.combinations import group_crosstab
from AutoCarver.combinations.utils.dp import (
    Partition,
    chi2_partitions,
    compact_empty_modalities,
    dp_inputs_from_xagg,
)
from AutoCarver.combinations.utils.target_rate import TargetRate
from AutoCarver.features import GroupedList
from AutoCarver.stats.chi2 import cramerv_tschuprowt as _cramerv_tschuprowt
from AutoCarver.stats.chi2 import pearson_chi2 as _chi2_pearson


class MulticlassCombinationEvaluator(CombinationEvaluator[pd.DataFrame], ABC):
    """Multiclass combination evaluator class.

    The aggregation is a crosstab ``feature-groups (rows) × unordered
    target classes (cols)`` — the same shape
    :class:`~AutoCarver.combinations.ordinal.ordinal_combination_evaluators.OrdinalCombinationEvaluator`
    consumes, generalising the binary evaluator's 2-column Pearson chi² to K
    columns. Concrete subclasses pick which chi²-family statistic ranks
    combinations via :attr:`sort_by`:

    * :ref:`tschuprowt` — Tschuprow's T (**default**), whose ``sqrt((B-1)(K-1))``
      correction stays comparable across combinations with different group
      counts;
    * :ref:`cramerv` — Cramér's V.

    For ``K == 2`` both statistics — and the DP search — are numerically
    identical to :class:`~AutoCarver.combinations.binary.binary_combination_evaluators.BinaryCombinationEvaluator`,
    pinned bit-for-bit by a parity test.

    Search uses the same :ref:`progressive top-K interval DP <DPChi2>` as the
    binary path, generalised from a ``(2,)`` per-segment observed vector to a
    ``(K,)`` one.
    """

    is_y_multiclass = True
    _target_rate_classes: list[type[MulticlassTargetRate]] = [CAScoreRate]
    # narrow inherited attribute: multiclass evaluators always carry a MulticlassTargetRate
    # (enforced by _init_target_rate).
    target_rate: MulticlassTargetRate
    # narrow inherited `sort_by: str | None`: concrete subclasses always set a str.
    sort_by: str

    def _init_target_rate(self, target_rate: TargetRate[pd.DataFrame] | None) -> MulticlassTargetRate:
        """Initializes target rate."""
        if target_rate is None:
            return CAScoreRate()
        if not isinstance(target_rate, MulticlassTargetRate):
            raise ValueError("target_rate must be a MulticlassTargetRate")
        return target_rate

    def _grouper(self, xagg: AggregatedSample, groupby: dict) -> pd.DataFrame:
        """Groups a crosstab by ``groupby`` and sums column values by group.

        Shares :func:`group_crosstab` with the binary/ordinal paths: leaders
        are ordered by first appearance so grouping stays independent of
        label text.
        """
        return group_crosstab(xagg, groupby)

    def _association_measure(
        self,
        xagg: AggregatedSample | pd.Series | pd.DataFrame,
        n_obs: int | None = None,
        tol: float = 1e-10,
    ) -> dict[str, float | None]:
        """Computes Cramér's V and Tschuprow's T for a (groups x classes) crosstab.

        Used for the raw (one-shot) distribution and the NaN-fanout scoring
        path. The hot per-combination loop goes through
        :meth:`_get_best_combination_non_nan`'s DP, which evaluates the same
        closed-form chi² directly from prefix-summed per-modality counts so
        the per-modality crosstab does not have to be rebuilt on every
        combination.
        """
        values = np.asarray(xagg.values, dtype=float)
        n_groups, n_classes = values.shape
        chi2 = _chi2_pearson(values + tol)
        total = float(values.sum()) if n_obs is None else float(n_obs)
        cramerv, tschuprowt = _cramerv_tschuprowt(chi2, total, n_groups, n_classes, tol)
        return {"cramerv": cramerv, "tschuprowt": tschuprowt}

    def _get_best_combination_non_nan(self) -> dict | None:
        """DP-based override with progressive top-K (mirrors the ordinal/binary paths).

        Fits (and fixes) the CA axis from the feature's raw train crosstab
        *before* any candidate is scored (see :meth:`MulticlassTargetRate.fit_axis`)
        — every later viability check (train candidate, dev candidate) then
        projects onto that same axis.

        The NaN path (:meth:`_get_best_combination_with_nan`) only needs a DP when
        this search fails: otherwise it enumerates over the already-small grouped
        label set, where the inherited enumerate-and-score path is cheap.
        """
        feature_labels = self.feature.labels
        if feature_labels is None:
            raise RuntimeError(f"[{self.__name__}] feature labels are not populated")
        raw_labels = GroupedList(feature_labels[:])

        if self.feature.has_nan:
            if self.feature.dropna:
                raw_labels.remove(self.feature.nan)
            self.samples.dropna(self.feature.nan)

        # fixing the CA axis from the raw (un-grouped) train crosstab, before any
        # combination (train or dev) is scored against it. Must run before the
        # historize/bail-out below: the inherited NaN path (which may now run
        # after a Gate-1 bail-out) needs the axis fitted.
        self.target_rate.fit_axis(self.samples.train.xagg)  # type: ignore

        self._historize_raw_combination()

        if self.samples.train.shape[0] <= 1:
            return None

        raw_index = list(raw_labels)
        # samples.train.xagg is a crosstab DataFrame for multiclass evaluators
        M, n_per_mod, col_sums = dp_inputs_from_xagg(self.samples.train.xagg, raw_index)  # type: ignore

        # Progressive top-K with ×4 growth (shared driver), mirroring binary/ordinal.
        viable = self._search_escalating(
            lambda top_k: _chi2_partitions(
                M,
                n_per_mod,
                col_sums,
                max_n_mod=self.max_n_mod,
                raw_index=raw_index,
                sort_by=self.sort_by,
                top_k=top_k,
            )
        )
        self._rebuild_winner_xagg(viable)

        self._apply_best_combination(viable)
        return viable

    def _get_best_combination_with_nan(self, best_combination: dict | None) -> dict | None:
        """Fans missing values out around the DP's best partitions when the non-NaN search failed."""
        if best_combination is not None or not (self.dropna and self.feature.has_nan):
            return super()._get_best_combination_with_nan(best_combination)
        return self._search_nan_fanout_crosstab(
            lambda labels, top_k: _chi2_partitions(
                *dp_inputs_from_xagg(self.samples.train.xagg, labels),  # type: ignore
                max_n_mod=self.max_n_mod,
                raw_index=labels,
                sort_by=self.sort_by,
                top_k=top_k,
            )
        )


class TschuprowtMulticlassCombinations(MulticlassCombinationEvaluator):
    """Tschuprow's T based combination evaluation toolkit (multiclass default).

    Search uses :ref:`progressive top-K interval DP <DPChi2>` over the
    closed-form Pearson :math:`\\chi^2` decomposition, generalised to a
    ``(B, K)`` table. Statistically equivalent to
    :func:`scipy.stats.chi2_contingency` — bit-exact agreement pinned by
    parity tests; for a 2-class target, numerically identical to
    :class:`~AutoCarver.combinations.binary.binary_combination_evaluators.TschuprowtCombinations`.
    """

    sort_by = "tschuprowt"


class CramervMulticlassCombinations(MulticlassCombinationEvaluator):
    """Cramér's V based combination evaluation toolkit.

    Same DP search as :class:`TschuprowtMulticlassCombinations` (see
    :ref:`DPChi2`); only the ``sort_by`` key differs.
    """

    sort_by = "cramerv"


class BicMulticlassCombinations(BicCombinationEvaluator, MulticlassCombinationEvaluator):
    """BIC based combination evaluation toolkit for a multiclass target.

    See :ref:`BicCombinations`.
    """

    def _fit_target_rate(self) -> None:
        self.target_rate.fit_axis(self.samples.train.xagg)  # type: ignore


# ---------------------------------------------------------------------------
# Closed-form chi^2 helpers (K-column contingency tables)
# ---------------------------------------------------------------------------
# _chi2_pearson and _cramerv_tschuprowt are shared with the binary family via
# AutoCarver.stats.chi2 (imported above).


def _chi2_partitions(
    M: np.ndarray,
    n_per_mod: np.ndarray,
    col_sums: np.ndarray,
    *,
    max_n_mod: int,
    raw_index: list,
    sort_by: str,
    top_k: int,
    tol: float = 1e-10,
) -> Iterator[Partition]:
    """Top-K consecutive partitions ranked by ``sort_by`` (cramerv / tschuprowt), found as they are asked for.

    See :func:`~AutoCarver.combinations.utils.dp.chi2_partitions`. Empty raw modalities (all-zero
    rows) carry no observations and must never form their own group: an empty group changes the
    effective number of groups, silently shifting which candidates are even comparable. The search
    runs over the non-empty modalities only, and each empty one is folded back into an adjacent
    group (leading empties join the first group, trailing empties the last).
    """
    _ = col_sums  # same as the column sums of ``M``
    keep, kept_M, _ = compact_empty_modalities(M, n_per_mod)
    if n_per_mod.sum() < 2:
        return iter(())
    return chi2_partitions(kept_M, raw_index, keep, max_n_mod=max_n_mod, sort_by=sort_by, top_k=top_k, tol=tol)


def _top_k_partitions_chi2_dp_multiclass(
    M: np.ndarray, n_per_mod: np.ndarray, col_sums: np.ndarray, **kwargs
) -> list[dict]:
    """:func:`_chi2_partitions` as a list of ``{combination, index_to_groupby, cramerv, tschuprowt}``."""
    return [partition.to_dict() for partition in _chi2_partitions(M, n_per_mod, col_sums, **kwargs)]
