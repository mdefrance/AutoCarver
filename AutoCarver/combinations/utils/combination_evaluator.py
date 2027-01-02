"""CombinationEvaluator class to evaluate
the best combination of modalities for a feature."""

import itertools
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic
from warnings import warn

import numpy as np
import pandas as pd
from tqdm import tqdm

from AutoCarver.combinations.utils.batch_testing import (
    BatchTester,
    GroupedSample,
    Outcomes,
    RejectedPartitions,
    by_shape,
)
from AutoCarver.combinations.utils.combinations import (
    combination_formatter,
    consecutive_combinations,
    nan_combinations,
    order_apply_combination,
    xagg_apply_combination,
)
from AutoCarver.combinations.utils.dp import Partition, nan_fanout, sort_key
from AutoCarver.combinations.utils.significance import signal_p_value
from AutoCarver.combinations.utils.target_rate import TargetRate, XAgg
from AutoCarver.combinations.utils.testing import Keys, Messages, is_viable, test_viability
from AutoCarver.features import BaseFeature, GroupedList


class AggregatedSample:
    """Sample class to store aggregated samples.

    The public ``xagg`` is typed as mandatory ``pd.Series | pd.DataFrame``. The
    constructor accepts ``None`` so that placeholders (default factories, optional
    dev samples) are expressible, but reading ``.xagg`` on an unset sample raises.
    Use :attr:`has_xagg` to check presence without triggering.
    """

    def __init__(
        self,
        xagg: pd.Series | pd.DataFrame | None = None,
        _raw: pd.Series | pd.DataFrame | None = None,
    ) -> None:
        self._xagg: pd.Series | pd.DataFrame | None = xagg
        self._raw: pd.Series | pd.DataFrame | None = _raw
        # setting xtab_dev to xtab if not provided
        if self._raw is None and self._xagg is not None:
            self._raw = self._xagg.copy()

    @property
    def xagg(self) -> pd.Series | pd.DataFrame:
        """Returns the aggregated sample, or raises if not set."""
        if self._xagg is None:
            raise RuntimeError("[AggregatedSample] xagg is not set")
        return self._xagg

    @xagg.setter
    def xagg(self, value: pd.Series | pd.DataFrame) -> None:
        self._xagg = value

    @property
    def has_xagg(self) -> bool:
        """Whether xagg is set."""
        return self._xagg is not None

    @property
    def raw(self) -> pd.Series | pd.DataFrame | None:
        """Returns the raw value of the xagg"""
        return self._raw

    @raw.setter
    def raw(self, value: pd.Series | pd.DataFrame | None) -> None:
        """Sets the raw value of the xagg"""

        # setting raw value
        self._raw = value

        # copying xagg
        if value is not None:
            self.xagg = value.copy()

    @property
    def shape(self) -> tuple[int, ...]:
        """Returns the shape of the xagg"""
        return self.xagg.shape

    @property
    def index(self) -> pd.Index:
        """Returns the index of the xagg"""
        return self.xagg.index

    @property
    def columns(self) -> pd.Index:
        """Returns the columns of the xagg"""
        return self.xagg.columns

    @property
    def values(self):
        """Returns the values of the xagg"""
        return self.xagg.values

    def groupby(self, *args, **kwargs):
        """Groups the xagg by the specified indices"""
        return self.xagg.groupby(*args, **kwargs)


@dataclass
class AggregatedSamples:
    """stores train, dev and (optional) cross-validation fold samples.

    ``dev`` is the single explicit validation view (set via ``X_dev``); ``folds``
    are additional held-out views from cross-validation. Both feed the robustness
    veto identically — a combination must pass on ``dev`` *and* every fold (see
    :meth:`CombinationEvaluator._test_robustness`).
    """

    train: AggregatedSample = field(default_factory=AggregatedSample)
    dev: AggregatedSample = field(default_factory=AggregatedSample)
    folds: list[AggregatedSample] = field(default_factory=list)

    def set(
        self,
        train: pd.Series | pd.DataFrame | None,
        dev: pd.Series | pd.DataFrame | None = None,
        folds: list[pd.Series | pd.DataFrame | None] | None = None,
    ) -> None:
        """Sets the train, dev and fold samples"""

        # setting train, dev and fold samples
        self.train = AggregatedSample(train)
        self.dev = AggregatedSample(dev)
        self.folds = [AggregatedSample(fold) for fold in folds if fold is not None] if folds else []

    def _validation_samples(self) -> list[AggregatedSample]:
        """dev + folds — every view that a combination must stay viable on."""
        return [self.dev, *self.folds]

    def dropna(self, feature_nan: str) -> None:
        """Removes nans from the samples"""

        # removing nans from crosstabs (filter_nan returns None when raw is None;
        # only assign when filtering actually produced a frame)
        for sample in self._validation_samples():
            filtered = filter_nan(sample.raw, feature_nan)
            if filtered is not None:
                sample.xagg = filtered
        train_filtered = filter_nan(self.train.raw, feature_nan)
        if train_filtered is not None:
            self.train.xagg = train_filtered

    def restore_raw(self) -> None:
        """Resets each sample's xagg from its raw copy (undoes ``dropna`` filtering)."""
        for sample in [self.train, *self._validation_samples()]:
            if sample.raw is not None:
                sample.xagg = sample.raw.copy()

    def set_indices_to_values(self, feature: BaseFeature) -> None:
        """Resets the index of the samples"""

        # renaming index to feature values
        if self.train.raw is not None:
            self.train.raw.rename(index=feature.value_per_label, inplace=True)
        for sample in self._validation_samples():
            if sample.raw is not None:
                sample.raw.rename(index=feature.value_per_label, inplace=True)

    def __repr__(self) -> str:
        return f"AggregatedSamples(train={self.train.shape}, dev={self.dev.shape}, folds={len(self.folds)})"

    def apply_combination(self, feature: BaseFeature) -> None:
        """Applies best combination to xagg"""

        # applying best_combination to xaggs
        self.train.raw = xagg_apply_combination(self.train.raw, feature)
        for sample in self._validation_samples():
            sample.raw = xagg_apply_combination(sample.raw, feature)


class CombinationEvaluator(ABC, Generic[XAgg]):
    """CombinationEvaluator class to evaluate
    the best combination of modalities for a feature."""

    __name__ = "CombinationEvaluator"

    is_y_binary = False
    is_y_continuous = False
    is_y_multiclass = False
    is_y_ordinal = False
    sort_by = None

    # Whether ``sort_by`` is a signed metric that must be ranked by magnitude. The chi²
    # and effect-size measures are non-negative, so signed ranking is already magnitude
    # ranking for them; the ordinal rank statistics are signed, and a declared ordinal's
    # order cannot be flipped to make a negative association positive. Ranking those by
    # signed value would pick the least negative — the weakest grouping — over a strong
    # inverse signal.
    rank_by_magnitude: bool = False

    # Initial top-K for the DP-based segmentation
    # path used by the continuous and binary subclasses. When ``dp_escalate`` is
    # on, the fallback loop in ``_get_best_combination_non_nan`` /
    # ``_get_best_combination_with_nan`` grows ``top_k`` (×4 per round) from this
    # starting point until either a viable candidate is found or the DP exhausts
    # every consecutive partition — making the search exhaustive in the worst
    # case while keeping the common case (viable in top ~100) essentially free.
    dp_top_k_initial: int = 2000

    def __init__(
        self,
        *,
        verbose: bool = False,
        target_rate: TargetRate[XAgg] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        verbose : bool, optional
            Whether to print progress / statistics, by default ``False``.

        target_rate : TargetRate, optional
            Target rate strategy. If ``None``, each evaluator subclass picks its own
            default in :meth:`_init_target_rate`.
        """
        self.verbose: bool = verbose

        # attributes to be set by get_best_combination
        self._feature: BaseFeature | None = None
        self.samples: AggregatedSamples = AggregatedSamples()
        self._statistics_cache = None
        self.target_rate: TargetRate[XAgg] = self._init_target_rate(target_rate)
        # default alpha so callers that drive viability tests directly (without
        # going through ``get_best_combination``) get a sensible Wilson interval.
        self.min_freq_alpha: float = 0.05
        # whether the DP fallback may grow top_k when no robust combination is
        # found in the initial batch. Defaults True here so direct-evaluator use
        # stays exhaustive; the carver/config path overrides it (default False).
        self.dp_escalate: bool = True
        # rescue-rerun state: True while re-searching with the min_freq veto waived
        self._rescue_mode: bool = False

    @abstractmethod
    def _init_target_rate(self, target_rate: TargetRate[XAgg] | None) -> TargetRate[XAgg]:
        """Initializes target rate."""
        if target_rate is None:
            raise NotImplementedError("Subclasses must implement _init_target_rate to provide a default target rate")
        return target_rate

    @property
    def feature(self) -> BaseFeature:
        """Current feature under evaluation (set by ``get_best_combination``)."""
        if self._feature is None:
            raise RuntimeError(f"[{self.__name__}] feature is not set; call get_best_combination first")
        return self._feature

    @feature.setter
    def feature(self, value: BaseFeature) -> None:
        self._feature = value

    def __repr__(self) -> str:
        return f"{self.__name__}(target_rate={self.target_rate.__name__})"

    def _group_xagg_by_combinations(self, combinations: Iterable[list]) -> Iterator[dict]:
        """Streams ``{xagg, combination, index_to_groupby}`` for each combination.

        Yields one entry at a time so the caller can fuse this with scoring
        without ever materialising the full 92k-entry list (the dominant
        source of peak RAM in the continuous case).
        """
        for combination in tqdm(combinations, desc="Grouping modalities   ", disable=not self.verbose):
            index_to_groupby = combination_formatter(combination)
            yield {
                "xagg": self._grouper(self.samples.train, index_to_groupby),
                "combination": combination,
                "index_to_groupby": index_to_groupby,
            }

    def _compute_associations(self, grouped_xaggs: Iterable[dict]) -> Iterator[dict]:
        """Streams light association dicts ``{combination, index_to_groupby, <metric>}``.

        The heavy ``xagg`` is consumed for scoring and then **dropped** — only
        the lightweight identifying fields and the association metric are
        carried downstream so peak memory does not grow with the number of
        combinations. Output is in arrival order; the caller is expected to
        sort by the configured metric.
        """
        n_obs: int = self.samples.train.xagg.apply(sum).sum()  # type: ignore
        for grouped_xagg in tqdm(grouped_xaggs, desc="Computing associations", disable=not self.verbose):
            measure = self._association_measure(grouped_xagg["xagg"], n_obs=n_obs)
            yield {
                "combination": grouped_xagg["combination"],
                "index_to_groupby": grouped_xagg["index_to_groupby"],
                **measure,
            }

    def _rank_key(self, value: float | None) -> float:
        """Descending-sort key for a candidate's ``sort_by`` metric.

        Takes the magnitude when the metric is signed (see :attr:`rank_by_magnitude`),
        so a strong inverse association outranks a weak direct one. ``None`` / ``NaN``
        still sort last.
        """
        if self.rank_by_magnitude and value is not None:
            return sort_key(abs(value))
        return sort_key(value)

    def _get_best_association(self, combinations: Iterable[list[list[str]]]) -> dict | None:
        """Streams grouping → scoring → viability in one pass.

        - ``combinations`` is consumed lazily (generator-friendly).
        - Grouping and scoring are fused: each combination is grouped, scored,
          and the heavy xagg is dropped before moving to the next one.
        - The lightweight associations are collected (each ~ a few hundred
          bytes) and sorted by ``self.sort_by``; the viability walk then
          lazily rebuilds the xagg only for combinations it actually tests
          (see :meth:`_test_viability_train`).

        Returns
        -------
        dict | None
            Best viable association (with grouped xagg rebuilt on demand),
            or ``None`` if no combination satisfied the viability checks.
        """
        # fused stream: combinations -> grouped -> scored (light, no xagg)
        association_stream = self._compute_associations(self._group_xagg_by_combinations(combinations))

        # collect & sort by metric (NaN / None last, matching prior pandas behaviour)
        associations = list(association_stream)
        metric = self.sort_by
        associations.sort(key=lambda assoc: self._rank_key(assoc.get(metric)), reverse=True)

        # testing viability of combination (lazy-rebuilds xagg per candidate)
        best_combination = self._get_viable_combination(associations)

        # applying best combination to feature labels and xtab
        self._apply_best_combination(best_combination)

        return best_combination

    def _apply_best_combination(self, best_association: dict | None) -> None:
        """Applies best combination to feature labels and xtab"""

        # checking that a combination was found
        if best_association is not None:
            # resetting samples' indices to values
            self.samples.set_indices_to_values(self.feature)

            # applying best_combination to feature labels
            labels = order_apply_combination(self.feature.labels, best_association["combination"])

            # updating feature's values according to combination
            self.feature.update(labels, convert_labels=True)

            # applying best_combination to raw xagg and xagg_dev
            self.samples.apply_combination(self.feature)

            # udpating statistics — `apply_combination` always populates
            # `samples.train.raw`; narrow Optional so the overloaded
            # compute() returns DataFrame (not DataFrame | None).
            raw = self.samples.train.raw
            if raw is None:
                raise RuntimeError(f"[{self.__name__}] samples.train.raw is not populated after apply_combination")
            self.feature.statistics = self.target_rate.compute(raw)

            # snapshotting any per-feature state the rate was fit on (ridit reference, CA axis)
            # so the same rate can be recomputed on a future sample (see AutoCarver.stability)
            self.feature.rate_reference = self.target_rate.reference_to_json()

    def _get_best_combination_non_nan(self) -> dict | None:
        """Computes associations of the tab for each combination of non-nans

        - dropna has to be set to True
        """

        # raw ordering without nans (labels are populated before this method runs)
        feature_labels = self.feature.labels
        if feature_labels is None:
            raise RuntimeError(f"[{self.__name__}] feature labels are not populated")
        raw_labels = GroupedList(feature_labels[:])

        # removing nans if any
        if self.feature.has_nan:
            # removing nans for combination of non-nans
            if self.feature.dropna:
                raw_labels.remove(self.feature.nan)

            # removing nans from crosstabs
            self.samples.dropna(self.feature.nan)

        # historizing raw combination (also for single-modality bail-outs, so the
        # dropped feature keeps a legible history)
        self._historize_raw_combination()

        # checking for non-nan values
        if self.samples.train.shape[0] > 1:
            # all possible consecutive combinations
            combinations = consecutive_combinations(raw_labels, self.max_n_mod)

            # getting most associated combination
            return self._get_best_association(combinations)

        return None

    def _get_best_combination_with_nan(self, best_combination: dict | None) -> dict | None:
        """Computes associations of the tab for each combination with nans"""

        # grouping NaNs if requested to drop them (dropna=True). Runs even when the
        # non-nan search failed (best_combination is None): the NaN placements —
        # including the all-values-vs-NaN partition — may still yield a viable
        # combination (e.g. a feature whose only signal is missing vs present).
        if self.dropna and self.feature.has_nan:
            # verbose if requested
            if self.verbose:
                print(f"[{self.__name__}] Grouping NaNs")

            # non-nan search failed -> xaggs are still nan-filtered (no combination
            # was applied); restore the nan row for the nan fan-out
            if best_combination is None:
                self.samples.restore_raw()

            # adding combinations with NaNs
            combinations = nan_combinations(self.feature, self.max_n_mod)

            # getting most associated combination
            best_combination = self._get_best_association(combinations)

        # dropna=False: NaN can never be merged into another group (it must stay
        # untouched in the output, see Features.unfillna, which reverts a group's
        # label back to raw nan only when that group contains nothing but nan rows).
        # So the only candidate that's ever safe to test here is "all non-nan values
        # merged together, NaN on its own" — tried only when the non-nan search found
        # nothing on its own, so a feature whose only signal is missing-vs-present is
        # still kept (with nan left raw) instead of dropped untested.
        elif not self.dropna and self.feature.has_nan and best_combination is None:
            if self.verbose:
                print(f"[{self.__name__}] Testing all-values-vs-NaN (dropna=False)")

            self.samples.restore_raw()

            # feature.labels excludes nan while feature.dropna is False (the dropna
            # setter removes it, see BaseFeature.dropna) — it's already the raw
            # non-nan label list, no removal needed.
            feature_labels = self.feature.labels
            if feature_labels is None:
                raise RuntimeError(f"[{self.__name__}] feature labels are not populated")
            raw_labels = list(feature_labels)

            best_combination = self._get_best_association([[raw_labels, [self.feature.nan]]])

        return best_combination

    def get_best_combination(
        self,
        feature: BaseFeature,
        xagg: pd.Series | pd.DataFrame | None,
        xagg_dev: pd.Series | pd.DataFrame | None = None,
        *,
        max_n_mod: int,
        min_freq: float,
        dropna: bool,
        min_freq_alpha: float = 0.05,
        folds_xagg: list[pd.Series | pd.DataFrame | None] | None = None,
        rescue: bool = False,
        dp_escalate: bool = True,
        signal_alpha: float | None = None,
    ) -> dict | None:
        """Computes the best combination of modalities for the feature.

        Parameters
        ----------
        feature : BaseFeature
            Feature being carved.
        xagg : pd.Series | pd.DataFrame | None
            Train-sample aggregation (per-modality y-lists for continuous,
            crosstab for binary).
        xagg_dev : pd.Series | pd.DataFrame | None, optional
            Dev-sample aggregation, used for the robustness veto.
        max_n_mod : int
            Maximum number of modalities allowed in the returned combination.
        min_freq : float
            Minimum per-modality frequency, tested via a Wilson upper bound at
            significance ``min_freq_alpha`` (see :ref:`MinFreqViability`).
        dropna : bool
            Whether to group NaN as another modality (fans out NaN placements
            after the non-NaN DP, see :ref:`DPTopK`).
        min_freq_alpha : float, default ``0.05``
            Two-sided significance level of the Wilson score interval. Smaller
            → wider CI → fewer rejections. ``alpha=1`` recovers the legacy
            strict-threshold behaviour.
        folds_xagg : list of (pd.Series | pd.DataFrame), optional
            Cross-validation fold aggregations. Each is an additional robustness
            view: the returned combination must stay viable on ``xagg_dev`` *and*
            every fold. Ranks are still determined on ``xagg`` (full train) only.
        rescue : bool, default ``False``
            When the normal search finds nothing viable and a validation view
            exists (dev and/or CV folds), rerun the search with the
            ``min_freq`` veto waived; distinct-rates and train/dev ordering
            vetoes stay enforced on every validation view.
        dp_escalate : bool, default ``True``
            Controls the DP fallback when no robust combination is found in the
            initial ``dp_top_k_initial`` candidates: ``True`` grows the
            tested-combination budget (×4 per round) and retries until a robust
            combination is found or the DP is exhausted; ``False`` stops at the
            initial batch and emits a warning on that first fail.
        signal_alpha : float, optional
            Level of the test run before the search (see :ref:`SignalTest`): the
            feature is rejected without searching when its best possible grouping
            does no better than on shuffled targets. ``None`` (default) skips it.
        """

        self.max_n_mod = max_n_mod
        self.min_freq: float | None = min_freq
        self.dropna = dropna
        self.min_freq_alpha = min_freq_alpha
        self.dp_escalate = dp_escalate

        # setting dropna to user-requested value
        self.feature = feature
        self.feature.dropna = self.dropna

        # setting samples
        self.samples.set(train=xagg, dev=xagg_dev, folds=folds_xagg)

        # no signal at all -> any grouping passing the vetoes would do so by luck
        if signal_alpha is not None and not self._has_signal(signal_alpha):
            return None

        # getting best combination without NaNs
        best_combination = self._get_best_combination_non_nan()

        # grouping NaNs if requested to drop them (dropna=True)
        best_combination = self._get_best_combination_with_nan(best_combination)

        # last-chance rescue: nothing viable at min_freq -> rerun the search with the
        # min_freq veto waived (min_freq=None). Distinct-rates and train/dev ordering
        # vetoes stay enforced; requires at least one validation view (dev or folds),
        # otherwise train alone would accept any distinct-rate split.
        if best_combination is None and rescue and (self.samples.dev.has_xagg or self.samples.folds):
            self.min_freq = None
            self._rescue_mode = True
            try:
                self.samples.restore_raw()
                best_combination = self._get_best_combination_non_nan()
                best_combination = self._get_best_combination_with_nan(best_combination)
            finally:
                self._rescue_mode = False

        return best_combination

    def _has_signal(self, signal_alpha: float) -> bool:
        """Tests the feature's association with the target, historizing a rejection."""
        train, dev = self._target_level_counts()
        labels = list(train.index)
        nan_row = labels.index(self.feature.nan) if self.feature.nan in labels else None
        p_value = signal_p_value(
            train.to_numpy(dtype=float),
            None if dev is None else dev.to_numpy(dtype=float),
            max_n_mod=self.max_n_mod,
            alpha=signal_alpha,
            nan_row=nan_row,
            ordered_target=self.is_y_continuous or self.is_y_ordinal,
            # their modalities were sorted by target rate, which is part of the search
            sort_modalities=self.feature.is_categorical or self.feature.is_nested,
        )
        if p_value <= signal_alpha:
            return True

        self.target_rate.fit_reference(self.samples.train.xagg)  # type: ignore
        self._historize_raw_combination()
        message = f"{Messages.NO_SIGNAL.value.format(signal_alpha=signal_alpha)} (p={p_value:.2f})"
        self.feature.historize(
            {
                "info": "Not viable",
                "combination": {modality: modality for modality in labels},
                Keys.VIABLE.value: False,
                "train": {Keys.VIABLE.value: False, Keys.INFO.value: message},
                "dev": {Keys.VIABLE.value: None},
                "n_mod": len(labels),
                "dropna": nan_row is not None,
            }
        )
        return False

    def _target_level_counts(self) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Raw train and dev crosstabs (modality x target level), aligned on train's."""
        train = self.samples.train.xagg
        if not self.samples.dev.has_xagg:
            return train, None  # type: ignore
        return train, self.samples.dev.xagg.reindex(index=train.index, columns=train.columns, fill_value=0)  # type: ignore

    def _test_viability_train(self, combination: dict) -> dict:
        """Testing the viability of the combination on xagg_train.

        When the combination comes from the streaming pipeline the heavy
        grouped xagg was dropped after scoring, so we rebuild it lazily here
        — once, and only for combinations actually selected for viability
        checks (typically the top handful). The rebuilt xagg is cached on the
        combination dict so subsequent dev/apply steps reuse it.
        """
        xagg = combination.get("xagg")
        if xagg is None:
            xagg = self._grouper(self.samples.train, combination["index_to_groupby"])
            combination["xagg"] = xagg

        # computing target rate and frequency per value
        train_rates = self.target_rate.compute(xagg)

        # viability on train sample:
        result = test_viability(train_rates, self.min_freq, self.target_rate.__name__, self.min_freq_alpha)

        return result

    def _test_viability_dev(self, test_results: dict, combination: dict) -> dict:
        """testing the viability of the combination on xagg_dev"""

        # case 0: not viable on train or no test sample -> not testing for robustness
        if not test_results[Keys.VIABLE.value] or not self.samples.dev.has_xagg:
            return {**test_results, "dev": {Keys.VIABLE.value: None}}

        # case 1: test sample provided and viable on train -> testing robustness
        # getting train target rates
        train_target_rate = test_results["train_rates"][self.target_rate.__name__]

        # grouping the dev sample per modality
        grouped_xagg_dev = self._grouper(self.samples.dev, combination["index_to_groupby"])

        # computing target rate and frequency per modality
        dev_rates = self.target_rate.compute(grouped_xagg_dev)

        # viability on dev sample:
        dev_results = test_viability(
            dev_rates, self.min_freq, self.target_rate.__name__, self.min_freq_alpha, train_target_rate
        )
        test_results = {**test_results, **dev_results}

        # checking for viability on both samples
        test_results[Keys.VIABLE.value] = is_viable(test_results)

        return test_results

    def _test_robustness(self, test_results: dict, combination: dict) -> dict:
        """Tests robustness on the dev sample and every cross-validation fold.

        The explicit dev view is tested through :meth:`_test_viability_dev`
        (subclasses may fast-path it). Each fold is then tested by temporarily
        binding it as ``samples.dev`` and reusing the same machinery — a
        combination is robust only if it stays viable on dev *and* all folds
        (short-circuits on the first failure). Ranks are unaffected: this only
        vetoes, it never reorders.
        """
        # explicit dev view (also the single-dev / no-CV path)
        test_results = self._test_viability_dev(test_results, combination)

        # additional CV folds — all must pass
        folds = self.samples.folds
        if not folds or not test_results[Keys.VIABLE.value]:
            return test_results

        real_dev = self.samples.dev
        try:
            for idx, fold in enumerate(folds):
                self.samples.dev = fold
                test_results = self._test_viability_dev(test_results, combination)
                if not test_results[Keys.VIABLE.value]:
                    # tag which fold failed so history/drop reasons stay legible
                    dev_block = test_results.get("dev")
                    if isinstance(dev_block, dict) and dev_block.get(Keys.INFO.value):
                        dev_block[Keys.INFO.value] = f"[fold {idx + 1}/{len(folds)}] {dev_block[Keys.INFO.value]}"
                    break
        finally:
            self.samples.dev = real_dev

        return test_results

    def _get_viable_combination(self, associations: list[dict]) -> dict | None:
        """Tests the viability of all possible combinations onto xagg_dev"""

        # testing viability of all combinations
        viable_combination = None
        for _n_combination, combination in tqdm(
            enumerate(associations),
            total=len(associations),
            desc="Testing robustness    ",
            disable=not self.verbose,
        ):
            # testing combination viability on train sample
            test_results = self._test_viability_train(combination)

            # testing combination robustness on dev sample + CV folds
            test_results = self._test_robustness(test_results, combination)

            # historizing combinations and tests
            self._historize_combination(combination, test_results)

            # best combination found: breaking the loop on combinations
            if test_results[Keys.VIABLE.value]:
                viable_combination = combination
                break

        if self.verbose:  # verbose if requested
            print("\n")

        return viable_combination

    def _escalation_allowed(self) -> bool:
        """Whether the DP fallback may grow ``top_k``. When disabled, warn once
        (first fail) that the search stopped at the initial ``dp_top_k_initial``."""
        if self.dp_escalate:
            return True
        warn(
            f"[{self.__name__}] no robust combination found in the top "
            f"{self.dp_top_k_initial} candidates for {self.feature}; escalation "
            f"disabled (dp_escalate=False in the config)",
            UserWarning,
            stacklevel=2,
        )
        return False

    def _search_escalating(self, run_dp: Callable[[int], Iterator[Partition] | list[dict]]) -> dict | None:
        """DP → viability walk with ×4 ``top_k`` escalation (non-NaN path).

        ``run_dp(top_k)`` yields the top-K scored partitions (metric-desc), found as
        they are asked for. They are walked for the first robust candidate; if none is
        found and the DP was not exhausted (``top_k`` partitions walked) and escalation
        is allowed, ``top_k`` grows ×4 and the DP re-runs — walking only the
        newly-appeared entries. Returns the viable combination or ``None`` (DP
        exhausted, or escalation disabled on the first fail).
        Shared by the binary/continuous/ordinal/multiclass non-NaN DPs.
        """
        top_k = self.dp_top_k_initial
        walked = 0
        while True:
            found = run_dp(top_k)
            if isinstance(found, list):  # searches that do not find partitions one at a time yet
                viable, walked = self._walk_for_viable(found, start=walked)  # type: ignore
            else:
                viable, n_new = self._walk_partitions(itertools.islice(found, walked, None))
                walked += n_new
            if viable is not None:
                return viable
            if walked < top_k:
                return None  # DP exhausted every consecutive partition; no viable exists
            if not self._escalation_allowed():
                return None
            top_k *= 4

    def _search_nan_fanout(
        self,
        run_dp: Callable[[int], Iterator[Partition]],
        labels: list,
        score_groups: Callable[[np.ndarray], list[dict]],
        table: np.ndarray,
    ) -> dict | None:
        """Best viable placement of the missing values around the top-K partitions.

        ``run_dp(top_k)`` yields the scored partitions of the non-missing ``labels``,
        ``table`` holds the statistics of each label, then of missing values, and
        ``score_groups`` computes the metrics of partitions from their summed statistics
        (one row per group, partitions first). Combinations carried over from a smaller
        ``top_k`` are not re-tested. ``top_k`` grows ×4 until a robust variant is found,
        the DP is exhausted, or escalation is disabled.
        """
        if self.sort_by is None:
            raise RuntimeError(f"[{self.__name__}] sort_by is not populated")
        sample = GroupedSample(table, True, None)  # type: ignore
        sort_by, nan = self.sort_by, self.feature.nan
        historized: set[tuple] = set()
        top_k = self.dp_top_k_initial
        while True:
            base_partitions = list(run_dp(top_k))
            variants = nan_fanout(base_partitions, labels, nan, self.max_n_mod)
            for positions, bounds, nan_groups in by_shape(variants):
                metrics = score_groups(sample.sums(bounds, nan_groups))
                for position, values in zip(positions.tolist(), metrics):
                    variants[position] = variants[position]._replace(metrics=values)
            variants.sort(key=lambda variant: sort_key(variant.metrics[sort_by]), reverse=True)
            variants.sort(key=lambda variant: self._rank_key(variant.metrics[sort_by]), reverse=True)
            viable, _ = self._walk_partitions(not_seen(variants, historized))
            if viable is not None or len(base_partitions) < top_k or not self._escalation_allowed():
                return viable
            top_k *= 4

    def _search_escalating_nan(self, run_round: Callable[[int], tuple[list[dict], int]]) -> dict | None:
        """NaN fan-out search with ×4 ``top_k`` escalation.

        ``run_round(top_k)`` returns ``(scored_variants, n_base_partitions)`` —
        the fanned-out+scored NaN variants and the number of base (non-NaN) DP
        partitions (drives the exhaustion check). Variants are walked with a
        shared ``historized`` dedup set so combinations carried over from a
        smaller ``top_k`` are not re-tested. Grows ×4 until a robust variant is
        found, the DP is exhausted (``n_base < top_k``), or escalation is
        disabled. Shared by the binary/continuous NaN DPs.
        """
        historized: set[tuple] = set()
        top_k = self.dp_top_k_initial
        while True:
            scored, n_base = run_round(top_k)
            viable = self._walk_nan_variants(scored, historized)
            if viable is not None:
                return viable
            if n_base < top_k:
                return None  # DP exhausted every consecutive partition
            if not self._escalation_allowed():
                return None
            top_k *= 4

    def _rebuild_winner_xagg(self, viable: dict | None) -> None:
        """Rebuild the grouped train xagg for the selected winner in place.

        The streaming DP path drops the heavy grouped xagg after scoring and
        only rebuilds it for combinations actually tested; the winner may still
        be missing it. No-op when ``viable`` is ``None`` or already carries an
        xagg.
        """
        if viable is not None and viable.get("xagg") is None:
            index_to_groupby = viable.get("index_to_groupby") or combination_formatter(viable["combination"])
            viable["xagg"] = self._grouper(self.samples.train, index_to_groupby)

    def _walk_partitions(self, partitions: Iterator[Partition]) -> tuple[dict | None, int]:
        """Walks ``partitions`` for the first viable one: ``(viable, number of partitions walked)``.

        They are tested in batches, larger and larger as the search goes on. The first one
        that passes goes through :meth:`_test_viability_train` and :meth:`_test_robustness`
        as well, which have the last word.
        """
        walked, size = 0, 16
        tester = None
        while batch := list(itertools.islice(partitions, size)):
            if not walked:
                tester = self._batch_tester(batch[0].labels, batch[0].nan)
            # without a batch version of the tests, every partition is tested below
            outcomes = Outcomes.to_test(len(batch)) if tester is None else tester(batch)
            start = 0
            while start < len(batch):
                stop = start + int(np.argmax(np.append(outcomes.viable[start:], True)))
                if stop > start:
                    self.feature.historize_many(
                        RejectedPartitions(
                            batch[start:stop],
                            outcomes,
                            start,
                            self.min_freq,
                            len(self.samples.folds),
                            self.feature.nan,
                        )
                    )
                if stop < len(batch):
                    combination = batch[stop].to_dict()
                    test_results = self._test_robustness(self._test_viability_train(combination), combination)
                    self._historize_combination(combination, test_results)
                    if test_results[Keys.VIABLE.value]:
                        return combination, walked + stop + 1
                start = stop + 1
            walked += len(batch)
            size = min(4 * size, 1024)
        return None, walked

    def _batch_tester(self, labels: list, nan: Hashable | None) -> BatchTester | None:
        """Batch version of the viability tests, or ``None`` when partitions have to be tested one by one.

        That is the case for target rates defined outside of the library, that may not be
        computed row by row, and when the samples do not hold exactly the modalities searched.
        """
        if type(self.target_rate) not in getattr(self, "_target_rate_classes", []):
            return None
        rows = labels if nan is None else [*labels, nan]
        samples = [self.samples.train, *(view for view in self.samples._validation_samples() if view.has_xagg)]
        found = [self._grouped_sample(sample, rows, nan is not None) for sample in samples]
        grouped = [sample for sample in found if sample is not None]
        if len(grouped) < len(samples):
            return None
        train, *views = grouped
        dev = views.pop(0) if self.samples.dev.has_xagg else None
        return BatchTester(train, dev, views, self.min_freq, self.min_freq_alpha)

    def _grouped_sample(self, sample: AggregatedSample, rows: list, has_nan_row: bool) -> GroupedSample | None:
        """Rates of the groups of ``sample``, here a crosstab, or ``None`` if it does not hold exactly ``rows``."""
        if list(sample.index) != rows:
            return None
        columns = sample.columns

        def rates_and_counts(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            xagg = pd.DataFrame(sums, columns=columns)
            return self.target_rate._compute(xagg).to_numpy(dtype=float), sums.sum(axis=1)  # type: ignore

        return GroupedSample(sample.values, has_nan_row, rates_and_counts)

    def _walk_for_viable(self, associations: list[dict], start: int) -> tuple[dict | None, int]:
        """Walk ``associations[start:]`` for the first viable combination.

        Inlined version of :meth:`_get_viable_combination` that supports
        resuming from a checkpoint (``start``) — used by the progressive
        top-K loop in the subclasses' ``_get_best_combination_non_nan``.
        ``_test_viability_train`` lazily rebuilds the heavy xagg via
        ``_grouper`` on first access, so DP entries (which don't carry
        ``xagg``) work transparently.

        Returns
        -------
        (viable, walked) : tuple
            ``viable`` is the first viable combination found, or ``None``.
            ``walked`` is the next index to resume from on a follow-up call;
            equals ``len(associations)`` when no viable was found in this slice.
        """
        i = start
        while i < len(associations):
            combination = associations[i]
            test_results = self._test_viability_train(combination)
            test_results = self._test_robustness(test_results, combination)
            self._historize_combination(combination, test_results)
            if test_results[Keys.VIABLE.value]:
                return combination, i + 1
            i += 1
        return None, i

    def _walk_nan_variants(self, scored: list[dict], historized: set[tuple]) -> dict | None:
        """Walk NaN-fanout variants in metric-desc order, dedup'd by partition.

        Used by the subclasses' ``_get_best_combination_with_nan`` after
        DP top-K base partitions have been fanned out across NaN placements
        and scored. ``historized`` is updated in place: variants already
        tested in a previous progressive-top-K iteration are skipped (not
        re-tested, not re-historized).
        """
        for combination in scored:
            key = _variant_key(combination["combination"])
            if key in historized:
                continue
            historized.add(key)
            test_results = self._test_viability_train(combination)
            test_results = self._test_robustness(test_results, combination)
            self._historize_combination(combination, test_results)
            if test_results[Keys.VIABLE.value]:
                return combination
        return None

    @abstractmethod
    def _grouper(self, xagg: AggregatedSample, groupby: dict[str, str]) -> XAgg:
        """Helper to group XAGG's values by groupby (carver specific)"""

    @abstractmethod
    def _association_measure(
        self,
        xagg: AggregatedSample | pd.Series | pd.DataFrame,
        n_obs: int | None = None,
        tol: float = 1e-10,
    ) -> dict[str, float | None]:
        """Helper to measure association between X and y (carver specific).

        Return value type is widened to ``float | None`` so the continuous
        Kruskal–Wallis path (which returns ``None`` when scipy raises) can
        share the base signature with the binary chi² path.
        """

    def _historize_combination(self, combination: dict, test_results: dict) -> None:
        """historizes the test results of the combination"""

        # keeping only relevant information
        test_results.update(clean_combination(combination, self.feature))

        # checking for viability
        if test_results[Keys.VIABLE.value]:
            # setting feature's statistics (selected combination)
            # self.feature.statistics = test_results.pop("train_rates")
            self.feature.statistics = test_results.pop("train_rates")

            # adding info
            info = f"Best for {self.sort_by} and max_n_mod={self.max_n_mod}"

            # adding dropna info if its the case
            if test_results.get("dropna"):
                info += " (dropna=True)"

            # tagging combinations found only after waiving the min_freq veto
            if self._rescue_mode:
                info += " (rescue: min_freq waived)"

        # not viable on train or dev
        else:
            info = "Not viable"

            # removing train rates if still in there
            test_results.pop("train_rates", None)

        # saving info
        test_results.update({"info": info})

        # historizing test results
        self.feature.historize(test_results)

    def _historize_raw_combination(self):
        """historizes the raw combination"""

        # rescue rerun re-enters the search on the same samples; the raw
        # distribution was already historized by the first pass
        if self._rescue_mode:
            return

        # narrow Optional: this method is only called after samples.set() has populated raw
        raw = self.samples.train.raw
        if raw is None:
            raise RuntimeError(f"[{self.__name__}] samples.train.raw is not populated")

        # setting feature's statistics
        self.feature.statistics = self.target_rate.compute(raw)
        self.feature.rate_reference = self.target_rate.reference_to_json()

        # computing association of sample
        n_obs = None if self.is_y_continuous else sum(raw.apply(sum))
        raw_association = self._association_measure(raw, n_obs=n_obs)

        # computing number of modalities
        n_mod = raw.shape[0]

        # creating info message
        info = "Raw distribution"

        # adding info if n_mod > max_n_mod
        if n_mod > self.max_n_mod:
            info += f" (n_mod={n_mod}>max_n_mod={self.max_n_mod})"

        # historizing raw combination. viable=False: the raw (ungrouped) distribution
        # is not itself a candidate combination, it must never be selected as best.
        combination = {
            "info": info,
            **raw_association,
            "combination": {modality: modality for modality in raw.index},
            "viable": False,
        }

        # historizing within feature
        self.feature.historize({**combination, "n_mod": n_mod, "dropna": False})

    def to_json(self) -> dict:
        """Converts to JSON format.

        To be used with ``json.dump``.

        Returns
        -------
        dict
            JSON serialized object
        """
        level_values = getattr(self.target_rate, "level_values", None)
        return {
            "sort_by": self.sort_by,
            "target_rate": self.target_rate.__name__,
            # list of pairs: JSON would stringify int keys; levels may be numpy scalars
            "target_rate_params": (
                None
                if level_values is None
                else [
                    [level.item() if hasattr(level, "item") else level, float(value)]
                    for level, value in level_values.items()
                ]
            ),
            "verbose": self.verbose,
        }

    def save(self, file_name: str | Path) -> None:
        """Saves :class:`CombinationEvaluator` to .json file.

        Parameters
        ----------
        file_name : str or Path
            Path of the ``.json`` file to write.
        """
        file_name = Path(file_name)
        # checking for input
        if file_name.suffix == ".json":
            with file_name.open("w", encoding="utf-8") as json_file:
                json.dump(self.to_json(), json_file)
        # raising for non-json file name
        else:
            raise ValueError(f"[{self.__name__}] Provide a file_name that ends with .json.")

    @classmethod
    def load(cls, file: str | Path | dict) -> "CombinationEvaluator":
        """Allows one to load a :class:`CombinationEvaluator` saved as a .json file.

        Parameters
        ----------
        file : str, Path or dict
            Path of the ``.json`` file or its already-parsed content.

        Returns
        -------
        CombinationEvaluator
            A ready-to-use :class:`CombinationEvaluator`
        """
        # reading file
        if isinstance(file, (str, Path)):
            with Path(file).open(encoding="utf-8") as json_file:
                combinations_json = json.load(json_file)
        elif isinstance(file, dict):
            combinations_json = file
        else:
            raise ValueError(f"[{cls.__name__}] Provide a file_name or a dict.")

        # checking for sort_by
        if combinations_json.get("sort_by") is None:
            if cls.sort_by is not None:
                raise ValueError(f"[{cls.__name__}] sort_by has to be {cls.sort_by}")
        elif combinations_json.get("sort_by") != cls.sort_by:
            raise ValueError(f"[{cls.__name__}] sort_by has to be {cls.sort_by}")

        # resolve target_rate name → instance using the subclass registry
        target_rate_name = combinations_json.pop("target_rate", None)
        target_rate_params = combinations_json.pop("target_rate_params", None)
        target_rate = None
        registry = {tr().__name__: tr for tr in getattr(cls, "_target_rate_classes", [])}
        if target_rate_name in registry:
            if target_rate_params is not None:
                target_rate = registry[target_rate_name](level_values=dict(map(tuple, target_rate_params)))
            else:
                target_rate = registry[target_rate_name]()

        # strip non-constructor fields before passing remaining kwargs
        combinations_json.pop("sort_by", None)
        return cls(target_rate=target_rate, **combinations_json)


def filter_nan(xagg: pd.Series | pd.DataFrame | None, str_nan: str) -> pd.Series | pd.DataFrame | None:
    """Filters out nans from crosstab or y values"""

    # cehcking for values in crosstab
    filtered_xagg = None
    if xagg is not None:
        # filtering out nans if requested from train crosstab
        filtered_xagg = xagg.copy()
        if str_nan in xagg.index:
            filtered_xagg = xagg.drop(str_nan, axis=0)

    return filtered_xagg


def clean_combination(combination: dict, feature: BaseFeature, remove_train_rates: bool = False) -> dict:
    """Cleans a combination to remove unwanted keys"""

    # removing unwanted keys
    index_to_groupby = combination.pop("index_to_groupby")

    # checking if dropna was used
    dropna = feature.nan in index_to_groupby

    # computing number of modalities
    n_mod = len(combination["combination"])

    # listing unwanted keys
    unwanted_keys = ["xagg", "combination"]
    if not remove_train_rates:
        unwanted_keys.append("train_rates")

    # filtering unwanted keys
    filtered = {k: v for k, v in combination.items() if k not in unwanted_keys}

    return {**filtered, "n_mod": n_mod, "dropna": dropna, "combination": index_to_groupby}


def not_seen(partitions: Iterable[Partition], seen: set[tuple]) -> Iterator[Partition]:
    """Partitions that are not in ``seen`` yet, which is updated as they are read."""
    for partition in partitions:
        key = (partition.bounds, partition.nan_group)
        if key not in seen:
            seen.add(key)
            yield partition


def _variant_key(combination: list[list]) -> tuple:
    """Canonical hashable key identifying a (consecutive) combination.

    Used by :meth:`CombinationEvaluator._walk_nan_variants` to skip variants
    already tested in a previous progressive-top-K iteration. Order matters
    semantically (``consecutive_combinations`` always preserves raw_index
    order, and :func:`combination_formatter` picks ``group[0]`` as leader)
    so a positional tuple-of-tuples is the right shape.
    """
    return tuple(tuple(g) for g in combination)
