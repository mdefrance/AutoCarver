"""Tools to build simple buckets out of Qualitative features
for a binary classification model.
"""

from typing import Self

import numpy as np
import pandas as pd

from AutoCarver.discretizers.utils.base_discretizer import BaseDiscretizer, ProcessingConfig, Sample
from AutoCarver.features import CategoricalFeature
from AutoCarver.stats.contingency import crosstab
from AutoCarver.stats.correspondence_analysis import ca_row_scores, fit_ca_axis
from AutoCarver.stats.frequency_ci import is_significantly_below
from AutoCarver.utils import extend_docstring


class CategoricalDiscretizer(BaseDiscretizer):
    """Automatic discretization of categorical features, building simple groups frequent enough.

    Groups a qualitative feature's values significantly less frequent than ``min_freq`` (Wilson
    test) into the feature's default modality (``feature.default``, ``__OTHER__``).

    NaNs are left untouched.

    Only use for qualitative non-ordinal features.
    """

    __name__ = "CategoricalDiscretizer"

    @extend_docstring(BaseDiscretizer.__init__, append=False, exclude=["features"])
    def __init__(
        self,
        categoricals: list[CategoricalFeature],
        min_freq: float,
        *,
        config: ProcessingConfig | None = None,
    ) -> None:
        """
        Parameters
        ----------
        categoricals : list[CategoricalFeature]
            Categorical features to process
        """
        super().__init__(categoricals, min_freq=min_freq, config=config)

    def _prepare_sample(self, sample: Sample) -> Sample:
        """Validates format and content of X and y.

        Parameters
        ----------
        X : pd.DataFrame
            Dataset used to discretize. Needs to have columns has specified in
            ``CategoricalDiscretizer.features``.

        y : pd.Series
            Binary target feature with wich the association is maximized.

        Returns
        -------
        DataFrame
            A formatted copy of X
        """
        return self._prepare_sample_and_fit(sample)

    @extend_docstring(BaseDiscretizer.fit)
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        # copying dataframe and checking data before bucketization
        sample = self._prepare_sample(Sample(X, y))

        self._log_if_verbose()  # verbose if requested

        # grouping modalities less frequent than min_freq into feature.default
        sample.X = self._group_rare_modalities(sample.X)

        # sorting features' values by target rate
        self._target_sort(**sample)

        # discretizing features based on each feature's values_order
        super().fit(**sample)

        return self

    def _group_feature_rare_modalities(
        self, feature: CategoricalFeature, X: pd.DataFrame, frequencies: pd.DataFrame
    ) -> pd.DataFrame:
        """Groups modalities significantly less frequent than ``min_freq`` into
        ``feature.default``.

        A modality is grouped when the Wilson upper bound of its observed
        proportion (at significance level ``config["min_freq_alpha"]``) is below
        ``min_freq`` — i.e. its frequency is significantly below the target.
        Callers that want a "tolerant" half-of-min_freq behaviour (e.g. the
        carvers) are responsible for halving ``min_freq`` before instantiating
        this class.
        """

        nobs = len(X)
        alpha = self.config["min_freq_alpha"]

        # checking for rare values (CI-based: significantly below min_freq)
        counts = frequencies[feature.version]
        is_rare = is_significantly_below(np.array(list(counts.values()), dtype=float), nobs, self.min_freq, alpha)
        values_to_group = [
            value
            for value, rare in zip(counts, is_rare)  # type: ignore
            if rare and value != feature.nan and pd.notna(value)
        ]

        # checking for completly missing values (no frequency observed in X)
        missing_values = [value for value in feature.values if value not in counts]
        if len(missing_values) > 0:
            raise ValueError(f"[{self.__name__}] Unexpected values {missing_values} for {feature}.")

        # grouping values to str_default if any
        if any(values_to_group):
            # adding default value to the order
            feature.has_default = True

            # grouping rare values in default value
            feature.group(values_to_group, feature.default, convert_labels=False)
            X.loc[X[feature.version].isin(values_to_group), feature.version] = feature.default

        return X

    def _group_rare_modalities(self, X: pd.DataFrame) -> pd.DataFrame:
        """Groups modalities less frequent than min_freq into feature.default"""

        # computing frequencies of each modality
        frequencies = X[self.features.versions].apply(series_value_counts, axis=0)

        # grouping rare modalities for each feature
        for feature in self.features:
            X = self._group_feature_rare_modalities(feature, X, frequencies)

        return X

    def _target_sort(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Sorts features' values by target rate.

        An unordered (multiclass) target has no numeric mean to sort by, so it is
        ordered instead by correspondence-analysis first-axis score (the
        chi²-optimal 1-D embedding) — see :func:`series_ca_order`. Binary
        (0/1) and ordinal (integer-level) targets keep the mean-target-rate order,
        over ``config["y_level_scores"]`` when a per-level scale was resolved (e.g.
        train ridits from :class:`~AutoCarver.carvers.ordinal_carver.OrdinalCarver`).
        """
        # scoring y levels when a scale was resolved (mapped y is numeric → mean branch)
        if self.config["y_level_scores"] is not None:
            y = map_y_level_scores(y, self.config["y_level_scores"], self.__name__)
        sorter = series_target_rate if pd.api.types.is_numeric_dtype(y) else series_ca_order

        # computing target rate (or CA score) per modality for ordering
        target_rates = X[self.features.versions].apply(sorter, y=y, axis=0)

        # sorting features' values based on target rates
        self.features.update(
            {feature: list(sorted_values) for feature, sorted_values in target_rates.items()},
            sorted_values=True,
        )


def map_y_level_scores(y: pd.Series, scores: dict, name: str) -> pd.Series:
    """Maps an integer-encoded ordinal target through per-level scores.

    Raises when the mapping introduces NaN for a non-NaN y value (a level missing
    from ``scores``) — guards standalone misuse; the carver resolving the scale
    guarantees coverage of every observed train level.
    """
    mapped = y.map(scores)
    unmapped = mapped.isna() & y.notna()
    if unmapped.any():
        missing = sorted(set(y[unmapped]))
        raise ValueError(f"[{name}] y levels {missing} are missing from config['y_level_scores']")
    return mapped


def series_target_rate(x: pd.Series, y: pd.Series, dropna: bool = True, ascending=True) -> dict:
    """Target y rate per modality of x into a dictionnary"""

    rates = y.groupby(x, dropna=dropna).mean().sort_index().sort_values(ascending=ascending, kind="stable")

    return rates.to_dict()


def series_ca_order(x: pd.Series, y: pd.Series) -> dict:
    """Orders a categorical feature's values by correspondence-analysis
    first-axis score against an unordered (multiclass) target — the
    chi²-optimal 1-D embedding, used in place of the target-rate mean (which
    a multiclass target has no numeric equivalent of)."""
    xtab = crosstab(x, y)
    axis = fit_ca_axis(xtab)
    scores = ca_row_scores(xtab, axis).sort_values(ascending=True)

    return scores.to_dict()


def series_value_counts(x: pd.Series, dropna: bool = False) -> dict:
    """Counts the modalities of a series into a ``{modality: count}`` dict.

    Returns integer counts (not proportions) so callers can feed them directly
    into Wilson-CI-based rare-modality tests.
    """

    values = x.value_counts(dropna=dropna, normalize=False)

    # pandas 3.0 returns float nan as key; normalize to None for consistency
    missing = values.index.isna()
    return {(None if is_missing else k): v for (k, v), is_missing in zip(values.to_dict().items(), missing)}
