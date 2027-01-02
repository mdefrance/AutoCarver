"""Tool to build optimized buckets out of Quantitative and Qualitative features
for continuous regression tasks.
"""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from AutoCarver.carvers.utils.base_carver import BaseCarver, Samples, parallel_aggregate
from AutoCarver.combinations import BicContinuousCombinations, CombinationEvaluator
from AutoCarver.discretizers.utils.base_discretizer import ProcessingConfig
from AutoCarver.features import BaseFeature, Features
from AutoCarver.utils import extend_docstring


class ContinuousCarver(BaseCarver):
    """Automatic carving of continuous, discrete, categorical and ordinal
    features that maximizes association with a continuous target.

    For continuous targets, :ref:`BIC <BicCombinations>` is used as association measure to sort combinations.

    Examples
    --------
    `Continuous Regression Example <https://autocarver.readthedocs.io/en/stable/examples/Carvers/
    ContinuousRegression/continuous_regression_example.html>`_
    """

    __name__ = "ContinuousCarver"
    is_y_continuous = True
    _default_evaluator = BicContinuousCombinations
    _evaluator_trait = "is_y_continuous"
    _target_kind = "continuous targets"
    _evaluator_choices = "BicContinuousCombinations, KruskalCombinations"

    @extend_docstring(BaseCarver.__init__, exclude=["combination_evaluator"])
    def __init__(
        self,
        features: Features,
        min_freq: float = 0.02,
        max_n_mod: int = 5,
        *,
        combination_evaluator: CombinationEvaluator | None = None,
        config: ProcessingConfig | None = None,
    ) -> None:
        """
        Parameters
        ----------
        combination_evaluator : CombinationEvaluator, optional
            Pre-built evaluator instance measuring association between
            :class:`Features` and a continuous target. Defaults to
            :class:`BicContinuousCombinations`.

            :class:`KruskalCombinations` is also available: more modalities,
            see :ref:`KruskalCombinations`.
        """
        combination_evaluator = self._resolve_evaluator(combination_evaluator)

        super().__init__(
            features=features,
            min_freq=min_freq,
            max_n_mod=max_n_mod,
            combination_evaluator=combination_evaluator,
            config=config,
        )

    def _prepare_samples(self, samples: Samples) -> Samples:
        """Validates format and content of X and y."""
        if samples.train.y is None:
            raise ValueError(f"[{self.__name__}] y must be provided")
        y = samples.train.y
        if not is_numeric_dtype(y) and str in y.apply(type).unique():
            raise ValueError(f"[{self.__name__}] y must be a continuous Series (int or float, not object)")

        y_values = np.unique(samples.train.y)
        if len(y_values) <= 2:
            raise ValueError(f"[{self.__name__}] provided y is binary, consider using BinaryCarver instead.")

        return super()._prepare_samples(samples)

    def _aggregator(self, X: pd.DataFrame, y: pd.Series) -> dict[str, pd.Series | pd.DataFrame | None]:
        """Computes y values for modalities of specified features and ensures the ordering
        according to the known labels. Threaded across features when ``n_jobs > 1``."""
        return parallel_aggregate(get_target_values_by_modality, self.features, X, y, self.config["n_jobs"])


class _Values(list):
    """List of numbers that remembers its array: numpy reads it many times, slowly when it goes through the list."""

    def __init__(self, values: np.ndarray) -> None:
        super().__init__(values.tolist())
        # same type as an array made from the list; read-only, being shared
        self._array = values.astype(float if values.dtype.kind == "f" else np.int64)
        self._array.setflags(write=False)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        if len(self._array) != len(self):  # edited since
            return np.array(list(self), dtype=dtype)
        return np.array(self._array, dtype=dtype, copy=copy)

    def __reduce__(self) -> tuple:
        return list, (list(self),)


def get_target_values_by_modality(X: pd.DataFrame, y: pd.Series, feature: BaseFeature) -> pd.Series:
    """Computes y values for modalities of specified features and ensures the ordering
    according to the known labels"""

    # list of y values for each modality of X
    x = X[feature.version]
    if x.index.equals(y.index):
        modalities, labels = pd.factorize(x, sort=True)
        order = np.argsort(modalities, kind="stable")
        starts = np.searchsorted(modalities[order], np.arange(len(labels) + 1))
        values = y.to_numpy()[order]
        as_list = _Values if values.dtype.kind in "if" else np.ndarray.tolist
        lists = [as_list(values[start:end]) for start, end in zip(starts, starts[1:])]
        yval = pd.Series(lists, index=labels, name=y.name, dtype=object).rename_axis(x.name)
    else:
        yval = y.groupby(x).apply(lambda u: list(u))

    # reindexing to ensure the right order (labels may be None pre-fit; pandas
    # treats None as "no reindex" so the original ordering is kept)
    return yval.reindex(feature.labels, fill_value=[])  # type: ignore
