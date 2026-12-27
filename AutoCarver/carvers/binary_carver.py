"""Tool to build optimized buckets out of Quantitative and Qualitative features
for binary classification tasks.
"""

from warnings import warn

import numpy as np
import pandas as pd

from AutoCarver.carvers.utils.base_carver import BaseCarver, Samples, parallel_aggregate
from AutoCarver.combinations import BicCombinations, CombinationEvaluator, TschuprowtCombinations
from AutoCarver.combinations.binary.binary_target_rates import BinaryTargetRate
from AutoCarver.discretizers.utils.base_discretizer import ProcessingConfig
from AutoCarver.features import BaseFeature, Features
from AutoCarver.utils import extend_docstring

# below this many train observations of the rarest class, BIC keeps modalities whose rates do not hold
MIN_RARE_CASES = 300


class BinaryCarver(BaseCarver):
    """Automatic carving of continuous, discrete, categorical and ordinal
    features that maximizes association with a binary target.


    Examples
    --------
    `Binary Classification Example <https://autocarver.readthedocs.io/en/stable/examples/Carvers/
    BinaryClassification/binary_classification_example.html>`_
    """

    __name__ = "BinaryCarver"
    is_y_binary = True
    _default_evaluator = BicCombinations
    _evaluator_trait = "is_y_binary"
    _target_kind = "binary targets"
    _evaluator_choices = "BicCombinations, TschuprowtCombinations, CramervCombinations"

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
            :class:`Features` and a binary target. Defaults to
            :class:`BicCombinations`, replaced at fit time (with a warning) by
            :class:`TschuprowtCombinations` when the rarest class has fewer than
            300 observations in the train sample. An evaluator passed explicitly is
            never replaced.

            .. tip::
                * Use :ref:`BicCombinations` to keep as many modalities as the sample size supports.
                * Use :ref:`TschuprowtCombinations` for less, more robust, modalities.
                * Use :ref:`CramervCombinations` for more, less robust, modalities.
        """
        self._uses_default_evaluator = combination_evaluator is None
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
        y_values = np.unique(samples.train.y)
        if not ((0 in y_values) and (1 in y_values)) or len(y_values) != 2:
            raise ValueError(f"[{self.__name__}] y must be a binary Series of 0 and 1 (int or float, not object)")

        n_rare = int(samples.train.y.value_counts().min())
        if self._uses_default_evaluator and n_rare < MIN_RARE_CASES:
            warn(
                f"[{self.__name__}] only {n_rare} train observations in the rarest class (< {MIN_RARE_CASES}): "
                "using TschuprowtCombinations instead of BicCombinations. "
                "Pass combination_evaluator to choose explicitly.",
                UserWarning,
                stacklevel=3,
            )
            self.combination_evaluator = TschuprowtCombinations()
            self.combination_evaluator.verbose = self.config["verbose"]

        return super()._prepare_samples(samples)

    def _aggregator(self, X: pd.DataFrame, y: pd.Series) -> dict[str, pd.Series | pd.DataFrame | None]:
        """Computes crosstabs for specified features and ensures that the crosstab is ordered
        according to the known labels. Threaded across features when ``n_jobs > 1``."""
        return parallel_aggregate(get_crosstab, self.features, X, y, self.config["n_jobs"])

    def _fit_rate_reference(self, xagg: pd.Series | pd.DataFrame) -> None:
        """Fits the woe train class ratio from the raw train crosstab before the
        pre-combination "Raw distribution" print (mirrors
        :meth:`~AutoCarver.carvers.ordinal_carver.OrdinalCarver._fit_rate_reference`).

        ``get_best_combination`` refits it from the same crosstab, so carving never
        depends on this fit.
        """
        target_rate = self.combination_evaluator.target_rate
        if isinstance(target_rate, BinaryTargetRate) and isinstance(xagg, pd.DataFrame):
            target_rate.fit_reference(xagg)


def get_crosstab(X: pd.DataFrame, y: pd.Series, feature: BaseFeature) -> pd.DataFrame:
    """Computes crosstabs for specified features and ensures that the crosstab is ordered
    according to the known labels"""

    # computing crosstab between binary y and categorical X
    xtab = pd.crosstab(X[feature.version], y)

    # reindexing to ensure the right order
    return xtab.reindex(feature.labels, fill_value=0)
