import inspect
import json
from abc import ABC
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Self, TypedDict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from AutoCarver.features import BaseFeature, Features, NestedFeature
from AutoCarver.features.utils.base_feature import make_fillable
from AutoCarver.utils import extend_docstring, fill_config


class ProcessingConfig(TypedDict, total=False):
    """Behavioral configuration applied to a :class:`BaseDiscretizer`.

    A typed dictionary: pass a plain ``dict`` or call the class, both give the same
    value and every key is optional (unset keys take their default)::

        BinaryCarver(features, config={"n_jobs": 4, "min_freq_alpha": 0.01})
        BinaryCarver(features, config=ProcessingConfig(n_jobs=4, min_freq_alpha=0.01))

    Fitted objects store the resolved configuration, every key set, and read it
    as ``carver.config["n_jobs"]``. Unknown keys raise a ``TypeError``.

    Carries cross-cutting toggles that propagate unchanged to sub-discretizers.
    Pure domain values (``min_freq``, ``combinations`` …) remain explicit
    constructor arguments; ``min_freq_alpha`` lives here because it tunes
    *how* ``min_freq`` is tested, not the target itself.

    ``copy=True`` is the default so that BaseDiscretizer doesn't mutate caller
    DataFrames in place — set to ``False`` when nested inside a pipeline that
    already owns the dataframe.

    ``min_freq_alpha`` is the two-sided significance level of the Wilson
    interval used to decide whether a modality's observed frequency is
    significantly below ``min_freq``. Smaller values are more lenient
    (wider CI → fewer merges); ``0.05`` matches a 95% interval. Only the upper
    bound is read, so the test is one-sided at level ``min_freq_alpha / 2``
    (2.5% by default).

    ``n_jobs`` controls per-feature parallelism inside :class:`BaseCarver`:
    with ``n_jobs > 1`` and more than one feature, the per-feature combination
    search runs through ``multiprocessing.Pool.imap_unordered``. Worth it only
    on hundreds-to-thousands of features (pool startup + pickle overhead
    dominate below that).

    ``ordinal_encoding`` and ``dropna`` default to ``False`` in discretizers and to
    ``True`` in carvers (group ``nan``, ordinal-encode for downstream sklearn
    estimators). Leave them out to keep that default: a partial config (e.g.
    ``{"verbose": True}``) changes only the keys it holds.

    ``y_level_scores`` is a ``{target level: score}`` scale the qualitative
    pre-sort maps ``y`` through before computing per-modality target means
    (e.g. train ridits resolved by
    :class:`~AutoCarver.carvers.ordinal_carver.OrdinalCarver` from its
    ``target_scale``). ``None`` (default) sorts by the raw target mean.

    ``rescue_rare`` keeps features that fail the qualitative frequency check
    (a too-frequent mode — including NaN — or no frequent-enough modality)
    instead of raising, and lets carvers retry features whose combination
    search found nothing viable with the ``min_freq`` veto waived. Rescued
    combinations must still show distinct target rates and preserve train/dev
    rank ordering on ``X_dev`` and every CV fold — with no validation view the
    rescue is skipped. Off by default for discretizers, on by default for
    carvers.

    ``dp_escalate`` controls the DP combination-search fallback. When the search
    finds nothing robust in the initial ``dp_top_k_initial`` candidates,
    ``True`` grows the tested-combination budget (×4 per round) and retries
    until a robust combination is found or the DP is exhausted; ``False``
    (default) stops at the initial batch and warns on that first fail.

    ``signal_alpha`` is the level of the test carvers run on each feature before
    searching its groupings (see :ref:`SignalTest`): a feature whose best possible
    grouping does no better than on shuffled targets is dropped. ``0.05`` (default)
    keeps about 5% of pure-noise features before the other tests; raise it on small
    samples to keep weaker signals, set it to ``None`` to skip the test.
    """

    copy: bool
    ordinal_encoding: bool
    dropna: bool
    verbose: bool
    n_jobs: int
    min_freq_alpha: float
    y_level_scores: dict | None
    rescue_rare: bool
    dp_escalate: bool
    signal_alpha: float | None


_DEFAULT_CONFIG: ProcessingConfig = {
    "copy": True,
    "ordinal_encoding": False,
    "dropna": False,
    "verbose": False,
    "n_jobs": 1,
    "min_freq_alpha": 0.05,
    "y_level_scores": None,
    "rescue_rare": False,
    "dp_escalate": False,
    "signal_alpha": 0.05,
}


# Backward-compatible alias: this config was historically named ``DiscretizerConfig`` but is
# shared by discretizers, carvers and selectors — the neutral ``ProcessingConfig`` is preferred.
DiscretizerConfig = ProcessingConfig


class Sample:
    """Sample class to store X and y.

    The public ``X`` is typed as mandatory :class:`pd.DataFrame`. The constructor
    accepts ``None`` so that placeholders (default factories, optional dev samples)
    are expressible, but reading ``.X`` on an unset Sample raises. Use
    :attr:`has_X` to check presence without triggering.
    """

    def __init__(self, X: pd.DataFrame | None = None, y: pd.Series | None = None) -> None:
        self._X: pd.DataFrame | None = X
        self.y: pd.Series | None = y

    @property
    def X(self) -> pd.DataFrame:
        """Returns the stored DataFrame, or raises if not set."""
        if self._X is None:
            raise RuntimeError("[Sample] X is not set")
        return self._X

    @X.setter
    def X(self, value: pd.DataFrame) -> None:
        self._X = value

    @property
    def has_X(self) -> bool:
        """Whether X is set."""
        return self._X is not None

    def __getitem__(self, key):
        """Returns the DataFrame or the Series"""
        if key == "X":
            return self._X
        if key == "y":
            return self.y

        raise KeyError(key)

    def __iter__(self):
        """Returns an iterator over the DataFrame"""
        return iter(["X", "y"])

    def keys(self):
        """Returns the keys of the DataFrame"""
        return ["X", "y"]

    @property
    def shape(self):
        """Returns the shape of the DataFrame"""
        return self.X.shape

    @property
    def index(self):
        """Returns the index of the DataFrame"""
        return self.X.index

    @property
    def columns(self):
        """Returns the columns of the DataFrame"""
        return self.X.columns

    def __len__(self):
        return len(self.X)

    def fillna(self, features: Features) -> None:
        """fills up nans for features that have some"""
        self.X = features.fillna(self.X)

    def unfillna(self, features: Features) -> pd.DataFrame:
        """reinstating nans when not supposed to group them"""
        return features.unfillna(self.X)


class BaseDiscretizer(ABC, BaseEstimator, TransformerMixin):
    """Applies discretization using a dict of GroupedList to transform a DataFrame's columns.

    Examples
    --------
    See `Discretizers examples <https://autocarver.readthedocs.io/en/stable/index.html>`_
    """

    __name__ = "BaseDiscretizer"

    # values of the options left out of ``config``; BaseCarver overrides some
    _default_config: ProcessingConfig = _DEFAULT_CONFIG

    # arguments of the constructor, as given
    _init_params: dict[str, Any]

    def __new__(cls, *args, **kwargs) -> Self:
        """Keeps the arguments as given: :func:`sklearn.base.clone` needs them back untouched."""
        instance = super().__new__(cls)
        # partial: copy and pickle create the instance without arguments, then restore its state
        bound = inspect.signature(cls.__init__).bind_partial(instance, *args, **kwargs)
        bound.apply_defaults()
        instance._init_params = {name: value for name, value in bound.arguments.items() if name != "self"}
        return instance

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Arguments of the constructor, as given (``deep`` is unused: none of them is an estimator)."""
        _ = deep
        return dict(self._init_params)

    def set_params(self, **params) -> Self:
        """Changes some arguments of the constructor. The instance goes back to its unfitted state."""
        unknown = sorted(set(params) - set(self._init_params))
        if unknown:
            raise ValueError(f"[{self.__name__}] Invalid parameters {unknown}. Choose from: {list(self._init_params)}.")
        self._init_params.update(params)
        self.__init__(**self._init_params)
        return self

    def __init__(
        self,
        features: "Features | Iterable[BaseFeature]",
        min_freq: float | None = None,
        *,
        config: ProcessingConfig | None = None,
    ) -> None:
        """
        Parameters
        ----------

        features : Features or list
            Features to process, as :class:`Features` or as a list (e.g. ``features.categoricals``).

        min_freq : float
            Minimum frequency per modality. Tested via a Wilson upper bound at
            significance ``config["min_freq_alpha"]`` (see
            :ref:`MinFreqViability`).

            * Features need at least one modality with frequency significantly
              above :attr:`min_freq`.
            * For continuous features, drives the number of quantiles (roughly
              ``1 / min_freq``).
            * Modalities significantly below :attr:`min_freq` are merged with
              the closest one (ordinal) or with a default group (categorical).

            .. tip::
                Set between ``0.01`` (slower, less robust) and ``0.05`` (faster,
                more robust).

        config : ProcessingConfig, optional
            Behavioral toggles (``copy`` / ``ordinal_encoding`` / ``dropna`` /
            ``verbose`` / ``n_jobs`` / ``min_freq_alpha``). Defaults to a
            default-initialized :class:`ProcessingConfig` — see
            :ref:`ProcessingConfig` for each field.
        """
        # accept either a Features collection or an iterable of BaseFeature
        if isinstance(features, Features):
            self.features: Features = features
        else:
            self.features = Features.from_list(features)

        # whether the user set rescue_rare themselves (the default-on carver case must not warn)
        self._rescue_rare_is_explicit = config is not None and "rescue_rare" in config
        self.config: ProcessingConfig = fill_config(config, self._default_config)
        self._min_freq = min_freq

        # set by subclasses; serialized for round-trip but not used by BaseDiscretizer itself
        # lifecycle flag — set by fit(), or by load() after restoring state
        self.is_fitted: bool = False

    def __sklearn_is_fitted__(self) -> bool:
        """Hook used by :func:`sklearn.utils.validation.check_is_fitted`."""
        return self.is_fitted

    @property
    def min_freq(self) -> float:
        """Public ``min_freq`` typed as mandatory ``float``.

        ``__init__`` accepts ``None`` so plain :class:`BaseDiscretizer` can be
        constructed without it (e.g. for the base-transform path that only
        re-applies an already-fitted bucketization). Reading raises when unset.
        Use :attr:`has_min_freq` to check presence without triggering.
        """
        if self._min_freq is None:
            raise RuntimeError(f"[{self.__name__}] min_freq is not set")
        return self._min_freq

    @min_freq.setter
    def min_freq(self, value: float | None) -> None:
        self._min_freq = value

    @property
    def has_min_freq(self) -> bool:
        """Whether ``min_freq`` is set."""
        return self._min_freq is not None

    def __repr__(self, N_CHAR_MAX: int = 700) -> str:
        """Returns the string representation of the Discretizer"""
        str_features = str(self.features)
        if len(str_features) > N_CHAR_MAX:
            str_features = str_features[:N_CHAR_MAX] + "..."
        return f"{self.__name__}({str_features})"

    def _cast_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Casts the features of a DataFrame using feature versions to duplicate columns

        Parameters
        ----------
        X : pd.DataFrame
            Dataset used to discretize. Needs to have columns has specified in
            ``BaseDiscretizer.features``, by default None.

        Returns
        -------
        pd.DataFrame
            A formatted X
        """

        # duplicating columns that have several versions
        casted_columns = {
            feature.version: X[feature.name]
            for feature in self.features
            if feature.version != feature.name and feature.version not in X
        }

        # duplicating features with versions disctinct from names (= multiclass target)
        if len(casted_columns) > 0:  # checking for casted feature to not break inplace
            # converting to DataFrame to avoid PerformanceWarning
            casted_columns = pd.DataFrame(casted_columns)
            X = pd.concat([X, casted_columns], axis=1)

        return X

    def _prepare_y(self, y: pd.Series | None) -> None:
        """Validates input y"""

        if not isinstance(y, pd.Series):  # checking for y's type
            raise ValueError(f"[{self.__name__}] y must be a pandas.Series, passed {type(y)}")

        if y.isna().any():  # checking for nans in the target
            raise ValueError(f"[{self.__name__}] y should not contain numpy.nan")

    def _prepare_X(self, X: pd.DataFrame) -> pd.DataFrame:
        """Validates input X"""

        # checking for X's type
        if not isinstance(X, pd.DataFrame):
            raise ValueError(f"[{self.__name__}] X must be a pandas.DataFrame, passed {type(X)}")

        # copying X
        x_copy = X
        if self.config["copy"]:
            x_copy = X.copy()

        # checking for input columns by feature name
        missing_columns = [feature for feature in self.features if feature.name not in x_copy]
        if len(missing_columns) > 0:
            raise ValueError(
                f"[{self.__name__}] Requested discretization of {str(missing_columns)} but "
                "those columns are missing from provided X. Please check your inputs! "
            )

        # coercing pandas Categorical-dtype columns to object so that in-place
        # .replace can introduce grouped labels not in the original category set
        # (astype(object), not astype(str), to preserve NaN as np.nan)
        cat_qualitatives = [
            feature.name
            for feature in self.features.qualitatives
            if isinstance(x_copy[feature.name].dtype, pd.CategoricalDtype)
        ]
        if cat_qualitatives:
            x_copy[cat_qualitatives] = x_copy[cat_qualitatives].astype(object)

        # casting features for multiclass targets
        x_copy = self._cast_features(x_copy)

        # checking for input columns by feature version
        missing_columns = [feature for feature in self.features if feature.version not in x_copy]
        if len(missing_columns) > 0:
            raise ValueError(
                f"[{self.__name__}] Requested discretization of {str(missing_columns)} but "
                "those columns are missing from provided X. Please check your inputs! "
            )

        return x_copy

    def _prepare_sample(self, sample: Sample) -> Sample:
        """Validates format and content of X and y.

        Parameters
        ----------
        X : pd.DataFrame
            Dataset used to discretize. Needs to have columns has specified in
            ``BaseDiscretizer.features``, by default None.

        y : pd.Series
            Binary target feature, by default None.

        Returns
        -------
        DataFrame
            A formatted copy of X
        """

        # checking DataFrame of features
        if sample.has_X:
            sample.X = self._prepare_X(sample.X)

            # checking target Series
            if sample.y is not None:
                self._prepare_y(sample.y)

                # checking for matching indices
                if not len(sample.y.index) == len(sample.X.index) or not (sample.y.index == sample.X.index).all():
                    raise ValueError(f"[{self.__name__}] X and y must have the same indices.")

        return sample

    def _fit_sub_discretizer(self, discretizer_cls, features, X: pd.DataFrame, y: pd.Series, **kwargs) -> None:
        """Fits a sub-discretizer over a subset of features, sharing this config with copy=False.

        No-op when ``features`` is empty.
        """
        if len(features) == 0:
            return
        discretizer_cls(features, min_freq=self.min_freq, config={**self.config, "copy": False}, **kwargs).fit(X, y)

    def _prepare_sample_and_fit(self, sample: Sample) -> Sample:
        """``BaseDiscretizer._prepare_sample`` + fitting features against it + filling up their nans.

        Shared by :class:`~AutoCarver.discretizers.qualitatives.categorical_discretizer.CategoricalDiscretizer`
        and :class:`~AutoCarver.discretizers.qualitatives.ordinal_discretizer.OrdinalDiscretizer`,
        whose ``_prepare_sample`` overrides are otherwise identical. Uses the
        name-mangled ``__prepare_sample`` alias (not ``self._prepare_sample``) so this
        always runs the base validation, regardless of which subclass calls it.
        """
        sample = self.__prepare_sample(sample)

        # fitting features
        self.features.fit(**sample)

        # filling up nans for features that have some
        sample.X = self.features.fillna(sample.X)

        return sample

    # name-mangled alias used by transform() so subclass overrides of _prepare_sample
    # (which add fit-time-only checks) don't break the transform path
    __prepare_sample = _prepare_sample

    def fit(self, X: pd.DataFrame | None = None, y: pd.Series | None = None) -> Self:
        """Learns simple discretization of values of X according to values of y.

        Parameters
        ----------
        X : pd.DataFrame
            Training dataset, to determine features' optimal carving
            Needs to have columns has specified in ``features`` attribute.

        y : pd.Series
            Target with wich the association is maximized.
        """
        _, _ = X, y  # unused arguments

        # checking for previous fits of the discretizer that could cause unwanted errors
        if self.is_fitted:
            raise RuntimeError(
                f"[{self.__name__}] Already fitted. Fitting it anew could break it. Please initialize a new one."
            )

        # checking that all features were fitted
        missing_features = [feature.version for feature in self.features if not feature.is_fitted]
        if len(missing_features) != 0:
            raise RuntimeError(f"[{self.__name__}] Features not fitted: {str(missing_features)}.")

        # setting features in ordinal encoding mode
        self.features.ordinal_encoding = bool(self.config["ordinal_encoding"])

        # setting fitted as True to raise alerts
        self.is_fitted = True

        return self

    def transform(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        """Applies discretization to a DataFrame's columns.

        Parameters
        ----------
        X : pd.DataFrame
            Dataset to be carved.
            Needs to have columns from provided :class:`Features`.
        y : pd.Series, optional
            Target, by default ``None``

        Returns
        -------
        DataFrame
            Discretized X.
        """
        # checking that it was fitted
        check_is_fitted(self)

        # copying dataframes and casting for multiclass
        sample = self.__prepare_sample(Sample(X, y))

        # converting datetime features to numeric timedeltas before any nan-filling
        sample.X = cast_datetime_features(self.features, sample.X)

        # resolving finest modalities of nested features seen only at transform: roll them up to a
        # known parent bucket (parent-aware) or to the default modality, so they don't trip
        # check_values below (see remap_nested_unseen)
        if any(_has_unseen(feature, sample.X[feature.version]) for feature in self.features.nested):
            sample.fillna(self.features)
            sample.X = remap_nested_unseen(self.features.nested, sample.X)

        # filling up nans of quantitative features, but for plain numbers: their nans are found as such,
        # and a str placeholder would turn the whole column into python objects
        for feature in self.features.quantitatives:
            if feature.has_nan and feature.dropna and not _is_plain_number(sample.X[feature.version]):
                sample.X[feature.version] = make_fillable(sample.X[feature.version]).fillna(feature.nan)

        # qualitative columns are read once: everything below works on their distinct values
        distinct = {
            feature.version: _distinct(feature, sample.X[feature.version]) for feature in self.features.qualitatives
        }

        # checking that all unique values in X are in features
        self.features.check_values(
            {feature.version: sample.X[feature.version] for feature in self.features.quantitatives}
            | {version: values for version, (_, values) in distinct.items()}
        )

        # transforming quantitative features
        if len(self.features.quantitatives) > 0:
            sample = self._transform_quantitative(sample)

        # transforming qualitative features
        if len(self.features.qualitatives) > 0:
            sample = self._transform_qualitative(sample, distinct)

        # reinstating nans when they got a label but are not supposed to be grouped
        if any(f.has_nan and not f.dropna and f.nan in f.label_per_value for f in self.features):
            return sample.unfillna(self.features)
        return sample.X

    def _transform_quantitative(self, sample: Sample) -> Sample:
        """Applies discretization to a DataFrame's Quantitative columns."""
        quantitatives = self.features.quantitatives

        # the per-feature transform is vectorized numpy whose C internals release the GIL, so threads
        # overlap the columns with zero pickling — unlike a process pool, whose per-column
        # ship-and-return costs more than the compute (measured). ``n_jobs`` gates the width and stays
        # 1 inside the carver's discretize workers.
        def _one(feature: BaseFeature) -> tuple[str, np.ndarray | pd.api.extensions.ExtensionArray]:
            return transform_quantitative_feature(feature, sample.X[feature.version], len(sample))

        if self.config["n_jobs"] > 1 and len(quantitatives) > 1:
            with ThreadPoolExecutor(max_workers=self.config["n_jobs"]) as executor:
                transformed = list(executor.map(_one, quantitatives))
        else:
            transformed = [_one(feature) for feature in quantitatives]

        for version, column in transformed:
            sample.X[version] = column

        return sample

    def _transform_qualitative(
        self, sample: Sample, distinct: dict[str, tuple[np.ndarray, pd.Series]] | None = None
    ) -> Sample:
        """Applies discretization to a DataFrame's Qualitative columns, whose :func:`_distinct` values may be given."""
        for feature in self.features.qualitatives:
            given = sample.X[feature.version]
            codes, values = _distinct(feature, given) if distinct is None else distinct[feature.version]
            labels = _label_distinct(feature, values)
            column = labels.array.take(codes)
            # nans that are kept stay as given (e.g. ``None``): distinct values only hold ``numpy.nan``
            if labels.dtype == object and values.isna().any():
                column = pd.Series(column).where(values.notna().to_numpy()[codes], given.array).array
            sample.X[feature.version] = column

        return sample

    def _log_if_verbose(self, prefix: str = " -") -> None:
        """prints logs if requested"""
        if self.config["verbose"]:
            print(f"{prefix} [{self.__name__}] Fit {str(self.features)}")

    def to_json(self, light_mode: bool = False) -> dict:
        """Converts to JSON format.

        To be used with ``json.dump``.

        Parameters
        ----------
        light_mode: bool, optional
            Whether or not to save features' history and statistics, by default False

        Returns
        -------
        str
            JSON serialized object
        """
        content = {
            "features": self.features.to_json(light_mode),
            "min_freq": self._min_freq,
            "is_fitted": self.is_fitted,
            "config": {
                "dropna": self.config["dropna"],
                "n_jobs": self.config["n_jobs"],
                "verbose": self.config["verbose"],
                "ordinal_encoding": self.config["ordinal_encoding"],
                "copy": self.config["copy"],
                "min_freq_alpha": self.config["min_freq_alpha"],
                "rescue_rare": self.config["rescue_rare"],
                "dp_escalate": self.config["dp_escalate"],
                "signal_alpha": self.config["signal_alpha"],
                # list of pairs: JSON would stringify int keys; levels may be numpy scalars
                "y_level_scores": (
                    None
                    if self.config["y_level_scores"] is None
                    else [
                        [level.item() if hasattr(level, "item") else level, float(score)]
                        for level, score in self.config["y_level_scores"].items()
                    ]
                ),
            },
        }

        return content

    def save(self, file_name: str | Path, light_mode: bool = False) -> None:
        """Saves pipeline to .json file.

        Parameters
        ----------
        file_name : str or Path
            Path of the ``.json`` file to write.
        light_mode: bool, optional
            Whether or not to save features' history and statistics, by default False

        Returns
        -------
        str
            JSON serialized object
        """
        file_name = Path(file_name)
        # checking for input
        if file_name.suffix == ".json":
            with file_name.open("w", encoding="utf-8") as json_file:
                json.dump(self.to_json(light_mode), json_file)
        # raising for non-json file name
        else:
            raise ValueError(f"[{self.__name__}] Provide a file_name that ends with .json.")

    @classmethod
    def load(cls, file_name: str | Path) -> "BaseDiscretizer":
        """Allows one to load an Discretizer saved as a .json file.

        The Discretizer has to be saved with ``Discretizer.save()``, otherwise there
        can be no guarantee for it to be restored.

        Parameters
        ----------
        file_name : str or Path
            Path of the saved Discretizer's ``.json`` file.

        Returns
        -------
        BaseDiscretizer
            A fitted Discretizer.
        """
        file_name = Path(file_name)
        # reading file
        with file_name.open(encoding="utf-8") as json_file:
            data = json.load(json_file)
        return cls._from_json(data)

    @classmethod
    def _from_json(cls, data: dict) -> "BaseDiscretizer":
        """Builds an instance from the parsed JSON dict (combinations stays a dict
        unless a Carver subclass deserializes it before calling this)."""

        features = Features.load(data.pop("features"))
        is_fitted = data.pop("is_fitted", False)
        min_freq = data.pop("min_freq", None)
        config_data = data.pop("config", {})
        config = ProcessingConfig(
            ordinal_encoding=config_data.get("ordinal_encoding", False),
            dropna=config_data.get("dropna", False),
            verbose=config_data.get("verbose", False),
            n_jobs=config_data.get("n_jobs", 1),
            copy=config_data.get("copy", True),
            min_freq_alpha=config_data.get("min_freq_alpha", 0.05),
            rescue_rare=config_data.get("rescue_rare", False),
        )

        instance = cls(features=features, min_freq=min_freq, config=config)
        instance.is_fitted = is_fitted
        return instance

    @extend_docstring(Features.summary.fget)  # type: ignore
    @property
    def summary(self) -> pd.DataFrame:
        return self.features.summary

    @property
    def history(self) -> pd.DataFrame:
        """History of discretization process for all features"""
        return self.features.history


def remap_nested_unseen(nested_features: list[NestedFeature], X: pd.DataFrame) -> pd.DataFrame:
    """Resolves finest-column modalities of nested features that were never seen at fit.

    For each :class:`NestedFeature`, finest values absent from the learned grouping are rolled up
    to the nearest parent-column value that *is* a known bucket leader (parent-aware), falling back
    to the feature's default modality (``__OTHER__``) when no ancestor resolves or the parent
    columns are absent. Operates in place on ``X`` and returns it.
    """
    for feature in nested_features:
        column = feature.version
        if column not in X:
            continue

        known_values = set(feature.label_per_value)
        bucket_leaders = set(feature.values)

        series = X[column]
        unseen = ~series.isin(known_values) & series.notna() & (series != feature.nan)
        if not bool(unseen.to_numpy().any()):
            continue

        # default fallback for everything unresolved
        resolved = pd.Series(feature.default, index=series.index[unseen], dtype=object)
        unresolved = pd.Series(True, index=resolved.index)

        # walk parent columns nearest→farthest, mapping to the first ancestor that is a bucket
        for parent in feature.parents:
            if parent not in X or not bool(unresolved.to_numpy().any()):
                continue
            parent_values = X.loc[resolved.index, parent]
            hit = unresolved & parent_values.isin(bucket_leaders)
            resolved[hit] = parent_values[hit]
            unresolved &= ~hit

        X.loc[resolved.index, column] = resolved

    return X


def cast_datetime_features(features: Features, X: pd.DataFrame) -> pd.DataFrame:
    """Converts datetime feature columns to a number of seconds since their ``reference_date``.

    Idempotent: columns that are already numeric (converted at fit time) are left untouched,
    so this is safe to call on both raw datetime input and already-converted frames.
    """
    for feature in features.datetimes:
        column = X[feature.version]
        if not pd.api.types.is_numeric_dtype(column):
            reference = None
            if feature.reference_is_column:
                if feature.reference_date not in X:
                    raise ValueError(
                        f"[{feature}] reference column {feature.reference_date!r} is missing "
                        "from provided X. Please check your inputs!"
                    )
                reference = X[feature.reference_date]
            X[feature.version] = feature.to_timedelta(column, reference)
    return X


def _is_plain_number(column: pd.Series) -> bool:
    """Whether a column is stored as numpy numbers"""
    return isinstance(column.dtype, np.dtype) and column.dtype.kind in "iuf"


def _has_unseen(feature: NestedFeature, column: pd.Series) -> bool:
    """Whether a nested feature's column holds values never seen at fit"""
    unknown = [value for value in pd.unique(column) if value not in feature.label_per_value]
    return any(pd.notna(value) and value != feature.nan for value in unknown)


def _distinct(feature: BaseFeature, column: pd.Series) -> tuple[np.ndarray, pd.Series]:
    """Position of each row's value among the distinct ones, and those, nans filled when they are grouped"""
    codes, values = pd.factorize(column, use_na_sentinel=False)
    values = pd.Series(values, dtype=column.dtype)
    if feature.has_nan and feature.dropna:
        values = make_fillable(values).fillna(feature.nan)
    return codes, values


def _label_distinct(feature: BaseFeature, values: pd.Series) -> pd.Series:
    """Label of each distinct value of a qualitative feature"""
    # position of each value's label. Same result as ``values.map``, without its cost on few values
    positions = {value: i for i, value in enumerate(feature.label_per_value)}
    found = [positions.get(value, -1) for value in values]
    if found and -1 not in found:
        labels = pd.Series(list(feature.label_per_value.values())).take(found).reset_index(drop=True)
    else:
        labels = values.map(feature.label_per_value)

        # values without a label are left untouched. ``where`` rather than ``fillna``, which downcasts
        # object columns.
        #
        # When nans are not dropped, ``feature.nan`` (a custom sentinel such as ``"missing"``) is not
        # restored: it is left as NaN, like a real NaN, instead of breaking the numeric cast.
        restored = labels.isna()
        if feature.has_nan and not feature.dropna:
            restored &= values != feature.nan
        if restored.any():
            labels = labels.where(~restored, values)

    # numeric dtype for integer labels, so that downstream estimators (e.g. XGBoost) accept them
    return pd.to_numeric(labels) if feature.ordinal_encoding else labels


def transform_quantitative_feature(
    feature: BaseFeature, df_feature: pd.Series, x_len: int
) -> tuple[str, np.ndarray | pd.api.extensions.ExtensionArray]:
    """Transforms a quantitative feature"""
    del x_len  # kept for call-signature compatibility
    column = df_feature

    # identifying nans
    is_number = _is_plain_number(column)
    nans = column.isna().to_numpy()
    if not is_number:
        nans = nans | (column == feature.nan).fillna(False).to_numpy(dtype=bool)
    has_nans = bool(nans.any())
    nan_label = feature.label_per_value.get(feature.nan, np.nan)

    # ascending quantile thresholds (the last is +inf) and their respective group labels
    thresholds = [value for value in feature.values if value != feature.nan]

    # no non-nan modality: values left untouched
    if len(thresholds) == 0:
        untouched = column.astype(object) if has_nans and feature.dropna else column.copy()
        if has_nans:
            untouched[nans] = nan_label
        return feature.version, pd.DataFrame({feature.version: untouched.to_numpy()}).infer_objects().iloc[:, 0].array

    # only numbers are left once nans are masked (they get their own label below)
    if not is_number:
        column = column.astype(object).mask(nans, np.nan)
    values = column.to_numpy(dtype=float)

    # position of the first "threshold >= value", clipped to the last one: the number of thresholds
    # below the value, counted one threshold at a time when they are few (faster than a binary search)
    if len(thresholds) <= 16:
        idx = np.zeros(len(values), dtype=np.uint8)
        for threshold in thresholds[:-1]:
            idx += values > threshold
    else:
        idx = np.searchsorted(np.asarray(thresholds[:-1], dtype=float), values, side="left")

    labels = [feature.label_per_value[value] for value in thresholds]
    if has_nans:
        idx[nans] = len(labels)
        labels.append(nan_label)

    # the dtype comes from the labels in use
    if has_nans and nans.all():
        idx[:] = 0
        labels = [nan_label]
    return feature.version, pd.Series(labels, dtype=None if len(idx) else object).array.take(idx)
