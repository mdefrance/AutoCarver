import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import TYPE_CHECKING, Self
from warnings import warn

import pandas as pd
from sklearn.model_selection import BaseCrossValidator, check_cv
from sklearn.utils.validation import check_is_fitted
from tqdm.auto import tqdm

from AutoCarver.carvers.utils.pretty_print import index_mapper, prettier_xagg
from AutoCarver.combinations import (
    BicCombinations,
    BicContinuousCombinations,
    BicMulticlassCombinations,
    BicOrdinalCombinations,
    CombinationEvaluator,
    CramervCombinations,
    CramervMulticlassCombinations,
    KendallTauBCombinations,
    KendallTauCCombinations,
    KruskalCombinations,
    SomersDCombinations,
    TschuprowtCombinations,
    TschuprowtMulticlassCombinations,
)
from AutoCarver.discretizers import BaseDiscretizer, Discretizer, Sample
from AutoCarver.discretizers.utils.base_discretizer import ProcessingConfig, ResolvedProcessingConfig
from AutoCarver.features import BaseFeature, Features, get_versions
from AutoCarver.features.features import per_modality_columns
from AutoCarver.features.qualitatives import CategoricalFeature, NestedFeature, OrdinalFeature
from AutoCarver.features.quantitatives import DatetimeFeature, NumericalFeature
from AutoCarver.utils import extend_docstring, has_idisplay

if TYPE_CHECKING:  # pragma: no cover - AutoCarver.stability imports carver internals at runtime
    from AutoCarver.stability import StabilityReport

# trying to import extra dependencies
_has_idisplay = has_idisplay()
if _has_idisplay:
    from IPython.display import display_html

# Maps a serialized combination_evaluator.sort_by back to its candidate evaluator
# class(es) (used by load()). Binary and multiclass evaluators share the same
# sort_by strings ("tschuprowt", "cramerv"; "bic" for all families), so a sort_by can map to more than
# one class — disambiguated in load() by trying each candidate against the
# carver being loaded (its __init__ guard rejects the wrong family).
_EVALUATORS_BY_SORT_BY: dict[str, list[type[CombinationEvaluator]]] = {}
for _evaluator_cls in (
    TschuprowtCombinations,
    CramervCombinations,
    KruskalCombinations,
    KendallTauCCombinations,
    KendallTauBCombinations,
    SomersDCombinations,
    TschuprowtMulticlassCombinations,
    CramervMulticlassCombinations,
    BicCombinations,
    BicContinuousCombinations,
    BicOrdinalCombinations,
    BicMulticlassCombinations,
):
    _EVALUATORS_BY_SORT_BY.setdefault(_evaluator_cls.sort_by, []).append(_evaluator_cls)


@dataclass
class Samples:
    """
    A container for storing training and development samples.

    Attributes:
        train (Sample): The training sample, containing features (X) and target (y).
        dev (Sample): The development sample, containing features (X) and target (y).
    """

    train: Sample = field(default_factory=Sample)
    dev: Sample = field(default_factory=Sample)

    def fillna(self, features: Features) -> None:
        """fills up nans in X and X_dev"""
        self.train.X = features.fillna(self.train.X)
        if self.dev.has_X:
            self.dev.X = features.fillna(self.dev.X)


def _carve_feature_worker(
    payload: tuple[
        BaseFeature,
        pd.Series | pd.DataFrame | None,
        pd.Series | pd.DataFrame | None,
        list[pd.Series | pd.DataFrame | None],
    ],
    *,
    evaluator: CombinationEvaluator,
    max_n_mod: int,
    min_freq: float,
    dropna: bool,
    min_freq_alpha: float,
    rescue: bool,
    dp_escalate: bool,
    signal_alpha: float | None,
) -> tuple[BaseFeature, bool]:
    """Picklable worker: scores best combination for a single feature.

    Each pool task receives a pickled deep copy of ``evaluator`` and a single
    ``(feature, xagg, xagg_dev, folds_xagg)`` tuple; mutations stay local to the
    worker process. The parent reattaches the returned (mutated) feature to its
    ``Features`` container.
    """
    feature, xagg, xagg_dev, folds_xagg = payload
    # workers never print per-feature progress; the parent prints a single banner
    evaluator.verbose = False
    best = evaluator.get_best_combination(
        feature,
        xagg,
        xagg_dev,
        max_n_mod=max_n_mod,
        min_freq=min_freq,
        dropna=dropna,
        min_freq_alpha=min_freq_alpha,
        folds_xagg=folds_xagg,
        rescue=rescue,
        dp_escalate=dp_escalate,
        signal_alpha=signal_alpha,
    )
    return feature, best is not None


def _drop_reason_from_history(history: pd.DataFrame) -> str:
    """Synthesizes a human-readable drop reason from a dropped feature's history.

    Picks the most frequent failing-test message across ``train``/``dev`` blocks
    of historized non-viable combinations.
    """
    if history.empty:
        return "No combination possible"

    info_counts: dict[str, int] = {}
    for _, row in history.iterrows():
        if bool(row.get("viable", False)):
            continue
        for block_key in ("train", "dev"):
            block = row.get(block_key)
            if isinstance(block, dict):
                msg = block.get("info") or ""
                if msg:
                    info_counts[msg] = info_counts.get(msg, 0) + 1

    if not info_counts:
        return "No robust combination"
    msg, _ = max(info_counts.items(), key=lambda kv: kv[1])
    return f"No robust combination ({msg})"


def validate_multiclass_target(samples: Samples, name: str) -> Samples:
    """Casts a multiclass y (and y_dev) to str and checks class counts / train-dev class sets."""
    if samples.train.y is None:
        raise ValueError(f"[{name}] y must be provided")
    # NaN check must precede astype(str): casting turns NaN into the string "nan",
    # which would silently become a target class (and bypass the base check)
    if samples.train.y.isna().any():
        raise ValueError(f"[{name}] y should not contain numpy.nan")
    samples.train.y = samples.train.y.astype(str)

    # multiclass target, checking values
    if len(pd.unique(samples.train.y)) <= 2:
        raise ValueError(f"[{name}] provided y is binary, consider using BinaryCarver instead.")

    # checking for dev target's values
    if samples.dev.y is not None:
        if samples.dev.y.isna().any():
            raise ValueError(f"[{name}] y_dev should not contain numpy.nan")
        samples.dev.y = samples.dev.y.astype(str)

        unique_y_dev = samples.dev.y.unique()
        unique_y = samples.train.y.unique()
        missing_y = [mod_y for mod_y in unique_y if mod_y not in unique_y_dev]
        missing_y_dev = [mod_y_dev for mod_y_dev in unique_y_dev if mod_y_dev not in unique_y]
        if len(missing_y) > 0 or len(missing_y_dev) > 0:
            raise ValueError(
                f"[{name}] Mismatched classes between y and y_dev: train({missing_y_dev}), dev({missing_y})"
            )

    return samples


class BaseCarver(BaseDiscretizer, ABC):
    """Automatic carving of continuous, discrete, categorical and ordinal
    features that maximizes association with a binary or continuous target.

    First fits a :class:`Discretizer`. Raw data should be provided as input (not a result of
    ``Discretizer.transform()``).

    The carver works on its own copy of ``features``: the object passed in is never
    modified, and carved features are exposed on :attr:`features` (as after :meth:`load`).
    """

    __name__ = "AutoCarver"
    is_y_binary = False
    is_y_continuous = False
    is_y_multiclass = False
    is_y_ordinal = False

    # carvers group nans and ordinal-encode by default; these override the
    # BaseDiscretizer context defaults used to resolve the ``None`` toggles of
    # ProcessingConfig (see ProcessingConfig docstring).
    _default_dropna = True
    _default_ordinal_encoding = True
    _default_rescue_rare: bool = True

    # subclasses declare their evaluator contract here; _resolve_evaluator enforces it.
    _default_evaluator: type[CombinationEvaluator] | None = None
    _evaluator_trait: str = ""  # e.g. "is_y_binary"
    _target_kind: str = ""  # e.g. "binary targets" — used in the mismatch error message
    _evaluator_choices: str = ""  # e.g. "TschuprowtCombinations, CramervCombinations"

    def _resolve_evaluator(self, combination_evaluator: CombinationEvaluator | None) -> CombinationEvaluator:
        """Defaults ``combination_evaluator`` and checks it matches this carver's target family."""
        if combination_evaluator is None:
            if self._default_evaluator is None:
                raise ValueError(f"[{self.__name__}] combination_evaluator must be provided.")
            combination_evaluator = self._default_evaluator()
        if not getattr(combination_evaluator, self._evaluator_trait, False):
            raise ValueError(
                f"[{self.__name__}] {type(combination_evaluator).__name__} is not suited for "
                f"{self._target_kind}. Choose from: {self._evaluator_choices}."
            )
        return combination_evaluator

    @extend_docstring(BaseDiscretizer.__init__, exclude=["min_freq", "config"])
    def __init__(
        self,
        features: Features,
        min_freq: float,
        max_n_mod: int,
        *,
        combination_evaluator: CombinationEvaluator | None = None,
        config: ProcessingConfig | None = None,
    ) -> None:
        """
        Parameters
        ----------
        min_freq : float
            Minimum frequency per modality. Tested via a Wilson upper bound at
            significance ``config["min_freq_alpha"]`` (see
            :ref:`MinFreqViability`).

            * Features need at least one modality with frequency significantly
              above :attr:`min_freq`.
            * Drives the :ref:`viability filter <MinFreqViability>` on both
              **train** and **dev** crosstabs during the combination search.
            * The pre-search discretization runs at the **halved** threshold
              :attr:`half_min_freq` (= ``min_freq / 2``) so the combination
              evaluator has a finer granularity to recombine.

            .. tip::
                Set between ``0.01`` (slower, less robust) and ``0.05`` (faster,
                more robust).

            Defaults to ``0.02`` — the recommended starting point; see the
            recipes table in the Quick Start.

        max_n_mod : int
            Maximum number of modalities per carved feature. Forwarded to the
            configured :class:`CombinationEvaluator`.

            * The combination with the best association will be selected.
            * All combinations of sizes from ``1`` to :attr:`max_n_mod` are
              tested out.

            .. tip::
                Set between ``5`` (faster, more robust) and ``7`` (slower, less
                robust).

            Defaults to ``5`` — the recommended starting point; see the
            recipes table in the Quick Start.

        combination_evaluator : CombinationEvaluator, optional
            Pre-built :class:`CombinationEvaluator` instance used to measure
            association. Subclasses default this to a task-appropriate instance
            (e.g. :class:`TschuprowtCombinations` for binary, :class:`KruskalCombinations`
            for continuous). The carver forwards ``verbose`` onto the instance
            and passes ``max_n_mod`` / ``min_freq`` / ``dropna`` /
            ``min_freq_alpha`` directly to each
            :meth:`~CombinationEvaluator.get_best_combination` call.

        config : ProcessingConfig, optional
            Behavioral toggles inherited from :class:`BaseDiscretizer`. Its
            ``dropna`` and ``ordinal_encoding`` toggles default to ``None`` and
            are resolved to the carver-friendly ``True`` here (group ``nan``,
            ordinal-encode features for downstream sklearn estimators). Passing
            a partial config (e.g. ``ProcessingConfig(verbose=True)``) therefore
            keeps those carver defaults; set them explicitly to override.
        """
        if combination_evaluator is None:
            raise ValueError(
                f"[{self.__name__}] combination_evaluator must be provided (subclasses set a task-appropriate default)."
            )

        # max_n_mod=1 would carve every feature into a single constant modality: no
        # combination can be viable, all features get dropped and pass through raw.
        if max_n_mod < 2:
            raise ValueError(f"[{self.__name__}] max_n_mod must be >= 2, got {max_n_mod}.")

        # carver-friendly defaults (dropna / ordinal_encoding True) are applied
        # by BaseDiscretizer.__init__ when those toggles are left ``None``, so a
        # partial config only changes the fields it sets explicitly.
        # the carver works on its own copy of the features: fitting never mutates the
        # user's object, so the carved state lives only on ``carver.features`` (same
        # as after ``load``).
        super().__init__(deepcopy(features), min_freq=min_freq, config=config)

        self.max_n_mod = max_n_mod
        combination_evaluator.verbose = self.config["verbose"]
        self.combination_evaluator: CombinationEvaluator = combination_evaluator

        # features dropped by the carver because no robust combination was found.
        # Kept (not cleared on re-fit) so users can inspect why each dropped via
        # the marker columns added to ``summary`` / ``history``.
        self.dropped_features: list[BaseFeature] = []

    @property
    def half_min_freq(self) -> float:
        """Half of :attr:`min_freq` — the tolerant frequency floor the carver
        applies when discretizing prior to combination search. Halving here gives
        the combination evaluator a finer granularity to recombine, while the
        underlying discretizers themselves compare against ``min_freq`` with a
        Wilson test (a modality is rare only if significantly below it). Owning the halving in the carver — rather than
        inside individual discretizers — keeps the per-discretizer semantic uniform.
        """
        return self.min_freq / 2

    @property
    def pretty_print(self) -> bool:
        """Returns the pretty_print attribute"""
        return self.config["verbose"] and _has_idisplay

    def to_json(self, light_mode: bool = False) -> dict:
        content = super().to_json(light_mode)
        content["max_n_mod"] = self.max_n_mod
        content["combination_evaluator"] = self.combination_evaluator.to_json()
        content["dropped_features"] = [f.to_json(light_mode) for f in self.dropped_features]
        return content

    @property
    def summary(self) -> pd.DataFrame:
        """Per-feature carving summary, extended with one block per dropped feature.

        Rows from features that the carver dropped (no robust combination on
        train and/or dev) are appended at the end with two marker columns:

        - ``dropped`` (bool): ``True`` for dropped features, ``False`` otherwise.
        - ``dropped_reason`` (str | None): synthesized from the feature's history
          — the dominant failing test message across attempted combinations.
        """
        rows: list[dict] = []
        for feature in self.features:
            for row in feature.summary:
                rows.append({**row, "dropped": False, "dropped_reason": None})
        for feature in self.dropped_features:
            reason = _drop_reason_from_history(feature.history)
            for row in feature.summary:
                rows.append({**row, "dropped": True, "dropped_reason": reason})

        summaries = pd.DataFrame(rows)
        if summaries.empty:
            return summaries

        # per-modality stats (count, target_mean, frequency, std) stay columns; per-feature
        # metrics (association — tau_c/tau_b/somersd, cramerv/tschuprowt, … — and n_mod)
        # become index levels so they show once per feature instead of repeating across
        # every modality.
        excluded = per_modality_columns() | {"dropped", "dropped_reason"}
        indices = [col for col in summaries.columns if col not in excluded]
        indices = ["feature"] + indices + ["label"]
        return summaries.set_index(indices)

    @property
    def history(self) -> pd.DataFrame:
        """Combined combination-history of carved + dropped features.

        Dropped features' rows are appended with ``dropped=True``; carved
        features' rows get ``dropped=False``.
        """
        frames: list[pd.DataFrame] = []
        current = self.features.history
        if not current.empty:
            frames.append(current.assign(dropped=False))
        for feature in self.dropped_features:
            df = feature.history
            if len(df) > 0:
                frames.append(df.assign(feature=str(feature), dropped=True))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def evaluate_stability(
        self, X: pd.DataFrame, y: pd.Series | None = None, *, alpha: float | None = None
    ) -> "StabilityReport":
        """Evaluates carved features on a new sample against their train reference.

        Thin delegate to :func:`AutoCarver.stability.evaluate_stability` — see it
        for the metrics computed and their limitations.

        Parameters
        ----------
        X : pd.DataFrame
            New (production) sample, with this carver's raw feature columns.
        y : pd.Series, optional
            Target for ``X``. Without it only the frequency-based metrics
            (PSI, chi-square homogeneity test) are computed, by default ``None``.
        alpha : float, optional
            Significance level, defaults to ``config["min_freq_alpha"]``.

        Returns
        -------
        AutoCarver.stability.StabilityReport
        """
        # imported here: AutoCarver.stability imports carver internals
        from AutoCarver.stability import evaluate_stability

        return evaluate_stability(self, X, y, alpha=self.config["min_freq_alpha"] if alpha is None else alpha)

    def _prepare_samples(self, samples: Samples) -> Samples:
        """Validates format and content of X and y."""
        if samples.train.y is None:
            raise ValueError(f"[{self.__name__}] y must be provided, got {samples.train.y}")

        # Checking for binary target and copying X
        samples.train = super()._prepare_sample(samples.train)
        samples.dev = super()._prepare_sample(samples.dev)

        # discretizing features at half min_freq so the carver has a finer
        # granularity to combine when forming optimal groups
        samples = discretize(self.features, samples, self.half_min_freq, self.config)

        # setting dropna to True for filling up nans
        self.features.dropna = True

        # filling up nans
        samples.fillna(self.features)

        return samples

    def _drop_target_from_features(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        """Drops the target column from ``self.features`` if it leaked in.

        ``Features.from_dataframe`` maps every column of the input, target included; the
        target reaches the carver as the named ``y`` Series, so it is removed here rather
        than at feature-construction time.

        The guard fires only when ``y`` is genuinely a column of ``X`` (same name *and*
        values): pandas propagates column names through arithmetic, so a derived target
        like ``X[col] * 0.5 + noise`` can share a feature's name without being it.
        """
        if y is None or y.name is None:
            return
        name = str(y.name)
        if name in self.features and name in X.columns and y.equals(X[name]):
            warn(f"[{self.__name__}] dropping target column {name!r} from features", UserWarning, stacklevel=2)
            self.features.remove(name)

    def fit(  # type: ignore
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        X_dev: pd.DataFrame | None = None,
        y_dev: pd.Series | None = None,
        cv: int | BaseCrossValidator | Iterable = 0,
    ) -> Self:
        """Finds the combination of modalities of X that provides the best association with y.
        If provided, X_dev set should be large enough to have the same distribution as X.

        Features with no significant association with ``y`` (see :ref:`SignalTest`), and
        those for which no candidate combination survives the viability filter
        (Wilson ``min_freq`` on train + dev, distinct target rates, train/dev rank
        preservation) are dropped from ``self.features`` and retained on
        ``self.dropped_features``. With ``ProcessingConfig(n_jobs=k)`` and
        ``k > 1`` and more than one feature, the per-feature combination search
        runs in parallel through ``multiprocessing.Pool.imap_unordered``.

        Parameters
        ----------
        X : pd.DataFrame
            Dataset to determine :class:`Features`' optimal carving.

        y : pd.Series
            Target with wich the association is maximized.

        X_dev : pd.DataFrame, optional
            Dataset to evaluate robustness of :class:`Features`, by default ``None``

        y_dev : pd.Series, optional
            Target associated to ``X_dev``, by default ``None``

        cv : int, cross-validation generator or iterable, optional
            Additional robustness views, resolved via
            :func:`sklearn.model_selection.check_cv` exactly like sklearn's own
            CV-consuming estimators — AutoCarver never builds folds itself.
            Ranks are still determined on the full train ``X``; each fold is a
            disjoint held-out partition and a carved combination must stay
            viable on ``X_dev`` (if given) *and* every fold.

            * ``0`` (default): disabled, a no-op.
            * ``int >= 2``: k-fold split, automatically stratified for
              classification targets (same rule ``check_cv`` itself applies).
            * a scikit-learn cross-validator instance or splitter generator
              (e.g. ``StratifiedKFold(5, shuffle=True, random_state=0)``): used
              as-is.
            * an iterable of ``(train_idx, test_idx)`` index pairs: wrapped as-is.

            Combines with ``X_dev`` (both must pass), so expect more features
            dropped than with a single dev set — each fold is a fraction of
            train, so keep the fold count small (3-5).
        """

        # checking for fitted features
        if self.features.is_fitted:
            raise ValueError(
                f"[{self.__name__}] features are already fitted or previous fit failed. Please reset your features."
            )

        # dropping the target column if it leaked into the features
        self._drop_target_from_features(X, y)

        # setting is_fitted
        self.features.is_fitted = True

        # initiating samples
        samples = Samples(Sample(X, y), Sample(X_dev, y_dev))

        # preparing datasets and checking for wrong values
        samples = self._prepare_samples(samples)

        # rescue needs a validation view; without one it is silently skipped downstream
        # (only worth a warning when the user asked for rescue, not for the carver default)
        if self.config["rescue_rare"] and self._rescue_rare_is_explicit and X_dev is None and not cv:
            warn(
                f"[{self.__name__}] rescue_rare=True has no effect without X_dev or cv "
                "(a validation view is required to test rescued combinations).",
                UserWarning,
                stacklevel=2,
            )

        # logging if requested
        super()._log_if_verbose("---------\n------")

        # computing crosstabs for each feature on train/test
        xaggs = self._aggregator(**samples.train)
        xaggs_dev = self._aggregator(**samples.dev)

        # cross-validation fold aggregations (additional robustness views)
        xaggs_folds = self._aggregate_folds(samples.train, cv)

        # getting all features to carve (features are removed from self.features)
        all_features = self.features.versions

        # carving each feature (parallel across features when n_jobs > 1)
        if self.config["n_jobs"] > 1 and len(all_features) > 1:
            self._carve_features_parallel(all_features, xaggs, xaggs_dev, xaggs_folds)
        else:
            # progress bar only in verbose mode: tqdm.auto renders a widget in notebooks, so
            # verbose=False must disable it outright rather than rely on non-TTY auto-detection
            progress = tqdm(
                all_features,
                desc=f"[{self.__name__}] Carving",
                unit="feature",
                disable=not self.config["verbose"],
            )
            for n, feature in enumerate(progress):
                num_iter = f"{n + 1}/{len(all_features)}"  # logging iteration number
                self._carve_feature(self.features(feature), xaggs, xaggs_dev, num_iter, xaggs_folds)

        # recap dropped features in one line instead of a warning per feature
        if self.dropped_features:
            dropped_names = ", ".join(feature.name for feature in self.dropped_features)
            print(
                f"[{self.__name__}] dropped {len(self.dropped_features)}/{len(all_features)} "
                f"feature(s) (no robust train/dev combination): {dropped_names}"
            )

        # discretizing features based on each feature's values_order
        super().fit(X, y)

        return self

    def transform(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        """Applies the fitted carving to ``X``, feature-chunked across processes when ``n_jobs > 1``.

        The final output transform is otherwise a single serial pass (the qualitative ``map`` holds
        the GIL, so threads don't help). Each column is pickled once per chunk, so coarse
        feature-chunk process parallelism trims it. Multiclass/nested/datetime feature sets (which
        need cross-column context) fall back to the serial :meth:`BaseDiscretizer.transform`.
        """
        feature_list = list(self.features)
        check_is_fitted(self)
        if self.config["n_jobs"] <= 1 or len(feature_list) <= 1 or not _discretizable_in_chunks(self.features):
            return super().transform(X, y)

        n_chunks = min(self.config["n_jobs"], len(feature_list))
        chunks = [feature_list[i::n_chunks] for i in range(n_chunks)]
        chunk_config: ProcessingConfig = {**self.config, "n_jobs": 1, "copy": True}
        payloads = [(chunk, X[get_versions(chunk)], chunk_config) for chunk in chunks]

        with Pool(processes=n_chunks) as pool:
            results = pool.map(_transform_chunk_worker, payloads)

        # preserve all original columns + index; overwrite only the carved feature columns, matching
        # the serial transform (which leaves non-feature columns untouched)
        transformed_X = X.copy()
        for transformed in results:
            transformed_X[transformed.columns] = transformed
        return transformed_X

    def _aggregate_folds(
        self, train: Sample, cv: int | BaseCrossValidator | Iterable
    ) -> list[dict[str, pd.Series | pd.DataFrame | None]]:
        """Aggregates each held-out fold of the (already-discretized) train sample.

        ``cv`` is resolved via :func:`sklearn.model_selection.check_cv` — the
        same resolution sklearn's own CV-consuming estimators use — so
        AutoCarver never builds folds itself: an int becomes a k-fold splitter
        (stratified automatically for classification targets), an existing
        cross-validator/generator is used as-is, and an iterable of
        ``(train_idx, test_idx)`` pairs is wrapped as-is. Ranks stay anchored to
        full train; these per-feature fold aggregations only feed the
        robustness veto. Returns ``[]`` when ``cv`` is falsy (``0`` default).
        """
        y = train.y
        if not cv or y is None:
            return []

        X = train.X
        classifier = self.is_y_binary or self.is_y_multiclass or self.is_y_ordinal
        splitter = check_cv(cv, y, classifier=classifier)
        return [self._aggregator(X.iloc[val_idx], y.iloc[val_idx]) for _, val_idx in splitter.split(X, y)]

    def _folds_for_feature(
        self, xaggs_folds: list[dict[str, pd.Series | pd.DataFrame | None]] | None, version: str
    ) -> list[pd.Series | pd.DataFrame | None]:
        """Picks the per-fold aggregation slice for a single feature version."""
        return [fold[version] for fold in xaggs_folds] if xaggs_folds else []

    def _carve_features_parallel(
        self,
        all_features: list[str],
        xaggs: dict[str, pd.Series | pd.DataFrame | None],
        xaggs_dev: dict[str, pd.Series | pd.DataFrame | None],
        xaggs_folds: list[dict[str, pd.Series | pd.DataFrame | None]],
    ) -> None:
        """Dispatches ``_carve_feature`` across a process pool, one task per feature.

        Per-feature workers receive only the feature instance + its xagg /
        xagg_dev / fold slices (not the full dicts). Verbose per-feature logging
        is silenced; a single banner is printed when verbose is on.
        """
        if self.config["verbose"]:
            print(f"--- [{self.__name__}] Carving {len(all_features)} features on {self.config['n_jobs']} workers")

        payloads = [
            (self.features(version), xaggs[version], xaggs_dev[version], self._folds_for_feature(xaggs_folds, version))
            for version in all_features
        ]
        worker = partial(
            _carve_feature_worker,
            evaluator=self.combination_evaluator,
            max_n_mod=self.max_n_mod,
            min_freq=self.min_freq,
            dropna=bool(self.config["dropna"]),
            min_freq_alpha=self.config["min_freq_alpha"],
            rescue=bool(self.config["rescue_rare"]),
            dp_escalate=self.config["dp_escalate"],
            signal_alpha=self.config["signal_alpha"],
        )

        with Pool(processes=self.config["n_jobs"]) as pool:
            results = tqdm(
                pool.imap_unordered(worker, payloads),
                total=len(payloads),
                desc=f"[{self.__name__}] Carving",
                unit="feature",
                disable=not self.config["verbose"],
            )
            for updated_feature, viable in results:
                if viable:
                    self.features.replace_feature(updated_feature)
                else:
                    self.dropped_features.append(updated_feature)
                    self.features.remove(updated_feature.version)

    @abstractmethod
    def _aggregator(self, X: pd.DataFrame, y: pd.Series) -> dict[str, pd.Series | pd.DataFrame | None]:
        """Helper that aggregates X by y into per-feature crosstabs or means
        (carver specific). Returns ``{feature.version: xagg}`` for each feature.
        """

    def _carve_feature(
        self,
        feature: BaseFeature,
        xaggs: dict[str, pd.Series | pd.DataFrame | None],
        xaggs_dev: dict[str, pd.Series | pd.DataFrame | None],
        num_iter: str,
        xaggs_folds: list[dict[str, pd.Series | pd.DataFrame | None]] | None = None,
    ) -> None:
        """Carves a feature into buckets that maximize association with the target"""

        # verbose if requested
        if self.config["verbose"]:
            print(f"--- [{self.__name__}] Fit {feature} ({num_iter})")

        # getting xtabs on train/test
        xagg = xaggs[feature.version]
        xagg_dev = xaggs_dev[feature.version]

        # printing raw distribution
        self._print_xagg(feature, xagg=xagg, xagg_dev=xagg_dev, message="Raw distribution")

        # getting best combination
        best_combination = self.combination_evaluator.get_best_combination(
            feature,
            xagg,
            xagg_dev,
            max_n_mod=self.max_n_mod,
            min_freq=self.min_freq,
            dropna=bool(self.config["dropna"]),
            min_freq_alpha=self.config["min_freq_alpha"],
            folds_xagg=self._folds_for_feature(xaggs_folds, feature.version),
            rescue=bool(self.config["rescue_rare"]),
            dp_escalate=self.config["dp_escalate"],
            signal_alpha=self.config["signal_alpha"],
        )

        # printing carved distribution, for found, suitable combination
        if best_combination is not None:
            dev_sample = self.combination_evaluator.samples.dev
            self._print_xagg(
                feature,
                xagg=self.combination_evaluator.samples.train.xagg,
                xagg_dev=dev_sample.xagg if dev_sample.has_xagg else None,
                message="Carved distribution",
            )

        # no suitable combination has been found -> removing feature
        else:
            self.dropped_features.append(feature)
            self.features.remove(feature.version)

    def _fit_rate_reference(self, xagg: pd.Series | pd.DataFrame) -> None:
        """Hook: fit any per-feature target-rate state needed before the raw-distribution print.

        No-op by default; :class:`~AutoCarver.carvers.ordinal_carver.OrdinalCarver` and
        :class:`~AutoCarver.carvers.multiclass_carver.MulticlassCarver` override this to fit
        their ridit reference / CA axis (see their overrides for why).
        """

    def _print_xagg(
        self,
        feature: BaseFeature,
        xagg: pd.Series | pd.DataFrame | None,
        message: str,
        *,
        xagg_dev: pd.Series | pd.DataFrame | None = None,
    ) -> None:
        """Prints crosstabs' target rates and frequencies per modality, in raw or html format"""
        if message == "Raw distribution" and xagg is not None:
            self._fit_rate_reference(xagg)

        if self.config["verbose"]:
            print(f" [{self.__name__}] {message}")

            formatted_xagg, formatted_xagg_dev = self._format_xagg(feature, xagg, xagg_dev)

            nice_xagg, nice_xagg_dev = self._pretty_print(formatted_xagg, formatted_xagg_dev)

            if not self.pretty_print:  # no pretty hmtl printing
                self._print_raw(nice_xagg, nice_xagg_dev, xagg_dev)
            else:  # pretty html printing
                self._print_html(nice_xagg, nice_xagg_dev)

    def _format_xagg(
        self,
        feature: BaseFeature,
        xagg: pd.Series | pd.DataFrame | None,
        xagg_dev: pd.Series | pd.DataFrame | None = None,
    ) -> tuple[pd.Series | pd.DataFrame | None, pd.Series | pd.DataFrame | None]:
        """Formats the XAGG DataFrame."""
        formatted_xagg = index_mapper(feature, xagg)
        formatted_xagg_dev = index_mapper(feature, xagg_dev)
        return formatted_xagg, formatted_xagg_dev

    def _pretty_print(
        self,
        formatted_xagg: pd.Series | pd.DataFrame | None,
        formatted_xagg_dev: pd.Series | pd.DataFrame | None,
    ) -> tuple[pd.Series | pd.DataFrame | None, pd.Series | pd.DataFrame | None]:
        """Returns pretty-printed XAGG DataFrames."""
        nice_xagg = (
            self.combination_evaluator.target_rate.compute(formatted_xagg) if formatted_xagg is not None else None
        )
        nice_xagg_dev = (
            self.combination_evaluator.target_rate.compute(formatted_xagg_dev)
            if formatted_xagg_dev is not None
            else None
        )
        return nice_xagg, nice_xagg_dev

    def _print_raw(
        self,
        nice_xagg: pd.Series | pd.DataFrame | None,
        nice_xagg_dev: pd.Series | pd.DataFrame | None,
        xagg_dev: pd.Series | pd.DataFrame | None = None,
    ) -> None:
        """Prints raw XAGG DataFrames."""
        print(nice_xagg, "\n")
        if xagg_dev is not None:
            print("X_dev distribution\n", nice_xagg_dev, "\n")

    def _print_html(
        self,
        nice_xagg: pd.Series | pd.DataFrame | None,
        nice_xagg_dev: pd.Series | pd.DataFrame | None,
    ) -> None:
        """Prints XAGG DataFrames in HTML format."""
        # getting prettier xtabs
        nicer_xagg = prettier_xagg(nice_xagg, caption="X distribution")
        nicer_xagg_dev = prettier_xagg(nice_xagg_dev, caption="X_dev distribution", hide_index=True)

        # merging outputs
        nicer_xaggs = nicer_xagg + "          " + nicer_xagg_dev

        # displaying html of colored DataFrame
        display_html(nicer_xaggs, raw=True)

    @classmethod
    def load(cls, file_name: str | Path) -> "BaseCarver":
        """Allows one to load a Carver saved as a .json file.

        Parameters
        ----------
        file_name : str or Path
            Path of the saved Carver's ``.json`` file.
        """
        file_name = Path(file_name)
        with file_name.open(encoding="utf-8") as json_file:
            data = json.load(json_file)

        # deserializing features
        features = Features.load(data.pop("features"))

        # deserializing Combinations: identify the evaluator class from sort_by.
        # A sort_by can map to more than one candidate class (binary and
        # multiclass evaluators share "tschuprowt"/"cramerv"); disambiguate by
        # trying each candidate — the wrong family is rejected by this carver's
        # own __init__ guard (e.g. BinaryCarver requires is_y_binary evaluators).
        combinations_json = data.pop("combination_evaluator")
        sort_by = combinations_json.pop("sort_by", None)
        candidates = _EVALUATORS_BY_SORT_BY.get(sort_by, [])
        if not candidates:
            raise ValueError(f"[{cls.__name__}] Unknown combinations sort_by={sort_by!r}")

        is_fitted = data.pop("is_fitted", False)
        min_freq = data.pop("min_freq", None)
        max_n_mod = data.pop("max_n_mod")
        config_data = data.pop("config", {})
        config = ProcessingConfig(
            dropna=config_data.get("dropna", True),
            ordinal_encoding=config_data.get("ordinal_encoding", True),
            verbose=config_data.get("verbose", False),
            n_jobs=config_data.get("n_jobs", 1),
            copy=config_data.get("copy", True),
            rescue_rare=config_data.get("rescue_rare"),  # None → carver default
            min_freq_alpha=config_data.get("min_freq_alpha", 0.05),
            dp_escalate=config_data.get("dp_escalate", False),
            signal_alpha=config_data.get("signal_alpha", 0.05),
            y_level_scores=(
                None if config_data.get("y_level_scores") is None else dict(map(tuple, config_data["y_level_scores"]))
            ),
        )

        instance = None
        last_error: ValueError | None = None
        for evaluator_cls in candidates:
            try:
                instance = cls(
                    features=features,
                    min_freq=min_freq,
                    max_n_mod=max_n_mod,
                    # fresh dict per candidate: load pops keys
                    combination_evaluator=evaluator_cls.load(dict(combinations_json, sort_by=sort_by)),
                    config=config,
                )
                break
            except ValueError as error:
                last_error = error
        if instance is None:
            raise ValueError(f"[{cls.__name__}] Unknown combinations sort_by={sort_by!r}") from last_error
        instance.is_fitted = is_fitted

        # deserializing dropped_features (mirrors Features.load type-dispatch)
        for fjson in data.pop("dropped_features", []):
            dropped_feature = _load_dropped_feature(fjson)
            if dropped_feature is not None:
                instance.dropped_features.append(dropped_feature)

        return instance


def _load_dropped_feature(fjson: dict) -> BaseFeature | None:
    """Deserializes a single dropped feature (mirrors Features.load type-dispatch)."""
    if fjson.get("is_nested"):
        return NestedFeature.load(fjson)
    if fjson.get("is_categorical"):
        return CategoricalFeature.load(fjson)
    if fjson.get("is_ordinal"):
        return OrdinalFeature.load(fjson)
    if fjson.get("is_datetime"):
        return DatetimeFeature.load(fjson)
    if fjson.get("is_quantitative"):
        return NumericalFeature.load(fjson)
    return None


def _discretizable_in_chunks(features: Features) -> bool:
    """Whether ``features`` can be partitioned across processes for discretization.

    Discretization is per-feature independent *except* for features with cross-column
    dependencies: nested features need their parent columns, datetime features may reference
    another column, and multiclass version-aliasing (``version != name``) duplicates columns.
    Any of those → fall back to the serial path so a chunk never misses a column it needs.
    """
    if len(features.nested) > 0 or len(features.datetimes) > 0:
        return False
    return all(feature.version == feature.name for feature in features)


def _discretize_chunk_worker(
    payload: tuple[list[BaseFeature], pd.DataFrame, "pd.Series | None", pd.DataFrame | None, float, ProcessingConfig],
) -> tuple[list[BaseFeature], pd.DataFrame, pd.DataFrame | None]:
    """Picklable worker: discretizes one feature-chunk end to end.

    Each chunk owns a disjoint set of columns, so every column is pickled exactly once (to one
    worker). Returns the fitted feature objects plus the transformed train/dev columns for the
    parent to merge — no per-feature round-trips.
    """
    chunk_features, x_train, y_train, x_dev, min_freq, config = payload
    sub_features = Features.from_list(chunk_features)
    discretizer = Discretizer(features=sub_features, min_freq=min_freq, config=config)
    x_train_t = discretizer.fit_transform(x_train, y_train)
    x_dev_t = discretizer.transform(x_dev) if x_dev is not None else None
    return list(sub_features), x_train_t, x_dev_t


def _transform_chunk_worker(
    payload: tuple[list[BaseFeature], pd.DataFrame, ProcessingConfig],
) -> pd.DataFrame:
    """Picklable worker: applies the fitted bucketization to one feature-chunk's columns.

    The features are already fitted/carved (``label_per_value`` is baked in), so the worker just
    rebuilds a serial :class:`BaseDiscretizer` over its chunk and transforms its own columns — one
    pickle per column, results merged by the parent.
    """
    chunk_features, x_chunk, config = payload
    discretizer = BaseDiscretizer(features=Features.from_list(chunk_features), config=config)
    discretizer.is_fitted = True
    return discretizer.transform(x_chunk)


def parallel_aggregate(
    agg_fn: Callable,
    features: Features,
    X: pd.DataFrame | None,
    y: "pd.Series | None",
    n_jobs: int,
) -> dict[str, pd.Series | pd.DataFrame | None]:
    """Computes ``{feature.version: xagg}`` per feature, threaded across features.

    Uses **threads**, not processes: each per-feature aggregation (e.g. ``get_crosstab``) is light
    vectorized pandas whose C internals release the GIL, so threads overlap them with zero pickling
    / spawn overhead. A process pool here loses — its per-call dispatch cost exceeds the crosstab
    compute (measured). ``agg_fn`` is an ``(X, y, feature) -> xagg`` callable; ``X`` is read-only and
    shared, so this is thread-safe. Returns all-``None`` when ``X`` is absent (empty dev sample).
    """
    feature_list = list(features)
    if X is None:
        return {feature.version: None for feature in feature_list}

    # serial path (also when too few features to amortize the threads)
    if n_jobs <= 1 or len(feature_list) <= 1:
        return {feature.version: agg_fn(X, y, feature) for feature in feature_list}

    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        results = executor.map(lambda feature: (feature.version, agg_fn(X, y, feature)), feature_list)
        return dict(results)


def discretize(
    features: Features,
    samples: Samples,
    discretizer_min_freq: float,
    config: ResolvedProcessingConfig,
) -> Samples:
    """Discretizes X and X_dev according to the frequency of each feature's modalities.

    With ``n_jobs > 1`` and an independently-chunkable feature set, the features are partitioned
    across worker processes — each discretizes its own columns end to end (one pickle per column)
    and the results are merged back. This is the coarse-grained parallelism the pre-pass needs:
    per-feature work is cheap vectorized pandas, so per-task dispatch would lose to pickling.
    """

    # always copying, to keep discretization from start to finish; workers run fully serial
    # (n_jobs=1) so they never spawn nested pools.
    chunk_config: ProcessingConfig = {**config, "dropna": False, "copy": True, "ordinal_encoding": False, "n_jobs": 1}

    feature_list = list(features)
    if config["n_jobs"] <= 1 or len(feature_list) <= 1 or not _discretizable_in_chunks(features):
        # serial path (and fallback for feature sets that aren't independently chunkable)
        discretizer = Discretizer(features=features, min_freq=discretizer_min_freq, config=chunk_config)
        samples.train.X = discretizer.fit_transform(**samples.train)
        if samples.dev.has_X:
            samples.dev.X = discretizer.transform(**samples.dev)
        return samples

    # parallel path: more chunks than workers + dynamic scheduling. Per-feature cost varies a lot
    # (high-cardinality categoricals cost far more than numerics), so finer chunks let an idle worker
    # pick up the next task instead of stalling while one worker grinds a heavy chunk — measured ~9%
    # faster than one-chunk-per-worker. Total column pickling is unchanged (each column ships once).
    n_workers = min(config["n_jobs"], len(feature_list))
    n_chunks = min(config["n_jobs"] * 4, len(feature_list))
    chunks = [feature_list[i::n_chunks] for i in range(n_chunks)]
    has_dev = samples.dev.has_X

    payloads = [
        (
            chunk,
            samples.train.X[get_versions(chunk)],
            samples.train.y,
            samples.dev.X[get_versions(chunk)] if has_dev else None,
            discretizer_min_freq,
            chunk_config,
        )
        for chunk in chunks
    ]

    with Pool(processes=n_workers) as pool:
        results = list(pool.imap_unordered(_discretize_chunk_worker, payloads))

    # copy before merging so we never mutate the caller's frame in place — the serial path returns
    # a fresh (discretizer-copied) frame regardless of ``config["copy"]``, so we match that here.
    samples.train.X = samples.train.X.copy()
    if has_dev:
        samples.dev.X = samples.dev.X.copy()

    # merge fitted features + transformed columns back into the parent frame
    for fitted_features, x_train_t, x_dev_t in results:
        for feature in fitted_features:
            features.replace_feature(feature)
        samples.train.X[x_train_t.columns] = x_train_t
        if has_dev and x_dev_t is not None:
            samples.dev.X[x_dev_t.columns] = x_dev_t

    return samples
