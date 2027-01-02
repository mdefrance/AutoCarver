import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from pytest import FixtureRequest, fixture, mark, raises
from sklearn.model_selection import StratifiedKFold

from AutoCarver import BinaryCarver
from AutoCarver.carvers.binary_carver import get_crosstab
from AutoCarver.carvers.utils.base_carver import Sample, Samples
from AutoCarver.combinations import (
    BicCombinations,
    CombinationEvaluator,
    CramervCombinations,
    KruskalCombinations,
    TschuprowtCombinations,
)
from AutoCarver.config import Constants
from AutoCarver.discretizers import ProcessingConfig
from AutoCarver.features import DatetimeFeature, Features, OrdinalFeature

pytestmark = mark.usefixtures("without_signal_test")


@fixture(params=[CramervCombinations, TschuprowtCombinations])
def evaluator(request: FixtureRequest) -> CombinationEvaluator:
    """Evaluator instance fixture, passed as combination_evaluator= to the carver."""
    return request.param()


@fixture(scope="module", params=["tschuprowt", "cramerv"])
def sort_by(request) -> str:
    """sorting measure"""
    return request.param


def test_get_crosstab_basic():
    """Test get_crosstab with basic data."""
    X = pd.DataFrame({"feature": ["A", "B", "A", "B", "C"]})
    y = pd.Series([1, 0, 1, 0, 1])
    feature = OrdinalFeature("feature", ["A", "B", "C"])
    result = get_crosstab(X, y, feature)
    expected = pd.DataFrame({0: [0, 2, 0], 1: [2, 0, 1]}, index=["A", "B", "C"])
    assert result.equals(expected)


def test_get_crosstab_with_nan():
    """Test get_crosstab with missing values."""
    X = pd.DataFrame({"feature": ["A", "B", "A", "B", None]})
    y = pd.Series([1, 0, 1, 0, 1])
    feature = OrdinalFeature("feature", ["A", "B", "C"])
    result = get_crosstab(X, y, feature)
    expected = pd.DataFrame({0: [0, 2, 0], 1: [2, 0, 0]}, index=["A", "B", "C"])
    assert result.equals(expected)


def test_get_crosstab_unordered_labels():
    """Test get_crosstab with unordered labels."""
    X = pd.DataFrame({"feature": ["A", "B", "A", "B", "C"]})
    y = pd.Series([1, 0, 1, 0, 1])
    feature = OrdinalFeature("feature", ["C", "A", "B"])
    result = get_crosstab(X, y, feature)
    expected = pd.DataFrame({0: [0, 0, 2], 1: [1, 2, 0]}, index=["C", "A", "B"])
    assert result.equals(expected)


def test_get_crosstab_missing_labels():
    """Test get_crosstab with missing labels."""
    X = pd.DataFrame({"feature": ["A", "B", "A", "B", "C"]})
    y = pd.Series([1, 0, 1, 0, 1])
    feature = OrdinalFeature("feature", ["A", "B"])
    result = get_crosstab(X, y, feature)
    expected = pd.DataFrame({0: [0, 2], 1: [2, 0]}, index=["A", "B"])
    assert result.equals(expected)


def test_get_crosstab_extra_labels():
    """Test get_crosstab with extra labels."""
    X = pd.DataFrame({"feature": ["A", "B", "A", "B", "C"]})
    y = pd.Series([1, 0, 1, 0, 1])
    feature = OrdinalFeature("feature", ["A", "B", "C", "D"])
    result = get_crosstab(X, y, feature)
    expected = pd.DataFrame({0: [0, 2, 0, 0], 1: [2, 0, 1, 0]}, index=["A", "B", "C", "D"])
    assert result.equals(expected)


def test_binary_carver_initialization():
    """Test BinaryCarver initialization."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(min_freq=0.1, max_n_mod=5, features=features)
    assert carver.min_freq == 0.1
    # half_min_freq lives on the carver — it owns the halving that's applied to
    # min_freq before discretizers are invoked; discretizers themselves use min_freq
    # directly (with a 1-row tolerance).
    assert carver.half_min_freq == 0.05
    assert carver.features.versions == features.versions
    assert carver.features is not features  # carver works on its own copy
    assert carver.config["dropna"] is True


def test_binary_carver_fit_does_not_mutate_input_features():
    """Fitting carves ``carver.features`` only: the user's Features stay raw, as after a reload.

    Selectors type features by ``is_fitted``, so a mutated input would be typed qualitative
    before a save/load but quantitative after it.
    """
    features = Features(categoricals=["feature1"], numericals=["feature3"])
    X = pd.DataFrame({"feature1": ["A", "B", "A", "C"] * 25, "feature3": [1, 2, 3, 4] * 25})
    y = pd.Series([0, 1, 0, 1] * 25)

    carver = BinaryCarver(features=features, min_freq=0.1, max_n_mod=5)
    carver.fit(X, y)

    assert all(feature.is_fitted for feature in carver.features)
    assert not any(feature.is_fitted for feature in features)


def test_binary_carver_selection_consistent_after_reload(tmp_path: Path):
    """Selecting on ``carver.features`` uses the same measures before and after save/load."""
    from AutoCarver.selectors import ClassificationSelector

    features = Features(categoricals=["feature1"], numericals=["feature3"])
    X = pd.DataFrame({"feature1": ["A", "B", "A", "C"] * 25, "feature3": [1, 2, 3, 4] * 25})
    y = pd.Series([0, 1, 0, 1] * 25)

    carver = BinaryCarver(features=features, min_freq=0.1, max_n_mod=5)
    x_carved = carver.fit_transform(X, y)
    carver.save(tmp_path / "carver.json")
    loaded_carver = BinaryCarver.load(tmp_path / "carver.json")

    def measures_used(selected_features: Features) -> dict[str, list[str]]:
        ClassificationSelector(features=selected_features).fit(x_carved, y)
        return {feature.version: sorted(feature.measures) for feature in selected_features}

    assert measures_used(carver.features) == measures_used(loaded_carver.features)
    assert isinstance(carver.combination_evaluator, BicCombinations)
    assert carver.max_n_mod == 5

    max_n_mod = 8
    carver = BinaryCarver(
        min_freq=0.1,
        features=features,
        max_n_mod=max_n_mod,
        combination_evaluator=TschuprowtCombinations(),
    )
    assert isinstance(carver.combination_evaluator, TschuprowtCombinations)
    assert carver.max_n_mod == max_n_mod

    carver = BinaryCarver(
        min_freq=0.1,
        features=features,
        max_n_mod=max_n_mod,
        combination_evaluator=CramervCombinations(),
    )
    assert isinstance(carver.combination_evaluator, CramervCombinations)
    assert carver.max_n_mod == max_n_mod

    with raises(ValueError):
        BinaryCarver(
            min_freq=0.1,
            features=features,
            max_n_mod=max_n_mod,
            combination_evaluator=KruskalCombinations(),
        )


def test_binary_carver_prepare_samples(evaluator: CombinationEvaluator):
    """Test BinaryCarver _prepare_samples method."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(min_freq=0.1, max_n_mod=5, features=features, combination_evaluator=evaluator)
    X = pd.DataFrame({"feature1": ["A", "B", "A"], "feature2": ["low", "medium", "high"], "feature3": [1, 2, 3]})

    # with wrong target
    y = pd.Series([0, 1, 2])
    samples = Samples(train=Sample(X, y))

    with raises(ValueError):
        carver._prepare_samples(samples)

    # with right target
    y = pd.Series([0, 1, 0])
    samples = Samples(train=Sample(X, y))

    prepared_samples = carver._prepare_samples(samples)
    assert isinstance(prepared_samples, Samples)


def test_binary_carver_aggregator(evaluator: CombinationEvaluator):
    """Test BinaryCarver _aggregator method."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(min_freq=0.1, max_n_mod=5, features=features, combination_evaluator=evaluator)
    X = pd.DataFrame({"feature1": ["A", "B", "A"], "feature2": ["low", "medium", "high"], "feature3": [1, 2, 3]})
    y = pd.Series([0, 1, 0])
    xtabs = carver._aggregator(X, y)
    print(xtabs)

    expected = {
        "feature1": pd.DataFrame({0: [2, 0], 1: [0, 1]}, index=["A", "B"]),
        "feature2": pd.DataFrame({0: [1, 0, 1], 1: [0, 1, 0]}, index=["low", "medium", "high"]),
        "feature3": pd.DataFrame({0: [1, 0, 1], 1: [0, 1, 0]}, index=[1, 2, 3]),
    }
    assert isinstance(xtabs, dict)
    assert "feature1" in xtabs
    assert "feature2" in xtabs
    assert "feature3" in xtabs
    for feature in features.names:
        assert all(xtabs[feature].index == expected[feature].index)
        assert (xtabs[feature].values == expected[feature].values).all()


def test_carve_feature_with_best_combination(evaluator):
    """Test BinaryCarver _carve_feature method."""

    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    X = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        }
    )
    y = pd.Series([0, 1, 0, 1])
    samples = Samples(train=Sample(X, y))

    # initializing carver
    carver = BinaryCarver(
        features=features,
        min_freq=0.1,
        max_n_mod=5,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, verbose=False),
    )
    carver._prepare_samples(samples)

    # getting aggregated data
    xaggs = carver._aggregator(**samples.train)
    xaggs_dev = carver._aggregator(**samples.dev)

    # carving a feature
    feature = carver.features[0]
    carver._carve_feature(feature, xaggs, xaggs_dev, "1/1")
    print(feature.content)
    assert feature in carver.features
    assert feature.content == {"A": ["A"], "B": ["C", "B"]}

    # carving a feature
    feature = carver.features[1]
    carver._carve_feature(feature, xaggs, xaggs_dev, "1/1")
    print(feature.content)
    assert feature in carver.features
    # n=4: the bias-corrected V/T (Bergsma 2013) keep 2 groups, not 3
    assert feature.content == {"low": ["low"], "medium": ["high", "medium"]}

    # carving a feature
    feature = carver.features[2]
    carver._carve_feature(feature, xaggs, xaggs_dev, "1/1")
    print(feature.content)
    assert feature in carver.features
    assert feature.content == {
        1.0: [1.0],
        float("inf"): ["__NAN__", 2.0, 3.0, float("inf")],
    }


def test_carve_feature_without_best_combination(evaluator: CombinationEvaluator):
    """Test _carve_feature method without best combination."""

    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    # n=12 so each singleton (1/12) falls below the carver-halved rare floor (0.45 − 1/12).
    X = pd.DataFrame(
        {
            "feature1": ["A", "A", "A", "A", "A", "A", "B", "C", "D", "E", "F", "G"],
            "feature2": [
                "low",
                "low",
                "low",
                "low",
                "low",
                "low",
                "medium",
                "medium",
                "high",
                "high",
                "high",
                "high",
            ],
            "feature3": [1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, float("nan")],
        }
    )
    y = pd.Series([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1])
    samples = Samples(train=Sample(X, y))

    # initializing carver
    carver = BinaryCarver(
        features=features,
        min_freq=0.9,
        max_n_mod=5,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, verbose=False),
    )
    carver._prepare_samples(samples)

    # getting aggregated data
    xaggs = carver._aggregator(**samples.train)
    xaggs_dev = carver._aggregator(**samples.dev)

    # carving a feature
    feature = carver.features[0]
    carver._carve_feature(feature, xaggs, xaggs_dev, "1/1")
    print(feature.content)
    assert feature not in carver.features
    # main intent: rare modalities collapsed into __OTHER__ and feature got dropped.
    assert feature.has_default
    assert feature.content["A"] == ["A"]


def _cv_dataset():
    """Deterministic dataset: one signal feature + one noisy feature."""
    import numpy as np

    rng = np.random.default_rng(0)
    n = 600
    # strong, stable signal across the whole sample
    signal = rng.choice(["A", "B", "C"], size=n)
    base_rate = {"A": 0.15, "B": 0.5, "C": 0.85}
    p = np.array([base_rate[s] for s in signal])
    # a pure-noise feature (no real association with y)
    noise = rng.choice(["x", "y", "z", "w"], size=n)
    y = pd.Series((rng.random(n) < p).astype(int), name="target")
    X = pd.DataFrame({"signal": signal, "noise": noise})
    return X, y


def _dropped_names(carver):
    return {str(f) for f in carver.dropped_features}


def test_fit_cv_runs_and_keeps_signal(evaluator):
    """``fit(cv=...)`` runs end to end and keeps a genuinely robust feature."""
    X, y = _cv_dataset()
    carver = BinaryCarver(
        features=Features(categoricals=["signal", "noise"]),
        min_freq=0.1,
        max_n_mod=4,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, verbose=False),
    )
    carver.fit(X, y, cv=4)

    # the stable signal survives every fold and is actually carved into buckets
    assert "signal" in carver.features
    assert len(carver.features("signal").content) > 1


def test_fit_cv_drops_superset_of_no_cv(evaluator):
    """CV only adds robustness vetoes, so it drops a superset of the no-CV run."""
    X, y = _cv_dataset()

    def fit(cv):
        carver = BinaryCarver(
            features=Features(categoricals=["signal", "noise"]),
            min_freq=0.1,
            max_n_mod=4,
            combination_evaluator=type(evaluator)(),
            config=ProcessingConfig(dropna=True, verbose=False),
        )
        carver.fit(X.copy(), y, cv=cv)
        return _dropped_names(carver)

    dropped_no_cv = fit(0)
    dropped_cv = fit(4)

    assert dropped_no_cv <= dropped_cv


def test_fit_cv_zero_matches_omitted_cv(evaluator):
    """``cv=0`` (the default) behaves identically to omitting ``cv`` entirely."""
    X, y = _cv_dataset()

    def fit(**kwargs):
        carver = BinaryCarver(
            features=Features(categoricals=["signal", "noise"]),
            min_freq=0.1,
            max_n_mod=4,
            combination_evaluator=type(evaluator)(),
            config=ProcessingConfig(dropna=True, verbose=False),
        )
        carver.fit(X.copy(), y, **kwargs)
        return {feature.version: feature.content for feature in carver.features}

    assert fit(cv=0) == fit()


def test_fit_cv_one_raises(evaluator):
    """``cv=1`` isn't enough splits for k-fold cross-validation — sklearn raises."""
    X, y = _cv_dataset()
    carver = BinaryCarver(
        features=Features(categoricals=["signal", "noise"]),
        min_freq=0.1,
        max_n_mod=4,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, verbose=False),
    )
    with raises(ValueError):
        carver.fit(X, y, cv=1)


def test_fit_cv_splitter_instance_runs(evaluator):
    """A scikit-learn cross-validator instance is used as-is."""
    X, y = _cv_dataset()
    carver = BinaryCarver(
        features=Features(categoricals=["signal", "noise"]),
        min_freq=0.1,
        max_n_mod=4,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, verbose=False),
    )
    carver.fit(X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0))

    assert "signal" in carver.features


def test_fit_cv_explicit_index_pairs_runs(evaluator):
    """An explicit iterable of positional ``(train_idx, test_idx)`` pairs is wrapped as-is."""
    X, y = _cv_dataset()
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, y))
    carver = BinaryCarver(
        features=Features(categoricals=["signal", "noise"]),
        min_freq=0.1,
        max_n_mod=4,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, verbose=False),
    )
    carver.fit(X, y, cv=folds)

    assert "signal" in carver.features


def test_fit_cv_parallel_matches_serial(evaluator):
    """cv folds survive pickling to worker processes: ``n_jobs=2`` drops the same features as serial."""
    X, y = _cv_dataset()

    def fit(n_jobs):
        carver = BinaryCarver(
            features=Features(categoricals=["signal", "noise"]),
            min_freq=0.1,
            max_n_mod=4,
            combination_evaluator=type(evaluator)(),
            config=ProcessingConfig(dropna=True, verbose=False, n_jobs=n_jobs),
        )
        carver.fit(X.copy(), y, cv=3)
        return _dropped_names(carver)

    assert fit(n_jobs=1) == fit(n_jobs=2)


def test_fit_with_best_combination(evaluator):
    """Test BinaryCarver fit method with best combination."""

    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    X = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        }
    )
    y = pd.Series([0, 1, 0, 1])

    # initializing carver
    carver = BinaryCarver(
        features=features,
        min_freq=0.1,
        max_n_mod=5,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, verbose=False),
    )

    # fitting carver
    carver.fit(X, y)

    feature = carver.features[0]
    print(feature.content)
    assert feature in carver.features
    assert feature.content == {"A": ["A"], "B": ["C", "B"]}

    # carving a feature
    feature = carver.features[1]
    print(feature.content)
    assert feature in carver.features
    # n=4: the bias-corrected V/T (Bergsma 2013) keep 2 groups, not 3
    assert feature.content == {"low": ["low"], "medium": ["high", "medium"]}

    # carving a feature
    feature = carver.features[2]
    print(feature.content)
    assert feature in carver.features
    assert feature.content == {
        1.0: [1.0],
        float("inf"): ["__NAN__", 2.0, 3.0, float("inf")],
    }


def test_quantitative_carving_is_label_independent(evaluator, monkeypatch):
    """Carving must not depend on the cosmetic quantile label strings.

    Grouping order is derived from ordinal modality positions, not from the
    leader-label text, so swapping ``format_quantiles`` for labels that sort in
    a different order must leave ``feature.content`` (keyed by values, not
    labels) byte-identical.
    """
    import AutoCarver.features.quantitatives.quantitative_feature as qf

    def carve():
        features = Features(
            categoricals=["feature1"],
            ordinals={"feature2": ["low", "medium", "high"]},
            numericals=["feature3"],
        )
        X = pd.DataFrame(
            {
                "feature1": ["A", "B", "A", "C"],
                "feature2": ["low", "medium", "high", "high"],
                "feature3": [1, 2, 3, float("nan")],
            }
        )
        y = pd.Series([0, 1, 0, 1])
        carver = BinaryCarver(
            features=features,
            min_freq=0.1,
            max_n_mod=5,
            combination_evaluator=evaluator,
            config=ProcessingConfig(dropna=True, verbose=False),
        )
        carver.fit(X, y)
        return {str(k): v for k, v in features[2].content.items()}

    reference = carve()

    # labels whose lexicographic order is reversed vs the value order
    def scrambled(a_list):
        n = len(a_list) + 1
        return [f"{n - i:04d}~zzz" for i in range(n)]

    monkeypatch.setattr(qf, "format_quantiles", scrambled)
    assert carve() == reference


def test_fit_without_best_combination(evaluator: CombinationEvaluator):
    """Test BinaryCarver fit method without best combination."""

    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    X = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        }
    )
    y = pd.Series([0, 1, 0, 1])

    # initializing carver
    carver = BinaryCarver(
        features=features,
        min_freq=0.9,
        max_n_mod=5,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, verbose=False),
    )

    # fitting carver
    carver.fit(X, y)

    # carving a feature
    assert len(carver.features) == 0


def test_binary_carver_fit_transform_with_small_data_not_ordinal(evaluator: CombinationEvaluator):
    """Test BinaryCarver fit_transform method."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(
        min_freq=0.1,
        max_n_mod=5,
        features=features,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, ordinal_encoding=False, copy=False),
    )
    idx = ["a", "b", "c", "d"]
    X = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        },
        index=idx,
    )
    y = pd.Series([0, 1, 0, 1], index=idx)
    X_transformed = carver.fit_transform(X, y)

    print(carver.features("feature1").content)
    print(X_transformed)
    # On this n=4 sample the bias-corrected V/T (Bergsma 2013) find no evidence for a
    # third group: feature2 and feature3 carve to two buckets; NaN folds into (1, inf).
    expected = pd.DataFrame(
        {
            "feature1": ["A", "B, C", "A", "B, C"],
            "feature2": ["low", "medium to high", "medium to high", "medium to high"],
            "feature3": [
                "(-inf, 1.0e+00]",
                "(1.0e+00, inf), __NAN__",
                "(1.0e+00, inf), __NAN__",
                "(1.0e+00, inf), __NAN__",
            ],
        },
        index=idx,
    )
    assert isinstance(X_transformed, pd.DataFrame)
    assert all(X_transformed.index == expected.index)
    assert all(X_transformed.index == X.index)
    assert all(X_transformed.columns == expected.columns)
    assert all(X.columns == expected.columns)
    print(
        "X values",
        X.values,
        "\n\nX transfor",
        X_transformed.values,
        "\n",
        (X.values == expected.values),
        "\n",
        (X_transformed.values == expected.values),
    )
    assert X.equals(expected)
    assert X_transformed.equals(expected)


def test_binary_carver_fit_transform_with_small_data_ordinal(evaluator: CombinationEvaluator):
    """Test BinaryCarver fit_transform method."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(
        min_freq=0.1,
        max_n_mod=5,
        features=features,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, ordinal_encoding=True, copy=False),
    )
    idx = ["a", "b", "c", "d"]
    X = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        },
        index=idx,
    )
    y = pd.Series([0, 1, 0, 1], index=idx)
    X_transformed = carver.fit_transform(X, y)

    print(carver.features("feature1").content)
    print(X_transformed)
    expected = pd.DataFrame(
        {
            "feature1": [0, 1, 0, 1],
            # bias-corrected V/T on n=4: two buckets for feature2 and feature3, NaN in the upper one
            "feature2": [0, 1, 1, 1],
            "feature3": [0, 1, 1, 1],
        },
        index=idx,
    )
    assert isinstance(X_transformed, pd.DataFrame)
    assert all(X_transformed.index == expected.index)
    assert all(X_transformed.index == X.index)
    assert all(X_transformed.columns == expected.columns)
    assert all(X.columns == expected.columns)
    print(
        "X values",
        X.values,
        "\n\nX transfor",
        X_transformed.values,
        "\n",
        (X.values == expected.values),
        "\n",
        (X_transformed.values == expected.values),
    )
    pd.testing.assert_frame_equal(X, expected, check_dtype=False)
    pd.testing.assert_frame_equal(X_transformed, expected, check_dtype=False)


def test_binary_carver_fit_transform_with_large_data(evaluator: CombinationEvaluator):
    """Test BinaryCarver fit_transform method."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(
        min_freq=0.1,
        max_n_mod=5,
        features=features,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, ordinal_encoding=False, copy=False),
    )
    idx = [
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
    ]  # , "r", "s", "t", "u", "v"]
    X = pd.DataFrame(
        {
            "feature1": [
                "A",
                "B",
                "A",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
                "C",
            ],
            "feature2": [
                "low",
                "medium",
                "high",
                "high",
                "low",
                "low",
                "low",
                "low",
                "low",
                "low",
                "high",
                "low",
                "low",
                "low",
                "low",
                "low",
                "low",
            ],
            "feature3": [1, 2, 3, float("nan"), 3, 1, 2, 3, 1, 2, float("nan"), 3, 1, 2, 3, 1, 2],
        },
        index=idx,
    )
    y = pd.Series([0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1], index=idx)
    X_transformed = carver.fit_transform(X, y)

    print(carver.features("feature1").content)
    print(X_transformed)
    # n=17: the bias-corrected V/T (Bergsma 2013) keep 2 groups per feature; "B" (1 row)
    # joins "C", "medium" (1 row) joins "low", and NaN folds into (-inf, 2].
    expected = pd.DataFrame(
        {
            "feature1": ["A", "B, C", "A"] + ["B, C"] * 14,
            "feature2": [
                "low to medium",
                "low to medium",
                "high",
                "high",
                "low to medium",
                "low to medium",
                "low to medium",
                "low to medium",
                "low to medium",
                "low to medium",
                "high",
                "low to medium",
                "low to medium",
                "low to medium",
                "low to medium",
                "low to medium",
                "low to medium",
            ],
            "feature3": [
                "(-inf, 2.0e+00], __NAN__",
                "(-inf, 2.0e+00], __NAN__",
                "(2.0e+00, inf)",
                "(-inf, 2.0e+00], __NAN__",
                "(2.0e+00, inf)",
                "(-inf, 2.0e+00], __NAN__",
                "(-inf, 2.0e+00], __NAN__",
                "(2.0e+00, inf)",
                "(-inf, 2.0e+00], __NAN__",
                "(-inf, 2.0e+00], __NAN__",
                "(-inf, 2.0e+00], __NAN__",
                "(2.0e+00, inf)",
                "(-inf, 2.0e+00], __NAN__",
                "(-inf, 2.0e+00], __NAN__",
                "(2.0e+00, inf)",
                "(-inf, 2.0e+00], __NAN__",
                "(-inf, 2.0e+00], __NAN__",
            ],
        },
        index=idx,
    )
    assert isinstance(X_transformed, pd.DataFrame)
    assert all(X_transformed.index == expected.index)
    assert all(X_transformed.index == X.index)
    assert all(X_transformed.columns == expected.columns)
    assert all(X.columns == expected.columns)
    print(
        "X values",
        X.values,
        "\n\nX transfor",
        X_transformed.values,
        "\n",
        (X.values == expected.values),
    )
    assert X.equals(expected)
    assert X_transformed.equals(expected)


def test_binary_carver_fit_transform_with_target_only_nan(evaluator: CombinationEvaluator):
    """Test BinaryCarver fit_transform method."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(
        min_freq=0.1,
        max_n_mod=5,
        features=features,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, ordinal_encoding=False, copy=False),
    )
    idx = ["a", "b", "c", "d"]
    X = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        },
        index=idx,
    )
    y = pd.Series([0, 0, 0, 1], index=idx)
    X_transformed = carver.fit_transform(X, y)

    print(carver.features("feature1").content)
    print(X_transformed)
    # Here only NaN-ness predicts y (y=1 sits on the NaN row), so the numeric
    # values carry no signal: feature3 keeps the observed rows in one ``(-inf, 3]``
    # bin and the NaN row apart (its bucket also covers the empty ``(3, inf)``).
    expected = pd.DataFrame(
        {
            "feature1": ["A, B", "A, B", "A, B", "C"],
            "feature2": ["low to medium", "low to medium", "high", "high"],
            "feature3": [
                "(-inf, 3.0e+00]",
                "(-inf, 3.0e+00]",
                "(-inf, 3.0e+00]",
                "(3.0e+00, inf), __NAN__",
            ],
        },
        index=idx,
    )
    assert isinstance(X_transformed, pd.DataFrame)
    assert all(X_transformed.index == expected.index)
    assert all(X_transformed.index == X.index)
    assert all(X_transformed.columns == expected.columns)
    assert all(X.columns == expected.columns)
    print(
        X.values,
        "\n",
        expected.values,
        "\n",
        X_transformed.values,
        "\n",
        (X.values == expected.values),
    )
    assert X.equals(expected)
    assert X_transformed.equals(expected)


def test_binary_carver_fit_transform_with_wrong_dev(evaluator: CombinationEvaluator):
    """Test BinaryCarver fit_transform method."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(
        min_freq=0.1,
        max_n_mod=5,
        features=features,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, ordinal_encoding=True, copy=False),
    )
    idx = ["a", "b", "c", "d"]
    X = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        },
        index=idx,
    )
    y = pd.Series([0, 1, 0, 1], index=idx)
    X_dev = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        },
        index=idx,
    )
    y_dev = pd.Series([1, 0, 1, 0], index=idx)
    X_transformed = carver.fit_transform(X, y, X_dev=X_dev, y_dev=y_dev)

    # rank-inversion between train and dev → categorical/ordinal features get
    # dropped. The quantitative feature can still find a single-bucket viable
    # carving (trivially distinct rates pass when there is only one modality)
    # so its column survives in encoded form. The categorical/ordinal features
    # are dropped from the carver and from the transformed DataFrame's logic
    # (raw values left in place).
    assert isinstance(X_transformed, pd.DataFrame)
    assert all(X_transformed.index == X.index)
    assert "feature1" not in {f.name for f in carver.features}
    assert "feature2" not in {f.name for f in carver.features}


def test_binary_carver_save_load(tmp_path: Path, evaluator: CombinationEvaluator):
    """Test BinaryCarver save and load methods."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(min_freq=0.1, max_n_mod=5, features=features, combination_evaluator=evaluator)
    carver_file = tmp_path / "binary_carver.json"
    carver.save(carver_file)
    loaded_carver = BinaryCarver.load(carver_file)
    assert carver.min_freq == loaded_carver.min_freq
    for feature in carver.features:
        assert feature in loaded_carver.features
        assert feature.content == loaded_carver.features[feature.name].content
    assert carver.config["dropna"] == loaded_carver.config["dropna"]
    assert carver.config["verbose"] == loaded_carver.config["verbose"]
    assert carver.config["copy"] == loaded_carver.config["copy"]
    assert carver.combination_evaluator.__class__ == loaded_carver.combination_evaluator.__class__
    assert carver.max_n_mod == loaded_carver.max_n_mod
    assert carver.combination_evaluator.sort_by == loaded_carver.combination_evaluator.sort_by
    assert carver.combination_evaluator.verbose == loaded_carver.combination_evaluator.verbose


def test_binary_carver_save_load_str_path(tmp_path: Path):
    """save/load accept a plain str path, not only a pathlib.Path."""
    features = Features(categoricals=["feature1"], numericals=["feature3"])
    X = pd.DataFrame({"feature1": ["A", "B", "A", "C"] * 25, "feature3": [1, 2, 3, 4] * 25})
    y = pd.Series([0, 1, 0, 1] * 25)

    carver = BinaryCarver(features=features, min_freq=0.1, max_n_mod=5)
    carver.fit(X, y)
    carver_file = str(tmp_path / "c.json")
    carver.save(carver_file)
    loaded_carver = BinaryCarver.load(carver_file)

    pd.testing.assert_frame_equal(carver.transform(X), loaded_carver.transform(X))


def test_binary_carver_verbose_woe_fit(capsys):
    """The verbose raw-distribution print computes woe before the search: the carver fits the ratio first."""
    from AutoCarver.combinations.binary.binary_target_rates import Woe

    features = Features(categoricals=["feature1"], numericals=["feature3"])
    X = pd.DataFrame({"feature1": ["A", "B", "A", "C"] * 25, "feature3": [1, 2, 3, 4] * 25})
    y = pd.Series([0, 1, 0, 1] * 25)
    carver = BinaryCarver(
        features=features,
        min_freq=0.1,
        max_n_mod=5,
        combination_evaluator=TschuprowtCombinations(target_rate=Woe()),
        config=ProcessingConfig(verbose=True),
    )
    carver.fit(X, y)
    assert "Raw distribution" in capsys.readouterr().out


def test_binary_carver_save_load_keeps_config(tmp_path: Path):
    """Non-default min_freq_alpha / dp_escalate / rescue_rare survive save/load."""
    features = Features(categoricals=["feature1"], numericals=["feature3"])
    config = ProcessingConfig(min_freq_alpha=0.01, dp_escalate=True, rescue_rare=False)
    carver = BinaryCarver(features=features, min_freq=0.1, max_n_mod=5, config=config)
    carver.save(tmp_path / "c.json")
    loaded_carver = BinaryCarver.load(tmp_path / "c.json")

    assert loaded_carver.config["min_freq_alpha"] == 0.01
    assert loaded_carver.config["dp_escalate"] is True
    assert loaded_carver.config["rescue_rare"] is False


def test_binary_carver_load_file_without_new_config_keys(tmp_path: Path):
    """A JSON saved before dp_escalate / y_level_scores / target_rate_params existed still loads."""
    features = Features(categoricals=["feature1"], numericals=["feature3"])
    X = pd.DataFrame({"feature1": ["A", "B", "A", "C"] * 25, "feature3": [1, 2, 3, 4] * 25})
    y = pd.Series([0, 1, 0, 1] * 25)
    carver = BinaryCarver(features=features, min_freq=0.1, max_n_mod=5)
    carver.fit(X, y)
    carver_file = tmp_path / "c.json"
    carver.save(carver_file)

    data = json.loads(carver_file.read_text(encoding="utf-8"))
    for key in ("dp_escalate", "y_level_scores", "min_freq_alpha"):
        del data["config"][key]
    del data["combination_evaluator"]["target_rate_params"]
    carver_file.write_text(json.dumps(data), encoding="utf-8")
    loaded_carver = BinaryCarver.load(carver_file)

    assert loaded_carver.config["dp_escalate"] is False
    assert loaded_carver.config["y_level_scores"] is None
    assert loaded_carver.config["min_freq_alpha"] == 0.05  # the default
    pd.testing.assert_frame_equal(carver.transform(X), loaded_carver.transform(X))


def test_binary_carver_ordinal_encoding_round_trip(tmp_path: Path, evaluator: CombinationEvaluator):
    """ordinal_encoding=True must survive save/load and yield numeric (XGBoost-ready) dtypes."""
    features = Features(
        categoricals=["feature1"],
        ordinals={"feature2": ["low", "medium", "high"]},
        numericals=["feature3"],
    )
    carver = BinaryCarver(
        min_freq=0.1,
        max_n_mod=5,
        features=features,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, ordinal_encoding=True, copy=True),
    )
    idx = ["a", "b", "c", "d"]
    X = pd.DataFrame(
        {
            "feature1": ["A", "B", "A", "C"],
            "feature2": ["low", "medium", "high", "high"],
            "feature3": [1, 2, 3, float("nan")],
        },
        index=idx,
    )
    y = pd.Series([0, 1, 0, 1], index=idx)
    carver.fit(X.copy(), y)

    # in-memory transform: every column must be numeric (ordinal-encoded), not object
    train_out = carver.transform(X.copy())
    for col in train_out.columns:
        assert is_numeric_dtype(train_out[col]), f"{col} not numeric in-memory: {train_out[col].dtype}"

    # round-trip through JSON
    carver_file = tmp_path / "binary_carver_ordinal.json"
    carver.save(carver_file)
    loaded = BinaryCarver.load(carver_file)

    # collection-level flag must stay consistent with per-feature state
    assert loaded.features.ordinal_encoding is True
    assert all(feature.ordinal_encoding for feature in loaded.features)

    # loaded transform must match in-memory transform AND stay numeric
    dev_out = loaded.transform(X.copy())
    for col in dev_out.columns:
        assert is_numeric_dtype(dev_out[col]), f"{col} not numeric after load: {dev_out[col].dtype}"
    pd.testing.assert_frame_equal(dev_out, train_out, check_dtype=True)


def test_binary_carver_end_to_end_with_datetime(tmp_path: Path, evaluator: CombinationEvaluator):
    """End-to-end BinaryCarver on a datetime feature: fit, transform, save/load, re-transform."""
    n = 60
    idx = list(range(n))
    dates = pd.date_range("2020-01-01", periods=n, freq="D").tolist()
    dates[7] = pd.NaT  # a missing datetime
    X = pd.DataFrame({"signup": dates, "cat": ["A", "B"] * (n // 2)}, index=idx)

    # target correlated with how late the signup date is (earlier -> 0, later -> 1)
    y = pd.Series([0 if i < n // 2 else 1 for i in range(n)], index=idx)

    features = Features(categoricals=["cat"], datetimes=[("signup", "2020-01-01")])
    carver = BinaryCarver(
        min_freq=0.2,
        max_n_mod=4,
        features=features,
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, copy=True),
    )
    X_transformed = carver.fit_transform(X, y)

    # the datetime feature is recognized as such, fitted, and carved into buckets
    signup = carver.features("signup__ref=2020-01-01")
    assert isinstance(signup, DatetimeFeature)
    assert signup.reference_date == "2020-01-01"
    assert signup.is_fitted and signup.has_nan
    assert len(X_transformed) == n

    # transformed datetime column only contains learned bucket labels
    assert set(X_transformed["signup__ref=2020-01-01"].dropna().unique()).issubset(set(signup.labels))

    # save / load preserves the DatetimeFeature (type + reference_date + carved buckets)
    carver_file = tmp_path / "binary_carver_datetime.json"
    carver.save(carver_file)
    loaded = BinaryCarver.load(carver_file)
    loaded_signup = loaded.features("signup__ref=2020-01-01")
    assert isinstance(loaded_signup, DatetimeFeature)
    assert loaded_signup.reference_date == "2020-01-01"
    assert loaded_signup.content == signup.content

    # the loaded carver transforms fresh raw datetimes identically
    assert loaded.transform(X).equals(carver.transform(X))


def test_binary_carver_datetime_reference_alternatives(tmp_path: Path, evaluator: CombinationEvaluator):
    """BinaryCarver on one datetime column with two references: fit, save/load, re-transform."""
    n = 60
    idx = list(range(n))
    dates = pd.date_range("2020-01-01", periods=n, freq="D").tolist()
    dates[7] = pd.NaT
    X = pd.DataFrame({"d": dates, "ref": [pd.Timestamp("2019-06-01")] * n}, index=idx)
    y = pd.Series([0 if i < n // 2 else 1 for i in range(n)], index=idx)

    carver = BinaryCarver(
        min_freq=0.2,
        max_n_mod=4,
        features=Features(datetimes=[("d", "2020-01-01"), ("d", "ref")]),
        combination_evaluator=evaluator,
        config=ProcessingConfig(dropna=True, copy=True),
    )
    carver.fit_transform(X, y)
    assert carver.features.versions == ["d__ref=2020-01-01", "d__ref=ref"]

    carver_file = tmp_path / "binary_carver_datetime_alternatives.json"
    carver.save(carver_file)
    loaded = BinaryCarver.load(carver_file)
    assert loaded.features.versions == carver.features.versions
    assert loaded.transform(X).equals(carver.transform(X))


def _fit_binary_carver(
    x_train: pd.DataFrame,
    x_dev_1: pd.DataFrame,
    qualitative_features: list[str],
    quantitative_features: list[str],
    values_orders: dict[str, list[str]],
    chained_features: list[str],
    level0_to_level1: dict[str, list[str]],
    level1_to_level2: dict[str, list[str]],
    evaluator: CombinationEvaluator,
    *,
    ordinal_encoding: bool = False,
    dropna: bool = True,
    copy: bool = True,
    min_freq: float = 0.1,
) -> tuple[BinaryCarver, pd.DataFrame, pd.DataFrame, Features]:
    """Build features, fit BinaryCarver, transform train and dev.

    Common setup factored out of the original mega-test; each focused test below
    calls it with only the parameter combinations it actually exercises.
    """
    features = Features(
        categoricals=qualitative_features,
        ordinals=values_orders,
        numericals=quantitative_features,
    )
    for feature_name in ["nan", "ones", "ones_nan"]:
        features.remove(feature_name)

    # (chained_features / level0_to_level1 / level1_to_level2 are retained as parameters for
    # fixture compatibility; rare-modality rollup is now handled inside the carver pipeline.)
    auto_carver = BinaryCarver(
        min_freq=min_freq,
        max_n_mod=4,
        combination_evaluator=evaluator,
        features=features,
        config=ProcessingConfig(dropna=dropna, ordinal_encoding=ordinal_encoding, copy=copy, verbose=False),
    )
    x_discretized = auto_carver.fit_transform(
        x_train,
        x_train["binary_target"],
        X_dev=x_dev_1,
        y_dev=x_dev_1["binary_target"],
    )
    x_dev_discretized = auto_carver.transform(x_dev_1)
    return auto_carver, x_discretized, x_dev_discretized, auto_carver.features


def test_binary_carver_uneligible_features_raises(
    x_train: pd.DataFrame,
    x_dev_1: pd.DataFrame,
    quantitative_features: list[str],
    qualitative_features: list[str],
    values_orders: dict[str, list[str]],
    evaluator: CombinationEvaluator,
) -> None:
    """ValueError when features contain uneligible columns ("nan"/"ones"/"ones_nan")."""
    features = Features(
        categoricals=qualitative_features,
        ordinals=values_orders,
        numericals=quantitative_features,
    )
    with raises(ValueError):
        auto_carver = BinaryCarver(
            min_freq=0.1,
            max_n_mod=4,
            combination_evaluator=evaluator,
            features=features,
            config=ProcessingConfig(verbose=False),
        )
        auto_carver.fit_transform(
            x_train,
            x_train["binary_target"],
            X_dev=x_dev_1,
            y_dev=x_dev_1["binary_target"],
        )
        auto_carver.transform(x_dev_1)


def test_binary_carver_end_to_end_invariants(
    x_train: pd.DataFrame,
    x_dev_1: pd.DataFrame,
    quantitative_features: list[str],
    qualitative_features: list[str],
    values_orders: dict[str, list[str]],
    chained_features: list[str],
    level0_to_level1: dict[str, list[str]],
    level1_to_level2: dict[str, list[str]],
    evaluator: CombinationEvaluator,
    dropna: bool,
) -> None:
    """Modality counts, NaN handling, train/dev robustness, value preservation."""
    raw_x_train = x_train.copy()
    target = "binary_target"
    auto_carver, x_discretized, x_dev_discretized, features = _fit_binary_carver(
        x_train,
        x_dev_1,
        qualitative_features,
        quantitative_features,
        values_orders,
        chained_features,
        level0_to_level1,
        level1_to_level2,
        evaluator,
        dropna=dropna,
    )
    feature_names = features.names

    # max_n_mod respected on train + dev
    assert all(x_discretized[feature_names].nunique() <= auto_carver.max_n_mod), (
        "Too many buckets after carving of train sample"
    )
    assert all(x_dev_discretized[feature_names].nunique() <= auto_carver.max_n_mod), (
        "Too many buckets after carving of test sample"
    )

    # NaN handling matches dropna
    if not dropna:
        assert all(raw_x_train[feature_names].isna().mean() == x_discretized[feature_names].isna().mean()), (
            "Some Nans are being dropped (grouped) or more nans than expected"
        )
    else:
        assert all(x_discretized[feature_names].isna().mean() == 0), "Some Nans are not dropped (grouped)"

    # train/dev modality counts match
    assert all(x_discretized[feature_names].nunique() == x_dev_discretized[feature_names].nunique()), (
        "More buckets in train or test samples"
    )

    # robustness: same modalities show up in train and dev per feature
    for feature in feature_names:
        train_target_rate = x_discretized.groupby(feature)[target].mean().sort_values()
        dev_target_rate = x_dev_discretized.groupby(feature)[target].mean().sort_values()
        assert all(train_target_rate.index == dev_target_rate.index), (
            f"Not robust feature {feature} was not dropped, or robustness test not working"
        )

    # all initial qualitative values still present in carved values
    for feature in features.qualitatives:
        fitted_values = feature.values.values
        init_values = raw_x_train[feature.name].fillna(feature.nan).unique()
        if not dropna:
            init_values = [value for value in init_values if value != feature.nan]
        assert all(value in fitted_values for value in init_values), (
            f"Missing value in output! Some values have been dropped for qualitative feature: {feature.name}"
        )


def test_binary_carver_copy_semantics(
    x_train: pd.DataFrame,
    x_dev_1: pd.DataFrame,
    quantitative_features: list[str],
    qualitative_features: list[str],
    values_orders: dict[str, list[str]],
    chained_features: list[str],
    level0_to_level1: dict[str, list[str]],
    level1_to_level2: dict[str, list[str]],
    copy: bool,
) -> None:
    """copy=True returns a new DataFrame; copy=False mutates the input in place."""
    auto_carver, x_discretized, _, features = _fit_binary_carver(
        x_train,
        x_dev_1,
        qualitative_features,
        quantitative_features,
        values_orders,
        chained_features,
        level0_to_level1,
        level1_to_level2,
        CramervCombinations(),
        copy=copy,
    )
    feature_names = features.names
    if copy:
        assert any(
            x_discretized[feature_names].fillna(Constants.NAN) != x_train[feature_names].fillna(Constants.NAN)
        ), "Not applied discretization inplace correctly"
    else:
        assert all(
            x_discretized[feature_names].fillna(Constants.NAN) == x_train[feature_names].fillna(Constants.NAN)
        ), "Not copied correctly"


def test_binary_carver_serialization_roundtrip(
    tmp_path: Path,
    x_train: pd.DataFrame,
    x_dev_1: pd.DataFrame,
    quantitative_features: list[str],
    qualitative_features: list[str],
    values_orders: dict[str, list[str]],
    chained_features: list[str],
    level0_to_level1: dict[str, list[str]],
    level1_to_level2: dict[str, list[str]],
    evaluator: CombinationEvaluator,
) -> None:
    """Save/load on a fitted carver preserves summary and transform output."""
    raw_x_train = x_train.copy()
    auto_carver, _, x_dev_discretized, features = _fit_binary_carver(
        x_train,
        x_dev_1,
        qualitative_features,
        quantitative_features,
        values_orders,
        chained_features,
        level0_to_level1,
        level1_to_level2,
        evaluator,
    )
    feature_names = features.names

    carver_file = tmp_path / "test.json"
    auto_carver.save(carver_file)
    loaded_carver = BinaryCarver.load(carver_file)

    assert all(loaded_carver.summary == auto_carver.summary), "Non-identical summaries when loading from JSON"
    loaded_x_train = loaded_carver.transform(raw_x_train)
    assert all(x_dev_discretized[feature_names] == loaded_x_train[loaded_carver.features.names]), (
        "Non-identical discretized values when loading from JSON"
    )


def test_binary_carver_wrong_dev_transform(
    x_train: pd.DataFrame,
    x_dev_1: pd.DataFrame,
    x_dev_wrong_1: pd.DataFrame,
    x_dev_wrong_2: pd.DataFrame,
    x_dev_wrong_3: pd.DataFrame,
    quantitative_features: list[str],
    qualitative_features: list[str],
    values_orders: dict[str, list[str]],
    chained_features: list[str],
    level0_to_level1: dict[str, list[str]],
    level1_to_level2: dict[str, list[str]],
) -> None:
    """transform on wrong-dev variants raises (or not) per has_default semantics."""
    auto_carver, _, _, _ = _fit_binary_carver(
        x_train,
        x_dev_1,
        qualitative_features,
        quantitative_features,
        values_orders,
        chained_features,
        level0_to_level1,
        level1_to_level2,
        CramervCombinations(),
    )

    # unexpected modal on a feature that has_default — does not raise
    auto_carver.transform(x_dev_wrong_1)

    # unexpected nans (even though it has_default) — raises
    with raises(ValueError):
        auto_carver.transform(x_dev_wrong_2)

    # unexpected modal on a feature that does not have default — raises
    with raises(ValueError):
        auto_carver.transform(x_dev_wrong_3)


def test_binary_carver_unknown_ordinal_values_raises(
    x_train_wrong_2: pd.DataFrame,
    values_orders: dict[str, list[str]],
) -> None:
    """fit_transform with an ordinal feature containing unknown values raises ValueError."""
    values_orders.update(
        {
            "Qualitative_Ordinal_lownan": [
                "Low+",
                "Medium-",
                "Medium",
                "Medium+",
                "High-",
                "High",
                "High+",
            ],
            "Qualitative_Ordinal_highnan": [
                "Low-",
                "Low",
                "Low+",
                "Medium-",
                "Medium",
                "Medium+",
                "High-",
                "High",
                "High+",
            ],
            "Discrete_Qualitative_highnan": ["1", "2", "3", "4", "5", "6", "7"],
        }
    )

    features = Features(ordinals=values_orders)
    for feature_name in ["nan", "ones", "ones_nan"]:
        features.remove(feature_name)

    auto_carver = BinaryCarver(
        min_freq=0.15,
        max_n_mod=5,
        combination_evaluator=CramervCombinations(),
        features=features,
        config=ProcessingConfig(verbose=False),
    )
    with raises(ValueError):
        auto_carver.fit_transform(x_train_wrong_2, x_train_wrong_2["binary_target"])


@fixture(params=[False, True])
def verbose(request: FixtureRequest) -> bool:
    return request.param


def test_binary_carver_progress_bar_only_when_verbose(monkeypatch, verbose: bool):
    """tqdm.auto draws a notebook widget even off a TTY: verbose=False must disable the bar outright."""
    from AutoCarver.carvers.utils import base_carver

    calls = []

    def recording_tqdm(iterable, **kwargs):
        calls.append(kwargs)
        return iterable

    monkeypatch.setattr(base_carver, "tqdm", recording_tqdm)
    X = pd.DataFrame({"feature": [1, 2, 3, 4] * 50})
    y = pd.Series([0, 0, 1, 1] * 50)
    carver = BinaryCarver(features=Features(numericals=["feature"]), config=ProcessingConfig(verbose=verbose))
    carver.fit(X, y)

    assert [call["disable"] for call in calls] == [not verbose]


def _rare_but_predictive(scale: int) -> tuple[pd.DataFrame, pd.Series]:
    """A (46%, rate 0.2), B (46%, rate 0.5) and a rare, strongly predictive r (8%, rate 0.9)."""
    spec = {"A": (92 * scale, 0.2), "B": (92 * scale, 0.5), "r": (16 * scale, 0.9)}
    feature, y = [], []
    for label, (n_rows, rate) in spec.items():
        n_pos = round(n_rows * rate)
        feature += [label] * n_rows
        y += [1] * n_pos + [0] * (n_rows - n_pos)
    return pd.DataFrame({"feature": feature}), pd.Series(y)


def test_binary_carver_wilson_gating_keeps_rare_bin_on_small_sample():
    """End-to-end Wilson gating of min_freq: r is at 8% < min_freq=10% in both samples.

    At n=200 it is not significantly below the floor (Wilson upper ≈ 0.126), so it keeps its own
    bucket; at n=20,000 it is (Wilson upper ≈ 0.084), so it is merged. Cramér's V never prefers
    fewer groups, so only the viability gate can decide here.
    """
    for scale, expected in (
        (1, {"A": ["A"], "B": ["B"], "r": ["r"]}),
        (100, {"A": ["A"], "B": ["r", "B"]}),
    ):
        X, y = _rare_but_predictive(scale)
        carver = BinaryCarver(
            min_freq=0.1,
            max_n_mod=5,
            features=Features(categoricals=["feature"]),
            combination_evaluator=CramervCombinations(),
        )
        carver.fit(X, y, X_dev=X, y_dev=y)
        assert carver.features("feature").content == expected, len(X)


def test_binary_carver_save_load_without_kept_feature(tmp_path: Path):
    """A carver that dropped all its features is loaded back, and leaves its input as is"""
    X = pd.DataFrame({"constant": [1.0] * 200})
    y = pd.Series([0, 1] * 100)
    carver = BinaryCarver(Features(numericals=["constant"]), min_freq=0.1)
    carver.fit(X, y)
    assert len(carver.features) == 0

    carver.save(tmp_path / "carver.json")
    loaded = BinaryCarver.load(tmp_path / "carver.json")

    assert loaded.is_fitted and len(loaded.features) == 0
    assert [feature.version for feature in loaded.dropped_features] == ["constant"]
    pd.testing.assert_frame_equal(loaded.transform(X), X)
    pd.testing.assert_frame_equal(loaded.transform(X), carver.transform(X))


@mark.parametrize("dropna", [True, False])
@mark.parametrize("kind", ["numericals", "categoricals"])
@mark.parametrize("dtype", ["Float64", "Float32", "Int64"])
def test_binary_carver_nullable_numbers_with_missing_values(dtype: str, kind: str, dropna: bool):
    """Pandas' nullable numbers are carved like numpy's, missing values included"""
    rng = np.random.default_rng(0)
    values = pd.Series(rng.normal(size=2000))
    y = (values + rng.normal(size=2000) > 0).astype(int)
    values = (values * 3).round()
    values[:300] = np.nan

    def carve(X: pd.DataFrame) -> pd.DataFrame:
        carver = BinaryCarver(Features(**{kind: ["x"]}), min_freq=0.1, config={"dropna": dropna})
        return carver.fit(X, y).transform(X)

    X = pd.DataFrame({"x": values.astype(dtype)})
    given = X.copy()
    pd.testing.assert_frame_equal(carve(X), carve(pd.DataFrame({"x": values})))
    pd.testing.assert_frame_equal(X, given)
