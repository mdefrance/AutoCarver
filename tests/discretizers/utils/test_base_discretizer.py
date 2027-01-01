import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from pytest import FixtureRequest, fixture, mark, raises
from sklearn.exceptions import NotFittedError

from AutoCarver.discretizers.utils.base_discretizer import (
    BaseDiscretizer,
    ProcessingConfig,
    Sample,
    transform_quantitative_feature,
)
from AutoCarver.features import (
    CategoricalFeature,
    Features,
    FeaturesConfig,
    GroupedList,
    OrdinalFeature,
    QuantitativeFeature,
)


@fixture(params=[True, False])
def dropna(request: FixtureRequest) -> str:
    """whether or not to drop nans"""
    return request.param


@fixture
def features() -> Features:
    """set of features"""
    feature1 = QuantitativeFeature("feature1")
    feature2 = OrdinalFeature("feature2", values=["1", "2", "3", "4"])
    feature3 = CategoricalFeature("feature3")
    return Features.from_list([feature1, feature2, feature3])


@fixture(params=[True, False])
def true_false(request: FixtureRequest) -> bool:
    """true or false"""
    return request.param


def test_transform_quantitative_feature(features: Features) -> None:
    """test function transform_quantitative_feature"""

    # with values to group, without np.nan
    feature = features[-1]
    feature.update(GroupedList([2, 4.5, np.inf]))

    df_feature = pd.Series([1, 2, 3, 4, 4.5, 5], name=feature.version)
    feature_version, list_feature = transform_quantitative_feature(feature, df_feature, len(df_feature))
    assert feature_version == feature.version
    assert [
        "(-inf, 2.00e+00]",
        "(-inf, 2.00e+00]",
        "(2.00e+00, 4.50e+00]",
        "(2.00e+00, 4.50e+00]",
        "(2.00e+00, 4.50e+00]",
        "(4.50e+00, inf)",
    ] == list(list_feature)

    # with values to group, with np.nan in df_feature (np.nan not grouped)
    feature = features[-1]
    feature.update(GroupedList([2, 4.5, np.inf]))
    feature.has_nan = True
    feature.dropna = True

    df_feature = pd.Series([1, 2, 3, 4, 4.5, np.nan, 5], name=feature.version)
    feature_version, list_feature = transform_quantitative_feature(feature, df_feature, len(df_feature))
    assert feature_version == feature.version
    assert [
        "(-inf, 2.00e+00]",
        "(-inf, 2.00e+00]",
        "(2.00e+00, 4.50e+00]",
        "(2.00e+00, 4.50e+00]",
        "(2.00e+00, 4.50e+00]",
        feature.nan,
        "(4.50e+00, inf)",
    ] == list(list_feature)

    # with values to group, with np.nan in df_feature (grouped nans)
    feature = features[-1]
    feature.update(GroupedList([2, 4.5, np.inf]))
    feature.has_nan = True
    feature.dropna = True
    feature.update(GroupedList({2: [2], 4.5: [4.5], np.inf: [np.inf, "__NAN__"]}))
    print(feature.values.content)

    df_feature = pd.Series([1, 2, 3, 4, 4.5, np.nan, 5], name=feature.version)
    feature_version, list_feature = transform_quantitative_feature(feature, df_feature, len(df_feature))
    assert feature_version == feature.version
    assert [
        "(-inf, 2.00e+00]",
        "(-inf, 2.00e+00]",
        "(2.00e+00, 4.50e+00]",
        "(2.00e+00, 4.50e+00]",
        "(2.00e+00, 4.50e+00]",
        f"(4.50e+00, inf), {feature.nan}",
        f"(4.50e+00, inf), {feature.nan}",
    ] == list(list_feature)

    # with values to group, with feature.nan in df_feature (grouped nans)
    feature = features[-1]
    feature.has_nan = True
    feature.dropna = True
    feature.update(GroupedList({2: [2], 4.5: [4.5], np.inf: [np.inf, "__NAN__"]}), replace=True)
    print(feature.values.content)

    df_feature = pd.Series([1, 2, 3, 4, 4.5, "__NAN__", 5], name=feature.version)
    feature_version, list_feature = transform_quantitative_feature(feature, df_feature, len(df_feature))
    assert feature_version == feature.version
    assert [
        "(-inf, 2.00e+00]",
        "(-inf, 2.00e+00]",
        "(2.00e+00, 4.50e+00]",
        "(2.00e+00, 4.50e+00]",
        "(2.00e+00, 4.50e+00]",
        f"(4.50e+00, inf), {feature.nan}",
        f"(4.50e+00, inf), {feature.nan}",
    ] == list(list_feature)


def test_transform_qualitative_unmapped_values_stay_quiet() -> None:
    """Unmapped positions are restored from the source column, without a dtype downcast.

    ``map`` returns NaN for anything a feature has no label for -- a NaN in the data, or a
    modality the feature never saw -- and those positions are filled back from the original
    column so the method matches ``replace``'s leave-untouched semantics.

    Filling them with ``fillna`` silently downcast the object column, which pandas 2.2
    deprecated (one FutureWarning per column, per worker process) and pandas 3 dropped.
    ``where`` fills the same positions with the same values on every supported pandas and
    never downcasts, so this asserts both halves at once: the values are right, and nothing
    is warned about.

    Note this only bites when the labels are numeric -- ``ordinal_encoding`` -- since that
    is the case pandas was willing to downcast. It is also silent on pandas 3, where the
    deprecation is already resolved, so the teeth are in the lowest-direct CI job.
    """
    feature = CategoricalFeature("feature3")
    feature.ordinal_encoding = True
    feature.update(GroupedList({"A": ["a", "x"], "B": ["b"], "C": ["c"]}), replace=True)

    discretizer = BaseDiscretizer(Features.from_list([feature]), config=ProcessingConfig(copy=True))
    # "a" and "x" share a group, np.nan has no label at all
    df = pd.DataFrame({"feature3": pd.Series(["a", "b", np.nan, "c", "x"], dtype=object)})

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        transformed = discretizer._transform_qualitative(Sample(df)).X["feature3"]

    assert is_numeric_dtype(transformed)
    assert [0, 1, 2, 0] == [transformed[i] for i in (0, 1, 3, 4)]
    assert pd.isna(transformed[2])


def test_init(features: Features, true_false: bool) -> None:
    """test init method"""

    # test features
    disc = BaseDiscretizer(features.to_list())
    assert disc.features.to_list() == features.to_list()
    disc = BaseDiscretizer(features)
    assert disc.features.to_list() == features.to_list()

    # test default values
    assert not disc.is_fitted
    assert not disc.config["dropna"]
    assert disc.config["copy"]
    assert not disc.config["verbose"]
    assert not disc.config["ordinal_encoding"]
    assert disc.config["n_jobs"] == 1
    assert not disc.has_min_freq

    # test setting copy
    disc = BaseDiscretizer(features, config=ProcessingConfig(copy=true_false))
    assert disc.config["copy"] == true_false

    # test setting ordinal_encoding
    disc = BaseDiscretizer(features, config=ProcessingConfig(ordinal_encoding=true_false))
    assert disc.config["ordinal_encoding"] == true_false

    # test setting dropna
    disc = BaseDiscretizer(features, config=ProcessingConfig(dropna=true_false))
    assert disc.config["dropna"] == true_false

    # test setting verbose
    disc = BaseDiscretizer(features, config=ProcessingConfig(verbose=true_false))
    assert disc.config["verbose"] == true_false

    # test setting is_fitted (now a post-construction attribute, not a constructor arg)
    disc = BaseDiscretizer(features)
    disc.is_fitted = true_false
    assert disc.is_fitted == true_false

    # test setting n_jobs
    disc = BaseDiscretizer(features, config=ProcessingConfig(n_jobs=4))
    assert disc.config["n_jobs"] == 4

    # test setting min_freq
    disc = BaseDiscretizer(features, min_freq=0.2)
    assert disc.min_freq == 0.2


def test_cast_features(features: Features) -> None:
    """test cast_features method"""

    disc = BaseDiscretizer(features)
    X = pd.DataFrame(
        {
            "feature1": [1, 2, 3, 4],
            "feature2": ["1", "2", "3", "4"],
            "feature3": [1, 2, 3, 4],
            "feature4": [1, 2, 3, 4],
        }
    )
    casted_X = disc._cast_features(X)
    assert all(casted_X == X)

    features.add_feature_versions(["A", "B"])
    disc = BaseDiscretizer(features)
    casted_X = disc._cast_features(X)
    for feature in features:
        assert feature.name != feature.version
        assert feature.version in casted_X
        assert feature.name in casted_X
        assert all(X[feature.name] == casted_X[feature.version])
    assert "feature4" in casted_X


def test_prepare_X(features: Features) -> None:
    """test prepare_X method"""

    # x with all features needed
    X = pd.DataFrame(
        {
            "feature1": [1, 2, 3, 4],
            "feature2": ["1", "2", "3", "4"],
            "feature3": [1, 2, 3, 4],
            "feature4": [1, 2, 3, 4],
        }
    )

    # test with copy
    disc = BaseDiscretizer(features, config=ProcessingConfig(copy=True))
    with raises(ValueError):
        disc._prepare_X(X["feature1"])
    with raises(ValueError):
        disc._prepare_X(X[["feature1", "feature4"]])
    prepared_X = disc._prepare_X(X)
    prepared_X["feature1"] = [1] * len(X["feature1"])
    X["feature3"] = [3] * len(X["feature3"])
    assert (prepared_X != X).any().any()
    assert (X["feature1"] != prepared_X["feature1"]).any()
    assert (X["feature3"] != prepared_X["feature3"]).any()

    # test without copy
    disc = BaseDiscretizer(features, config=ProcessingConfig(copy=False))
    prepared_X = disc._prepare_X(X)
    prepared_X["feature1"] = [1] * len(X["feature1"])
    X["feature3"] = [3] * len(X["feature3"])
    assert (prepared_X == X).all().all()
    assert (prepared_X["feature3"] == 3).all()
    assert (X["feature1"] == prepared_X["feature1"]).all()
    assert (X["feature3"] == prepared_X["feature3"]).all()

    # test with casted features
    features.add_feature_versions(["A", "B"])
    disc = BaseDiscretizer(features)
    prepared_X = disc._prepare_X(X)
    assert prepared_X.shape != X.shape
    with raises(ValueError):
        disc._prepare_X(X[["feature1", "feature4"]])


def test_prepare_y(features: Features) -> None:
    """test prepare_y method"""

    y = pd.Series([1, 2, 3, 4])

    disc = BaseDiscretizer(features)
    disc._prepare_y(y)
    with raises(ValueError):
        disc._prepare_y(pd.DataFrame(y))
    y = pd.Series([np.nan, 2, 3, 4])
    with raises(ValueError):
        disc._prepare_y(y)
    y = pd.Series([None, 2, 3, 4])
    with raises(ValueError):
        disc._prepare_y(y)


def test_prepare_sample(features: Features) -> None:
    """test prepare_data method"""

    disc = BaseDiscretizer(features)
    X = pd.DataFrame(
        {
            "feature1": [1, 2, 3, 4],
            "feature2": ["1", "2", "3", "4"],
            "feature3": [1, 2, 3, 4],
            "feature4": [1, 2, 3, 4],
        }
    )
    y = pd.Series([0, 0, 0, 1])
    assert not disc._prepare_sample(Sample(None)).has_X
    disc._prepare_sample(Sample(X))
    disc._prepare_sample(Sample(X, y))

    # mismatched X and y
    y = pd.Series([0, 0, 0, 1, 1])
    with raises(ValueError):
        disc._prepare_sample(Sample(X, y))


def test_fit(features: Features) -> None:
    """tests fit method"""

    # already fitted discretizer
    disc = BaseDiscretizer(features)
    disc.is_fitted = True
    with raises(RuntimeError):
        disc.fit()

    # non-fitted features
    disc = BaseDiscretizer(features)
    with raises(RuntimeError):
        disc.fit()

    # making fitted features
    for feature in features:
        feature.is_fitted = True

    # expected use without ordinal_encoding
    disc = BaseDiscretizer(features, config=ProcessingConfig(ordinal_encoding=False))
    disc.fit()
    assert disc.is_fitted
    for feature in features:
        assert not feature.ordinal_encoding

    # expected use with ordinal_encoding
    disc = BaseDiscretizer(features, config=ProcessingConfig(ordinal_encoding=True))
    disc.fit()
    assert disc.is_fitted
    for feature in features:
        assert feature.ordinal_encoding


def test_transform_qualitative() -> None:
    """tests base discretizer transform_qualitative method"""

    # test features
    feature1 = OrdinalFeature("feature1", values=["1", "2", "3", "4"])
    feature2 = CategoricalFeature("feature2")
    feature2.update(GroupedList({"A": ["A"], "B": ["B"], "X": ["X", "C", "D"]}))
    disc = BaseDiscretizer([feature1, feature2])

    # Create sample data
    index = [1, 2, 3, 4, 5, 6, 7]
    X = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", "3", "4", "4"],
            "feature2": ["A", "A", "B", "C", "D", "E", "X"],
        },
        index=index,
    )

    # Call the method
    result = disc._transform_qualitative(Sample(X=X, y=None)).X
    assert all(np.array(result.index) == np.array(index))

    # Assert the result
    expected = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", "3", "4", "4"],
            "feature2": ["A", "A", "B", "X", "X", "E", "X"],
        },
        index=index,
    )
    assert (result == expected).all().all()
    assert (result == X).all().all()


def test_transform_qualitative_ordinal_encoding_is_numeric() -> None:
    """ordinal-encoded qualitative columns must be numeric dtype (not object) for XGBoost."""
    feature1 = OrdinalFeature("feature1", values=["1", "2", "3", "4"])
    feature2 = CategoricalFeature("feature2")
    feature2.update(GroupedList({"A": ["A"], "B": ["B"], "X": ["X", "C", "D"]}))
    disc = BaseDiscretizer([feature1, feature2], config=ProcessingConfig(ordinal_encoding=True))
    disc.features.ordinal_encoding = True

    X = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", "3", "4", "4"],
            "feature2": ["A", "A", "B", "C", "D", "B", "X"],
        }
    )
    result = disc._transform_qualitative(Sample(X=X, y=None)).X
    assert is_numeric_dtype(result["feature1"]), result["feature1"].dtype
    assert is_numeric_dtype(result["feature2"]), result["feature2"].dtype


def test_transform_qualitative_ordinal_encoding_with_nan_sentinel() -> None:
    """an unmapped custom nan sentinel (dropna=False) becomes NaN, like a real NaN, instead of
    breaking the numeric cast of ordinal-encoded columns"""
    feature = OrdinalFeature("feature1", values=["1", "2", "3"])
    disc = BaseDiscretizer([feature], config=ProcessingConfig(ordinal_encoding=True))
    disc.features.ordinal_encoding = True
    feature.nan = "missing"
    feature.has_nan = True

    X = pd.DataFrame({"feature1": ["1", "missing", "3", "missing"]})
    result = disc._transform_qualitative(Sample(X=X, y=None)).X["feature1"]

    assert is_numeric_dtype(result), result.dtype
    assert result.isna().tolist() == [False, True, False, True]


def test_transform_qualitative_ordinal_encoding_with_nan() -> None:
    """ordinal-encoded qualitative columns containing NaN must not raise and must keep NaN.

    Regression test: the factorize+gather relabel built an Int64 ``Index`` from the integer
    ordinal-encoded labels; gathering the NaN rows (factorize code ``-1``) raised
    ``ValueError: Unable to fill values because Index cannot contain NA``. NaN rows must be
    relabelled back to NaN and the column must stay numeric. The pre-existing encoding test
    above used NaN-free data, so it never exercised the ``-1`` code path.
    """
    feature1 = OrdinalFeature("feature1", values=["1", "2", "3", "4"])
    feature2 = CategoricalFeature("feature2")
    feature2.update(GroupedList({"A": ["A"], "B": ["B"], "X": ["X", "C", "D"]}))
    disc = BaseDiscretizer([feature1, feature2], config=ProcessingConfig(ordinal_encoding=True))
    disc.features.ordinal_encoding = True

    index = [1, 2, 3, 4, 5, 6, 7]
    raw1 = ["1", "2", np.nan, "2", "3", "4", "4"]
    raw2 = ["A", "A", "B", "C", np.nan, "B", "X"]
    X = pd.DataFrame({"feature1": raw1, "feature2": raw2}, index=index)

    result = disc._transform_qualitative(Sample(X=X, y=None)).X

    # numeric dtype preserved despite the NaN rows (float, since NaN is present)
    assert is_numeric_dtype(result["feature1"]), result["feature1"].dtype
    assert is_numeric_dtype(result["feature2"]), result["feature2"].dtype

    # index preserved
    assert list(result.index) == index

    # values match the feature's own label map (encoding-order independent); NaN -> NaN
    for column, raw in (("feature1", raw1), ("feature2", raw2)):
        label_per_value = disc.features(column).label_per_value
        for got, value in zip(result[column].tolist(), raw):
            if pd.isna(value):
                assert pd.isna(got)
            else:
                assert got == label_per_value[value]


def test_prepare_X_coerces_pandas_category_dtype() -> None:
    """qualitative columns arriving as pandas Categorical dtype (e.g. from
    ``fetch_openml(as_frame=True)`` or ``pd.read_csv(dtype='category')``) must
    be coerced to ``object`` so that in-place ``.replace`` can introduce merged
    labels not in the original category set.

    Regression test: previously raised ``TypeError: Cannot setitem on a
    Categorical with a new category``.
    """

    feature1 = OrdinalFeature("feature1", values=["1", "2", "3", "4"])
    feature2 = CategoricalFeature("feature2")
    feature2.update(GroupedList({"A": ["A"], "B": ["B"], "X": ["X", "C", "D"]}))

    # X with strict pandas Categorical dtype on both qualitative columns,
    # including a NaN — NaN must survive coercion (astype(object), not str).
    X = pd.DataFrame(
        {
            "feature1": pd.Categorical(["1", "2", "3", "2", np.nan, "4", "4"]),
            "feature2": pd.Categorical(["A", "A", "B", "C", "D", "E", "X"]),
        }
    )
    assert isinstance(X["feature1"].dtype, pd.CategoricalDtype)
    assert isinstance(X["feature2"].dtype, pd.CategoricalDtype)

    disc = BaseDiscretizer([feature1, feature2])
    prepared = disc._prepare_X(X)

    # qualitative columns are now object dtype on the prepared frame
    assert prepared["feature1"].dtype == object
    assert prepared["feature2"].dtype == object

    # NaN preserved as np.nan (not the string "nan")
    assert prepared["feature1"].isna().sum() == 1
    assert "nan" not in prepared["feature1"].dropna().tolist()

    # original X untouched (no silent dtype mutation of the caller's frame)
    assert isinstance(X["feature1"].dtype, pd.CategoricalDtype)
    assert isinstance(X["feature2"].dtype, pd.CategoricalDtype)

    # downstream _transform_qualitative no longer raises on the merged label
    result = disc._transform_qualitative(Sample(X=prepared, y=None)).X
    assert result["feature2"].tolist() == ["A", "A", "B", "X", "X", "E", "X"]


def test_transform_quantitative() -> None:
    """tests base discretizer transform_quantitative method"""

    # test features
    feature1 = QuantitativeFeature("feature1")
    feature1.update(GroupedList([2, 4.5, np.inf]))
    feature2 = QuantitativeFeature("feature2")
    feature2.update(GroupedList([20, 45, np.inf]))
    disc = BaseDiscretizer([feature1, feature2])

    # Create sample data
    index = [1, 2, 3, 4, 5, 6]
    X = pd.DataFrame({"feature1": [1, 2, 3, 4, 4.5, 5], "feature2": [10, 20, 30, 40, 45, 50]}, index=index)

    # Call the method
    result = disc._transform_quantitative(Sample(X=X, y=None)).X
    assert all(np.array(result.index) == np.array(index))

    # Assert the result
    print(result)
    expected = pd.DataFrame(
        {
            "feature1": [
                "(-inf, 2.00e+00]",
                "(-inf, 2.00e+00]",
                "(2.00e+00, 4.50e+00]",
                "(2.00e+00, 4.50e+00]",
                "(2.00e+00, 4.50e+00]",
                "(4.50e+00, inf)",
            ],
            "feature2": [
                "(-inf, 2.00e+01]",
                "(-inf, 2.00e+01]",
                "(2.00e+01, 4.50e+01]",
                "(2.00e+01, 4.50e+01]",
                "(2.00e+01, 4.50e+01]",
                "(4.50e+01, inf)",
            ],
        },
        index=index,
    )
    assert (result == expected).all().all()
    assert (result == X).all().all()


def test_transform(true_false: bool) -> None:
    """tests base discretizer transform method"""

    # test features
    feature1 = OrdinalFeature("feature1", values=["1", "2", "3", "4"])
    feature1.is_fitted = True
    feature2 = CategoricalFeature("feature2")
    feature2.update(GroupedList({"A": ["A"], "B": ["B"], "X": ["X", "C", "D"]}))
    feature2.is_fitted = True
    feature3 = QuantitativeFeature("feature3")
    feature3.update(GroupedList([2, 4.5, np.inf]))
    feature3.is_fitted = True
    # GroupedList({2: [2], 4.5: [4.5], np.inf: [np.inf, "__NAN__"]})
    disc = BaseDiscretizer([feature1, feature2, feature3], config=ProcessingConfig(copy=true_false))

    # creating sample
    index = [1, 2, 3, 4, 5, 6, 7]
    X = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", "3", "4", "4"],
            "feature2": ["A", "A", "B", "C", "D", "E", "X"],
            "feature3": [1, 2, 3, 4, 4.5, 5, 6],
        },
        index=index,
    )

    # Call the method with non fitted discretizer
    with raises(NotFittedError):
        result = disc.transform(X, None)

    # fitting discretizer
    disc.fit(X)

    # call method with unexpected value for categorical feature
    with raises(ValueError):
        result = disc.transform(X, None)

    # adding default to categorical feature
    feature2.has_default = True
    result = disc.transform(X, None)
    assert all(np.array(result.index) == np.array(index))

    # Assert the result
    print(result)
    expected = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", "3", "4", "4"],
            "feature2": ["A", "A", "B", "X", "X", feature2.default, "X"],
            "feature3": [
                "(-inf, 2.00e+00]",
                "(-inf, 2.00e+00]",
                "(2.00e+00, 4.50e+00]",
                "(2.00e+00, 4.50e+00]",
                "(2.00e+00, 4.50e+00]",
                "(4.50e+00, inf)",
                "(4.50e+00, inf)",
            ],
        },
        index=index,
    )
    assert (result == expected).all().all()
    if true_false:  # testing copy
        assert (result != X).any().any()
    else:  # testing inplace
        assert (result == X).all().all()

    # WITH NANS DROPPED
    # test features
    feature1 = OrdinalFeature("feature1", values=["1", "2", "3", "4"])
    feature1.is_fitted = True
    feature1.has_nan = True
    feature1.dropna = True
    feature2 = CategoricalFeature("feature2")
    feature2.update(GroupedList({"A": ["A"], "B": ["B"], "X": ["X", "C", "D"]}))
    feature2.is_fitted = True
    feature2.has_nan = True
    feature2.dropna = True
    feature3 = QuantitativeFeature("feature3")
    feature3.update(GroupedList([2, 4.5, np.inf]))
    feature3.is_fitted = True
    feature3.has_nan = True
    feature3.dropna = True
    # feature3.update(GroupedList({2: [2], 4.5: [4.5], np.inf: [np.inf, "__NAN__"]}))
    disc = BaseDiscretizer([feature1, feature2, feature3], config=ProcessingConfig(copy=true_false))

    # creating sample
    index = [1, 2, 3, 4, 5, 6, 7]
    X = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", np.nan, "4", "4"],
            "feature2": ["A", "A", "B", "C", np.nan, "E", "X"],
            "feature3": [np.nan, 2, 3, 4, 4.5, 5, 6],
        },
        index=index,
    )

    # Call the method with non fitted discretizer
    with raises(NotFittedError):
        result = disc.transform(X, None)

    # fitting discretizer
    disc.fit(X)

    # call method with unexpected value for categorical feature
    with raises(ValueError):
        result = disc.transform(X, None)

    # adding default to categorical feature
    feature2.has_default = True
    result = disc.transform(X, None)
    assert all(np.array(result.index) == np.array(index))

    # Assert the result
    print(result)
    expected = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", feature1.nan, "4", "4"],
            "feature2": ["A", "A", "B", "X", feature2.nan, feature2.default, "X"],
            "feature3": [
                feature3.nan,
                "(-inf, 2.00e+00]",
                "(2.00e+00, 4.50e+00]",
                "(2.00e+00, 4.50e+00]",
                "(2.00e+00, 4.50e+00]",
                "(4.50e+00, inf)",
                "(4.50e+00, inf)",
            ],
        },
        index=index,
    )
    assert (result == expected).all().all()
    if true_false:  # testing copy
        assert (result != X).any().any()
    else:  # testing inplace
        assert (result == X).all().all()

    # WITH NANS NOT DROPPED
    # test features
    feature1 = OrdinalFeature("feature1", values=["1", "2", "3", "4"])
    feature1.is_fitted = True
    feature1.has_nan = True
    feature2 = CategoricalFeature("feature2")
    feature2.update(GroupedList({"A": ["A"], "B": ["B"], "X": ["X", "C", "D"]}))
    feature2.is_fitted = True
    feature2.has_nan = True
    feature3 = QuantitativeFeature("feature3")
    feature3.update(GroupedList([2, 4.5, np.inf]))
    feature3.is_fitted = True
    feature3.has_nan = True
    # feature3.update(GroupedList({2: [2], 4.5: [4.5], np.inf: [np.inf, "__NAN__"]}))
    disc = BaseDiscretizer([feature1, feature2, feature3], config=ProcessingConfig(copy=true_false))

    # creating sample
    index = [1, 2, 3, 4, 5, 6, 7]
    X = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", np.nan, "4", "4"],
            "feature2": ["A", "A", "B", "C", np.nan, "E", "X"],
            "feature3": [np.nan, 2, 3, 4, 4.5, 5, 6],
        },
        index=index,
    )

    # Call the method with non fitted discretizer
    with raises(NotFittedError):
        result = disc.transform(X, None)

    # fitting discretizer
    disc.fit(X)

    # call method with unexpected value for categorical feature
    with raises(ValueError):
        result = disc.transform(X, None)

    # adding default to categorical feature
    feature2.has_default = True
    result = disc.transform(X, None)
    assert all(np.array(result.index) == np.array(index))

    # Assert the result
    print(result)
    expected = pd.DataFrame(
        {
            "feature1": ["1", "2", "3", "2", np.nan, "4", "4"],
            "feature2": ["A", "A", "B", "X", np.nan, feature2.default, "X"],
            "feature3": [
                np.nan,
                "(-inf, 2.00e+00]",
                "(2.00e+00, 4.50e+00]",
                "(2.00e+00, 4.50e+00]",
                "(2.00e+00, 4.50e+00]",
                "(4.50e+00, inf)",
                "(4.50e+00, inf)",
            ],
        },
        index=index,
    )
    for feature in ["feature1", "feature2", "feature3"]:
        assert ((result[feature] == expected[feature]) | (result[feature].isna() & expected[feature].isna())).all()


def _make_discretizer(features, *, min_freq, true_false, n_jobs):
    """Helper: build a BaseDiscretizer with the new config-based API."""
    config = ProcessingConfig(
        dropna=true_false,
        verbose=true_false,
        ordinal_encoding=true_false,
        n_jobs=n_jobs,
    )
    discretizer = BaseDiscretizer(features, min_freq=min_freq, config=config)
    discretizer.is_fitted = true_false
    return discretizer


def test_to_json(features: Features, true_false: bool) -> None:
    """tests base discretizer to_json method"""

    min_freq = 0.1
    n_jobs = 2
    discretizer = _make_discretizer(features, min_freq=min_freq, true_false=true_false, n_jobs=n_jobs)

    result = discretizer.to_json(light_mode=True)
    assert isinstance(result, dict)
    assert "features" in result
    assert "combination_evaluator" not in result
    assert result["config"]["dropna"] == true_false
    assert result["min_freq"] == min_freq
    assert result["is_fitted"] == true_false
    assert result["config"]["n_jobs"] == n_jobs
    assert result["config"]["verbose"] == true_false
    assert result["config"]["ordinal_encoding"] == true_false


def test_save(tmp_path, features: Features, true_false: bool) -> None:
    """tests base discretizer save method"""

    min_freq = 0.1
    n_jobs = 2
    discretizer = _make_discretizer(features, min_freq=min_freq, true_false=true_false, n_jobs=n_jobs)

    file_path = tmp_path / "test_discretizer.json"
    discretizer.save(file_path, light_mode=true_false)

    assert file_path.exists()
    with file_path.open(encoding="utf-8") as json_file:
        saved_data = json.load(json_file)
    assert saved_data == discretizer.to_json(light_mode=true_false)

    # checking with wrong path
    with raises(ValueError):
        discretizer.save(Path("wrong_path"), light_mode=true_false)


def test_load_discretizer(tmp_path, features: Features, true_false: bool) -> None:
    """tests base discretizer load_discretizer method"""

    min_freq = 0.1
    n_jobs = 2
    discretizer = _make_discretizer(features, min_freq=min_freq, true_false=true_false, n_jobs=n_jobs)

    file_path = tmp_path / "test_discretizer.json"
    discretizer.save(file_path, light_mode=true_false)

    loaded = BaseDiscretizer.load(file_path)

    for feature in loaded.features:
        assert feature.name in discretizer.features
    assert loaded.config["dropna"] == discretizer.config["dropna"]
    assert loaded.min_freq == discretizer.min_freq
    assert loaded.is_fitted == discretizer.is_fitted
    assert loaded.config["n_jobs"] == discretizer.config["n_jobs"]
    assert loaded.config["verbose"] == discretizer.config["verbose"]
    assert loaded.config["ordinal_encoding"] == discretizer.config["ordinal_encoding"]

    with raises(FileNotFoundError):
        _ = BaseDiscretizer.load(Path("wrong_path"))


# def test_summary() -> None:
#     """tests base discretizer summary method"""
#     assert False


# def test_history() -> None:
#     """tests base discretizer history method"""
#     assert False


# def test_update() -> None:
#     """tests base discretizer update method"""
#     assert False


def test_base_discretizer(x_train: pd.DataFrame, dropna: bool) -> None:
    """Tests BaseDiscretizer

    Parameters
    ----------
    x_train : pd.DataFrame
        Simulated Train DataFrame
    """

    # values to input nans
    str_nan = "nan"
    # dropna = True

    # defining values_orders
    order = ["Low-", "Low", "Low+", "Medium-", "Medium", "Medium+", "High-", "High", "High+"]

    # ordering for base qualitative ordinal feature
    groupedlist = GroupedList(order)
    groupedlist.group(["Low-", "Low"], "Low+")
    groupedlist.group(["Medium+", "High-"], "High")

    # ordering for qualitative ordinal feature that contains NaNs
    groupedlist_lownan = GroupedList(order)
    groupedlist_lownan.group(["Low-", "Low"], "Low+")
    groupedlist_lownan.group(["Medium+", "High-"], "High")

    # storing per feature orders
    ordinal_values = {
        "Qualitative_Ordinal": groupedlist,
        "Qualitative_Ordinal_lownan": groupedlist_lownan,
    }
    features = Features(ordinals=ordinal_values, config=FeaturesConfig(nan=str_nan, dropna=dropna))
    features.fit(x_train)
    feature = features("Qualitative_Ordinal_lownan")
    print(feature.has_nan, feature.dropna, feature.content)

    # initiating discretizer
    discretizer = BaseDiscretizer(features=features, config=ProcessingConfig(dropna=dropna, copy=True))
    x_discretized = discretizer.fit_transform(x_train)

    # testing ordinal qualitative feature discretization
    x_expected = x_train.copy()
    feature = "Qualitative_Ordinal"
    x_expected[feature] = (
        x_expected[feature]
        .replace("Low-", "Low+")
        .replace("Low", "Low+")
        .replace("Low+", "Low+")
        .replace("Medium-", "Medium-")
        .replace("Medium", "Medium")
        .replace("Medium+", "High")
        .replace("High-", "High")
        .replace("High", "High")
        .replace("High+", "High+")
    )
    assert all(x_expected[feature] == x_discretized[feature]), "incorrect discretization"

    # testing ordinal qualitative feature discretization with nans
    feature = "Qualitative_Ordinal_lownan"
    x_expected[feature] = (
        x_expected[feature]
        .replace("Low-", "Low+")
        .replace("Low", "Low+")
        .replace("Low+", "Low+")
        .replace("Medium-", "Medium-")
        .replace("Medium", "Medium")
        .replace("Medium+", "High")
        .replace("High-", "High")
        .replace("High", "High")
        .replace("High+", "High+")
    )
    # replacing nans if requested
    if dropna:
        x_expected[feature] = x_expected[feature].replace(np.nan, str_nan)

    assert all(x_expected[feature].isna() == x_discretized[feature].isna()), "unexpected NaNs"

    non_nans = x_expected[feature].notna()
    print(x_expected.loc[non_nans, feature].value_counts())
    print(x_discretized.loc[non_nans, feature].value_counts())
    assert all(x_expected.loc[non_nans, feature] == x_discretized.loc[non_nans, feature]), (
        "incorrect discretization with nans"
    )

    # checking that other columns are left unchanged
    feature = "Quantitative"
    assert all(x_discretized[feature] == x_discretized[feature]), "Others should not be modified"


@fixture
def sample_data():
    X = pd.DataFrame({"feature1": [1, 2, 3], "feature2": [4, 5, 6]})
    y = pd.Series([0, 1, 0])
    return Sample(X=X, y=y)


def test_initialization(sample_data):
    assert isinstance(sample_data.X, pd.DataFrame)
    assert isinstance(sample_data.y, pd.Series)


def test_getitem(sample_data):
    assert sample_data["X"].equals(sample_data.X)
    assert sample_data["y"].equals(sample_data.y)
    with raises(KeyError):
        sample_data["invalid_key"]


def test_iter(sample_data):
    keys = list(iter(sample_data))
    assert keys == ["X", "y"]


def test_keys(sample_data):
    assert sample_data.keys() == ["X", "y"]


def _fitted(feature, values: GroupedList, *, has_nan: bool, dropna: bool, ordinal_encoding: bool) -> BaseDiscretizer:
    """Discretizer of a feature with the given groups"""
    feature.update(values, replace=True)
    feature.has_nan, feature.is_fitted = has_nan, True
    feature.dropna = dropna
    config = ProcessingConfig(ordinal_encoding=ordinal_encoding, dropna=dropna)
    return BaseDiscretizer(Features.from_list([feature]), config=config).fit()


@mark.parametrize("n_thresholds", [1, 4, 16, 17, 40])
@mark.parametrize("dtype", ["float64", "float32", "int64", "object", "Float64"])
def test_transform_quantitative_matches_thresholds(n_thresholds: int, dtype: str) -> None:
    """Each value gets the label of the first threshold that is not below it, however many thresholds there are"""
    thresholds = [*range(n_thresholds - 1), np.inf]
    discretizer = _fitted(
        QuantitativeFeature("x"), GroupedList(thresholds), has_nan=False, dropna=False, ordinal_encoding=True
    )
    values = np.arange(-2, n_thresholds + 2, 1 if dtype == "int64" else 0.5)

    found = discretizer.transform(pd.DataFrame({"x": pd.Series(values).astype(dtype)}))["x"]

    expected = [next(i for i, threshold in enumerate(thresholds) if value <= threshold) for value in values]
    assert found.tolist() == expected
    assert found.dtype == "int64"


@mark.parametrize("dropna", [True, False])
def test_transform_quantitative_missing_values(dropna: bool) -> None:
    """Missing values get their own label when grouped, and stay missing otherwise, even when there is nothing else"""
    values = GroupedList([1.0, np.inf])
    discretizer = _fitted(QuantitativeFeature("x"), values, has_nan=True, dropna=dropna, ordinal_encoding=True)

    some = discretizer.transform(pd.DataFrame({"x": [0.0, np.nan, 2.0]}))["x"]
    only = discretizer.transform(pd.DataFrame({"x": [np.nan, np.nan]}))["x"]

    if dropna:
        assert some.tolist() == [0, 2, 1] and only.tolist() == [2, 2]
        assert some.dtype == only.dtype == "int64"
    else:
        assert some.isna().tolist() == [False, True, False] and only.isna().all()
        assert some.dtype == only.dtype == "float64"


@mark.parametrize("missing", [None, np.nan])
def test_transform_qualitative_keeps_missing_values_and_index(missing: float | None) -> None:
    """Rows follow their own value, whatever the index, and the input is left alone"""
    values = GroupedList({"A": ["a", "x"], "B": ["b"]})
    discretizer = _fitted(CategoricalFeature("x"), values, has_nan=True, dropna=False, ordinal_encoding=False)
    X = pd.DataFrame({"x": pd.Series(["b", missing, "x", "a", "b"], dtype=object, index=[3, 3, 0, 9, 1])})
    given = X.copy()

    found = discretizer.transform(X)["x"]

    label = discretizer.features[0].label_per_value
    assert found.isna().tolist() == [False, True, False, False, False]
    assert found.dtype != object or found.iloc[1] is missing
    assert found.dropna().tolist() == [label["b"], label["x"], label["a"], label["b"]]
    assert found.index.tolist() == [3, 3, 0, 9, 1]
    pd.testing.assert_frame_equal(X, given)


def test_transform_empty_sample() -> None:
    """No row in, no row out"""
    for feature, values in ((CategoricalFeature("x"), ["a", "b"]), (QuantitativeFeature("x"), [1.0, np.inf])):
        discretizer = _fitted(feature, GroupedList(values), has_nan=False, dropna=False, ordinal_encoding=True)
        X = pd.DataFrame({"x": pd.Series([], dtype=object if feature.is_qualitative else float)})
        assert discretizer.transform(X).shape == (0, 1)
