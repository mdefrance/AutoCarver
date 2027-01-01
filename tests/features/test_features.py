"""Set of tests for features module."""

import json

import pandas as pd
from pytest import fixture, raises

from AutoCarver.features import (
    BaseFeature,
    CategoricalFeature,
    DatetimeFeature,
    OrdinalFeature,
    QualitativeFeature,
    QuantitativeFeature,
)
from AutoCarver.features.features import (
    Features,
    FeaturesConfig,
    get_names,
    get_versions,
    keep_versions,
    make_version,
    make_version_name,
    make_versions,
    remove_version,
)
from AutoCarver.features.qualitatives import get_categorical_features, get_ordinal_features
from AutoCarver.features.quantitatives import get_quantitative_features
from AutoCarver.features.utils import GroupedList


@fixture
def mock_features():
    # Replace these with actual mock or real features as needed
    return [
        CategoricalFeature("feature1"),
        OrdinalFeature("feature2", values=["1", "2", "3", "4", "5", "a", "b", "c", "d", "e", "f"]),
        QuantitativeFeature("feature3"),
    ]


def test_make_version_name():
    """test funtion make_version_name"""
    feature_name = "feature"
    y_class = "classA"
    expected = "feature__y=classA"
    assert make_version_name(feature_name, y_class) == expected


def test_make_version(mock_features):
    """test funtion make_version"""
    for feature in mock_features:
        y_class = "classB"

        new_feature = make_version(feature, y_class)

        assert new_feature.version_tag == y_class
        assert new_feature.version == make_version_name(new_feature.name, y_class)
        assert new_feature.name == feature.name
        assert isinstance(new_feature, type(feature))


def test_make_versions(mock_features):
    """test funtion make_versions"""
    y_classes = ["A", "B", "C"]
    features.ordinal_encoding = True

    initial_names = get_names(mock_features)

    new_features = make_versions(mock_features, y_classes)

    assert len(new_features) == len(mock_features) * len(y_classes)
    new_features_names = get_names(new_features)
    assert all(new_name in initial_names for new_name in new_features_names)
    new_features_versions = get_versions(new_features)
    assert all(
        make_version_name(f.name, y_class) in new_features_versions for f in mock_features for y_class in y_classes
    )
    assert (
        sum(isinstance(new_feature, QualitativeFeature) for new_feature in new_features)
        == len(y_classes) * 2  # ordinal features also are categorical
    )
    assert sum(isinstance(new_feature, CategoricalFeature) for new_feature in new_features) == len(
        y_classes
    )  # ordinal features also are categorical
    assert sum(isinstance(new_feature, OrdinalFeature) for new_feature in new_features) == len(y_classes)
    assert sum(isinstance(new_feature, QuantitativeFeature) for new_feature in new_features) == len(y_classes)
    for y_class in y_classes:
        assert sum(new_feature.version_tag == y_class for new_feature in new_features) == len(mock_features)


def test_get_names(mock_features):
    """test funtion get_names"""
    names = get_names(mock_features)
    assert names == ["feature1", "feature2", "feature3"]


def test_get_versions(mock_features):
    """test funtion get_versions"""
    versions = get_versions(mock_features)
    assert versions == ["feature1", "feature2", "feature3"]
    feature_versions = make_versions(mock_features, "A")
    versions = get_versions(feature_versions)
    assert versions == ["feature1__y=A", "feature2__y=A", "feature3__y=A"]


def test_from_list_dedupe(mock_features):
    """Features.from_list deduplicates by version, keeping the last occurrence."""
    feature1 = QuantitativeFeature(name="feature1")
    feature2 = QuantitativeFeature(name="feature1")
    feature3 = QuantitativeFeature(name="feature1")
    feature1.version = "feature1_v0"

    features = Features.from_list([feature1, feature2, feature3])
    versions = [f.version for f in features]
    assert len(versions) == 2
    assert feature1.version in versions


def test_init_rejects_duplicate_names():
    """Features.__init__ raises on repeated column names within a type (regression: Discretizer
    raised "Features not fitted" on the unfitted earlier duplicate)."""
    with raises(ValueError, match="quantitatives contain duplicates"):
        Features(numericals=["col_a", "col_a"])
    with raises(ValueError, match="categoricals contain duplicates"):
        Features(categoricals=["col_b", "col_b"])


def test_datetime_reference_alternatives_versioned():
    """Same datetime column with distinct reference dates gets one version per reference."""
    features = Features(datetimes=[("d", "2020-01-01"), ("d", "ref")])
    assert features.versions == ["d__ref=2020-01-01", "d__ref=ref"]
    assert features.names == ["d", "d"]
    assert features("d__ref=ref").reference_date == "ref"


def test_datetime_single_reference_versioned():
    """A datetime column used once is versioned with its reference too."""
    features = Features(datetimes=[("d", "2020-01-01"), ("e", "2020-01-01")])
    assert features.versions == ["d__ref=2020-01-01", "e__ref=2020-01-01"]


def test_datetime_same_reference_twice_raises():
    """Same column and same reference twice is a true duplicate."""
    with raises(ValueError, match="quantitatives contain duplicates"):
        Features(datetimes=[("d", "2020-01-01"), ("d", "2020-01-01")])
    with raises(ValueError, match="quantitatives contain duplicates"):
        Features(datetimes=[("d", "2020-01-01"), ("d", "2020-01-01"), ("d", "ref")])


def test_datetime_resolution_from_config():
    """FeaturesConfig.datetime_resolution is propagated to datetime features only; None keeps their own."""
    features = Features(
        numericals=["n"], datetimes=[("d", "2020-01-01")], config=FeaturesConfig(datetime_resolution="ms")
    )
    assert features("d__ref=2020-01-01").resolution == "ms"
    assert not hasattr(features("n"), "resolution")

    own = DatetimeFeature("d", reference_date="2020-01-01", resolution="us")
    assert Features.from_list([own], config=FeaturesConfig()).datetimes[0].resolution == "us"


def test_datetime_alternatives_from_list_idempotent():
    """from_list versions instances too, and re-wrapping keeps versions unchanged."""
    features = Features.from_list([DatetimeFeature("d", "2020-01-01"), DatetimeFeature("d", "ref")])
    assert features.versions == ["d__ref=2020-01-01", "d__ref=ref"]
    assert Features.from_list(list(features)).versions == ["d__ref=2020-01-01", "d__ref=ref"]


def test_make_version_keeps_datetime_alternatives_distinct():
    """Multiclass versions are built on the current version."""
    features = Features(datetimes=[("d", "2020-01-01"), ("d", "ref")])
    features.add_feature_versions(["1", "2"])
    assert features.versions == [
        "d__ref=2020-01-01__y=1",
        "d__ref=ref__y=1",
        "d__ref=2020-01-01__y=2",
        "d__ref=ref__y=2",
    ]


def test_call_dataframe_keeps_raw_datetime_column():
    """df selection keeps the raw column of datetime alternatives and their reference column."""
    features = Features(datetimes=[("d", "2020-01-01"), ("d", "ref")])
    X = pd.DataFrame({"d": pd.to_datetime(["2020-01-02"]), "ref": pd.to_datetime(["2019-01-01"]), "x": [1]})
    assert set(features(X)) == {"d", "ref"}


def test_features_rejects_instance_in_names():
    """__init__ requires column names (str); feature instances must go via from_list."""
    with raises(TypeError):
        Features(categoricals=[CategoricalFeature("a")])  # type: ignore
    with raises(TypeError):
        Features(ordinals=[OrdinalFeature("a", values=["x"])])  # type: ignore


def test_remove_version(mock_features):
    """test function remove_version"""
    y_classes = ["A", "B", "C"]
    new_features = make_versions(mock_features, y_classes)

    # removing each feature version
    for feature in new_features:
        result = remove_version(feature.version, new_features)
        assert len(result) == len(mock_features) * len(y_classes) - 1
        assert all(f.version != feature.version for f in result)

    # Edge case: Remove a version that doesn't exist
    removed_version = "feature_D"
    result = remove_version(removed_version, new_features)
    assert len(result) == len(mock_features) * len(y_classes)


def test_keep_versions(mock_features):
    """test function keep_versions"""
    y_classes = ["A", "B", "C"]
    new_features = make_versions(mock_features, y_classes)

    for kept_version1 in new_features:
        for kept_version2 in new_features:
            result = keep_versions([kept_version1.version, kept_version2.version], new_features)
            assert len(result) == 1 + int(kept_version1.version != kept_version2.version)
            assert any(f.version == kept_version1.version for f in result)
            assert any(f.version == kept_version2.version for f in result)

    # Edge case: Keep a version that doesn't exist
    kept_versions = ["feature_D"]
    result = keep_versions(kept_versions, new_features)
    assert len(result) == 0


@fixture
def mock_categoricals():
    """fixture for mock categorical features"""
    return [
        CategoricalFeature(name="cat1"),
        CategoricalFeature(name="cat2"),
    ]


@fixture
def mock_ordinals():
    """fixture for mock ordinal features"""
    return [
        OrdinalFeature(name="ord1", values=["low", "medium", "high"]),
        OrdinalFeature(name="ord2", values=["low", "medium", "high"]),
    ]


@fixture
def mock_quantitatives():
    """fixture for mock quantitative features"""
    return [
        QuantitativeFeature(name="quant1"),
        QuantitativeFeature(name="quant2"),
    ]


@fixture
def features(mock_categoricals, mock_ordinals, mock_quantitatives):
    """fixture for Features"""
    return Features.from_list(mock_categoricals + mock_ordinals + mock_quantitatives)


def test_features_initialization(features, mock_categoricals, mock_ordinals, mock_quantitatives):
    """test Features initialization"""
    assert len(features.categoricals) == len(mock_categoricals)
    assert len(features.ordinals) == len(mock_ordinals)
    assert len(features.quantitatives) == len(mock_quantitatives)


def test_features_initialization_with_datetimes():
    """datetimes can be created from the name-based constructor as (name, reference_date) pairs"""
    features = Features(numericals=["num"], datetimes=[("dt", "2020-01-01")])

    # datetimes are recognized as their own category, and remain quantitative under the hood
    assert get_names(features.datetimes) == ["dt"]
    assert features("dt__ref=2020-01-01").reference_date == "2020-01-01"
    assert features("dt__ref=2020-01-01").is_datetime
    assert features("dt__ref=2020-01-01") in features.quantitatives

    # datetimes alone satisfy the "at least one feature" requirement
    assert get_names(Features(datetimes=[("dt", "2020-01-01")]).datetimes) == ["dt"]


def test_features_initialization_with_invalid_datetimes():
    """datetimes must be a list of (name, reference_date) string pairs"""
    for bad in ([("dt",)], [("dt", 2020)], ["dt"]):
        with raises(TypeError):
            Features(datetimes=bad)


def test_features_datetimes_stored_separately():
    """datetimes live in their own _datetimes list, recombined in the quantitatives view"""
    features = Features(numericals=["num"], datetimes=[("dt", "2020-01-01")])

    # stored apart from pure quantitatives
    assert get_names(features._datetimes) == ["dt"]
    assert get_names(features._numericals) == ["num"]

    # the public quantitatives view recombines them (and to_list lists each once)
    assert get_names(features.quantitatives) == ["num", "dt"]
    assert get_names(features.to_list()) == ["num", "dt"]


def test_features_replace_feature():
    """replace_feature swaps a stored feature in place by version, in the right typed list"""
    features = Features(numericals=["num"], datetimes=[("dt", "2020-01-01")])

    new_dt = DatetimeFeature("dt", reference_date="2020-01-01")
    features.replace_feature(new_dt)
    assert features._datetimes[0] is new_dt

    new_num = QuantitativeFeature("num")
    features.replace_feature(new_num)
    assert features._numericals[0] is new_num

    with raises(KeyError):
        features.replace_feature(QuantitativeFeature("absent"))


def test_features_call(features, mock_categoricals, mock_ordinals, mock_quantitatives):
    """test Features call"""
    assert features("cat1") == features.categoricals[0]
    assert features("ord1") == features.ordinals[0]
    assert features("quant1") == features.quantitatives[0]

    with raises(ValueError):
        features("nonexistent")


def test_features_call_dataframe_keeps_datetime_reference():
    """selecting columns with a Features object keeps datetime reference columns"""
    features = Features(datetimes=[("event", "signup")])
    X = pd.DataFrame(
        {
            "event": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "signup": pd.to_datetime(["2020-01-01", "2020-01-01"]),
            "extra": [1, 2],
        }
    )
    # __call__(DataFrame) backs the df[features] selection idiom
    assert features(X) == ["event", "signup"]
    assert list(X[features].columns) == ["event", "signup"]


def test_features_call_dataframe_keeps_nested_parents():
    """selecting columns with a Features object keeps nested parent columns"""
    features = Features(nested={"fine": ["coarse"]})
    X = pd.DataFrame(
        {
            "fine": ["a", "b", "c"],
            "coarse": ["X", "Y", "X"],
            "extra": [1, 2, 3],
        }
    )
    assert features(X) == ["fine", "coarse"]
    assert list(X[features].columns) == ["fine", "coarse"]


def test_features_len(features):
    """test Features len"""
    assert len(features) == len(features.categoricals) + len(features.ordinals) + len(features.quantitatives)


def test_features_iter(features):
    """test Features iteration"""
    feature_list = list(iter(features))
    assert feature_list == features.to_list()


def test_features_getitem(features):
    """test Features getitem"""
    # list mode
    assert features[0] == features.categoricals[0]
    with raises(IndexError):
        features[100]
    assert features[[0, -1]] == [features.categoricals[0], features.quantitatives[-1]]

    # dict mode
    assert features["cat1"] == features.categoricals[0]
    with raises(ValueError):
        features["nonexistent"]
    assert features[["cat1", "ord1"]] == [features("cat1"), features("ord1")]


def test_features_get_names(features):
    """test Features get_names"""
    names = features.names
    expected_names = get_names(features)
    assert names == expected_names


def test_features_get_versions(features):
    """test Features get_versions"""
    versions = features.versions
    expected_versions = get_versions(features)
    assert versions == expected_versions


def test_features_remove_by_name(features):
    """test Features remove by name"""
    # removing a categorical feature by name
    features.remove("cat1")
    assert len(features.categoricals) == 1
    assert features.categoricals[0].name != "cat1"
    assert len(features) == 5

    # # removing a categorical feature by version
    # features.categoricals[0].version = "cat2_v2"
    # features.remove("cat2_v2")
    # assert len(features.categoricals) == 1
    # assert features.categoricals[0].version != "cat2_v2"
    # assert len(features) == 5

    # removing a ordinal feature by name
    features.remove("ord1")
    assert len(features.ordinals) == 1
    assert features.ordinals[0].name != "ord1"
    assert len(features) == 4

    # removing a quantitative feature by name
    features.remove("quant1")
    assert len(features.quantitatives) == 1
    assert features.quantitatives[0].name != "quant1"
    assert len(features) == 3


def test_features_remove_by_version(features):
    """test Features remove by version"""
    # removing a categorical feature by version
    features.categoricals[0].version = "cat1_v2"
    features.remove("cat1_v2")
    assert len(features.categoricals) == 1
    assert features.categoricals[0].version != "cat1_v2"
    assert len(features) == 5

    # removing a ordinal feature by version
    features.ordinals[0].version = "ord1_v2"
    features.remove("ord1_v2")
    assert len(features.ordinals) == 1
    assert features.ordinals[0].version != "ord1_v2"
    assert len(features) == 4

    # removing a quantitative feature by version
    features.quantitatives[0].version = "quant1_v2"
    features.remove("quant1_v2")
    assert len(features.quantitatives) == 1
    assert features.quantitatives[0].version != "quant1_v2"
    assert len(features) == 3


def test_features_keep(features):
    """test Features keep"""
    # keeping a categorical feature by name
    features_copy = Features.from_list(features)
    features_copy.keep(["cat1"])
    assert len(features_copy.categoricals) == 1
    assert features_copy.categoricals[0].name == "cat1"
    assert len(features_copy.ordinals) == 0
    assert len(features_copy.quantitatives) == 0

    # keeping a ordinal feature by name
    features_copy = Features.from_list(features)
    features_copy.keep(["ord1"])
    assert len(features_copy.ordinals) == 1
    assert features_copy.ordinals[0].name == "ord1"
    assert len(features_copy.categoricals) == 0
    assert len(features_copy.quantitatives) == 0

    # keeping a quantitative feature by name
    features_copy = Features.from_list(features)
    features_copy.keep(["quant1"])
    assert len(features_copy.quantitatives) == 1
    assert features_copy.quantitatives[0].name == "quant1"
    assert len(features_copy.categoricals) == 0
    assert len(features_copy.ordinals) == 0

    # keeping a categorical feature by version
    features_copy = Features.from_list(features)
    features_copy.categoricals[0].version = "cat1_v2"
    features_copy.keep(["cat1_v2"])
    assert len(features_copy.categoricals) == 1
    assert features_copy.categoricals[0].version == "cat1_v2"
    assert len(features_copy.ordinals) == 0
    assert len(features_copy.quantitatives) == 0

    # keeping a ordinal feature by version
    features_copy = Features.from_list(features)
    features_copy.ordinals[0].version = "ord1_v2"
    features_copy.keep(["ord1_v2"])
    assert len(features_copy.ordinals) == 1
    assert features_copy.ordinals[0].version == "ord1_v2"
    assert len(features_copy.categoricals) == 0
    assert len(features_copy.quantitatives) == 0

    # keeping a quantitative feature by version
    features_copy = Features.from_list(features)
    features_copy.quantitatives[0].version = "quant1_v2"
    features_copy.keep(["quant1_v2"])
    assert len(features_copy.quantitatives) == 1
    assert features_copy.quantitatives[0].version == "quant1_v2"
    assert len(features_copy.categoricals) == 0
    assert len(features_copy.ordinals) == 0

    # Edge case, keep unexpected version
    features_copy = Features.from_list(features)
    features_copy.keep(["unexpected"])
    assert len(features_copy.ordinals) == 0
    assert len(features_copy.categoricals) == 0
    assert len(features_copy.ordinals) == 0


# def test_features_check_values(features):
#     X = pd.DataFrame({"cat1": ["a", "b"], "ord1": ["low", "medium"], "quant1": [1, 2]})

#     with raises(RuntimeError):
#         features.check_values(X)

#     for feature in features:
#         feature.is_fitted = True

#     features.check_values(X)


# def test_features_fit(features):
#     X = pd.DataFrame({"cat1": ["a", "b"], "ord1": ["low", "medium"], "quant1": [1, 2]})

#     for feature in features:
#         feature.is_fitted = False

#     features.fit(X)

#     for feature in features:
#         assert feature.is_fitted is True


# def test_features_fillna(features):
#     X = pd.DataFrame({"cat1": ["a", None], "ord1": ["low", None], "quant1": [1, None]})

#     for feature in features:
#         feature.has_nan = True
#         feature.dropna = True
#         feature.nan = -1

#     filled_X = features.fillna(X)
#     assert filled_X["cat1"].iloc[1] == -1
#     assert filled_X["ord1"].iloc[1] == -1
#     assert filled_X["quant1"].iloc[1] == -1


# def test_features_unfillna(features):
#     X = pd.DataFrame({"cat1": ["a", -1], "ord1": ["low", -1], "quant1": [1, -1]})

#     for feature in features:
#         feature.has_nan = True
#         feature.dropna = False
#         feature.nan = -1
#         feature.label_per_value = {-1: "NA"}

#     unfilled_X = features.unfillna(X)
#     assert unfilled_X["cat1"].iloc[1] == pytest.approx(float("nan"))
#     assert unfilled_X["ord1"].iloc[1] == pytest.approx(float("nan"))
#     assert unfilled_X["quant1"].iloc[1] == pytest.approx(float("nan"))


# def test_features_update(features):
#     mock_values = {
#         "cat1": GroupedList(content={"a": ["a1", "a2"]}),
#         "ord1": GroupedList(content={"low": ["low1", "low2"]}),
#     }

#     for feature in features:
#         feature.update = lambda *args, **kwargs: None

#     features.update(mock_values)

#     for feature in features.categoricals + features.ordinals:
#         assert feature.version in mock_values


# def test_features_update_labels(features):
#     for feature in features:
#         feature.update_labels = lambda *args, **kwargs: None

#     features.update_labels()

#     for feature in features:
#         assert hasattr(feature, "labels")


def test_features_get_qualitatives(features):
    """test Features get_qualitatives"""
    qualitatives = features.qualitatives
    assert len(qualitatives) == 4
    assert all(isinstance(feature, QualitativeFeature) for feature in qualitatives)


def test_features_get_quantitatives(features):
    """test Features get_quantitatives"""
    quantitatives = features.quantitatives
    assert len(quantitatives) == 2
    assert all(isinstance(feature, QuantitativeFeature) for feature in quantitatives)


def test_features_get_ordinals(features):
    """test Features get_ordinals"""
    ordinals = features.ordinals
    assert len(ordinals) == 2
    assert all(isinstance(feature, OrdinalFeature) for feature in ordinals)


def test_features_get_categoricals(features):
    """test Features get_categoricals"""
    categoricals = features.categoricals
    assert len(categoricals) == 2
    assert all(isinstance(feature, CategoricalFeature) for feature in categoricals)


def test_features_set_dropna(features):
    """test dropna setter"""
    for feature in features:
        feature.values = GroupedList([1, 2, 3])
    features.dropna = True
    for feature in features:
        assert feature.dropna

    assert features.dropna
    assert features._dropna

    features.dropna = False
    for feature in features:
        assert not feature.dropna

    assert not features.dropna
    assert not features._dropna


def test_features_content(features):
    """test content functionnality"""

    for feature in features:
        feature.values = GroupedList([1, 2, 3])
    content = features.content
    assert isinstance(content, dict)
    assert all(isinstance(value, dict) for value in content.values())
    assert all(feature.version in content for feature in features)
    assert all(content.get(feature.version) == feature.content for feature in features)


def test_features_to_json(features):
    """test to_json functionnality"""
    json_data = features.to_json(False)
    assert isinstance(json_data, dict)
    for name, json_feature in json_data.items():
        if name != "is_fitted":
            assert isinstance(json_feature, dict)
        else:
            assert isinstance(json_feature, bool)
    assert all(feature.version in json_data for feature in features)
    assert all(json_data.get(feature.version) == feature.to_json(False) for feature in features)
    json.dumps(json_data)


def test_features_to_list(features):
    """test to_list functionnality"""
    feature_list = features.to_list()
    assert isinstance(feature_list, list)
    assert len(feature_list) == len(features.categoricals) + len(features.ordinals) + len(features.quantitatives)


def test_features_to_dict(features):
    """test to_dict functionnality"""
    for feature in features:
        feature.version = feature.name + "_v2"
        feature.values = GroupedList([1, 2, 3])
    feature_dict = features.to_dict()
    assert isinstance(feature_dict, dict)
    assert len(feature_dict) == len(features.categoricals) + len(features.ordinals) + len(features.quantitatives)
    assert all(isinstance(value, BaseFeature) for value in feature_dict.values())
    assert all(feature.version in feature_dict for feature in features)
    assert not any(feature.name in feature_dict for feature in features)
    assert all(feature_dict.get(feature.version) == feature for feature in features)


def test_features_load(features):
    """test load functionnality"""
    json_data = features.to_json()
    loaded_features = Features.load(json_data)
    assert isinstance(loaded_features, Features)
    assert len(loaded_features) == len(features)
    assert all(feature.name in get_names(loaded_features) for feature in features)
    assert all(
        isinstance(loaded_features(feature.version), CategoricalFeature)
        for feature in get_categorical_features(loaded_features)
    )
    assert all(
        isinstance(loaded_features(feature.version), OrdinalFeature)
        for feature in get_ordinal_features(loaded_features)
    )
    assert all(
        isinstance(loaded_features(feature.version), QuantitativeFeature)
        for feature in get_quantitative_features(loaded_features)
    )


def test_features_get_summaries(features):
    """test get_summaries functionnality"""
    for feature in features:
        if feature.values.is_empty():
            feature.values = GroupedList([1, 2, 3])
    summaries = features.summary
    assert isinstance(summaries, pd.DataFrame)
    summary_features = list(summaries.reset_index(drop=False)["feature"])
    for feature in features:
        assert feature.__repr__() in summary_features


def test_features_add_feature_versions(features):
    """test add_feature_versions functionnality"""
    raw_categoricals = features.categoricals
    raw_ordinals = features.ordinals
    raw_quantitatives = features.quantitatives

    new_classes = ["A", "B"]
    features.add_feature_versions(new_classes)
    assert len(features.categoricals) == len(raw_categoricals) * len(new_classes)
    assert all(feature.name in get_names(features.categoricals) for feature in raw_categoricals)
    assert len(features.ordinals) == len(raw_ordinals) * len(new_classes)
    assert all(feature.name in get_names(features.ordinals) for feature in raw_ordinals)
    assert len(features.quantitatives) == len(raw_quantitatives) * len(new_classes)
    assert all(feature.name in get_names(features.quantitatives) for feature in raw_quantitatives)


# def test_features_get_version_group(features):
#     group = features.get_version_group("classA")
#     assert isinstance(group, list)
#     assert all(feature.version_tag == "classA" for feature in group)


def test_features_init() -> None:
    """Tests Features initialization"""

    feature1 = QuantitativeFeature("feature1")
    feature2 = QuantitativeFeature("feature2")
    feature3 = CategoricalFeature("feature3")
    feature4 = OrdinalFeature("feature4", values=["a", "b", "c"])
    features = Features.from_list([feature1, feature2, feature3, feature4])
    assert feature1 in features
    assert feature2 in features
    assert feature3 in features
    assert feature4 in features


def test_features_add_combines_mixed_fit_state() -> None:
    """`+` merges a carved (fitted) qualitative set with a raw quantitative set."""
    from AutoCarver.selectors.utils.base_selector import get_typed_features

    carved = CategoricalFeature("carved_cat")
    carved.is_fitted = True
    ordinal = OrdinalFeature("carved_ord", values=["a", "b", "c"])
    ordinal.is_fitted = True
    qualitatives = Features.from_list([carved, ordinal])

    quantitatives = Features(numericals=["num1", "num2"])

    combined = qualitatives + quantitatives

    # union of versions, no duplicates
    assert set(combined.versions) == {"carved_cat", "carved_ord", "num1", "num2"}
    assert len(combined) == 4

    # per-feature fit state preserved
    assert combined("carved_cat").is_fitted and combined("carved_ord").is_fitted
    assert not combined("num1").is_fitted and not combined("num2").is_fitted

    # selector routes fitted qualitatives and raw numericals to their own buckets
    typed = get_typed_features(combined)
    assert {f.version for f in typed["quantitatives"]} == {"num1", "num2"}
    assert {f.version for f in typed["qualitatives"]} == {"carved_cat", "carved_ord"}


def test_features_add_dedupes_on_version_clash() -> None:
    """Adding overlapping sets dedupes by version (right operand wins)."""
    features = Features(categoricals=["a"], numericals=["b"])
    combined = features + features
    assert len(combined) == len(features)
    assert set(combined.versions) == {"a", "b"}


def test_features_add_rejects_str() -> None:
    """`+` with a non-feature returns NotImplemented, so Python raises TypeError."""
    features = Features(categoricals=["a"])
    with raises(TypeError):
        _ = features + "b"


def test_features_empty_error_names_numericals() -> None:
    """The no-feature error names the current argument, numericals"""
    with raises(ValueError, match="numericals"):
        Features()


def test_features_load_empty_only_when_fitted() -> None:
    """A fitted set may have lost all its features, whereas a new one needs some"""
    loaded = Features.load({"is_fitted": True})
    assert len(loaded) == 0 and loaded.is_fitted

    with raises(ValueError, match="No feature passed"):
        Features.load({"is_fitted": False})
    with raises(ValueError, match="No feature passed"):
        Features.from_list([])
