"""Configs are TypedDicts: a plain dict and the class call are interchangeable, unknown keys raise."""

from pytest import raises

from AutoCarver import ClassificationSelector, Features, SelectionConfig
from AutoCarver.features import FeaturesConfig


def test_unknown_keys_raise():
    with raises(TypeError, match="verbos"):
        ClassificationSelector(Features(categoricals=["cat"]), 1, config={"verbos": True})
    with raises(TypeError, match="defaults"):
        Features(categoricals=["cat"], config={"defaults": "__OTHER__"})


def test_selection_and_features_configs_accept_dicts():
    given = {"verbose": True}
    selector = ClassificationSelector(Features(categoricals=["cat"]), 1, config=given)
    assert selector.config == SelectionConfig(verbose=True)  # stored as given (a copy)
    assert selector.config is not given

    features = Features(categoricals=["cat"], config=FeaturesConfig(default="__OTHER__"))
    assert features("cat").default == "__OTHER__"
