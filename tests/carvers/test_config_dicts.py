"""Configs are TypedDicts: a plain dict and the class call are interchangeable, unknown keys raise."""

from pytest import raises

from AutoCarver import ClassificationSelector, Features, SelectionConfig


def test_unknown_keys_raise():
    with raises(TypeError, match="verbos"):
        ClassificationSelector(Features(categoricals=["cat"]), 1, config={"verbos": True})


def test_selection_and_features_configs_accept_dicts():
    given = {"verbose": True}
    selector = ClassificationSelector(Features(categoricals=["cat"]), 1, config=given)
    assert selector.config == SelectionConfig(verbose=True)  # stored as given (a copy)
    assert selector.config is not given
