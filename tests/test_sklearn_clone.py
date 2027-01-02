"""Carvers and discretizers work with the tools of scikit-learn that clone an estimator."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

from AutoCarver import BinaryCarver, ContinuousCarver, MulticlassCarver, OneVsRestCarver, OrdinalCarver
from AutoCarver.combinations import KendallTauCCombinations, TschuprowtCombinations
from AutoCarver.discretizers import (
    CategoricalDiscretizer,
    ContinuousDiscretizer,
    Discretizer,
    NestedDiscretizer,
    OrdinalDiscretizer,
    QualitativeDiscretizer,
    QuantitativeDiscretizer,
)
from AutoCarver.discretizers.utils.type_discretizers import StringDiscretizer, TimedeltaDiscretizer
from AutoCarver.features import Features


def _sample(n: int = 600) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"num": rng.normal(size=n), "cat": rng.choice(["a", "b", "c"], n)})
    return X, pd.Series((X["num"] + rng.normal(size=n) > 0).astype(int), name="target")


@pytest.mark.parametrize("config", [None, {"verbose": False, "min_freq_alpha": 0.1}])
@pytest.mark.parametrize(
    "estimator_cls",
    [
        BinaryCarver,
        ContinuousCarver,
        MulticlassCarver,
        OneVsRestCarver,
        OrdinalCarver,
        CategoricalDiscretizer,
        ContinuousDiscretizer,
        Discretizer,
        NestedDiscretizer,
        OrdinalDiscretizer,
        QualitativeDiscretizer,
        QuantitativeDiscretizer,
        StringDiscretizer,
        TimedeltaDiscretizer,
    ],
)
def test_clone(estimator_cls, config: dict | None) -> None:
    estimator = estimator_cls(Features(numericals=["num"]), min_freq=0.1, config=config)
    cloned = clone(estimator)
    assert type(cloned) is estimator_cls
    assert cloned.config == estimator.config
    assert cloned.min_freq == 0.1
    assert cloned.features.versions == ["num"] and cloned.features is not estimator.features


def test_clone_of_a_fitted_carver_can_be_fitted_again() -> None:
    X, y = _sample()
    carver = BinaryCarver(Features(numericals=["num"], categoricals=["cat"]), min_freq=0.1).fit(X, y)
    cloned = clone(carver)
    assert not cloned.is_fitted
    pd.testing.assert_frame_equal(cloned.fit(X, y).transform(X), carver.transform(X))


def test_the_evaluator_given_is_left_as_is() -> None:
    """Otherwise the clone gets an evaluator that already holds the scale, and refuses both."""
    evaluator = KendallTauCCombinations()
    target_rate = evaluator.target_rate
    carver = OrdinalCarver(
        Features(numericals=["num"]), combination_evaluator=evaluator, target_scale="level", config={"verbose": True}
    )
    assert evaluator.target_rate is target_rate and not evaluator.verbose
    assert type(clone(carver).combination_evaluator.target_rate) is type(carver.combination_evaluator.target_rate)


def test_set_params() -> None:
    carver = BinaryCarver(Features(numericals=["num"]), min_freq=0.1)
    assert carver.set_params(min_freq=0.2, combination_evaluator=TschuprowtCombinations()) is carver
    assert carver.min_freq == carver.get_params()["min_freq"] == 0.2
    assert isinstance(carver.combination_evaluator, TschuprowtCombinations)
    with pytest.raises(ValueError, match="nope"):
        carver.set_params(nope=1)


def test_pipeline_in_cross_validation_and_grid_search() -> None:
    X, y = _sample()
    pipeline = make_pipeline(BinaryCarver(Features(numericals=["num"])), LogisticRegression())
    scores = cross_val_score(pipeline, X[["num"]], y, cv=3, scoring="roc_auc", error_score="raise")
    assert scores.min() > 0.6

    search = GridSearchCV(pipeline, {"binarycarver__max_n_mod": [2, 5]}, cv=3, scoring="roc_auc", error_score="raise")
    search.fit(X[["num"]], y)
    assert search.best_params_ == {"binarycarver__max_n_mod": 5}
