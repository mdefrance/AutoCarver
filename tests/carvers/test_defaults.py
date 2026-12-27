"""Smart defaults: min_freq/max_n_mod are optional, defaulting to 0.02 / 5
(the documented recommendation) so users can construct a carver without
tuning from scratch."""

import warnings

import numpy as np
import pandas as pd
import pytest

from AutoCarver import BinaryCarver, ContinuousCarver, MulticlassCarver, OneVsRestCarver, OrdinalCarver
from AutoCarver.combinations import (
    BicCombinations,
    BicContinuousCombinations,
    BicMulticlassCombinations,
    BicOrdinalCombinations,
    CramervCombinations,
    TschuprowtCombinations,
)
from AutoCarver.features import Features


def test_binary_carver_defaults():
    carver = BinaryCarver(features=Features(categoricals=["feature"]))
    assert carver.min_freq == 0.02
    assert carver.max_n_mod == 5


def test_continuous_carver_defaults():
    carver = ContinuousCarver(features=Features(categoricals=["feature"]))
    assert carver.min_freq == 0.02
    assert carver.max_n_mod == 5


def test_ordinal_carver_defaults():
    carver = OrdinalCarver(features=Features(categoricals=["feature"]))
    assert carver.min_freq == 0.02
    assert carver.max_n_mod == 5


def test_multiclass_carver_defaults():
    carver = MulticlassCarver(features=Features(categoricals=["feature"]))
    assert carver.min_freq == 0.02
    assert carver.max_n_mod == 5


def test_one_vs_rest_carver_defaults():
    carver = OneVsRestCarver(features=Features(categoricals=["feature"]))
    assert carver.min_freq == 0.02
    assert carver.max_n_mod == 5


@pytest.mark.parametrize(
    "carver_class", [BinaryCarver, ContinuousCarver, OrdinalCarver, MulticlassCarver, OneVsRestCarver]
)
def test_carver_rejects_degenerate_max_n_mod(carver_class):
    # max_n_mod=1 would carve every feature into a single constant modality:
    # all features get dropped and pass through raw
    with pytest.raises(ValueError, match="max_n_mod must be >= 2"):
        carver_class(features=Features(categoricals=["feature"]), max_n_mod=1)


@pytest.mark.parametrize(
    "carver_class, evaluator_class",
    [
        (BinaryCarver, BicCombinations),
        (OneVsRestCarver, BicCombinations),
        (MulticlassCarver, BicMulticlassCombinations),
        (OrdinalCarver, BicOrdinalCombinations),
        (ContinuousCarver, BicContinuousCombinations),
    ],
)
def test_bic_is_the_default_evaluator(carver_class, evaluator_class):
    carver = carver_class(features=Features(categoricals=["feature"]))
    assert type(carver.combination_evaluator) is evaluator_class


def _rare_sample(n_rare: int, rare_class: int = 1) -> tuple[pd.DataFrame, pd.Series]:
    y = np.full(3000, 1 - rare_class)
    y[:n_rare] = rare_class
    x = np.random.default_rng(0).normal(size=3000) + y
    return pd.DataFrame({"x": x}), pd.Series(y)


@pytest.mark.parametrize("rare_class", [0, 1])
@pytest.mark.parametrize("n_rare, evaluator_class", [(299, TschuprowtCombinations), (300, BicCombinations)])
def test_binary_default_depends_on_the_rarest_class(rare_class, n_rare, evaluator_class, tmp_path):
    X, y = _rare_sample(n_rare, rare_class)
    carver = BinaryCarver(Features(numericals=["x"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        carver.fit(X, y)
    assert type(carver.combination_evaluator) is evaluator_class
    assert any("rarest class" in str(w.message) for w in caught) == (n_rare < 300)

    carver.save(tmp_path / "carver.json")
    assert type(BinaryCarver.load(tmp_path / "carver.json").combination_evaluator) is evaluator_class


@pytest.mark.parametrize("evaluator_class", [BicCombinations, CramervCombinations])
def test_explicit_evaluator_is_never_replaced(evaluator_class, recwarn):
    X, y = _rare_sample(100)
    carver = BinaryCarver(Features(numericals=["x"]), combination_evaluator=evaluator_class()).fit(X, y)
    assert type(carver.combination_evaluator) is evaluator_class
    assert not any("rarest class" in str(w.message) for w in recwarn)


def test_one_vs_rest_picks_the_default_of_each_class():
    """Class 2 has 200 observations (T), class 1 has 1400 (BIC)."""
    y = pd.Series(np.repeat([0, 1, 2], [1400, 1400, 200]))
    X = pd.DataFrame({"x": np.random.default_rng(0).normal(size=3000) + y})
    with pytest.warns(UserWarning, match="only 200 train observations"):
        carver = OneVsRestCarver(Features(numericals=["x"])).fit(X, y)
    metrics = {f.version_tag: set(f.history.columns) & {"bic", "tschuprowt"} for f in carver.features}
    assert metrics == {"1": {"bic"}, "2": {"tschuprowt"}}
