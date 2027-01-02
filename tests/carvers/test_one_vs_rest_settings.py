"""Settings given to OneVsRestCarver reach the carver of each class, and what each of them drops is kept."""

import numpy as np
import pandas as pd

from AutoCarver import Features, OneVsRestCarver
from AutoCarver.combinations import TschuprowtCombinations
from AutoCarver.combinations.binary.binary_target_rates import Woe


def _sample() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    y = pd.Series(rng.choice(["high", "low", "mid"], 1500), name="target")
    num = y.map({"low": 0.0, "mid": 2.0, "high": 4.0}) + rng.normal(size=1500)
    return pd.DataFrame({"num": num}), y


def test_custom_target_rate() -> None:
    X, y = _sample()
    evaluator = TschuprowtCombinations(target_rate=Woe())
    carver = OneVsRestCarver(Features(numericals=["num"]), combination_evaluator=evaluator).fit(X, y)
    assert [feature.version for feature in carver.features] == ["num__y=low", "num__y=mid"]
    for feature in carver.features:
        assert "woe" in feature.statistics.columns


def test_dropped_features(tmp_path) -> None:
    X, y = _sample()
    X["noise"] = np.random.default_rng(1).normal(size=len(X))
    carver = OneVsRestCarver(Features(numericals=["num", "noise"])).fit(X, y)
    dropped = ["noise__y=low", "noise__y=mid"]
    assert [feature.version for feature in carver.dropped_features] == dropped
    assert set(carver.summary.query("dropped").index.get_level_values("feature")) == {
        str(feature) for feature in carver.dropped_features
    }

    path = tmp_path / "carver.json"
    carver.save(path)
    loaded = OneVsRestCarver.load(path)
    assert [feature.version for feature in loaded.dropped_features] == dropped
    pd.testing.assert_frame_equal(loaded.transform(X), carver.transform(X))
