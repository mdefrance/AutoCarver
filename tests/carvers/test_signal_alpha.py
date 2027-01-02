"""Carvers drop features without signal before searching their groupings."""

import numpy as np
import pandas as pd
import pytest

from AutoCarver import BinaryCarver, ContinuousCarver, Features, MulticlassCarver, OrdinalCarver

NOISE = [f"noise_{i}" for i in range(8)]


def _sample(seed, target, n=3000):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({name: rng.normal(size=n) for name in NOISE + ["signal"]})
    X["noise_cat"] = rng.choice(list("abcdefgh"), size=n)
    X["signal_nan"] = np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n))
    latent = X["signal"] + X["signal_nan"].isna() + rng.normal(size=n)
    if target == "continuous":
        return X, latent
    if target == "binary":
        return X, (latent > 1).astype(int)
    levels = pd.cut(latent, [-np.inf, 0, 1, np.inf], labels=[0, 1, 2]).astype(int)
    return X, levels.map({0: "low", 1: "mid", 2: "high"}) if target == "multiclass" else levels


def _fit(carver_cls, target, with_dev=True, **config):
    X, y = _sample(0, target)
    dev = dict(zip(("X_dev", "y_dev"), _sample(1, target))) if with_dev else {}
    features = Features(numericals=[*NOISE, "signal", "signal_nan"], categoricals=["noise_cat"])
    return carver_cls(features=features, min_freq=0.05, max_n_mod=4, config=config).fit(X, y, **dev)


@pytest.mark.parametrize("with_dev", [True, False])
@pytest.mark.parametrize(
    "carver_cls, target",
    [
        (BinaryCarver, "binary"),
        (ContinuousCarver, "continuous"),
        (MulticlassCarver, "multiclass"),
        (OrdinalCarver, "ordinal"),
    ],
)
def test_noise_dropped_signal_kept(carver_cls, target, with_dev):
    carver = _fit(carver_cls, target, with_dev)
    kept = {feature.name for feature in carver.features}
    assert {"signal", "signal_nan"} <= kept
    assert len(kept) <= 4  # 9 noise features, tested at 5%


def test_drop_reason_is_reported_without_a_search():
    carver = _fit(BinaryCarver, "binary")
    reasons = carver.summary.query("dropped")["dropped_reason"]
    assert reasons.str.contains("No significant association with the target").any()
    dropped = next(f for f in carver.dropped_features if "No significant" in str(f.history["train"].iloc[-1]))
    assert len(dropped.history) == 2  # raw distribution + rejection


def test_none_skips_the_test():
    carver = _fit(BinaryCarver, "binary", with_dev=False, signal_alpha=None)
    assert len(carver.dropped_features) == 0


def test_same_result_in_parallel():
    serial, parallel = _fit(BinaryCarver, "binary"), _fit(BinaryCarver, "binary", n_jobs=2)
    assert sorted(serial.features.versions) == sorted(parallel.features.versions)


@pytest.mark.parametrize("signal_alpha", [None, 0.2])
def test_signal_alpha_survives_save_load(tmp_path, signal_alpha):
    carver = _fit(BinaryCarver, "binary", signal_alpha=signal_alpha)
    carver.save(tmp_path / "carver.json")
    assert BinaryCarver.load(tmp_path / "carver.json").config["signal_alpha"] == signal_alpha
