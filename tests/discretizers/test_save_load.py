"""Every discretizer can be saved, and loaded with the same ``transform`` output."""

import numpy as np
import pandas as pd
import pytest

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

CASES = {
    CategoricalDiscretizer: "categoricals",
    OrdinalDiscretizer: "ordinals",
    NestedDiscretizer: "nested",
    QualitativeDiscretizer: "qualitatives",
    StringDiscretizer: "qualitatives",
    ContinuousDiscretizer: "quantitatives",
    QuantitativeDiscretizer: "quantitatives",
    TimedeltaDiscretizer: "datetimes",
    Discretizer: None,  # every feature
}


def _sample(datetimes: bool) -> tuple[Features, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 500
    X = pd.DataFrame(
        {
            "color": rng.choice(["red", "blue", "green", "rare"], n, p=[0.5, 0.3, 0.19, 0.01]),
            "size": rng.choice(["S", "M", "L"], n, p=[0.5, 0.49, 0.01]),
            "city": rng.choice(["Paris", "Lyon", "Rome", "Bari"], n, p=[0.5, 0.01, 0.48, 0.01]),
            "amount": rng.normal(size=n),
        }
    )
    X["country"] = X["city"].map({"Paris": "FR", "Lyon": "FR", "Rome": "IT", "Bari": "IT"})
    X["day"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    features = Features(
        categoricals=["color"],
        ordinals={"size": ["S", "M", "L"]},
        nested={"city": ["country"]},
        numericals=["amount"],
        datetimes=[("day", "2026-01-01")] if datetimes else None,
    )
    return features, X, pd.Series(rng.integers(0, 2, n), name="target")


@pytest.mark.parametrize("discretizer_cls", CASES)
def test_save_and_load(discretizer_cls, tmp_path) -> None:
    kind = CASES[discretizer_cls]
    # ContinuousDiscretizer takes numbers only
    features, X, y = _sample(datetimes=discretizer_cls is not ContinuousDiscretizer)
    min_freq = {} if discretizer_cls in (StringDiscretizer, TimedeltaDiscretizer) else {"min_freq": 0.1}
    discretizer = discretizer_cls(features=features if kind is None else getattr(features, kind), **min_freq)
    expected = discretizer.fit(X, y).transform(X)

    path = tmp_path / "discretizer.json"
    discretizer.save(path)
    loaded = discretizer_cls.load(path)
    assert type(loaded) is discretizer_cls
    pd.testing.assert_frame_equal(loaded.transform(X), expected)
