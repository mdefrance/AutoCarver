"""The fast crosstab against the one of pandas."""

import numpy as np
import pandas as pd
import pytest

from AutoCarver.stats.contingency import crosstab


@pytest.mark.parametrize("target", [[0, 1], ["b", "a", "c"], [0.5, 2.0]])
def test_crosstab_is_the_pandas_one(target: list) -> None:
    rng = np.random.default_rng(0)
    x = pd.Series(rng.choice(["u", "v", "w", None], size=60), name="x")
    y = pd.Series(rng.choice(target, size=60), name="y")
    pd.testing.assert_frame_equal(crosstab(x, y), pd.crosstab(x, y))
    x[y == target[0]] = None  # a level only seen along with missing values
    pd.testing.assert_frame_equal(crosstab(x, y), pd.crosstab(x, y))
    shuffled = y.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(crosstab(x, shuffled), pd.crosstab(x, shuffled))
