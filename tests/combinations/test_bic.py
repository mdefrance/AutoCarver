"""BIC-based evaluators, and the NaN fan-out they share with the ordinal/multiclass ones."""

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from AutoCarver import BinaryCarver, ContinuousCarver, MulticlassCarver, OrdinalCarver
from AutoCarver.combinations import (
    BicCombinations,
    BicContinuousCombinations,
    BicMulticlassCombinations,
    BicOrdinalCombinations,
    CombinationEvaluator,
    KendallTauCCombinations,
    KruskalCombinations,
    TschuprowtMulticlassCombinations,
)
from AutoCarver.combinations.utils.combinations import combination_formatter, consecutive_combinations
from AutoCarver.features import Features

CASES = {
    "binary": (BinaryCarver, BicCombinations),
    "multiclass": (MulticlassCarver, BicMulticlassCombinations),
    "ordinal": (OrdinalCarver, BicOrdinalCombinations),
    "continuous": (ContinuousCarver, BicContinuousCombinations),
}


def _sample(target: str, seed: int, n: int = 1500, nan: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    signal = np.sin(2 * x) + rng.normal(size=n)
    levels = np.digitize(signal, [-0.5, 0.7])
    y = {
        "binary": (signal > 0.5).astype(int),
        "multiclass": np.array(["a", "b", "c"])[levels],
        "ordinal": levels + 1,
        "continuous": signal + 1000,  # far from 0: sums of squares must not lose precision
    }[target]
    if nan:
        x = np.where(rng.random(n) < 0.1, np.nan, x)
    return pd.DataFrame({"x": x}), pd.Series(y, name="target")


def _fit(target: str, evaluator, *, nan: bool = False, dev: bool = False, min_freq: float = 0.1):
    X, y = _sample(target, 1, nan=nan)
    carver = CASES[target][0](Features(numericals=["x"]), min_freq=min_freq, combination_evaluator=evaluator)
    kwargs = {}
    if dev:
        kwargs["X_dev"], kwargs["y_dev"] = _sample(target, 2, n=900, nan=nan)
    return carver.fit(X.copy(), y, **kwargs), X, y


def _bic_gain(y: np.ndarray, groups: np.ndarray, target: str) -> float:
    """Textbook BIC of one group minus BIC of ``groups`` (continuous target capped at its 1% and 99% quantiles)."""
    n, k = len(y), len(np.unique(groups))
    if target == "continuous":
        y = np.clip(y, np.quantile(y, 0.01, method="higher"), np.quantile(y, 0.99, method="lower"))
        sse = sum(((y[groups == g] - y[groups == g].mean()) ** 2).sum() for g in np.unique(groups))
        return n * math.log(((y - y.mean()) ** 2).sum() / sse) - math.log(n) * (k - 1)

    def deviance(values: np.ndarray) -> float:
        _, counts = np.unique(values, return_counts=True)
        return -2 * float((counts * np.log(counts / counts.sum())).sum())

    n_classes = len(np.unique(y))
    fit = sum(deviance(y[groups == g]) for g in np.unique(groups))
    return deviance(y) - fit - math.log(n) * (k - 1) * (n_classes - 1)


def _evaluator_on(target: str, x: np.ndarray, y: np.ndarray):
    evaluator = CASES[target][1]()
    if target == "continuous":
        xagg = pd.Series({m: list(y[x == m]) for m in np.unique(x)})
    else:
        xagg = pd.crosstab(x, y)
    evaluator.samples.set(train=xagg)
    evaluator.max_n_mod = 4
    return evaluator


@pytest.mark.parametrize("target", CASES)
def test_top_k_is_every_partition_ranked_by_textbook_bic(target: str) -> None:
    rng = np.random.default_rng(3)
    x = rng.integers(0, 7, 400)
    y = _sample(target, 4, n=400)[1].to_numpy()
    labels = list(range(7))
    found = _evaluator_on(target, x, y)._top_k_partitions(labels, top_k=1000)

    expected = {}
    for k in range(2, 5):
        for cuts in itertools.combinations(range(1, 7), k - 1):
            expected[cuts] = _bic_gain(y, np.searchsorted(cuts, x, side="right"), target)
    assert len(found) == len(expected)
    for entry in found:
        cuts = tuple(group[0] for group in entry["combination"][1:])
        assert entry["bic"] == pytest.approx(expected[cuts], rel=1e-6, abs=1e-6)
    assert [e["bic"] for e in found] == sorted((e["bic"] for e in found), reverse=True)


@pytest.mark.parametrize("target", CASES)
def test_missing_values_are_tried_everywhere(target: str) -> None:
    """Every partition, with missing values in each group or alone, ranked by textbook BIC."""
    rng = np.random.default_rng(3)
    x = rng.integers(0, 7, 400)  # 6 is the missing value
    y = _sample(target, 4, n=400)[1].to_numpy()
    found = _evaluator_on(target, x, y)._top_k_partitions(list(range(6)), top_k=1000, nan=6)

    expected = {}
    for k in range(1, 5):
        for cuts in itertools.combinations(range(1, 6), k - 1):
            groups = np.searchsorted(cuts, x, side="right")
            for nan_group in range(k + 1):  # k: alone
                n_groups = max(k, nan_group + 1)
                if 2 <= n_groups <= 4:
                    expected[cuts, nan_group] = _bic_gain(y, np.where(x == 6, nan_group, groups), target)
    assert len(found) == len(expected)
    for entry in found:
        combination = entry["combination"]
        nan_group = next(i for i, group in enumerate(combination) if 6 in group)
        cuts = tuple(group[0] for group in combination[1:] if group != [6])
        assert entry["bic"] == pytest.approx(expected[cuts, nan_group], rel=1e-6, abs=1e-6)
    assert [e["bic"] for e in found] == sorted((e["bic"] for e in found), reverse=True)


@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("escalate", [False, True])
def test_allowing_more_modalities_never_gives_a_worse_grouping(nan: bool, escalate: bool, monkeypatch) -> None:
    """The best partitions of each size are kept, so the ones found with a lower ``max_n_mod`` still are."""
    monkeypatch.setattr(BicCombinations, "dp_top_k_initial", 4)
    for seed in range(1, 6):
        X, y = _sample("binary", seed, nan=nan)
        X_dev, y_dev = _sample("binary", seed + 100, n=500, nan=nan)
        gains = []
        for max_n_mod in range(3, 7):
            features = Features(numericals=["x"])
            carver = BinaryCarver(
                features,
                min_freq=0.15,
                max_n_mod=max_n_mod,
                combination_evaluator=BicCombinations(),
                config={"dp_escalate": escalate},
            )
            carver.fit(X.copy(), y, X_dev=X_dev.copy(), y_dev=y_dev)
            history = carver.features[0].history if len(carver.features) else None
            gains.append(-math.inf if history is None else history.loc[history["viable"] == True, "bic"].iloc[-1])  # noqa: E712
        assert gains == sorted(gains), seed


@pytest.mark.parametrize("target", CASES)
def test_empty_modality_and_labels_without_missing_values(target: str) -> None:
    """An empty modality joins a neighbour; labels left out of the search do not weigh in."""
    rng = np.random.default_rng(3)
    x = rng.integers(0, 5, 400)
    y = _sample(target, 4, n=400)[1].to_numpy()
    searched = x < 4
    best = _evaluator_on(target, x, y)._top_k_partitions([0, 1, "empty", 2, 3], top_k=50)[0]
    leaders = {m: i for i, group in enumerate(best["combination"]) for m in group}
    assert "empty" in leaders and len({leaders[m] for m in range(4)}) == len(best["combination"])
    groups = np.array([leaders[m] for m in x[searched]])
    assert best["bic"] == pytest.approx(_bic_gain(y[searched], groups, target), rel=1e-6)


@pytest.mark.parametrize("target", CASES)
@pytest.mark.parametrize("nan", [False, True])
def test_carver_fit_and_round_trip(target: str, nan: bool, tmp_path) -> None:
    carver, X, y = _fit(target, CASES[target][1](), nan=nan, dev=True)
    codes = carver.transform(X)["x"]
    assert codes.nunique() > 1
    assert codes.value_counts(normalize=True).min() > 0.05

    history = carver.features[0].history
    assert "bic" in history.columns

    path = tmp_path / "carver.json"
    carver.save(path)
    loaded = CASES[target][0].load(path)
    assert type(loaded.combination_evaluator) is CASES[target][1]
    pd.testing.assert_series_equal(loaded.transform(X)["x"], codes)


@pytest.mark.parametrize("target", CASES)
def test_degenerate_samples_have_no_gain(target: str) -> None:
    y = np.array([1.0, 1.0, 1.0, 1.0]) if target == "continuous" else np.array([0, 1, 0, 1])
    evaluator = _evaluator_on(target, np.zeros(4, dtype=int), y)
    assert evaluator._association_measure(evaluator.samples.train)["bic"] is None
    assert evaluator._top_k_partitions([0], top_k=10) == []


def test_one_extreme_target_value_does_not_change_the_groups() -> None:
    X, y = _sample("continuous", 1)
    dirty = y.copy()
    dirty.iloc[0] *= 1000
    codes = []
    for target in (y, dirty):
        carver = ContinuousCarver(Features(numericals=["x"]), min_freq=0.1).fit(X.copy(), target)
        codes.append(carver.transform(X)["x"])
    assert codes[0].nunique() > 2
    pd.testing.assert_series_equal(*codes)


@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("evaluator_cls", [BicContinuousCombinations, KruskalCombinations])
def test_one_extreme_target_value_does_not_drop_the_feature(evaluator_cls, nan: bool) -> None:
    """Same bins as with the clean target, with a dev sample, missing values included."""
    X, y = _sample("continuous", 1, nan=nan)
    dev = dict(zip(("X_dev", "y_dev"), _sample("continuous", 2, n=900, nan=nan), strict=True))
    codes = []
    for value in (y.min(), 1e9):
        y.iloc[int(y.argmin())] = value
        carver = ContinuousCarver(Features(numericals=["x"]), min_freq=0.1, combination_evaluator=evaluator_cls())
        codes.append(carver.fit(X.copy(), y, **dev).transform(X)["x"])
    assert codes[0].nunique() > 2
    pd.testing.assert_series_equal(*codes)


@pytest.mark.parametrize("evaluator_cls", [BicContinuousCombinations, KruskalCombinations])
@pytest.mark.parametrize("dirty_sample", ["train", "dev", "fold"])
def test_one_extreme_target_value_does_not_break_the_robustness_checks(dirty_sample: str, evaluator_cls) -> None:
    """Target means are compared between samples with the target capped at the limits read on train."""
    samples = {name: _sample("continuous", seed) for seed, name in enumerate(("train", "dev", "fold"), start=1)}
    codes = []
    for dirty in (False, True):
        if dirty:
            y = samples[dirty_sample][1]
            y.iloc[int(samples[dirty_sample][0]["x"].argmin())] = 1e6 * y.abs().max()
        evaluator = evaluator_cls()
        xaggs = [y.groupby(pd.qcut(X["x"], 6, labels=False)).apply(list) for X, y in samples.values()]
        evaluator.samples.set(train=xaggs[0], dev=xaggs[1], folds=xaggs[2:])
        evaluator.min_freq, evaluator.max_n_mod = 0.1, 4
        evaluator._cache_modality_stats()
        viable = []
        for combination in consecutive_combinations(list(range(6)), 4):
            entry = {"combination": combination, "index_to_groupby": combination_formatter(combination)}
            results = evaluator._test_robustness(evaluator._test_viability_train(entry), entry)
            viable.append((combination, results["viable"]))
        codes.append(sorted(viable))
    assert any(ok for _, ok in codes[0])
    assert codes[0] == codes[1]


@pytest.mark.parametrize("evaluator_cls", [BicContinuousCombinations, KruskalCombinations])
def test_dev_and_folds_are_capped_at_the_train_limits(evaluator_cls) -> None:
    """Nothing is learned on the samples used for validation."""
    train = pd.Series({"a": [float(v) for v in range(100)], "b": [float(v) for v in range(100, 200)]})
    other = pd.Series({"a": [-1e6, 50.0], "b": [150.0, 1e6]})
    evaluator = evaluator_cls()
    evaluator.samples.set(train=train, dev=other)
    evaluator._cache_modality_stats()
    low, high = evaluator._limits(np.arange(200.0))
    assert 0 < low < high < 199
    np.testing.assert_allclose(evaluator._get_dev_modality_stats()["sum_y_per_mod"], [low + 50, 150 + high])
    # folds are tested by taking the place of dev
    evaluator.samples.set(train=train, folds=[other * 1])
    evaluator.samples.dev = evaluator.samples.folds[0]
    np.testing.assert_allclose(evaluator._get_dev_modality_stats()["sum_y_per_mod"], [low + 50, 150 + high])


@pytest.mark.parametrize("evaluator_cls", [BicContinuousCombinations, KruskalCombinations])
def test_a_dev_target_outside_of_the_train_limits_drops_the_feature(evaluator_cls) -> None:
    """The train limits no longer apply to dev: the groups can not be validated."""
    X, y = _sample("continuous", 1)
    X_dev, y_dev = _sample("continuous", 2, n=900)
    kept = []
    for shift in (0, 1000):
        features = Features(numericals=["x"])
        carver = ContinuousCarver(features, min_freq=0.1, combination_evaluator=evaluator_cls())
        carver.fit(X.copy(), y, X_dev=X_dev.copy(), y_dev=y_dev + shift)
        kept.append(len(carver.features))
    assert kept == [1, 0]


def test_fitted_statistics_show_the_raw_target_means() -> None:
    X, y = _sample("continuous", 1)
    y.iloc[0] *= 1000
    carver = ContinuousCarver(Features(numericals=["x"]), min_freq=0.1).fit(X.copy(), y)
    means = y.groupby(carver.transform(X)["x"]).mean()
    np.testing.assert_allclose(carver.features[0].statistics["target_mean"].to_numpy(float), means, rtol=1e-6)


def test_target_almost_always_equal_to_one_value_is_not_erased() -> None:
    """Under 1% of non-zero amounts, both quantiles are 0: nothing is capped."""
    x, y = np.repeat([0, 1], 1000), np.zeros(2000)
    y[1000:1012] = 50.0
    evaluator = _evaluator_on("continuous", x, y)
    plain = 2000 * math.log(((y - y.mean()) ** 2).sum() / ((y[1000:] - y[1000:].mean()) ** 2).sum())
    assert evaluator._association_measure(evaluator.samples.train)["bic"] == pytest.approx(plain - math.log(2000))


@pytest.mark.parametrize(
    "target, evaluator_cls",
    [
        *((target, bic) for target, (_, bic) in CASES.items()),
        ("multiclass", TschuprowtMulticlassCombinations),
        ("ordinal", KendallTauCCombinations),
    ],
)
def test_nan_fanout_after_failure_matches_the_full_enumeration(target: str, evaluator_cls, monkeypatch) -> None:
    """When no non-missing grouping is viable, the fan-out finds what listing every combination finds."""
    monkeypatch.setattr(CombinationEvaluator, "_search_escalating", lambda self, run_dp: None)

    def enumerate_all(self, best_combination):
        return CombinationEvaluator._get_best_combination_with_nan(self, best_combination)

    fast, X, _ = _fit(target, evaluator_cls(), nan=True, dev=True, min_freq=0.15)
    slow_cls = type("Slow", (evaluator_cls,), {"_get_best_combination_with_nan": enumerate_all})
    slow, _, _ = _fit(target, slow_cls(), nan=True, dev=True, min_freq=0.15)
    codes = fast.transform(X)["x"]
    assert codes.nunique() > 1
    pd.testing.assert_series_equal(codes, slow.transform(X)["x"])


@pytest.mark.parametrize(
    "evaluator_cls, target", [(TschuprowtMulticlassCombinations, "multiclass"), (KendallTauCCombinations, "ordinal")]
)
def test_nan_fanout_after_failure_does_not_list_every_combination(evaluator_cls, target: str, monkeypatch) -> None:
    monkeypatch.setattr(CombinationEvaluator, "_search_escalating", lambda self, run_dp: None)
    monkeypatch.setattr(
        "AutoCarver.combinations.utils.combination_evaluator.nan_combinations",
        lambda *_: pytest.fail("every combination was listed"),
    )
    _fit(target, evaluator_cls(), nan=True, min_freq=0.15)
