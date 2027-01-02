"""Tests for the pre-search signal test."""

import numpy as np
import pytest

from AutoCarver.combinations.binary.binary_combination_evaluators import _top_k_partitions_chi2_dp
from AutoCarver.combinations.utils.significance import _best_grouping_scores, _level_codes, signal_p_value

BINARY = [0.8, 0.2]
FOUR_LEVELS = [0.5, 0.2, 0.2, 0.1]


def _noise_table(rng, n_obs, n_mod, levels):
    shares = np.outer(rng.dirichlet(np.full(n_mod, 5.0)), levels)
    return rng.multinomial(n_obs, shares.ravel()).reshape(n_mod, -1), shares


def _kept_share(n_tables, levels, *, n_mod=12, sort=False, with_dev=True, **kwargs):
    """Share of pure-noise features found significant at 5%."""
    kept = 0
    for seed in range(n_tables):
        rng = np.random.default_rng(seed)
        train, shares = _noise_table(rng, 2000, n_mod, levels)
        dev = rng.multinomial(1000, shares.ravel()).reshape(n_mod, -1)
        if sort:
            order = np.argsort(train @ np.arange(len(levels)) / np.maximum(train.sum(axis=1), 1))
            train, dev = train[order], dev[order]
        p_value = signal_p_value(
            train, dev if with_dev else None, max_n_mod=5, alpha=0.05, sort_modalities=sort, **kwargs
        )
        kept += p_value <= 0.05
    return kept / n_tables


@pytest.mark.parametrize(
    "levels, kwargs",
    [
        (BINARY, {}),
        (BINARY, {"with_dev": False}),
        (BINARY, {"nan_row": 11}),
        (BINARY, {"sort": True}),
        (FOUR_LEVELS, {}),
        (FOUR_LEVELS, {"ordered_target": True}),
        (FOUR_LEVELS, {"ordered_target": True, "sort": True}),
    ],
)
def test_noise_is_kept_at_the_nominal_rate(levels, kwargs):
    """5% expected on 300 tables: 10% is 4 standard errors above."""
    assert _kept_share(300, levels, **kwargs) < 0.10


def test_ignoring_the_target_sort_would_keep_noise():
    """Why ``sort_modalities`` exists: sorted noise looks like a clean trend."""
    rng = np.random.default_rng(0)
    p_values = []
    for _ in range(50):
        train, _ = _noise_table(rng, 2000, 12, BINARY)
        train = train[np.argsort(train[:, 1] / train.sum(axis=1))]
        p_values.append(signal_p_value(train, max_n_mod=5, alpha=0.05))
    assert np.mean(np.array(p_values) <= 0.05) > 0.2  # 5% expected


@pytest.mark.parametrize("n_mod", [3, 8, 15])
def test_best_score_matches_carving_search(n_mod):
    """The batched DP finds the best Tschuprow's T of the carving search."""
    rng = np.random.default_rng(n_mod)
    table = rng.integers(20, 200, size=(n_mod, 2)).astype(float)
    n_obs = table.sum()
    score = _best_grouping_scores(
        (table @ _level_codes(table.sum(axis=0), False))[None], table.sum(axis=1), 5, None, False
    )[0]
    best = _top_k_partitions_chi2_dp(
        table[:, 0], table[:, 1], max_n_mod=5, raw_index=list(range(n_mod)), sort_by="tschuprowt", top_k=1
    )[0]["tschuprowt"]
    assert np.sqrt(score / n_obs) == pytest.approx(best, rel=1e-2)


def test_nan_only_signal_is_detected():
    train = np.array([[200, 50]] * 6 + [[100, 150]])
    assert signal_p_value(train, max_n_mod=5, alpha=0.05, nan_row=6) <= 0.05


def test_dev_evidence_moves_the_p_value():
    """A weak train trend is confirmed by a dev sample that repeats it, not by one that reverses it."""
    train = np.array([[212, 38], [205, 45], [200, 50], [190, 60]])
    alone = signal_p_value(train, max_n_mod=3, alpha=1)
    assert signal_p_value(train, train, max_n_mod=3, alpha=1) < alone
    assert signal_p_value(train, train[::-1], max_n_mod=3, alpha=1) > alone


@pytest.mark.parametrize("train", [np.array([[10, 5]]), np.array([[10, 0], [12, 0]]), np.array([[10, 5], [0, 0]])])
def test_degenerate_tables_carry_no_signal(train):
    assert signal_p_value(train, max_n_mod=5, alpha=0.05) == 1.0
