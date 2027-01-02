"""Test of "does this feature carry any signal?", accounting for the grouping search.

The best of thousands of groupings looks associated with the target even on pure noise, so its
own chi² (or Kruskal H) p-value is meaningless. The train test uses the standard remedy, shared by
maximally selected statistics and conditional inference trees: shuffle the target, redo the *whole*
search, and count how often it does as well as on the real data. The dev test is a single
directional question, so it needs no such correction: do modalities with a high target rate on
train also have a high one on dev?
"""

import math

import numpy as np
from scipy.stats import norm, random_table

from AutoCarver.combinations.utils.dp import top_k_partitions

# shuffles are scored in batches, so that clear noise stops after the first one
_BATCH = 100
_N_SHUFFLES = 499


def signal_p_value(
    train: np.ndarray,
    dev: np.ndarray | None = None,
    *,
    max_n_mod: int,
    alpha: float,
    nan_row: int | None = None,
    ordered_target: bool = False,
    sort_modalities: bool = False,
) -> float:
    """p-value of a feature's association with the target, from its raw crosstab(s).

    Train and dev p-values are combined as z-scores weighted by the square root of their sample
    sizes (weighted Stouffer), so weak evidence on both samples adds up.

    Parameters
    ----------
    train, dev : np.ndarray
        ``(n_modalities, n_levels)`` counts with aligned rows and columns, modalities in the
        feature's order.
    max_n_mod : int
        Maximum number of groups searched, the one of NaNs included.
    alpha : float
        Level the p-value is compared to. Shuffling stops as soon as it is out of reach, so the
        p-value is only a rough estimate when it is well above ``alpha``.
    nan_row : int, optional
        Row of the NaN modality, which can join any group or stand alone.
    ordered_target : bool
        Whether target levels are ordered (Kruskal's H on midranks) or not (Pearson's chi²).
    sort_modalities : bool
        For features whose modalities were sorted by target rate: that sort is part of the
        search, so it is redone on every shuffle.
    """
    train = np.asarray(train, dtype=float)
    observed_levels = train.sum(axis=0) > 0
    train = train[:, observed_levels]
    if (train.sum(axis=1) > 0).sum() < 2 or train.shape[1] < 2:
        return 1.0
    sizes, levels = train.sum(axis=1), train.sum(axis=0)
    codes = _level_codes(levels, ordered_target)

    def score(tables: np.ndarray) -> np.ndarray:
        return _best_grouping_scores(tables @ codes, sizes, max_n_mod, nan_row, sort_modalities)

    # dev first: it sets how small the train p-value has to be
    dev_z, dev_share, train_alpha = 0.0, 0.0, alpha
    if dev is not None:
        dev = np.asarray(dev, dtype=float)[:, observed_levels]
        dev_z = _replication_z_score(train, dev, codes, max_n_mod, nan_row)
        dev_share = dev.sum() / (train.sum() + dev.sum())
        needed_z = (norm.isf(alpha) - math.sqrt(dev_share) * dev_z) / math.sqrt(1 - dev_share)
        train_alpha = float(norm.sf(needed_z))

    observed = score(train[None])[0]
    draws = random_table(sizes.astype(int), levels.astype(int), seed=np.random.default_rng(0))
    hits, done = 0, 0
    while done < _N_SHUFFLES and (hits + 1) / (_N_SHUFFLES + 1) <= train_alpha:
        size = min(_BATCH, _N_SHUFFLES - done)
        hits += int((score(draws.rvs(size=size)) >= observed - 1e-9).sum())
        done += size
    train_p = (hits + 1) / (done + 1)
    if dev is None:
        return train_p
    # p=1 has no finite z-score
    train_z = norm.isf(min(train_p, 1 - 1 / (_N_SHUFFLES + 1)))
    return float(norm.sf(math.sqrt(1 - dev_share) * train_z + math.sqrt(dev_share) * dev_z))


def _level_codes(levels: np.ndarray, ordered_target: bool) -> np.ndarray:
    """``(n_levels, n_dim)`` codes such that Σ_groups |Σ codes|² / size is chi², or Kruskal's H."""
    total = levels.sum()
    if ordered_target:
        midranks = levels.cumsum() - levels / 2
        midranks -= (midranks * levels).sum() / total
        return (midranks / math.sqrt((midranks**2 * levels).sum() / (total - 1)))[:, None]
    shares = levels / total
    return (np.eye(len(levels)) - shares) / np.sqrt(shares)


def _best_grouping_scores(
    sums: np.ndarray, sizes: np.ndarray, max_n_mod: int, nan_row: int | None, sort_modalities: bool
) -> np.ndarray:
    """Best score over all groupings into 2..``max_n_mod`` consecutive groups, for a batch of tables.

    Same interval DP as the carving search, run on every table at once. Groupings of different
    sizes are compared on ``(stat - df) / sqrt(df)``, the scale of the bias-corrected Tschuprow's T.
    """
    n_tables, n_mod, n_dim = sums.shape
    sizes = np.broadcast_to(sizes, (n_tables, n_mod))
    nan_sums, nan_sizes = np.zeros((n_tables, n_dim)), np.zeros(n_tables)
    if nan_row is not None:
        nan_sums, nan_sizes = sums[:, nan_row], sizes[:, nan_row]
        sums, sizes = np.delete(sums, nan_row, axis=1), np.delete(sizes, nan_row, axis=1)
    if sort_modalities:
        order = np.argsort(_first_axis_scores(sums, sizes), axis=1)
        sums, sizes = np.take_along_axis(sums, order[..., None], axis=1), np.take_along_axis(sizes, order, axis=1)

    costs = _group_costs(sums, sizes)
    # best[t, j]: best split of the first j modalities, NaN not placed yet / merged in a group
    best = costs[:, 0]
    if nan_row is not None:
        nan_costs = _group_costs(sums, sizes, nan_sums, nan_sizes)
        best_nan = nan_costs[:, 0]
        nan_alone = np.where(nan_sizes > 0, (nan_sums**2).sum(axis=1) / np.maximum(nan_sizes, 1), -np.inf)

    scores = np.full(n_tables, -np.inf)
    for k in range(2, max_n_mod + 1):
        previous = best
        best = (previous[:, :, None] + costs).max(axis=1)
        stat = best[:, -1]
        if nan_row is not None:
            best_nan = np.maximum(
                (best_nan[:, :, None] + costs).max(axis=1), (previous[:, :, None] + nan_costs).max(axis=1)
            )
            stat = np.maximum(best_nan[:, -1], previous[:, -1] + nan_alone)
        df = (k - 1) * max(1, n_dim - 1)
        scores = np.maximum(scores, (stat - df) / math.sqrt(df))
    return scores


def _group_costs(
    sums: np.ndarray, sizes: np.ndarray, extra_sums: np.ndarray | None = None, extra_sizes: np.ndarray | None = None
) -> np.ndarray:
    """``costs[t, i, j]``: contribution of the group made of modalities ``i..j-1`` (plus an extra one)."""
    size_to = np.pad(sizes.cumsum(axis=1), ((0, 0), (1, 0)))
    group_sizes = size_to[:, None, :] - size_to[:, :, None]
    if extra_sizes is not None:
        group_sizes = group_sizes + extra_sizes[:, None, None]
    squares = np.zeros_like(group_sizes)
    for dim in range(sums.shape[2]):
        sum_to = np.pad(sums[:, :, dim].cumsum(axis=1), ((0, 0), (1, 0)))
        group_sums = sum_to[:, None, :] - sum_to[:, :, None]
        if extra_sums is not None:
            group_sums = group_sums + extra_sums[:, dim, None, None]
        squares += group_sums**2
    is_group = np.triu(np.ones(group_sizes.shape[1:], dtype=bool), 1) & (group_sizes > 0)
    return np.where(is_group, squares / np.where(is_group, group_sizes, 1), -np.inf)


def _first_axis_scores(sums: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Scores ordering modalities by target rate (or first correspondence-analysis axis)."""
    roots = np.sqrt(np.maximum(sizes, 1))[..., None]
    axis = np.linalg.svd(sums / roots, full_matrices=False)[2][:, 0]
    return (sums @ axis[..., None])[..., 0] / roots[..., 0] ** 2


def _replication_z_score(
    train: np.ndarray, dev: np.ndarray, codes: np.ndarray, max_n_mod: int, nan_row: int | None
) -> float:
    """z-score of "dev targets follow the train rate of their group", for the best train grouping."""
    sums, sizes = train @ codes, train.sum(axis=1)
    rows = np.array([row for row in range(len(train)) if row != nan_row])
    costs = _group_costs(sums[None, rows], sizes[None, rows])[0]
    partitions = top_k_partitions(
        n_mod=len(rows), cap=min(max_n_mod, len(rows)), seg_cost=lambda i, j: costs[i, j], top_k=1, skip_cost=-np.inf
    )
    dim = max(1, codes.shape[1] - 1)
    # NaN is its own group: its train rate does not depend on where the search would put it
    groups = np.zeros(len(train), dtype=int)
    if partitions:
        _, _, splits = max(partitions, key=lambda p: (p[1] - (p[0] - 1) * dim) / math.sqrt((p[0] - 1) * dim))
        groups[rows] = np.searchsorted(splits, np.arange(len(rows)), side="right")
    group_sums, group_sizes = np.zeros((groups.max() + 1, codes.shape[1])), np.bincount(groups, weights=sizes)
    np.add.at(group_sums, groups, sums)
    rates = (group_sums / np.maximum(group_sizes, 1)[:, None])[groups]

    # Σ_rows predicted · actual code, against its permutation mean and variance
    products = rates @ codes.T
    n_dev, row_shares, col_shares = dev.sum(), dev.sum(axis=1), dev.sum(axis=0)
    if n_dev < 2:
        return 0.0
    row_shares, col_shares = row_shares / n_dev, col_shares / n_dev
    centered = products - (products @ col_shares)[:, None] - row_shares @ products + row_shares @ products @ col_shares
    variance = n_dev**2 / (n_dev - 1) * (row_shares @ centered**2 @ col_shares)
    return float((dev * centered).sum() / math.sqrt(variance)) if variance > 1e-12 else 0.0
