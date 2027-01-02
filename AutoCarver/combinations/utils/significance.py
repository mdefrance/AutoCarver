"""Test of "does this feature carry any signal?", accounting for the grouping search.

The best of thousands of groupings looks associated with the target even on pure noise, so its
own chi² (or Kruskal H) p-value is meaningless. The train test uses the standard remedy, shared by
maximally selected statistics and conditional inference trees: shuffle the target, redo the *whole*
search, and count how often it does as well as on the real data. The dev test is a single
directional question, so it needs no such correction: do modalities with a high target rate on
train also have a high one on dev?
"""

import itertools
import math

import numpy as np
from scipy.stats import binom, norm, random_table

from AutoCarver.combinations.utils.dp import BestPartitions, exclude_empty_segments, segment_differences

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
        p-value is only a rough estimate when it is well above ``alpha``. It does not start when it
        could only confirm that the p-value is below ``alpha``: the lowest one is returned.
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
    unit_df = max(1, codes.shape[1] - 1)
    # same distances between levels with one dimension less, codes being centered
    axes = codes if codes.shape[1] == 1 else codes @ np.linalg.svd(codes)[2][:-1].T

    def score(sums: np.ndarray) -> np.ndarray:
        return _best_grouping_scores(sums, sizes, max_n_mod, nan_row, sort_modalities, unit_df)

    # dev first: it sets how small the train p-value has to be
    dev_z, dev_share, train_alpha = 0.0, 0.0, alpha
    if dev is not None:
        dev = np.asarray(dev, dtype=float)[:, observed_levels]
        dev_z = _replication_z_score(train, dev, codes, max_n_mod, nan_row)
        dev_share = dev.sum() / (train.sum() + dev.sum())
        needed_z = (norm.isf(alpha) - math.sqrt(dev_share) * dev_z) / math.sqrt(1 - dev_share)
        train_alpha = float(norm.sf(needed_z))

    observed = score((train @ axes)[None])[0]

    filled = sizes > 0

    def count_hits(tables: np.ndarray) -> int:
        """Number of shuffles that do as well as the real data, only searching those that may."""
        sums = (tables.reshape(-1, len(levels)).astype(float) @ axes).reshape(*tables.shape[:2], -1)
        # no grouping has a better statistic than the modalities left apart, nor fewer than 2 groups
        best_stat = ((sums[:, filled] ** 2).sum(axis=2) / sizes[filled]).sum(axis=1)
        sums = sums[(best_stat - unit_df) / math.sqrt(unit_df) >= observed - 1e-6]
        return int((score(sums) >= observed - 1e-9).sum()) if len(sums) else 0

    hits, done = 0, 0
    # hits above which the p-value is out of reach: when so many are all but impossible, no shuffle is needed
    allowed_hits = math.floor(train_alpha * (_N_SHUFFLES + 1) * (1 + 1e-12)) - 1
    hit_rate = _shuffled_stat_tail(sizes[filled], levels, codes, observed * math.sqrt(unit_df) + unit_df - 1e-6)
    if allowed_hits >= 0 and binom.sf(allowed_hits, _N_SHUFFLES, hit_rate) < 1e-12:
        done = _N_SHUFFLES
    draws = random_table(sizes.astype(int), levels.astype(int), seed=np.random.default_rng(0))
    while done < _N_SHUFFLES and (hits + 1) / (_N_SHUFFLES + 1) <= train_alpha:
        size = min(_BATCH, _N_SHUFFLES - done)
        hits += count_hits(draws.rvs(size=size))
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


def _shuffled_stat_tail(sizes: np.ndarray, levels: np.ndarray, codes: np.ndarray, stat: float) -> float:
    """Upper bound of the share of shuffles where the modalities, left apart, reach ``stat``.

    Cantelli's inequality, on the exact mean and variance over all permutations of the target of
    a trace of two centered matrices (Kazi-Aoual et al., 1995): the projection on the modalities,
    and the products between the codes of observations.
    """
    n = float(sizes.sum())
    if n < 4:
        return 1.0
    norms, products = (codes**2).sum(axis=1), codes.T @ (levels[:, None] * codes)

    def terms(trace: float, trace_of_square: float, squared_diagonal: float) -> tuple[float, float]:
        return (
            (n - 1) * trace_of_square - trace**2,
            n * (n + 1) * squared_diagonal - (n - 1) * (trace**2 + 2 * trace_of_square),
        )

    df, trace = len(sizes) - 1, float(levels @ norms)
    a, b = (
        terms(df, df, float(sizes @ (1 / sizes - 1 / n) ** 2)),
        terms(trace, float((products**2).sum()), float(levels @ norms**2)),
    )
    mean = df * trace / (n - 1)
    variance = 2 * a[0] * b[0] / ((n - 1) ** 2 * (n + 1) * (n - 2)) + a[1] * b[1] / (
        (n + 1) * n * (n - 1) * (n - 2) * (n - 3)
    )
    return variance / (variance + (stat - mean) ** 2) if stat > mean else 1.0


def _best_grouping_scores(
    sums: np.ndarray,
    sizes: np.ndarray,
    max_n_mod: int,
    nan_row: int | None,
    sort_modalities: bool,
    unit_df: int | None = None,
) -> np.ndarray:
    """Best score over all groupings into 2..``max_n_mod`` consecutive groups, for a batch of tables.

    Same search as the carving one, run on every table at once. Groupings of different
    sizes are compared on ``(stat - df) / sqrt(df)``, the scale of the bias-corrected Tschuprow's T,
    where each group after the first adds ``unit_df`` degrees of freedom (by default, one less than
    the number of target levels coded).
    """
    n_tables, n_mod, n_dim = sums.shape
    unit_df = max(1, n_dim - 1) if unit_df is None else unit_df
    sizes = np.broadcast_to(sizes, (n_tables, n_mod))
    if nan_row is not None:
        nan_sums, nan_sizes = sums[:, nan_row], sizes[:, nan_row, None]
        sums, sizes = np.delete(sums, nan_row, axis=1), np.delete(sizes, nan_row, axis=1)
        n_mod -= 1
        with np.errstate(all="ignore"):
            nan_alone = np.where(nan_sizes[:, 0] > 0, (nan_sums**2).sum(axis=1) / nan_sizes[:, 0], -np.inf)
    if sort_modalities:
        order = np.argsort(_first_axis_scores(sums, sizes), axis=1)
        sums, sizes = np.take_along_axis(sums, order[..., None], axis=1), np.take_along_axis(sizes, order, axis=1)

    size_to = np.pad(sizes.cumsum(axis=1), ((0, 0), (1, 0)))
    # one array per dimension: loops below run on contiguous memory
    sum_to = [np.pad(sums[:, :, dim].cumsum(axis=1), ((0, 0), (1, 0))) for dim in range(n_dim)]

    # best[k - 1, t, j]: best split of the first j modalities into k groups, NaN not placed yet / merged in a group
    best = np.full((max_n_mod, n_tables, n_mod + 1), -np.inf)
    best_nan = best.copy()
    for j in range(1, n_mod + 1):
        # costs[t, i]: contribution of the group made of modalities i..j-1
        group_sizes = size_to[:, j, None] - size_to[:, :j]
        group_sums = [to[:, j, None] - to[:, :j] for to in sum_to]
        costs = _costs(group_sums, group_sizes)
        best[0, :, j] = costs[:, 0]
        best[1:, :, j] = (best[:-1, :, :j] + costs).max(axis=2)
        if nan_row is not None:
            nan_costs = _costs(
                [group + nan_sums[:, dim, None] for dim, group in enumerate(group_sums)], group_sizes + nan_sizes
            )
            best_nan[0, :, j] = nan_costs[:, 0]
            best_nan[1:, :, j] = np.maximum(
                (best_nan[:-1, :, :j] + costs).max(axis=2), (best[:-1, :, :j] + nan_costs).max(axis=2)
            )

    stats = best[1:, :, -1]
    if nan_row is not None:
        stats = np.maximum(best_nan[1:, :, -1], best[:-1, :, -1] + nan_alone)
    df = np.arange(1, max_n_mod)[:, None] * unit_df
    return ((stats - df) / np.sqrt(df)).max(axis=0, initial=-np.inf)


def _costs(sums: list[np.ndarray], sizes: np.ndarray) -> np.ndarray:
    """Contribution of groups to the statistic, from their summed codes (one array per dimension)."""
    squares = sums[0] * sums[0]
    for group in sums[1:]:
        squares += group * group
    with np.errstate(all="ignore"):
        return np.where(sizes > 0, squares / sizes, -np.inf)


def _first_axis_scores(sums: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Scores ordering modalities by target rate (or first correspondence-analysis axis)."""
    if sums.shape[2] == 1:
        return sums[..., 0] / np.maximum(sizes, 1)
    roots = np.sqrt(np.maximum(sizes, 1))[..., None]
    axis = np.linalg.svd(sums / roots, full_matrices=False)[2][:, 0]
    return (sums @ axis[..., None])[..., 0] / roots[..., 0] ** 2


def _replication_z_score(
    train: np.ndarray, dev: np.ndarray, codes: np.ndarray, max_n_mod: int, nan_row: int | None
) -> float:
    """z-score of "dev targets follow the train rate of their group", for the best train grouping."""
    sums, sizes = train @ codes, train.sum(axis=1)
    rows = np.array([row for row in range(len(train)) if row != nan_row])
    segments = segment_differences(np.column_stack([sizes, sums])[rows])
    costs = exclude_empty_segments(_costs(list(np.moveaxis(segments[..., 1:], 2, 0)), segments[..., 0]))
    cap = min(max_n_mod, len(rows))
    search = BestPartitions(costs, cap)
    partitions = [(k, *best) for k in range(2, cap + 1) for best in itertools.islice(search.of_size(k), 1)]
    dim = max(1, codes.shape[1] - 1)
    # NaN is its own group: its train rate does not depend on where the search would put it
    groups = np.zeros(len(train), dtype=int)
    if partitions:
        _, _, splits, _ = max(partitions, key=lambda p: (p[1] - (p[0] - 1) * dim) / math.sqrt((p[0] - 1) * dim))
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
