"""Helpers shared by the four combination-evaluator families' interval DPs.

Everything here is a verbatim relocation from the binary/continuous/ordinal/multiclass
evaluator modules — no arithmetic was edited, only the duplication removed.
"""

import heapq
import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Iterator
from operator import itemgetter
from typing import NamedTuple

import numpy as np
import pandas as pd

from AutoCarver.combinations.utils.combinations import combination_formatter
from AutoCarver.stats.chi2 import cramerv_tschuprowt


def dp_inputs_from_xagg(raw_xagg: pd.DataFrame, raw_index: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aligns a raw crosstab to ``raw_index`` for the DP.

    Returns ``(M, n_per_mod, col_sums)`` where ``M`` is the ``(len(raw_index), c)``
    per-modality column-count matrix (rows absent from ``raw_xagg`` are zero),
    ``n_per_mod`` the row totals and ``col_sums`` the target marginal.
    """
    position = {label: i for i, label in enumerate(raw_xagg.index)}
    values = np.asarray(raw_xagg.values, dtype=float)
    M = np.zeros((len(raw_index), values.shape[1]))
    for row, label in enumerate(raw_index):
        source = position.get(label)
        if source is not None:
            M[row] = values[source]
    return M, M.sum(axis=1), M.sum(axis=0)


def sort_key(value: float | None) -> float:
    """Sort key putting ``None`` / ``NaN`` metrics last (descending sort)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("-inf")
    return float(value)


class Partition(NamedTuple):
    """A grouping of consecutive ``labels``, missing values being in one of the groups, alone, or left out."""

    labels: list
    # group g holds labels[bounds[g]:bounds[g + 1]]
    bounds: tuple[int, ...]
    metrics: dict[str, float | None]
    nan: Hashable | None = None
    # group of missing values: one past the last group when they are alone, None when they are left out
    nan_group: int | None = None

    @property
    def combination(self) -> list[list]:
        """Labels of each group."""
        groups = [list(self.labels[start:end]) for start, end in zip(self.bounds, self.bounds[1:])]
        if self.nan_group == len(groups):
            groups.append([self.nan])
        elif self.nan_group is not None:
            groups[self.nan_group].append(self.nan)
        return groups

    def to_dict(self) -> dict:
        """The partition as the viability tests and the history expect it."""
        combination = self.combination
        return {
            "combination": combination,
            "index_to_groupby": combination_formatter(combination),
            **self.metrics,
        }


class BestPartitions:
    """Consecutive partitions of ``range(n_mod)``, best first, found one at a time.

    The cost of a partition is the sum of the costs of its segments (higher is better). The best
    partition of ``[0, j)`` into ``g`` groups extends one of ``[0, i)`` into ``g - 1`` groups, and the
    next best one is either the next extension of the same ``[0, i)`` or the best one of another
    ``i``: a heap per ``(g, j)`` finds them in order, and only computes what is asked for. Ties are
    ordered by ``i``, then by rank among the partitions of ``[0, i)``.

    Parameters
    ----------
    costs : np.ndarray
        ``costs[i, j]`` is the cost of the segment ``[i, j)``, of shape ``(n_mod, n_mod + 1)``.
        ``-inf`` excludes a segment, and is expected where ``j <= i``.
    cap : int
        Maximum number of groups.
    nan_costs : np.ndarray, optional
        Same as ``costs`` with missing values added to each segment.
    nan_cost : float, optional
        Cost of missing values alone.
    """

    def __init__(
        self, costs: np.ndarray, cap: int, *, nan_costs: np.ndarray | None = None, nan_cost: float = 0.0
    ) -> None:
        self.n_mod = len(costs)
        self._costs, self._nan_costs, self._nan_cost = costs, nan_costs, nan_cost
        # cost of the best partition of [0, j) into g groups, without and with missing values placed
        self._best: dict[tuple[bool, int], np.ndarray] = {(False, 1): costs[0]}
        if nan_costs is not None:
            self._best[True, 1] = nan_costs[0]
        for g in range(2, cap + 1):
            previous = self._best[False, g - 1][:-1, None]
            self._best[False, g] = (previous + costs).max(axis=0)
            if nan_costs is not None:
                placed = self._best[True, g - 1][:-1, None]
                self._best[True, g] = np.maximum((previous + nan_costs).max(axis=0), (placed + costs).max(axis=0))
        # (nan placed, g, j) -> [partitions found, heap of the next ones, extension to follow up on]
        self._nodes: dict[tuple[bool, int, int], list] = {}

    def of_size(self, n_groups: int) -> Iterator[tuple[float, tuple[int, ...], int | None]]:
        """``(cost, splits, None)`` of the partitions into ``n_groups`` groups, missing values left out."""
        return self._ranked(False, n_groups)

    def of_size_with_nan(self, n_groups: int) -> Iterator[tuple[float, tuple[int, ...], int | None]]:
        """``(cost, splits, nan_group)`` of the partitions into ``n_groups`` groups, missing values placed."""
        alone = ((cost + self._nan_cost, splits, n_groups - 1) for cost, splits, _ in self._ranked(False, n_groups - 1))
        return heapq.merge(alone, self._ranked(True, n_groups), key=itemgetter(0), reverse=True)

    def _ranked(self, placed: bool, n_groups: int) -> Iterator[tuple[float, tuple[int, ...], int | None]]:
        if n_groups > self.n_mod:
            return
        for rank in itertools.count():
            entry = self._get((placed, n_groups, self.n_mod), rank)
            if entry is None:
                return
            yield -entry[0], entry[1], entry[2]

    def _open(self, node: tuple[bool, int, int]) -> list:
        """Node with the best extension of each shorter partition in its heap. Costs are negated (min-heap)."""
        placed, g, j = node
        if g == 1:
            cost = float((self._nan_costs if placed else self._costs)[0, j])  # type: ignore
            found = [] if cost == -math.inf else [(-cost, (0, j), 0 if placed else None)]
            return [found, [], None]
        starts = slice(g - 1, j)
        if placed:
            # for each start: missing values in the last group, then in a former one
            totals = np.empty(2 * (j - g + 1))
            totals[::2] = self._best[False, g - 1][starts] + self._nan_costs[starts, j]  # type: ignore
            totals[1::2] = self._best[True, g - 1][starts] + self._costs[starts, j]
        else:
            totals = self._best[False, g - 1][starts] + self._costs[starts, j]
        heap = [(-total, arc, 0) for arc, total in enumerate(totals.tolist()) if total != -math.inf]
        heapq.heapify(heap)
        return [[], heap, None]

    def _get(self, node: tuple[bool, int, int], rank: int) -> tuple[float, tuple[int, ...], int | None] | None:
        """``rank``-th best partition of a node, or ``None`` when it has fewer."""
        state = self._nodes.get(node)
        if state is None:
            state = self._nodes[node] = self._open(node)
        found, heap, _ = state
        placed, g, j = node
        while len(found) <= rank:
            if state[2] is not None:
                arc, former, former_rank, cost = state[2]
                state[2] = None
                following = self._get(former, former_rank + 1)
                if following is not None:
                    heapq.heappush(heap, (following[0] + cost, arc, former_rank + 1))
            if not heap:
                return None
            total, arc, former_rank = heapq.heappop(heap)
            if placed:
                start, in_last = g - 1 + arc // 2, arc % 2 == 0
                former = (not in_last, g - 1, start)
                cost = -float((self._nan_costs if in_last else self._costs)[start, j])  # type: ignore
            else:
                start, in_last = g - 1 + arc, False
                former, cost = (False, g - 1, start), -float(self._costs[start, j])
            _, splits, nan_group = self._get(former, former_rank)  # type: ignore
            found.append((total, (*splits, j), g - 1 if in_last else nan_group))
            state[2] = (arc, former, former_rank, cost)
        return found[rank]


def segment_differences(table: np.ndarray) -> np.ndarray:
    """``out[i, j]``: sum of the rows ``i..j-1`` of ``table``, from prefix sums (meaningless where ``j <= i``)."""
    prefix = np.concatenate([np.zeros((1, table.shape[1])), np.cumsum(table, axis=0, dtype=float)])
    return prefix[None] - prefix[:-1, None]


def chi2_partitions(
    table: np.ndarray, labels: list, keep: np.ndarray, *, max_n_mod: int, sort_by: str, top_k: int, tol: float
) -> Iterator[Partition]:
    """Top-K consecutive partitions ranked by a chi²-derived metric, found as they are asked for.

    ``table`` holds the target counts of the modalities ``keep`` of ``labels``. The chi² contribution
    of a group is additive **given a fixed number of groups k**: with ``tol`` added to each cell, the
    column marginals and the total depend on ``k``, but not on the split positions. So there is one
    search per ``k``, and their results are merged.
    """
    if sort_by not in ("cramerv", "tschuprowt"):
        raise ValueError(f"sort_by must be 'cramerv' or 'tschuprowt', got {sort_by!r}")
    n_classes, total, col_totals = table.shape[1], float(table.sum()), table.sum(axis=0)
    observed = segment_differences(table) + tol
    row_totals = observed.sum(axis=2, keepdims=True)

    def of_size(k: int) -> Iterator[tuple[float, dict, tuple[int, ...]]]:
        # no association can be measured on empty segments: they are excluded afterwards
        with np.errstate(all="ignore"):
            expected = row_totals * (col_totals + k * tol) / (total + k * n_classes * tol)
            costs = exclude_empty_segments(((observed - expected) ** 2 / expected).sum(axis=2))
        for chi2, splits, _ in BestPartitions(costs, k).of_size(k):
            cramerv, tschuprowt = cramerv_tschuprowt(chi2, total, k, n_classes, tol)
            metrics = {"cramerv": float(cramerv), "tschuprowt": float(tschuprowt)}
            yield sort_key(metrics[sort_by]), metrics, splits

    sizes = range(2, min(max_n_mod, len(table)) + 1)
    ranked = heapq.merge(*(of_size(k) for k in sizes), key=itemgetter(0), reverse=True)
    for _, metrics, splits in itertools.islice(ranked, top_k):
        yield Partition(labels, raw_bounds(splits, keep, len(labels)), metrics)


def segment_table(table: np.ndarray) -> np.ndarray:
    """``out[i, j]``: sum of the rows ``i..j-1`` of ``table``, added in order (zeros where ``j <= i``)."""
    n_mod = len(table)
    out = np.zeros((n_mod, n_mod + 1, table.shape[1]))
    kept = np.triu(np.ones((n_mod, n_mod), dtype=bool))[..., None]
    np.cumsum(np.where(kept, table[None], 0.0), axis=1, out=out[:, 1:])
    return out


def exclude_empty_segments(costs: np.ndarray) -> np.ndarray:
    """``costs`` with ``-inf`` where the segment ``[i, j)`` has no modality (``j <= i``)."""
    n_mod = len(costs)
    costs[np.tri(n_mod, n_mod + 1, dtype=bool)] = -np.inf
    return costs


def _dp_base_row(
    n_mod: int, seg_cost: Callable[[int, int], float], skip_cost: float | None
) -> list[list[tuple[float, tuple[int, ...]]]]:
    """dp[1][j]: the single-group partition ``[0, j)``, or empty when it hits ``skip_cost``."""
    row: list[list[tuple[float, tuple[int, ...]]]] = [[] for _ in range(n_mod + 1)]
    for j in range(1, n_mod + 1):
        c = seg_cost(0, j)
        if skip_cost is None or c != skip_cost:
            row[j] = [(c, (0, j))]
    return row


def _dp_next_row(
    prev_row: list[list[tuple[float, tuple[int, ...]]]],
    *,
    g: int,
    n_mod: int,
    seg_cost: Callable[[int, int], float],
    skip_cost: float | None,
    top_k: int,
    maximize: bool,
) -> list[list[tuple[float, tuple[int, ...]]]]:
    """dp[g][j]: best top-``top_k`` ``g``-group partitions of ``[0, j)``, built from ``dp[g-1]``."""
    row: list[list[tuple[float, tuple[int, ...]]]] = [[] for _ in range(n_mod + 1)]
    for j in range(g, n_mod + 1):
        candidates = _segment_candidates(prev_row, j=j, g=g, seg_cost=seg_cost, skip_cost=skip_cost)
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=maximize)
            row[j] = candidates[:top_k]
    return row


def _segment_candidates(
    prev_row: list[list[tuple[float, tuple[int, ...]]]],
    *,
    j: int,
    g: int,
    seg_cost: Callable[[int, int], float],
    skip_cost: float | None,
) -> list[tuple[float, tuple[int, ...]]]:
    """All ``dp[g-1][i] + seg_cost(i, j)`` extensions, skipping excluded segments."""
    candidates: list[tuple[float, tuple[int, ...]]] = []
    for i in range(g - 1, j):
        c = seg_cost(i, j)
        if skip_cost is not None and c == skip_cost:
            continue
        for prev_s, prev_splits in prev_row[i]:
            candidates.append((prev_s + c, prev_splits + (j,)))
    return candidates


def top_k_partitions(
    *,
    n_mod: int,
    cap: int,
    seg_cost: Callable[[int, int], float],
    top_k: int,
    maximize: bool = True,
    skip_cost: float | None = None,
) -> list[tuple[int, float, tuple[int, ...]]]:
    """Top-``top_k`` consecutive partitions of ``range(n_mod)`` into 2..``cap`` groups.

    ``seg_cost(i, j)`` is the additive cost of the segment ``[i, j)``. Returns
    ``(k, total_cost, splits)`` triples where ``splits = (0, s_1, ..., s_{k-1}, n_mod)``,
    one list per ``k`` merged and **not** globally sorted (callers translate cost to their
    metric before the final sort). ``skip_cost`` (the continuous path's ``-inf`` for empty
    segments) excludes a segment from the recurrence entirely.
    """
    rows: dict[int, list[list[tuple[float, tuple[int, ...]]]]] = {1: _dp_base_row(n_mod, seg_cost, skip_cost)}
    for g in range(2, cap + 1):
        rows[g] = _dp_next_row(
            rows[g - 1], g=g, n_mod=n_mod, seg_cost=seg_cost, skip_cost=skip_cost, top_k=top_k, maximize=maximize
        )

    out: list[tuple[int, float, tuple[int, ...]]] = []
    for k in range(2, cap + 1):
        for cost, splits in rows[k][n_mod]:
            out.append((k, cost, splits))
    return out


def compact_empty_modalities(M: np.ndarray, n_per_mod: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drops all-zero rows of ``M`` before running an interval DP.

    Empty modalities carry no observations and must never form their own group in a
    chi²/tau-c DP (an empty group shifts the effective group/row count that per-k
    denominators depend on). Returns ``(keep, kept_M, kept_n_per_mod)`` where ``keep``
    maps compacted positions back to raw positions.
    """
    keep = np.flatnonzero(n_per_mod > 0)
    return keep, M[keep], n_per_mod[keep]


def raw_bounds(splits: tuple[int, ...], keep: np.ndarray, n_labels: int) -> tuple[int, ...]:
    """Maps the split points of a DP run on the modalities ``keep`` back to all ``n_labels`` modalities.

    Each cut sits just before the first kept modality of the next group, so an empty modality
    attaches to the preceding group (leading empties join the first group, trailing empties the last).
    """
    return (0, *(int(keep[split]) for split in splits[1:-1]), n_labels)


def splits_to_combination(splits: tuple[int, ...], raw_index: list, keep: np.ndarray | None = None) -> list[list]:
    """Maps DP split points back to raw-label groups.

    With ``keep`` (compacted DP), each cut sits just before the first kept modality of
    the next group, so an empty modality attaches to the preceding group (leading
    empties join the first group, trailing empties the last). Without it, ``splits``
    already index directly into ``raw_index``.
    """
    bounds = list(splits) if keep is None else [0, *(int(keep[s]) for s in splits[1:-1]), len(raw_index)]
    return [list(raw_index[bounds[g] : bounds[g + 1]]) for g in range(len(bounds) - 1)]


def build_group_assignment(index_to_groupby: dict, mod_to_pos: dict, n_mod: int) -> tuple[np.ndarray, int]:
    """Maps each raw modality position to an integer group id, in first-appearance order.

    Modalities present in the xagg but absent from ``index_to_groupby`` become their own
    singleton groups — matching the legacy ``_grouper``'s ``groupby.get(iv, iv)`` fallback.
    Returns ``(assign, n_groups)`` where ``assign`` has shape ``(n_mod,)``.
    """
    leader_to_grp: dict = {}
    assign = np.empty(n_mod, dtype=np.intp)
    assigned = np.zeros(n_mod, dtype=bool)
    for mod, leader in index_to_groupby.items():
        gid = leader_to_grp.get(leader)
        if gid is None:
            gid = len(leader_to_grp)
            leader_to_grp[leader] = gid
        pos = mod_to_pos[mod]
        assign[pos] = gid
        assigned[pos] = True
    for pos in range(n_mod):
        if not assigned[pos]:
            assign[pos] = len(leader_to_grp)
            leader_to_grp[("__unmapped__", pos)] = len(leader_to_grp)
    return assign, len(leader_to_grp)


def nan_fanout(partitions: Iterable[Partition], labels: list, nan: Hashable, max_n_mod: int) -> list[Partition]:
    """Places missing values around each partition, without scoring the results.

    Same candidates, in the same order, as :func:`AutoCarver.combinations.utils.combinations.nan_combinations`:
    missing values in each group, then alone when ``max_n_mod`` allows it; finally all values vs missing ones.
    """
    variants = []
    for partition in partitions:
        n_groups = len(partition.bounds) - 1
        for group in range(n_groups + (n_groups < max_n_mod)):
            variants.append(Partition(labels, partition.bounds, {}, nan, group))
    variants.append(Partition(labels, (0, len(labels)), {}, nan, 1))
    return variants


def nan_fanout_variants(
    base_partitions: list[dict],
    nan_label: str,
    raw_labels: list,
    max_n_mod: int,
) -> Iterator[list[list]]:
    """Yields NaN-augmented variants of each base consecutive partition.

    Mirrors :func:`AutoCarver.combinations.utils.combinations.nan_combinations`
    semantics: for every base combination, fold ``nan_label`` into each group;
    add it as its own group iff ``len(base) < max_n_mod``; finally yield the
    ``[list(raw_labels), [nan_label]]`` partition once. Subclass-specific
    scoring (Kruskal H / chi²) happens in the caller.
    """
    for base in base_partitions:
        base_combo = base["combination"]
        for j in range(len(base_combo)):
            variant = [g[:] for g in base_combo]
            variant[j] = variant[j] + [nan_label]
            yield variant
        if len(base_combo) < max_n_mod:
            yield [g[:] for g in base_combo] + [[nan_label]]
    yield [list(raw_labels), [nan_label]]


def score_nan_variants(
    *,
    base_partitions: list[dict],
    nan_label: str,
    raw_labels: list,
    max_n_mod: int,
    scorer: Callable[[dict], dict],
    sort_by: str,
) -> list[dict]:
    """Fan each base partition out across NaN placements, score, sort by ``sort_by`` desc.

    ``scorer(index_to_groupby) -> {metric: value, ...}`` computes the family-specific
    association measure(s) for one variant.
    """
    scored: list[dict] = []
    for variant in nan_fanout_variants(base_partitions, nan_label, raw_labels, max_n_mod):
        index_to_groupby = combination_formatter(variant)
        scored.append({"combination": variant, "index_to_groupby": index_to_groupby, **scorer(index_to_groupby)})
    scored.sort(key=lambda a: sort_key(a[sort_by]), reverse=True)
    return scored
