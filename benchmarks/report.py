"""Prints Markdown tables from the results of ``bench.py``.

    python report.py BEFORE.json AFTER.json

Times are medians, in seconds. The ratio compares AutoCarver after the change (with a dev sample) with optbinning.
"""

import json
import statistics
import sys
from pathlib import Path


def medians(result: dict) -> dict[tuple[str, str], float]:
    return {(entry["case"], entry["tool"]): statistics.median(entry["fit"]) for entry in result["times"]}


def table(title: str, groups: dict[str, list[str]], before: dict, after: dict) -> None:
    print(
        f"\n### {title}\n\n| | fits | before | after | speedup | optbinning | after / optbinning |\n"
        "|---|--:|--:|--:|--:|--:|--:|"
    )
    for label, names in groups.items():
        old, new = ([times[name, "autocarver_dev"] for name in names] for times in (before, after))
        other = [after[name, "optbinning"] for name in names]
        for how, reduce in (("total", sum), ("median", statistics.median)) if len(names) > 1 else (("", sum),):
            a, b, c = reduce(old), reduce(new), reduce(other)
            print(f"| {label} {how} | {len(names)} | {a:.2f} | {b:.2f} | {a / b:.0f}x | {c:.2f} | {b / c:.2f} |")


if __name__ == "__main__":
    results = [json.loads(Path(name).read_text(encoding="utf-8")) for name in sys.argv[1:3]]
    for label, result in zip(("before", "after"), results):
        described = {key: value for key, value in result.items() if key != "times"}
        print(f"{label}: {described}\n")
    before, after = map(medians, results)
    entries = {
        entry["case"]: entry
        for entry in results[1]["times"]
        if all(
            (entry["case"], tool) in times
            for times, tool in ((before, "autocarver_dev"), (after, "autocarver_dev"), (after, "optbinning"))
        )
    }
    for key in ("target", "rows"):
        groups: dict[str, list[str]] = {}
        for name, entry in entries.items():
            groups.setdefault(str(entry[key]), []).append(name)
        table(f"By {key}", {**groups, "all": list(entries)}, before, after)
    table("By dataset", {name: [name] for name in entries}, before, after)
    spreads = [
        (max(entry["fit"]) - min(entry["fit"])) / statistics.median(entry["fit"])
        for result in results
        for entry in result["times"]
    ]
    typical, worst = statistics.median(spreads), max(spreads)
    print(f"\nSpread of the repeats, (max - min) / median: {typical:.0%} (median), {worst:.0%} (worst)")
