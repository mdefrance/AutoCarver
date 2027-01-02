"""Times AutoCarver and optbinning, one fit at a time, in a single process.

    python bench.py OUT.json [--code PATH_TO_AUTOCARVER_REPO] [--tools autocarver_dev,optbinning,autocarver]
                    [--cases a,b] [--rows 1000,5000] [--repeats 3] [--jobs 1]

Then ``python report.py BEFORE.json AFTER.json`` prints the tables.
"""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse  # noqa: E402
import importlib.metadata  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--code", type=Path, default=Path(__file__).parent.parent)
    parser.add_argument("--tools", default="autocarver_dev,optbinning,autocarver")
    parser.add_argument("--cases", default="")
    parser.add_argument("--rows", default="")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    sys.path.insert(0, str(args.code.resolve()))
    import cases
    import tools

    import AutoCarver

    assert Path(AutoCarver.__file__).resolve().parent.parent == args.code.resolve(), AutoCarver.__file__

    def git(*command: str) -> str:
        return subprocess.run(["git", "-C", str(args.code), *command], capture_output=True, text=True).stdout.strip()

    packages = ("numpy", "pandas", "scipy", "scikit-learn", "optbinning", "ortools")
    result = {
        "commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted": bool(git("status", "--porcelain", "--", "AutoCarver")),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "machine": f"{platform.processor()}, {os.cpu_count()} logical cores, {platform.platform()}",
        "threads": 1,
        "jobs": args.jobs,
        "repeats": args.repeats,
        "started": time.strftime("%Y-%m-%d %H:%M"),
        "times": [],
    }
    runners = {
        "autocarver": lambda case: tools.time_autocarver(case, dev=False, n_jobs=args.jobs),
        "autocarver_dev": lambda case: tools.time_autocarver(case, dev=True, n_jobs=args.jobs),
        "optbinning": lambda case: tools.time_optbinning(case, n_jobs=args.jobs),
    }
    wanted = args.tools.split(",")
    rows = {int(n) for n in args.rows.split(",")} if args.rows else set(cases.SIZES)
    names = (
        args.cases.split(",")
        if args.cases
        else [n for n in cases.names() if not n.startswith("synthetic") and int(n.rsplit("-", 1)[1]) in rows]
    )
    for tool in wanted:  # warm-up: imports and caches are not part of the measure
        runners[tool](cases.load("synthetic_binary-1000"))
    for name in names:
        case = cases.load(name)
        for tool in wanted:
            # without a dev sample: on synthetic data only, to keep the run short
            if tool == "autocarver" and not args.cases and not name.startswith("synthetic"):
                continue
            try:
                runs, spent = [], time.perf_counter()
                # slow fits are repeated twice only: the whole run has to stay under an hour
                while len(runs) < args.repeats and (len(runs) < 2 or time.perf_counter() - spent < 40):
                    runs.append(runners[tool](case))
            except Exception:  # noqa: BLE001 - reported, never replaced by a time
                print(f"{name:28} {tool:15} FAILED\n{traceback.format_exc()[-600:]}", flush=True)
                continue
            fits = sorted(run["fit"] for run in runs)
            entry = {
                "case": name,
                "dataset": case["dataset"],
                "target": case["target"],
                "rows": case["rows"],
                "tool": tool,
                "columns": runs[0]["columns"],
                "fit": [run["fit"] for run in runs],
                "transform": [run["transform"] for run in runs],
            }
            result["times"].append(entry)
            print(f"{name:28} {tool:15} {fits[len(fits) // 2]:8.2f} s  ({fits[0]:.2f} to {fits[-1]:.2f})", flush=True)
            args.out.parent.mkdir(exist_ok=True, parents=True)
            args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
