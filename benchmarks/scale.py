"""Fitting time and peak memory on real datasets of 500,000 rows, each fit in a process of its own.

    python scale.py OUT.json [--rows 100000,500000] [--cases airlines-binary] [--tools autocarver,optbinning]
                    [--code PATH] [--limit SECONDS]

Datasets come from prepare_large.py. Smaller sizes are the first rows. A tool is not run on more rows of a dataset once
it goes over ``--limit`` or fails.
"""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse  # noqa: E402
import ctypes  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data" / "large"


def peak_memory() -> float:
    """Highest memory of this process so far, in GB."""
    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

    fields = ["PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "PagefileUsage", "PeakPagefileUsage"]

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), *((f, ctypes.c_size_t) for f in fields)]

    counters = Counters()
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = ctypes.c_void_p
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    read(current(), ctypes.byref(counters), ctypes.sizeof(counters))
    return counters.PeakWorkingSetSize / 1e9


def one_fit(name: str, rows: int, tool: str) -> dict:
    import pickle

    import cases
    import tools

    fit = tools.time_optbinning if tool == "optbinning" else lambda case: tools.time_autocarver(case, dev=True)
    fit(cases.load("compas-1000"))  # warm-up: imports are not part of the measure
    with (DATA / f"{name}.pkl").open("rb") as file:
        case = pickle.load(file)
    for part, n in (("", rows), ("_dev", rows // 2)):
        case[f"X{part}"], case[f"y{part}"] = case[f"X{part}"].iloc[:n], case[f"y{part}"].iloc[:n]
    before = peak_memory()
    return {
        **fit(case),
        "train": len(case["y"]),
        "dev": len(case["y_dev"]),
        "memory_data": before,
        "memory": peak_memory(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--rows", default="100000,500000")
    parser.add_argument("--cases", default=",".join(sorted(path.stem for path in DATA.glob("*.pkl"))))
    parser.add_argument("--tools", default="autocarver,optbinning")
    parser.add_argument("--code", type=Path, default=HERE.parent)
    parser.add_argument("--limit", type=float, default=240)
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        sys.path.insert(0, str(args.code.resolve()))
        name, rows, tool = args.one.split(",")
        args.out.write_text(json.dumps(one_fit(name, int(rows), tool)))
        sys.exit()

    results, stopped, part = [], set(), args.out.with_suffix(".part")
    for rows in map(int, args.rows.split(",")):
        for name in args.cases.split(","):
            for tool in args.tools.split(","):
                if (name, tool) in stopped:
                    continue
                command = [
                    sys.executable,
                    __file__,
                    str(part),
                    "--code",
                    str(args.code),
                    "--one",
                    f"{name},{rows},{tool}",
                ]
                try:
                    done = subprocess.run(command, timeout=args.limit, capture_output=True, text=True)
                    found = json.loads(part.read_text()) if done.returncode == 0 else {"error": done.stderr[-500:]}
                except subprocess.TimeoutExpired:
                    found = {"error": f"over {args.limit:.0f} s"}
                part.unlink(missing_ok=True)
                results.append({"case": name, "rows": rows, "tool": tool, **found})
                if "error" in found:
                    stopped.add((name, tool))
                    text = found["error"]
                else:
                    text = (
                        f"fit {found['fit']:7.2f} s, transform {found['transform']:5.2f} s, "
                        f"memory {found['memory_data']:.2f} -> {found['memory']:.2f} GB"
                    )
                print(f"{name:<24}{rows:>7} {tool:<11}{text}", flush=True)
                args.out.write_text(json.dumps(results, indent=1))
