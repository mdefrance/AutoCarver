"""Function-level profile of one fit: python profile_fit.py CASE [--code PATH] [--no-dev] [--top 45]"""

import argparse
import cProfile
import os
import pstats
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
parser = argparse.ArgumentParser()
parser.add_argument("case")
parser.add_argument("--code", type=Path, default=Path(__file__).parent.parent)
parser.add_argument("--no-dev", action="store_true")
parser.add_argument("--top", type=int, default=45)
parser.add_argument("--sort", default="cumulative")
args = parser.parse_args()
sys.path.insert(0, str(args.code.resolve()))

import cases  # noqa: E402
import tools  # noqa: E402

tools.time_autocarver(cases.load("compas-1000"), True)  # warm-up
case = cases.load(args.case)
profile = cProfile.Profile()
profile.enable()
times = tools.time_autocarver(case, not args.no_dev)
profile.disable()
print(times)
pstats.Stats(profile).strip_dirs().sort_stats(args.sort).print_stats(args.top)
