"""One command for the whole benchmark: times this code, then prints it against a baseline.

python run.py [--before results/baseline.json] [--after results/final.json] [any option of bench.py]
"""

import argparse
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", default=str(here / "results" / "baseline.json"))
    parser.add_argument("--after", default=str(here / "results" / "final.json"))
    args, options = parser.parse_known_args()
    subprocess.run([sys.executable, str(here / "bench.py"), args.after, *options], check=True)
    subprocess.run([sys.executable, str(here / "report.py"), args.before, args.after], check=True)
