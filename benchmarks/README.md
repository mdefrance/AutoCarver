# Fitting time benchmark

Times `fit` of AutoCarver and optbinning on the same data, in the same process, one fit at a time, on one core.

```bash
python run.py                       # times this code, prints it against results/baseline.json
python run.py --rows 1000           # quicker: 1,000 rows only
python scale.py results/try.json   # 100,000 and 500,000 rows, datasets from prepare_large.py
```

It needs an environment with AutoCarver's dependencies, `optbinning` 1.1.0 and `pyarrow` (Python 3.12). AutoCarver itself is
read from the repository, or from `--code PATH` for another version.

Sample sizes are those of the binning study. They keep runs short, and are not meant to show speed on large data: see
`scale.py` for up to 500,000 rows.

| File | Role |
|---|---|
| `cases.py` | real datasets from `data/`; synthetic ones only serve the output comparison |
| `prepare_data.py`, `prepare_large.py` | export the real datasets to `data/` (not in git); run them from the binning study |
| `scores_data.py` | downloads public datasets with a multiclass or an ordinal target from OpenML, and cleans them |
| `scores.py` | test score and size of a model built on the bins of each tool; saved runs in `results/scores.json` |
| `tools.py` | how each tool is called |
| `bench.py`, `report.py`, `run.py` | timings, tables, both |
| `scale.py` | time and memory on large samples; saved runs in `results/large.json` |
| `profile_fit.py` | where the time of one fit goes |
| `reference.py` | freezes the outputs of a version, then compares another version with them |

`scores.py` compares the quality of the bins, not the time. It downloads its datasets, so it runs without the binning study:

```bash
python scores.py report results/scores.json   # tables of the saved run
python scores.py run results/try.json         # runs again (about 15 minutes on 8 cores with --jobs 8)
```

To check that a change leaves the outputs alone:

```bash
python reference.py freeze results/reference --code PATH_TO_THE_OLD_VERSION
python reference.py compare results/reference
```

For `transform`, carvers are fitted once and saved, then loaded by each version:

```bash
python transform.py fit results/reference-transform
python transform.py freeze results/reference-transform --code PATH_TO_THE_OLD_VERSION
python transform.py compare results/reference-transform
python transform.py time results/reference-transform results/transform-after.json --optbinning
```

Its timings are in `results/transform-before.json` and `results/transform-after.json` (seconds, 7 repeats, one core).
optbinning gets dates already converted to numbers, and no categorical feature for multiclass targets.
