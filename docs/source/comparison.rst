.. _comparison:

Comparison with other binning libraries
=======================================

Three Python libraries are usually considered for feature discretization:

* **AutoCarver** — supervised, target-association-driven binning with dev-set robustness validation.
* `optbinning <https://github.com/guillermo-navas-palencia/optbinning>`_ — supervised binning: CART pre-binning, then constraint / mixed-integer programming over the pre-bins.
* `sklearn.preprocessing.KBinsDiscretizer <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html>`_ — unsupervised quantile / uniform / k-means binning.

This page compares them on :ref:`results <comparison_results>`, scope, algorithm, and ergonomics so you can pick the right tool for your problem. The runnable code snippets are unit-tested in ``tests/examples/test_comparison_snippets.py``.

The question is not only what each library adds, but what you lose without it: skip ordinal handling and the declared modality order of your features is gone; skip a dev-set veto and nothing stops a bin that only exists in your training sample.


.. _comparison_results:

Results on real data
--------------------

We binned two public datasets with each library, one-hot encoded the bins and fitted the same linear model on them. Home Credit Default Risk has a binary target (184,499 training rows, 120 features) and Allstate Claims Severity a continuous one (112,607 training rows, 130 features). Scores are means over 5 random splits, on a test sample.


Score and model size
^^^^^^^^^^^^^^^^^^^^

With the same settings for every library (5 bins at most):

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * -
     - **AutoCarver**
     - **optbinning**
     - **KBinsDiscretizer**
   * - Home Credit, test AUC
     - 0.751
     - 0.751
     - 0.739
   * - Home Credit, columns
     - 211
     - 333
     - 266
   * - Allstate, test R²
     - 0.510
     - 0.472
     - 0.516
   * - Allstate, columns
     - 215
     - 181
     - 847

On Home Credit, AutoCarver and optbinning have the same score, but the model built with AutoCarver has 37% fewer columns. On Allstate, KBinsDiscretizer has the best score. However, it does not bin the 116 categorical features, so its model is about four times larger.

A gap in score can come from the size of the model alone. To compare AutoCarver and optbinning at the same size, we changed the maximum number of bins:

.. image:: _static/comparison_chart.svg
   :alt: Test score against number of columns: AutoCarver is above optbinning at the same number of columns on both datasets
   :width: 100%

The best models are at the top left: a higher score with fewer columns. The line of AutoCarver is above the one of optbinning on both datasets. At the same number of columns, AutoCarver is ahead by about 0.01 AUC on Home Credit and 0.035 R² on Allstate, on the 5 splits. optbinning was only made smaller by lowering its number of bins: other ways, such as selecting features, were not tried. Note that the axes do not start at 0, which makes the gaps look larger.


Multiclass and ordinal targets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

We ran a similar comparison on 12 public datasets with a multiclass target and 9 with an ordinal one: 2,000 to 10,000 training rows, 5 random splits, groups of at least 2% of the rows and 5 bins at most. The model is the same logistic regression for every method.

- Multiclass: optbinning only bins numerical features here, so every method gets numerical features only.
- Ordinal: optbinning has no ordinal target, so it gets the levels as a continuous one.

Scores are means of the test AUC over classes (multiclass), or over the cuts between two levels (ordinal):

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * -
     - **AutoCarver**
     - **optbinning**
     - **Equal-frequency bins**
   * - Multiclass, test AUC
     - 0.877
     - 0.849
     - 0.875
   * - Multiclass, columns
     - 82
     - 74
     - 86
   * - Ordinal, test AUC
     - 0.839
     - 0.830
     - 0.837
   * - Ordinal, columns
     - 38
     - 76
     - 79

The multiclass gap comes from two datasets. optbinning merges the bins where a class has no rows, so it can lose the features that separate the classes best. On ``sdss17`` (stars, galaxies and quasars), it leaves the redshift in a single bin and scores 0.870 against 0.990 for AutoCarver. On ``texture``, it scores 0.785 against 0.998. Without these two datasets, AutoCarver and optbinning are equal (0.854 and 0.853).

The mean hides the other datasets, so we also counted them. A dataset is won when the mean gap is at least 0.002 AUC, with the same sign on at least 4 splits out of 5:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - AutoCarver against optbinning
     - **Won**
     - **Tied**
     - **Lost**
   * - Multiclass, 5 bins at most
     - 4
     - 5
     - 3
   * - Multiclass, same number of columns
     - 8
     - 4
     - 0
   * - Ordinal, 5 bins at most
     - 5
     - 2
     - 2
   * - Ordinal, same number of columns
     - 8
     - 1
     - 0

With the same maximum number of bins, the difference is not significant (Wilcoxon test over datasets: p = 0.57 for multiclass, 0.16 for ordinal). With the same number of columns, it is (p = 0.009 and 0.004). In other words, AutoCarver mostly gives a similar score with a smaller model. This is clearest on ordinal targets, with half the columns. With up to 10 bins, optbinning reaches 0.838 on ordinal targets, with 119 columns.

For the same number of columns, we varied the maximum number of bins of optbinning from 2 to 10 and interpolated its score. When AutoCarver was out of its range of sizes (5 splits of 60 for multiclass, 16 of 45 for ordinal), we took the closest one.

Equal-frequency bins do well here: AutoCarver is only 0.002 AUC ahead on both types of targets. What it adds is a smaller model on ordinal targets, and bins checked on a dev sample.


Fitting time
^^^^^^^^^^^^

We timed ``fit`` on other real datasets, on one core, with groups of at least 2% of the rows and 5 bins at most. Times are totals over all fits. Samples have 1,000 to 10,000 rows, and 300,000 to 500,000 in the last row. "Before" is AutoCarver before the faster search of 8.0.0:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * -
     - **AutoCarver**
     - **optbinning**
     - Before
   * - Binary (16 fits)
     - 6.1 s
     - 6.7 s
     - 392 s
   * - Continuous (17 fits)
     - 8.7 s
     - 9.3 s
     - 346 s
   * - Multiclass (4 fits)
     - 2.0 s
     - 4.4 s
     - 30 s
   * - Ordinal (4 fits)
     - 2.1 s
     - 1.5 s
     - 34 s
   * - **All targets (41 fits)**
     - **18.9 s**
     - **21.9 s**
     - **803 s**
   * - **Large samples (8 fits)**
     - **23.5 s**
     - **24.1 s**
     - **173 s**

AutoCarver and optbinning now take about the same time overall. This depends on the dataset: in the last row, AutoCarver is twice as slow on one of them and almost twice as fast on another.

The two libraries do not do the same work. AutoCarver also checks its bins on a dev sample. optbinning has no categorical features for multiclass targets, so they were left out on its side, and it was given ordinal targets as continuous ones. "Before" is a development version of 8.0.0, which already used the BIC by default.


Limits
^^^^^^

These scores come from 23 datasets and linear models, on one machine. They do not tell which library is better in general. We also chose the default settings of AutoCarver 8.0.0 on the multiclass and ordinal datasets above, which can favour it. They are not a ranking on IV or Tschuprow's T either, since these metrics favour the library that maximizes them.

The notebook has the code for Home Credit and Allstate, the spread between splits and the features that were dropped. The fitting times it shows were measured before the faster search of 8.0.0. The code for the multiclass and ordinal targets is not published yet. The code of the timings above is in the `benchmarks folder <https://github.com/mdefrance/AutoCarver/tree/main/benchmarks>`_.

.. toctree::
    :maxdepth: 1

    examples/Comparison/comparison_notebook


Scope at a glance
-----------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 25 20

   * -
     - **AutoCarver**
     - **optbinning**
     - **KBinsDiscretizer**
   * - Supervised (uses ``y``)
     - yes
     - yes
     - no
   * - Binary classification
     - :class:`BinaryCarver`
     - ``OptimalBinning``
     - n/a
   * - Multiclass classification
     - :class:`MulticlassCarver` — **one binning per feature** (joint, against the full K-class target); :class:`OneVsRestCarver` available for a per-class binning instead
     - ``MulticlassOptimalBinning`` — one shared binning per feature (one-vs-rest objective), **numerical features only**
     - n/a
   * - Regression / continuous target
     - :class:`ContinuousCarver`
     - ``ContinuousOptimalBinning``
     - n/a
   * - Quantitative features
     - yes
     - yes
     - yes
   * - Categorical features
     - yes
     - yes
     - no (must encode first)
   * - Ordinal features (with known order)
     - yes (:class:`OrdinalDiscretizer` enforces the declared order)
     - via ``user_splits`` workaround
     - no
   * - ``NaN`` as own modality
     - yes
     - yes
     - no (raises)
   * - Held-out dev-set robustness check
     - **yes (built in)**
     - no
     - no
   * - Search of the best binning for fixed ``min_freq`` / ``max_n_mod`` / metric
     - exact over consecutive groupings when a viable candidate is in the first top-K batch (interval dynamic programming, DP); see :ref:`its limits <DPLimits>`
     - solved over its CART pre-bins (CP / MIP, within a solver time limit)
     - n/a (no objective)
   * - Confidence-interval-guarded ``min_freq``
     - **yes — Wilson score interval (tunable** ``min_freq_alpha`` **)**
     - no (hard threshold)
     - n/a
   * - Per-feature parallelism for hundreds-to-thousands of features
     - yes (``n_jobs`` via ``multiprocessing.Pool``)
     - yes (``BinningProcess(n_jobs=...)``)
     - yes (sklearn-native ``n_jobs`` semantics)
   * - Per-bin stats + carving history after ``fit``
     - **yes —** ``Features.summary`` **and** ``Features.history``
     - via ``binning_table``
     - no
   * - JSON round-trip persistence
     - yes
     - via pickle
     - via pickle
   * - sklearn ``Pipeline`` compatible
     - yes (``BaseEstimator`` / ``TransformerMixin``)
     - yes
     - yes
   * - Feature pre-selection helpers
     - :class:`ClassificationSelector`, :class:`RegressionSelector` (association measures plus redundancy filters)
     - yes (``BinningProcess(selection_criteria=...)``, by IV, Gini, quality score)
     - no


Algorithmic axis
----------------

The three libraries answer "what's a good bin?" with very different objectives:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Library
     - Objective
     - Constraint surface
   * - **AutoCarver**
     - Maximize the gain in **BIC** (default), or **Tschuprow's T** or **Cramér's V** between the carved feature and the binary target — generalised to a K-class :math:`\chi^2` for the joint :class:`MulticlassCarver` (see :ref:`MulticlassChi2`) — or **Kruskal-Wallis H** for continuous targets — via **exhaustive top-K interval DP** over consecutive segmentations. The DP exploits additive decomposability of :math:`H` (and of :math:`\chi^2` at fixed :math:`k`) to enumerate the top-K partitions in closed form. The result is the best viable consecutive grouping when one lies in the first top-K batch (or with ``dp_escalate=True``). With BIC, missing values are placed by the DP as well. With the other metrics, they are tried around the best partitions only, so the overall search is not exhaustive. See :ref:`DPTopK` for details and parity guarantees against ``scipy.stats``.
     - ``min_freq`` (minimum bucket share, gated by a Wilson score CI at significance ``min_freq_alpha`` — see :ref:`MinFreqViability`), ``max_n_mod`` (cap on number of modalities), monotonic ordering for ordinal features (enforced by :class:`OrdinalDiscretizer`), and a dev-set veto: any candidate that flips its target-rate ordering on the dev set is rejected.
   * - **optbinning**
     - Maximize **Information Value (IV)** (binary) or split-gain analogues. A CART decision tree first produces pre-bins (``prebinning_method="cart"`` by default); the optimal merge of those pre-bins is then solved with constraint programming (CP-SAT, the default ``solver="cp"``) or a mixed-integer program (``solver="mip"``).
     - User-declarable monotonicity, minimum bin size, maximum number of bins, optional WoE smoothing, and constraint blocks (e.g. PSI-based stability).
   * - **KBinsDiscretizer**
     - **No target awareness.** Splits are placed on the marginal distribution of ``X`` only: equal-frequency (``quantile``), equal-width (``uniform``), or 1-D k-means.
     - ``n_bins`` per feature; that's it.

The takeaway: **AutoCarver and optbinning both optimize against the target**, but AutoCarver's robustness step (the dev-set veto, with a Wilson-CI-guarded ``min_freq`` check on both train and dev) is something optbinning does not do natively — you'd have to script it yourself with cross-validation. The two libraries place their stability check at opposite ends: optbinning constrains PSI *while* solving for bins, AutoCarver vetoes rank inversions *while* carving and then re-runs the whole viability filter — plus PSI and a :math:`\chi^2` drift test — against any later sample (see :ref:`Stability`). KBinsDiscretizer is a different category: it's a fast preprocessing primitive, not a supervised binner.


Side-by-side: bin a mixed feature set on the same data
-------------------------------------------------------

The same problem — discretize four numeric columns and one categorical column of the Titanic data — solved three ways. All three blocks are runnable; the optbinning and KBinsDiscretizer blocks are skipped automatically in CI when those libraries are not installed.


AutoCarver
^^^^^^^^^^

.. code-block:: python

    import pandas as pd
    from sklearn.model_selection import train_test_split

    from AutoCarver import BinaryCarver, Features

    url = "https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv"
    data = pd.read_csv(url)
    target = "Survived"
    train, dev = train_test_split(data, test_size=0.33, random_state=42, stratify=data[target])

    features = Features(
        categoricals=["Sex"],
        numericals=["Age", "Fare", "Siblings/Spouses Aboard", "Parents/Children Aboard"],
        ordinals={"Pclass": ["1", "2", "3"]},
    )
    carver = BinaryCarver(features=features, min_freq=0.05, max_n_mod=5)
    carver.fit(train, train[target], X_dev=dev, y_dev=dev[target])
    train_binned = carver.transform(train)

* **One call** covers numeric, categorical, and ordinal columns.
* The dev set is consumed at ``fit`` time: any bin combination whose target-rate ordering doesn't survive on the dev sample is discarded.
* Persisting the fitted state is ``carver.save("titanic_carver.json")``.


optbinning
^^^^^^^^^^

.. code-block:: python

    import pandas as pd
    from sklearn.model_selection import train_test_split
    from optbinning import BinningProcess

    url = "https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv"
    data = pd.read_csv(url)
    target = "Survived"
    train, _ = train_test_split(data, test_size=0.33, random_state=42, stratify=data[target])

    variable_names = [
        "Age", "Fare", "Siblings/Spouses Aboard", "Parents/Children Aboard",
        "Sex", "Pclass",
    ]
    binning_process = BinningProcess(
        variable_names=variable_names,
        # Pclass is nominal here: optbinning has no first-class ordinal type
        categorical_variables=["Sex", "Pclass"],
    )
    binning_process.fit(train[variable_names], train[target])
    train_binned = pd.DataFrame(
        binning_process.transform(train[variable_names], metric="bins"),
        columns=variable_names,
        index=train.index,
    )

* ``BinningProcess`` bins all declared columns in **one** ``fit`` (a per-feature ``OptimalBinning`` API also exists).
* No held-out validation step; you'd add cross-validation yourself.
* Ordinal columns must be passed as ``categorical`` (with optional ``user_splits``), losing the known order.


KBinsDiscretizer
^^^^^^^^^^^^^^^^

.. code-block:: python

    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import KBinsDiscretizer

    url = "https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv"
    data = pd.read_csv(url)
    target = "Survived"
    train, _ = train_test_split(data, test_size=0.33, random_state=42, stratify=data[target])

    numeric_cols = ["Age", "Fare", "Siblings/Spouses Aboard", "Parents/Children Aboard"]
    train_numeric = train[numeric_cols].fillna(train[numeric_cols].median())

    kbd = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
    train_binned = pd.DataFrame(
        kbd.fit_transform(train_numeric),
        columns=numeric_cols,
        index=train.index,
    )

* **Unsupervised** — the target is never used, so the bins do not maximize anything related to ``y``.
* No support for categoricals or ``NaN`` — you must impute and encode first.
* Strong baseline when you need fast, model-agnostic binning and you accept that bins won't be target-optimal.


When to pick which
------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Pick
     - When
   * - **AutoCarver**
     - You want supervised binning **and** you have (or can carve out) a dev sample, you mix numeric / categorical / ordinal columns, you need a JSON-portable artifact to ship to a scorecard or production model, or you also need feature pre-selection.
   * - **optbinning**
     - You want IV-driven binning solved as a true optimization problem, you need fine-grained per-feature constraints (monotonicity, WoE smoothing, PSI-based stability), and you are comfortable managing validation yourself.
   * - **KBinsDiscretizer**
     - You need a fast, unsupervised preprocessing step inside an sklearn ``Pipeline`` — e.g. as input to a tree-free linear model — and you don't need target-aware bins.

A reasonable rule of thumb: reach for **KBinsDiscretizer** when binning is a *preprocessing* concern, **AutoCarver** when binning is a *modelling* concern with a held-out validation budget, and **optbinning** when you need to encode hard business constraints into each feature's bin definition.


Caveats
-------

* All three libraries are actively maintained; the table reflects the public APIs as of AutoCarver |release| (2026-05). Open an issue if anything has drifted.
* The DP top-K search strategy is statistically equivalent to the previous enumerate-and-score path: parity tests pin bit-exact agreement against :func:`scipy.stats.kruskal` (continuous) and :func:`scipy.stats.chi2_contingency` (binary, ``correction=False``; V/T are then bias-corrected, see :ref:`stats_bias_correction`). Performance numbers in older issues, pre-DP, are no longer representative.
