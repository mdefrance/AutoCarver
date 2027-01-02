Quick Start
===========


Runnable example
----------------

The whole workflow on the Titanic dataset: declare the features, carve them on a train
sample while a dev sample checks robustness, inspect the result, save and reload. This
snippet is executed by the test suite (``tests/examples/test_quick_start.py``) and is
the same as the one in the README.

.. literalinclude:: examples/quick_start.py
   :language: python
   :start-after: # --8<-- [start:quick_start]
   :end-before: # --8<-- [end:quick_start]
   :dedent:

The sections below walk through each step with placeholders, to adapt to your own data.


Setting things up
-----------------

Target type and Carver selection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Depending on one's desired modelling task, several Carvers are implemented:

 * :ref:`BinaryCarver`
 * :ref:`MulticlassCarver` (one binning per feature, joint) or :ref:`OneVsRestCarver` (a binning per class)
 * :ref:`ContinuousCarver`

In the following quick start example, we will consider a binary classification problem:

.. code-block:: python

    target = "binary_target"

Hence the use of :class:`BinaryCarver` and :class:`ClassificationSelector` in following code blocks.



Data Sampling
^^^^^^^^^^^^^

**AutoCarver** unables testing for robustness of carved modalities on ``X_dev`` while maximizing the association between ``X_train`` and ``y_train``.

.. code-block:: python

    # defining training and testing sets
    train_set = ...  # used to fit the AutoCarver and the model
    dev_set = ...  # used to validate the AutoCarver's buckets and optimize the model's parameters/hyperparameters
    test_set = ...  # used to evaluate the final model's performances



Setting up Features to Carve
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from AutoCarver import Features

    features = Features(
        numericals=['numerical1', 'numerical2', 'discrete1', 'discrete2_with_nan'],
        categoricals=['categorical1', 'categorical2', 'categorical3_with_nan'],
        ordinals={'ordinal1': ['low', 'medium', 'high'], 'ordinal2_with_nan': ['low', 'medium', 'high']},
    )

Qualitative features will automatically be converted to :class:`str` if necessary.
Ordinal features are added, alongside there expected ordering.

To wrap already-instantiated feature objects (e.g. :class:`CategoricalFeature`,
:class:`OrdinalFeature`, :class:`NumericalFeature`) use :meth:`Features.from_list`
instead. Collection-level state (``nan`` / ``default`` / ``ordinal_encoding`` / ``dropna``)
can be propagated to every feature via a :class:`FeaturesConfig`.




Using AutoCarver
----------------

Fitting AutoCarver
^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from AutoCarver import BinaryCarver

    # intiating AutoCarver
    binary_carver = BinaryCarver(
        features=features,
        min_freq=0.02,  # minimum frequency per modality (default 0.02)
        max_n_mod=5,  # maximum number of modalities per carved feature (default 5)
    )

    # fitting on training sample, a dev sample can be specified to evaluate carving robustness
    train_set_discretized = binary_carver.fit_transform(train_set, train_set[target], X_dev=dev_set, y_dev=dev_set[target])

.. note::

    Behavioral toggles (``copy``, ``ordinal_encoding``, ``dropna``, ``verbose``,
    ``n_jobs``, ``min_freq_alpha``, …) are passed as one dictionary, typed as
    :ref:`ProcessingConfig`, e.g. ``config={"n_jobs": 4}``. Carvers default
    ``dropna`` and ``ordinal_encoding`` to ``True``.

    ``min_freq`` is gated by a Wilson score confidence interval at significance
    ``min_freq_alpha`` (default ``0.05``): raise it for a stricter representativity
    test, lower it for more lenient merging — see :ref:`MinFreqViability` for the
    formula. ``n_jobs > 1`` parallelises the per-feature combination search via
    ``multiprocessing.Pool``; useful only on hundreds-to-thousands of features
    (see :ref:`CarverParallelism`).

    To pick a different association metric, pass a pre-built
    :ref:`combination evaluator <Combinations>` via the
    ``combination_evaluator`` keyword (e.g. :class:`CramervCombinations` for binary).
    The search uses :ref:`progressive top-K interval dynamic programming (DP) <DPTopK>`
    for both Kruskal-H and Pearson :math:`\chi^2`; statistically equivalent to the
    legacy enumerate-and-score path.

Recommended settings per use case
----------------------------------

.. list-table::
   :header-rows: 1

   * - Use case
     - Settings
     - Why
   * - Credit scoring (default)
     - ``min_freq=0.02, max_n_mod=5`` + ``X_dev`` or ``cv=5``
     - As many modalities as the data supports, each checked for stability. Add ``TschuprowtCombinations()`` for fewer.
   * - Rare events (fraud, claims)
     - ``min_freq=0.01, max_n_mod=5`` + ``CramervCombinations()`` + ``cv=5``
     - Lower ``min_freq`` keeps thin-but-informative modalities; CV guards against overfitting them.
   * - Fast exploration
     - ``min_freq=0.05, max_n_mod=4``, no dev set
     - Coarser bins, fastest search; add a dev set before trusting the result.



Applying AutoCarver
^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    # transforming dev/test sample accordingly
    dev_set_discretized = binary_carver.transform(dev_set)
    test_set_discretized = binary_carver.transform(test_set)



Saving AutoCarver
^^^^^^^^^^^^^^^^^

All **Carvers** can safely be serialized as a ``.json`` file, given as a ``str`` or a
:class:`pathlib.Path`.

.. code-block:: python

    binary_carver.save("my_carver.json")


Loading AutoCarver
^^^^^^^^^^^^^^^^^^

**Carvers** can safely be loaded from a ``.json`` file.

.. code-block:: python

    from AutoCarver import BinaryCarver

    binary_carver = BinaryCarver.load("my_carver.json")



Feature Selection
-----------------

.. code-block:: python

    from AutoCarver.selectors import ClassificationSelector

    # select the best 25 most target associated features
    classification_selector = ClassificationSelector(
        features=binary_carver.features,  # carved features to select from
        n_best_features=25,  # total number of features to select, split across data types
    )
    best_features = classification_selector.fit(train_set_discretized, train_set_discretized[target]).selected_features

.. note::

    Selectors mirror the carver API: ``fit`` scores/ranks/filters and stores the
    selection, ``transform`` restricts ``X`` to the selected columns, and
    ``selected_features`` returns the selected :class:`Features` directly.
    Inspect the measure/filter values per feature through ``summary``, exactly as
    for the carvers. Every feature is scored exactly (no sampling), yet selection
    stays fast through vectorized, all-columns-at-once measures.

    ``n_best_features`` is a **total** budget, split **evenly** across the feature
    types; seats a type cannot fill go to the other (100 seats over 400 qualitative
    and 100 quantitative features gives 50/50; with only 25 quantitative features it
    gives 25/75). Leave it out to apply no cap at all — the measures' thresholds and
    the redundancy filters still apply. The default redundancy filters drop
    near-duplicates only (``TschuprowtFilter(0.9)``, ``SpearmanFilter(0.95)``). Measures and filters are swapped through a ``SelectionConfig``, per
    feature type — see :ref:`Selectors`.

