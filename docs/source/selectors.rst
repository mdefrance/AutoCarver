.. _Selectors:

Selectors
=========

**AutoCarver** implements **Selectors**, they provide the following, association-centric, Data Selection steps: 

   1. Measuring association with a target and ranking features accordingly.
   2. Filtering out features too associated to a better ranked feature. By default only
      near-duplicates are dropped (``TschuprowtFilter(0.9)``, ``SpearmanFilter(0.95)``);
      pass lower thresholds to filter more.

It allows one to select features:

    * Whatever there type: quantitative or qualitative
    * Whatever the optimization task: :ref:`ClassificationSelector` or :ref:`RegressionSelector`


In general, associations are computed according to the provided data types of :math:`x` and :math:`y`:

+-----------------------+---------------------------------------------------------------------+--------------------------------------------------+
| :math:`x` \\ :math:`y`| Qualitative                                                         | Quantitative                                     |
+-----------------------+---------------------------------------------------------------------+--------------------------------------------------+
| Qualitative           | Pearson's :math:`\chi^2`, Cramér's :math:`V`, Tschuprow's :math:`T` | Kruskal-Wallis' :math:`H`, :math:`R` coefficient |
+-----------------------+---------------------------------------------------------------------+--------------------------------------------------+
| Quantitative          | Kruskal-Wallis' :math:`H`, :math:`R` coefficient                    | Pearson's :math:`r`, Spearman's :math:`\rho`     |
+-----------------------+---------------------------------------------------------------------+--------------------------------------------------+

See :ref:`Measures` and :ref:`Filters`, for details on measures and filters' implementation.


Selectors are `scikit-learn <https://scikit-learn.org/>`_ transformers built like
the :ref:`carvers <Carvers>`: from a :class:`Features` set, a total
``n_best_features`` budget and a :class:`SelectionConfig` carrying the swappable
per-type ``measures`` / ``filters``.

   * :meth:`~AutoCarver.selectors.ClassificationSelector.fit` scores every feature against
     the target, ranks them per measure, and filters out redundant ones.
   * :meth:`~AutoCarver.selectors.ClassificationSelector.transform` restricts ``X`` to the
     selected columns; :attr:`~AutoCarver.selectors.ClassificationSelector.selected_features`
     returns the selected :class:`Features` directly.
   * :attr:`~AutoCarver.selectors.ClassificationSelector.summary` returns the per-feature
     table of measure/filter values and ranks that drove the selection, just like
     :attr:`~AutoCarver.carvers.BinaryCarver.summary` on the carvers.

Selection is **exhaustive** — every feature is scored exactly — but fast: each
measure scores all features of a type in a single vectorized pass rather than one
call per feature.

.. code-block:: python

    from AutoCarver.selectors import ClassificationSelector

    # 25 features in total, split evenly across types (seats a type cannot fill go to
    # the other); omit n_best_features altogether to apply no cap (the measures'
    # thresholds and the redundancy filters still apply)
    selector = ClassificationSelector(features=features, n_best_features=25)
    selector.fit(X, y)  # or selector.fit_transform(X, y) to keep only selected features in X
    best_features = selector.selected_features
    selector.summary  # inspect the measure/filter values per feature

.. note::

    To select among carved features, pass the carver's features:
    ``ClassificationSelector(features=carver.features, ...)``. A carver works on
    its own copy, so the :class:`Features` you built before carving stay raw —
    their quantitative features would be scored with quantitative measures
    (e.g. Kruskal) instead of qualitative ones (e.g. Tschuprow's T). This holds
    the same way for a fitted and for a reloaded carver.


Measures and filters are declared **per feature type**, so a qualitative-only
measure can never silently leave the quantitative features unranked. Any slot
left unset falls back to the task-appropriate default for that type.

.. code-block:: python

    from AutoCarver.selectors import (
        ClassificationSelector,
        TschuprowtMeasure, KruskalEtaSquaredMeasure, CramervFilter, SpearmanFilter,
    )

    # a SelectionConfig is a typed dictionary: leave out any key to keep its default
    config = {
        "qualitative_measures": [TschuprowtMeasure(threshold=0.001)],
        "quantitative_measures": [KruskalEtaSquaredMeasure(threshold=0.01)],  # effect size in [0, 1]
        "qualitative_filters": [CramervFilter(threshold=0.7)],
        "quantitative_filters": [SpearmanFilter(threshold=0.9)],
        "verbose": True,  # prints how many features were kept, per type
    }
    selector = ClassificationSelector(features, n_best_features=50, config=config)

.. autoclass:: AutoCarver.selectors.SelectionConfig

.. autofunction:: AutoCarver.selectors.utils.base_selector.split_budget

.. _ClassificationSelector:

Classification tasks
--------------------


.. autoclass:: AutoCarver.selectors.ClassificationSelector
    :members: fit, transform, selected_features, summary


.. _RegressionSelector:

Regression tasks
----------------


.. autoclass:: AutoCarver.selectors.RegressionSelector
    :members: fit, transform, selected_features, summary






.. _Measures:

Association measures, X by y 
----------------------------


.. _QuantiMeasures:

Quantitative measures
.....................


.. _pearson:

Pearson's :math:`r`
^^^^^^^^^^^^^^^^^^^

For a **quantititative** feature :math:`x`, the association with a **quantitative** target :math:`y` is computed using `pandas.DataFrame.corr <https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html>`_.

Pearson's :math:`r`, as known as the bivariate correlation, is a measure of linear correlation between quantitative features.
It is computed using the following formula:

.. math::

    r_{xy}= \frac{\sum_{i=1}^{n}{(x^i-\bar{x})(y^i-\bar{y})}}{\sqrt{\sum_{i=1}^{n}{(x^i-\bar{x})^2}}  \sqrt{\sum_{i=1}^{n}{(y^i-\bar{y})^2}}}

where:

 * :math:`n` is the number of observations
 * :math:`x^i` is the :math:`i` th observation of :math:`x`
 * :math:`y^i` is the :math:`i` th observation of :math:`y`
 * :math:`\bar{x}=\frac{1}{n}\sum_{i=1}^n{x^i}` is the sample mean of :math:`x`
 * :math:`\bar{y}=\frac{1}{n}\sum_{i=1}^n{y^i}` is the sample mean of :math:`y`



.. autoclass:: AutoCarver.selectors.measures.PearsonMeasure
    :members: compute_association, validate, is_x_quantitative, is_y_quantitative, higher_is_better, rank_by_magnitude


Spearman's :math:`\rho`
^^^^^^^^^^^^^^^^^^^^^^^


For a **quantitative** feature :math:`x`, the corresponding order feature :math:`x_o` is the sorted sample of :math:`x` such that any :math:`i` in :math:`(1, n-1)` verifies :math:`x_o^i \leq x_o^{i+1}`, where :math:`n` is the number of observations. For the same feature :math:`x`, the corresponding rank :math:`x_r` is the index of :math:`x`'s values in :math:`x_o`.

Spearman's :math:`\rho` is Pearson's :math:`r` computed on the rank features. As so, Spearman's :math:`\rho` is computed with the following formula:

.. math::

    \rho=r_{x_{r}y_{r}}

where:

 * :math:`x_{r}` is the ranked version of :math:`x`
 * :math:`y_{r}` is the ranked version of :math:`y`
 * :math:`r_{x_{r}y_{r}}` is Pearson's :math:`r` linear correlation coefficient between :math:`x_{r}` and :math:`y_{r}`



.. autoclass:: AutoCarver.selectors.measures.SpearmanMeasure
    :members: compute_association, validate, is_x_quantitative, is_y_quantitative, higher_is_better, rank_by_magnitude




.. note::

    * :class:`SpearmanMeasure` is the default measure for each :class:`QuantitativeFeature` when using :class:`RegressionSelector`.




.. _distance:

Distance Correlation
^^^^^^^^^^^^^^^^^^^^


For a **quantitative** feature :math:`x` and a **quantitative** target :math:`y` with :math:`n` paired observations,
distance correlation (Székely, Rizzo and Bakirov, 2007) measures any kind of dependence, linear or not.
It starts from the pairwise distance matrices :math:`a_{ij} = |x^i - x^j|` and :math:`b_{ij} = |y^i - y^j|`,
double-centred:

.. math::

    A_{ij} = a_{ij} - \bar{a}_{i\cdot} - \bar{a}_{\cdot j} + \bar{a}_{\cdot\cdot},
    \qquad
    B_{ij} = b_{ij} - \bar{b}_{i\cdot} - \bar{b}_{\cdot j} + \bar{b}_{\cdot\cdot}

where :math:`\bar{a}_{i\cdot}`, :math:`\bar{a}_{\cdot j}` and :math:`\bar{a}_{\cdot\cdot}` are the row, column and
grand means of :math:`a` (same for :math:`b`). The squared distance covariance and the distance correlation are

.. math::

    \text{dCov}^2(x, y) = \frac{1}{n^2}\sum_{i=1}^{n}\sum_{j=1}^{n}{A_{ij} B_{ij}},
    \qquad
    \text{dCor}(x, y) = \sqrt{\frac{\text{dCov}^2(x, y)}{\sqrt{\text{dCov}^2(x, x)\,\text{dCov}^2(y, y)}}}

with :math:`\text{dCor}(x, y) = 0` when :math:`x` or :math:`y` is constant.

 * :math:`\text{dCor}` lies in :math:`[0, 1]`; it is :math:`1` for an affine relation :math:`y = a x + b`.
 * Its population value is :math:`0` if and only if :math:`x` and :math:`y` are independent, so unlike
   :ref:`Pearson's r <pearson>` it detects non-linear dependence (for :math:`y = x^2` with a symmetric
   :math:`x`, :math:`r \approx 0` while :math:`\text{dCor} \approx 0.5`).
 * It is computed on every non-missing row, exactly, with the
   `dcor <https://dcor.readthedocs.io>`_ package's :math:`O(n \log n)` algorithm for one-dimensional samples
   (about 3 seconds for a million rows), instead of the :math:`O(n^2)` distance matrices above. The first
   call loads ``dcor`` and compiles its numba kernels, which takes several seconds.
 * ``dcor`` is an optional dependency: install it with ``pip install "autocarver[dcor]"``
   (see :doc:`installation`).

References: G. J. Székely, M. L. Rizzo, N. K. Bakirov, "Measuring and testing dependence by correlation of
distances", *Annals of Statistics* 35(6), 2007; X. Huo, G. J. Székely, "Fast computing for distance covariance",
*Technometrics* 58(4), 2016.



.. autoclass:: AutoCarver.selectors.measures.DistanceMeasure
    :members: compute_association, validate, is_x_quantitative, is_y_quantitative, higher_is_better, rank_by_magnitude



.. _kruskal:

Kruskal-Wallis' :math:`H` test statistic
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^


For a **quantitative** feature :math:`x`, the corresponding order feature :math:`x_o` is the sorted sample of :math:`x` such that any :math:`i` in :math:`(1, n-1)` verifies :math:`x_o^i \leq x_o^{i+1}`, where :math:`n` is the number of observations. For the same feature :math:`x`, the corresponding rank :math:`x_r` is the index of :math:`x`'s values in :math:`x_o`.


The association with a **qualitative** target :math:`y` is computed using `scipy.stats.kruskal <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html>`_.

Kruskal-Wallis' :math:`H` test statistic, as known as one-way ANOVA on ranks, allows one to check that two samples originate from the same distribution.
It is used to determine whether or not :math:`x` is distributed the same when :math:`y=y_0` to :math:`y=y_{n_y-1}` where :math:`n_y` is the number of modalities taken by :math:`y`.
See :ref:`stats_kruskal` for the definition.

.. autoclass:: AutoCarver.selectors.measures.KruskalMeasure
    :members: compute_association, validate, is_x_quantitative, is_y_qualitative, higher_is_better, is_reversible




.. note::

    * :class:`KruskalEtaSquaredMeasure` is the default measure for each :class:`QualitativeFeature` when using :class:`RegressionSelector`.
    * :class:`KruskalEtaSquaredMeasure` is the default measure for each :class:`QuantitativeFeature` when using :class:`ClassificationSelector`.



.. _kruskal_epsilon2:

Kruskal-Wallis' :math:`\varepsilon^2` effect size
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The raw :ref:`Kruskal-Wallis' H <kruskal>` statistic grows with the number of observations, which makes it unsuitable for comparing features of differing sample sizes. The epsilon-squared effect size normalizes it to :math:`[0, 1]`:

.. math::

    \varepsilon^2 = \frac{H}{N - 1}

where:

 * :math:`H` is :ref:`Kruskal-Wallis' H <kruskal>` test statistic
 * :math:`N` is the number of pooled (non-missing) observations

It is to Kruskal-Wallis what :ref:`Cramér's V <cramerv>` is to :ref:`Pearson's chi² <chi2>`: a sample-size-normalized effect size meant for cross-feature ranking.


.. autoclass:: AutoCarver.selectors.measures.KruskalEpsilonSquaredMeasure
    :members: compute_association, validate, is_x_quantitative, is_y_qualitative, higher_is_better, is_reversible


.. _kruskal_eta2:

Kruskal-Wallis' :math:`\eta^2` effect size
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Like :ref:`epsilon-squared <kruskal_epsilon2>`, the eta-squared effect size removes the sample-size inflation of the raw :ref:`H <kruskal>` statistic, but it additionally corrects for the number of groups :math:`k`:

.. math::

    \eta^2 = \frac{H - k + 1}{N - k}

where:

 * :math:`H` is :ref:`Kruskal-Wallis' H <kruskal>` test statistic
 * :math:`k` is the number of groups (modalities of :math:`y`)
 * :math:`N` is the number of pooled (non-missing) observations

The correction for :math:`k` is useful in the reversed (regression) case, where :math:`k` is the feature's modality count and therefore varies across features. The result is clamped to :math:`[0, 1]`.


.. autoclass:: AutoCarver.selectors.measures.KruskalEtaSquaredMeasure
    :members: compute_association, validate, is_x_quantitative, is_y_qualitative, higher_is_better, is_reversible


.. _R:


Coefficient of determination :math:`R`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
 
For a **binary** feature :math:`y` and a **quantitative** feature :math:`x` consider the following linear regression model:

.. math::

    x = \alpha + \beta y + \epsilon

where:
 * :math:`\alpha` and :math:`\beta` are the coefficient of the linear regression model
 * :math:`\epsilon` is the residual of the linear regression model 

The determination coefficient, often denoted as :math:`R^2`, is a statistical measure that quantifies the goodness of fit of a linear regression model.
In this specific case, it is equal to the square of Pearson's :math:`r` correlation coefficient between :math:`x` and :math:`y`.
AutoCarver computes :math:`R` as :math:`|r|`, with `scipy.stats.pearsonr <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html>`_, which gives the same value as:

.. math::

    R = \sqrt{ 1 - \frac{ SS_{res} }{ SS_{tot} } }


where:

 * :math:`n` is the number of observations
 * :math:`SS_{res} = \sum_{i=1}^n{(x_i - \alpha - \beta y_i)^2} = \sum_{i=1}^n{\epsilon_i^2}` is the residual sum of squares
 * :math:`SS_{tot} = \sum_{i=1}^n{(x_i - \bar{x})^2}` is the total sum of squares
 * :math:`\bar{x}=\sum_{i=1}^{n}{x_i}` is the sample mean of :math:`x`




.. autoclass:: AutoCarver.selectors.measures.RMeasure
    :members: compute_association, validate, is_x_quantitative, is_y_qualitative, is_y_binary, higher_is_better


.. _OutliersMeasures:

Outlier Detection Measures
^^^^^^^^^^^^^^^^^^^^^^^^^^



.. _zscore:

Standard Score
""""""""""""""

Standard score can be applied as a measure of deviation to determine outlier for **quantitative** features.
For a feature :math:`x` it is computed for any oservation :math:`x_i` as follows:

.. math::

    z_i = \frac{x_i - \bar{x}}{S}

where:

 * :math:`n` is the number of observations
 * :math:`\bar{x}=\frac{1}{n}\sum_{j=1}^n{x_j}` is the sample mean of :math:`x`
 * :math:`S=\sqrt{\frac{1}{n-1}\sum_{j=1}^n{(x_j - \bar{x})^2}}` is the sample standard deviation of :math:`x`


.. autoclass:: AutoCarver.selectors.measures.ZscoreOutlierMeasure
    :members: compute_association, validate, is_x_quantitative, is_x_qualitative, higher_is_better


.. _iqr:

Interquartile range
"""""""""""""""""""

Interquartile range is widely used as an outlier detection metric for **quantitative** features.
For a feature :math:`x` it is computed as follows:

.. math::

    IQR = Q_3 - Q_1

where:

 * :math:`Q_1` is the 25th percentile of the :math:`x`
 * :math:`Q_3` is the 75th percentile of the :math:`x`


Any observation :math:`x_i` of feature :math:`x`, can be considered an outlier if it does not verify:

.. math::

    Q1 - 1.5 IQR \leq x_i \leq Q3 + 1.5 IQR


.. autoclass:: AutoCarver.selectors.measures.IqrOutlierMeasure
    :members: compute_association, validate, is_x_quantitative, is_x_qualitative, higher_is_better




.. _QualiMeasures:


Qualitative measures
....................


.. _chi2:

Pearson's :math:`\chi^2` test statistic
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a **qualititative** feature :math:`x`, the association with a **qualitative** target :math:`y` is computed based on the `pandas.crosstab <https://pandas.pydata.org/docs/reference/api/pandas.crosstab.html>`_.

Pearson's :math:`\chi^2` test statistic is then computed using `scipy.stats.chi2_contingency <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html>`_ to perform association measuring.
See :ref:`stats_chi2` for the definition. The selector builds the contingency table with :func:`pandas.crosstab` and reports the raw, uncorrected statistic (no Yates continuity correction, see :ref:`stats_bias_correction`).

.. autoclass:: AutoCarver.selectors.measures.Chi2Measure
    :members: compute_association, validate, is_x_qualitative, is_y_qualitative, higher_is_better



.. _Cramerv:

Cramér's :math:`V`
^^^^^^^^^^^^^^^^^^

Based on Pearson's :math:`\chi^2`, Cramér's :math:`V` is computed. See :ref:`stats_cramerv_tschuprowt`
for the definition — the selector uses the *unrounded* variant
(:func:`AutoCarver.stats.cramerv_tschuprowt_unrounded`), with :math:`n` the
non-missing pair count and no ``tol`` quantisation. The value is **bias-corrected**
(Bergsma, 2013; see :ref:`stats_bias_correction`), which keeps features observed on
very different numbers of rows comparable: without it, a sparsely observed feature
with no signal can outrank a well-covered one with a real signal.

.. autoclass:: AutoCarver.selectors.measures.CramervMeasure
    :members: compute_association, validate, is_x_qualitative, is_y_qualitative, higher_is_better



.. _Tschuprowt:

Tschuprow's :math:`T`
^^^^^^^^^^^^^^^^^^^^^



Based on Pearson's :math:`\chi^2`, Tschuprow's :math:`T` is computed. See :ref:`stats_cramerv_tschuprowt`
for the definition — the selector uses the *unrounded* variant
(:func:`AutoCarver.stats.cramerv_tschuprowt_unrounded`), with :math:`n` the
non-missing pair count and no ``tol`` quantisation. The value is **bias-corrected**
(Bergsma, 2013; see :ref:`stats_bias_correction`), which keeps features observed on
very different numbers of rows comparable: without it, a sparsely observed feature
with no signal can outrank a well-covered one with a real signal.

.. autoclass:: AutoCarver.selectors.measures.TschuprowtMeasure
    :members: compute_association, validate, is_x_qualitative, is_y_qualitative, higher_is_better


.. note::

    * :class:`TschuprowtMeasure` is the default measure for each :class:`QualitativeFeature` when using :class:`ClassificationSelector`.







.. _Filters:

Association filters, X by X 
---------------------------


.. _QuantiFilters:

Quantitative filters
....................


.. _pearson_filter:

Pearson's :math:`r`
^^^^^^^^^^^^^^^^^^^

For a **quantititative** feature :math:`x_1`, the association with a **quantitative** feature :math:`x_2` is computed using `pandas.DataFrame.corr <https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html>`_.

Pearson's :math:`r`, as known as the bivariate correlation, is a measure of linear correlation between quantitative features.
It is computed using the following formula:

.. math::

    r_{x_1x_2}= \frac{\sum_{i=1}^{n}{(x_1^i-\bar{x_1})(x_2^i-\bar{x_2})}}{\sqrt{\sum_{i=1}^{n}{(x_1^i-\bar{x_1})^2}}  \sqrt{\sum_{i=1}^{n}{(x_2^i-\bar{x_2})^2}}}

where:

 * :math:`n` is the number of observations
 * :math:`x_1^i` is the :math:`i` th observation of :math:`x_1`
 * :math:`x_2^i` is the :math:`i` th observation of :math:`x_2`
 * :math:`\bar{x_1}=\frac{1}{n}\sum_{i=1}^n{x_1^i}` is the sample mean of :math:`x_1`
 * :math:`\bar{x_2}=\frac{1}{n}\sum_{i=1}^n{x_2^i}` is the sample mean of :math:`x_2`



.. autoclass:: AutoCarver.selectors.filters.PearsonFilter
    :members: filter, is_x_quantitative, higher_is_better, rank_by_magnitude




.. _spearman_filter:

Spearman's :math:`\rho`
^^^^^^^^^^^^^^^^^^^^^^^


For a **quantitative** feature :math:`x`, the corresponding order feature :math:`x_o` is the sorted sample of :math:`x` such that any :math:`i` in :math:`(1, n-1)` verifies :math:`x_o^i \leq x_o^{i+1}`, where :math:`n` is the number of observations. For the same feature :math:`x`, the corresponding rank :math:`x_r` is the index of :math:`x`'s values in :math:`x_o`.

Spearman's :math:`\rho` is Pearson's :math:`r` computed on the rank features. As so, Spearman's :math:`\rho` is computed with the following formula:

.. math::

    \rho=r_{x_{1_{r}}x_{2_{r}}}

where:

 * :math:`x_{1_{r}}` is the ranked version of :math:`x_1`
 * :math:`x_{2_{r}}` is the ranked version of :math:`x_2`
 * :math:`r_{x_{1_{r}}x_{2_{r}}}` is Pearson's :math:`r` linear correlation coefficient between :math:`x_{1_{r}}` and :math:`x_{2_{r}}`


.. autoclass:: AutoCarver.selectors.filters.SpearmanFilter
    :members: filter, is_x_quantitative, higher_is_better, rank_by_magnitude


.. note::

    * ``SpearmanFilter(0.95)`` is the default filter used for inter-:class:`QuantitativeFeature` association measure: it drops near-duplicates only (an identical or rescaled copy of a better-ranked feature). The class default ``threshold=1.0`` drops nothing.




.. _QualiFilters:


Qualitative filters
...................


.. _cramerv_filter:

Cramér's :math:`V`
^^^^^^^^^^^^^^^^^^

For a **qualititative** feature :math:`x_1`, the association with a **qualitative** feature :math:`x_2` is computed based on the `pandas.crosstab <https://pandas.pydata.org/docs/reference/api/pandas.crosstab.html>`_.

Pearson's :math:`\chi^2` statistics is then computed using `scipy.stats.chi2_contingency <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html>`_ to perform association measuring.
See :ref:`stats_chi2` for the definition.

Based on Pearson's :math:`\chi^2`, Cramér's :math:`V` is computed. See :ref:`stats_cramerv_tschuprowt`
for the definition — the selector uses the *unrounded* variant
(:func:`AutoCarver.stats.cramerv_tschuprowt_unrounded`), with :math:`n` the
non-missing pair count and no ``tol`` quantisation. The value is **bias-corrected**
(Bergsma, 2013; see :ref:`stats_bias_correction`), which keeps features observed on
very different numbers of rows comparable: without it, a sparsely observed feature
with no signal can outrank a well-covered one with a real signal.

.. autoclass:: AutoCarver.selectors.filters.CramervFilter
    :members: filter, is_x_qualitative, higher_is_better



.. _tschuprowt_filter:

Tschuprow's :math:`T`
^^^^^^^^^^^^^^^^^^^^^


Based on Pearson's :math:`\chi^2`, Tschuprow's :math:`T` is computed. See :ref:`stats_cramerv_tschuprowt`
for the definition — the selector uses the *unrounded* variant
(:func:`AutoCarver.stats.cramerv_tschuprowt_unrounded`), with :math:`n` the
non-missing pair count and no ``tol`` quantisation. The value is **bias-corrected**
(Bergsma, 2013; see :ref:`stats_bias_correction`), which keeps features observed on
very different numbers of rows comparable: without it, a sparsely observed feature
with no signal can outrank a well-covered one with a real signal.

.. autoclass:: AutoCarver.selectors.filters.TschuprowtFilter
    :members: filter, is_x_qualitative, higher_is_better


.. note::

    * ``TschuprowtFilter(0.9)`` is the default filter used for inter-:class:`QualitativeFeature` association measure: it drops near-duplicates only (an identical copy of a better-ranked feature, or the same feature at a coarser binning). The class default ``threshold=1.0`` drops nothing.

.. _DefaultChecks:

Default checks
--------------

Every selector adds these to its measures and filters when they are missing. With their
default threshold of ``1.0`` they drop only features that are entirely ``NaN``
(:class:`NanMeasure`) or constant (:class:`ModeMeasure`). Pass your own instance, e.g.
``NanMeasure(threshold=0.5)``, in :class:`SelectionConfig` to make them stricter.
:class:`ValidFilter` and :class:`NonDefaultValidFilter` then remove the features that failed a
measure's threshold.

.. autoclass:: AutoCarver.selectors.NanMeasure
    :members: compute_association, validate

.. autoclass:: AutoCarver.selectors.ModeMeasure
    :members: compute_association, validate

.. autoclass:: AutoCarver.selectors.ValidFilter
    :members: filter

.. autoclass:: AutoCarver.selectors.NonDefaultValidFilter
