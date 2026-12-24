.. _features:

Features
========

The `AutoCarver.features` module defines a set of features used in the AutoCarver project. This module includes classes and functions to handle different types of features, such as qualitative and quantitative features.

Features
--------

.. autoclass:: AutoCarver.features.Features
    :members: from_list, from_dataframe, qualitatives, categoricals, ordinals, nested, quantitatives, numericals, datetimes, names, versions, summary, history, load, to_json

.. note::

    Use the default constructor when you only have column names; use
    :meth:`Features.from_list` to wrap already-instantiated feature objects.


Auditing and adjusting carved bins
-----------------------------------

Carving is transparent: inspect what was decided, then override it if domain
knowledge says otherwise. Every manual edit below is applied by ``transform``
exactly like a carved bin, and per-bin statistics are kept consistent: merged
bins get exactly aggregated counts and target rates (``odds_ratio`` and ``woe`` are
pooled through their probability; a ``target_median`` cannot be pooled and shows
``NaN``; the continuous ``std`` is approximate), while bins whose content can no
longer be derived from the fit (after a move or split) show ``NaN`` until refit.

.. code-block:: python

    binary_carver.fit(train_set, train_set[target], X_dev=dev_set, y_dev=dev_set[target])

    feature = binary_carver.features("ordinal1")  # carved state lives on the carver
    print(feature.summary)       # per-bin frequencies and target rates
    print(feature.history)       # every combination tried, with viability verdicts

    # merge two bins you consider equivalent
    feature.group(["low"], "medium")

    # move a single modality into another bin, or give it its own bin
    feature.move("high", "low to medium")  # raw modality, target bin label
    feature.ungroup("high")

    x_discretized = binary_carver.transform(train_set)

Quantitative bins are intervals, so their editing verbs differ: split a bin at
a value of your choosing, or shift the boundary between two adjacent bins.

.. code-block:: python

    feature = binary_carver.features("numerical1")
    print(feature.summary)

    feature.split("(-inf, 2.50e+01]", at=10.0)       # one bin becomes two
    feature.set_boundary("(-inf, 1.00e+01]", at=15.0)  # boundary 10.0 -> 15.0

    x_discretized = binary_carver.transform(train_set)

Ordinal features enforce their declared order: a ``move``/``ungroup`` that would
leave a bin non-contiguous in the original ordering raises a ``ValueError``
(labels always render as honest ``"first to last"`` ranges).

FeaturesConfig
^^^^^^^^^^^^^^

Collection-level state propagated to every feature in a :class:`Features`. Internal
feature attributes (``nan``, ``default``, ``ordinal_encoding``, ``has_nan``,
``has_default``, ``dropna``, ``is_fitted``) are not part of the public
:class:`BaseFeature` constructor — set them via :class:`FeaturesConfig`, a typed
dictionary (``config={"default": "__OTHER__"}`` or ``FeaturesConfig(default="__OTHER__")``),
and pass it to :class:`Features` or :meth:`Features.from_list`.

.. autoclass:: AutoCarver.features.FeaturesConfig

Qualitative features
--------------------

.. autoclass:: AutoCarver.features.CategoricalFeature
    :members: is_qualitative, is_categorical, is_ordinal, has_default, group, move, ungroup, statistics, summary, history

.. autoclass:: AutoCarver.features.OrdinalFeature
    :members: is_qualitative, is_categorical, is_ordinal, has_default, group, move, ungroup, statistics, summary, history

A :class:`NestedFeature` is a qualitative feature built from nested columns of increasing
granularity, declared from the :class:`Features` constructor via the ``nested`` argument;
rare modalities are rolled up to their parent by the :ref:`NestedDiscretizer`.

.. autoclass:: AutoCarver.features.NestedFeature
    :members: is_qualitative, levels, has_default, group, move, ungroup, statistics, summary, history


Quantitative features
---------------------

A :class:`NumericalFeature` is the concrete numeric feature type. Declare them from the
:class:`Features` constructor via the ``numericals`` argument. :class:`QuantitativeFeature`
remains the abstract umbrella shared by numericals and datetimes.

.. autoclass:: AutoCarver.features.NumericalFeature
    :members: is_quantitative, has_default, split, set_boundary, statistics, summary, history

.. autoclass:: AutoCarver.features.QuantitativeFeature
    :members: is_quantitative, has_default, split, set_boundary, statistics, summary, history


Datetime features
-----------------

A :class:`DatetimeFeature` is a quantitative feature backed by a datetime column. It is
discretized as the number of seconds elapsed since a user-provided ``reference_date``
(see :meth:`DatetimeFeature.to_timedelta`), after which it behaves exactly like any other
quantitative feature (quantile bucketization, carving, ...).

``reference_date`` may be **either** a fixed date literal **or** the name of another
datetime column in ``X``. The two are disambiguated at fit time: if ``reference_date``
matches a column of the fitted ``X``, the elapsed seconds are computed row-wise against
that column; otherwise it is parsed as a fixed date. A row whose reference column value is
missing (``NaT``) yields ``NaN``.

Both sides are cast to ``resolution`` (``"s"`` by default) before subtracting. At ``"s"``,
dates far from their reference (e.g. a 1683 placeholder against a 2025 reference) don't
overflow, unlike pandas' nanosecond default, which only spans ~292 years. Set it per feature
with ``DatetimeFeature(..., resolution="ms")`` via :meth:`Features.from_list`, or for every
datetime feature with ``config={"datetime_resolution": "ms"}``. Finer units only keep
sub-second precision.

Datetimes can be declared from the :class:`Features` constructor as
``(column name, reference_date)`` pairs::

    from AutoCarver.features import Features

    features = Features(
        numericals=["age"],
        datetimes=[
            ("signup_date", "2020-01-01"),   # seconds since a fixed date
            ("churn_date", "signup_date"),   # seconds since another column
        ],
    )

Each datetime feature is versioned ``"<column name>__ref=<reference_date>"`` (e.g.
``"churn_date__ref=signup_date"``): use that version to look the feature up and to read its
carved column; the raw column is left as is. The same column can thus be listed several times
with different references, each carved independently.

They are tracked under :attr:`Features.datetimes` and are also part of
:attr:`Features.quantitatives` (so the quantitative pipeline processes them transparently).
The datetime-to-seconds conversion is performed by the :ref:`TimedeltaDiscretizer`.

.. autoclass:: AutoCarver.features.DatetimeFeature
    :members: is_quantitative, is_datetime, to_timedelta, split, set_boundary, statistics, summary, history