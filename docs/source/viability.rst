.. _Viability:


Viability testing
=================

The :ref:`combination search <Combinations>` ranks every candidate grouping by
its association with the target, but the highest-scoring grouping is not
necessarily the one that is *kept*. Before a combination is selected it must
pass the **viability filter** — a set of statistical guardrails that reject
groupings which are over-fit, degenerate, or driven by sampling noise. The
:ref:`top-K DP search <DPTopK>` walks candidates in metric-descending order and
the **first** one that is viable on both the train and dev samples wins.

Features showing no association with the target are dropped before this search, by the
:ref:`signal test <SignalTest>`.

The filter bundles three independent tests:

* :ref:`Minimum-frequency <MinFreqViability>` — every grouped modality is
  frequent enough (Wilson score interval).
* :ref:`Distinct target rates <DistinctRatesViability>` — consecutive modalities
  carry different target rates.
* :ref:`Train/dev rank preservation <RankViability>` — the modality ordering by
  target rate is stable between train and dev (robustness veto).

**Decision rule.** The min-frequency and distinct-rate tests run on **both**
samples; rank preservation runs on **dev** only (it compares dev against train).
A combination is viable iff it passes on train **and** — when a dev sample was
provided — passes on dev **and** — when ``cv`` folds were requested — passes on
every fold:

.. math::

    \text{viable} \;=\;
    \text{viable}_{\text{train}}
    \;\wedge\;
    \big(\text{viable}_{\text{dev}} \;\vee\; \text{no dev sample}\big)
    \;\wedge\;
    \bigwedge_{i=1}^{n} \text{viable}_{\text{fold}_i}.

.. seealso::
   The same filter can be re-run **after** fitting, against a production sample,
   alongside PSI and drift tests — see :ref:`Stability`.

When **no** candidate survives the filter the feature is dropped — see
:ref:`DroppedFeatures`. Each failing test contributes a human-readable reason
(*"Non-representative modality for min_freq=…"*, *"Non-distinct target rates per
consecutive modalities"*, *"Inversion of target rates per modality"*) that
surfaces in :attr:`~AutoCarver.BinaryCarver.history` and ``dropped_reason``.

.. autofunction:: AutoCarver.combinations.utils.testing.test_viability

.. autofunction:: AutoCarver.combinations.utils.testing.is_viable


.. _SignalTest:

Signal test (before the search)
-------------------------------

The vetoes above judge one grouping at a time. On a feature with no link to the
target, the search walks up to thousands of candidates, and one of them ends up
passing every veto by luck. Carvers therefore first ask a single question per
feature: **does it carry any signal at all?** Features that fail are dropped
without a search.

**On train**, the best grouping of a noise feature always looks associated with the
target, because it is the best of many. The test accounts for it by shuffling the
target 499 times and redoing the whole search each time: the p-value is the share of
shuffles whose best grouping does at least as well as the real one. Groupings are
compared on the bias-corrected scale of :ref:`Tschuprow's T <DPChi2>`, using
Pearson's :math:`\chi^2` (binary and multiclass targets) or Kruskal-Wallis' H (ordinal
and continuous ones). Modalities of categorical features are sorted by target rate
before the search, so they are sorted again on every shuffle.

**On dev**, one directional question is enough: do observations falling in groups
with a high target rate on train also have a high target on dev?

Both answers are combined as z-scores weighted by sample size (weighted Stouffer
method), so a weak signal seen on both samples is kept where either sample alone
would be inconclusive:

.. math::

    z = \frac{\sqrt{n_{\text{train}}}\, z_{\text{train}} + \sqrt{n_{\text{dev}}}\, z_{\text{dev}}}
             {\sqrt{n_{\text{train}} + n_{\text{dev}}}}

Without a dev sample, the train test is used alone. ``cv`` folds are not used: they
are made of the same rows as train.

**Tuning.** Set via ``config={"signal_alpha": ...}`` (default ``0.05``, i.e. about 5%
of noise features pass this test). On small samples, weak but real signals can be dropped:
raise it (e.g. ``0.2``) to keep more of them, at the cost of more noise. ``None``
skips the test.

The approach follows conditional inference trees (Hothorn, Hornik and Zeileis,
"Unbiased Recursive Partitioning: A Conditional Inference Framework", 2006), which also
test a feature before searching its splits, and the literature on maximally selected
statistics (Hothorn and Zeileis, "Generalized Maximally Selected Statistics", 2008).

.. autofunction:: AutoCarver.combinations.utils.significance.signal_p_value


.. _CVViability:

Cross-validation folds
-----------------------

The ``cv`` argument of :meth:`~AutoCarver.BinaryCarver.fit`
adds extra held-out views on top of (or instead of) ``X_dev``. Each fold is a
disjoint held-out partition of **train**, resolved via
:func:`sklearn.model_selection.check_cv` exactly like sklearn's own
CV-consuming estimators: an ``int`` becomes a k-fold split (stratified
automatically for classification targets), a scikit-learn cross-validator
instance or splitter generator is used as-is, and an iterable of
``(train_idx, test_idx)`` pairs is wrapped as-is.

**Ranks stay anchored to train, folds only veto.** The combination search
always ranks candidates by association measured on the full train sample;
dev and folds are consulted afterward, purely to confirm or reject the
current best-ranked candidate — they never reorder candidates.

**Failures surface in history.** A fold that rejects a combination is recorded
in :attr:`~AutoCarver.BinaryCarver.history` with a ``[fold i/n] <reason>`` prefix, distinguishing
it from a plain train/dev failure.

**How many folds.** Each fold is a *fraction* of train, and ``min_freq``
applies per fold — more folds means smaller per-fold samples, which means more
modalities fail the min-frequency test and more features get dropped. 3–5
folds is a good range; higher counts trade robustness confidence for feature
retention.

**Index pairs are positional.** An explicit iterable of ``(train_idx,
test_idx)`` pairs is consumed through ``.iloc``, not ``.loc`` — indices must be
**positional** integer offsets into ``X``, not DataFrame labels.


.. _MinFreqViability:

Minimum-frequency test (Wilson score interval)
----------------------------------------------

A candidate combination is *viable* on a sample only if every grouped modality is
sufficiently frequent. Comparing :math:`\hat p = \text{count} / n_{obs}` directly
against ``min_freq`` is noisy on small modalities — a modality with
:math:`\hat p = 4\%` out of :math:`n_{obs}=100` would be rejected against
``min_freq=5%``, even though its 95% confidence interval comfortably straddles
5%. **AutoCarver** instead tests the one-sided question *"is this modality's
true proportion significantly below* ``min_freq`` *?"* at level :math:`\alpha`,
using a Wilson score interval — the small-sample-stable proportion interval
recommended over Wald in Brown, Cai & DasGupta (2001).

**Decision rule.** Modality :math:`m` is declared under-represented iff the
**upper bound** of the two-sided Wilson interval for :math:`\hat p_m` is
strictly below ``min_freq``:

.. math::

    \text{UB}(\hat p, n, \alpha) =
    \frac{\hat p + z^2/(2n)}{1 + z^2/n}
    + \frac{z}{1 + z^2/n}\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}

with :math:`z = \Phi^{-1}(1 - \alpha/2)` (two-sided z-score; :math:`\alpha=0.05`
gives :math:`z \approx 1.96`). Reject iff
:math:`\text{UB}(\hat p_m, n_{obs}, \alpha) < \text{min_freq}`.

**Properties.**

* **Asymptotic equivalence:** as :math:`n_{obs} \to \infty`,
  :math:`\text{UB} \to \hat p`, so the test converges to the legacy strict
  threshold :math:`\hat p < \text{min_freq}`.
* **Small-sample conservativity:** a modality with very few observations cannot
  be rejected (the CI is too wide to fall below ``min_freq``), preventing
  premature merges driven by sampling noise.
* :math:`n_{obs} = 0` returns :math:`\text{UB} = 1.0`, so empty groups are never
  rejected by this test (other checks catch them).

**Where the test fires.**

* Inside each :ref:`Discretizer <Discretizer>` to gate raw modalities **before**
  the combination search. Carvers discretize at ``min_freq / 2`` so this gate
  runs at the halved threshold, giving the combination evaluator a finer
  granularity to recombine.
* Inside :class:`CombinationEvaluator` viability checks on both **train** and
  **dev** samples for every candidate combination during the search.

**Tuning.** Set via ``config={"min_freq_alpha": ...}`` (see :ref:`ProcessingConfig`; default
``0.05``). Smaller :math:`\alpha` → wider CI → fewer rejections → less merging;
larger :math:`\alpha` → tighter CI → more rejections → more aggressive merging.
:math:`\alpha = 1` recovers the legacy strict-threshold behaviour
(:math:`\text{UB}` collapses to :math:`\hat p`).

.. autofunction:: AutoCarver.stats.frequency_ci.wilson_upper_bound

.. autofunction:: AutoCarver.stats.frequency_ci.is_significantly_below


.. _DistinctRatesViability:

Distinct-target-rate test
--------------------------

Modalities are searched as **consecutive** groupings of an ordered feature (by
ordinal rank, target rate, or numeric quantile — see :ref:`DPTopK`). Two
*adjacent* groups that end up with the same target rate are statistically
indistinguishable: the split between them carries no information and the two
groups should have been merged into one. A combination is rejected as soon as
**any** consecutive pair shares its target rate:

.. math::

    \text{distinct} \;=\;
    \neg \, \exists\, m \,:\, \tau_m \approx \tau_{m-1},

where :math:`\tau_m` is the target rate of modality :math:`m` and
:math:`\approx` is a floating-point closeness check (``numpy.isclose``). Keeping
the test on **consecutive** modalities (rather than all pairs) matches the
ordered nature of the search: non-adjacent groups are allowed to coincide, only
neighbours that would collapse are forbidden. Failing this test favours the
coarser, more parsimonious combination the search will reach next.


.. _RankViability:

Train/dev rank-preservation test (robustness veto)
--------------------------------------------------

When a dev sample is provided, a viable combination must be **robust**: the
modalities, ranked by their target rate, must keep the *same order* on train and
on dev. A combination whose target-rate ordering flips between the two samples is
over-fit to train and is vetoed:

.. math::

    \text{rank ok} \;=\;
    \big[\, \operatorname{argsort}_m \tau^{\text{train}}_m
          \;=\; \operatorname{argsort}_m \tau^{\text{dev}}_m \,\big].

Both target-rate series are aligned on the same modality index before sorting by
value, so the comparison is purely about *order*, not about the rates' absolute
magnitudes. This is the test that most often drives a feature into
:ref:`dropped_features <DroppedFeatures>`: when every train-viable combination
inverts on dev, it usually signals that **X_dev is too small or not
representative of X** for that feature. The three levers are enlarging the dev
sample, relaxing ``max_n_mod``, or dropping the feature.
