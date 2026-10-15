# Goodness of fit

### `BinnedChi2Result`

*Defined in* `jaxpwa.goodness_of_fit`

```python
BinnedChi2Result(chi2: 'float', n_bins: 'int', n_free_parameters: 'int', dof_min: 'int', dof_max: 'int', p_value_min: 'float', p_value_max: 'float', observed: 'np.ndarray', expected: 'np.ndarray', pulls: 'np.ndarray', edges: 'tuple[np.ndarray, ...]') -> None
```

Binned Pearson chi2 goodness-of-fit result.

When the model's free parameters were obtained from an *unbinned*
maximum-likelihood fit (always the case for a
:class:`~jaxpwa.workflow.FitSession` fit) rather than by
minimizing this chi2 itself, the exact number of degrees of freedom is not
known. Williams (Sec. 3.1) shows only the bound
``chi2(dof=n_bins-n_free_parameters-1) <= chi2 <= chi2(dof=n_bins-1)``
holds, so this result reports both bounding degrees of freedom and their
corresponding p-values rather than a single (potentially wrong) dof/p-value
pair. ``p_value_min`` (the smaller p-value, from ``dof_min``) and
``p_value_max`` (from ``dof_max``) bracket the true p-value: if even
``p_value_max`` is small the fit can be safely rejected, and if even
``p_value_min`` is large it can be safely retained.

### `chi2_from_histograms`

*Defined in* `jaxpwa.goodness_of_fit`

```python
chi2_from_histograms(observed, expected, *, n_free_parameters: 'int' = 0, edges: 'tuple[np.ndarray, ...] | None' = None, observed_variance=None) -> 'BinnedChi2Result'
```

Binned Pearson chi2 test between observed and expected bin counts.

``observed``/``expected`` may be 1D or 2D (any shape, as long as they
match); ``edges`` should be the corresponding ``np.histogram``/
``np.histogram2d`` bin edges for downstream plotting and is stored as-is.

Bins with ``expected <= 0`` cannot contribute a finite Pearson term and
are dropped from the chi2 sum and from ``n_bins`` (their ``pulls`` entry
is ``nan``); a model that predicts zero density anywhere real data is
observed is separately a sign of a badly-chosen model or binning, not
something this function can average over.

``observed_variance`` (same shape) replaces the Poisson variance
``expected`` in each bin's denominator. For an event-weighted histogram
(sWeights/COW) pass the per-bin sum of squared weights: ``observed`` is
then the per-bin sum of weights and the statistic is
``sum (observed - expected)^2 / sum(w^2)``. That variance is an estimate
from the bin's own events, so the chi2 distribution of the statistic is
asymptotic and needs well-populated bins; bins with a non-positive
variance are dropped like bins with ``expected <= 0``.

### `PointToPointResult`

*Defined in* `jaxpwa.goodness_of_fit`

```python
PointToPointResult(statistic: 'float', p_value: 'float', n_permutations: 'int', sigma_bar: 'float', n_data: 'int', n_reference: 'int') -> None
```

Point-to-point dissimilarity (PPD) goodness-of-fit result.

``p_value`` is estimated by the permutation test of Williams Appendix C
and is therefore itself a Monte Carlo estimate: ``p_value == 0.0`` only
means no permutation reached ``statistic`` among ``n_permutations``
trials, not that the true p-value is exactly zero. Increase
``n_permutations`` for a tighter estimate near small p-values.

### `point_to_point_dissimilarity`

*Defined in* `jaxpwa.goodness_of_fit`

```python
point_to_point_dissimilarity(data_xy, reference_xy, data_density, reference_density, *, sigma_bar: 'float' = 0.01, phase_space_area: 'float', n_permutations: 'int' = 200, seed: 'int' = 0, max_total_events: 'int' = 5000) -> 'PointToPointResult'
```

Unbinned point-to-point dissimilarity test (Williams Eqs. 3.12-3.13).

``data_xy``/``reference_xy`` are ``(n_data, 2)``/``(n_reference, 2)``
coordinate arrays; ``reference_xy`` should be a large (``n_reference >>
n_data``) sample drawn from the fitted density ``f0``, and
``data_density``/``reference_density`` must be ``f0`` evaluated at the
corresponding points (any consistent overall normalization of ``f0`` is
fine: it is absorbed into the tunable nuisance parameter ``sigma_bar``,
exactly as Williams intends -- see ``docs/goodness_of_fit.md``).

The test statistic is

.. code-block:: text

    T = (1/n_d^2) * sum_{i<j in data} psi(x_i, x_j)
        - (1/(n_d*n_mc)) * sum_{i in data, j in reference} psi(x_i, x_j)

    psi(x_i, x_j) = exp(-|x_i-x_j|^2 / (2*sigma(x_i)*sigma(x_j)))
    sigma(x) = sigma_bar / (f0(x) * phase_space_area)

Larger ``T`` means worse agreement between data and ``f0``. Because
``T``'s null distribution is not known analytically, its p-value is
estimated with the permutation test of Williams Appendix C: the pooled
data+reference sample is repeatedly relabeled into a random size-``n_data``
"data" subset, and the p-value is the fraction of those relabelings whose
recomputed statistic is at least as large as the observed one.

Since ``sigma(x_i)`` depends only on position (through ``f0``), not on
the data/reference label, the full pairwise kernel matrix is built once
and every permutation reduces to one matrix-vector product against it --
this is the JAX-idiomatic reformulation of the permutation test, not a
change to the statistic itself.

This is ``O(n^2)`` in memory and compute, where
``n = n_data + n_reference`` -- the default ``max_total_events=5_000``
already means multiple dense ``n x n`` float64 arrays of order 200 MB
each, so raising it is a real memory commitment, not a formality. It
raises a clear error rather than attempting a huge dense array; lower
``mc_size``/subsample ``data`` if this is hit -- see
``docs/goodness_of_fit.md``.

### `kdtree_local_residuals`

*Defined in* `jaxpwa.goodness_of_fit`

```python
kdtree_local_residuals(observed_points, expected_points, expected_weights=None, *, k=50)
```

Compute adaptive k-neighbour residuals for DP diagnostics.

For every observed point, a radius is chosen from its ``k``th nearest
expected point. The observed and weighted expected populations inside
that ball are compared with a Pearson pull. Works in any coordinate pair,
including ``(s13,s23)`` and ``(m',theta')``.
