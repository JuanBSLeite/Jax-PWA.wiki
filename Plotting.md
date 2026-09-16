# Plotting

### `plot_dalitz`

*Defined in* `dalitzplotfitter.plotting`

```python
plot_dalitz(sample, *, x: 'str' = 's13', y: 'str' = 's23', weights=None, bins: 'int' = 70, ax=None, title: 'str | None' = None, colorbar: 'bool' = True, log_scale: 'bool' = False, folded: 'bool' = False)
```

Plot a standard two-dimensional Dalitz histogram in one call.

Set ``log_scale=True`` to display the bin contents with logarithmic color
normalization. Set ``folded=True`` when ``x`` and ``y`` are two
exchange-symmetric invariants (two identical daughters sharing the third,
bachelor particle) to plot only the physically distinct half
``x <= y``, folding each point via ``min``/``max`` first.

### `plot_square_dalitz`

*Defined in* `dalitzplotfitter.plotting`

```python
plot_square_dalitz(sample, *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1), weights=None, bins: 'int' = 70, ax=None, title: 'str | None' = None, colorbar: 'bool' = True, log_scale: 'bool' = False, folded: 'bool' = False)
```

Plot a Square-Dalitz histogram from ordinary invariant coordinates.

Set ``log_scale=True`` to display the bin contents with logarithmic color
normalization. Set ``folded=True`` when ``pair`` is built from two
identical daughters to fold ``theta'`` onto ``[0, 0.5]``
(:func:`~dalitzplotfitter.kinematics.fold_thetaprime`), plotting only the
physically distinct half.

### `plot_binned_data`

*Defined in* `dalitzplotfitter.plotting`

```python
plot_binned_data(values, *, bins=60, range: 'tuple[float, float] | None' = None, weights=None, ax=None, label: 'str' = 'data', markersize: 'float' = 4.5, unit: 'str | None' = None, log_scale: 'bool' = False)
```

Plot one-dimensional data as black circular points with error bars.

When ``unit`` is supplied, the y-axis label includes the uniform bin width,
for example ``Candidates / 0.25 GeV^2``. ``log_scale=True`` enables a
logarithmic y axis.

### `binned_data`

*Defined in* `dalitzplotfitter.plotting`

```python
binned_data(values, *, bins=60, range: 'tuple[float, float] | None' = None, weights=None)
```

Return bin centers, counts, statistical uncertainties and bin edges.

Unweighted data use the usual ``sqrt(N)`` Poisson approximation. Weighted
data use ``sqrt(sum w^2)`` in each bin.

### `plot_pulls`

*Defined in* `dalitzplotfitter.plotting`

```python
plot_pulls(result, *, ax=None)
```

Plot per-bin pulls from a ``BinnedChi2Result``.

``result`` is the return value of
:func:`~dalitzplotfitter.goodness_of_fit.chi2_from_histograms` or of a
session's ``goodness_of_fit_projection``/``goodness_of_fit_chi2``.

Dispatches on ``result.pulls.ndim``: a 1D result draws a bar/stem plot of
``(observed-expected)/sqrt(expected)`` against bin center with a shaded
+-2 reference band; a 2D result draws a diverging ``pcolormesh`` centered
at 0 over ``result.edges``. Bins dropped by
:func:`~dalitzplotfitter.goodness_of_fit.chi2_from_histograms` (zero
expected count) show as ``nan`` and are left blank.

---

Docs: `docs/user_friendly_api.md` ("Automatic projections", "Plot helpers"), `docs/goodness_of_fit.md`.
