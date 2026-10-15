# Plotting

### `plot_dalitz`

*Defined in* `jaxpwa.plotting`

```python
plot_dalitz(sample, *, x: 'str' = 's13', y: 'str' = 's23', weights=None, bins: 'int' = 100, range: 'tuple[float, float] | None' = None, margin: 'float' = 0.0, ax=None, title: 'str | None' = None, x_label: 'str | None' = None, y_label: 'str | None' = None, unit: 'str | None' = 'GeV$^2$', colorbar: 'bool' = True, log_scale: 'bool' = False, folded: 'bool' = False)
```

Plot a standard two-dimensional Dalitz histogram in one call.

``range``, when given, is a single ``(low, high)`` applied to both axes
(matplotlib's ``hist2d`` otherwise autoscales each axis independently to
its own data min/max, which is only appropriate for ``folded=False``: for
``folded=True`` a shared range is required, see below). ``margin`` -- a
fraction of the auto-computed span, 0 by default -- pads that same
exact-data-extent range on both ends instead of starting/ending exactly
at the min/max value (matplotlib's ``hist2d`` sets the axis view limits
to the tight data extent, unlike most other plots' default 5% autoscale
margin); it has no effect when ``range`` is given explicitly. ``x_label``/
``y_label`` override the default axis text (which otherwise always
overwrite whatever the caller may have set on a supplied ``ax``); either
way, ``unit`` -- ``"GeV$^2$"`` by default, matching the invariant-mass-
squared convention used everywhere else -- is still appended in brackets
unless explicitly set to ``None``. The colorbar is labelled with the
(uniform) bin area, e.g. ``Candidates / 0.05 GeV^4`` -- the
two-dimensional analogue of ``plot_binned_data``'s
``Candidates / <width> <unit>`` y-axis label.

Set ``log_scale=True`` to display the bin contents with logarithmic color
normalization. Set ``folded=True`` when ``x`` and ``y`` are two
exchange-symmetric invariants (two identical daughters sharing the third,
bachelor particle) to plot only the physically distinct half
``x <= y``, folding each point via ``min``/``max`` first.

### `plot_square_dalitz`

*Defined in* `jaxpwa.plotting`

```python
plot_square_dalitz(sample, *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1), weights=None, bins: 'int' = 70, ax=None, title: 'str | None' = None, colorbar: 'bool' = True, log_scale: 'bool' = False, folded: 'bool' = False)
```

Plot a Square-Dalitz histogram from ordinary invariant coordinates.

Set ``log_scale=True`` to display the bin contents with logarithmic color
normalization. Set ``folded=True`` when ``pair`` is built from two
identical daughters to fold ``theta'`` onto ``[0, 0.5]``
(:func:`~jaxpwa.kinematics.fold_thetaprime`), plotting only the
physically distinct half.

### `plot_binned_data`

*Defined in* `jaxpwa.plotting`

```python
plot_binned_data(values, *, bins=60, range: 'tuple[float, float] | None' = None, weights=None, ax=None, label: 'str' = 'data', markersize: 'float' = 4.5, unit: 'str | None' = None, log_scale: 'bool' = False)
```

Plot one-dimensional data as black circular points with error bars.

When ``unit`` is supplied, the y-axis label includes the uniform bin width,
for example ``Candidates / 0.25 GeV^2``. ``log_scale=True`` enables a
logarithmic y axis.

### `binned_data`

*Defined in* `jaxpwa.plotting`

```python
binned_data(values, *, bins=60, range: 'tuple[float, float] | None' = None, weights=None)
```

Return bin centers, counts, statistical uncertainties and bin edges.

Unweighted data use the usual ``sqrt(N)`` Poisson approximation. Weighted
data use ``sqrt(sum w^2)`` in each bin.

### `plot_pulls`

*Defined in* `jaxpwa.plotting`

```python
plot_pulls(result, *, ax=None)
```

Plot per-bin pulls from a ``BinnedChi2Result``.

``result`` is the return value of
:func:`~jaxpwa.goodness_of_fit.chi2_from_histograms` or of a
session's ``goodness_of_fit_projection``/``goodness_of_fit_chi2``.

Dispatches on ``result.pulls.ndim``: a 1D result draws a bar/stem plot of
``(observed-expected)/sqrt(expected)`` against bin center with a shaded
+-2 reference band; a 2D result draws a diverging ``pcolormesh`` centered
at 0 over ``result.edges``. Bins dropped by
:func:`~jaxpwa.goodness_of_fit.chi2_from_histograms` (zero
expected count) show as ``nan`` and are left blank.

### `plot_contour`

*Defined in* `jaxpwa.plotting`

```python
plot_contour(result, x: 'str', y: 'str', *, cl=(0.68, 0.95), size: 'int' = 100, ax=None)
```

Plot Minos profile-likelihood confidence-region contour(s) in (x, y).

``result`` is a fitted ``iminuit.Minuit`` instance -- the direct return
value of ``Minimizer.fit()`` (and of ``FitSession``/``CPFitSession``/
``TimeDependentFitSession.fit()`` with the default ``update_model=False``).
``x``/``y`` are the two ``Parameter`` names to scan, e.g. ``"mix.x"``,
``"mix.y"``. Not specific to any session: any object with a fitted
Minuit's ``.mncontour``/``.values`` interface works.

Each level in ``cl`` is drawn as one closed curve from
``Minuit.mncontour(x, y, cl=level, size=size)``, which profiles out every
*other* free parameter at each scan point (re-minimizing over them) --
this is the Wilks'-theorem profile-likelihood region, not the cheaper
Gaussian/covariance-ellipse approximation. Interpretation of ``cl``
follows ``mncontour`` itself: ``0 < cl < 1`` is a probability (e.g. 0.68,
0.95, matching the two levels a published (x, y) mixing-parameter
confidence plot typically shows); ``cl >= 1`` is a number of standard
deviations of a normal distribution. The fitted point is marked with a
star. This is one full re-minimization per scan point per level (see
``Minuit.mncontour``'s own docs) -- reduce ``size`` for a faster, coarser
contour, e.g. while iterating on a plot's appearance.

1D projections of a 2D confidence region are larger than 1D Minos
intervals at the same confidence level (also documented on
``mncontour``); this is expected, not a bug in either.

---

Docs: `docs/user_friendly_api.md` ("Automatic projections", "Plot helpers"), `docs/goodness_of_fit.md`.
