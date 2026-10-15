# Efficiency/background maps from ROOT histograms

### `SquareDalitzHistogramEfficiency`

*Defined in* `jaxpwa.square_histograms`

```python
SquareDalitzHistogramEfficiency(mprime_edges: 'Array', thetaprime_edges: 'Array', values: 'Array', mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1), folded: 'bool' = False, interpolation: 'str' = 'none', divide_jacobian: 'bool' = False, clip: 'bool' = False) -> None
```

Piecewise-constant efficiency map in ``(m', theta')``.

``interpolation='linear'`` reproduces Laura++'s bilinear interpolation
between bin centres; ``'none'`` keeps the piecewise-constant lookup.
``folded=True`` folds ``theta'`` onto ``[0, 0.5]`` (via
:func:`~jaxpwa.kinematics.fold_thetaprime`) before the bin
lookup. ``values`` and ``thetaprime_edges`` must then describe only that
half; this is the usual way to build an efficiency map from a limited MC
sample when the physics is symmetric under exchanging an identical pair,
doubling the effective statistics per bin.

``pair`` **must be that identical pair itself**, e.g. ``pair=(1, 2)`` for
``DecayChannel("D+", ("pi-", "pi+", "pi+"))`` (indices 0, 1, 2) where the
two ``pi+`` are identical: only then does exchanging ``pair`` leave ``m'``
fixed and map ``theta' -> 1 - theta'``, the symmetry ``folded=True``
exploits. Nothing here can check this from ``masses`` alone — two
distinct particles sharing a mass (e.g. ``pi+``/``pi-``) are not
identical for this purpose, and picking the wrong ``pair`` (e.g. the
bachelor-plus-one-identical-daughter pair) folds by a symmetry the data
don't actually have, silently.

### `SquareDalitzHistogramBackground`

*Defined in* `jaxpwa.square_histograms`

```python
SquareDalitzHistogramBackground(mprime_edges: 'Array', thetaprime_edges: 'Array', values: 'Array', mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1), folded: 'bool' = False, interpolation: 'str' = 'none', divide_jacobian: 'bool' = False) -> None
```

Piecewise-constant background shape in ``(m', theta')``.

``interpolation='linear'`` reproduces Laura++'s bilinear interpolation
between bin centres; ``'none'`` keeps the piecewise-constant lookup.
``divide_jacobian=True`` converts the Square-Dalitz density to a density
in ordinary Dalitz coordinates for the fit PDF. With this option, both
toy methods sample directly in Square-Dalitz coordinates using
:meth:`generation_value`, which never divides by the Jacobian. The
accept-reject path follows Laura++'s ``LauBkgndDPModel::generate`` measure.
With ``divide_jacobian=False``, toy methods interpret the callable value
as a density per ordinary Dalitz area, just like the fit.

``folded=True`` folds ``theta'`` onto ``[0, 0.5]`` before the bin lookup;
see :class:`SquareDalitzHistogramEfficiency`.

### `square_dalitz_efficiency_from_root`

*Defined in* `jaxpwa.io.root`

```python
square_dalitz_efficiency_from_root(file_path: 'PathLike', histogram: 'str', *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1), folded: 'bool' = False, interpolation: 'str' = 'none') -> 'SquareDalitzHistogramEfficiency'
```

Construct an efficiency map from a ROOT TH2 whose axes are ``(m', theta')``.

### `square_dalitz_background_from_root`

*Defined in* `jaxpwa.io.root`

```python
square_dalitz_background_from_root(file_path: 'PathLike', histogram: 'str', *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1), folded: 'bool' = False, interpolation: 'str' = 'none', divide_jacobian: 'bool' = False) -> 'SquareDalitzHistogramBackground'
```

Construct a background map from a ROOT TH2 whose axes are ``(m', theta')``.

### `histogram_efficiency_from_root`

*Defined in* `jaxpwa.io.root`

```python
histogram_efficiency_from_root(file_path: 'PathLike', histogram: 'str', *, x_variable: 'str' = 's12', y_variable: 'str' = 's13', folded: 'bool' = False, interpolation: 'str' = 'none') -> 'HistogramEfficiency'
```

Build a ``HistogramEfficiency`` map from a ROOT TH2 in ordinary Dalitz coordinates.

``x_variable``/``y_variable`` name the Dalitz invariants the TH2 axes
represent (e.g. ``"s12"``/``"s13"``); ``folded``/``interpolation`` are
forwarded to ``HistogramEfficiency`` unchanged.

### `histogram_background_from_root`

*Defined in* `jaxpwa.io.root`

```python
histogram_background_from_root(file_path: 'PathLike', histogram: 'str', *, x_variable: 'str' = 's12', y_variable: 'str' = 's13', folded: 'bool' = False, interpolation: 'str' = 'none') -> 'HistogramBackground'
```

Build a ``HistogramBackground`` map from a ROOT TH2 in ordinary Dalitz coordinates.

``x_variable``/``y_variable`` name the Dalitz invariants the TH2 axes
represent (e.g. ``"s12"``/``"s13"``); ``folded``/``interpolation`` are
forwarded to ``HistogramBackground`` unchanged.

### `read_root_histogram2d`

*Defined in* `jaxpwa.io.root`

```python
read_root_histogram2d(file_path: 'PathLike', histogram: 'str') -> 'tuple[Array, Array, Array]'
```

Read a ROOT TH2 into ``(values, x_edges, y_edges)`` JAX arrays via uproot.

``values`` has shape ``(len(x_edges) - 1, len(y_edges) - 1)`` with
overflow/underflow bins excluded. Raises ``TypeError`` if ``histogram``
does not resolve to a two-dimensional histogram.

---

Docs: `docs/root_io.md`. Notebooks: `notebooks/tests/b2kpipi_square_dalitz_eff_background.ipynb`, `notebooks/tutorials/tutorial_36_histogram_maps_from_root.ipynb`.
