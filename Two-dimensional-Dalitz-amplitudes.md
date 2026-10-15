# Two-dimensional Dalitz amplitudes

### `QMIPixel`

*Defined in* `jaxpwa.dynamics.lineshape.qmi_pixel`

```python
QMIPixel(s12_edges: 'tuple[float, ...]', s13_edges: 'tuple[float, ...]', magnitudes: 'tuple[tuple[object, ...], ...]', phases: 'tuple[tuple[object, ...], ...]', interpolation: 'str' = 'none', folded: 'bool' = False, active_mask: 'tuple[tuple[bool, ...], ...] | None' = None, coordinates: 'str' = 'dalitz', mother_mass: 'float | None' = None, masses: 'tuple[float, float, float] | None' = None, pair: 'tuple[int, int] | None' = None) -> None
```

Complex amplitude field defined bin-by-bin over the Dalitz plane.

Each cell owns ``a_ij exp(i phi_ij)``. ``active_mask`` may be supplied to
mark only cells intersecting the physical Dalitz region. Inactive cells are
never intended to carry fit parameters; for linear/cubic interpolation they
act only as ghost cells filled from the nearest active value.

All geometry that depends only on the fixed binning/mask is cached once:
bin edges, centres and the nearest-active ghost-cell gather map. Floating
QMI magnitudes/phases therefore only rebuild the value field itself.

``coordinates`` selects the plane the grid lives on:

- ``"dalitz"`` (default): the axes are the invariants ``s12`` (first) and
  ``s13`` (second); ``folded=True`` evaluates at ``(min(s12, s13),
  max(s12, s13))`` and requires identical edges on both axes.
- ``"square-dalitz"``: the axes are the Laura++ Square-Dalitz coordinates
  ``m'`` (first, given in ``s12_edges``) and ``theta'`` (second, given in
  ``s13_edges``), both in ``[0, 1]``, for the ordered daughter ``pair`` and
  the channel's ``mother_mass`` and daughter ``masses`` (all three
  required). The whole unit square is physical, so no ``active_mask`` is
  needed. ``folded=True`` folds ``theta' -> min(theta', 1 - theta')``
  (:func:`~jaxpwa.kinematics.fold_thetaprime`), so the second-axis edges
  must lie within ``[0, 0.5]``. As for the Square-Dalitz histograms,
  ``pair`` must then be the identical pair itself (e.g. ``(1, 2)`` for
  ``("pi-", "pi+", "pi+")``): only for that pair does the exchange map
  ``theta'`` to ``1 - theta'``, and nothing here can check it from the
  masses alone.

The grid only parametrizes the amplitude; the likelihood and its
normalization are unchanged (the Square-Dalitz Jacobian is
parameter-independent).

**Public methods/properties:**

- `compact_prepared_data(self, data)`
  Retain only the Dalitz coordinates this field is evaluated from.
- `interpolated_magnitude_phase(self, data)`
  Return the interpolated (magnitude, phase) at each event.
- `n_active_bins(self)`
  Number of physical bins; all bins unless active_mask restricts them.
- `shape(self)`
  Grid shape as (n_s12_bins, n_s13_bins).

### `physical_bin_mask`

*Defined in* `jaxpwa.dynamics.lineshape.qmi_pixel`

```python
physical_bin_mask(s12_edges, s13_edges, *, mother_mass, masses, folded=False, samples_per_bin=129)
```

Estimate bin intersections by sampling the analytic Dalitz boundary.

Each bin is clipped to the physical s12 range before sampling. Finite
sampling can miss very narrow intersections; increase samples_per_bin
to check boundary-mask convergence.

### `PolarFormFactorSymNR`

*Defined in* `jaxpwa.dynamics.lineshape.polar_form_factor_nr`

```python
PolarFormFactorSymNR(lambda_: 'object' = 1.0, no_interference: 'bool' = False, invariants: 'tuple[str, str]' = ('s13', 's23')) -> None
```

Nonresonant polar form factor, ported from Laura++ ``LauPolarFormFactorSymNR``.

Real amplitude for a Dalitz plot with two identical particles, depending on
the two invariants ``s`` and ``t`` that pair each identical particle with
the third one (GeV^2), and on ``lambda_`` (GeV)::

    PolarFFSymNR:        1/(1 + s/lambda^2) + 1/(1 + t/lambda^2)
    PolarFFSymNRNoInter: 1/(1 + min(s, t)/lambda^2)

``no_interference=True`` selects the second form. The model follows
Nogueira et al., PRD 92, 054010 (2015), modified for symmetric Dalitz plots
as in Laura++, and, as there, carries no ``1/sqrt(2)`` or other overall
normalization. Laura++ evaluates ``s = m13^2`` and ``t = m23^2`` with the
identical particles as tracks 1 and 2, which is the default
``invariants=("s13", "s23")`` for a channel ordered like
``("K+", "K+", "K-")``; for another ordering pass the two invariants that
contain the non-identical particle. Laura++'s default ``lambda`` is 1.0
GeV, within a [0, 10] range. A floating ``lambda_`` must use
``Parameter.dynamics(..., owner=component_name)`` so prepared caches
recompute this component when it changes.

We evaluate the algebraically equivalent ``lambda^2/(lambda^2+s)``
terms to preserve finite derivatives in the zero-scale limit for
positive physical invariants. Numeric initial scales must be positive
and finite; a zero scale cannot provide a unit-normalized component.

Attach it through ``DalitzAmplitude``: it is a function of two Dalitz
invariants, not a one-dimensional lineshape, and the sum of both terms
already includes the identical-particle symmetrization.

**Public methods/properties:**

- `compact_prepared_data(self, data)`
  Retain only the two invariants this amplitude is evaluated from.

---

Docs: `docs/lineshapes.md` ("QMIPixel Dalitz amplitude", "Polar form-factor nonresonant amplitude").
