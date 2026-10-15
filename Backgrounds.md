# Backgrounds

### `BackgroundCategory`

*Defined in* `jaxpwa.background.categories`

```python
BackgroundCategory(name: 'str', values: 'Array', normalization: 'Array | float', fraction: 'object | None' = None, yield_: 'object | None' = None) -> None
```

One normalized background category for a single data sample.

**Public methods/properties:**

- `density(self) -> 'Array'`
  Normalized per-event density ``values / normalization``.

### `TimeDependentBackgroundSpec`

*Defined in* `jaxpwa.time_dependent_workflow`

```python
TimeDependentBackgroundSpec(name: 'str', shape: 'object', time_pdf: 'object', fraction: 'object' = None, yield_: 'object' = None, normalization_sample: 'PhaseSpaceSample | None' = None, apply_veto: 'bool' = True, tag_fraction: 'object' = None, parameters: 'tuple[Parameter, ...]' = ()) -> None
```

Factorized observed background: Dalitz shape times normalized time PDF.

``shape(data)`` is fixed and normalized automatically over the model's
physical phase space, separately for each tag; it may inspect ``tag``.
``time_pdf(data, parameters)`` must integrate to one over the session's
selected observed-time range for each tag/sigma_t. Data contains ``t``,
``tag`` and ``sigma_t`` if supplied. This PDF includes its own acceptance
and resolution; the signal response/efficiency is never applied to it.
Declare any time-shape parameters in ``parameters`` (or on the callable).
Use TimeDependentBackgroundCategory for a correlated Dalitz-time PDF.

### `TimeDependentBackgroundCategory`

*Defined in* `jaxpwa.likelihood.time_dependent_mixture`

```python
TimeDependentBackgroundCategory(name: str, density: object, fraction: object = None, yield_: object = None, tag_fraction: object = None, dalitz_density: object = None, time_density: object = None, parameters: tuple = ()) -> None
```

Prepared joint Dalitz-time background, conditional on tag and sigma_t.

``density(parameters)`` returns one normalized density per fitted event.
Arrays are also accepted for fixed, precomputed densities. The caller
supplies the normalization, acceptance, veto and time response. For
projections, optional ``dalitz_density(data, parameters)`` and
``time_density(data, parameters)`` return normalized marginal densities;
data contains ``tag`` and optionally ``sigma_t`` plus invariants or ``t``.

Fraction/yield semantics match MultiBackgroundNLL. In extended mode,
``tag_fraction`` is P(tag=+1) within this category; None uses the signal's
tag fraction at the low level. The session instead fills None from the
observed tag fraction. Declare parameters of callable PDFs in
``parameters`` so the session can collect them automatically.

### `BackgroundSpec`

*Defined in* `jaxpwa.workflow`

```python
BackgroundSpec(name: 'str', shape: 'object', fraction: 'object | None' = None, yield_: 'object | None' = None, normalization_sample: 'PhaseSpaceSample | None' = None, apply_veto: 'bool' = True) -> None
```

Background shape that is normalized automatically on the fit measure.

### `CPBackgroundCategory`

*Defined in* `jaxpwa.background.categories`

```python
CPBackgroundCategory(name: 'str', plus_values: 'Array', minus_values: 'Array', plus_normalization: 'Array | float', minus_normalization: 'Array | float', fraction: 'object | None' = None, yield_: 'object | None' = None) -> None
```

One background category in the joint ``(Dalitz, charge)`` space.

**Public methods/properties:**

- `minus_density(self) -> 'Array'`
  B- density, normalized jointly against both charges.
- `minus_probability(self) -> 'Array'`
  Fraction of the joint normalization coming from B-.
- `normalization(self) -> 'Array'`
  Combined normalization across both charges.
- `plus_density(self) -> 'Array'`
  B+ density, normalized jointly against both charges.
- `plus_probability(self) -> 'Array'`
  Fraction of the joint normalization coming from B+.

### `CPBackgroundSpec`

*Defined in* `jaxpwa.cp_workflow`

```python
CPBackgroundSpec(name: 'str', plus_shape: 'object', minus_shape: 'object | None' = None, fraction: 'object | None' = None, yield_: 'object | None' = None, plus_normalization_sample: 'PhaseSpaceSample | None' = None, minus_normalization_sample: 'PhaseSpaceSample | None' = None, apply_veto: 'bool' = True) -> None
```

**Public methods/properties:**

- `resolved_minus_shape(self)`
  The B- background shape, falling back to plus_shape when unset.

### `ToyBackground`

*Defined in* `jaxpwa.toy_accept`

```python
ToyBackground(name: 'str', shape: 'object', fraction: 'float | None' = None, apply_veto: 'bool' = True) -> None
```

One background component for high-level toy generation.

### `CPToyBackground`

*Defined in* `jaxpwa.toy_accept`

```python
CPToyBackground(name: 'str', plus_shape: 'object', minus_shape: 'object | None' = None, fraction: 'float | None' = None, apply_veto: 'bool' = True) -> None
```

One charge-aware background component for CP toy generation.

**Public methods/properties:**

- `resolved_minus_shape(self)`
  Effective B- shape: ``minus_shape`` if set, else ``plus_shape``.

---

Docs: `docs/backgrounds_and_vetoes.md`, `docs/user_friendly_api.md`, `docs/toy_generation.md`.
