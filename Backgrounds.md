# Backgrounds

### `BackgroundCategory`

*Defined in* `dalitzplotfitter.background.categories`

```python
BackgroundCategory(name: 'str', values: 'Array', normalization: 'Array | float', fraction: 'object | None' = None, yield_: 'object | None' = None) -> None
```

One normalized background category for a single data sample.

**Public methods/properties:**

- `density(self) -> 'Array'`
  Normalized per-event density ``values / normalization``.

### `BackgroundSpec`

*Defined in* `dalitzplotfitter.workflow`

```python
BackgroundSpec(name: 'str', shape: 'object', fraction: 'object | None' = None, yield_: 'object | None' = None, normalization_sample: 'PhaseSpaceSample | None' = None, apply_veto: 'bool' = True) -> None
```

Background shape that is normalized automatically on the fit measure.

### `CPBackgroundCategory`

*Defined in* `dalitzplotfitter.background.categories`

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

*Defined in* `dalitzplotfitter.cp_workflow`

```python
CPBackgroundSpec(name: 'str', plus_shape: 'object', minus_shape: 'object | None' = None, fraction: 'object | None' = None, yield_: 'object | None' = None, plus_normalization_sample: 'PhaseSpaceSample | None' = None, minus_normalization_sample: 'PhaseSpaceSample | None' = None, apply_veto: 'bool' = True) -> None
```

CPBackgroundSpec(name: 'str', plus_shape: 'object', minus_shape: 'object | None' = None, fraction: 'object | None' = None, yield_: 'object | None' = None, plus_normalization_sample: 'PhaseSpaceSample | None' = None, minus_normalization_sample: 'PhaseSpaceSample | None' = None, apply_veto: 'bool' = True)

**Public methods/properties:**

- `resolved_minus_shape(self)`
  The B- background shape, falling back to plus_shape when unset.

### `ToyBackground`

*Defined in* `dalitzplotfitter.toy_accept`

```python
ToyBackground(name: 'str', shape: 'object', fraction: 'float | None' = None, apply_veto: 'bool' = True) -> None
```

One background component for high-level toy generation.

### `CPToyBackground`

*Defined in* `dalitzplotfitter.toy_accept`

```python
CPToyBackground(name: 'str', plus_shape: 'object', minus_shape: 'object | None' = None, fraction: 'float | None' = None, apply_veto: 'bool' = True) -> None
```

One charge-aware background component for CP toy generation.

**Public methods/properties:**

- `resolved_minus_shape(self)`
  Effective B- shape: ``minus_shape`` if set, else ``plus_shape``.

---

Docs: `docs/backgrounds_and_vetoes.md`, `docs/user_friendly_api.md`, `docs/toy_generation.md`.
