# Vetoes

### `VetoMap`

*Defined in* `dalitzplotfitter.veto`

```python
VetoMap()
```

Protocol-like base class for Dalitz acceptance masks.

**Public methods/properties:**

- `accept(self, data: 'dict[str, Array]') -> 'Array'`
  Return the boolean acceptance mask (``True`` = accepted) for `data`.
- `apply(self, sample: 'PhaseSpaceSample', *, for_integration: 'bool' = False) -> 'PhaseSpaceSample'`
  Select data, or preserve integration weights when explicitly requested.

### `MassWindowVeto`

*Defined in* `dalitzplotfitter.veto`

```python
MassWindowVeto(pair: 'tuple[int, int]', minimum: 'float', maximum: 'float') -> None
```

Veto one invariant-mass window, Laura++ ``addMassVeto`` style.

**Public methods/properties:**

- `variable(self) -> 'str'`
  Invariant-mass-squared key (``s12``/``s13``/``s23``) vetoed by ``pair``.

### `CompositeVeto`

*Defined in* `dalitzplotfitter.veto`

```python
CompositeVeto(*vetoes: 'VetoMap')
```

Logical AND of any number of veto maps.

### `FunctionalVeto`

*Defined in* `dalitzplotfitter.veto`

```python
FunctionalVeto(function: 'Callable[[dict[str, Array]], Array]') -> None
```

Wrap a callable returning ``True`` for accepted Dalitz points.

### `VetoedDensity`

*Defined in* `dalitzplotfitter.veto`

```python
VetoedDensity(density: 'Callable[[dict[str, Array]], Array]', veto: 'VetoMap') -> None
```

Apply a veto map to any Dalitz density/shape callable.

### `vetoed_signal_pdf`

*Defined in* `dalitzplotfitter.veto`

```python
vetoed_signal_pdf(model, veto: 'VetoMap', *, normalization_sample=None, efficiency=None)
```

Build a veto-aware ``SignalPDF`` directly from a ``DecayModel``.

---

Docs: `docs/backgrounds_and_vetoes.md`.
