# Angular models

Passed as `Resonance(..., angular=...)`; default is `CovariantAngular()`.

### `CovariantAngular`

*Defined in* `dalitzplotfitter.dynamics.angular`

```python
CovariantAngular() -> None
```

Default covariant angular model.

### `ZemachP`

*Defined in* `dalitzplotfitter.dynamics.angular`

```python
ZemachP() -> None
```

Laura++ ``Zemach_P`` angular model.

The bachelor momentum ``p`` is evaluated in the resonance rest frame.

> Alias: `Zemach_P` is the same object as `ZemachP`.

### `ZemachPstar`

*Defined in* `dalitzplotfitter.dynamics.angular`

```python
ZemachPstar() -> None
```

Laura++ ``Zemach_Pstar`` angular model.

The bachelor momentum ``p*`` is evaluated in the parent rest frame.

> Alias: `Zemach_Pstar` is the same object as `ZemachPstar`.

### `GooFitLegacyAngular`

*Defined in* `dalitzplotfitter.dynamics.angular`

```python
GooFitLegacyAngular() -> None
```

Legacy angular convention used by the historical GooFit Ds->pipipi fit.

The angular factor itself uses the bachelor momentum in the resonance rest
frame.  To reproduce the complete historical GooFit resonance convention,
construct ``ResonanceAmplitude`` with ``bachelor_momentum_frame="parent"``
so that the parent Blatt--Weisskopf factor also follows the legacy setup.

---

Docs: `docs/dynamics_structure.md`.
