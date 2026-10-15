# Angular models

Passed as `Resonance(..., angular=...)`; default is `CovariantAngular()`.

### `CovariantAngular`

*Defined in* `jaxpwa.dynamics.angular`

```python
CovariantAngular() -> None
```

Default covariant angular model.

### `ZemachP`

*Defined in* `jaxpwa.dynamics.angular`

Also exported as `Zemach_P` (the same object).

```python
ZemachP() -> None
```

Laura++ ``Zemach_P`` angular model.

The bachelor momentum ``p`` is evaluated in the resonance rest frame.

### `ZemachPstar`

*Defined in* `jaxpwa.dynamics.angular`

Also exported as `Zemach_Pstar` (the same object).

```python
ZemachPstar() -> None
```

Laura++ ``Zemach_Pstar`` angular model.

The bachelor momentum ``p*`` is evaluated in the parent rest frame.

### `GooFitLegacyAngular`

*Defined in* `jaxpwa.dynamics.angular`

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
