# Resonance assembly internals

### `ResonanceAmplitude`

*Defined in* `dalitzplotfitter.dynamics.resonance`

```python
ResonanceAmplitude(context: 'ResonanceContext', daughter_key: 'str' = 'p1', partner_key: 'str' = 'p2', bachelor_key: 'str' = 'p3', final_state: 'tuple[str, str, str] | None' = None, lineshape: 'object' = RelativisticBreitWigner(), angular: 'object' = CovariantAngular(), bachelor_momentum_frame: 'str' = 'resonance') -> None
```

Complete resonance amplitude assembled from interchangeable plugins.

**Public methods/properties:**

- `compact_prepared_data(self, data: 'Mapping[str, Array]') -> 'dict[str, Array]'`
  Retain only arrays needed for repeated evaluation of this component.
- `prepare_data(self, data: 'Mapping[str, Array]') -> 'dict[str, Array]'`
  Attach parameter-independent kinematics and lineshape response data.
- `supports_invariant_input(self) -> 'bool'`
  Built-in resonance amplitudes can be evaluated from Dalitz invariants.

### `ResonanceContext`

*Defined in* `dalitzplotfitter.dynamics.context`

```python
ResonanceContext(parent_mass: 'object', daughter_masses: 'tuple[object, object]', bachelor_mass: 'object', spin: 'int', pole_mass: 'object', pole_width: 'object', resonance_radius: 'object' = 1.5, parent_radius: 'object' = 5.0) -> None
```

Kinematic and particle properties needed by resonance dynamics.

Scalar dynamical quantities may be numerical constants or fit ``Parameter``
objects. ``resolve(values)`` returns a purely numerical context for the
current likelihood evaluation.

**Public methods/properties:**

- `resolve(self, values: 'Mapping[str, object] | None' = None) -> 'ResonanceContext'`
  Return a numerical ResonanceContext with all fit Parameters resolved.

---

Docs: `docs/dynamics_structure.md`, `docs/lineshapes.md`.
