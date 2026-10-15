# Kinematics and phase space

### `PhaseSpaceSample`

*Defined in* `jaxpwa.kinematics.sample`

```python
PhaseSpaceSample(s12: 'Array', s13: 'Array', s23: 'Array', weights: 'Array', p1: 'Array | None' = None, p2: 'Array | None' = None, p3: 'Array | None' = None) -> None
```

Three-body events, invariants, four-momenta and Monte Carlo weights.

**Public methods/properties:**

- `as_dict(self) -> 'dict[str, Array]'`
  Return invariants (and four-momenta, if present) as a flat dict.
- `from_square_dalitz(cls, mprime, thetaprime, *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]', weights=None) -> 'PhaseSpaceSample'`
  Build a sample from Laura++ Square-Dalitz coordinates ``(m', theta')``.
- `momentum_dict(self) -> 'dict[str, Array]'`
  Return ``{"p1", "p2", "p3"}`` four-momenta; raises if not stored.
- `nbytes(self) -> 'int'`
  Approximate bytes occupied by the sample's array payloads.
- `select_for_integration(self, mask: 'Array') -> 'PhaseSpaceSample'`
  Filter while preserving mean(weights * integrand * mask).
- `size(self) -> 'int'`
  Number of events in the sample.
- `square_dalitz(self, *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]') -> 'tuple[Array, Array]'`
  Return the events' Laura++ Square-Dalitz coordinates ``(m', theta')``.
- `take(self, indices: 'Array') -> 'PhaseSpaceSample'`
  Return the subsample at ``indices`` (invariants, weights, momenta).
- `validate_integration(self) -> 'None'`
  Validate an ordinary, non-negative integration sample on the host.
- `with_importance_weights(self, proposal_density: 'Array') -> 'PhaseSpaceSample'`
  Replace weights by 1/q for draws from the supplied proposal q.
- `without_momenta(self) -> 'PhaseSpaceSample'`
  Return a compact view containing only invariants and event weights.

### `PhaseSpaceMC`

*Defined in* `jaxpwa.kinematics.phase_space_mc`

```python
PhaseSpaceMC(mother_mass: 'float', masses: 'tuple[float, float, float]') -> None
```

Generate weighted three-body phase-space events using JAX only.

All random sampling, kinematics, boosts, invariant masses and weights remain
on the active JAX device. A CUDA-enabled JAX installation therefore performs
generation directly on the GPU without TensorFlow or host-framework copies.

**Public methods/properties:**

- `attach_momenta(self, sample: 'PhaseSpaceSample', *, seed: 'int | None' = None, key: 'Array | None' = None) -> 'PhaseSpaceSample'`
  Attach isotropic four-momenta to an invariant-only physical sample.
- `generate(self, size: 'int', *, seed: 'int | None' = None, key: 'Array | None' = None, include_momenta: 'bool' = True) -> 'PhaseSpaceSample'`
  Return weighted phase-space events in ``(E, px, py, pz)`` order.
- `generate_stratified_invariants(self, size: 'int', *, cell_probabilities: 'Array', grid_shape: 'tuple[int, int]', seed: 'int | None' = None, key: 'Array | None' = None, integration_weights: 'bool' = True) -> 'tuple[PhaseSpaceSample, Array]'`
  Generate stratified events with importance-corrected weights by default.

### `CovariantKinematics`

*Defined in* `jaxpwa.kinematics.covariant`

```python
CovariantKinematics(resonance_mass: 'Array', p_star: 'Array', p: 'Array', q: 'Array', cos_theta: 'Array') -> None
```

### `covariant_kinematics`

*Defined in* `jaxpwa.kinematics.covariant`

```python
covariant_kinematics(daughter: 'Array', partner: 'Array', bachelor: 'Array') -> 'CovariantKinematics'
```

Compute covariant-spin kinematics from daughter four-vectors.

### `covariant_kinematics_from_invariants`

*Defined in* `jaxpwa.kinematics.covariant`

```python
covariant_kinematics_from_invariants(resonance_mass_squared: 'Array', daughter_bachelor_mass_squared: 'Array', *, parent_mass: 'float', daughter_mass: 'float', partner_mass: 'float', bachelor_mass: 'float') -> 'CovariantKinematics'
```

Compute covariant kinematics directly from Dalitz invariants.

This is algebraically equivalent to boosting the four-vectors, but avoids
repeated Lorentz transformations during likelihood evaluation.  The selected
daughter's angle is reconstructed from its invariant mass with the bachelor.

### `boost_to_rest_frame`

*Defined in* `jaxpwa.kinematics.covariant`

```python
boost_to_rest_frame(momentum: 'Array', frame_momentum: 'Array') -> 'Array'
```

Lorentz-boost ``momentum`` to the rest frame of ``frame_momentum``.

### `dalitz_s13_limits`

*Defined in* `jaxpwa.kinematics.dalitz_grid`

```python
dalitz_s13_limits(s12, *, mother_mass: 'float', masses: 'tuple[float, float, float]')
```

Return the exact physical ``s13`` limits at fixed ``s12``.

---

Docs: `docs/mc_integration.md`, `docs/toy_generation.md`.
