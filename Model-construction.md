# Model construction

### `DecayChannel`

*Defined in* `dalitzplotfitter.decay`

```python
DecayChannel(parent: 'str', final_state: 'tuple[str, str, str]') -> None
```

Parent particle and ordered three-body final state.

**Public methods/properties:**

- `daughter_masses(self) -> 'tuple[float, float, float]'`
  Final-state masses in GeV, in `final_state` order.
- `final_state_ids(self) -> 'tuple[int, int, int]'`
  PDG IDs of the final-state particles, in `final_state` order.
- `parent_mass(self) -> 'float'`
  Parent particle mass in GeV, looked up by name from `particle`.

### `DecayModel`

*Defined in* `dalitzplotfitter.decay`

```python
DecayModel(channel: 'DecayChannel', components: 'Iterable[Resonance | NonResonant | DalitzAmplitude]', *, normalize_components: 'bool' = True, normalization_resolution: 'int' = 1000, normalization_method: "Literal['gauss-legendre', 'square-dalitz', 'toy-mc']" = 'gauss-legendre', normalization_pair: 'tuple[int, int]' = (0, 1), normalization_bin_width: 'float' = 0.005, normalization_order_m13: 'int | None' = None, normalization_order_m23: 'int | None' = None, normalization_narrow_width: 'float' = 0.02, normalization_narrow_window: 'float' = 5.0, normalization_binning_factor: 'float' = 30.0, normalization_sample: 'PhaseSpaceSample | None' = None, normalization_chunk_size: 'int' = 100000) -> 'None'
```

Build a coherent amplitude model with deterministic DP normalization.

Parameters
----------
channel:
    Three-body decay channel defining masses, particle ordering, and the
    kinematic Dalitz-plot boundary.
components:
    Coherent amplitude components: Resonance, NonResonant, or
    DalitzAmplitude objects.
normalize_components:
    If True, each dynamical component is individually scaled by
    1/sqrt(integral |F_i|^2 dPhi) before its complex coefficient is
    applied. A component-level normalize_component value overrides this
    global default. This is a component convention; the total coherent PDF
    is still normalized separately.
normalization_resolution:
    Nominal one-dimensional Square-Dalitz resolution. For
    normalization_method="square-dalitz", this is the standard number of
    Gauss-Legendre nodes per Square-Dalitz axis before automatic narrow-
    resonance mass-axis refinement. It is also used if conventional
    Gauss-Legendre normalization switches internally to Square Dalitz for
    a narrow m12 resonance. Default: 1000.
normalization_method:
    Normalization coordinate/integration strategy. "gauss-legendre" uses
    tensor-product Gauss-Legendre quadrature in the conventional (m13,m23)
    mass plane. "square-dalitz" uses Gauss-Legendre quadrature in
    Square-Dalitz (m-prime, theta-prime) coordinates including the
    coordinate Jacobian. "toy-mc" uses an externally supplied
    normalization sample and its event weights directly. Supplying
    normalization_sample automatically selects "toy-mc". Narrow-resonance
    adaptation applies only to the deterministic grid methods.
normalization_pair:
    Daughter-index pair (i,j) whose invariant mass defines the Square-
    Dalitz mass coordinate. Indices follow the daughter ordering in
    channel and must be two distinct values from 0,1,2. Default: (0,1),
    corresponding to m12.
normalization_bin_width:
    Target broad-region mass spacing in GeV for conventional
    Gauss-Legendre normalization. If explicit axis orders are not given,
    the m13 and m23 orders are their kinematic mass ranges divided by this
    value (rounded upward). It is also the coarse scale for adaptive
    conventional-DP integration. Default: 0.005 GeV (5 MeV).
normalization_order_m13:
    Optional explicit Gauss-Legendre order along m13 for the non-adaptive
    conventional-DP grid. None means derive it from
    normalization_bin_width. Default: None.
normalization_order_m23:
    Optional explicit Gauss-Legendre order along m23 for the non-adaptive
    conventional-DP grid. None means derive it from
    normalization_bin_width. Default: None.
normalization_narrow_width:
    Maximum nominal resonance width in GeV for automatic narrow-resonance
    treatment. Default: 0.020 GeV (20 MeV). The classification uses the
    declared/initial resonance parameters.
normalization_narrow_window:
    Half-width of the fine region around a narrow pole, in units of Gamma.
    The default 5.0 gives m0 +/- 5*Gamma.
normalization_binning_factor:
    Narrow-resonance refinement factor. The target local mass spacing is
    Gamma / normalization_binning_factor. Default: 100.0, i.e. Gamma/100.
normalization_sample:
    Optional external Monte Carlo sample used for every normalization
    integral. The package convention is mean(sample.weights * f). A
    sample must contain integration/importance weights for its proposal.
    Unit weights are appropriate only for a proposal uniform in the target
    measure (up to its volume convention), not arbitrary signal toys.
    Use sample.with_importance_weights(q) for a known proposal density q.
    A common weight scale changes the density measure; use consistent
    conventions across components and charge samples.
normalization_chunk_size:
    Maximum number of normalization points evaluated by one compiled
    coefficient-only normalization chunk. Smaller values reduce temporary
    device memory approximately linearly at the cost of more chunk
    executions. Default: 100000.

Notes
-----
The narrow-resonance integration scheme is fixed from the nominal/initial
masses and widths and is not rebuilt while those parameters float in a fit.

**Public methods/properties:**

- `amplitude(self, data, values=None)`
  Coherent sum of every component's coefficient-scaled dynamics at `data`.
- `amplitude_model(self) -> 'CoherentAmplitudeModel'`
  Built `CoherentAmplitudeModel`, resolving each declared component's dynamics.
- `fit_fraction_errors(self, fit_values, covariance, parameter_names: 'Sequence[str] | None' = None, *, normalization_sample: 'PhaseSpaceSample | None' = None, efficiency=None) -> 'dict[str, float]'`
  Delta-method standard errors for ``fit_fractions()``.
- `fit_fractions(self, fit_values=None, *, normalization_sample: 'PhaseSpaceSample | None' = None, efficiency=None)`
  Return component fit fractions at a parameter point.
- `generate_phase_space(self, size: 'int', *, seed: 'int | None' = None, include_momenta: 'bool' = True) -> 'PhaseSpaceSample'`
  Generate a uniform-in-phase-space toy sample for `channel`.
- `generate_stratified_phase_space(self, size: 'int', *, cell_probabilities, grid_shape: 'tuple[int, int]', seed: 'int | None' = None, integration_weights: 'bool' = True)`
  Generate stratified phase space; integration weights are the default.
- `intensity(self, data, values=None)`
  Squared magnitude of `amplitude` at `data`, i.e. |A|^2.
- `interference_fractions(self, fit_values=None, *, normalization_sample: 'PhaseSpaceSample | None' = None, efficiency=None)`
  Return pairwise interference fractions at a parameter point.
- `normalization_sample(self) -> 'PhaseSpaceSample'`
  Deterministic quadrature sample used to normalize the amplitude model.
- `normalization_scheme(self) -> 'dict[str, object]'`
  Describe the active normalization strategy.
- `parameters(self) -> 'tuple[Parameter, ...]'`
  All `Parameter`s referenced by `components`, deduplicated by name.
- `pdf(self, normalization_sample: 'PhaseSpaceSample | None' = None, *, efficiency=None) -> 'SignalPDF'`
  Build a `SignalPDF` for this model, normalized on `normalization_sample`.
- `prepare_cache(self, data_sample: 'PhaseSpaceSample', normalization_sample: 'PhaseSpaceSample | None' = None, *, efficiency_normalization=None, normalize_components: 'bool | None' = None) -> 'PreparedAmplitudeCache'`
  Build a `PreparedAmplitudeCache` for `data_sample` against this model.
- `print_fit_fractions(self, fit_values=None, *, normalization_sample: 'PhaseSpaceSample | None' = None, efficiency=None, include_interference: 'bool' = False, precision: 'int' = 3) -> 'dict[str, float]'`
  Print fit fractions as percentages and return them by component name.

### `Resonance`

*Defined in* `dalitzplotfitter.decay`

```python
Resonance(name: 'str', pair: 'tuple[int, int]', coefficient: 'object', lineshape: 'object' = RelativisticBreitWigner(), angular: 'object' = CovariantAngular(), mass: 'object | None' = None, width: 'object | None' = None, spin: 'int | None' = None, resonance_radius: 'object' = 1.5, parent_radius: 'object' = 5.0, bachelor_momentum_frame: "Literal['resonance', 'parent']" = 'resonance', normalize_component: 'bool | None' = None) -> None
```

Declarative resonance component with interchangeable dynamics plugins.

### `NonResonant`

*Defined in* `dalitzplotfitter.decay`

```python
NonResonant(coefficient: 'object', name: 'str' = 'NR', normalize_component: 'bool | None' = None) -> None
```

NonResonant(coefficient: 'object', name: 'str' = 'NR', normalize_component: 'bool | None' = None)

### `DalitzAmplitude`

*Defined in* `dalitzplotfitter.decay`

```python
DalitzAmplitude(name: 'str', dynamics: 'object', coefficient: 'object', normalize_component: 'bool | None' = None) -> None
```

Direct amplitude depending on two Dalitz coordinates.

This declaration is intended for dynamics such as ``QMI2D`` that are not a
one-dimensional isobar lineshape and therefore act directly on the event's
Dalitz invariants.

### `AmplitudeComponent`

*Defined in* `dalitzplotfitter.amplitude.components`

```python
AmplitudeComponent(name: 'str', function: 'object', coefficient: 'object', normalize_component: 'bool | None' = None) -> None
```

Named Laura++ dynamical component ``F_i(x)`` with a RealImag coefficient.

**Public methods/properties:**

- `value(self, data: 'Mapping[str, Array]', *, parameters: 'Mapping[str, object] | None' = None, coefficient_values: 'Mapping[str, object] | None' = None) -> 'Array'`
  Coefficient-scaled amplitude ``c_i * F_i(x)`` for this component.

### `CoherentAmplitudeModel`

*Defined in* `dalitzplotfitter.amplitude.components`

```python
CoherentAmplitudeModel(components: 'tuple[AmplitudeComponent, ...]') -> None
```

Coherent sum ``A(x) = sum_i c_i F_i(x)``.

**Public methods/properties:**

- `amplitude(self, data: 'Mapping[str, Array]', *, parameters: 'Mapping[str, Mapping[str, object]] | None' = None, coefficient_values: 'Mapping[str, object] | None' = None) -> 'Array'`
  Coherent sum ``A(x) = sum_i c_i F_i(x)`` over all components.
- `intensity(self, data: 'Mapping[str, Array]', **kwargs) -> 'Array'`
  Intensity ``|A(x)|^2`` from the coherent sum of components.

### `ConstantAmplitude`

*Defined in* `dalitzplotfitter.amplitude.components`

```python
ConstantAmplitude(value_: 'complex' = (1+0j)) -> None
```

Non-resonant constant dynamical amplitude.

**Public methods/properties:**

- `parameters(self) -> 'dict[str, object]'`
  No dynamics parameters; a constant amplitude has none to float.

### `PreparedAmplitudeCache`

*Defined in* `dalitzplotfitter.amplitude.cache`

```python
PreparedAmplitudeCache(components: 'tuple[AmplitudeComponent, ...]', data: 'Mapping[str, Array] | None', normalization_data: 'Mapping[str, Array] | None', normalization_weights: 'Array', parameters: 'tuple[Parameter, ...]', data_components: 'Array', normalization_components: 'tuple[Array, ...] | Array | None', normalization_matrix_fixed: 'Array', efficiency_normalization: 'Array | None' = None, normalize_components: 'bool' = True, component_scales: 'Array | None' = None, fixed_component_indices: 'tuple[int, ...] | None' = None, dynamic_component_indices: 'tuple[int, ...] | None' = None) -> None
```

Pre-evaluated amplitude components and normalization matrix.

The coefficient-only normalization is evaluated in fixed-size chunks to
bound XLA compilation cost.  Its tiny per-component scales and fixed
normalization matrix can then be reused by the parent ``DecayModel`` so
later datasets only need the data-side amplitude evaluation.

``prepare()`` bakes the fixed/floating status of every DYNAMICS parameter
into the evaluation path once, from the ``parameters`` given at prepare
time. Advanced callers assembling ``Minimizer`` directly (bypassing
``DecayModel``/``FitSession``) must pass that *same* parameter list to
``Minimizer`` — passing a different list that disagrees on which DYNAMICS
parameters are fixed produces no error but silently drops that
parameter's gradient to exactly zero. Call ``check_parameters`` to guard
against this when the two lists are not obviously the same object.

**Public methods/properties:**

- `amplitude(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Coherent amplitude ``A(x) = sum_i c_i F_i(x)`` on the data sample.
- `build_compact_data_kernel(components: 'Sequence[AmplitudeComponent]', *, normalize_components: 'bool')`
  Build the reusable data-only kernel for fixed normalization.
- `build_compact_prepare_kernel(components: 'Sequence[AmplitudeComponent]', *, normalize_components: 'bool', has_efficiency: 'bool', normalization_chunk_size: 'int' = 100000)`
  Build the reusable chunked coefficient-only prepare kernel.
- `check_parameters(self, parameters: 'Sequence[Parameter]') -> 'None'`
  Raise if ``parameters`` disagrees with the fixed/floating DYNAMICS
- `coefficient_vector(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Resolve each component's complex coefficient at ``fit_values``.
- `evaluate(self, fit_values: 'Mapping[str, object]') -> 'tuple[Array, Array]'`
  Return ``(intensity, normalization)`` at ``fit_values``.
- `fit_fractions(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Per-component fit fractions from the coefficients and norm matrix.
- `floating_dynamic_owners(self) -> 'frozenset[str]'`
  Names of components owning at least one floating DYNAMICS parameter.
- `floating_dynamics(self) -> 'tuple[Parameter, ...]'`
  The DYNAMICS parameters that are not fixed.
- `intensity(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Unnormalized intensity ``|A(x)|^2`` on the data sample.
- `interference_fractions(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Pairwise interference fractions from the coefficients and norm matrix.
- `is_compact(self) -> 'bool'`
  True if no component has a floating DYNAMICS parameter.
- `normalization(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Total normalization integral ``c^dagger M c`` at ``fit_values``.
- `normalization_matrix(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Hermitian normalization matrix ``M_ij = integral conj(F_i) F_j dPhi``.
- `prepare(cls, components: 'Sequence[AmplitudeComponent]', *, data: 'Mapping[str, Array]', normalization_data: 'Mapping[str, Array]', normalization_weights: 'Array', parameters: 'Sequence[Parameter]' = (), efficiency_normalization: 'Array | None' = None, normalize_components: 'bool' = True, compact_prepare_kernel=None, normalization_chunk_size: 'int' = 100000) -> 'PreparedAmplitudeCache'`
  Evaluate components and the normalization matrix once, from scratch.
- `prepare_from_fixed_normalization(cls, components: 'Sequence[AmplitudeComponent]', *, data: 'Mapping[str, Array]', normalization_weights: 'Array', parameters: 'Sequence[Parameter]', normalization_matrix_fixed: 'Array', component_scales: 'Array', normalize_components: 'bool', compact_data_kernel=None) -> 'PreparedAmplitudeCache'`
  Prepare only dataset amplitudes using an existing model normalization.

---

Docs: `docs/fitting.md`, `docs/dynamics_structure.md`, `docs/performance.md` (caching). Notebooks: `01_e791_toy_fit.ipynb`, `03_b2kpipi_toy_fit.ipynb`.
