# Model construction

Initial four-body API (scalar external particles): see [four-body support](https://github.com/JuanBSLeite/Jax-PWA/blob/main/docs/four_body.md)
and [closure notebook](https://github.com/JuanBSLeite/Jax-PWA/blob/main/notebooks/tutorials/tutorial_66_four_body_closure.ipynb).

### `NBodyDecayChannel`

*Defined in* `jaxpwa.four_body`

```python
NBodyDecayChannel(parent_mass: 'float', daughter_masses: 'tuple[float, ...]', final_state_ids: 'tuple[object, ...] | None' = None) -> None
```

Mass/identity declaration for N labelled daughters (GeV, zero-based order).

Identity labels are optional: absent labels mean distinguishable daughters.
They must be supplied for automatic Bose symmetrization. This first model
layer supports only scalar parents and scalar daughters.

**Public methods/properties:**

- `from_particles(cls, parent, final_state)`
- `nbody(self)`

### `NBodySample`

*Defined in* `jaxpwa.kinematics.nbody`

```python
NBodySample(momenta: 'Array', weights: 'Array') -> None
```

Events with ``momenta.shape == (events, particles, 4)``, ordered E,x,y,z.

Four-vectors are covariant; ``mass_squared`` and the scalar products in
``invariants`` are Lorentz invariant. For four particles ``orientation``
retains the pseudoscalar sign lost by a representation using only masses.
Integration always means ``mean(weights * f)``. Unit-weight signal events
are data, not a normalization sample for their own signal density.

**Public methods/properties:**

- `as_dict(self)`
  Array mapping for existing amplitude/cache/likelihood interfaces.
- `invariants(self)`
  Minkowski Gram matrix; for four bodies also the signed determinant.
- `mass_squared(self, *indices)`
  Invariant mass squared of a nonempty subset (zero-based indices).
- `nbody(self)`
- `nbytes(self)`
- `observable(self, name)`
  Mass invariants and default (12)(34) helicity angles for projections.
- `select_for_integration(self, mask)`
- `size(self)`
- `take(self, indices)`
- `tree_flatten(self)`
- `tree_unflatten(cls, auxiliary, children)`
- `validate_integration(self)`
- `validate_physical(self, parent_mass, daughter_masses, *, atol=1e-08)`
  Host-side mass-shell/conservation validation in any inertial frame.
- `with_importance_weights(self, proposal_density)`

### `NBodyPhaseSpaceMC`

*Defined in* `jaxpwa.kinematics.nbody`

```python
NBodyPhaseSpaceMC(mother_mass: 'float', masses: 'tuple[float, ...]') -> None
```

Physical weighted N-body proposal using dPhi_n=dPhi_2 dPhi_(n-1) ds/2pi.

The sum of daughter masses must be strictly below the parent mass. Weighted
output is not uniform phase space until unweighted with its weights.

**Public methods/properties:**

- `generate(self, size, *, seed=None, key=None)`

### `FourBodyDecayModel`

*Defined in* `jaxpwa.four_body`

```python
FourBodyDecayModel(channel, components, *, normalization_sample, normalize_components=True, symmetrize=True, normalization_chunk_size='auto')
```

Four-body coherent model with a fixed weighted MC normalization sample.

Accepts existing AmplitudeComponents whose functions consume ``momenta``.
FitSession(model, sample) and the low-level cache/PDF/Minimizer APIs are
shared with three-body analyses. Dalitz grids, ROOT model serialization,
CP/time-dependent convenience sessions and inverse-transform toys remain
three-body-specific. See docs/four_body.md for the supported workflow.

**Public methods/properties:**

- `amplitude(self, data, values=None)`
  Pure-JAX amplitude; use prepare_cache for repeated fit evaluations.
- `fit_fractions(self, fit_values=None, *, normalization_sample=None, efficiency=None)`
- `generate_phase_space(self, size, *, seed=None)`
- `intensity(self, data, values=None)`
- `interference_fractions(self, fit_values=None, *, normalization_sample=None, efficiency=None)`
- `pdf(self, normalization_sample=None, *, efficiency=None)`
- `prepare_cache(self, data_sample, normalization_sample=None, *, efficiency_normalization=None, normalize_components=None)`
- `with_fixed_parameters(self, *names: 'str', values: 'Mapping[str, float] | None' = None) -> 'FourBodyDecayModel'`
  Return a new model with selected parameters fixed.

### `Isobar`

*Defined in* `jaxpwa.dynamics.sequential`

```python
Isobar(mass: 'object', width: 'object', spin: 'int' = 0, lineshape: 'object' = <factory>, radius: 'object' = 1.5, particle_name: 'str | None' = None) -> None
```

Reusable resonance pole and lineshape; spin refers to the particle.

``orbital`` in evaluate() refers instead to the decay vertex. This matters
for R -> S b: its running-width power is 2L+1, not necessarily 2J_R+1.
Default: the existing fixed-width Pole. RelativisticBreitWigner and other
existing lineshapes can be supplied for decays to stable daughters. A broad
daughter isobar needs a dedicated width model; a two-stable-body RBW is
deliberately rejected for the outer resonance of CascadeChain.

**Public methods/properties:**

- `evaluate(self, mass, m1, m2, parent_mass, bachelor_mass, orbital, values)`
- `from_particle(cls, name: 'str', *, mass: 'object | None' = None, width: 'object | None' = None, spin: 'int | None' = None, lineshape: 'object | None' = None, radius: 'object' = 1.5) -> 'Isobar'`
  Build an isobar from an EvtGen or PDG name in ``particle``.

### `PairChain`

*Defined in* `jaxpwa.dynamics.sequential`

```python
PairChain(first: 'Isobar', second: 'Isobar', orbital: 'int' = 0, order: 'tuple[int, int, int, int]' = (0, 1, 2, 3), parent_radius: 'object' = 5.0) -> None
```

P -> R1 R2, R1 -> a b, R2 -> c d, with production L=S.

Each instance is one LS wave. Combine different L waves coherently using
separate AmplitudeComponents. Daughter order fixes all angular signs.

### `CascadeChain`

*Defined in* `jaxpwa.dynamics.sequential`

```python
CascadeChain(outer: 'Isobar', inner: 'Isobar', orbital: 'int' = 0, order: 'tuple[int, int, int, int]' = (0, 1, 2, 3), parent_radius: 'object' = 5.0) -> None
```

P -> R a, R -> S b, S -> c d, with orbital L at R -> S b.

Production orbital momentum is J_R; S -> c d has orbital momentum J_S.
The R decay couples L and J_S to J_R. One instance is one LS wave.

### `pair_coordinates`

*Defined in* `jaxpwa.kinematics.four_body`

```python
pair_coordinates(momenta, order=(0, 1, 2, 3))
```

Coordinates for P -> (a b)(c d), in the supplied particle order.

theta1/2 use each resonance's flight direction in P. Fix a's azimuth to
zero around R1's +z; R2 uses axes (-x, y, -z), i.e. R_y(pi). ``phi`` is
c's azimuth in these R2 axes. The angular amplitude therefore contains
exp(+i*lambda*phi). These coordinates are invariant under proper Lorentz
transformations; parity reverses the signed azimuth.

### `cascade_coordinates`

*Defined in* `jaxpwa.kinematics.four_body`

```python
cascade_coordinates(momenta, order=(0, 1, 2, 3))
```

Coordinates for P -> R a, R -> S b, S -> c d.

theta_R is S's polar angle about -a in R. Boosting along S preserves the
helicity axes (x,y,z)=(y cross z, z_R cross z, S/|S|); theta_S and phi
describe c in those axes. Sequential boosts, not independently oriented
lab-frame rest systems, keep the relative helicity phase consistent.

### `pair_coordinates_to_momenta`

*Defined in* `jaxpwa.kinematics.four_body`

```python
pair_coordinates_to_momenta(parent_mass, masses, s_ab, s_cd, cos_theta1, cos_theta2, phi)
```

Reconstruct canonical rest-frame momenta from five invariant coordinates.

R1 flies along +z and a lies in the xz plane with positive x. The omitted
global orientation is irrelevant for a scalar parent. Broadcast scalar or
vector inputs; the output has shape ``(..., 4, 4)``. Unphysical coordinates
produce NaNs. Threshold angles are conventional and not invertible.

### `DecayChannel`

*Defined in* `jaxpwa.decay`

```python
DecayChannel(parent: 'str', final_state: 'tuple[str, str, str]') -> None
```

Parent particle and ordered three-body final state.

**Public methods/properties:**

- `daughter_masses(self) -> 'tuple[float, float, float]'`
  Final-state masses in GeV, in `final_state` order.
- `final_state_ids(self) -> 'tuple[int, int, int]'`
  PDG IDs of the final-state particles, in `final_state` order.
- `from_particles(cls, parent: 'str', final_state: 'Sequence[str]') -> 'DecayChannel'`
  Build a three-body channel from names in the particle database.
- `parent_mass(self) -> 'float'`
  Parent particle mass in GeV, looked up by name from `particle`.

### `DecayModel`

*Defined in* `jaxpwa.decay`

```python
DecayModel(channel: 'DecayChannel', components: 'Iterable[Resonance | NonResonant | DalitzAmplitude]', *, normalize_components: 'bool' = True, normalization_resolution: 'int' = 1000, normalization_method: "Literal['gauss-legendre', 'square-dalitz', 'toy-mc']" = 'gauss-legendre', normalization_pair: 'tuple[int, int]' = (0, 1), normalization_bin_width: 'float' = 0.005, normalization_order_m13: 'int | None' = None, normalization_order_m23: 'int | None' = None, normalization_narrow_width: 'float' = 0.02, normalization_narrow_window: 'float' = 5.0, normalization_binning_factor: 'float' = 100.0, normalization_sample: 'PhaseSpaceSample | None' = None, normalization_chunk_size: 'int | str' = 'auto') -> 'None'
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
    ``"auto"`` (default) or a positive integer. With floating dynamics the
    normalization is accumulated in blocks of at most this many points, so
    the memory of the reverse-AD pass does not grow with the grid size.
    ``"auto"`` measures that cost on the first normalization points
    (compile-time memory of the Hessian-vector product) and picks the
    largest block that fits half of the free device memory; without device
    memory statistics (CPU) it uses 100000. An integer overrides this.
    Coefficient-only fits use blocks of 100000 points, which only amortize
    XLA compilation. The effective block width is balanced below the limit
    to minimize padding. The chunk size changes the evaluation schedule,
    not the normalization integral.

Notes
-----
The narrow-resonance integration scheme is fixed from the nominal/initial
masses and widths and is not rebuilt while those parameters float in a fit.

**Public methods/properties:**

- `amplitude(self, data, values=None)`
  Coherent sum of every component's coefficient-scaled dynamics at `data`.
- `amplitude_model(self) -> 'CoherentAmplitudeModel'`
  Built `CoherentAmplitudeModel`, resolving each declared component's dynamics.
- `component_amplitudes(self, data, values=None) -> 'dict'`
  Each component's coefficient-scaled amplitude at `data`, keyed by name.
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
- `interference_fraction_errors(self, fit_values, covariance, parameter_names: 'Sequence[str] | None' = None, *, normalization_sample: 'PhaseSpaceSample | None' = None, efficiency=None) -> 'dict[tuple[str, str], float]'`
  Delta-method standard errors for ``interference_fractions()``.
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
- `print_fit_fractions(self, fit_values=None, *, normalization_sample: 'PhaseSpaceSample | None' = None, efficiency=None, include_interference: 'bool' = False, precision: 'int' = 3, with_errors: 'bool' = False, covariance=None, parameter_names: 'Sequence[str] | None' = None) -> 'dict[str, float] | dict[str, object]'`
  Print fit fractions as percentages and return them by component name.
- `with_fixed_parameters(self, *names: 'str', values: 'Mapping[str, float] | None' = None) -> 'DecayModel'`
  Return a new model with selected parameters fixed.

### `Resonance`

*Defined in* `jaxpwa.decay`

```python
Resonance(name: 'str', pair: 'tuple[int, int]', coefficient: 'object', lineshape: 'object' = RelativisticBreitWigner(), angular: 'object' = CovariantAngular(), mass: 'object | None' = None, width: 'object | None' = None, spin: 'int | None' = None, resonance_radius: 'object' = 1.5, parent_radius: 'object' = 5.0, bachelor_momentum_frame: "Literal['resonance', 'parent']" = 'resonance', normalize_component: 'bool | None' = None, normalize_form_factors: 'bool' = True, particle_name: 'str | None' = None) -> None
```

Declarative resonance component with interchangeable dynamics plugins.

``normalize_form_factors=True`` makes both amplitude barriers unity at
the pole. False uses raw Laura++ primed barriers. This is independent of
``normalize_component`` (unit-integral component rescaling) and does not
change the barrier ratio in the running width.

**Public methods/properties:**

- `from_particle(cls, particle_name: 'str', *, pair: 'tuple[int, int]', coefficient: 'object', name: 'str | None' = None, lineshape: 'object' = RelativisticBreitWigner(), angular: 'object' = CovariantAngular(), mass: 'object | None' = None, width: 'object | None' = None, spin: 'int | None' = None, resonance_radius: 'object' = 1.5, parent_radius: 'object' = 5.0, bachelor_momentum_frame: "Literal['resonance', 'parent']" = 'resonance', normalize_component: 'bool | None' = None, normalize_form_factors: 'bool' = True) -> 'Resonance'`
  Build a resonance from the same particle lookup used by ``Isobar``.

### `NonResonant`

*Defined in* `jaxpwa.decay`

```python
NonResonant(coefficient: 'object', name: 'str' = 'NR', normalize_component: 'bool | None' = None) -> None
```

### `DalitzAmplitude`

*Defined in* `jaxpwa.decay`

```python
DalitzAmplitude(name: 'str', dynamics: 'object', coefficient: 'object', normalize_component: 'bool | None' = None) -> None
```

Direct amplitude depending on two Dalitz coordinates.

This declaration is intended for dynamics such as ``QMIPixel`` that are not a
one-dimensional isobar lineshape and therefore act directly on the event's
Dalitz invariants.

### `AmplitudeComponent`

*Defined in* `jaxpwa.amplitude.components`

```python
AmplitudeComponent(name: 'str', function: 'object', coefficient: 'object', normalize_component: 'bool | None' = None) -> None
```

Named Laura++ dynamical component ``F_i(x)`` with a RealImag coefficient.

**Public methods/properties:**

- `value(self, data: 'Mapping[str, Array]', *, parameters: 'Mapping[str, object] | None' = None, coefficient_values: 'Mapping[str, object] | None' = None) -> 'Array'`
  Coefficient-scaled amplitude ``c_i * F_i(x)`` for this component.

### `CoherentAmplitudeModel`

*Defined in* `jaxpwa.amplitude.components`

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

*Defined in* `jaxpwa.amplitude.components`

```python
ConstantAmplitude(value_: 'complex' = (1+0j)) -> None
```

Non-resonant constant dynamical amplitude.

**Public methods/properties:**

- `parameters(self) -> 'dict[str, object]'`
  No dynamics parameters; a constant amplitude has none to float.

### `PreparedAmplitudeCache`

*Defined in* `jaxpwa.amplitude.cache`

```python
PreparedAmplitudeCache(components: 'tuple[AmplitudeComponent, ...]', data: 'Mapping[str, Array] | None', normalization_data: 'Mapping[str, Array] | None', normalization_weights: 'Array', parameters: 'tuple[Parameter, ...]', data_components: 'Array', normalization_components: 'tuple[Array, ...] | Array | None', normalization_matrix_fixed: 'Array', efficiency_normalization: 'Array | None' = None, normalize_components: 'bool' = True, component_scales: 'Array | None' = None, fixed_component_indices: 'tuple[int, ...] | None' = None, dynamic_component_indices: 'tuple[int, ...] | None' = None, normalization_chunks: 'tuple | None' = None, normalization_chunk_size: 'int | None' = None, effective_normalization_chunk_size: 'int | None' = None) -> None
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
- `build_compact_prepare_kernel(components: 'Sequence[AmplitudeComponent]', *, normalize_components: 'bool', has_efficiency: 'bool', normalization_chunk_size: 'int' = 100000, compact_data_kernel=None)`
  Build the reusable chunked coefficient-only prepare kernel.
- `check_parameters(self, parameters: 'Sequence[Parameter]') -> 'None'`
  Raise if ``parameters`` disagrees with the DYNAMICS bindings
- `coefficient_vector(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Resolve each component's complex coefficient at ``fit_values``.
- `coherent_groups(self, fit_values, groups)`
  Return coherent group amplitudes and their full overlap matrix.
- `component_intensities(self, fit_values: 'Mapping[str, object]') -> 'Array'`
  Per-component integrated intensities ``|c_k|^2 M_kk``.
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
- `normalization_padding_fraction(self) -> 'float'`
  Fraction of dynamic-normalization work spent on padded positions.
- `normalization_padding_points(self) -> 'int'`
  Number of zero-weight positions evaluated by dynamic normalization.
- `prepare(cls, components: 'Sequence[AmplitudeComponent]', *, data: 'Mapping[str, Array]', normalization_data: 'Mapping[str, Array]', normalization_weights: 'Array', parameters: 'Sequence[Parameter]' = (), efficiency_normalization: 'Array | None' = None, normalize_components: 'bool' = True, compact_prepare_kernel=None, normalization_chunk_size: 'int | str' = 'auto', chunk_size_memo: 'dict | None' = None) -> 'PreparedAmplitudeCache'`
  Evaluate components and the normalization matrix once, from scratch.
- `prepare_from_fixed_normalization(cls, components: 'Sequence[AmplitudeComponent]', *, data: 'Mapping[str, Array]', normalization_weights: 'Array', parameters: 'Sequence[Parameter]', normalization_matrix_fixed: 'Array', component_scales: 'Array', normalize_components: 'bool', compact_data_kernel=None) -> 'PreparedAmplitudeCache'`
  Prepare only dataset amplitudes using an existing model normalization.

---

Docs: `docs/fitting.md`, `docs/dynamics_structure.md`, `docs/performance.md` (caching). Notebooks: `notebooks/tutorials/tutorial_02_first_fit.ipynb`, `notebooks/examples/b2kpipi_toy_fit.ipynb`.
