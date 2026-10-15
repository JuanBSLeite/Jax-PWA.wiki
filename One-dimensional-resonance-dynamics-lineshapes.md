# One-dimensional resonance dynamics (lineshapes)

Each is passed as `Resonance(..., lineshape=...)`; all implement `lineshape(mass, context)`.

### `SympyLineshape`

*Defined in* `jaxpwa.dynamics.lineshape.sympy`

```python
SympyLineshape(expression, *, mass_symbol, parameters: 'Mapping | None' = None, context_symbols: 'Mapping | None' = None, complex_domain: 'bool' = False)
```

Optional scalar expression implementing ``lineshape(mass, context)``.

``parameters`` maps actual SymPy Symbols to numerical constants or existing
``Parameter.dynamics`` declarations. ``context_symbols`` maps Symbols to
ResonanceContext field names (including ``daughter_masses[0]`` and ``[1]``).
Every free symbol must have exactly one binding. ``mass_symbol`` may be
absent from a constant expression; other unused bindings are rejected.

The expression is compiled once with SymPy's JAX backend. Resolution keeps
the kernel and only replaces numerical arguments, preserving autodiff and
the existing amplitude cache's parameter discovery. No SymPy operation runs
inside the numerical kernel. Parameters remain real scalar fit variables.

By default, roots/logarithms have JAX's real-input domain. Set
``complex_domain=True`` to evaluate arguments as complex numbers, using
principal complex branches (this does not select a physics Riemann sheet).
Piecewise, matrices, unevaluated derivatives/integrals and arbitrary symbolic
functions are intentionally unsupported. Inputs are trusted Python SymPy
expressions; strings are never parsed or evaluated.

Masses/widths are in GeV, with any additional units supplied consistently by
the user. This expression supplies only the lineshape, not the external
angular/barrier factors supplied by ResonanceAmplitude.

**Public methods/properties:**

- `context_symbols(self) -> 'dict'`
  A copy of the symbols bound to ResonanceContext fields (e.g. pole_mass).
- `from_spec(cls, spec: 'Mapping', *, parameter_registry: 'Mapping | None' = None)`
  Reconstruct allowed expression nodes, without eval or text parsing.
- `parameters(self) -> 'dict'`
  A copy of the explicit bindings, understood by model discovery.
- `resolve(self, values=None)`
  Bind current fit values without rebuilding or modifying the kernel.
- `to_spec(self) -> 'dict'`
  Return a JSON-compatible, versioned expression/binding specification.

### `RelativisticBreitWigner`

*Defined in* `jaxpwa.dynamics.lineshape.relativistic_breit_wigner`

```python
RelativisticBreitWigner() -> None
```

Relativistic Breit-Wigner lineshape with running width.

### `Pole`

*Defined in* `jaxpwa.dynamics.lineshape.pole`

```python
Pole() -> None
```

Simple fixed-width pole in m (Laura++ Eq. 37).

### `SigmaPole`

*Defined in* `jaxpwa.dynamics.lineshape.pole`

```python
SigmaPole() -> None
```

The simple ``f0(500)`` pole used by the LHCb isobar model.

The convention in the paper is ``sqrt(s_sigma) = m_sigma - i Gamma_sigma``
and ``A_sigma(m) = 1 / (s_sigma - m**2)``.  In particular, the width is
not divided by two here.

### `GounarisSakurai`

*Defined in* `jaxpwa.dynamics.lineshape.gounaris_sakurai`

```python
GounarisSakurai() -> None
```

Laura++ Gounaris-Sakurai lineshape for rho -> pi pi.

### `RhoOmegaMixing`

*Defined in* `jaxpwa.dynamics.lineshape.rho_omega`

```python
RhoOmegaMixing(component: 'str' = 'rho', rho_mass: 'float | None' = None, rho_width: 'float | None' = None, omega_mass: 'float | None' = None, omega_width: 'float | None' = None, mixing_delta: 'float' = 0.00215) -> None
```

Effective rho or omega line shape from the paper's Eq. (15).

The full mixed amplitude is

``Rrho * (1 + Romega * Delta * zeta) / (1 - Delta**2 * Rrho * Romega)``.

For fit fractions the paper separates it into two effective shapes.  This
class returns ``Rrho / denominator`` for ``component='rho'`` and
``Delta * Rrho * Romega / denominator`` for ``component='omega'``.  The
published Cartesian coefficients then multiply the two shapes separately.

Masses and widths left at ``None`` (default) are the PDG values of
``rho(770)0`` and ``omega(782)`` from the ``particle`` package; pass them
explicitly to reproduce a publication that used other values.

### `PipiKKRescattering`

*Defined in* `jaxpwa.dynamics.lineshape.pipi_kk_rescattering`

```python
PipiKKRescattering(mass_min: 'float' = 1.0, mass_max: 'float' = 1.5, delta_pipi_squared: 'float' = 1.0, delta_kk_squared: 'float' = 1.0, kaon_mass: 'float | None' = None, epsilon1: 'float' = 2.4, epsilon2: 'float' = -5.5, m_prime: 'float' = 1.5, m_f: 'float' = 1.32, m_s: 'float' = 0.92, c0: 'float' = 1.3, convention: 'str' = 'paper') -> None
```

LHCb's phenomenological pi-pi to K-Kbar S-wave amplitude.

The shape follows Eqs. (17)--(21) of Phys. Rev. D 101, 012006.  It is
defined only in the 1.0--1.5 GeV mass window used by the isobar fit and is
zero outside that window.

``convention='laura'`` uses the source factor in ``m**2`` and the
overall phase ``i`` of Laura++ 3.8 ``LauRescatteringRes::amplitude``.
The default ``'paper'`` retains the literal printed Eqs. (17)--(21).
In either convention the explicit mass window is retained; Laura++ itself
starts at the KK threshold, so set mass_min accordingly to reproduce it.
The delta_*_squared parameters denote the source denominators: they have
units GeV for 'paper' and GeV**2 (lambda**2) for 'laura'.

Within the default 1.0--1.5 GeV window this reproduces
``LauRescatteringRes::amplitude`` (Laura++ 3.8) to float64 precision
(checked against a literal line-by-line port, see
``docs/reviews/20260914_pipi_kk_rescattering.md``). ``convention='laura'``
additionally reproduces two of its behaviours that only matter outside
that window and are therefore invisible at the defaults: the eta0=1
override below the 2*kaon_mass threshold and above ``m_prime`` (Laura++
forces the inelasticity to zero there rather than trusting the continued
formula), and safe handling of the eta0/cot(delta0) denominators that
vanish exactly at ``m == 2*kaon_mass`` (Laura++'s own C++ produces NaN at
that single point via ``0.0 * cos(NaN)``; this returns the well-defined
zero that the formula's two-sided limit gives instead -- a deliberate,
justified deviation at one measure-zero point, not a physics difference).
The ``'paper'`` convention keeps the same safe denominators (avoiding the
NaN is not convention-specific) but does not apply the eta0=1 override,
since that is a Laura++ implementation choice absent from the printed
equations.

``kaon_mass=None`` (default) takes the charged-kaon mass from the PDG
table of the ``particle`` package, as Laura++ does with
``LauConstants::mK``.

### `Flatte`

*Defined in* `jaxpwa.dynamics.lineshape.flatte`

```python
Flatte(g1: 'float', g2: 'float', channel1: 'tuple[tuple[float, float], tuple[float, float]]', channel2: 'tuple[tuple[float, float], tuple[float, float]]', adler_zero: 'float | None' = None) -> None
```

Laura++ coupled two-channel Flatte lineshape.

The preset constructors take their final-state masses from the PDG table
of the ``particle`` package.

**Public methods/properties:**

- `a0_980_charged(cls)`
  Build the charged a0(980) Flatte with Laura++ default couplings.
- `a0_980_neutral(cls)`
  Build the neutral a0(980) Flatte with Laura++ default couplings.
- `f0_980(cls)`
  Build the f0(980) Flatte with default BES couplings (pipi/KK channels).
- `k0star_1430_charged(cls)`
  Build the charged K*(1430) Flatte with Laura++ default couplings.
- `k0star_1430_neutral(cls)`
  Build the neutral K0*(1430) Flatte with Laura++ default couplings.
- `widths(self, mass, context: 'ResonanceContext')`
  Return the (gamma1, gamma2) coupled-channel widths at each mass.

### `BaBarFlatte`

*Defined in* `jaxpwa.dynamics.lineshape.babar_flatte`

```python
BaBarFlatte(g_pi: 'float' = 0.165, g_k: 'float' = 0.69465, mpi0: 'float | None' = None, mpip: 'float | None' = None, mkp: 'float | None' = None, mk0: 'float | None' = None) -> None
```

Flatte form used in BaBar B± -> K± pi∓ pi± (arXiv:0803.4451).

The paper uses

``Gamma_pipi = g_pi * [1/3 rho(pi0 pi0) + 2/3 rho(pi+ pi-)]``
``Gamma_KK   = g_K  * [1/2 rho(K+ K-) + 1/2 rho(K0 K0)]``

with ``rho(h h) = sqrt(1 - 4 m_h^2 / m^2)`` analytically continued below
threshold. The defaults are the BES couplings used by BaBar,
``g_pi = 0.165 GeV`` and ``g_K = 4.21*g_pi``. Daughter masses left at
``None`` (default) are taken from the PDG table of the ``particle``
package.

**Public methods/properties:**

- `widths(self, mass)`
  Return the (Gamma_pipi, Gamma_KK) coupled-channel widths at each mass.

### `LASS`

*Defined in* `jaxpwa.dynamics.lineshape.lass`

```python
LASS(scattering_length: 'float' = 2.07, effective_range: 'float' = 3.32, cutoff: 'float | None' = 1.8, mode: 'str' = 'full') -> None
```

Laura++ K-pi S-wave: effective range plus K0*(1430).

**Public methods/properties:**

- `terms(self, mass, context: 'ResonanceContext')`
  Return the (nonresonant, resonant) LASS amplitude terms at each mass.

### `KMatrix`

*Defined in* `jaxpwa.dynamics.lineshape.kmatrix`

```python
KMatrix(betas: 'tuple[object, object, object, object, object]' = ((1+0j), 0j, 0j, 0j, 0j), f_prod: 'tuple[object, object, object, object, object]' = (0j, 0j, 0j, 0j, 0j), s0_prod: 'object' = -3.0, pion_mass: 'float | None' = None, kaon_mass: 'float | None' = None, eta_mass: 'float | None' = None, eta_prime_mass: 'float | None' = None) -> None
```

**Public methods/properties:**

- `amplitude_vector(self, mass)`
  Return the full five-channel amplitude vector F = (I - i K rho)^-1 P.
- `evaluate_prepared(self, mass, response_row, context=None)`
  Evaluate the pi-pi production amplitude from a prepared response.
- `phase_space(self, mass)`
  Return the five-channel phase-space vector rho(s) at each mass.
- `prepare_mass(self, mass, context=None)`
  Prepare the fixed pi-pi response needed by the observed channel.
- `production_vector(self, mass)`
  Return the five-channel production vector P(s) (pole + slowly-varying).
- `s_matrix(self, mass)`
  Return the unitary 5x5 S-matrix, S = I + 2i*sqrt(rho) T sqrt(rho).
- `scattering_amplitude(self, mass)`
  Return the 5x5 complex T-matrix, T = (I - i K rho)^-1 K, at each mass.
- `scattering_matrix(self, mass)`
  Return the 5x5 real scattering K-matrix at each mass.

### `QMI`

*Defined in* `jaxpwa.dynamics.lineshape.qmi`

```python
QMI(knots: 'tuple[float, ...]', magnitudes: 'tuple[object, ...] | None' = None, phases: 'tuple[object, ...] | None' = None, interpolation: 'str' = 'linear', real_parts: 'tuple[object, ...] | None' = None, imaginary_parts: 'tuple[object, ...] | None' = None) -> None
```

Scalar amplitude with interpolation or constant mass bins.

With ``interpolation="none"``, ``knots`` are bin edges and each
parameter array has ``len(knots)-1`` entries. Bins are left-closed,
right-open, with the final edge in the last bin. Outside the supplied
range the endpoint bin value is held constant, as for interpolated QMI.

**Public methods/properties:**

- `evaluate_prepared(self, mass, prepared_index, context: 'ResonanceContext')`
  Evaluate the complex amplitude from a cached knot interval/fraction.
- `interpolated_cartesian(self, mass)`
  Return the interpolated (real, imaginary) amplitude parts at each mass.
- `interpolated_magnitude_phase(self, mass)`
  Return the interpolated (magnitude, phase) of the amplitude at each mass.
- `parameterization(self) -> 'str'`
  Whether knots are "cartesian" (real/imag) or "polar" (magnitude/phase).
- `prepare_mass(self, mass, context: 'ResonanceContext')`
  Cache the fixed knot interval and interpolation fraction.
- `prepared_mass_is_self_contained(self) -> 'bool'`
  Prepared QMI data no longer need the resonance-mass array.
- `size(self) -> 'int'`
  Number of mass knots (bin edges for interpolation="none").
- `smoothness_constraint(self, strength=0.0, *, weights=None)`
  Build an optional complex-knot curvature penalty for any interpolation.

### `Rescattering2`

*Defined in* `jaxpwa.dynamics.lineshape.rescattering2`

```python
Rescattering2(B1: 'object' = 23.6, B2: 'object' = 29.4, B3: 'object' = 0.6, C1: 'object' = 34.39, C2: 'object' = 4.4, C3: 'object' = -32.9, C4: 'object' = -16.0, C5: 'object' = 7.4, D0: 'object' = 0.59, D1: 'object' = -0.38, D2: 'object' = 0.12, D3: 'object' = -0.09, F1: 'object' = -0.043, F2: 'object' = -0.008, F3: 'object' = -0.028, F4: 'object' = 0.026, lambda_scale: 'float' = 1.0, kaon_mass: 'float | None' = None, transition_mass: 'float' = 1.47, maximum_mass: 'float' = 2.0, threshold_phase_degrees: 'float' = 226.5) -> None
```

Port of the Laura++ LauRescattering2Res alternative rescattering model.

The amplitude is

    A(m) = g_00(m) exp(i phi_00(m)) / (1 + m^2/Lambda^2),

with separate Chebyshev expansions below and above 1.47 GeV, and
g_00(m) = 0 below the charged-kaon threshold 2*m_K (``LauRescattering2Res::
resAmp`` sets ``mag = 0`` there). The Chebyshev coefficients B/C/D/F are
evaluated in degrees, exactly as in the Laura++ source; the whole phase
phi_00(m) is converted to radians once, after evaluation, matching
``resAmp``'s ``phi00(...) * pi/180``. The default coefficients are those
hard-coded in Laura++, including the ``1/(1+m^2/Lambda^2)`` suppression
with ``Lambda = 1`` GeV. The first interval starts at the charged-kaon
threshold, 2*m_K, and the second ends at 2.0 GeV. ``kaon_mass=None``
(default) takes the charged-kaon mass from the PDG table of the
``particle`` package.

The Laura++ source appears to contain a typo in initialise(): C0 and F0
are formed from phi00(sqr_tmax[1]*sqr_tmax[1], 1) and
g00(sqr_tmax[1]*sqr_tmax[1], 1), even though sqr_tmax stores masses and
resAmp passes mass (not mass squared) to phi00/g00. Here we use the
dimensionally and internally consistent transition mass itself, 1.47 GeV.
This also makes the two Chebyshev regions continuous at the transition,
which the literal squared-mass anchor does not.

**Public methods/properties:**

- `magnitude(self, mass)`
  Return the signed Laura++ function g_00(m).
- `phase(self, mass)`
  Return the Laura++ phase phi_00(m), in radians.
- `threshold_mass(self) -> 'float'`
  Charged-kaon threshold, 2*kaon_mass, below which the amplitude is zero.

---

Docs: `docs/lineshapes.md` (formulas + references). Notebooks: `notebooks/tutorials/tutorial_25_rescattering2.ipynb`
