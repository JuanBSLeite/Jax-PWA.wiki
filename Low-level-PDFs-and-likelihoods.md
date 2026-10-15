# Low-level PDFs and likelihoods

These are what `FitSession`/`CPFitSession` compose automatically; use them directly for custom or CP workflows the convenience layer doesn't cover.

### `SignalPDF`

*Defined in* `jaxpwa.pdf.signal`

```python
SignalPDF(intensity: 'ParametricIntensity', integrator: 'GridIntegrator', efficiency: 'object' = UnityEfficiency(), veto: 'object | None' = None, floor: 'float' = 1e-300) -> None
```

Efficiency-corrected normalized signal density.

An optional veto map is treated as a binary acceptance function and enters
both the event numerator and the normalization integral.

**Public methods/properties:**

- `logpdf(self, data: 'dict[str, Array]', parameters: 'Parameters') -> 'Array'`
  Log-density at `data`, i.e. log(numerator) - log(normalization).
- `normalization(self, parameters: 'Parameters') -> 'Array'`
  Integral of acceptance-weighted intensity over `integrator`'s sample.

### `SCFSignalPDF`

*Defined in* `jaxpwa.pdf.scf_signal`

```python
SCFSignalPDF(intensity: 'ParametricIntensity', integrator: 'GridIntegrator', scf_map: 'SquareDalitzSCFMap', efficiency: 'object' = UnityEfficiency(), veto: 'object | None' = None, floor: 'float' = 1e-300) -> None
```

Normalized signal PDF including correctly reconstructed and SCF events.

The true signal density is ``rho_true = epsilon(phi_true)|A|^2``.  The
correctly reconstructed part stays at the same Dalitz point, while the SCF
part migrates through :class:`SquareDalitzSCFMap`.

If ``veto`` is supplied it is applied in reconstructed coordinates.  Thus
an SCF event that migrates into a vetoed reconstructed bin is rejected.  In
that case the total normalization is recomputed as accepted CR probability
plus accepted migrated-SCF probability rather than assuming full migration
conservation.

**Public methods/properties:**

- `logpdf(self, data: 'dict[str, Array]', parameters: 'Parameters') -> 'Array'`
  Log-density: log(numerator) - log(normalization), floored, -inf if zero.
- `normalization(self, parameters: 'Parameters') -> 'Array'`
  Total normalization: continuous CR integral plus binned migrated-SCF sum.
- `numerator(self, data: 'dict[str, Array]', parameters: 'Parameters') -> 'Array'`
  Reconstructed-space density: correctly reconstructed plus migrated SCF.

### `MultiBackgroundNLL`

*Defined in* `jaxpwa.likelihood.mixture`

```python
MultiBackgroundNLL(signal_density: 'SignalDensity', backgrounds: 'tuple[BackgroundCategory, ...]' = (), signal_fraction: 'object | None' = None, extended: 'bool' = False, signal_yield: 'object | None' = None) -> None
```

Unbinned signal plus arbitrary named background categories.

Non-extended convention
-----------------------
``signal_fraction`` is the total signal fraction.  Background-category
``fraction`` parameters describe the *relative composition of the total
background*.  For ``N`` categories the first ``N-1`` categories carry
fractions and the last category is the remainder.  Thus

``p = f_sig S + (1-f_sig) sum_k w_k B_k`` with ``sum_k w_k = 1``.

Extended convention
-------------------
``signal_yield`` and every category's ``yield_`` are independent expected
yields:

``lambda = N_sig S + sum_k N_k B_k``.

**Public methods/properties:**

- `background_weights(self, parameters: 'Parameters') -> 'Array'`
  Return relative background-category weights summing to one.
- `density(self, parameters: 'Parameters') -> 'Array'`
  Return the per-event mixture density.
- `expected_events(self, parameters: 'Parameters') -> 'Array'`
  Total expected yield (signal + all backgrounds); extended mode only.

### `WeightedUnbinnedNLL`

*Defined in* `jaxpwa.likelihood.weighted`

```python
WeightedUnbinnedNLL(logpdf: 'LogPDF', data: 'dict[str, Array]', weights: 'Array') -> None
```

Weighted objective ``-sum_i w_i log p(x_i)``.

Negative finite weights are permitted, which is useful for sWeight/COW and
other externally weighted objectives. The low-level class defines only the
weighted estimating objective. High-level :class:`jaxpwa.workflow.FitSession`
can apply the fixed-weight Godambe score-outer-product covariance with
``fit(weights=..., covariance="sandwich")`` or the historical squared-weight
Hessian correction with ``covariance="sumw2"`` (``"sweight"`` alias).

A zero-weight event contributes exactly zero, even where ``logpdf`` is
``-inf``. The mask cannot reach inside ``logpdf``'s autodiff, so a gradient
stays finite there only if ``logpdf`` itself uses a safe logarithm
(``log(where(p > 0, p, 1))``), as Jax-PWA's own signal densities do.

### `SquareDalitzNLL`

*Defined in* `jaxpwa.likelihood.square_dalitz`

```python
SquareDalitzNLL(nll: 'object', log_jacobian_sum: 'object') -> None
```

Express a Dalitz-plot NLL as an NLL in Square-Dalitz coordinates.

With every event density written per ``dm' dtheta'`` instead of per
``ds_a ds_b``, each event's density gains the factor ``|J_i|``, so

``NLL_square(theta) = NLL_dalitz(theta) - sum_i w_i log |J_i|``,

where ``w_i`` are the event weights of a weighted (sWeight/COW) NLL and 1
otherwise; ``log_jacobian_sum`` is that precomputed sum. This is exact for
mixtures (signal plus backgrounds, extended or not) as long as every
component density is a Dalitz-plot density, which is the package
convention (Square-Dalitz histogram backgrounds with
``divide_jacobian=True``). The Jacobian does not depend on the fit
parameters, so minimum, Hessian and covariance are those of the wrapped
NLL; only the NLL value changes.

### `square_dalitz_log_jacobian`

*Defined in* `jaxpwa.likelihood.square_dalitz`

```python
square_dalitz_log_jacobian(model, data, *, pair=None) -> 'Array'
```

Per-event ``log |J(m', theta')|`` of ``model``'s Square-Dalitz map.

``|J|`` is the Jacobian of ``(m', theta') -> (s_a, s_b)`` for the ordered
daughter ``pair`` (default: the ``normalization_pair`` of a
``square-dalitz``-normalized model, see :func:`square_dalitz_pair`),
evaluated at the events of ``data`` (a ``PhaseSpaceSample`` or a mapping
with ``s12``, ``s13``, ``s23``). A density in ``(m', theta')`` is the
Dalitz-plot density times ``|J|``. Events on or outside the Square-Dalitz
boundary (within floating-point roundoff) raise ``ValueError``. The
invariants must be finite and the two that define ``(m', theta')``
(``s_ij`` of ``pair`` and ``s_ik``) must lie strictly inside the physical
region; validation happens before the coordinate transform clips its
cosines. The invariant sum is not checked, so stored single-precision
``s12``/``s13``/``s23`` branches are accepted as on the Dalitz path.

### `NeutralMesonMixing`

*Defined in* `jaxpwa.likelihood.time_dependent`

```python
NeutralMesonMixing(x: object = 0.0, y: object = 0.0, tau: object = 0.4103, q_over_p: object = 1.0, phi: object = 0.0) -> None
```

Mixing kernel in the convention of Belle arXiv:1404.2412 Eqs. (1–2).

x and y are fractions, NOT percentages. Time and tau use the same units;
phi is arg(q/p) in radians. We explicitly implement the printed rate's
+Re(C)*sinh(y*t/tau) - Im(C)*sin(x*t/tau) interference convention.
Changing the sign convention for g_minus requires transforming amplitudes
and/or mixing parameters consistently. All fields accept Parameter objects.

**Public methods/properties:**

- `basis(self, time, parameters)`
  Return |g+|², |g-|², Re(g+* g-), Im(g+* g-).
- `integrals(self, time_range, parameters)`
  Exact time integrals for unit acceptance and perfect resolution.
- `parameters(self)`
- `resolved(self, parameters)`
- `valid(self, parameters)`

### `TimeDependentMixtureNLL`

*Defined in* `jaxpwa.likelihood.time_dependent_mixture`

```python
TimeDependentMixtureNLL(signal_density: 'SignalDensity', backgrounds: 'tuple[BackgroundCategory, ...]' = (), signal_fraction: 'object | None' = None, extended: 'bool' = False, signal_yield: 'object | None' = None, tags: object = None, signal_tag_fraction: object = 0.5, signal_validity: object = None) -> None
```

MultiBackgroundNLL with dynamic backgrounds and optional joint tag yields.

In non-extended mode, mixture fractions are conditional on tag (the same
fractions for both tags). Each component integrates to one over Dalitz
and selected observed time for every fixed tag/sigma_t.

In extended mode, yields count BOTH tags: each component is multiplied by
its P(tag), making the intensity normalized over (Dalitz, time, tag).
``signal_validity(parameters)`` guards the signal's physical domain before
evaluating the mixture, so a background cannot mask invalid mixing values.

**Public methods/properties:**

- `density(self, parameters)`
  Return the per-event mixture density.

### `TimeDependentDalitzNLL`

*Defined in* `jaxpwa.likelihood.time_dependent`

```python
TimeDependentDalitzNLL(cache: jaxpwa.amplitude.cache.PreparedAmplitudeCache, n_particle_components: int, times: object, tags: object, mixing: jaxpwa.likelihood.time_dependent.NeutralMesonMixing, efficiency: object = 1.0, wrong_tag: object = 0.0, time_range: tuple = (0.0, inf), time_nodes: object = None, time_weights: object = None, time_acceptance: object = None, sigma_t: object = None) -> None
```

Signal NLL conditional on observed initial-flavour tag and sigma_t.

A single cache contains A components first and Abar components last, all
evaluated at the SAME final-state coordinates and on the SAME integration
sample. ``n_particle_components`` gives the split. Component names must be
unique. The cache's efficiency_normalization includes Dalitz acceptance
and veto; ``efficiency`` supplies matching data-side factors.

tags: +1 = D0, -1 = D0bar. wrong_tag is the posterior probability that the
observed tag is wrong IN THE SELECTED SAMPLE; normalized flavour PDFs are
mixed, not raw rates. It may be scalar or event-wise, fixed or Parameter.

Default: perfect time resolution, unit temporal acceptance, t in [0, inf).
For acceptance or Gaussian sigma_t, supply positive true-time quadrature
nodes/weights approximating integral dt as SUM(weights*f), not mean.
time_acceptance(t, parameters) acts on TRUE time and must factorize from
Dalitz acceptance. sigma_t is fixed, positive, scalar or event-wise.
Gaussian normalization includes the observed time_range (negative measured
times allowed). Quadrature truncation/convergence is the caller's duty.

This is not an extended likelihood or a production/initial-tag asymmetry
measurement. Supply all cache and mixing parameters to Minimizer explicitly;
call cache.check_parameters before fitting separately constructed lists.

**Public methods/properties:**

- `dalitz_density_at_time(self, amplitude_a, amplitude_b, t, parameters, *, efficiency=None)`
  Dalitz densities conditional on observed tag and observed time ``t``.
- `dalitz_integrated_time_pdf(self, times, parameters)`
  Exact, Dalitz-marginalized decay-time density for each observed tag.
- `densities(self, parameters)`
  Joint (Dalitz,time) densities conditional on observed tag, sigma_t.
- `tag_marginal_density(self, amplitude_a, amplitude_b, parameters, *, efficiency=None)`
  Selected, time-integrated Dalitz densities for the two observed tags.

### `CPJointNLL`

*Defined in* `jaxpwa.likelihood.cp`

```python
CPJointNLL(plus_cache: 'PreparedAmplitudeCache', minus_cache: 'PreparedAmplitudeCache', plus_efficiency: 'Array | None' = None, minus_efficiency: 'Array | None' = None, plus_background: 'Array | None' = None, minus_background: 'Array | None' = None, plus_background_normalization: 'Array | float | None' = None, minus_background_normalization: 'Array | float | None' = None, background_categories: 'tuple[CPBackgroundCategory, ...]' = (), signal_fraction: 'object | None' = None, extended: 'bool' = False, signal_yield: 'object | None' = None, background_yield: 'object | None' = None, plus_weights: 'Array | None' = None, minus_weights: 'Array | None' = None) -> None
```

Unbinned likelihood over the joint ``(Dalitz, charge)`` sample space.

The signal density is always normalized jointly over both charges,

``S_q(phi) = eps_q(phi) |A_q(phi)|^2 / (I_+ + I_-)``.

Arbitrary named background categories can be supplied through
``background_categories``.  Each category is also normalized jointly over
charge.  The legacy single-background arguments remain supported.

In extended mode, ``signal_yield`` may be a plain number/``Parameter``
(shared ``N_sig`` for both charges, the historical behaviour) or a
``YieldAsymmetry`` instance parameterizing independent ``N_plus``/
``N_minus`` through a total yield and a yield asymmetry.

``plus_weights``/``minus_weights`` (supplied together) turn the objective
into the signal-only weighted estimating function

``-sum_i w_i log S_+(phi_i) - sum_j w_j log S_-(phi_j)``,

e.g. for sWeight/COW background subtraction. The signal density keeps
the joint charge normalization above, so the charge asymmetry is still
measured through ``I_+``/``I_-``: the weighted B+/B- sums play the role
of the per-charge event counts. Weighted mode is signal-only (no
background, ``signal_fraction`` or extended terms). Events with zero
weight do not contribute, even where the signal density vanishes.

**Public methods/properties:**

- `background_weights(self, parameters: 'Parameters') -> 'Array'`
  Resolve each non-extended background category's relative fraction.
- `charge_probabilities(self, parameters: 'Parameters') -> 'tuple[Array, Array]'`
  The model's predicted (B+, B-) event-count fractions, signal+background.
- `component_densities(self, parameters: 'Parameters')`
  Return unweighted component densities for diagnostics/legacy tests.
- `densities(self, parameters: 'Parameters') -> 'tuple[Array, Array]'`
  Return the (plus, minus) per-event densities the NLL takes the log of.
- `expected_events(self, parameters: 'Parameters') -> 'Array'`
  Total expected events (signal + background) for the extended Poisson term.
- `has_background(self) -> 'bool'`
  Whether any background, legacy or category-based, is configured.
- `has_legacy_background(self) -> 'bool'`
  Whether the legacy plus_background/minus_background arguments are set.
- `signal_log_densities(self, parameters: 'Parameters') -> 'tuple[Array, Array]'`
  Per-event ``(log S_+, log S_-)`` of the jointly normalized signal.
- `weighted(self) -> 'bool'`
  Whether per-event plus_weights/minus_weights are set.

### `YieldAsymmetry`

*Defined in* `jaxpwa.likelihood.cp`

```python
YieldAsymmetry(total: 'object', asymmetry: 'object' = 0.0) -> None
```

Total extended-fit signal yield split into a charge asymmetry.

``total`` (``N_s``) and ``asymmetry`` (the yield asymmetry, distinct from
the coefficient-level ``A_CP`` of ``CPRealImag``) parameterize

``N_plus  = N_s (1 - asymmetry) / 2``
``N_minus = N_s (1 + asymmetry) / 2``,

so ``N_plus + N_minus == N_s`` for any value of ``asymmetry``. ``N_plus``
and ``N_minus`` are literal expected event counts for each charge:
passing a ``YieldAsymmetry`` to ``CPJointNLL.signal_yield`` makes each
charge's signal density its own independently-normalized isobar PDF,
``p_q(phi) = |A_q(phi)|^2 / I_q``, scaled by that charge's own yield. The
two amplitudes ``A_plus``/``A_minus`` are still coherent sums of all
interfering components, so the *shape* of direct CP violation within
each charge's own Dalitz plot is unaffected; what changes is that the
*relative rate* between charges is now set directly by ``asymmetry``
instead of by the amplitude's own ``I_plus``/``I_minus`` (see
``docs/cp_coefficients.md``'s "central invariant" discussion of
``CPJointNLL``'s default joint normalization, which this deliberately
departs from). Passing a plain number/``Parameter`` as
``CPJointNLL.signal_yield`` instead of a ``YieldAsymmetry`` keeps the
historical shared-yield behaviour exactly, where the charge split comes
entirely from ``I_plus``/``I_minus``.

``total`` and ``asymmetry`` may be ordinary numbers or fit ``Parameter``
objects.

**Public methods/properties:**

- `minus(self, parameters: 'Parameters') -> 'Array'`
  Expected B- signal yield, ``N_minus = N_s (1 + asymmetry) / 2``.
- `parameters(self) -> 'tuple[object, ...]'`
  The fit Parameter objects among total/asymmetry, skipping plain numbers.
- `plus(self, parameters: 'Parameters') -> 'Array'`
  Expected B+ signal yield, ``N_plus = N_s (1 - asymmetry) / 2``.

---

Docs: `docs/fitting.md`, `docs/cp_coefficients.md`, `docs/backgrounds_and_vetoes.md`, `docs/scf.md`, `docs/performance.md`, `docs/time_dependent.md`.
