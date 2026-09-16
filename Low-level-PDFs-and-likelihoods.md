# Low-level PDFs and likelihoods

These are what `FitSession`/`CPFitSession` compose automatically; use them directly for custom or CP workflows the convenience layer doesn't cover.

### `SignalPDF`

*Defined in* `dalitzplotfitter.pdf.signal`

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

*Defined in* `dalitzplotfitter.pdf.scf_signal`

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

*Defined in* `dalitzplotfitter.likelihood.mixture`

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

### `CPJointNLL`

*Defined in* `dalitzplotfitter.likelihood.cp`

```python
CPJointNLL(plus_cache: 'PreparedAmplitudeCache', minus_cache: 'PreparedAmplitudeCache', plus_efficiency: 'Array | None' = None, minus_efficiency: 'Array | None' = None, plus_background: 'Array | None' = None, minus_background: 'Array | None' = None, plus_background_normalization: 'Array | float | None' = None, minus_background_normalization: 'Array | float | None' = None, background_categories: 'tuple[CPBackgroundCategory, ...]' = (), signal_fraction: 'object | None' = None, extended: 'bool' = False, signal_yield: 'object | None' = None, background_yield: 'object | None' = None) -> None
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

### `YieldAsymmetry`

*Defined in* `dalitzplotfitter.likelihood.cp`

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

Docs: `docs/fitting.md`, `docs/cp_coefficients.md`, `docs/backgrounds_and_vetoes.md`, `docs/scf.md`, `docs/performance.md`.
