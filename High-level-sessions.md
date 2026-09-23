# High-level sessions

Composition layers over everything above; see `docs/user_friendly_api.md` "Design principle" for what they intentionally do *not* replace.

### `FitSession`

*Defined in* `dalitzplotfitter.workflow`

```python
FitSession(model: 'object', data: 'PhaseSpaceSample', efficiency: 'object | None' = None, veto: 'object | None' = None, backgrounds: 'tuple[BackgroundSpec | BackgroundCategory, ...]' = (), signal_fraction: 'object | None' = None, extended: 'bool' = False, signal_yield: 'object | None' = None, constraints: 'tuple[object, ...]' = ()) -> None
```

Compose a common single-sample amplitude fit in a few lines.

The likelihood path uses :class:`PreparedAmplitudeCache`: fixed component
dynamics and the fixed normalization matrix are prepared once, while only
components owning floating dynamical parameters are reevaluated during the
fit. Efficiency and veto values are likewise cached on the data and
normalization samples.

**Public methods/properties:**

- `fit(self, start_values: 'Mapping[str, float] | None' = None, *, simplex: 'bool' = False, ncall: 'int | None' = None, strategy: 'int' = 2, hesse: 'bool' = True, tolerance: 'float' = 0.0001, verbose: 'int' = 0, hessian: 'str' = 'numerical', method: 'str' = 'minuit', nesterov_max_iter: 'int' = 1000, nesterov_gtol: 'float' = 0.0001, update_model: 'bool' = False)`
  Fit with ``ncall`` as an approximate limit per optimizer stage.
- `fit_fraction_errors(self, result, *, acceptance_weighted: 'bool' = False) -> 'dict[str, float]'`
  Delta-method standard errors for print_fit_fractions()'s central values.
- `fit_multistart(self, n_starts: 'int' = 20, *, seed: 'int | None' = None, include_default: 'bool' = False, simplex: 'bool' = False, strategy: 'int' = 1, tolerance: 'float' = 0.0001, verbose: 'int' = 0, hessian: 'str' = 'numerical')`
  Fit from `n_starts` randomized initial values, keeping the best result.
- `from_root(cls, model: 'object', file_path: 'str | Path', tree: 'str', *, efficiency: 'object | None' = None, veto: 'object | None' = None, backgrounds: 'Sequence[BackgroundSpec | BackgroundCategory]' = (), signal_fraction: 'object | None' = None, extended: 'bool' = False, signal_yield: 'object | None' = None, constraints: 'Sequence[object]' = (), **root_kwargs) -> 'FitSession'`
  Build a `FitSession` reading its data sample from a ROOT tree.
- `goodness_of_fit_chi2(self, result, x: 'str' = 's13', y: 'str' = 's23', *, bins: 'int' = 25, range: 'tuple[tuple[float, float], tuple[float, float]] | None' = None, folded: 'bool' = False, square_dalitz: 'bool' = False, mother_mass: 'float | None' = None, masses: 'tuple[float, float, float] | None' = None, pair: 'tuple[int, int]' = (0, 1), projection_size: 'int' = 200000, projection_seed: 'int' = 20260901, n_free_parameters: 'int | None' = None) -> 'BinnedChi2Result'`
  Binned Pearson chi2 goodness-of-fit test on the Dalitz plane.
- `goodness_of_fit_projection(self, result, variable: 'str' = 's13', *, bins: 'int' = 60, range: 'tuple[float, float] | None' = None, folded: 'bool' = False, partner_variable: 'str | None' = None, fold_side: 'str' = 'low', projection_size: 'int' = 100000, projection_seed: 'int' = 20260901, n_free_parameters: 'int | None' = None) -> 'BinnedChi2Result'`
  Binned Pearson chi2 goodness-of-fit test on a 1D projection.
- `minimizer(self, *, tolerance: 'float' = 0.0001, verbose: 'int' = 0, hessian: 'str' = 'numerical') -> 'Minimizer'`
  Build a `Minimizer` over `self.objective` and `self.parameters`.
- `parameters(self) -> 'tuple[Parameter, ...]'`
  All fit `Parameter`s from model, yield/fraction, backgrounds, constraints.
- `plot_projection(self, result, variable: 'str' = 's13', *, bins: 'int' = 60, range: 'tuple[float, float] | None' = None, show_components: 'bool' = True, show_pulls: 'bool' = False, log_scale: 'bool' = False, projection_size: 'int' = 100000, projection_seed: 'int' = 20260901, projection_sample: 'PhaseSpaceSample | None' = None, folded: 'bool' = False, partner_variable: 'str | None' = None, fold_side: 'str' = 'low', ax=None)`
  Plot data and a smooth fitted projection.
- `point_to_point_dissimilarity(self, result, *, x: 'str' = 's13', y: 'str' = 's23', sigma_bar: 'float' = 0.01, mc_size: 'int | None' = None, n_permutations: 'int' = 200, seed: 'int' = 20260901, max_total_events: 'int' = 5000, candidate_pool_size: 'int' = 200000) -> 'PointToPointResult'`
  Unbinned point-to-point dissimilarity goodness-of-fit test.
- `print_fit_fractions(self, result, *, acceptance_weighted: 'bool' = False, include_interference: 'bool' = False, precision: 'int' = 3)`
  Print and return per-component fit fractions at `result`'s fitted values.
- `print_result(self, result, *, precision: 'int' = 6) -> 'dict[str, float]'`
  Print validity, NLL and a value/error table, and return `result_values`.
- `report(self, result, *, include_fit_fractions: 'bool' = True, acceptance_weighted_fractions: 'bool' = False, include_correlation: 'bool' = True) -> 'dict[str, object]'`
  Assemble a summary dict of fit results: validity, NLL, EDM, values, errors.
- `result_values(self, result) -> 'dict[str, float]'`
  Map each parameter name to its fitted value (fixed value if not floated).
- `with_background(self, name: 'str', shape: 'object', *, fraction: 'object | None' = None, yield_: 'object | None' = None, normalization_sample: 'PhaseSpaceSample | None' = None, apply_veto: 'bool' = True) -> 'FitSession'`
  Return a copy of this session with a `BackgroundSpec` appended.
- `with_constraint(self, constraint: 'object') -> 'FitSession'`
  Return a copy of this session with `constraint` appended.
- `with_efficiency(self, efficiency: 'object | None') -> 'FitSession'`
  Return a copy of this session with `efficiency` replaced.
- `with_veto(self, veto: 'object | None') -> 'FitSession'`
  Return a copy of this session with `veto` replaced.

### `CPFitSession`

*Defined in* `dalitzplotfitter.cp_workflow`

```python
CPFitSession(plus_model: 'object', minus_model: 'object', plus_data: 'PhaseSpaceSample', minus_data: 'PhaseSpaceSample', plus_efficiency: 'object | None' = None, minus_efficiency: 'object | None' = None, plus_veto: 'object | None' = None, minus_veto: 'object | None' = None, backgrounds: 'tuple[CPBackgroundSpec | CPBackgroundCategory, ...]' = (), signal_fraction: 'object | None' = None, extended: 'bool' = False, signal_yield: 'object | None' = None, constraints: 'tuple[object, ...]' = ()) -> None
```

CPFitSession(plus_model: 'object', minus_model: 'object', plus_data: 'PhaseSpaceSample', minus_data: 'PhaseSpaceSample', plus_efficiency: 'object | None' = None, minus_efficiency: 'object | None' = None, plus_veto: 'object | None' = None, minus_veto: 'object | None' = None, backgrounds: 'tuple[CPBackgroundSpec | CPBackgroundCategory, ...]' = (), signal_fraction: 'object | None' = None, extended: 'bool' = False, signal_yield: 'object | None' = None, constraints: 'tuple[object, ...]' = ())

**Public methods/properties:**

- `fit(self, start_values=None, *, simplex=False, ncall=None, strategy=2, hesse=True, tolerance=0.0001, verbose=0, hessian='numerical', method='minuit', nesterov_max_iter=1000, nesterov_gtol=0.0001, update_model=False)`
  Fit the joint B+/B- likelihood.
- `fit_fraction_errors(self, result, *, acceptance_weighted=False)`
  Delta-method standard errors for print_fit_fractions()'s central values.
- `fit_multistart(self, n_starts=20, *, seed=None, include_default=False, simplex=False, strategy=1, tolerance=0.0001, verbose=0, hessian='numerical')`
  Fit the joint likelihood from multiple random starts, keep the best fit.
- `from_root(cls, plus_model, minus_model, plus_file, plus_tree, minus_file, minus_tree, *, plus_root_kwargs=None, minus_root_kwargs=None, **session_kwargs)`
  Build a CPFitSession, reading plus/minus samples from separate ROOT files.
- `goodness_of_fit_chi2(self, result, x='s13', y='s23', *, charge=None, bins=25, range=None, folded=False, square_dalitz=False, mother_mass=None, masses=None, pair=(0, 1), projection_size=250000, projection_seed=20260901, n_free_parameters=None)`
  Binned Pearson chi2 goodness-of-fit test on the Dalitz plane.
- `goodness_of_fit_projection(self, result, variable='s13', *, charge=None, bins=60, range=None, folded=False, partner_variable=None, fold_side='low', projection_size=250000, projection_seed=20260901, n_free_parameters=None)`
  Binned Pearson chi2 goodness-of-fit test on a 1D projection.
- `minimizer(self, *, tolerance=0.0001, verbose=0, hessian='numerical')`
  Build a Minimizer over the joint objective and this session's parameters.
- `parameters(self)`
  All fit parameters, deduplicated across both models and backgrounds.
- `plot_projection(self, result, variable='s13', *, bins=60, range=None, show_components=True, show_pulls=False, log_scale=False, projection_size=250000, projection_seed=20260901, folded=False, partner_variable=None, fold_side='low', axes=None)`
  Plot smooth B+/B- projections without histogramming quadrature nodes.
- `point_to_point_dissimilarity(self, result, *, charge, x='s13', y='s23', sigma_bar=0.01, mc_size=None, n_permutations=200, seed=20260901, max_total_events=5000, candidate_pool_size=200000)`
  Unbinned point-to-point dissimilarity test for one charge.
- `print_fit_fractions(self, result, *, acceptance_weighted=False, include_interference=False, precision=3)`
  Print and return each charge's per-component fit fractions.
- `print_result(self, result, *, precision=6)`
  Print fitted parameter values/errors and predicted B+/B- charge fractions.
- `report(self, result, *, include_fit_fractions=True, acceptance_weighted_fractions=False, include_correlation=True)`
  Assemble a dict summary of the fit.
- `result_values(self, result)`
  Map each parameter name to its fitted (or fixed) value from a fit result.
- `with_background(self, name, plus_shape, *, minus_shape=None, fraction=None, yield_=None, plus_normalization_sample=None, minus_normalization_sample=None, apply_veto=True)`
  Return a copy with an added charge-aware background component.
- `with_constraint(self, constraint)`
  Return a copy with an added constraint applied to the joint objective.
- `with_efficiency(self, plus_efficiency, minus_efficiency=None)`
  Return a copy with plus/minus efficiencies set, defaulting minus to plus.
- `with_veto(self, plus_veto, minus_veto=None)`
  Return a copy with plus/minus vetoes set, defaulting minus to plus.

### `TimeDependentFitSession`

*Defined in* `dalitzplotfitter.time_dependent_workflow`

```python
TimeDependentFitSession(model: 'DecayModel', data: 'PhaseSpaceSample', times: 'object', tags: 'object', mixing: 'NeutralMesonMixing', abar_model: 'DecayModel | None' = None, efficiency: 'object | None' = None, veto: 'object | None' = None, wrong_tag: 'object' = 0.0, time_range: 'tuple' = (0.0, inf), time_nodes: 'object' = None, time_weights: 'object' = None, time_acceptance: 'object' = None, sigma_t: 'object' = None, constraints: 'tuple[object, ...]' = ()) -> None
```

Signal-only, non-extended time-dependent tagged Dalitz fit session.

A composition layer over ``TimeDependentDalitzNLL``: it builds the single
shared A+Abar ``PreparedAmplitudeCache`` (same final-state coordinates,
same integration sample, per ``docs/time_dependent.md``) and collects fit
parameters from ``model`` (and ``abar_model``, if given) plus ``mixing``.
It does not replace the low-level classes; use them directly for
workflows this session does not cover.

``abar_model`` is optional. When ``None`` (the default, no-direct-CPV
convention used by the Belle-style reproduction in
``notebooks/benchmark/belle_2014_d0_kspipi_time_dependent.ipynb``), the
D0bar amplitude is derived by reflecting ``model``'s own components:
``Abar(s12,s13) = A(s13,s12)``. Pass an independently built
``abar_model`` for direct CP violation; reference phases/scales must be
fixed by the caller to remove unidentifiable directions, exactly as
documented for the low-level classes. Only ``abar_model``'s dynamics and
coefficients are used -- its own ``channel``/``normalization_sample`` are
ignored, since the cache is built once on ``model``'s ``data``/
``normalization_sample`` for both flavours (``__post_init__`` checks that
the two channels at least share daughter masses).

Scope matches ``TimeDependentDalitzNLL`` exactly: signal-only,
non-extended, no backgrounds, no fitted production/tag-count asymmetry.
``plot_time_projection`` overlays each tag's decay-time histogram against
the exact Dalitz-integrated curve (unit acceptance/perfect resolution
only); ``plot_projection`` is the Dalitz-variable analogue, time-integrated
over ``time_range``. See ``docs/time_dependent.md``.

**Public methods/properties:**

- `fit(self, start_values=None, *, simplex: 'bool' = False, ncall=None, strategy: 'int' = 2, hesse: 'bool' = True, tolerance: 'float' = 0.0001, verbose: 'int' = 0, hessian: 'str' = 'numerical', hessian_batch_size: 'int' = 1, method: 'str' = 'minuit', nesterov_max_iter: 'int' = 1000, nesterov_gtol: 'float' = 0.0001, update_model: 'bool' = False)`
  Fit the tagged time-dependent likelihood.
- `fit_fraction_errors(self, result, *, acceptance_weighted: 'bool' = False) -> 'dict[str, float]'`
  Delta-method standard errors for `print_fit_fractions()`'s central values.
- `fit_multistart(self, n_starts: 'int' = 20, *, seed=None, include_default: 'bool' = False, simplex: 'bool' = False, strategy: 'int' = 1, tolerance: 'float' = 0.0001, verbose: 'int' = 0, hessian: 'str' = 'numerical', hessian_batch_size: 'int' = 1)`
  Fit from multiple random starts, keep the best fit.
- `minimizer(self, *, tolerance: 'float' = 0.0001, verbose: 'int' = 0, hessian: 'str' = 'numerical', hessian_batch_size: 'int' = 1) -> 'Minimizer'`
  Build a Minimizer over the (optionally constrained) objective.
- `parameters(self) -> 'tuple[Parameter, ...]'`
  All fit parameters, deduplicated across model(s) and mixing.
- `plot_projection(self, result, variable: 'str' = 's13', *, bins: 'int' = 60, range: 'tuple[float, float] | None' = None, show_pulls: 'bool' = False, log_scale: 'bool' = False, projection_size: 'int' = 100000, projection_seed: 'int' = 20260924, axes=None)`
  Plot each observed tag's Dalitz-variable histogram against the model's time-integrated, tag-conditional prediction, one subplot per tag (D0 | D0bar), matching ``CPFitSession.plot_projection``'s side-by-side layout for its two populations.
- `plot_time_projection(self, result, *, bins: 'int' = 60, range: 'tuple[float, float] | None' = None, curve_points: 'int' = 400, time_unit: 'str' = '', log_scale: 'bool' = False, ax=None)`
  Overlay each tag's observed decay-time histogram against the model's exact Dalitz-integrated prediction.
- `print_fit_fractions(self, result, *, acceptance_weighted: 'bool' = False, include_interference: 'bool' = False, precision: 'int' = 3) -> 'dict[str, float]'`
  Print and return the A-model's (D0's) fit fractions at `result`'s values.
- `print_result(self, result, *, precision: 'int' = 6) -> 'dict[str, float]'`
  Print validity, NLL and a value/error table, and return `result_values`.
- `report(self, result, *, include_fit_fractions: 'bool' = True, acceptance_weighted_fractions: 'bool' = False, include_correlation: 'bool' = True) -> 'dict[str, object]'`
  Assemble a summary dict of fit results: validity, NLL, EDM, values, errors.
- `result_values(self, result) -> 'dict[str, float]'`
  Map each parameter name to its fitted value (fixed value if not floated).
- `with_constraint(self, constraint) -> 'TimeDependentFitSession'`
  Return a copy with an added constraint applied to the objective.
- `with_efficiency(self, efficiency) -> 'TimeDependentFitSession'`
  Return a copy with a data/normalization-sample efficiency set.
- `with_veto(self, veto) -> 'TimeDependentFitSession'`
  Return a copy with a data/normalization-sample veto set.

---

Docs: `docs/user_friendly_api.md`, `docs/time_dependent.md`. Notebooks: `16_user_friendly_quickstart.ipynb`, `17_b2kpipi_cp_user_friendly.ipynb`, `belle_2014_d0_kspipi_time_dependent.ipynb`.
