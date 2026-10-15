# Fit parameters and minimization

### `Parameter`

*Defined in* `jaxpwa.fit.parameters`

```python
Parameter(name: 'str', value: 'float', fixed: 'bool' = False, bounds: 'tuple[float | None, float | None] | None' = None, step: 'float | None' = None, kind: 'ParameterKind' = <ParameterKind.OTHER: 'other'>, owner: 'str | None' = None, backend_name: 'str | None' = None) -> None
```

Configuration for one scalar fit parameter.

**Public methods/properties:**

- `coefficient(cls, name: 'str', value: 'float', *, fixed: 'bool' = False, bounds: 'tuple[float | None, float | None] | None' = None, step: 'float | None' = None, owner: 'str | None' = None) -> "'Parameter'"`
  Declare a ``ParameterKind.COEFFICIENT`` parameter.
- `dynamics(cls, name: 'str', value: 'float', *, owner: 'str', backend_name: 'str | None' = None, fixed: 'bool' = False, bounds: 'tuple[float | None, float | None] | None' = None, step: 'float | None' = None) -> "'Parameter'"`
  Declare a dynamical parameter owned by one amplitude component.
- `meson_radius(cls, name: 'str', value: 'float', *, owner: 'str', backend_name: 'str | None' = None, fixed: 'bool' = True, bounds: 'tuple[float | None, float | None] | None' = None, step: 'float | None' = None) -> "'Parameter'"`
  Declare a Blatt-Weisskopf meson radius.
- `resolve(self, values: 'Mapping[str, object] | None' = None)`
  Return the current value from a flat fit-parameter mapping.

### `ParameterKind`

*Defined in* `jaxpwa.fit.parameters`

```python
ParameterKind(*values)
```

Role of a fit parameter inside the model.

### `Minimizer`

*Defined in* `jaxpwa.fit.minimizer`

```python
Minimizer(objective: 'Callable', parameters: 'Sequence[Parameter]', *, errordef: 'float' = 0.5, tolerance: 'float' = 0.0001, verbose: 'int' = 0, hessian: 'str' = 'numerical')
```

Minimize a mapping-based JAX objective with iminuit.

``errordef=0.5`` is the Minuit convention for a negative log-likelihood.
``tolerance`` is passed directly to ``Minuit.tol``. The default ``1e-4``
provides a stricter convergence target than iminuit's generic default while
remaining numerically practical for the amplitude-fit likelihoods used here.

The JAX value-and-gradient program is compiled lazily. It is cached both by
the ``Minimizer`` instance and, while the objective remains alive, across
different Minimizer instances that wrap the same objective and parameter
layout. This means repeated ``FitSession.fit()`` or ``CPFitSession.fit()``
calls reuse the already-compiled XLA executable instead of paying the JIT
cost again.

Value and gradient callbacks share a one-point host cache, so when Minuit
asks for both at identical parameters the expensive device evaluation and
device-to-host synchronization occur only once.

``fit`` exposes Minuit strategies 0, 1 and 2 directly. The historical
project default remains strategy 2 with HESSE enabled; that path keeps the
established two-MIGRAD refinement before HESSE. Strategies 0 and 1 use one
MIGRAD pass, which is useful for faster preliminary fits of large models.

``hessian="jax"`` supplies automatic second derivatives to Minuit, including
its internal HESSE calls during MIGRAD. The default ``"numerical"`` keeps
Minuit's finite differences. JAX Hessians compile lazily. Floating-dynamics
fits evaluate the Hessian one Hessian-vector product at a time. Second-order
differentiability is required.

**Public methods/properties:**

- `check_gradient(self, values: 'Mapping[str, float] | None' = None, *, step_scale: 'float' = 1e-05, relative_floor: 'float' = 1e-12, print_table: 'bool' = True) -> 'GradientCheckResult'`
  Compare the JAX gradient against a central finite-difference gradient.
- `fit(self, start_values: 'Mapping[str, float] | None' = None, *, simplex: 'bool' = False, ncall: 'int | None' = None, strategy: 'int' = 2, hesse: 'bool' = True, method: 'str' = 'minuit', nesterov_max_iter: 'int' = 1000, nesterov_gtol: 'float' = 0.0001)`
  Fit with Minuit or a Nesterov prefit.
- `fit_multistart(self, n_starts: 'int' = 20, *, seed: 'int | None' = None, include_default: 'bool' = False, simplex: 'bool' = False, strategy: 'int' = 1) -> 'MultiStartResult'`
  Run independent minimizations from random starts and refine the best.
- `jax_covariance(self, values: 'Mapping[str, float] | None' = None) -> 'tuple[tuple[str, ...], np.ndarray]'`
  Exact-Hessian covariance from JAX autodiff, without running Minuit's HESSE.
- `jax_hessian(self, values: 'Mapping[str, float] | None' = None) -> 'tuple[tuple[str, ...], np.ndarray]'`
  Exact objective Hessian from the memory-aware JAX backend.
- `random_start(self, *, seed: 'int | None' = None) -> 'dict[str, float]'`
  Draw a random starting point for every free parameter.

### `MultiStartResult`

*Defined in* `jaxpwa.fit.minimizer`

```python
MultiStartResult(best: 'object', results: 'tuple[object, ...]', starts: 'tuple[dict[str, float], ...]') -> None
```

Collection of independent minimizations and the best valid minimum.

**Public methods/properties:**

- `valid_results(self) -> 'tuple[object, ...]'`
  Subset of ``results`` that Minuit marked valid with a finite fval.

### `NesterovResult`

*Defined in* `jaxpwa.fit.nesterov`

```python
NesterovResult(values: 'Mapping[str, float]', fval: 'float', valid: 'bool', status: 'str', converged: 'bool', history: 'tuple[Mapping[str, float], ...]', nfcn: 'int', errors: 'Mapping[str, float]', covariance: 'object' = None, optimizer: 'str' = 'nesterov') -> None
```

Minuit-compatible result returned by a Nesterov-only fit.

**Public methods/properties:**

- `fmin(self)`
  Minuit-``FMin``-like stand-in; ``edm`` is always ``nan`` (no EDM check).

---

Docs: `docs/fitting.md`.
