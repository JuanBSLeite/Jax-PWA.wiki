# Delta-method error propagation

### `delta_method_jacobian`

*Defined in* `dalitzplotfitter.observables.errors`

```python
delta_method_jacobian(function: 'Callable[[Mapping[str, object]], Array]', values: 'Mapping[str, object]', parameter_names: 'Sequence[str]') -> 'Array'
```

Jacobian of ``function(values)`` with respect to ``parameter_names``.

``function`` must be a pure-JAX function of the full parameter mapping
(for example ``PreparedAmplitudeCache.fit_fractions`` or
``interference_fractions``, or any other JAX-differentiable quantity
derived from postfit parameter values), differentiated exactly via
reverse-mode autodiff rather than a finite-difference approximation.

``values`` is the point at which to differentiate -- ordinarily the
postfit values for every parameter, fixed and floating alike (e.g. from
``FitSession.result_values``/``CPFitSession.result_values``).
``parameter_names`` selects which entries of ``values`` are treated as
variable; ordinarily the floating (non-fixed) fit parameters only, since
a fixed parameter carries no uncertainty and so contributes nothing to
propagated covariance regardless of ``function``'s sensitivity to it.

One ``jax.vjp`` linearization pass computes the primal output and a
reusable backward function; one cotangent-basis row is pulled through it
per *output* entry, in an ordinary Python loop rather than
``jax.jacrev``'s default ``vmap``-batched sweep over every row at once.
For a function like ``fit_fractions`` -- few outputs (one per component),
but a normalization-matrix computation over a large sample that a
reverse pass touches for every floating dynamics parameter (e.g. every
QMI knot) -- that batching multiplies an already sizeable per-row
intermediate by the output count *simultaneously*, which is what was
driving this into GPU out-of-memory territory before the loop replaced
it: each iteration's temporaries are freed before the next one starts,
so peak memory stays at one row's cost regardless of how many outputs
``function`` has, at the cost of ``len(output)`` sequential backward
passes instead of one vectorized one -- the right trade whenever, as
here, outputs are few and each backward pass is comparatively heavy.

### `delta_method_covariance`

*Defined in* `dalitzplotfitter.observables.errors`

```python
delta_method_covariance(function: 'Callable[[Mapping[str, object]], Array]', values: 'Mapping[str, object]', parameter_names: 'Sequence[str]', covariance: 'object') -> 'Array'
```

Propagate a postfit ``covariance`` through ``function`` via the delta method.

Returns ``J @ C @ J.T``, where ``J`` is the autodiff Jacobian of
``function`` with respect to ``parameter_names`` (see
``delta_method_jacobian``) and ``C`` is ``covariance`` restricted to
``parameter_names`` -- typically an ``iminuit`` postfit covariance
matrix (e.g. ``result.covariance`` from ``Minimizer.fit``), or any
array/object satisfying the same interface, see
``delta_method_jacobian``. The off-diagonal entries of the returned
matrix are the propagated covariances between the components of
``function``'s output, e.g. between two fit fractions or between the
same fit fraction computed for two different charges that share fit
parameters.

### `delta_method_errors`

*Defined in* `dalitzplotfitter.observables.errors`

```python
delta_method_errors(function: 'Callable[[Mapping[str, object]], Array]', values: 'Mapping[str, object]', parameter_names: 'Sequence[str]', covariance: 'object') -> 'Array'
```

Delta-method standard errors: ``sqrt(diag(delta_method_covariance(...)))``.

This is a linear (Gaussian) error-propagation approximation, the same
one implicit in Minuit's HESSE errors themselves; it can understate the
true uncertainty for quantities that are strongly nonlinear in the fit
parameters near the postfit point, or that sit close to a hard boundary
(e.g. a fit fraction near zero).

---

General-purpose linear (Gaussian) error propagation for any JAX-differentiable
quantity derived from postfit parameter values -- not just fit fractions,
though `DecayModel.fit_fraction_errors`/`FitSession.fit_fraction_errors`/
`CPFitSession.fit_fraction_errors` are the built-in convenience wrappers for
that specific case (`CPFitSession`'s propagates the *joint* B+/B- covariance
in one Jacobian, since the two charges share almost every fit parameter, and
returns the correct cross-term-aware error for the mean fraction too). This
is the same linear approximation implicit in Minuit's own HESSE errors, and
can accept either a Minuit-style name-indexable covariance or a plain dense
array already ordered like the requested parameter names. Docs:
`docs/fitting.md` ("Fit fractions"), `docs/cp_coefficients.md`.
