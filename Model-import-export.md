# Model import/export

### `export_model`

*Defined in* `dalitzplotfitter.io.model`

```python
export_model(model: 'DecayModel', path: 'str | Path') -> 'None'
```

Write ``model_to_spec(model)`` to ``path`` as JSON.

``model`` may also be a ``FitSession``; see ``model_to_spec``.

### `import_model`

*Defined in* `dalitzplotfitter.io.model`

```python
import_model(path: 'str | Path', *, parameter_registry: 'dict[str, Parameter] | None' = None) -> 'DecayModel'
```

Read a ``DecayModel`` back from a file written by ``export_model``.

### `model_to_spec`

*Defined in* `dalitzplotfitter.io.model`

```python
model_to_spec(model: 'DecayModel') -> 'dict'
```

Return a JSON-compatible specification of ``model``'s topology and parameters.

``model`` may also be a ``FitSession`` (its ``.model`` is exported; the
session's data/efficiency/veto/backgrounds/constraints are not part of
the specification, see the module docstring).

Raises ``ValueError`` if the model uses ``normalization_method="toy-mc"``,
since its external ``normalization_sample`` cannot be recovered from the
specification; see the module docstring.

### `model_from_spec`

*Defined in* `dalitzplotfitter.io.model`

```python
model_from_spec(spec: 'Mapping', *, parameter_registry: 'dict[str, Parameter] | None' = None) -> 'DecayModel'
```

Reconstruct a ``DecayModel`` from a specification made by ``model_to_spec``.

An optional ``{parameter.name: Parameter}`` registry preserves identity
for parameters also shared with other models/components; conflicting
definitions raise ``ValueError``. When given, ``parameter_registry`` is
mutated in place with every parameter declared in ``spec`` -- pass the
same dict to a later ``model_from_spec``/``cp_models_from_spec`` call to
thread shared parameter identity across several models.

### `export_cp_models`

*Defined in* `dalitzplotfitter.io.model`

```python
export_cp_models(source: 'object', path: 'str | Path', minus_model: 'object | None' = None) -> 'None'
```

Write ``cp_models_to_spec(source, minus_model)`` to ``path`` as JSON.

### `import_cp_models`

*Defined in* `dalitzplotfitter.io.model`

```python
import_cp_models(path: 'str | Path', *, parameter_registry: 'dict[str, Parameter] | None' = None) -> 'tuple[DecayModel, DecayModel]'
```

Read a ``(plus_model, minus_model)`` pair back from ``export_cp_models``.

### `cp_models_to_spec`

*Defined in* `dalitzplotfitter.io.model`

```python
cp_models_to_spec(source: 'object', minus_model: 'object | None' = None) -> 'dict'
```

Return a joint specification for a B+/B- model pair.

Call either as ``cp_models_to_spec(plus_model, minus_model)`` with two
``DecayModel`` instances, or ``cp_models_to_spec(session)`` with a
``CPFitSession`` (its ``.plus_model``/``.minus_model`` are used). The two
models are encoded with one shared parameter registry, so a coefficient
reused between charges via ``CPRealImag.for_charge`` round-trips back to
the same object through ``cp_models_from_spec``.

As with ``model_to_spec``, only the two amplitude models are captured --
the session's data/efficiency/veto/backgrounds/constraints are not.

### `cp_models_from_spec`

*Defined in* `dalitzplotfitter.io.model`

```python
cp_models_from_spec(spec: 'Mapping', *, parameter_registry: 'dict[str, Parameter] | None' = None) -> 'tuple[DecayModel, DecayModel]'
```

Reconstruct a ``(plus_model, minus_model)`` pair from ``cp_models_to_spec``.

### `model_with_fitted_values`

*Defined in* `dalitzplotfitter.io.model`

```python
model_with_fitted_values(source: 'object', values: 'Mapping[str, float]', *, fix: 'bool' = False) -> 'DecayModel'
```

Return a new ``DecayModel`` with every ``Parameter.value`` taken from ``values``.

``source`` may be a ``DecayModel`` or a ``FitSession`` (its ``.model`` is
used). ``values`` is typically ``session.result_values(result)`` (or
``dict(result.values)`` from a raw Minuit result): a ``{parameter.name:
float}`` mapping. This is the supported way to "bake in" a fit result
before exporting -- see the module docstring for why ``export_model``
alone does not pick up fitted values automatically. Parameters whose name
is not in ``values`` are left unchanged; a name in ``values`` that no
parameter has is silently ignored.

Pass ``fix=True`` to additionally mark every updated parameter as
``fixed=True`` in the returned model, e.g. to export a frozen snapshot of
a best fit that can only be re-evaluated, not re-fitted.

### `cp_models_with_fitted_values`

*Defined in* `dalitzplotfitter.io.model`

```python
cp_models_with_fitted_values(source: 'object', values: 'Mapping[str, float]', minus_model: 'object | None' = None, *, fix: 'bool' = False) -> 'tuple[DecayModel, DecayModel]'
```

Like ``model_with_fitted_values``, for a B+/B- model pair.

Call either as ``cp_models_with_fitted_values(plus_model, values,
minus_model)`` or ``cp_models_with_fitted_values(session, values)`` with a
``CPFitSession`` (its ``.plus_model``/``.minus_model`` are used). A
coefficient shared between the two charges (e.g. via
``CPRealImag.for_charge``) keeps that sharing in the returned models: it
appears once per model in the specification, and the same ``values``
entry updates both occurrences consistently.

---

`FitSession.fit(update_model=True)`/`CPFitSession.fit(update_model=True)` call these
automatically, returning `(result, updated_model)`/`(result, plus_model, minus_model)` instead of
plain `result` (default `False`, existing callers are unaffected).

Only the built-in dalitzplotfitter component/plugin classes (`Resonance`/`NonResonant`/
`DalitzAmplitude`, every lineshape and angular model, `RealImag`/`CPRealImag`, `QMI2D`) round-trip;
a custom plugin needs its own `to_spec`/`from_spec` pair, as `SympyLineshape` already provides.
`normalization_method="toy-mc"` is not supported, since its external `normalization_sample` is not
part of the specification. None of these capture a session's `data`/`efficiency`/`veto`/
`backgrounds`/`constraints` -- only the amplitude model(s). Docs: `docs/model_io.md`.
