# Discriminating-variable PDFs and external constraints

### `Gaussian1D`

*Defined in* `dalitzplotfitter.discriminants`

```python
Gaussian1D(mean: 'object', sigma: 'object', low: 'float', high: 'float', floor: 'float' = 1e-300) -> None
```

Gaussian PDF normalized on a finite interval.

### `Exponential1D`

*Defined in* `dalitzplotfitter.discriminants`

```python
Exponential1D(slope: 'object', low: 'float', high: 'float', floor: 'float' = 1e-300) -> None
```

Exponential PDF ``exp(slope*x)`` normalized on a finite interval.

### `Histogram1D`

*Defined in* `dalitzplotfitter.discriminants`

```python
Histogram1D(edges: 'Array', values: 'Array') -> None
```

Piecewise-constant normalized histogram PDF.

### `BreitWigner1D`

*Defined in* `dalitzplotfitter.discriminants`

```python
BreitWigner1D(mean: 'object', width: 'object', low: 'float', high: 'float', floor: 'float' = 1e-300) -> None
```

Constant-width Breit-Wigner PDF normalized on a finite mass interval.

### `LineshapeIntensity1D`

*Defined in* `dalitzplotfitter.discriminants`

```python
LineshapeIntensity1D(lineshape: 'object', context: 'object', low: 'float', high: 'float', quadrature_order: 'int' = 256, floor: 'float' = 1e-300) -> None
```

Normalize the intensity of an existing complex resonance lineshape.

The wrapped lineshape follows ``lineshape(mass, ResonanceContext)`` and the
returned PDF is ``|lineshape(m)|^2`` normalized on ``[low, high]``.
``from_context`` infers the full physical pair-mass interval,
``m1 + m2 <= m <= M_parent - m_bachelor``.

``quadrature_order`` is purely numerical and controls the Gauss--Legendre
normalization grid. For a coherent model with interfering amplitudes,
detector resolution must act on the full coherent intensity rather than on
individual component intensities.

**Public methods/properties:**

- `from_context(cls, lineshape: 'object', context: 'object', *, quadrature_order: 'int' = 256, floor: 'float' = 1e-300, parameters: 'Parameters | None' = None) -> 'LineshapeIntensity1D'`
  Use the full kinematic mass interval encoded by ``ResonanceContext``.
- `normalization(self, parameters: 'Parameters | None' = None) -> 'Array'`
  Integral of ``|lineshape|^2`` over ``[low, high]`` by quadrature.

### `FactorizedDensity`

*Defined in* `dalitzplotfitter.discriminants`

```python
FactorizedDensity(base_density: 'object', observables: 'Mapping[str, Array]', pdfs: 'Mapping[str, object]') -> None
```

Multiply a base event density by independent discriminant PDFs.

### `GaussianConstraint`

*Defined in* `dalitzplotfitter.constraints`

```python
GaussianConstraint(parameter: 'object', mean: 'float', sigma: 'float') -> None
```

Gaussian penalty ``0.5*((x-mu)/sigma)^2`` up to an additive constant.

### `ConstrainedNLL`

*Defined in* `dalitzplotfitter.constraints`

```python
ConstrainedNLL(nll: 'object', *constraints: 'object')
```

Add one or more external constraints to an existing NLL.

---

Docs: `docs/discriminants_and_constraints.md`. Notebooks: `10_b2kpipi_discriminating_variables.ipynb`, `11_b2kpipi_gaussian_constraints.ipynb`.
