# Discriminating-variable PDFs and external constraints

### `Gaussian1D`

*Defined in* `jaxpwa.discriminants`

```python
Gaussian1D(mean: 'object', sigma: 'object', low: 'float', high: 'float', floor: 'float' = 1e-300) -> None
```

Gaussian PDF normalized on a finite interval.

### `Exponential1D`

*Defined in* `jaxpwa.discriminants`

```python
Exponential1D(slope: 'object', low: 'float', high: 'float', floor: 'float' = 1e-300) -> None
```

Exponential PDF ``exp(slope*x)`` normalized on a finite interval.

### `Chebyshev1D`

*Defined in* `jaxpwa.discriminants`

```python
Chebyshev1D(coefficients: 'tuple', low: 'float', high: 'float', floor: 'float' = 1e-300) -> None
```

Chebyshev-polynomial PDF normalized on a finite interval.

``f(x) ∝ 1 + sum_k c_k T_k(t)`` with ``t = (2x - low - high)/(high - low)``
in ``[-1, 1]`` and ``k = 1..len(coefficients)`` (the ``RooChebychev``
convention). The normalization is closed-form, ``int T_k dt = 0`` for odd
``k`` and ``2/(1-k^2)`` for even ``k``. The polynomial is not positive by
construction: coefficients that make it negative anywhere on the support
return NaN everywhere, rejecting that parameter point even in a mixture. Clipping
a negative polynomial would invalidate its analytic normalization.
Coefficients may be numbers or fit ``Parameter`` objects.

### `CrystalBall1D`

*Defined in* `jaxpwa.discriminants`

```python
CrystalBall1D(mean: 'object', sigma: 'object', alpha: 'object', n: 'object', low: 'float', high: 'float', floor: 'float' = 1e-300) -> None
```

Crystal Ball PDF normalized on a finite interval.

Follows the standard convention (matching ``scipy.stats.crystalball``):
a Gaussian core for ``z = (x-mean)/sigma >= -alpha`` and a power-law tail
on the left, ``alpha > 0`` and ``n > 1``. A negative ``alpha`` puts the
tail on the right instead (the RooFit ``RooCBShape`` / LHCb convention
in which the sign of ``alpha`` selects the side): the density is then
the mirror image ``z -> -z`` with ``|alpha|``. Normalization is closed-form —
the Gaussian half via ``erf`` and the power-law half via its elementary
antiderivative — rather than numerical quadrature, so it stays cheap
under a JAX-compiled unbinned likelihood with many events.

### `SumPDF1D`

*Defined in* `jaxpwa.discriminants`

```python
SumPDF1D(pdfs: 'tuple', fractions: 'tuple') -> None
```

Sum of normalized 1D PDFs with recursive fractions.

For components ``p_1..p_k`` and fractions ``f_1..f_{k-1}``,

``P = f_1 p_1 + (1-f_1) f_2 p_2 + ... + (1-f_1)...(1-f_{k-1}) p_k``

(the RooFit ``RooAddPdf`` recursive convention), so ``P`` integrates to
one whenever every component does and each ``f_i`` lies in ``[0, 1]``.
E.g. the LHCb B -> hhh signal model ``fG G + (1-fG) fCB CB1 +
(1-fG)(1-fCB) CB2`` is ``SumPDF1D((G, CB1, CB2), (fG, fCB))``. Fractions
may be numbers or fit ``Parameter`` objects.

### `Histogram1D`

*Defined in* `jaxpwa.discriminants`

```python
Histogram1D(edges: 'Array', values: 'Array') -> None
```

Piecewise-constant normalized histogram PDF.

### `BreitWigner1D`

*Defined in* `jaxpwa.discriminants`

```python
BreitWigner1D(mean: 'object', width: 'object', low: 'float', high: 'float', floor: 'float' = 1e-300) -> None
```

Constant-width Breit-Wigner PDF normalized on a finite mass interval.

### `LineshapeIntensity1D`

*Defined in* `jaxpwa.discriminants`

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

*Defined in* `jaxpwa.discriminants`

```python
FactorizedDensity(base_density: 'object', observables: 'Mapping[str, Array]', pdfs: 'Mapping[str, object]') -> None
```

Multiply a base event density by independent discriminant PDFs.

### `GaussianConstraint`

*Defined in* `jaxpwa.constraints`

```python
GaussianConstraint(parameter: 'object', mean: 'float', sigma: 'float') -> None
```

Gaussian penalty ``0.5*((x-mu)/sigma)^2`` up to an additive constant.

### `QMISmoothnessConstraint`

*Defined in* `jaxpwa.constraints`

```python
QMISmoothnessConstraint(qmi: 'QMI', strength: 'float' = 0.0, weights: 'tuple[float, ...] | None' = None) -> None
```

Optional discrete curvature penalty on complex 1D QMI knot values.

For ``s_i = knots[i]**2``, ``h_i = s[i+1] - s[i]`` and complex
slopes ``d_i = (q[i+1] - q[i]) / h_i``, add to the *total* NLL::

    strength * sum(weights[i] * 2 * abs(d[i+1] - d[i])**2
                   / (h[i+1] + h[i]))

``weights`` has one nonnegative entry per interior knot, defaulting to
one. A zero disables that entire three-knot stencil. Two knots have no
interior curvature and give zero. This is a discrete approximation to
integrated squared curvature in s, NOT the integral of the interpolant's
squared second derivative (which would be unsuitable for linear QMI).
It is identical for all interpolation modes and evaluates polar nodes
as ``magnitude * exp(1j * phase)`` before differencing.

Strength is a fixed hyperparameter, never a fit Parameter. No factor of
1/2, division by event count, or amplitude normalization is implicit.
The raw penalty has units of amplitude squared / GeV**6 for GeV knots.
Choose a fixed QMI scale convention before using it: a freely rescalable
or dynamically unit-normalized QMI could otherwise evade the penalty by
shrinking its raw nodes. It does not modify the amplitude or PDF itself.

### `ConstrainedNLL`

*Defined in* `jaxpwa.constraints`

```python
ConstrainedNLL(nll: 'object', *constraints: 'object')
```

Add one or more external constraints to an existing NLL.

---

Docs: `docs/discriminants_and_constraints.md`. Notebooks: `notebooks/tutorials/tutorial_42_discriminant_pdfs.ipynb`, `notebooks/tutorials/tutorial_43_factorized_density_and_constraints.ipynb`, `notebooks/tests/b2kpipi_gaussian_constraints.ipynb`.
