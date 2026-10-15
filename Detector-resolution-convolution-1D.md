# Detector-resolution convolution (1D)

### `ConvolvedPDF1D`

*Defined in* `jaxpwa.resolution.convolution`

```python
ConvolvedPDF1D(pdf: 'object', kernel: 'object', true_low: 'float', true_high: 'float', observed_low: 'float', observed_high: 'float', quadrature_order: 'int' = 96, floor: 'float' = 1e-300) -> None
```

Numerically convolve a normalized 1D PDF with a resolution kernel.

The true PDF must follow the existing discriminant convention
``pdf(x, parameters)``. The kernel must provide both
``kernel(observed, true, parameters)`` and
``kernel.interval_probability(low, high, true, parameters)``.

A generic kernel numerator uses Gauss--Legendre quadrature over the true
interval. Kernels may provide a specialized ``convolve_pdf`` method; the
Gaussian kernel uses Gauss--Hermite quadrature centered on each observed
value, which remains accurate for resolutions much narrower than the full
true-variable interval.

``quadrature_order`` is purely numerical: it sets the number of nodes used
by both the Gauss--Legendre normalization grid and the specialized
Gauss--Hermite Gaussian-convolution grid.

The result is normalized on the finite observed fit range. This
normalization is parameter dependent whenever probability migrates across
the observed boundaries.

**Public methods/properties:**

- `normalization(self, parameters: 'Parameters | None' = None) -> 'Array'`
  Return the retained-probability normalization on the observed range.

### `GaussianResolution1D`

*Defined in* `jaxpwa.resolution.convolution`

```python
GaussianResolution1D(sigma: 'object', bias: 'object' = 0.0, floor: 'float' = 0.0) -> None
```

Gaussian conditional resolution density ``R(x_obs | x_true)``.

``bias`` shifts the reconstructed mean relative to the true value and both
``bias`` and ``sigma`` may be ordinary numbers or fit ``Parameter`` objects.
The kernel itself is normalized on the full real line; ``interval_probability``
supplies the exact probability retained by a finite observed fit window.

For convolution numerators this kernel provides a Gauss--Hermite path local
to each observed point. That avoids the poor resolution of a narrow Gaussian
kernel on a single global true-variable quadrature grid.

**Public methods/properties:**

- `convolve_pdf(self, pdf, observed: 'Array', *, true_low: 'float', true_high: 'float', nodes: 'Array', weights: 'Array', parameters: 'Parameters | None' = None) -> 'Array'`
  Evaluate the raw Gaussian convolution with Gauss--Hermite quadrature.
- `interval_probability(self, low: 'float', high: 'float', true: 'Array', parameters: 'Parameters | None' = None) -> 'Array'`
  Probability to reconstruct an event at ``true`` inside ``[low, high]``.

---

Docs: `docs/convolution_resolution.md`. Notebooks: `notebooks/tutorials/tutorial_44_convolution.ipynb`, `notebooks/tests/pdf_convolution_resolution.ipynb`.
