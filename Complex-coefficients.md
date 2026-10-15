# Complex coefficients

### `RealImag`

*Defined in* `jaxpwa.coefficients.sets`

```python
RealImag(x: 'object', y: 'object') -> None
```

Complex coefficient ``c = x + i y``.

``x`` and ``y`` may be numerical constants or fit ``Parameter`` objects.

**Public methods/properties:**

- `parameters(self) -> 'tuple[object, ...]'`
  Embedded fit ``Parameter`` objects among ``x, y``.
- `value(self, values: 'Mapping[str, object] | None' = None)`
  Resolve the complex coefficient ``x + i y``.

### `CPRealImag`

*Defined in* `jaxpwa.coefficients.cp`

```python
CPRealImag(x: 'object', y: 'object', dx: 'object' = 0.0, dy: 'object' = 0.0, charge: 'int' = 1) -> None
```

Cartesian CP coefficient shared between charge-conjugate samples.

The two charge states are

``c_q = (x + q*dx) + i (y + q*dy)``, with ``q = +1`` or ``-1``.

``x`` and ``y`` are the CP-averaged Cartesian coefficient components,
while ``dx`` and ``dy`` parameterize the direct-CP difference. All four
entries may be numerical constants or fit ``Parameter`` objects.

**Public methods/properties:**

- `for_charge(self, charge: 'int') -> "'CPRealImag'"`
  Return the same shared parameterization for the requested charge.
- `imag_part(self) -> "'CPRealImagPart'"`
  Imaginary part of `value`; see `real_part`.
- `parameters(self) -> 'tuple[object, ...]'`
  Embedded fit ``Parameter`` objects among ``x, y, dx, dy``.
- `real_part(self) -> "'CPRealImagPart'"`
  Real part of `value`, resolvable like a scalar fit parameter.
- `value(self, values: 'Mapping[str, object] | None' = None)`
  Resolve the complex coefficient for this instance's `charge`.

---

Docs: `docs/fitting.md` ("RealImag coefficients"), `docs/cp_coefficients.md`.
