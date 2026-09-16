# Two-dimensional Dalitz amplitudes

### `QMI2D`

*Defined in* `dalitzplotfitter.dynamics.qmi2d`

```python
QMI2D(s12_edges: 'tuple[float, ...]', s13_edges: 'tuple[float, ...]', magnitudes: 'tuple[tuple[object, ...], ...]', phases: 'tuple[tuple[object, ...], ...]', interpolation: 'str' = 'none', folded: 'bool' = False, active_mask: 'tuple[tuple[bool, ...], ...] | None' = None) -> None
```

Complex amplitude field defined bin-by-bin over the Dalitz plane.

Each cell owns ``a_ij exp(i phi_ij)``. ``active_mask`` may be supplied to
mark only cells intersecting the physical Dalitz region. Inactive cells are
never intended to carry fit parameters; for linear/cubic interpolation they
act only as ghost cells filled from the nearest active value.

All geometry that depends only on the fixed binning/mask is cached once:
bin edges, centres and the nearest-active ghost-cell gather map. Floating
QMI magnitudes/phases therefore only rebuild the value field itself.

**Public methods/properties:**

- `interpolated_magnitude_phase(self, data)`
  Return the interpolated (magnitude, phase) at each event's (s12, s13).
- `n_active_bins(self)`
  Number of physical bins; all bins unless active_mask restricts them.
- `shape(self)`
  Grid shape as (n_s12_bins, n_s13_bins).

### `physical_bin_mask`

*Defined in* `dalitzplotfitter.dynamics.qmi2d`

```python
physical_bin_mask(s12_edges, s13_edges, *, mother_mass, masses, folded=False, samples_per_bin=129)
```

Estimate bin intersections by sampling the analytic Dalitz boundary.

Each bin is clipped to the physical s12 range before sampling. Finite
sampling can miss very narrow intersections; increase samples_per_bin
to check boundary-mask convergence.

---

Docs: `docs/lineshapes.md` ("QMI2D Dalitz amplitude").
