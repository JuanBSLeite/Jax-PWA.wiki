# Square-Dalitz coordinates and quadrature

### `SquareDalitzGrid`

*Defined in* `dalitzplotfitter.kinematics.square_dalitz`

```python
SquareDalitzGrid(mother_mass: 'float', masses: 'tuple[float, float, float]', resolution: 'int' = 1000, pair: 'tuple[int, int]' = (0, 1), quadrature: 'str' = 'gauss-legendre') -> None
```

Laura++-convention Square-Dalitz grid with Jacobian weights.

The default uses the Laura++ ordered pair ``(d1, d2)`` and 1000-point
Gauss-Legendre quadrature along each transformed axis. A midpoint grid is
retained as an explicit alternative for convergence and mesh studies.

**Public methods/properties:**

- `sample(self) -> 'PhaseSpaceSample'`
  Build the deterministic quadrature grid as a weighted `PhaseSpaceSample`.

### `DalitzGaussLegendreGrid`

*Defined in* `dalitzplotfitter.integration.gauss_legendre`

```python
DalitzGaussLegendreGrid(mother_mass: 'float', masses: 'tuple[float, float, float]', bin_width: 'float' = 0.005, order_m13: 'int | None' = None, order_m23: 'int | None' = None) -> None
```

Tensor-product Gauss--Legendre grid in ``m13`` and ``m23``.

Parameters
----------
mother_mass:
    Parent mass in GeV.
masses:
    Daughter masses ``(m1, m2, m3)`` in GeV.
bin_width:
    Target mass bin width in GeV. The default is 0.005 GeV (5 MeV).
order_m13, order_m23:
    Optional explicit quadrature orders.  If omitted, each order is the
    corresponding kinematic mass range divided by ``bin_width`` (rounded
    upward).

**Public methods/properties:**

- `mass_ranges(self) -> 'tuple[tuple[float, float], tuple[float, float]]'`
  Return the physical bounding-box ranges for ``m13`` and ``m23``.
- `orders(self) -> 'tuple[int, int]'`
  Return the quadrature orders used on the two mass axes.
- `sample(self) -> 'PhaseSpaceSample'`
  Build the physical Gauss--Legendre quadrature sample.

### `invariants_to_square_dalitz`

*Defined in* `dalitzplotfitter.kinematics.square_dalitz`

```python
invariants_to_square_dalitz(s12, s13, s23, *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1))
```

Convert physical Dalitz invariants to Laura++ ``(m', theta')``.

### `square_dalitz_to_invariants`

*Defined in* `dalitzplotfitter.kinematics.square_dalitz`

```python
square_dalitz_to_invariants(mprime, thetaprime, *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1))
```

Map square-Dalitz coordinates to ``s12``, ``s13`` and ``s23``.

``pair`` is ordered: for Laura++'s literal ``(d1, d2, d3)`` convention,
use ``pair=(0, 1)`` so that the helicity angle is between ``d1`` and the
bachelor ``d3`` in the ``d1 d2`` rest frame. Reversing the pair preserves
``mprime`` and maps ``thetaprime`` to ``1 - thetaprime``.

### `square_dalitz_jacobian`

*Defined in* `dalitzplotfitter.kinematics.square_dalitz`

```python
square_dalitz_jacobian(mprime, thetaprime, *, mother_mass: 'float', masses: 'tuple[float, float, float]', pair: 'tuple[int, int]' = (0, 1))
```

Absolute Jacobian ``|d(s_ij,s_ik)/d(m',theta')|`` for the SDP map.

### `fold_thetaprime`

*Defined in* `dalitzplotfitter.kinematics.square_dalitz`

```python
fold_thetaprime(thetaprime)
```

Map ``theta'`` onto ``[0, 0.5]`` via the identical-particle exchange.

For a Square-Dalitz pair built from two identical daughters, exchanging
them leaves ``m'`` unchanged and maps ``theta' -> 1 - theta'``
(``square_dalitz_to_invariants``'s docstring). Folding restricts to the
physically distinct half ``theta' <= 0.5``.

---

Docs: `docs/square_dalitz.md`.
