# ROOT tree I/O

### `read_root_tree`

*Defined in* `jaxpwa.io.root`

```python
read_root_tree(file_path: 'PathLike', tree: 'str', branches: 'Sequence[str] | Mapping[str, str]', *, cut: 'str | None' = None, entry_start: 'int | None' = None, entry_stop: 'int | None' = None, library: "Literal['jax', 'np']" = 'jax') -> 'dict[str, Array] | dict[str, np.ndarray]'
```

Read arbitrary named ROOT TTree branches with uproot.

``branches`` is either a sequence of branch names (returned under their
own name) or a ``{output_name: branch_name}`` mapping to rename them on
the way in. ``cut`` is an uproot expression string; ``entry_start``/
``entry_stop`` select a contiguous entry range. Every requested branch
must be flat scalar or fixed-size numeric -- a jagged/object-valued
branch raises ``ValueError``.

``library="jax"`` (default) transfers arrays to the default JAX device.
Use ``library="np"`` to keep a large tree in host memory, select a toy or
event subset in NumPy, and only then transfer that subset to JAX.

### `read_phase_space_sample`

*Defined in* `jaxpwa.io.root`

```python
read_phase_space_sample(file_path: 'PathLike', tree: 'str', *, s12: 'str' = 's12', s13: 'str' = 's13', s23: 'str' = 's23', weight: 'str | None' = None, p1: 'Sequence[str] | None' = None, p2: 'Sequence[str] | None' = None, p3: 'Sequence[str] | None' = None, cut: 'str | None' = None, entry_start: 'int | None' = None, entry_stop: 'int | None' = None, mprime: 'str | None' = None, thetaprime: 'str | None' = None, mother_mass: 'float | None' = None, masses: 'tuple[float, float, float] | None' = None, pair: 'tuple[int, int] | None' = None) -> 'PhaseSpaceSample'
```

Read a ROOT TTree directly into a ``PhaseSpaceSample``.

``s12``/``s13``/``s23`` name the invariant-mass-squared branches; if
``weight`` is omitted every event gets unit weight. ``p1``/``p2``/``p3``,
when given, are each a 4-branch sequence ordered ``(E, px, py, pz)`` for
that daughter's four-momentum -- all three or none must be supplied.
``cut``/``entry_start``/``entry_stop`` are forwarded to ``read_root_tree``.

For events stored in Laura++ Square-Dalitz coordinates, name the
``mprime`` and ``thetaprime`` branches instead (with ``mother_mass``,
``masses`` and the ordered ``pair`` defining ``m'``); the invariants are
then computed with :meth:`PhaseSpaceSample.from_square_dalitz` and the
``s12``/``s13``/``s23`` branch names are ignored.

### `write_phase_space_sample`

*Defined in* `jaxpwa.io.root`

```python
write_phase_space_sample(file_path: 'PathLike', sample: 'PhaseSpaceSample', *, tree: 'str' = 'DecayTree', include_weights: 'bool' = True, include_momenta: 'bool' = True) -> 'Path'
```

Write one ``PhaseSpaceSample`` to a ROOT TTree with uproot.

### `write_phase_space_samples`

*Defined in* `jaxpwa.io.root`

```python
write_phase_space_samples(file_path: 'PathLike', samples: 'Mapping[str, PhaseSpaceSample]', *, include_weights: 'bool' = True, include_momenta: 'bool' = True) -> 'Path'
```

Write one or more ``PhaseSpaceSample`` objects to ROOT TTrees with uproot.

### `write_cp_phase_space_sample`

*Defined in* `jaxpwa.io.root`

```python
write_cp_phase_space_sample(file_path: 'PathLike', plus_sample: 'PhaseSpaceSample', minus_sample: 'PhaseSpaceSample', *, tree: 'str' = 'DecayTree', charge_branch: 'str' = 'charge', include_weights: 'bool' = True, include_momenta: 'bool' = True) -> 'Path'
```

Write B+ and B- samples to one TTree with a signed charge branch.

The output convention is ``charge=+1`` for the plus sample and
``charge=-1`` for the minus sample.

---

Docs: `docs/root_io.md`. Notebooks: `notebooks/tests/b2kpipi_root_tree_input.ipynb`, `notebooks/tutorials/tutorial_07_root_io.ipynb`, `notebooks/tutorials/tutorial_37_root_low_level_io.ipynb`.
