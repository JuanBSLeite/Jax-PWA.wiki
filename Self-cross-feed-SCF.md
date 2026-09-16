# Self-cross-feed (SCF)

### `SquareDalitzSCFMap`

*Defined in* `dalitzplotfitter.resolution.scf`

```python
SquareDalitzSCFMap(migration: 'Array | SparseMigration', scf_fraction: 'Array', mother_mass: 'float', masses: 'tuple[float, float, float]', bins_mprime: 'int', bins_thetaprime: 'int', pair: 'tuple[int, int]' = (0, 1), normalization_tolerance: 'float' = 1e-08, storage: "Literal['auto', 'dense', 'sparse']" = 'auto', sparse_threshold: 'float' = 0.25, sparse_zero_threshold: 'float' = 0.0) -> None
```

Uniform Square-Dalitz SCF fraction and migration map.

Fixed Square-Dalitz bin centres, invariant coordinates and phase-space
areas are cached after their first construction. They depend only on the
map geometry and therefore must not be rebuilt on every likelihood call.

Parameters
----------
migration:
    Either a dense array with shape ``(n_true_bins, n_reco_bins)`` or a
    :class:`SparseMigration`. Each non-empty true row is a conditional
    probability distribution ``P(reco_bin | true_bin)`` and must sum to one.
scf_fraction:
    Fraction of reconstructed signal events that are SCF for each true bin.
    Values must lie in ``[0, 1]``.
storage:
    ``"auto"`` compresses a dense migration matrix when its non-zero
    fraction is at most ``sparse_threshold``. ``"dense"`` always retains
    dense storage and ``"sparse"`` always compresses it. Passing an already
    prepared :class:`SparseMigration` always uses sparse storage.
sparse_threshold:
    Maximum dense non-zero fraction for automatic COO compression.

**Public methods/properties:**

- `bin_indices(self, mprime: 'Array', thetaprime: 'Array') -> 'Array'`
  Flatten ``(m', theta')`` coordinates to row-major bin indices.
- `bin_indices_from_invariants(self, s12: 'Array', s13: 'Array', s23: 'Array') -> 'Array'`
  Convert Dalitz invariants to Square-Dalitz-Plot bin indices.
- `bin_widths(self) -> 'tuple[float, float]'`
  Uniform bin widths, ``(1/bins_mprime, 1/bins_thetaprime)``.
- `is_sparse(self) -> 'bool'`
  Whether the migration operator is stored as a :class:`SparseMigration`.
- `migration_density(self) -> 'float'`
  Fraction of the dense migration matrix that is non-zero.
- `migration_matrix(self) -> 'Array'`
  Return a dense migration matrix for diagnostics or export.
- `migration_nnz(self) -> 'int'`
  Number of non-zero migration entries, sparse or dense storage alike.
- `n_bins(self) -> 'int'`
  Total number of SDP bins, ``bins_mprime * bins_thetaprime``.
- `phase_space_areas(self) -> 'Array'`
  Return cached ``Delta Omega`` for every uniform SDP bin.
- `scf_fraction_at(self, s12: 'Array', s13: 'Array', s23: 'Array') -> 'Array'`
  Look up the true-bin SCF fraction for each event's invariants.
- `smeared_bin_density(self, true_density: 'Array') -> 'Array'`
  Migrate the SCF part of a true density to reconstructed bins.
- `smeared_density_at(self, true_density: 'Array', s12: 'Array', s13: 'Array', s23: 'Array') -> 'Array'`
  Smear ``true_density`` and sample the reconstructed density at each event.
- `square_centers(self) -> 'tuple[Array, Array]'`
  Return cached ``(m', theta')`` centres of all true bins.
- `true_bin_data(self) -> 'dict[str, Array]'`
  Return cached invariant coordinates at all true-bin centres.

### `SparseMigration`

*Defined in* `dalitzplotfitter.resolution.scf`

```python
SparseMigration(true_indices: 'Array', reco_indices: 'Array', probabilities: 'Array', n_bins: 'int') -> None
```

COO representation of ``P(reco_bin | true_bin)``.

Parameters are one-dimensional arrays of equal length. Multiple entries
with the same ``(true_bin, reco_bin)`` pair are allowed and are summed by
both the row-normalization check and migration operation.

Construct this object directly for large SCF maps so a dense
``n_bins x n_bins`` matrix never has to exist in host or accelerator memory.

**Public methods/properties:**

- `density(self) -> 'float'`
  Fraction of the dense ``n_bins x n_bins`` matrix that is stored.
- `from_dense(cls, migration: 'Array', *, zero_threshold: 'float' = 0.0) -> 'SparseMigration'`
  Compress a dense migration matrix once on the host.
- `nnz(self) -> 'int'`
  Number of stored ``(true_bin, reco_bin)`` entries.
- `row_sums(self) -> 'Array'`
  Sum of stored probabilities per true bin, duplicates summed together.
- `shape(self) -> 'tuple[int, int]'`
  Dense ``(n_bins, n_bins)`` shape this operator represents.
- `to_dense(self) -> 'Array'`
  Materialize the migration matrix for diagnostics only.
- `transpose_matvec(self, true_mass: 'Array') -> 'Array'`
  Return ``migration.T @ true_mass`` without materializing a matrix.

---

Docs: `docs/scf.md`.
