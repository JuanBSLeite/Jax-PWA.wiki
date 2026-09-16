# Toy (pseudo-data) generation

### `generate_toy`

*Defined in* `dalitzplotfitter.toy_api`

```python
generate_toy(model, size: 'int', *, parameters: 'Mapping[str, object] | None' = None, efficiency=None, veto=None, signal_fraction: 'float' = 1.0, backgrounds: 'Sequence[ToyBackground]' = (), seed: 'int | None' = None, pool_size: 'int | None' = None, shuffle: 'bool' = True, method: 'str' = 'inverse-transform', batch_size: 'int | None' = None, envelope_safety: 'float' = 1.2, max_restarts: 'int' = 10, inverse_resolution: 'int' = 1024, inverse_quantile_resolution: 'int | None' = None, output_root: 'PathLike | None' = None, output_tree: 'str' = 'DecayTree', root_include_weights: 'bool' = True, root_include_momenta: 'bool' = True, include_momenta: 'bool' = True) -> 'PhaseSpaceSample'
```

Generate signal/background pseudo-data.

The default is ``method='inverse-transform'``. Use
``method='accept-reject'`` when an independent rejection-based reference
sample is desired.

### `generate_signal_toy`

*Defined in* `dalitzplotfitter.toy_api`

```python
generate_signal_toy(model, size: 'int', *, parameters: 'Mapping[str, object] | None' = None, efficiency=None, veto=None, seed: 'int | None' = None, pool_size: 'int | None' = None, method: 'str' = 'inverse-transform', batch_size: 'int | None' = None, envelope_safety: 'float' = 1.2, max_restarts: 'int' = 10, inverse_resolution: 'int' = 1024, inverse_quantile_resolution: 'int | None' = None, output_root: 'PathLike | None' = None, output_tree: 'str' = 'DecayTree', root_include_weights: 'bool' = True, root_include_momenta: 'bool' = True, include_momenta: 'bool' = True) -> 'PhaseSpaceSample'
```

Generate an unweighted signal toy.

``inverse-transform`` is the default sampler. ``accept-reject`` remains
available explicitly as a reference and validation method.

### `generate_cp_toy`

*Defined in* `dalitzplotfitter.toy_api`

```python
generate_cp_toy(plus_model, minus_model, size: 'int', *, parameters: 'Mapping[str, object] | None' = None, plus_efficiency=None, minus_efficiency=None, plus_veto=None, minus_veto=None, signal_fraction: 'float' = 1.0, backgrounds: 'Sequence[CPToyBackground]' = (), seed: 'int | None' = None, pool_size: 'int | None' = None, shuffle: 'bool' = True, method: 'str' = 'inverse-transform', batch_size: 'int | None' = None, envelope_safety: 'float' = 1.2, max_restarts: 'int' = 10, inverse_resolution: 'int' = 1024, inverse_quantile_resolution: 'int | None' = None, output_root: 'PathLike | None' = None, output_tree: 'str' = 'DecayTree', charge_branch: 'str' = 'charge', root_include_weights: 'bool' = True, root_include_momenta: 'bool' = True, include_momenta: 'bool' = True) -> 'tuple[PhaseSpaceSample, PhaseSpaceSample]'
```

Generate a CP toy and optionally save both charges in one ROOT TTree.

``inverse-transform`` is the default for both charge samples;
``accept-reject`` remains available explicitly.

### `prepare_inverse_toy_generator`

*Defined in* `dalitzplotfitter.toy_inverse`

```python
prepare_inverse_toy_generator(model, *, parameters: 'Mapping[str, object] | None' = None, efficiency=None, veto=None, signal_fraction: 'float' = 1.0, backgrounds: 'Sequence[ToyBackground]' = (), resolution: 'int' = 1024, quantile_resolution: 'int | None' = None) -> 'PreparedInverseToyGenerator'
```

Prepare reusable inverse CDFs for a fixed non-CP toy model.

### `PreparedInverseToyGenerator`

*Defined in* `dalitzplotfitter.toy_inverse`

```python
PreparedInverseToyGenerator(signal_sampler: 'DalitzInverseTransformSampler | None', background_samplers: 'tuple[DalitzInverseTransformSampler | None, ...]' = (), backgrounds: 'tuple[ToyBackground, ...]' = (), signal_fraction: 'float' = 1.0) -> None
```

Reusable non-CP inverse-transform generator for fixed model parameters.

Preparing the generator evaluates the requested signal and background
densities on the Dalitz CDF grids once. Repeated calls to ``generate`` then
draw uniform random numbers, invert the tabulated CDFs, recheck target
support, reconstruct four-momenta, and mix the prepared components.
Keep the model and density callbacks unchanged while reusing the generator.

**Public methods/properties:**

- `generate(self, size: 'int', *, seed: 'int | None' = None, shuffle: 'bool' = True, include_momenta: 'bool' = True) -> 'PhaseSpaceSample'`
  Draw `size` unweighted events from the prepared signal/background mix.

### `weighted_resample`

*Defined in* `dalitzplotfitter.sampling`

```python
weighted_resample(key: 'Array', sample: 'PhaseSpaceSample', weights: 'Array', size: 'int', *, replace: 'bool' = True) -> 'PhaseSpaceSample'
```

Draw unweighted events from a weighted phase-space sample.

``weights`` should contain the complete target importance weight for each
candidate, typically

``w_target = w_PS * |A(x)|^2``.

The returned sample has unit event weights because it represents unweighted
pseudo-data distributed according to the discrete weighted candidate pool.
For closure studies the candidate pool should be substantially larger than
the requested pseudo-data sample so finite-pool duplication effects are
negligible.

---

Docs: `docs/toy_generation.md`. Notebooks: `18_user_friendly_toy_generation.ipynb`, `19_toy_root_output.ipynb`.
