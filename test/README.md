# Tests

Run the suite from the repository root:

```bash
python -m pytest test -q
```

The tests run on CPU, use small synthetic inputs, and write their outputs to
temporary folders.

Fixtures:

- `fixtures/vcn_weighted/`: a synthetic trajectory with non-uniform frame
  weights, and the reference train/validation splits and losses that pin the
  VCN training convention (`test_vcn_training_convention.py`).
  Its `README.md` records how they were made.
- `fixtures/basin_selection/` and `fixtures/projected_rate/`: hand-written
  inputs for the basin-selection and projected-rate tests.
- `configs/10_projected_rate_fixture.yaml`: the projected-rate configuration
  used by `test_projected_rate.py`.
