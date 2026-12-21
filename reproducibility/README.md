# Reproducibility probes

Four scripts. The first three isolate the cause of cross-platform
non-determinism in the model, and are the scripts referred to in Methods 5.10.
The fourth verifies that the model inputs derive from the raw measurements with
no unverified step.

The three probes use synthetic data only and touch none of the LNP data, so
they can be run anywhere xgboost and scikit-learn are installed. Run each on
two platforms and compare the output.

| script | isolates | expected result |
|---|---|---|
| `probe1_split_and_estimator.py` | whether the divergence is in the data split or in the estimator | validation indices agree across platforms; the synthetic input checksum agrees while the model hash does not, which places the divergence inside XGBoost |
| `probe2_tree_method_sweep.py` | tree method and thread count | `hist` with `subsample` below 1.0 varies with thread count; `exact` does not |
| `probe3_sampler_isolation.py` | which sampler is responsible | both samplers off agrees across platforms; row sampling alone differs only under `hist`; column sampling alone differs under both tree methods |
| `integrity_check.py` | provenance of the model inputs | targets and SMILES identical to the raw file row for row, and 0 of 2,462,400 feature cells differing when recomputed |

`integrity_check.py` must be run from the repository root, since it imports
`src/data_processing.py` and reads `data/`:

```bash
python reproducibility/integrity_check.py
```

The probes take no arguments:

```bash
python reproducibility/probe1_split_and_estimator.py
python reproducibility/probe2_tree_method_sweep.py
python reproducibility/probe3_sampler_isolation.py
```

## What was found

Column subsampling (`colsample_bytree` below 1.0) produces different fitted
trees on Windows and on Linux under both `exact` and `hist`, because the column
shuffle is implementation-defined. Row subsampling (`subsample` below 1.0)
diverges across platforms under `hist` and additionally varies with thread
count, while being stable under `exact`. With both samplers disabled the two
platforms agree bitwise.

Pooled out-of-fold R2 is insensitive to this and agrees to four decimal places
across platforms. Per-feature SHAP attributions are not insensitive to it, which
is why the attribution analysis is reported under `tree_method="exact"` with
`colsample_bytree=1.0`. See `src/benchmark.py --shap-config reproducible`.
