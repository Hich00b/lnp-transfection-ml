# Result tables

Every table here is produced by `src/factorial_analysis.py`, except tables 16
and 16b which come from `src/benchmark.py`. The command that writes each one is
given below. All are regenerated from `data/raw/AGILE_smiles_with_value_group.csv`
with no manual editing.

Seed counts differ between tables because the runs differ in cost: the descriptive
tables need no model, the five-seed tables take about 90 minutes each, and the
sweep and fingerprint grids take hours per seed. The `n_seeds` column in each table
states what it was actually run with. **A table at one seed carries no `R2_sd` and
should be read as provisional.**

Reproducibility note: the round count selected by early stopping is sensitive to the
xgboost build, and pooled R2 has been observed to move by up to 0.012 between patch
releases, which exceeds the seed-to-seed SD. Pin the library versions reported in
the methods when regenerating any published figure.

| table | rows | cols | seeds | produced by |
|---|---|---|---|---|
| `01_factorial_decomposition.csv` | 16 | 6 | n/a | `python src/factorial_analysis.py` |
| `02_oracle_component_R2.csv` | 14 | 3 | n/a | `python src/factorial_analysis.py` |
| `03_headgroup_response.csv` | 40 | 6 | n/a | `python src/factorial_analysis.py` |
| `04_tail_response.csv` | 24 | 13 | n/a | `python src/factorial_analysis.py` |
| `04b_tail_descriptor_correlations.csv` | 10 | 6 | n/a | `python src/factorial_analysis.py` |
| `05_interaction_spectrum.csv` | 24 | 4 | n/a | `python src/factorial_analysis.py` |
| `05b_interaction_PC1_loadings.csv` | 64 | 4 | n/a | `python src/factorial_analysis.py` |
| `06_activity_cliffs.csv` | 380 | 7 | n/a | `python src/factorial_analysis.py` |
| `06b_activity_cliff_stats.csv` | 2 | 5 | n/a | `python src/factorial_analysis.py` |
| `07_crosscell_components.csv` | 37 | 6 | n/a | `python src/factorial_analysis.py` |
| `07b_crosscell_summary.csv` | 4 | 6 | n/a | `python src/factorial_analysis.py` |
| `08_model_comparison.csv` | 12 | 12 | 5 | `python src/factorial_analysis.py --benchmark` |
| `09_LOHGO_per_fold.csv` | 600 | 9 | n/a | `python src/factorial_analysis.py --benchmark` |
| `10_component_label_key.csv` | 37 | 3 | n/a | `python src/factorial_analysis.py --benchmark   (also written by --extended/--sweep)` |
| `11_representation_ablation.csv` | 10 | 13 | 5 | `python src/factorial_analysis.py --extended` |
| `11b_ablation_runs.csv` | 50 | 11 | n/a | `python src/factorial_analysis.py --extended` |
| `12_component_extrapolation.csv` | 12 | 16 | 5 | `python src/factorial_analysis.py --extended` |
| `12b_component_extrapolation_per_fold.csv` | 740 | 10 | n/a | `python src/factorial_analysis.py --extended` |
| `13_hyperparameter_sweep.csv` | 80 | 7 | 1 | `python src/factorial_analysis.py --sweep` |
| `13b_sweep_runs.csv` | 80 | 8 | n/a | `python src/factorial_analysis.py --sweep` |
| `14_fingerprint_variants.csv` | 20 | 11 | 1 | `python src/factorial_analysis.py --fingerprints` |
| `14b_fingerprint_runs.csv` | 20 | 10 | n/a | `python src/factorial_analysis.py --fingerprints` |
| `15_model_families.csv` | 40 | 13 | 3 | `python src/factorial_analysis.py --families --families-lohgo` |
| `15b_model_families_LOHGO_per_fold.csv` | 1200 | 10 | n/a | `python src/factorial_analysis.py --families --families-lohgo` |

## What each table holds

- `01_factorial_decomposition.csv` -- Exact variance decomposition: main effects, two-way interactions, three-way pooled with error. The additive ceiling is the sum of the three main-effect rows.
- `02_oracle_component_R2.csv` -- Model-free oracle R2 from predicting each lipid by its component group mean, for every subset of {A,B,C}.
- `03_headgroup_response.csv` -- Per-head-group measured potency: mean, SD, n.
- `04_tail_response.csv` -- Per-ester-tail potency with chain length, unsaturation and branching.
- `04b_tail_descriptor_correlations.csv` -- Correlations of those tail descriptors with potency (n=12, pre-specified, uncorrected).
- `05_interaction_spectrum.csv` -- Singular value spectrum of the 20x12 A x B interaction residual matrix.
- `05b_interaction_PC1_loadings.csv` -- PC1 loadings of that interaction.
- `06_activity_cliffs.csv` -- All 190 head-group pairs: ECFP4 Tanimoto similarity against potency gap.
- `06b_activity_cliff_stats.csv` -- Summary statistics for the activity-cliff analysis.
- `07_crosscell_components.csv` -- Component potency side by side in both cell lines.
- `07b_crosscell_summary.csv` -- Cross-cell-line rank agreement per component block.
- `08_model_comparison.csv` -- Representation benchmark, random CV and LOHGO, pooled out-of-fold metrics.
- `09_LOHGO_per_fold.csv` -- Per-fold detail behind table 08.
- `10_component_label_key.csv` -- Integer codes used for the one-hot component columns.
- `11_representation_ablation.csv` -- Each representation under random CV against its own exact collision ceiling. Only rows with ceiling_exact=True carry a tolerance-free ceiling.
- `11b_ablation_runs.csv` -- Per-seed runs behind table 11.
- `12_component_extrapolation.csv` -- Extrapolation to an unseen level of each component block. Pooled R2 reflects the retained blocks' variance share, so it is reported beside retained_oracle_R2; level_slope_excess is the extrapolation metric net of the structurally blind reference.
- `12b_component_extrapolation_per_fold.csv` -- Per-fold detail behind table 12.
- `13_hyperparameter_sweep.csv` -- Tree depth by column subsampling, ecfp4 and onehot.
- `13b_sweep_runs.csv` -- Per-seed runs behind table 13.
- `14_fingerprint_variants.csv` -- Morgan fingerprint variants and MACCS keys, each against its exact ceiling.
- `14b_fingerprint_runs.csv` -- Per-seed runs behind table 14.
- `15_model_families.csv` -- Representation crossed with model family, random CV and LOHGO.
- `15b_model_families_LOHGO_per_fold.csv` -- Per-fold detail behind table 15.
