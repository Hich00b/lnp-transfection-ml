# Result tables

Tables 01 to 15b and 17 to 21 are produced by `src/factorial_analysis.py`;
tables 16 to 16c and 22 to 27 come from `src/benchmark.py`. The command that
writes each one is given below. All are regenerated from `data/raw/AGILE_smiles_with_value_group.csv`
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

The SHAP tables come in pairs. Tables 22, 22b, 24 and 26 use the published model
configuration (`subsample=0.8`, `colsample_bytree=0.8`, `tree_method='hist'`),
under which XGBoost's column sampling is platform-dependent and its row sampling
thread-dependent, so per-feature SHAP magnitudes differ between operating systems
even at a fixed seed. Tables 23, 23b, 25 and 27 repeat the same analysis with
`tree_method='exact'` and `colsample_bytree=1.0`, which is bitwise reproducible
across platforms. Pooled model performance is unaffected either way. Use the
reproducible tables when a number has to be checkable on another machine.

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
| `13_hyperparameter_sweep.csv` | 80 | 7 | 3 | `python src/factorial_analysis.py --sweep` |
| `13b_sweep_runs.csv` | 240 | 8 | n/a | `python src/factorial_analysis.py --sweep` |
| `14_fingerprint_variants.csv` | 20 | 11 | 3 | `python src/factorial_analysis.py --fingerprints` |
| `14b_fingerprint_runs.csv` | 60 | 10 | n/a | `python src/factorial_analysis.py --fingerprints` |
| `15_model_families.csv` | 40 | 13 | 3 | `python src/factorial_analysis.py --families --families-lohgo` |
| `15b_model_families_LOHGO_per_fold.csv` | 1200 | 10 | n/a | `python src/factorial_analysis.py --families --families-lohgo` |
| `16_buffered_LOCO_corrected.csv` | 5 | 11 | 5 | `python src/benchmark.py` |
| `16_buffered_LOCO_legacy.csv` | 5 | 11 | 5 | `python src/benchmark.py --config legacy` |
| `16b_buffered_LOCO_corrected_per_fold.csv` | 1250 | 8 | n/a | `python src/benchmark.py` |
| `16b_buffered_LOCO_legacy_per_fold.csv` | 1250 | 8 | n/a | `python src/benchmark.py --config legacy` |
| `16c_buffered_LOCO_corrected_predictions.csv` | 4690 | 8 | 1 | `python src/benchmark.py` |
| `17_collision_pairs_counts.csv` | 280 | 28 | n/a | `python src/factorial_analysis.py --collisions` |
| `18_oof_predictions.csv` | 14400 | 10 | 1 | `python src/factorial_analysis.py --benchmark` |
| `19_chemical_space.csv` | 1200 | 8 | n/a | `python src/factorial_analysis.py --chemspace` |
| `20_buffer_cutoff_sweep.csv` | 10 | 8 | n/a | `python src/factorial_analysis.py --chemspace` |
| `21_fingerprint_bit_occupancy.csv` | 2048 | 3 | n/a | `python src/factorial_analysis.py --chemspace` |
| `22_shap_stability.csv` | 2052 | 12 | n/a | `python src/benchmark.py --shap --skip-models --shap-config published` |
| `22b_shap_top_features_per_fold.csv` | 2400 | 5 | n/a | `python src/benchmark.py --shap --skip-models --shap-config published` |
| `23_shap_stability_reproducible.csv` | 2052 | 12 | n/a | `python src/benchmark.py --shap --skip-models --shap-config reproducible` |
| `23b_shap_reproducible_per_fold.csv` | 1950 | 5 | n/a | `python src/benchmark.py --shap --skip-models --shap-config reproducible` |
| `24_shap_direction_single_split.csv` | 2052 | 11 | n/a | `python src/benchmark.py --shap --skip-models --shap-config published` |
| `25_shap_direction_single_split_reproducible.csv` | 2052 | 11 | n/a | `python src/benchmark.py --shap --skip-models --shap-config reproducible` |
| `26_substructure_examples.csv` | 10 | 15 | n/a | `python src/benchmark.py --shap --skip-models --shap-config published` |
| `27_substructure_examples_reproducible.csv` | 10 | 15 | n/a | `python src/benchmark.py --shap --skip-models --shap-config reproducible` |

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
- `16_buffered_LOCO_corrected.csv` -- Five model families over 50 buffered leave-one-cluster-out folds, scaled and cross-validated as described in the repository README. Pooled across 938 evaluated lipids; the remainder fall in clusters below the minimum size or in the buffer.
- `16_buffered_LOCO_legacy.csv` -- The same folds under the previously reported unscaled configuration, retained so the size of the correction can be measured.
- `16b_buffered_LOCO_corrected_per_fold.csv` -- Per-fold detail behind the corrected table: 5 models x 5 seeds x 50 folds.
- `16b_buffered_LOCO_legacy_per_fold.csv` -- Per-fold detail behind the legacy table.
- `16c_buffered_LOCO_corrected_predictions.csv` -- Every held-out prediction from the corrected configuration at the first seed, with SMILES. Source for the residual diagnostics figure.
- `17_collision_pairs_counts.csv` -- The 280 lipid pairs that remain identical under count-based Morgan fingerprints, with which component differs in each and whether total tail carbon is conserved. Columns `hela_diff` and `raw_diff` give the measured potency gap the representation cannot see.
- `18_oof_predictions.csv` -- Out-of-fold predictions at seed 42 for both cell lines, both protocols and three feature sets, with SMILES. Source for the predicted-against-observed figure.
- `19_chemical_space.csv` -- Per-lipid Murcko scaffold class, nearest-neighbour Tanimoto and four physicochemical descriptors.
- `20_buffer_cutoff_sweep.csv` -- How the buffered clustering behaves across Butina cutoffs from 0.05 to 0.50: clusters formed, lipids covered and the fraction dropped to the buffer. Justifies the 0.10 cutoff used throughout.
- `21_fingerprint_bit_occupancy.csv` -- Prevalence of each of the 2048 Morgan bits across the library. 183 are ever set; 29 are set in every lipid and carry no information.
- `22_shap_stability.csv` -- Mean absolute SHAP per feature aggregated over the 50 LOCO folds, with across-fold SD, coefficient of variation, how many folds place the feature in its top ten, and the sign of its effect. Published model configuration.
- `22b_shap_top_features_per_fold.csv` -- Per-fold mean absolute SHAP and direction for the union of per-fold top tens, behind table 22.
- `23_shap_stability_reproducible.csv` -- Table 22 recomputed under the cross-platform reproducible configuration.
- `23b_shap_reproducible_per_fold.csv` -- Per-fold detail behind table 23.
- `24_shap_direction_single_split.csv` -- SHAP on a single buffered split (814 train, 237 test, 149 buffered out), with the evidence each direction rests on: carrier counts for fingerprint bits, Pearson r for continuous descriptors. Published configuration.
- `25_shap_direction_single_split_reproducible.csv` -- Table 24 under the reproducible configuration.
- `26_substructure_examples.csv` -- For each top-ranked fingerprint bit, the decoded radius-2 environment: a representative carrier chosen as the lipid whose measured potency is closest to the carriers' median, the atoms and bonds to highlight, and which ring systems the environment sits in. Source for the substructure figure.
- `27_substructure_examples_reproducible.csv` -- Table 26 under the reproducible configuration.
