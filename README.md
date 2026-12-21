---------------------------------------------------------------------------------------------------

Preprint on ChemRxiv: https://doi.org/10.26434/chemrxiv.15007788/v1

This link points to version 1. A revised version is in preparation, and this
link will be updated to it once posted. Until then the repository is the
current record of the work.

---------------------------------------------------------------------------------------------------

# LNP-Transfection

Code and results for the preprint above, on the 1,200-lipid combinatorial library
released with the AGILE platform. **This repository is ahead of version 1.** It
holds the current state of the work, including analyses added during revision that
are not in the posted preprint. Where the two disagree, the tables and figures in
`results/` are the current numbers and supersede v1.

The work has two parts, which share the dataset and the preprocessing:

1. **A factorial analysis of the library** (`src/factorial_analysis.py`). Needs no
   trained model. Decomposes transfection potency exactly into component main
   effects and interactions, measures what different molecular representations can
   and cannot distinguish, and tests extrapolation to unseen components. Outputs are
   in `results/tables/`.
2. **A prediction pipeline** (`src/data_processing.py`, `train.py`, `evaluate.py`,
   `predict.py`). Fits an XGBoost regressor on ECFP4 Morgan fingerprints plus four
   physicochemical descriptors, with several validation protocols and SHAP
   attribution. A pre-trained model is committed, so predictions need no training.

Version 1 of the preprint reports the prediction pipeline. The factorial analysis
sets the limits within which those predictions should be read, and is why several
numbers here differ from the posted version; both appear in the revision.

## Data

`data/raw/AGILE_smiles_with_value_group.csv` is redistributed from the AGILE
repository and holds the component columns (`A_smiles`, `B_smiles`, `C_smiles`) that
the factorial analysis needs. `data/raw/dataset.csv` holds SMILES and the HeLa
target only, and is what the prediction pipeline uses.

The library is a complete single-replicate factorial: 20 amine head groups x 12
ester-linked tails x 5 isocyanide tails = 1,200 lipids, every combination made once,
with one potency value per lipid in HeLa and one in RAW 264.7.
`factorial_analysis.py` verifies that structure on load and aborts if it does not
hold.

The AGILE report states no replicate count for this screen, in the paper or its
Supporting Information, although it states one for every follow-up experiment. Its
Supplementary Figures 5 and 22 plot the library as one point per lipid against
experiment number with no error bars, and the values released here are exactly the
values plotted: they reproduce the published performance bins in both cell lines and
the bin thresholds back-solve to the drawn gridlines, 5 and 10 in HeLa and 2.5 and 6
in RAW 264.7. The analysis therefore treats the design as single-replicate, which is
what the released data support, rather than asserting a well count the source does
not give.

Please cite the original work for the data: Xu et al., *AGILE platform: a deep
learning powered approach to accelerate LNP development for mRNA delivery*, Nature
Communications 15:6305 (2024), doi:10.1038/s41467-024-50619-z. See
`THIRD_PARTY_NOTICES.md` for licence terms, which differ from this repository's.

---

## 1. Factorial analysis

```bash
pip install -r requirements.txt
python src/factorial_analysis.py                 # descriptive, a few seconds
python src/factorial_analysis.py --extended      # ablation and extrapolation, ~90 min
python src/factorial_analysis.py --benchmark     # representation benchmark, ~90 min
python src/factorial_analysis.py --sweep         # hyperparameter grid, ~50 min/seed
python src/factorial_analysis.py --fingerprints  # Morgan variants, ~60 min
python src/factorial_analysis.py --families --families-lohgo   # models x representations
python src/factorial_analysis.py --collisions    # pairs the representation cannot separate
python src/factorial_analysis.py --chemspace     # scaffolds, buffer sweep, bit occupancy
```

Every table it writes is indexed in `results/tables/README.md`, with the command
that produces it and the number of seeds it was run at.

### What it finds

Because the design is a complete factorial, the variance decomposition is exact
arithmetic rather than a model fit (`01_factorial_decomposition.csv`):

| term | HeLa | RAW 264.7 |
|---|---|---|
| A, head group | 34.10% | 6.39% |
| B, ester tail | 10.98% | 10.69% |
| C, isocyanide tail | 3.75% | 2.97% |
| A x B | 28.44% | 20.10% |
| A x C | 4.94% | **21.62%** |
| B x C | 3.19% | 5.44% |
| three-way + error | 14.60% | 32.80% |

Three consequences follow directly.

**Any additive explanation is capped by the design.** Summing per-component
contributions, which is what fragment attribution and additive feature-attribution
methods do, cannot account for more than R2 = 0.4883 in HeLa or 0.2005 in RAW. The
rest is interaction. In RAW the single largest term is the head-group-by-isocyanide
interaction at 21.62%, larger than any component on its own.

**Head-group effects are cell-type specific; tail effects transfer.** Across the 20
head groups, HeLa and RAW potency correlate at r = 0.10. Across the 12 ester tails,
r = 0.74 (`07b_crosscell_summary.csv`).

**Binary fingerprints cannot separate this library** (`14_fingerprint_variants.csv`,
ceilings are exact because all columns are bits or integer counts):

| representation | columns | distinct of 1,200 | ceiling, HeLa |
|---|---|---|---|
| Morgan r2, 2048 bits, binary | 2048 | 220 | 0.6264 |
| Morgan r2, 16384 bits, binary | 16384 | 220 | 0.6264 |
| Morgan r2, 2048 bits, **counts** | 2048 | 920 | 0.8856 |
| MACCS keys | 167 | 115 | 0.4361 |
| component identity, one-hot | 37 | 1200 | 1.0000 |

Widening the hash eightfold changes nothing, so these are not hash collisions:
different lipids genuinely share the same set of radius-2 substructures. Counting
rather than thresholding recovers most of the difference. What remains
indistinguishable under counts is 280 pairs in which carbon has moved between the
two tails at conserved total, which no count of local environments can see.

Consistent with that, a 37-column table naming which components were used
outperforms the 2052-column fingerprint matrix under random cross-validation, 0.6891
+/- 0.0092 against 0.4937 +/- 0.0064 in HeLa over five seeds
(`11_representation_ablation.csv`), and does so across ridge, random forest, SVR, MLP
and XGBoost alike (`15_model_families.csv`).

**Extrapolation depends on the learner more than the representation.**
`12_component_extrapolation.csv` holds out every level of one component block in
turn. Pooled R2 under such a protocol is largely a readout of how much variance the
*retained* blocks carry, so it is reported alongside the model-free oracle for those
blocks. The extrapolation question is answered by `level_slope_excess`: how much of a
never-seen component's potency level the model recovers, net of a structurally blind
reference that must score zero.

## 2. Prediction pipeline

### Quick start

```bash
git clone https://github.com/Hich00b/lnp-transfection-ml.git
cd lnp-transfection-ml/
pip install -r requirements.txt
python src/predict.py --smiles "CCCCCCCC/C=C\CCCCCCCC(=O)O" --reference data/raw/dataset.csv --model models/xgb_transfection.pkl
```

The output carries an applicability-domain flag. Predictions marked "OUTSIDE
validated domain" are extrapolation, not a confident number. Always check `in_domain`
before trusting a prediction. `notebooks/quick_predict.ipynb` does the same with no
local install.

**Scope.** The model is fitted on one Ugi three-component series with HeLa
transfection as the target. It is not a general LNP potency predictor, and head-group
behaviour in particular does not transfer to other cell types (see r = 0.10 above).

### Usage

```bash
# 1. Features: 2048 Morgan bits (FP_0..FP_2047) + MolWt, NumRotatableBonds, TPSA, MolLogP
python src/data_processing.py --input data/raw/dataset.csv --out-dir data/processed

# 2a. Random 5-fold cross-validation
python src/train.py --cv 5

# 2b. Murcko scaffold split
python src/train.py

# 2c. Buffered leave-one-cluster-out, 50 folds
python src/train.py --cv-clusters --distance-cutoff 0.1 --min-cluster-size 10

# 3. SHAP attribution, writes plots to models/
python src/evaluate.py --strict

# 4. Predict
python src/predict.py --input candidates.csv --reference data/raw/dataset.csv --output predictions.csv
```

Whichever training option is used, the deployed model is refit on all 1,200
compounds before being saved, so the saved `.pkl` does not depend on which protocol
produced the reported metric.

`src/evaluate.py` computes SHAP on the held-out set recorded in
`models/split_indices.csv` by the most recent `train.py` run. After `--cv-clusters`
there is no single held-out set, and it falls back to the whole dataset with a
warning. Use `--strict` to make that a hard error. Note also the additive ceiling
above: on this library no additive attribution can account for more than 49% of HeLa
variance, so SHAP output describes what the model learned rather than establishing a
mechanism.

### Multi-algorithm benchmark

`src/benchmark.py` runs five model families over the same buffered LOCO folds.

```bash
python src/benchmark.py                   # float64, scaled, cross-validated ridge penalty
python src/benchmark.py --config legacy   # reproduces the previously reported configuration

# SHAP stability across the same folds, without refitting the model comparison
python src/benchmark.py --shap --skip-models --shap-config published
python src/benchmark.py --shap --skip-models --shap-config reproducible
```

The default differs from the earlier version of this file in three ways that matter:
features stay in float64, the scale-sensitive models (ridge, SVR, MLP) are fitted
inside a `StandardScaler` pipeline, and ridge selects its penalty by cross-validation
within each training fold. Without scaling, `MolWt` in the hundreds sits alongside
2048 binary columns, which dominates the RBF kernel's `gamma='scale'` heuristic and
degrades the kernel. `--config legacy` is retained so the previously reported numbers
can still be regenerated and the size of the correction measured.

### Reported performance

Pooled out-of-fold metrics on the 1,200-lipid library, HeLa target:

| protocol | R2 | RMSE | MAE |
|---|---|---|---|
| Random 5-fold CV | 0.4901 +/- 0.0490 | 2.2925 | 1.7234 |
| Buffered LOCO, 50 folds | 0.3820 | 2.5789 | 1.9743 |

The buffered LOCO value differs from the 0.354 in the preprint because of library
version differences between environments; each is self-consistent within its own.
Pooled metrics are primary. Per-fold averages are unstable here, because a fold whose
held-out cluster has little internal spread has a near-zero R2 denominator.

## What the validation protocols do and do not test

This matters for reading any number above.

**Buffered similarity splitting** enforces a minimum Tanimoto distance between every
training and every test molecule and verifies it exhaustively, so the separation it
reports is exact. What it does not establish is generalisation to new chemotypes:
because the library is a complete factorial, every component of a held-out lipid
still appears in the training set in other combinations. The protocol measures
generalisation to unseen *combinations* of known components.

**Leave-one-component-out** (`--extended`) is the protocol that holds out an entire
head group, ester tail or isocyanide tail, so the model must place a component it has
never seen. That is the test for chemotype extrapolation, and the results are in
`12_component_extrapolation.csv`.

## Figures

`src/make_figures.py` redraws every figure in the manuscript from the committed
tables. It needs matplotlib, pandas and numpy; figure 10 additionally needs RDKit
to decode and draw the fingerprint environments.

```bash
python src/make_figures.py                     # all 13 figures to results/figures/
python src/make_figures.py --figures 9 10      # selected figures
python src/make_figures.py --figures 51 52 53  # supplementary S1, S2, S3
```

No figure recomputes anything. If a table changes, rerun the command that writes
it and then redraw.

## Repository structure

```text
lnp-transfection-ml/
├── data/
│   ├── raw/
│   │   ├── dataset.csv                      # SMILES + HeLa target (prediction pipeline)
│   │   └── AGILE_smiles_with_value_group.csv # + component columns (factorial analysis)
│   └── processed/                            # generated, not committed
├── src/
│   ├── factorial_analysis.py   # factorial decomposition, ceilings, extrapolation
│   ├── benchmark.py            # five model families over buffered LOCO folds
│   ├── data_processing.py      # SMILES -> Morgan FP + descriptors
│   ├── train.py                # XGBoost + CV / scaffold / buffered LOCO
│   ├── evaluate.py             # SHAP TreeExplainer + plots
│   ├── make_figures.py         # all manuscript figures from the committed tables
│   └── predict.py              # inference on new SMILES
├── results/
│   ├── tables/                 # 42 result tables + README indexing them
│   └── figures/                # 13 figures, regenerated by make_figures.py
├── reproducibility/            # cross-platform probes + input integrity check
├── models/                     # pre-trained .pkl, SHAP artefacts (plots not committed)
├── notebooks/
│   ├── colab_runner.ipynb      # full prediction pipeline
│   └── quick_predict.ipynb     # prediction only
├── THIRD_PARTY_NOTICES.md
├── LICENSE
└── requirements.txt
```

## Reproducibility

The round count chosen by XGBoost early stopping is sensitive to the library build,
and pooled R2 has been observed to move by up to 0.012 between xgboost patch
releases, which exceeds the seed-to-seed standard deviation. Pin the versions
reported in the methods when regenerating any published figure. Seed counts differ
between tables because the runs differ in cost; each table states its own `n_seeds`,
and a table at one seed carries no standard deviation and should be read as
provisional.

**Two XGBoost settings are not reproducible across platforms.** At a fixed seed and
on byte-identical inputs, this pipeline produces different fitted trees on Windows
and on Linux. Isolating it by holding one sampler at a time fixed shows two separate
causes: `colsample_bytree < 1.0` differs across platforms under both `hist` and
`exact`, because the column shuffle is implementation-defined; `subsample < 1.0`
under `tree_method='hist'` differs across platforms and with thread count, while
being stable under `exact`. With both samplers off, Windows and Linux agree bitwise.
Neither numpy, scikit-learn's `train_test_split` nor the shap and xgboost patch
versions contribute: each was tested separately and exonerated.

The default `XGB_PARAMS` use `subsample=0.8`, `colsample_bytree=0.8` and `hist`, so
they hit both. Pooled R2 is insensitive to this and agrees to four decimals across
platforms, but per-feature SHAP magnitudes are not: one feature moved 20% and another
changed its top-ten fold count from 15 to 23. For any result that has to be checkable
on another machine, use

```bash
python src/benchmark.py --shap --skip-models --shap-config reproducible
```

which sets `tree_method='exact'` and `colsample_bytree=1.0`. The three probes that
isolate this, and the script that verifies the model inputs against the raw file,
are in `reproducibility/` with their expected output. Verified identical on
Windows and Linux: all 15 ranked features agree on mean, SD, coefficient of variation
and fold count, and the split is identical at 814 train, 237 test, 149 buffered out
with zero leakage violations on both. Feature ranking is largely but not entirely
preserved between the two configurations: Spearman +0.951 over the common features,
with the top eight in the same order apart from one adjacent swap, but one feature
falls from rank 9 to rank 128. `RandomForest` with `n_jobs=-1` is likewise not
bitwise reproducible.

## Licence

This repository is MIT licensed (`LICENSE`). The redistributed AGILE data is covered
separately; see `THIRD_PARTY_NOTICES.md`.
