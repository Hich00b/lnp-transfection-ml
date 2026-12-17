"""Factorial analysis of the AGILE ionizable-lipid library, in two cell lines.

The AGILE experimental library is a *complete, single-replicate* three-factor
factorial design: 20 ionizable amine head groups (A) x 12 ester-linked alkyl
tails (B) x 5 isocyanide-functionalized tails (C) = 1200 lipids, every cell
observed exactly once, assayed in both HeLa and RAW 264.7. That structure
permits an exact, model-free variance decomposition, which this module computes
and then uses as ground truth for a representation benchmark.

The headline result is a contrast between the two cell lines: the head-group
main effect carries about a third of the variance in HeLa and a small fraction
of it in RAW 264.7, while the tail effects and the head-group-by-tail
interaction transfer largely unchanged. Head-group structure-activity claims
drawn from a single cell line are therefore claims about that cell line.

Results produced (each table carries a ``cell_line`` column):

1. ``01_factorial_decomposition`` -- exact sums of squares for the three main
   effects and the three two-way interactions, with the three-way term pooled
   with experimental error (a single replicate per cell cannot separate them).
2. ``02_oracle_component_R2`` -- R^2 from predicting each lipid by its
   component group mean, for every subset of {A, B, C}.
3. ``03_headgroup_response`` -- mean, SD and n of measured potency per head
   group.
4. ``04_tail_response`` -- the same for the 12 ester tails, with chain length,
   unsaturation and branching, and their correlations with potency.
5. ``05_interaction_structure`` -- singular value decomposition of the 20 x 12
   A x B interaction residual matrix, with PC1 loadings.
6. ``06_activity_cliffs`` -- all 190 head-group pairs with ECFP4 Tanimoto
   similarity against potency gap.
7. ``07_crosscell_comparison`` -- head-group and tail potency side by side in
   both cell lines, with rank correlations.
8. ``08_model_comparison`` and ``09_LOHGO_per_fold`` -- the representation
   benchmark (``--benchmark``).
9. ``10_component_label_key`` -- integer codes used for one-hot columns.
10. ``11_representation_ablation`` -- every representation under random CV
    against its own exact ceiling (``--extended``).
11. ``12_component_extrapolation`` and ``12b_..._per_fold`` -- leave-one-level-out
    over each component block, with level recovery (``--extended``).
12. ``13_hyperparameter_sweep`` -- tree depth by column subsampling for the two
    main representations (``--sweep``).
13. ``14_fingerprint_variants`` -- Morgan fingerprints at radius 2 and 3, 2048
    and 16384 bits, binary and count, plus MACCS keys, each against its exact
    ceiling (``--fingerprints``).
14. ``15_model_families`` -- representation crossed with ridge, random forest,
    SVR, MLP and XGBoost (``--families``; add ``--families-lohgo`` for the
    extrapolation protocol).

Evaluation protocols:

* ``random_cv`` -- random 5-fold cross-validation, pooled out-of-fold metrics.
  Each held-out lipid is an unobserved (A,B,C) *combination* whose components
  all appear in training, so this measures interpolation within the design.
* ``LOHGO`` -- leave-one-head-group-out, 20 folds of 60 lipids. Each fold holds
  out an entire amine head group, so the model must place a chemotype it has
  never seen.
* ``LOTO`` and ``LOICO`` (``--extended``) -- the same construction over the 12
  ester tails and the 5 isocyanide tails.

Pooled R^2 is not comparable across the three leave-one-block-out protocols.
Holding out a block removes its main effect and every interaction it belongs
to, so what remains predictable differs by protocol; ``12_component_extrapolation``
therefore reports the model-free oracle for the retained blocks alongside each
pooled figure. The extrapolation question is answered by ``level_slope``, the
slope of a held-out level's predicted mean on its observed mean, for which a
structurally blind model scores zero by construction.

Representations compared (the first two only under ``--extended``):

* ``desc4`` -- MolWt, NumRotatableBonds, TPSA and MolLogP alone.
* ``fp2048`` -- the 2048 ECFP4 bits alone.
* ``ecfp4`` -- 2048-bit ECFP4 (Morgan, radius 2) plus the four descriptors.
  This is the representation used in the manuscript.
* ``onehot`` -- 37 indicator columns for component identity (20 + 12 + 5).
* ``onehot_ab`` -- the above plus 240 explicit A x B interaction indicators.

Each representation is reported against its own ceiling: lipids whose feature
rows are identical must receive identical predictions, so the best attainable
R^2 is fixed by the collision structure and no model or hyperparameter setting
can exceed it. The 2048 ECFP4 bits collapse 1200 lipids onto 220 distinct
vectors, which bounds what the fingerprint alone can do, and that bound is
exact because the features are binary. Ceilings for the two representations
carrying continuous descriptors depend on the precision at which two descriptor
values count as equal, so they are computed at a declared rounding
(``CEILING_DECIMALS``) and flagged as tolerance-dependent in the output table.

Data requirement
----------------
``data/raw/dataset.csv`` carries only ``SMILES`` and ``Transfection`` and so
cannot support this analysis. The component columns and the second cell line
come from AGILE's own released table,
``data/raw/AGILE_smiles_with_value_group.csv`` (columns
``combined_mol_SMILES``, ``A_smiles``, ``B_smiles``, ``C_smiles``,
``expt_Hela``, ``expt_Raw``), redistributed under the MIT License of
https://github.com/bowang-lab/AGILE (Copyright (c) 2023 Haotian Cui,
Shihao Ma, WangLab @ U of T). See THIRD_PARTY_NOTICES.md.

Run as a CLI::

    python src/factorial_analysis.py                       # descriptive, seconds
    python src/factorial_analysis.py --benchmark            # adds models, slow
    python src/factorial_analysis.py --extended             # ablation + extrapolation
    python src/factorial_analysis.py --sweep                # hyperparameter grid
    python src/factorial_analysis.py --fingerprints         # Morgan variants
    python src/factorial_analysis.py --families             # models x representations
    python src/factorial_analysis.py --benchmark --cells hela --seeds 42

The benchmark costs roughly 8 minutes per cell line per seed, dominated by the
ECFP4 arm under LOHGO, so ``--benchmark`` with the default five seeds and both
cell lines runs for over an hour. ``--extended`` costs about the same again, and
``--sweep`` about 50 minutes per seed for both cell lines (hence its own
``--sweep-seeds``, defaulting to one). The descriptive results need no model and
are unaffected by all three flags.

Reproducibility note: the early-stopping round count selected by
``fit_xgboost`` is sensitive to the xgboost build, and pooled R^2 has been
observed to move by up to 0.012 between patch releases, which exceeds the
seed-to-seed SD. Pin the library versions reported in the manuscript's methods
when regenerating any published figure.
"""

from __future__ import annotations

import argparse
import logging
import os
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

RDLogger.DisableLog("rdApp.*")
LOGGER = logging.getLogger(__name__)

# Hyperparameters, identical to those used for the manuscript's XGBoost model.
XGB_PARAMS: Dict[str, object] = dict(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1,
    reg_lambda=1.0,
    objective="reg:squarederror",
    n_jobs=-1,
)
EARLY_STOPPING_ROUNDS = 50
INTERNAL_VAL_FRAC = 0.1

# AGILE's column names, and the cell lines they correspond to.
SMILES_COL = "combined_mol_SMILES"
COMPONENT_COLS = ["A_smiles", "B_smiles", "C_smiles"]
CELL_LINES = {"hela": "expt_Hela", "raw": "expt_Raw"}
CELL_LABELS = {"hela": "HeLa", "raw": "RAW 264.7"}


# --------------------------------------------------------------------------- #
# Data loading and featurization
# --------------------------------------------------------------------------- #
def load_agile(path: str, cross_check: str | None = None) -> pd.DataFrame:
    """Load AGILE's table; optionally verify it against the derived dataset.csv."""
    df = pd.read_csv(path)
    required = [SMILES_COL] + COMPONENT_COLS + list(CELL_LINES.values())
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df = df[required].rename(columns={SMILES_COL: "SMILES"})
    if df.isna().any().any():
        raise ValueError("AGILE table contains missing values")
    LOGGER.info("Loaded %d lipids from %s", len(df), path)

    cells = df.groupby(COMPONENT_COLS).size()
    if cells.min() != 1 or cells.max() != 1:
        raise ValueError(
            "Design is not a complete single-replicate factorial "
            f"(cell counts range {cells.min()}-{cells.max()})"
        )
    n_a, n_b, n_c = (df[c].nunique() for c in COMPONENT_COLS)
    if n_a * n_b * n_c != len(df):
        raise ValueError(f"Design is incomplete: {n_a}x{n_b}x{n_c} != {len(df)} rows")
    LOGGER.info("Verified complete single-replicate factorial %dx%dx%d", n_a, n_b, n_c)

    if cross_check and os.path.exists(cross_check):
        ref = pd.read_csv(cross_check)
        if not (ref["SMILES"].values == df["SMILES"].values).all():
            raise ValueError(f"SMILES in {cross_check} do not match {path} row for row")
        delta = np.abs(ref["Transfection"].values - df["expt_Hela"].values).max()
        if delta > 1e-9:
            raise ValueError(f"Target mismatch against {cross_check}: max |diff| = {delta:g}")
        LOGGER.info("Cross-check against %s passed (identical SMILES and HeLa targets)", cross_check)
    return df


def featurize_ecfp4(smiles: Sequence[str], n_bits: int = 2048, radius: int = 2) -> pd.DataFrame:
    """ECFP4 bits plus four physicochemical descriptors, descriptors first.

    Column order matches ``src/data_processing.py`` so that results are directly
    comparable with the manuscript's pipeline.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    records: List[Dict[str, float]] = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES: {smi!r}")
        rec: Dict[str, float] = {
            "MolWt": Descriptors.MolWt(mol),
            "NumRotatableBonds": Descriptors.NumRotatableBonds(mol),
            "TPSA": Descriptors.TPSA(mol),
            "MolLogP": Descriptors.MolLogP(mol),
        }
        bits = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        rec.update({f"FP_{i}": int(b) for i, b in enumerate(bits)})
        records.append(rec)
    X = pd.DataFrame.from_records(records)
    LOGGER.info("Built ECFP4 feature matrix %s", X.shape)
    return X


def encode_components(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One-hot component matrices plus the integer-code key.

    Component SMILES are replaced by short integer codes because isocyanide
    SMILES contain square brackets, which XGBoost rejects in feature names.
    """
    key_rows: List[Dict[str, str]] = []

    def code(values: np.ndarray, prefix: str) -> np.ndarray:
        levels = sorted(set(values))
        mapping = {s: f"{prefix}{i:02d}" for i, s in enumerate(levels)}
        key_rows.extend({"block": prefix, "label": lab, "smiles": s} for s, lab in mapping.items())
        return np.array([mapping[v] for v in values])

    codes = [code(df[c].values, p) for c, p in zip(COMPONENT_COLS, "ABC")]
    ab = np.array([f"AB_{a[1:]}_{b[1:]}" for a, b in zip(codes[0], codes[1])])
    oh = lambda v: pd.get_dummies(pd.Series(v)).astype(np.uint8)  # noqa: E731

    X_onehot = pd.concat([oh(c) for c in codes], axis=1)
    X_onehot_ab = pd.concat([X_onehot, oh(ab)], axis=1)
    LOGGER.info("One-hot matrices: %s and %s", X_onehot.shape, X_onehot_ab.shape)
    return X_onehot, X_onehot_ab, pd.DataFrame(key_rows)


# --------------------------------------------------------------------------- #
# Result 1: exact variance decomposition
# --------------------------------------------------------------------------- #
def factorial_decomposition(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Exact sums of squares for a complete single-replicate 3-factor factorial."""
    y = df[target].values
    grand = y.mean()
    sst = ((y - grand) ** 2).sum()
    A, B, C = COMPONENT_COLS

    def ss_main(col: str) -> float:
        return float(((df.groupby(col)[target].transform("mean") - grand) ** 2).sum())

    def ss_two(c1: str, c2: str, s1: float, s2: float) -> float:
        joint = ((df.groupby([c1, c2])[target].transform("mean") - grand) ** 2).sum()
        return float(joint - s1 - s2)

    ss_a, ss_b, ss_c = ss_main(A), ss_main(B), ss_main(C)
    ss_ab = ss_two(A, B, ss_a, ss_b)
    ss_ac = ss_two(A, C, ss_a, ss_c)
    ss_bc = ss_two(B, C, ss_b, ss_c)
    ss_resid = sst - ss_a - ss_b - ss_c - ss_ab - ss_ac - ss_bc

    n_a, n_b, n_c = (df[c].nunique() for c in COMPONENT_COLS)
    terms = [
        ("A head group", ss_a, n_a - 1),
        ("B ester tail", ss_b, n_b - 1),
        ("C isocyanide tail", ss_c, n_c - 1),
        ("A x B", ss_ab, (n_a - 1) * (n_b - 1)),
        ("A x C", ss_ac, (n_a - 1) * (n_c - 1)),
        ("B x C", ss_bc, (n_b - 1) * (n_c - 1)),
        ("A x B x C + error", ss_resid, (n_a - 1) * (n_b - 1) * (n_c - 1)),
    ]
    out = pd.DataFrame(
        [
            {"component": n, "sum_sq": ss, "pct_variance": 100.0 * ss / sst,
             "df": d, "mean_sq": ss / d}
            for n, ss, d in terms
        ]
    )
    out.loc[len(out)] = {"component": "TOTAL", "sum_sq": sst, "pct_variance": 100.0,
                         "df": len(y) - 1, "mean_sq": np.nan}
    return out


# --------------------------------------------------------------------------- #
# Result 2: model-free component oracles
# --------------------------------------------------------------------------- #
def component_oracles(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """R^2 of predicting each lipid by its component group mean, no model."""
    y = df[target].values
    names = dict(zip("ABC", COMPONENT_COLS))
    subsets = [["A"], ["B"], ["C"], ["A", "B"], ["A", "C"], ["B", "C"], ["A", "B", "C"]]
    rows = []
    for subset in subsets:
        cols = [names[s] for s in subset]
        pred = df.groupby(cols)[target].transform("mean").values
        rows.append({"predictor": "+".join(subset), "oracle_R2": r2_score(y, pred)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Results 3 and 4: component response tables
# --------------------------------------------------------------------------- #
def component_response(df: pd.DataFrame, target: str, col: str) -> pd.DataFrame:
    """Observed potency per level of one component, weakest first."""
    tab = (
        df.groupby(col)[target]
        .agg(potency_mean="mean", potency_sd="std", n="count")
        .sort_values("potency_mean")
        .reset_index()
        .rename(columns={col: "component_smiles"})
    )
    tab.insert(0, "rank", range(1, len(tab) + 1))
    return tab


def tail_descriptors(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ester-tail potency with chain length, unsaturation and branching.

    These three variables are pre-specified on mechanistic grounds (acyl chain
    length and degree of unsaturation are the standard axes along which lipid
    tails are varied), not selected from a wider screen, so the correlations
    below are not corrected for multiplicity. With only 12 tails they remain
    underpowered. Chain length and unsaturation are only weakly related in this
    library (the printed confound statistic quantifies it), so their effects are
    largely separable, but n = 12 cannot resolve them cleanly.
    """
    tab = component_response(df, target, "B_smiles")
    rows = []
    for smi in tab["component_smiles"]:
        mol = Chem.MolFromSmiles(smi)
        rows.append({
            "n_carbon": sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C"),
            "n_CC_double": sum(
                1 for b in mol.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE
                and b.GetBeginAtom().GetSymbol() == "C"
                and b.GetEndAtom().GetSymbol() == "C"
            ),
            "n_triple": sum(1 for b in mol.GetBonds()
                            if b.GetBondType() == Chem.BondType.TRIPLE),
            "n_branch_carbon": sum(1 for a in mol.GetAtoms()
                                   if a.GetSymbol() == "C" and a.GetDegree() > 2),
            "TPSA": Descriptors.TPSA(mol),
            "MolLogP": Descriptors.MolLogP(mol),
            "HBA": rdMolDescriptors.CalcNumHBA(mol),
        })
    tab = pd.concat([tab, pd.DataFrame(rows)], axis=1)

    corr = []
    for c in ["n_carbon", "n_CC_double", "n_triple", "n_branch_carbon",
              "TPSA", "MolLogP", "HBA"]:
        if tab[c].std() == 0:
            continue
        r, p = pearsonr(tab["potency_mean"], tab[c])
        corr.append({"descriptor": c, "pearson_r": r, "pearson_p": p,
                     "spearman_r": spearmanr(tab["potency_mean"], tab[c]).statistic,
                     "n": len(tab)})
    corr_df = pd.DataFrame(corr)
    # the confound worth reporting alongside
    rc, pc = pearsonr(tab["n_carbon"], tab["n_CC_double"])
    corr_df.attrs["confound"] = (rc, pc)
    return tab, corr_df


# --------------------------------------------------------------------------- #
# Result 5: structure of the A x B interaction
# --------------------------------------------------------------------------- #
def interaction_structure(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """SVD of the A x B interaction residual matrix.

    The residual removes the grand mean and both main effects, so what remains
    is interaction only. A near rank-one structure means the interaction is
    essentially one axis: certain head groups pair well with certain tails.
    The sign of a singular vector is arbitrary, so it is fixed here by forcing
    the largest-magnitude tail loading to be positive.
    """
    A, B = COMPONENT_COLS[0], COMPONENT_COLS[1]
    piv = df.pivot_table(index=A, columns=B, values=target, aggfunc="mean")
    grand = df[target].mean()
    resid = (piv.values
             - piv.mean(axis=1).values[:, None]
             - piv.mean(axis=0).values[None, :]
             + grand)
    U, S, Vt = np.linalg.svd(resid, full_matrices=False)
    share = S**2 / (S**2).sum()

    sign = np.sign(Vt[0][np.argmax(np.abs(Vt[0]))]) or 1.0
    spectrum = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(S))],
        "singular_value": S,
        "pct_of_interaction": 100.0 * share,
    })
    loadings = pd.concat([
        pd.DataFrame({"block": "A_head_group", "component_smiles": piv.index,
                      "PC1_loading": sign * U[:, 0] * S[0]}),
        pd.DataFrame({"block": "B_ester_tail", "component_smiles": piv.columns,
                      "PC1_loading": sign * Vt[0] * S[0]}),
    ], ignore_index=True)
    return spectrum, loadings


# --------------------------------------------------------------------------- #
# Result 6: head-group activity cliffs
# --------------------------------------------------------------------------- #
def activity_cliffs(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """ECFP4 similarity against potency gap, for every head-group pair.

    A smooth structure-activity landscape would show similarity and potency gap
    clearly anti-correlated. The companion statistic is how well a
    similarity-weighted average of the other head groups predicts each one: a
    proxy for what any similarity-based model can achieve.
    """
    A = COMPONENT_COLS[0]
    pot = df.groupby(A)[target].mean()
    heads = list(pot.index)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(h)) for h in heads]

    rows = []
    for i in range(len(heads)):
        for j in range(i + 1, len(heads)):
            rows.append({
                "head_group_1": heads[i], "head_group_2": heads[j],
                "potency_1": pot[heads[i]], "potency_2": pot[heads[j]],
                "tanimoto_ecfp4": DataStructs.TanimotoSimilarity(fps[i], fps[j]),
                "potency_gap": abs(pot[heads[i]] - pot[heads[j]]),
            })
    pairs = pd.DataFrame(rows).sort_values(
        ["tanimoto_ecfp4", "potency_gap"], ascending=[False, False]
    )

    sim = np.array([[DataStructs.TanimotoSimilarity(a, b) for b in fps] for a in fps])
    np.fill_diagonal(sim, 0.0)
    nbr = np.array([float(np.dot(sim[i] / sim[i].sum(), pot.values)) for i in range(len(heads))])
    stats = {
        "r_similarity_vs_gap": pearsonr(pairs.tanimoto_ecfp4, pairs.potency_gap)[0],
        "p_similarity_vs_gap": pearsonr(pairs.tanimoto_ecfp4, pairs.potency_gap)[1],
        "r_neighbour_mean_vs_observed": pearsonr(pot.values, nbr)[0],
        "n_pairs": len(pairs),
    }
    return pairs, stats


# --------------------------------------------------------------------------- #
# Result 7: cross-cell-line comparison
# --------------------------------------------------------------------------- #
def crosscell_comparison(df: pd.DataFrame, cells: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Component potency in each cell line side by side, with rank agreement."""
    if len(cells) < 2:
        return pd.DataFrame(), pd.DataFrame()
    frames, summary = [], []
    for block, col in zip(["A_head_group", "B_ester_tail", "C_isocyanide_tail"], COMPONENT_COLS):
        tab = pd.DataFrame({"block": block, "component_smiles": sorted(df[col].unique())})
        for cell in cells:
            means = df.groupby(col)[CELL_LINES[cell]].mean()
            tab[f"potency_{cell}"] = tab["component_smiles"].map(means)
            tab[f"rank_{cell}"] = tab[f"potency_{cell}"].rank()
        frames.append(tab)
        c0, c1 = cells[0], cells[1]
        summary.append({
            "block": block, "n_levels": len(tab),
            "pearson_r": pearsonr(tab[f"potency_{c0}"], tab[f"potency_{c1}"])[0],
            "spearman_r": spearmanr(tab[f"potency_{c0}"], tab[f"potency_{c1}"]).statistic,
            f"range_{c0}": tab[f"potency_{c0}"].max() - tab[f"potency_{c0}"].min(),
            f"range_{c1}": tab[f"potency_{c1}"].max() - tab[f"potency_{c1}"].min(),
        })
    per_lipid = {
        "block": "per_lipid", "n_levels": len(df),
        "pearson_r": pearsonr(df[CELL_LINES[cells[0]]], df[CELL_LINES[cells[1]]])[0],
        "spearman_r": spearmanr(df[CELL_LINES[cells[0]]], df[CELL_LINES[cells[1]]]).statistic,
    }
    return pd.concat(frames, ignore_index=True), pd.concat(
        [pd.DataFrame(summary), pd.DataFrame([per_lipid])], ignore_index=True
    )


# --------------------------------------------------------------------------- #
# Results 8 and 9: representation benchmark
# --------------------------------------------------------------------------- #
def fit_xgboost(X: pd.DataFrame, y: pd.Series, seed: int,
                params: Dict[str, object] | None = None):
    """Early-stopped XGBoost, then refit on the full training fold.

    Rounds are chosen on a shuffled 90/10 split carved from the training fold
    only, then the model is refit on all training rows with that round count.
    No held-out data enters this choice.

    ``params`` overrides individual entries of ``XGB_PARAMS``; the default of
    ``None`` reproduces the manuscript's settings exactly, so every existing
    call site is unaffected.
    """
    from xgboost import XGBRegressor

    P = dict(XGB_PARAMS) if params is None else {**XGB_PARAMS, **params}
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=INTERNAL_VAL_FRAC, random_state=seed, shuffle=True
    )
    probe = XGBRegressor(**P, random_state=seed,
                         early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    probe.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    best = getattr(probe, "best_iteration", None)
    n_rounds = int(best) + 1 if best is not None else int(P["n_estimators"])
    final = XGBRegressor(**{**P, "n_estimators": n_rounds}, random_state=seed)
    final.fit(X, y, verbose=False)
    return final


def _pooled(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {"R2": r2_score(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred))}


def run_benchmark(
    features: Dict[str, pd.DataFrame],
    df: pd.DataFrame,
    cells: Sequence[str],
    seeds: Sequence[int],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Both protocols x all representations x all seeds x all cell lines.

    The third frame is the out-of-fold prediction dump: one row per lipid for
    each cell line, protocol and representation, for the first seed only, so
    that predictions and residuals can be looked at without refitting. It is
    copied out of the same ``pred`` arrays the pooled metrics are computed
    from, so it changes no number here.
    """
    runs: List[Dict[str, object]] = []
    per_fold: List[Dict[str, object]] = []
    preds: List[pd.DataFrame] = []
    n = len(df)
    A = df[COMPONENT_COLS[0]].values
    lohgo = [(h, np.where(A != h)[0], np.where(A == h)[0]) for h in sorted(set(A))]
    fold_lohgo = np.zeros(n, dtype=int)
    for k, (_head, _tr, _te) in enumerate(lohgo, start=1):
        fold_lohgo[_te] = k

    for cell in cells:
        y = df[CELL_LINES[cell]]
        for seed in seeds:
            rcv = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.arange(n)))
            fold_rcv = np.zeros(n, dtype=int)
            for k, (_tr, _te) in enumerate(rcv, start=1):
                fold_rcv[_te] = k
            for name, X in features.items():
                pred = np.zeros(n)
                for tr, te in rcv:
                    pred[te] = fit_xgboost(X.iloc[tr], y.iloc[tr], seed).predict(X.iloc[te])
                runs.append({"cell_line": cell, "protocol": "random_cv", "features": name,
                             "seed": seed, "folds": len(rcv), "n_eval": n,
                             **_pooled(y.values, pred)})
                LOGGER.info("%-5s seed %d  random_cv  %-10s R2=%+.4f",
                            cell, seed, name, runs[-1]["R2"])
                if seed == seeds[0]:
                    preds.append(pd.DataFrame({
                        "cell_line": cell, "protocol": "random_cv",
                        "features": name, "seed": seed, "fold": fold_rcv,
                        "held_out": "", "row": np.arange(n),
                        "smiles": df["SMILES"].values,
                        "y_true": y.values, "y_pred": pred}))
            for name, X in features.items():
                pred = np.zeros(n)
                for head, tr, te in lohgo:
                    p = fit_xgboost(X.iloc[tr], y.iloc[tr], seed).predict(X.iloc[te])
                    pred[te] = p
                    obs = y.iloc[te]
                    per_fold.append({"cell_line": cell, "features": name, "seed": seed,
                                     "head_group": head, "n": len(te),
                                     "R2": r2_score(obs, p), "obs_mean": float(obs.mean()),
                                     "pred_mean": float(p.mean()),
                                     "bias": float(p.mean() - obs.mean())})
                runs.append({"cell_line": cell, "protocol": "LOHGO", "features": name,
                             "seed": seed, "folds": len(lohgo), "n_eval": n,
                             **_pooled(y.values, pred)})
                LOGGER.info("%-5s seed %d  LOHGO      %-10s R2=%+.4f",
                            cell, seed, name, runs[-1]["R2"])
                if seed == seeds[0]:
                    preds.append(pd.DataFrame({
                        "cell_line": cell, "protocol": "LOHGO",
                        "features": name, "seed": seed, "fold": fold_lohgo,
                        "held_out": A, "row": np.arange(n),
                        "smiles": df["SMILES"].values,
                        "y_true": y.values, "y_pred": pred}))

    runs_df = pd.DataFrame(runs)
    summary = (
        runs_df.groupby(["cell_line", "protocol", "features"])
        .agg(n_seeds=("seed", "nunique"), folds=("folds", "first"), n_eval=("n_eval", "first"),
             R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
             RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
             MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"))
        .reset_index()
    )
    dump = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return summary, pd.DataFrame(per_fold), dump


# --------------------------------------------------------------------------- #
# Results 11-13: extended representation analysis
# --------------------------------------------------------------------------- #
DESC_COLS = ["MolWt", "NumRotatableBonds", "TPSA", "MolLogP"]

SWEEP_DEPTHS = (6, 8, 10, 12, 16)
SWEEP_COLSAMPLE = (0.05, 0.1, 0.3, 0.8)

# Each protocol holds out every level of one component block in turn. The third
# entry names the blocks that survive in training, whose model-free oracle R^2
# bounds what any model could score under that protocol.
LOCBO_PROTOCOLS: Dict[str, Tuple[str, str, str]] = {
    "LOHGO": (COMPONENT_COLS[0], "A", "B+C"),
    "LOTO": (COMPONENT_COLS[1], "B", "A+C"),
    "LOICO": (COMPONENT_COLS[2], "C", "A+B"),
}


def build_representations(df: pd.DataFrame) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """All five representations, plus the integer-code key for the one-hot columns.

    ``desc4`` and ``fp2048`` are the two halves of ``ecfp4``, split so that the
    contribution of the physicochemical descriptors can be measured separately
    from the fingerprint bits.
    """
    X_ecfp4 = featurize_ecfp4(df["SMILES"].values)
    X_onehot, X_onehot_ab, key = encode_components(df)
    fp_cols = [c for c in X_ecfp4.columns if c.startswith("FP_")]
    reps = {
        "desc4": X_ecfp4[DESC_COLS].copy(),
        "fp2048": X_ecfp4[fp_cols].copy(),
        "ecfp4": X_ecfp4,
        "onehot": X_onehot,
        "onehot_ab": X_onehot_ab,
    }
    return reps, key


CEILING_DECIMALS = 6


def representation_ceiling(X: pd.DataFrame, y: pd.Series,
                           decimals: int = CEILING_DECIMALS) -> Tuple[float, int, bool]:
    """Highest R^2 any function of these features can reach.

    Lipids with identical feature rows must receive identical predictions, so
    the optimum assigns each collision group its own mean. No model family and
    no hyperparameter setting can exceed it.

    The quantity is exact only when every column is discrete, as for bit
    vectors and indicator columns; there the third return value is True. With
    continuous columns the answer depends on the precision at which two values
    count as equal, because float noise in the last decimals of a descriptor
    would otherwise be treated as information a model could exploit. Such
    columns are therefore rounded to ``decimals`` first and the ceiling is
    reported as tolerance-dependent (third value False), so it must be quoted
    with its precision or not at all.
    """
    yv = np.asarray(y, dtype=float)
    exact = all(pd.api.types.is_integer_dtype(d) or pd.api.types.is_bool_dtype(d)
                for d in X.dtypes)
    Xk = X if exact else X.round(decimals)
    keys = Xk.astype(str).agg("|".join, axis=1).values
    s = pd.Series(yv)
    within = float((s - s.groupby(keys).transform("mean")).pow(2).sum())
    total = float(((yv - yv.mean()) ** 2).sum())
    return 1.0 - within / total, int(pd.unique(keys).size), exact


def random_cv_pooled(X: pd.DataFrame, y: pd.Series, seed: int,
                     params: Dict[str, object] | None = None) -> Dict[str, float]:
    """Pooled out-of-fold metrics from random 5-fold CV, folds as in run_benchmark."""
    n = len(X)
    pred = np.zeros(n)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(np.arange(n)):
        pred[te] = fit_xgboost(X.iloc[tr], y.iloc[tr], seed, params).predict(X.iloc[te])
    return _pooled(np.asarray(y), pred)


def run_ablation(reps: Dict[str, pd.DataFrame], df: pd.DataFrame,
                 cells: Sequence[str], seeds: Sequence[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Result 11: every representation under random CV, against its own ceiling.

    ``pct_of_ceiling`` separates two different failures: a representation that
    cannot distinguish the lipids at all (low ceiling) from one that carries the
    information in a form the model cannot use (high ceiling, low fraction).

    Only rows with ``ceiling_exact`` true carry a tolerance-free ceiling, which
    here means ``fp2048``, ``onehot`` and ``onehot_ab``. For the two
    representations holding continuous descriptors the ceiling is quoted at
    ``ceiling_decimals`` and should not be reported without it.
    """
    rows: List[Dict[str, object]] = []
    for cell in cells:
        y = df[CELL_LINES[cell]]
        for name, X in reps.items():
            ceiling, n_distinct, exact = representation_ceiling(X, y)
            for seed in seeds:
                met = random_cv_pooled(X, y, seed)
                rows.append({"cell_line": cell, "representation": name,
                             "n_features": X.shape[1], "distinct_rows": n_distinct,
                             "ceiling_R2": ceiling, "ceiling_exact": exact,
                             "ceiling_decimals": None if exact else CEILING_DECIMALS,
                             "seed": seed, **met})
            LOGGER.info("%-5s ablation %-10s (%4d cols, %4d distinct, ceiling %.4f%s) "
                        "R2=%+.4f", cell, name, X.shape[1], n_distinct, ceiling,
                        "" if exact else f" at {CEILING_DECIMALS}dp",
                        float(np.mean([r["R2"] for r in rows[-len(seeds):]])))
    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby(["cell_line", "representation"])
        .agg(n_features=("n_features", "first"), distinct_rows=("distinct_rows", "first"),
             ceiling_R2=("ceiling_R2", "first"), ceiling_exact=("ceiling_exact", "first"),
             ceiling_decimals=("ceiling_decimals", "first"), n_seeds=("seed", "nunique"),
             R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
             RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"))
        .reset_index()
    )
    summary["pct_of_ceiling"] = 100.0 * summary["R2_mean"] / summary["ceiling_R2"]
    return summary, runs


def leave_one_component_out(X: pd.DataFrame, y: pd.Series, df: pd.DataFrame,
                            block_col: str, seed: int) -> Tuple[Dict[str, float], pd.DataFrame]:
    """One pass of leave-one-level-out over a single component block."""
    values = df[block_col].values
    folds = [(lv, np.where(values != lv)[0], np.where(values == lv)[0])
             for lv in sorted(set(values))]
    pred = np.zeros(len(df))
    rows: List[Dict[str, object]] = []
    for level, tr, te in folds:
        p = fit_xgboost(X.iloc[tr], y.iloc[tr], seed).predict(X.iloc[te])
        pred[te] = p
        obs = y.iloc[te]
        rows.append({"level": level, "n": len(te), "R2": r2_score(obs, p),
                     "obs_mean": float(obs.mean()), "pred_mean": float(p.mean()),
                     "bias": float(p.mean() - obs.mean())})
    return _pooled(np.asarray(y), pred), pd.DataFrame(rows)


def run_locbo(reps: Dict[str, pd.DataFrame], df: pd.DataFrame, cells: Sequence[str],
              seeds: Sequence[int],
              which: Sequence[str] = ("ecfp4", "onehot")) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Result 12: extrapolation to an unseen level of each component block.

    Pooled R^2 under these protocols is largely a readout of how much variance
    the *retained* blocks carry, which is why ``retained_oracle_R2`` is reported
    beside it: holding out a block removes its main effect and every
    interaction it belongs to, so the protocols are not comparable to each
    other on pooled R^2 alone.

    ``level_slope`` is the quantity that answers the extrapolation question. It
    is the slope of each held-out level's predicted mean on its observed mean:
    1.0 is full recovery of where a novel component sits on the potency scale,
    0.0 means the model places every novel component at the global mean. A
    structurally blind model (``onehot``, whose held-out columns are all-zero in
    training) must score 0.0 here, and serves as the reference.
    """
    rows: List[Dict[str, object]] = []
    per_fold: List[pd.DataFrame] = []
    for cell in cells:
        y = df[CELL_LINES[cell]]
        oracle = component_oracles(df, CELL_LINES[cell]).set_index("predictor")["oracle_R2"]
        for label, (col, held, retained) in LOCBO_PROTOCOLS.items():
            for name in which:
                for seed in seeds:
                    met, pf = leave_one_component_out(reps[name], y, df, col, seed)
                    pf.insert(0, "seed", seed)
                    pf.insert(0, "representation", name)
                    pf.insert(0, "protocol", label)
                    pf.insert(0, "cell_line", cell)
                    per_fold.append(pf)
                    slope = float(np.polyfit(pf["obs_mean"], pf["pred_mean"], 1)[0])
                    pr = pearsonr(pf["obs_mean"], pf["pred_mean"])
                    rows.append({"cell_line": cell, "protocol": label, "held_out": held,
                                 "retained": retained, "representation": name,
                                 "folds": len(pf), "seed": seed,
                                 "retained_oracle_R2": float(oracle[retained]),
                                 "level_slope": slope, "level_r": float(pr.statistic),
                                 "level_p": float(pr.pvalue), **met})
                tail = rows[-len(seeds):]
                LOGGER.info("%-5s %-6s %-7s folds=%2d  pooled R2=%+.4f  "
                            "retained oracle=%.4f  level_slope=%+.3f",
                            cell, label, name, len(pf),
                            float(np.mean([r["R2"] for r in tail])),
                            float(oracle[retained]),
                            float(np.mean([r["level_slope"] for r in tail])))
    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby(["cell_line", "protocol", "held_out", "retained", "representation"])
        .agg(folds=("folds", "first"), n_seeds=("seed", "nunique"),
             retained_oracle_R2=("retained_oracle_R2", "first"),
             R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
             level_slope_mean=("level_slope", "mean"), level_slope_sd=("level_slope", "std"),
             level_r_mean=("level_r", "mean"), level_p_median=("level_p", "median"))
        .reset_index()
    )
    # A structurally blind model must score zero on level recovery, so its slope
    # measures the leave-one-out arithmetic alone, which is not zero when folds
    # are few. Subtracting it makes that model an explicit control.
    blind = (summary[summary.representation == "onehot"]
             .set_index(["cell_line", "protocol"])["level_slope_mean"])
    summary["blind_level_slope"] = [
        float(blind.get((c, p), np.nan)) for c, p in
        zip(summary["cell_line"], summary["protocol"])]
    summary["level_slope_excess"] = (summary["level_slope_mean"]
                                     - summary["blind_level_slope"])
    return summary, pd.concat(per_fold, ignore_index=True)


def run_sweep(reps: Dict[str, pd.DataFrame], df: pd.DataFrame, cells: Sequence[str],
              seeds: Sequence[int],
              which: Sequence[str] = ("ecfp4", "onehot")) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Result 13: tree depth x column subsampling, for both representations.

    Tuning is done on the same folds that report the score, so every value here
    is optimistic. That is acceptable for the only question it answers, which is
    whether the gap between representations closes under tuning, because the
    same bias applies to both arms. Any single figure quoted as a tuned model's
    performance needs a nested or held-out tuning split instead.

    Note that with 37 one-hot columns, ``colsample_bytree`` at or below 0.1
    leaves about two to four columns per tree, so ``max_depth`` becomes inert
    and rows of the grid are expected to be identical.
    """
    rows: List[Dict[str, object]] = []
    for cell in cells:
        y = df[CELL_LINES[cell]]
        for name in which:
            X = reps[name]
            for depth in SWEEP_DEPTHS:
                for colsample in SWEEP_COLSAMPLE:
                    for seed in seeds:
                        met = random_cv_pooled(X, y, seed,
                                               {"max_depth": depth,
                                                "colsample_bytree": colsample})
                        rows.append({"cell_line": cell, "representation": name,
                                     "max_depth": depth, "colsample_bytree": colsample,
                                     "seed": seed, **met})
                    LOGGER.info("%-5s sweep %-7s depth=%2d colsample=%.2f  R2=%+.4f",
                                cell, name, depth, colsample,
                                float(np.mean([r["R2"] for r in rows[-len(seeds):]])))
    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby(["cell_line", "representation", "max_depth", "colsample_bytree"])
        .agg(n_seeds=("seed", "nunique"), R2_mean=("R2", "mean"), R2_sd=("R2", "std"))
        .reset_index()
    )
    return summary, runs


# --------------------------------------------------------------------------- #
# Results 14-15: fingerprint variants and model families
# --------------------------------------------------------------------------- #
# Morgan variants. The question they settle is whether the representation
# result is a property of hashed fingerprints in general or only of the
# particular 2048-bit binary ECFP4 the manuscript used, which collapses the
# 1200 lipids onto 220 distinct vectors.
FP_VARIANTS: Tuple[Tuple[str, int, int, bool], ...] = (
    # label,                radius, n_bits, counts
    ("morgan_r2_2048_bin", 2, 2048, False),   # the manuscript's fingerprint
    ("morgan_r2_2048_cnt", 2, 2048, True),
    ("morgan_r2_16384_bin", 2, 16384, False),
    ("morgan_r2_16384_cnt", 2, 16384, True),
    ("morgan_r3_2048_bin", 3, 2048, False),
    ("morgan_r3_2048_cnt", 3, 2048, True),
    ("morgan_r3_16384_bin", 3, 16384, False),
    ("morgan_r3_16384_cnt", 3, 16384, True),
)

MODEL_FAMILIES: Tuple[str, ...] = ("ridge", "rf", "svr", "mlp", "xgb")


def fingerprint_variants(smiles: Sequence[str],
                         variants: Sequence[Tuple[str, int, int, bool]] = FP_VARIANTS
                         ) -> Dict[str, pd.DataFrame]:
    """Morgan fingerprints at several radii, widths and binary/count settings.

    Every column is an integer count or a bit, so each variant's collision
    ceiling is exact, with no rounding tolerance. MACCS keys are added as a
    non-hashed comparison: 167 predefined substructure keys cannot collide by
    hashing, only by genuine substructure identity.
    """
    mols = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit failed to parse SMILES: {smi!r}")
        mols.append(mol)

    out: Dict[str, pd.DataFrame] = {}
    for label, radius, n_bits, counts in variants:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        if counts:
            mat = np.vstack([gen.GetCountFingerprintAsNumPy(m) for m in mols]).astype(np.uint16)
        else:
            mat = np.vstack([gen.GetFingerprintAsNumPy(m) for m in mols]).astype(np.uint8)
        out[label] = pd.DataFrame(mat, columns=[f"F_{i}" for i in range(n_bits)])
        LOGGER.info("Built %-20s %s", label, out[label].shape)

    maccs = np.vstack([np.asarray(rdMolDescriptors.GetMACCSKeysFingerprint(m), dtype=np.uint8)
                       for m in mols])
    out["maccs_167"] = pd.DataFrame(maccs, columns=[f"MACCS_{i}" for i in range(maccs.shape[1])])
    LOGGER.info("Built %-20s %s", "maccs_167", out["maccs_167"].shape)
    return out


def collision_pairs(X: pd.DataFrame, df: pd.DataFrame,
                    labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Lipids that share a feature row, and therefore cannot be told apart.

    The representation ceiling is one minus the share of variance trapped
    inside these groups, so this table is the ceiling's working: it names every
    pair the features cannot resolve and gives the potency each member actually
    had. Intended for the count fingerprint, where the surviving collisions are
    chemically interpretable, but it works for any feature matrix.

    Columns describe the pair, not one lipid: the component each member carries,
    the carbon count of each tail, and the measured potency difference in both
    cell lines.
    """
    key = X.astype(str).agg("|".join, axis=1).values
    groups: Dict[str, List[int]] = {}
    for i, k in enumerate(key):
        groups.setdefault(k, []).append(i)

    lab: Dict[Tuple[str, str], str] = {}
    if labels is not None:
        lab = {(r.block, r.smiles): r.label for r in labels.itertuples()}

    carbons: Dict[str, int] = {}

    def n_carbon(smi: str) -> int:
        if smi not in carbons:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"RDKit failed to parse component SMILES: {smi!r}")
            carbons[smi] = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C")
        return carbons[smi]

    A, B, C = COMPONENT_COLS
    rows: List[Dict[str, object]] = []
    for gid, (_, members) in enumerate(
            (kv for kv in groups.items() if len(kv[1]) > 1), start=1):
        for i, j in combinations(sorted(members), 2):
            ri, rj = df.iloc[i], df.iloc[j]
            tail_i = n_carbon(ri[B]) + n_carbon(ri[C])
            tail_j = n_carbon(rj[B]) + n_carbon(rj[C])
            row: Dict[str, object] = {
                "group_id": gid, "group_size": len(members), "row_i": i, "row_j": j,
                "smiles_i": ri["SMILES"], "smiles_j": rj["SMILES"],
            }
            for block, col in zip("ABC", COMPONENT_COLS):
                row[f"{block}_i"] = lab.get((block, ri[col]), ri[col])
                row[f"{block}_j"] = lab.get((block, rj[col]), rj[col])
                row[f"{block}_differs"] = bool(ri[col] != rj[col])
            row.update({
                "B_carbon_i": n_carbon(ri[B]), "B_carbon_j": n_carbon(rj[B]),
                "C_carbon_i": n_carbon(ri[C]), "C_carbon_j": n_carbon(rj[C]),
                "tail_carbon_i": tail_i, "tail_carbon_j": tail_j,
                "tail_carbon_conserved": tail_i == tail_j,
            })
            for cell, col in CELL_LINES.items():
                row[f"{cell}_i"] = float(ri[col])
                row[f"{cell}_j"] = float(rj[col])
                row[f"{cell}_diff"] = float(ri[col] - rj[col])
            rows.append(row)

    out = pd.DataFrame(rows)
    if len(out):
        for cell in CELL_LINES:
            d = out[f"{cell}_diff"].values
            # Variance trapped inside collision groups, as a share of the
            # library total: exactly 1 minus the ceiling for these features.
            ss_within = float((d ** 2).sum() / 2.0)
            ss_total = float(((df[CELL_LINES[cell]].values
                               - df[CELL_LINES[cell]].values.mean()) ** 2).sum())
            LOGGER.info("collisions: %-5s %d pairs, mean |difference| %.4f, "
                        "trapped variance %.2f%% (ceiling %.4f)",
                        cell, len(out), float(np.abs(d).mean()),
                        100 * ss_within / ss_total, 1 - ss_within / ss_total)
    return out


# --------------------------------------------------------------------------- #
# Results 19-21: the library's own chemistry, with no model involved
# --------------------------------------------------------------------------- #

# Head-group rings present in this library, tried in this order. A lipid whose
# Murcko scaffold matches none of them but still has a ring is "other"; one
# with no ring at all is "acyclic".
RING_PATTERNS: Dict[str, str] = {
    "piperidine": "C1CCNCC1",
    "pyrrolidine": "C1CCNC1",
    "morpholine": "C1COCCN1",
    "piperazine": "C1CNCCN1",
    "pyrazole": "c1ccnn1",
}
SWEEP_CUTOFFS: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25,
                                    0.30, 0.35, 0.40, 0.45, 0.50)
SWEEP_MIN_CLUSTER = 10


def _morgan_fps(smiles: Sequence[str], radius: int = 2, n_bits: int = 2048):
    """Molecules and their Morgan fingerprints, or an error naming the failure."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    bad = [s for s, m in zip(smiles, mols) if m is None]
    if bad:
        raise ValueError(f"RDKit could not parse {len(bad)} SMILES, first: {bad[0]}")
    return mols, [gen.GetFingerprint(m) for m in mols]


def classify_scaffold(mol, patterns: Dict[str, object]) -> str:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if (scaffold is None or scaffold.GetNumAtoms() == 0
            or scaffold.GetRingInfo().NumRings() == 0):
        return "acyclic"
    for name, patt in patterns.items():
        if patt is not None and scaffold.HasSubstructMatch(patt):
            return name
    return "other"


def chemical_space(df: pd.DataFrame) -> pd.DataFrame:
    """One row per lipid: scaffold class, nearest neighbour, four descriptors."""
    mols, fps = _morgan_fps(df["SMILES"].values)
    patterns = {name: Chem.MolFromSmarts(smarts)
                for name, smarts in RING_PATTERNS.items()}
    nn = np.zeros(len(mols))
    for i in range(len(mols)):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps))
        sims[i] = -1.0                      # a molecule is not its own neighbour
        nn[i] = sims.max()
    out = pd.DataFrame({
        "row": np.arange(len(mols)),
        "smiles": df["SMILES"].values,
        "scaffold_class": [classify_scaffold(m, patterns) for m in mols],
        "nn_tanimoto": nn,
        "MolWt": [Descriptors.MolWt(m) for m in mols],
        "NumRotatableBonds": [Descriptors.NumRotatableBonds(m) for m in mols],
        "TPSA": [Descriptors.TPSA(m) for m in mols],
        "MolLogP": [Descriptors.MolLogP(m) for m in mols],
    })
    LOGGER.info("chemical space: %d scaffold classes; nearest-neighbour Tanimoto "
                "median %.3f (%.3f to %.3f)", out.scaffold_class.nunique(),
                float(np.median(nn)), float(nn.min()), float(nn.max()))
    return out


def buffer_cutoff_sweep(df: pd.DataFrame,
                        cutoffs: Sequence[float] = SWEEP_CUTOFFS,
                        min_cluster_size: int = SWEEP_MIN_CLUSTER) -> pd.DataFrame:
    """Butina clustering across Tanimoto cutoffs, with the buffer's cost at each.

    ``avg_pct_dropped`` is the share of the rest of the library that a buffered
    leave-one-cluster-out split has to discard from training, averaged over the
    qualifying clusters, because it sits closer to the held-out cluster than
    ``cutoff``. It is the price paid for the leakage guarantee, and it is what
    makes a cutoff above about 0.2 impractical here.
    """
    _, fps = _morgan_fps(df["SMILES"].values)
    n = len(fps)
    sim = np.ones((n, n))
    flat: List[float] = []
    for i in range(1, n):                   # lower triangle, the order Butina wants
        row = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        sim[i, :i] = row
        sim[:i, i] = row
        flat.extend(1.0 - s for s in row)
    rows: List[Dict[str, object]] = []
    for cutoff in cutoffs:
        clusters = Butina.ClusterData(flat, n, distThresh=cutoff, isDistData=True)
        big = [c for c in clusters if len(c) >= min_cluster_size]
        covered: set = set()
        dropped: List[float] = []
        for group in big:
            test = np.asarray(group, dtype=int)
            covered.update(int(i) for i in group)
            mask = np.ones(n, dtype=bool)
            mask[test] = False
            nearest = sim[np.ix_(mask, test)].max(axis=1)
            dropped.append(100.0 * float(((1.0 - nearest) < cutoff).sum())
                           / int(mask.sum()))
        rows.append({
            "cutoff": float(cutoff),
            "min_cluster_size": min_cluster_size,
            "n_clusters_total": len(clusters),
            "n_clusters_qualifying": len(big),
            "largest_cluster": max((len(c) for c in clusters), default=0),
            "n_covered": len(covered),
            "pct_covered": 100.0 * len(covered) / n,
            "avg_pct_dropped": float(np.mean(dropped)) if dropped else np.nan,
        })
        LOGGER.info("cutoff %.2f: %4d clusters, %3d with >= %d members, "
                    "%4d lipids covered, %.2f%% of training dropped on average",
                    cutoff, len(clusters), len(big), min_cluster_size,
                    len(covered), rows[-1]["avg_pct_dropped"])
    return pd.DataFrame(rows)


def fingerprint_occupancy(df: pd.DataFrame, n_bits: int = 2048,
                          radius: int = 2) -> pd.DataFrame:
    """How often each of the 2048 ECFP4 bits is set across the library."""
    _, fps = _morgan_fps(df["SMILES"].values, radius=radius, n_bits=n_bits)
    mat = np.array([fp.ToList() for fp in fps], dtype=np.uint8)
    prevalence = mat.mean(axis=0)
    never = int((prevalence == 0).sum())
    always = int((prevalence == 1).sum())
    LOGGER.info("fingerprint occupancy: %d bits never set, %d always set, "
                "%d variable, so the effective dimensionality is %d not %d",
                never, always, n_bits - never - always,
                n_bits - never - always, n_bits)
    return pd.DataFrame({
        "bit_index": np.arange(n_bits),
        "prevalence": prevalence,
        "n_molecules_set": mat.sum(axis=0).astype(int),
    })


def run_fingerprints(df: pd.DataFrame, cells: Sequence[str], seeds: Sequence[int],
                     onehot: pd.DataFrame | None = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Result 14: does a wider or count-based fingerprint close the gap?

    Each variant is reported with its exact collision ceiling and its random-CV
    R^2, so a variant that fails can be diagnosed as either unable to separate
    the lipids (low ceiling) or unable to use what it separates (high ceiling,
    low fraction). ``onehot``, when supplied, is included as the reference
    column rather than re-derived, so the comparison uses the same folds.
    """
    reps = fingerprint_variants(df["SMILES"].values)
    if onehot is not None:
        reps["onehot_reference"] = onehot
    rows: List[Dict[str, object]] = []
    for cell in cells:
        y = df[CELL_LINES[cell]]
        for name, X in reps.items():
            ceiling, n_distinct, exact = representation_ceiling(X, y)
            for seed in seeds:
                met = random_cv_pooled(X, y, seed)
                rows.append({"cell_line": cell, "representation": name,
                             "n_features": X.shape[1], "distinct_rows": n_distinct,
                             "ceiling_R2": ceiling, "ceiling_exact": exact,
                             "seed": seed, **met})
            LOGGER.info("%-5s fp %-20s (%5d cols, %4d distinct, ceiling %.4f) R2=%+.4f",
                        cell, name, X.shape[1], n_distinct, ceiling,
                        float(np.mean([r["R2"] for r in rows[-len(seeds):]])))
    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby(["cell_line", "representation"])
        .agg(n_features=("n_features", "first"), distinct_rows=("distinct_rows", "first"),
             ceiling_R2=("ceiling_R2", "first"), ceiling_exact=("ceiling_exact", "first"),
             n_seeds=("seed", "nunique"), R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
             RMSE_mean=("RMSE", "mean"))
        .reset_index()
    )
    summary["pct_of_ceiling"] = 100.0 * summary["R2_mean"] / summary["ceiling_R2"]
    return summary, runs


def make_model(family: str, seed: int):
    """One estimator per family, each with the preprocessing it actually needs.

    Ridge selects its own penalty by cross-validation *inside* the training
    fold, so unlike the ``--sweep`` grid it involves no selection on the
    reported folds. Random forest and the MLP use the configurations from the
    manuscript's notebook rather than the repository's ``benchmark.py``, which
    differs from it. Every matrix is cast to float64 before fitting: the
    repository's ``benchmark.py`` casts to float32, which degrades Ridge.
    """
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if family == "ridge":
        from sklearn.linear_model import RidgeCV
        return make_pipeline(StandardScaler(),
                             RidgeCV(alphas=np.logspace(-3, 4, 15)))
    if family == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=500, max_depth=None,
                                     min_samples_split=2, min_samples_leaf=1,
                                     random_state=seed, n_jobs=-1)
    if family == "svr":
        from sklearn.svm import SVR
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, gamma="scale"))
    if family == "mlp":
        from sklearn.neural_network import MLPRegressor
        return make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(256, 64),
                                          learning_rate="adaptive", max_iter=600,
                                          early_stopping=True, random_state=seed))
    raise ValueError(f"unknown family: {family!r}")


def _fit_family(family: str, X: pd.DataFrame, y: pd.Series, seed: int):
    if family == "xgb":
        return fit_xgboost(X, y, seed)
    model = make_model(family, seed)
    model.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return model


def _predict_family(family: str, model, X: pd.DataFrame) -> np.ndarray:
    if family == "xgb":
        return model.predict(X)
    return model.predict(np.asarray(X, dtype=np.float64))


def run_families(reps: Dict[str, pd.DataFrame], df: pd.DataFrame, cells: Sequence[str],
                 seeds: Sequence[int], families: Sequence[str] = MODEL_FAMILIES,
                 which: Sequence[str] = ("ecfp4", "onehot"),
                 lohgo: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Result 15: representation crossed with model family.

    A representation claim shown in one model family is an anecdote. If
    component identity beats the fingerprint in a linear model, a forest, a
    kernel machine, a neural network and a boosted ensemble alike, the claim is
    about the representation; if the ordering depends on the family, it is not.

    With ``lohgo`` the same grid is also run under leave-one-head-group-out
    with level recovery, which tests whether the extrapolation failure is
    specific to gradient boosting. That costs roughly four times the random-CV
    pass, since each cell line and representation then needs 20 fits per family
    per seed rather than 5.
    """
    rows: List[Dict[str, object]] = []
    per_fold: List[pd.DataFrame] = []
    n = len(df)
    A = df[COMPONENT_COLS[0]].values
    folds_lohgo = [(h, np.where(A != h)[0], np.where(A == h)[0]) for h in sorted(set(A))]

    for cell in cells:
        y = df[CELL_LINES[cell]]
        for rep in which:
            X = reps[rep]
            for family in families:
                for seed in seeds:
                    pred = np.zeros(n)
                    for tr, te in KFold(n_splits=5, shuffle=True,
                                        random_state=seed).split(np.arange(n)):
                        m = _fit_family(family, X.iloc[tr], y.iloc[tr], seed)
                        pred[te] = _predict_family(family, m, X.iloc[te])
                    rows.append({"cell_line": cell, "representation": rep, "family": family,
                                 "protocol": "random_cv", "seed": seed, "folds": 5,
                                 **_pooled(np.asarray(y), pred)})
                LOGGER.info("%-5s %-7s %-6s random_cv  R2=%+.4f", cell, rep, family,
                            float(np.mean([r["R2"] for r in rows[-len(seeds):]])))

                if not lohgo:
                    continue
                for seed in seeds:
                    pred = np.zeros(n)
                    fold_rows: List[Dict[str, object]] = []
                    for head, tr, te in folds_lohgo:
                        m = _fit_family(family, X.iloc[tr], y.iloc[tr], seed)
                        p = _predict_family(family, m, X.iloc[te])
                        pred[te] = p
                        obs = y.iloc[te]
                        fold_rows.append({"cell_line": cell, "representation": rep,
                                          "family": family, "seed": seed, "level": head,
                                          "n": len(te), "R2": r2_score(obs, p),
                                          "obs_mean": float(obs.mean()),
                                          "pred_mean": float(p.mean()),
                                          "bias": float(p.mean() - obs.mean())})
                    pf = pd.DataFrame(fold_rows)
                    per_fold.append(pf)
                    slope = float(np.polyfit(pf["obs_mean"], pf["pred_mean"], 1)[0])
                    rows.append({"cell_line": cell, "representation": rep, "family": family,
                                 "protocol": "LOHGO", "seed": seed, "folds": len(pf),
                                 "level_slope": slope, **_pooled(np.asarray(y), pred)})
                LOGGER.info("%-5s %-7s %-6s LOHGO      R2=%+.4f  level_slope=%+.3f",
                            cell, rep, family,
                            float(np.mean([r["R2"] for r in rows[-len(seeds):]])),
                            float(np.mean([r["level_slope"] for r in rows[-len(seeds):]])))

    runs = pd.DataFrame(rows)
    aggs = dict(n_seeds=("seed", "nunique"), folds=("folds", "first"),
                R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
                RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"))
    if "level_slope" in runs.columns:
        aggs["level_slope_mean"] = ("level_slope", "mean")
        aggs["level_slope_sd"] = ("level_slope", "std")
    summary = (runs.groupby(["cell_line", "protocol", "representation", "family"])
               .agg(**aggs).reset_index())
    # the quantity the result turns on: identity minus fingerprint, within family
    piv = summary.pivot_table(index=["cell_line", "protocol", "family"],
                              columns="representation", values="R2_mean")
    if {"ecfp4", "onehot"}.issubset(piv.columns):
        piv["onehot_minus_ecfp4"] = piv["onehot"] - piv["ecfp4"]
        summary = summary.merge(piv[["onehot_minus_ecfp4"]].reset_index(),
                                on=["cell_line", "protocol", "family"], how="left")
    pf_all = pd.concat(per_fold, ignore_index=True) if per_fold else pd.DataFrame()
    return summary, pf_all


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _tag(frames: Sequence[pd.DataFrame], cells: Sequence[str]) -> pd.DataFrame:
    out = []
    for frame, cell in zip(frames, cells):
        f = frame.copy()
        f.insert(0, "cell_line", cell)
        out.append(f)
    return pd.concat(out, ignore_index=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--agile", default="data/raw/AGILE_smiles_with_value_group.csv")
    parser.add_argument("--cross-check", default="data/raw/dataset.csv")
    parser.add_argument("--cells", nargs="+", default=["hela", "raw"], choices=list(CELL_LINES))
    parser.add_argument("--benchmark", action="store_true",
                        help="also run the model benchmark (slow: ~8 min per cell line per seed)")
    parser.add_argument("--extended", action="store_true",
                        help="also run the representation ablation with ceilings and the "
                             "leave-one-component-block-out protocols (slow: ~90 min for "
                             "both cell lines at five seeds)")
    parser.add_argument("--sweep", action="store_true",
                        help="also run the depth x colsample grid for ecfp4 and onehot "
                             "(slow: ~50 min per seed for both cell lines)")
    parser.add_argument("--fingerprints", action="store_true",
                        help="also run the Morgan variants: radius 2 and 3, 2048 and "
                             "16384 bits, binary and count, plus MACCS keys "
                             "(slow: ~35 min per seed for both cell lines)")
    parser.add_argument("--chemspace", action="store_true",
                        help="write the library's chemical space, the buffered-split "
                             "cutoff sweep and the fingerprint bit occupancy "
                             "(fast: no model is fitted)")
    parser.add_argument("--collisions", action="store_true",
                        help="write the lipid pairs the count fingerprint cannot "
                             "resolve (fast: no model is fitted)")
    parser.add_argument("--families", action="store_true",
                        help="also cross representation with model family: ridge, rf, "
                             "svr, mlp, xgb under random CV "
                             "(slow: ~35 min per seed for both cell lines)")
    parser.add_argument("--families-lohgo", action="store_true",
                        help="with --families, also run the family grid under LOHGO "
                             "with level recovery (very slow: adds ~2.5 h per seed)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--sweep-seeds", type=int, nargs="+", default=[42],
                        help="seeds for --sweep only; the grid is 20 configurations per "
                             "representation, so extra seeds are costly")
    parser.add_argument("--fingerprint-seeds", type=int, nargs="+", default=[42],
                        help="seeds for --fingerprints only")
    parser.add_argument("--family-seeds", type=int, nargs="+", default=[42],
                        help="seeds for --families only")
    parser.add_argument("--out", default="results/tables")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")
    os.makedirs(args.out, exist_ok=True)
    df = load_agile(args.agile, args.cross_check)
    cells = args.cells

    decomps, oracles, heads, tails, tcorrs, spectra, loads, cliffs = ([] for _ in range(8))
    cliff_stats = []
    for cell in cells:
        target = CELL_LINES[cell]
        label = CELL_LABELS[cell]
        dec = factorial_decomposition(df, target)
        orc = component_oracles(df, target)
        hg = component_response(df, target, COMPONENT_COLS[0])
        tl, tc = tail_descriptors(df, target)
        spec, load = interaction_structure(df, target)
        pairs, cst = activity_cliffs(df, target)
        decomps.append(dec); oracles.append(orc); heads.append(hg)
        tails.append(tl); tcorrs.append(tc); spectra.append(spec)
        loads.append(load); cliffs.append(pairs)
        cliff_stats.append({"cell_line": cell, **cst})

        pv = dec.set_index("component")["pct_variance"]
        additive = pv[["A head group", "B ester tail", "C isocyanide tail"]].sum()
        print(f"\n{'='*72}\n{label}\n{'='*72}")
        print(dec.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
        print(f"\nadditive main effects {additive:.2f}%   "
              f"two-way interactions {pv[['A x B','A x C','B x C']].sum():.2f}%")
        print(f"  ceiling for any ADDITIVE model or additive fragment attribution: "
              f"R2 = {additive/100:.4f}")
        print("  a tree ensemble on component identity is not additive and may exceed it")
        print("\noracles:  " + "  ".join(
            f"{r.predictor}={r.oracle_R2:.4f}" for r in orc.itertuples()))
        print(f"\ninteraction A x B: PC1 = {spec.pct_of_interaction.iloc[0]:.1f}% of the "
              f"interaction, PC2 = {spec.pct_of_interaction.iloc[1]:.1f}%")
        print(f"activity cliffs: r(similarity, potency gap) = "
              f"{cst['r_similarity_vs_gap']:+.3f} (p={cst['p_similarity_vs_gap']:.3f}, "
              f"n={cst['n_pairs']} pairs);  "
              f"r(neighbour mean, observed) = {cst['r_neighbour_mean_vs_observed']:+.3f}")
        print("\nester-tail descriptor correlations (n=12, pre-specified, uncorrected):")
        print(tc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        rc, pc = tc.attrs["confound"]
        print(f"  confound: r(n_carbon, n_CC_double) = {rc:+.3f} (p={pc:.4f}) "
              "-- chain length and unsaturation are not separable here")

    writes = {
        "01_factorial_decomposition.csv": _tag(decomps, cells),
        "02_oracle_component_R2.csv": _tag(oracles, cells),
        "03_headgroup_response.csv": _tag(heads, cells),
        "04_tail_response.csv": _tag(tails, cells),
        "04b_tail_descriptor_correlations.csv": _tag(tcorrs, cells),
        "05_interaction_spectrum.csv": _tag(spectra, cells),
        "05b_interaction_PC1_loadings.csv": _tag(loads, cells),
        "06_activity_cliffs.csv": _tag(cliffs, cells),
        "06b_activity_cliff_stats.csv": pd.DataFrame(cliff_stats),
    }

    if len(cells) > 1:
        cc, cc_sum = crosscell_comparison(df, cells)
        writes["07_crosscell_components.csv"] = cc
        writes["07b_crosscell_summary.csv"] = cc_sum
        print(f"\n{'='*72}\nCROSS-CELL-LINE AGREEMENT\n{'='*72}")
        print(cc_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("\nShare of variance carried by each term, by cell line:")
        piv = (_tag(decomps, cells)
               .pivot(index="component", columns="cell_line", values="pct_variance"))
        print(piv.to_string(float_format=lambda v: f"{v:.2f}"))

    if args.benchmark:
        X_ecfp4 = featurize_ecfp4(df["SMILES"].values)
        X_onehot, X_onehot_ab, key = encode_components(df)
        features = {"ecfp4": X_ecfp4, "onehot": X_onehot, "onehot_ab": X_onehot_ab}
        print(f"\n{'='*72}\nREPRESENTATION BENCHMARK, cells {cells}, seeds {list(args.seeds)}"
              f"\n{'='*72}")
        summary, per_fold, oof_preds = run_benchmark(features, df, cells, args.seeds)
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\nout-of-fold predictions dumped for seed {args.seeds[0]}: "
              f"{len(oof_preds)} rows")
        writes["08_model_comparison.csv"] = summary
        writes["09_LOHGO_per_fold.csv"] = per_fold
        writes["10_component_label_key.csv"] = key
        writes["18_oof_predictions.csv"] = oof_preds

    if (args.extended or args.sweep or args.fingerprints or args.families
            or args.collisions):
        reps, rep_key = build_representations(df)
        writes["10_component_label_key.csv"] = rep_key

    if args.extended:
        print(f"\n{'='*72}\nREPRESENTATION ABLATION AGAINST ITS OWN CEILING, "
              f"seeds {list(args.seeds)}\n{'='*72}")
        abl, abl_runs = run_ablation(reps, df, cells, args.seeds)
        print(abl.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\n{'='*72}\nEXTRAPOLATION TO AN UNSEEN COMPONENT LEVEL\n{'='*72}")
        print("pooled R2 reflects the retained blocks' variance share; level_slope is the"
              "\nextrapolation metric (1.0 = full recovery, 0.0 = places novel levels at"
              "\nthe global mean, and a structurally blind model must score 0.0)")
        loc, loc_fold = run_locbo(reps, df, cells, args.seeds)
        print(loc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        writes["11_representation_ablation.csv"] = abl
        writes["11b_ablation_runs.csv"] = abl_runs
        writes["12_component_extrapolation.csv"] = loc
        writes["12b_component_extrapolation_per_fold.csv"] = loc_fold

    if args.sweep:
        print(f"\n{'='*72}\nHYPERPARAMETER SWEEP, seeds {list(args.sweep_seeds)}"
              f"\n{'='*72}")
        sw, sw_runs = run_sweep(reps, df, cells, args.sweep_seeds)
        for cell in cells:
            for name in ("ecfp4", "onehot"):
                block = sw[(sw.cell_line == cell) & (sw.representation == name)]
                print(f"\n{CELL_LABELS[cell]} / {name}   (rows: max_depth, "
                      "columns: colsample_bytree)")
                print(block.pivot(index="max_depth", columns="colsample_bytree",
                                  values="R2_mean")
                      .to_string(float_format=lambda v: f"{v:.4f}"))
                best = block.loc[block.R2_mean.idxmax()]
                print(f"  best R2={best.R2_mean:+.4f} at depth={int(best.max_depth)} "
                      f"colsample={best.colsample_bytree}")
        writes["13_hyperparameter_sweep.csv"] = sw
        writes["13b_sweep_runs.csv"] = sw_runs

    if args.fingerprints:
        print(f"\n{'='*72}\nFINGERPRINT VARIANTS, seeds {list(args.fingerprint_seeds)}"
              f"\n{'='*72}")
        print("every variant's ceiling is exact: all columns are bits or integer counts")
        fp, fp_runs = run_fingerprints(df, cells, args.fingerprint_seeds,
                                       onehot=reps["onehot"])
        print(fp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        writes["14_fingerprint_variants.csv"] = fp
        writes["14b_fingerprint_runs.csv"] = fp_runs


    if args.chemspace:
        print(f"\n{'='*72}\nLIBRARY CHEMISTRY, NO MODEL INVOLVED\n{'='*72}")
        space = chemical_space(df)
        print("Murcko scaffold class of each lipid:")
        print(space.scaffold_class.value_counts().to_string())
        nn = space.nn_tanimoto
        print(f"\nnearest-neighbour ECFP4 Tanimoto: median {nn.median():.3f}, "
              f"mean {nn.mean():.3f}, range {nn.min():.3f} to {nn.max():.3f}")
        print("\ndescriptor correlations (Pearson):")
        print(space[DESC_COLS].corr().to_string(float_format=lambda v: f"{v:.3f}"))

        sweep = buffer_cutoff_sweep(df)
        print("\nbuffered leave-one-cluster-out, cost across Tanimoto cutoffs:")
        print(sweep.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

        occ = fingerprint_occupancy(df)
        print(f"\nECFP4 bit occupancy: {int((occ.prevalence == 0).sum())} of 2048 bits "
              f"are never set, {int((occ.prevalence == 1).sum())} are always set")

        writes["19_chemical_space.csv"] = space
        writes["20_buffer_cutoff_sweep.csv"] = sweep
        writes["21_fingerprint_bit_occupancy.csv"] = occ

    if args.collisions:
        print(f"\n{'='*72}\nCOLLISIONS THE COUNT FINGERPRINT CANNOT RESOLVE"
              f"\n{'='*72}")
        # No model is fitted here: a collision is a property of the features.
        counts = fingerprint_variants(
            df["SMILES"].values,
            variants=(("morgan_r2_2048_cnt", 2, 2048, True),))["morgan_r2_2048_cnt"]
        pairs = collision_pairs(counts, df, labels=rep_key)
        print(f"{len(pairs)} pairs in {pairs.group_id.nunique()} groups; "
              f"differing in ester tail {int(pairs.B_differs.sum())}, "
              f"isocyanide tail {int(pairs.C_differs.sum())}, "
              f"head group {int(pairs.A_differs.sum())}; "
              f"tail carbon conserved in {int(pairs.tail_carbon_conserved.sum())}")
        writes["17_collision_pairs_counts.csv"] = pairs

    if args.families:
        print(f"\n{'='*72}\nMODEL FAMILY x REPRESENTATION, seeds "
              f"{list(args.family_seeds)}\n{'='*72}")
        print("onehot_minus_ecfp4 is the quantity the result turns on: if it stays "
              "positive\nin every family, the finding is about the representation and "
              "not the model")
        fam, fam_fold = run_families(reps, df, cells, args.family_seeds,
                                     lohgo=args.families_lohgo)
        print(fam.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        writes["15_model_families.csv"] = fam
        if len(fam_fold):
            writes["15b_model_families_LOHGO_per_fold.csv"] = fam_fold

    if args.families_lohgo and not args.families:
        LOGGER.warning("--families-lohgo has no effect without --families")

    if not (args.benchmark or args.extended or args.sweep or args.fingerprints
            or args.families or args.collisions or args.chemspace):
        LOGGER.info("Skipping all model work; pass --benchmark, --extended, --sweep, "
                    "--fingerprints, --families, --collisions or --chemspace")

    for fname, table in writes.items():
        path = os.path.join(args.out, fname)
        table.to_csv(path, index=False)
        LOGGER.info("Wrote %s (%d rows)", path, len(table))


if __name__ == "__main__":
    main()
