"""Multi-algorithm benchmark under the manuscript's buffered LOCO protocol.

Trains and evaluates XGBoost, RandomForest, Ridge, SVR and MLP on one feature
matrix, one set of buffered leave-one-cluster-out splits, and one set of
metrics, then reports pooled out-of-fold scores with a seed sweep.

Two configurations are available, and they answer different questions.

``--config corrected`` (default)
    Features are kept in float64, the three scale-sensitive models (Ridge, SVR,
    MLP) are fitted inside a StandardScaler pipeline, and Ridge selects its
    penalty by cross-validation within the training fold. This matters more
    than it may appear: the matrix holds ``MolWt`` in the hundreds alongside
    2048 binary bits, so without scaling the RBF kernel's ``gamma='scale'``
    heuristic is set almost entirely by ``MolWt`` and the kernel degenerates,
    and Ridge's penalty is applied to wildly different column scales. Tree
    ensembles are scale-invariant and are left alone.

``--config legacy``
    Reproduces the configuration behind the manuscript's reported baseline
    table: float32 features, no scaling, ``RandomForest(max_depth=10,
    min_samples_split=5, min_samples_leaf=2)`` and ``MLP(hidden_layer_sizes=
    (100, 50))``. Retained so the published numbers can still be regenerated
    and the size of the correction quantified. It is not a recommended
    configuration.

Note that ``corrected`` also restores the RandomForest and MLP settings used in
the notebook that produced the manuscript's table (``max_depth=None`` and
``(256, 64)`` respectively), which the previous version of this file did not
match.

Pooled metrics are the primary report. Per-fold mean and SD are given as a
secondary diagnostic and are unstable here, because a buffered LOCO fold whose
held-out cluster has little internal spread has a near-zero R^2 denominator.

Inputs are the processed matrices written by ``src/data_processing.py``:
``data/processed/features.csv``, ``targets.csv`` and ``metadata.csv``. These
are not committed, so run ``src/data_processing.py`` first.

Run as a CLI::

    python src/benchmark.py                        # corrected, 5 seeds
    python src/benchmark.py --seeds 42             # single seed, faster
    python src/benchmark.py --config legacy        # reproduce the published table
    python src/benchmark.py --out results/tables   # also write a CSV
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import buffered_leave_one_group_out, fit_model  # noqa: E402

logger = logging.getLogger(__name__)

FEATURES_PATH = "data/processed/features.csv"
TARGETS_PATH = "data/processed/targets.csv"
METADATA_PATH = "data/processed/metadata.csv"
TARGET_COL = "Transfection"

DEFAULT_DISTANCE_CUTOFF = 0.1
DEFAULT_MIN_CLUSTER_SIZE = 10
MODEL_NAMES = ("XGBoost", "RandomForest", "Ridge", "SVR", "MLP")


def build_models(config: str, seed: int) -> Dict[str, object]:
    """Estimators for one configuration and seed.

    XGBoost is absent: it is fitted through ``train.fit_model`` so that the
    early-stopping protocol matches the rest of the repository exactly.
    """
    scale = config == "corrected"

    def maybe_scale(est):
        return make_pipeline(StandardScaler(), est) if scale else est

    if config == "corrected":
        rf = RandomForestRegressor(n_estimators=500, max_depth=None,
                                   min_samples_split=2, min_samples_leaf=1,
                                   random_state=seed, n_jobs=-1)
        mlp = MLPRegressor(hidden_layer_sizes=(256, 64), activation="relu",
                           solver="adam", alpha=1e-4, learning_rate="adaptive",
                           max_iter=500, random_state=seed)
    elif config == "legacy":
        rf = RandomForestRegressor(n_estimators=500, max_depth=10,
                                   min_samples_split=5, min_samples_leaf=2,
                                   random_state=seed, n_jobs=-1)
        mlp = MLPRegressor(hidden_layer_sizes=(100, 50), activation="relu",
                           solver="adam", alpha=1e-4, learning_rate="adaptive",
                           max_iter=500, random_state=seed)
    else:
        raise ValueError(f"unknown config: {config!r}")

    # The corrected configuration selects Ridge's penalty by cross-validation
    # inside the training fold, matching src/factorial_analysis.py. A fixed
    # alpha=1.0 on 2052 columns, most of them near-constant bits, leaves the
    # normal equations ill-conditioned even after scaling; legacy keeps the
    # fixed penalty because that is what the published table used.
    ridge = (RidgeCV(alphas=np.logspace(-3, 4, 15)) if config == "corrected"
             else Ridge(alpha=1.0, random_state=seed))

    return {
        "RandomForest": rf,
        "Ridge": maybe_scale(ridge),
        "SVR": maybe_scale(SVR(kernel="rbf", C=1.0, epsilon=0.1)),
        "MLP": maybe_scale(mlp),
    }


def load_data(config: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load the processed matrices.

    ``legacy`` casts to float32, which is what the previous version of this
    file did and which measurably degrades the linear model's conditioning.
    """
    for path in (FEATURES_PATH, TARGETS_PATH, METADATA_PATH):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{path} missing; run src/data_processing.py first"
            )

    dtype = np.float32 if config == "legacy" else np.float64
    X = pd.read_csv(FEATURES_PATH).values.astype(dtype)

    y_df = pd.read_csv(TARGETS_PATH)
    if TARGET_COL not in y_df.columns:
        raise ValueError(
            f"Target column {TARGET_COL!r} not in {TARGETS_PATH}. "
            f"Available: {list(y_df.columns)}"
        )
    y = y_df[TARGET_COL].values.astype(dtype)

    meta = pd.read_csv(METADATA_PATH)
    if "SMILES" not in meta.columns:
        raise ValueError(f"{METADATA_PATH} must contain a 'SMILES' column")

    logger.info("Loaded X=%s y=%d dtype=%s", X.shape, len(y), X.dtype)
    return X, y, meta["SMILES"].tolist()


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    return {"R2": float(r2_score(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred))}


def run_benchmark(X: np.ndarray, y: np.ndarray, splits, config: str,
                  seeds: Sequence[int], smiles: Sequence[str] | None = None,
                  ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every model on every fold, for every seed.

    The third frame is the out-of-fold prediction dump: one row per held-out
    lipid per model, for the first seed only, so that residuals can be looked
    at without refitting. It is copied out of the ``oof`` arrays that the
    pooled metrics are already computed from, so it changes no number here.
    """
    runs: List[Dict[str, object]] = []
    per_fold: List[Dict[str, object]] = []
    preds: List[pd.DataFrame] = []
    fold_of = np.full(len(y), -1, dtype=int)

    for seed in seeds:
        models = build_models(config, seed)
        oof = {name: (np.full(len(y), np.nan)) for name in MODEL_NAMES}
        for fold, (tr, te) in enumerate(splits, start=1):
            X_tr, X_te = X[tr], X[te]
            y_tr, y_te = y[tr], y[te]
            fold_of[te] = fold
            for name in MODEL_NAMES:
                if name == "XGBoost":
                    est = fit_model(pd.DataFrame(X_tr), pd.Series(y_tr))
                    pred = est.predict(X_te)
                else:
                    est = models[name]
                    est.fit(X_tr, y_tr)
                    pred = est.predict(X_te)
                oof[name][te] = pred
                m = regression_metrics(y_te, pred)
                per_fold.append({"config": config, "seed": seed, "model": name,
                                 "fold": fold, "n_test": len(te), **m})
            logger.info("seed %d  fold %d/%d done", seed, fold, len(splits))

        for name in MODEL_NAMES:
            mask = ~np.isnan(oof[name])
            m = regression_metrics(y[mask], oof[name][mask])
            runs.append({"config": config, "seed": seed, "model": name,
                         "folds": len(splits), "n_eval": int(mask.sum()), **m})
            logger.info("seed %d  %-12s pooled R2=%+.4f", seed, name, m["R2"])

        if seed == seeds[0]:
            tested = fold_of >= 0
            rows = np.where(tested)[0]
            for name in MODEL_NAMES:
                preds.append(pd.DataFrame({
                    "config": config, "seed": seed, "model": name,
                    "fold": fold_of[tested], "row": rows,
                    "smiles": (np.asarray(smiles)[tested] if smiles is not None
                               else ""),
                    "y_true": y[tested], "y_pred": oof[name][tested]}))

    runs_df = pd.DataFrame(runs)
    summary = (runs_df.groupby(["config", "model"])
               .agg(n_seeds=("seed", "nunique"), folds=("folds", "first"),
                    n_eval=("n_eval", "first"),
                    R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
                    RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
                    MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"))
               .reset_index())
    dump = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return summary, pd.DataFrame(per_fold), dump


# The published model samples 80% of rows and 80% of columns per tree. Probes
# in tools/ show that column sampling is selected differently on Windows and
# Linux, and that row sampling under the histogram method also depends on the
# thread count, so neither the trees nor the SHAP values they produce are
# reproducible across machines. "reproducible" turns column sampling off and
# builds trees exactly, which the same probes show is identical on both
# platforms and at any thread count. It is a different model, reported beside
# the published one rather than in place of it.
SHAP_CONFIGS: Dict[str, Dict[str, object]] = {
    "published": {},
    "reproducible": {"tree_method": "exact", "colsample_bytree": 1.0},
}


def _fold_direction(X_test: np.ndarray, values: np.ndarray,
                    binary: np.ndarray) -> np.ndarray:
    """Direction of each feature's effect within one fold, or NaN if it is fixed."""
    out = np.full(X_test.shape[1], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        present = X_test.sum(axis=0)
        absent = X_test.shape[0] - present
        usable = binary & (present > 0) & (absent > 0)
        if usable.any():
            mean_present = (values * X_test).sum(axis=0) / np.where(present == 0, np.nan, present)
            mean_absent = (values * (1 - X_test)).sum(axis=0) / np.where(absent == 0, np.nan, absent)
            out[usable] = (mean_present - mean_absent)[usable]
        cont = ~binary
        if cont.any():
            a = X_test[:, cont] - X_test[:, cont].mean(axis=0)
            b = values[:, cont] - values[:, cont].mean(axis=0)
            denom = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
            out[cont] = np.where(denom > 0, (a * b).sum(axis=0)
                                 / np.where(denom == 0, np.nan, denom), np.nan)
    return out


def shap_stability(X: np.ndarray, y: np.ndarray, splits,
                   feature_names: Sequence[str],
                   overrides: Dict[str, object] | None = None,
                   ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Mean absolute SHAP value per feature, fold by fold.

    One XGBoost model is fitted per buffered leave-one-cluster-out fold, on
    exactly the splits the benchmark uses, and a TreeExplainer is run on that
    fold's held-out lipids. Attribution computed on the training set would
    measure what the model memorised; this measures what it uses on chemistry
    it has not seen.

    The aggregate carries ``folds_in_top10``, the number of folds in which a
    feature ranked in that fold's own top ten. A feature with a large mean and
    a small ``folds_in_top10`` owes its rank to a handful of folds.

    Direction is measured separately from magnitude, fold by fold, and only
    where the feature actually varies among that fold's held-out lipids. For a
    fingerprint bit it is the mean SHAP value of the lipids carrying the bit
    minus the mean of those without it, in units of the target. For a
    continuous descriptor it is the Pearson correlation between the feature's
    value and its SHAP value. The two are not on one scale, so the kind is
    recorded alongside, and the columns that matter for a claim about
    direction are the counts of folds that agree.
    """
    import shap  # optional at import time: only this pass needs it

    n_features = X.shape[1]
    binary = np.all((X == 0) | (X == 1), axis=0)
    if n_features != len(feature_names):
        raise ValueError(f"{n_features} feature columns but "
                         f"{len(feature_names)} names")
    names = list(feature_names)
    per_fold = np.zeros((len(splits), n_features))
    direction = np.full((len(splits), n_features), np.nan)
    top10: List[set] = []

    for k, (tr, te) in enumerate(splits, start=1):
        model = fit_model(pd.DataFrame(X[tr], columns=names), pd.Series(y[tr]),
                          overrides=overrides)
        values = shap.TreeExplainer(model).shap_values(
            pd.DataFrame(X[te], columns=names))
        per_fold[k - 1] = np.abs(values).mean(axis=0)
        direction[k - 1] = _fold_direction(X[te], values, binary)
        order = np.argsort(per_fold[k - 1])[::-1][:10]
        top10.append({names[i] for i in order})
        logger.info("shap fold %d/%d done (test n=%d, top feature %s)",
                    k, len(splits), len(te), names[int(order[0])])

    agg = pd.DataFrame({
        "feature": names,
        "n_folds": len(splits),
        "agg_mean": per_fold.mean(axis=0),
        "agg_std": per_fold.std(axis=0, ddof=1),
        "folds_in_top10": [sum(f in s for s in top10) for f in names],
        "direction_kind": np.where(binary, "bit_delta", "pearson_r"),
        "direction_folds": (~np.isnan(direction)).sum(axis=0),
        "direction_negative": (direction < 0).sum(axis=0),
        "direction_positive": (direction > 0).sum(axis=0),
        # A feature that never varies within a fold has no direction in any
        # fold, so its mean is NaN by construction rather than by error.
        "direction_mean": np.divide(
            np.nansum(direction, axis=0),
            np.maximum((~np.isnan(direction)).sum(axis=0), 1),
            out=np.full(n_features, np.nan),
            where=(~np.isnan(direction)).sum(axis=0) > 0),
    })
    agg["cv"] = agg.agg_std / agg.agg_mean.replace(0, np.nan)
    agg = (agg.sort_values("agg_mean", ascending=False)
           .reset_index(drop=True)
           [["feature", "n_folds", "agg_mean", "agg_std", "cv", "folds_in_top10",
             "direction_kind", "direction_folds", "direction_negative",
             "direction_positive", "direction_mean"]])

    watched = sorted(set().union(*top10)) if top10 else []
    idx = [names.index(f) for f in watched]
    folds = np.arange(1, len(splits) + 1)
    mag = pd.DataFrame(per_fold[:, idx], columns=watched)
    mag.insert(0, "fold", folds)
    mag = mag.melt(id_vars="fold", var_name="feature", value_name="mean_abs_shap")
    dirn = pd.DataFrame(direction[:, idx], columns=watched)
    dirn.insert(0, "fold", folds)
    dirn = dirn.melt(id_vars="fold", var_name="feature", value_name="direction")
    # direction is NaN wherever the feature does not vary among that fold's
    # held-out lipids, which for most bits is every fold.
    detail = mag.merge(dirn, on=["fold", "feature"], validate="one_to_one")
    logger.info("shap: %d features, %d ever in a fold's top ten",
                n_features, len(watched))
    return agg, detail


def single_buffered_split(smiles: Sequence[str], distance_cutoff: float = 0.1,
                          test_fraction: float = 0.2,
                          ) -> Tuple[List[int], List[int]]:
    """One buffered held-out set, built from the smallest clusters upward.

    Clusters are taken in ascending size until the test set reaches
    ``test_fraction`` of the library, then every remaining lipid closer than
    ``distance_cutoff`` to any test lipid is dropped from training. A single
    split like this spans many clusters, so unlike any one leave-one-cluster-out
    fold it contains both carriers and non-carriers of most fingerprint bits,
    which is what makes a direction comparison possible at all.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols):
        raise ValueError("RDKit could not parse every SMILES")
    fps = [gen.GetFingerprint(m) for m in mols]
    n = len(fps)

    dists: List[float] = []
    for i in range(1, n):
        dists.extend(1.0 - s for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
    clusters = sorted(Butina.ClusterData(dists, n, distThresh=distance_cutoff,
                                         isDistData=True), key=len)
    target = int(test_fraction * n)
    test_idx: List[int] = []
    for c in clusters:
        if len(test_idx) + len(c) <= target:
            test_idx.extend(int(i) for i in c)
        if len(test_idx) >= target:
            break

    test_fps = [fps[i] for i in test_idx]
    test_set = set(test_idx)
    train_idx = [i for i in range(n) if i not in test_set
                 and (1.0 - max(DataStructs.BulkTanimotoSimilarity(fps[i], test_fps)))
                 >= distance_cutoff]

    train_fps = [fps[i] for i in train_idx]
    violations = sum(
        1 for i in test_idx
        if train_fps and (1.0 - max(DataStructs.BulkTanimotoSimilarity(fps[i], train_fps)))
        < distance_cutoff)
    if violations:
        raise ValueError(f"{violations} leakage violations in the single buffered split")
    logger.info("single buffered split: %d train / %d test, %d dropped, 0 leakage "
                "violations", len(train_idx), len(test_idx),
                n - len(train_idx) - len(test_idx))
    return train_idx, test_idx


def shap_single_split(X: np.ndarray, y: np.ndarray, smiles: Sequence[str],
                      feature_names: Sequence[str],
                      overrides: Dict[str, object] | None = None,
                      distance_cutoff: float = 0.1) -> pd.DataFrame:
    """Direction of every feature's effect on one buffered held-out set.

    This is the narrower evidence the manuscript falls back on for the bits
    that never vary inside a single leave-one-cluster-out fold. It is one
    model and one test set, so it carries far less weight than the fold-level
    counts, and the table says so in ``evidence``.
    """
    import shap

    names = list(feature_names)
    train_idx, test_idx = single_buffered_split(smiles, distance_cutoff)
    model = fit_model(pd.DataFrame(X[train_idx], columns=names),
                      pd.Series(y[train_idx]), overrides=overrides)
    X_test = pd.DataFrame(X[test_idx], columns=names)
    values = shap.TreeExplainer(model).shap_values(X_test)

    binary = np.all((X == 0) | (X == 1), axis=0)
    present = X[test_idx].sum(axis=0)
    out = pd.DataFrame({
        "feature": names,
        "evidence": "single buffered held-out set",
        "n_test": len(test_idx),
        "n_train": len(train_idx),
        "kind": np.where(binary, "bit_delta", "pearson_r"),
        "n_present": np.where(binary, present, np.nan),
        "n_absent": np.where(binary, len(test_idx) - present, np.nan),
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "direction_stat": _fold_direction(X[test_idx], values, binary),
    })
    out["direction"] = np.where(np.isnan(out.direction_stat), "undetermined",
                                np.where(out.direction_stat < 0, "negative", "positive"))
    resolved = int((~np.isnan(out.direction_stat)).sum())
    logger.info("single split: direction resolved for %d of %d features",
                resolved, len(names))
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# Which lipid to draw for a given bit, and which atoms that bit covers. Chosen
# here rather than inside the figure script so the choice is recorded, and
# chosen by rule rather than by eye: among the lipids carrying the bit, the one
# whose observed potency is closest to the median of those carriers, so the
# drawn example is typical of the bit rather than its best or worst case.
SUBSTRUCTURE_TOP_N = 12

# Saturated N-heterocycles present in this library, named by ring size and
# composition. A radius-1 or radius-2 environment inside a ring cannot tell
# these apart, so the ring a bit actually sits in has to be counted rather
# than inferred from the bit.
RING_NAMES: Dict[str, str] = {
    "6-CCCCNN": "piperazine",
    "6-CCCCCN": "piperidine",
    "5-CCCCN": "pyrrolidine",
    "6-CCCCNO": "morpholine",
    "5-CCCNN": "pyrazolidine",
    "5-ar-CCCNN": "pyrazole",
    "6-ar-CCCCCN": "pyridine",
}


def substructure_examples(X: np.ndarray, y: np.ndarray, smiles: Sequence[str],
                          feature_names: Sequence[str], ranked: Sequence[str],
                          ) -> pd.DataFrame:
    """A representative lipid and highlighted atoms for each ranked bit."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    names = list(feature_names)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    rows: List[Dict[str, object]] = []

    for feature in ranked:
        if not feature.startswith("FP_"):
            continue
        bit = int(feature.split("_")[1])
        col = names.index(feature)
        carriers = np.flatnonzero(X[:, col] == 1)
        if carriers.size == 0:
            continue
        median = float(np.median(y[carriers]))
        pick = int(carriers[np.lexsort((carriers, np.abs(y[carriers] - median)))[0]])

        output = rdFingerprintGenerator.AdditionalOutput()
        output.AllocateBitInfoMap()
        gen.GetFingerprint(mols[pick], additionalOutput=output)
        occurrences = output.GetBitInfoMap().get(bit)
        if not occurrences:
            LOGGER_MISS = f"{feature}: bit not set in the lipid chosen for it"
            raise ValueError(LOGGER_MISS)
        # Largest environment first: it shows the most of the substructure.
        centre, radius = sorted(occurrences, key=lambda t: (-t[1], t[0]))[0]

        bonds = (Chem.FindAtomEnvironmentOfRadiusN(mols[pick], radius, centre)
                 if radius else [])
        atoms = {centre}
        for b in bonds:
            bond = mols[pick].GetBondWithIdx(b)
            atoms.add(bond.GetBeginAtomIdx())
            atoms.add(bond.GetEndAtomIdx())
        # Which ring systems this environment actually sits in, across every
        # carrier, not just the lipid drawn.
        tally: Dict[str, int] = {}
        for idx in carriers:
            out_i = rdFingerprintGenerator.AdditionalOutput()
            out_i.AllocateBitInfoMap()
            gen.GetFingerprint(mols[idx], additionalOutput=out_i)
            info = mols[idx].GetRingInfo()
            touched = set()
            for c, r in out_i.GetBitInfoMap().get(bit, ()):
                env = (Chem.FindAtomEnvironmentOfRadiusN(mols[idx], r, c) if r else [])
                here = {c}
                for e in env:
                    bond = mols[idx].GetBondWithIdx(e)
                    here.add(bond.GetBeginAtomIdx())
                    here.add(bond.GetEndAtomIdx())
                for ring in info.AtomRings():
                    if here & set(ring):
                        aromatic = all(mols[idx].GetAtomWithIdx(a).GetIsAromatic()
                                       for a in ring)
                        key = (f"{len(ring)}-{'ar-' if aromatic else ''}"
                               + "".join(sorted(mols[idx].GetAtomWithIdx(a).GetSymbol()
                                                for a in ring)))
                        touched.add(RING_NAMES.get(key, key))
            label = " + ".join(sorted(touched)) if touched else "acyclic"
            tally[label] = tally.get(label, 0) + 1
        rings = "; ".join(f"{k} {v}" for k, v in
                          sorted(tally.items(), key=lambda kv: -kv[1]))

        rows.append({
            "feature": feature,
            "bit": bit,
            "n_carriers": int(carriers.size),
            "example_row": pick,
            "example_smiles": smiles[pick],
            "example_y": float(y[pick]),
            "carriers_median_y": median,
            "radius": int(radius),
            "centre_atom": int(centre),
            "highlight_atoms": " ".join(str(a) for a in sorted(atoms)),
            "highlight_bonds": " ".join(str(b) for b in sorted(bonds)),
            "n_highlight_atoms": len(atoms),
            "ring_systems": rings,
            "n_ring_systems": len(tally),
        })
    out = pd.DataFrame(rows)
    logger.info("substructure examples: %d bits, highlight sizes %s",
                len(out), sorted(out.n_highlight_atoms.unique()) if len(out) else [])
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", choices=("corrected", "legacy"),
                        default="corrected",
                        help="corrected: float64 with scaling for Ridge/SVR/MLP; "
                             "legacy: reproduces the manuscript's baseline table")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--distance-cutoff", type=float, default=DEFAULT_DISTANCE_CUTOFF)
    parser.add_argument("--min-cluster-size", type=int, default=DEFAULT_MIN_CLUSTER_SIZE)
    parser.add_argument("--shap", action="store_true",
                        help="also compute SHAP stability across the same folds "
                             "(slow: one model and one TreeExplainer per fold)")
    parser.add_argument("--shap-config", choices=tuple(SHAP_CONFIGS),
                        default="published",
                        help="published: the paper's hyperparameters, written to "
                             "tables 22 and 22b. reproducible: exact trees with no "
                             "column sampling, identical on every platform, written "
                             "to tables 23 and 23b")
    parser.add_argument("--skip-models", action="store_true",
                        help="skip the five-algorithm benchmark, for a --shap run "
                             "that should not touch tables 16, 16b and 16c")
    parser.add_argument("--out", default=None,
                        help="directory to write benchmark CSVs into")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")

    X, y, smiles = load_data(args.config)
    logger.info("Computing buffered leave-one-cluster-out splits")
    splits = buffered_leave_one_group_out(
        smiles, fp_radius=2, fp_bits=2048,
        distance_cutoff=args.distance_cutoff,
        min_cluster_size=args.min_cluster_size,
    )
    logger.info("%d folds", len(splits))

    tables: Dict[str, pd.DataFrame] = {}

    if not args.skip_models:
        summary, per_fold, preds = run_benchmark(X, y, splits, args.config,
                                                 args.seeds, smiles)

        print(f"\n## Buffered LOCO benchmark, config={args.config}, "
              f"seeds={list(args.seeds)}\n")
        print("Pooled out-of-fold metrics (primary):\n")
        print("| Algorithm | Pooled R2 | SD | Pooled RMSE | Pooled MAE |")
        print("|-----------|-----------|----|-------------|------------|")
        for r in summary.itertuples():
            sd = "n/a" if pd.isna(r.R2_sd) else f"{r.R2_sd:.4f}"
            print(f"| {r.model:<11} | {r.R2_mean:.4f} | {sd} | "
                  f"{r.RMSE_mean:.4f} | {r.MAE_mean:.4f} |")

        pf = (per_fold.groupby("model")
              .agg(R2_fold_mean=("R2", "mean"),
                   R2_fold_sd=("R2", lambda s: s.std(ddof=1)))
              .reset_index())
        print("\nPer-fold mean and SD (secondary; unstable when a held-out cluster")
        print("has little internal spread, which collapses the R2 denominator):\n")
        print("| Algorithm | Mean fold R2 | SD |")
        print("|-----------|--------------|----|")
        for r in pf.itertuples():
            print(f"| {r.model:<11} | {r.R2_fold_mean:+.4f} | {r.R2_fold_sd:.4f} |")

        tables[f"16_buffered_LOCO_{args.config}.csv"] = summary
        tables[f"16b_buffered_LOCO_{args.config}_per_fold.csv"] = per_fold
        tables[f"16c_buffered_LOCO_{args.config}_predictions.csv"] = preds
        logger.info("prediction dump: %d rows, seed %d", len(preds), args.seeds[0])

    if args.shap:
        feature_names = list(pd.read_csv(FEATURES_PATH, nrows=0).columns)
        overrides = SHAP_CONFIGS[args.shap_config]
        if overrides:
            logger.info("shap config %r: %s", args.shap_config, overrides)
        agg, detail = shap_stability(X, y, splits, feature_names, overrides)
        agg.insert(1, "shap_config", args.shap_config)
        detail.insert(1, "shap_config", args.shap_config)
        print(f"\n## SHAP stability across {len(splits)} buffered LOCO folds, "
              f"{args.shap_config} configuration\n")
        print("| Feature | Mean abs SHAP | SD | CV | Folds in top 10 |")
        print("|---------|---------------|----|----|-----------------|")
        for r in agg.head(15).itertuples():
            print(f"| {r.feature:<7} | {r.agg_mean:.4f} | {r.agg_std:.4f} | "
                  f"{r.cv:.2f} | {r.folds_in_top10}/{r.n_folds} |")
        single = shap_single_split(X, y, smiles, feature_names, overrides,
                                   args.distance_cutoff)
        single.insert(1, "shap_config", args.shap_config)
        shown = single[single.feature.isin(agg.head(12).feature)]
        print("\nDirection on the single buffered held-out set, for the twelve "
              "features ranked above:\n")
        print("| Feature | Present | Absent | Statistic | Direction |")
        print("|---------|---------|--------|-----------|-----------|")
        for r in shown.itertuples():
            pres = "n/a" if pd.isna(r.n_present) else f"{int(r.n_present)}"
            abst = "n/a" if pd.isna(r.n_absent) else f"{int(r.n_absent)}"
            stat = "n/a" if pd.isna(r.direction_stat) else f"{r.direction_stat:+.3f}"
            print(f"| {r.feature:<7} | {pres:>7} | {abst:>6} | {stat:>9} | {r.direction} |")

        examples = substructure_examples(
            X, y, smiles, feature_names,
            agg.head(SUBSTRUCTURE_TOP_N).feature.tolist())
        examples.insert(1, "shap_config", args.shap_config)

        if args.shap_config == "published":
            tables["22_shap_stability.csv"] = agg
            tables["22b_shap_top_features_per_fold.csv"] = detail
            tables["24_shap_direction_single_split.csv"] = single
            tables["26_substructure_examples.csv"] = examples
        else:
            tables["23_shap_stability_reproducible.csv"] = agg
            tables["23b_shap_reproducible_per_fold.csv"] = detail
            tables["25_shap_direction_single_split_reproducible.csv"] = single
            tables["27_substructure_examples_reproducible.csv"] = examples

    if not tables:
        logger.info("Nothing to do: --skip-models without --shap")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for fname, table in tables.items():
            path = os.path.join(args.out, fname)
            table.to_csv(path, index=False)
            logger.info("Wrote %s (%d rows)", path, len(table))


if __name__ == "__main__":
    main()
