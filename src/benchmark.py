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
                  seeds: Sequence[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Every model on every fold, for every seed."""
    runs: List[Dict[str, object]] = []
    per_fold: List[Dict[str, object]] = []

    for seed in seeds:
        models = build_models(config, seed)
        oof = {name: (np.full(len(y), np.nan)) for name in MODEL_NAMES}
        for fold, (tr, te) in enumerate(splits, start=1):
            X_tr, X_te = X[tr], X[te]
            y_tr, y_te = y[tr], y[te]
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

    runs_df = pd.DataFrame(runs)
    summary = (runs_df.groupby(["config", "model"])
               .agg(n_seeds=("seed", "nunique"), folds=("folds", "first"),
                    n_eval=("n_eval", "first"),
                    R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
                    RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
                    MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"))
               .reset_index())
    return summary, pd.DataFrame(per_fold)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", choices=("corrected", "legacy"),
                        default="corrected",
                        help="corrected: float64 with scaling for Ridge/SVR/MLP; "
                             "legacy: reproduces the manuscript's baseline table")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--distance-cutoff", type=float, default=DEFAULT_DISTANCE_CUTOFF)
    parser.add_argument("--min-cluster-size", type=int, default=DEFAULT_MIN_CLUSTER_SIZE)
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

    summary, per_fold = run_benchmark(X, y, splits, args.config, args.seeds)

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
          .agg(R2_fold_mean=("R2", "mean"), R2_fold_sd=("R2", lambda s: s.std(ddof=1)))
          .reset_index())
    print("\nPer-fold mean and SD (secondary; unstable when a held-out cluster")
    print("has little internal spread, which collapses the R2 denominator):\n")
    print("| Algorithm | Mean fold R2 | SD |")
    print("|-----------|--------------|----|")
    for r in pf.itertuples():
        print(f"| {r.model:<11} | {r.R2_fold_mean:+.4f} | {r.R2_fold_sd:.4f} |")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        s = os.path.join(args.out, f"16_buffered_LOCO_{args.config}.csv")
        p = os.path.join(args.out, f"16b_buffered_LOCO_{args.config}_per_fold.csv")
        summary.to_csv(s, index=False)
        per_fold.to_csv(p, index=False)
        logger.info("Wrote %s and %s", s, p)


if __name__ == "__main__":
    main()
