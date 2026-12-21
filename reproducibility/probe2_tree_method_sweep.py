"""Probe 2: which tree method and thread count reproduce across platforms?

Synthetic data only. Run on two platforms and compare the model hash column
row by row. Rows whose hash agrees across platforms are reproducible under
that combination of tree_method, n_jobs and subsample.
"""
import hashlib, platform, sys
import numpy as np, xgboost
from xgboost import XGBRegressor

print("python", sys.version.split()[0], "| numpy", np.__version__,
      "| xgboost", xgboost.__version__, "|", platform.system(), platform.machine())
rng = np.random.default_rng(0)
X = rng.random((500, 50))
y = 2.0 * X[:, 0] - 1.5 * X[:, 7] + rng.normal(0, 0.1, 500)
print("input checksum", f"{float(np.abs(X).sum()):.9f}")
print(f"{'tree_method':<12}{'n_jobs':>7}{'subsample':>11}   {'model hash':<26}{'prediction checksum':>20}")
for tree_method in ("hist", "exact", "approx"):
    for n_jobs in (1, -1):
        for subsample in (0.8, 1.0):
            m = XGBRegressor(n_estimators=50, max_depth=6, learning_rate=0.05,
                             subsample=subsample, colsample_bytree=0.8,
                             min_child_weight=1, reg_lambda=1.0,
                             objective="reg:squarederror", tree_method=tree_method,
                             random_state=42, n_jobs=n_jobs)
            m.fit(X, y)
            h = hashlib.sha256("".join(m.get_booster().get_dump()).encode()).hexdigest()[:24]
            print(f"{tree_method:<12}{n_jobs:>7}{subsample:>11}   {h:<26}"
                  f"{float(np.abs(m.predict(X)).sum()):>20.9f}")
