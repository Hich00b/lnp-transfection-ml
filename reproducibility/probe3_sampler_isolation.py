"""Probe 3: which sampler causes the divergence?

Holds one sampler fixed at a time. Synthetic data only. Run on two platforms
and compare the model hash column row by row.

Expected pattern, and what this paper reports:
  subsample 1.0, colsample 1.0  agrees across platforms under both methods
  subsample 0.8, colsample 1.0  agrees under exact, differs under hist, and
                                under hist also differs with thread count
  subsample 1.0, colsample 0.8  differs across platforms under both methods
"""
import hashlib, platform, sys
import numpy as np, xgboost
from xgboost import XGBRegressor

print("python", sys.version.split()[0], "| xgboost", xgboost.__version__,
      "|", platform.system(), platform.machine())
rng = np.random.default_rng(0)
X = rng.random((500, 50))
y = 2.0 * X[:, 0] - 1.5 * X[:, 7] + rng.normal(0, 0.1, 500)
print(f"{'tree_method':<12}{'subsample':>10}{'colsample':>10}{'n_jobs':>7}   "
      f"{'model hash':<26}{'prediction checksum':>20}")
for tree_method in ("exact", "hist"):
    for sub, col in ((1.0, 1.0), (0.8, 1.0), (1.0, 0.8)):
        for n_jobs in (1, -1):
            m = XGBRegressor(n_estimators=50, max_depth=6, learning_rate=0.05,
                             subsample=sub, colsample_bytree=col,
                             min_child_weight=1, reg_lambda=1.0,
                             objective="reg:squarederror", tree_method=tree_method,
                             random_state=42, n_jobs=n_jobs)
            m.fit(X, y)
            h = hashlib.sha256("".join(m.get_booster().get_dump()).encode()).hexdigest()[:24]
            print(f"{tree_method:<12}{sub:>10}{col:>10}{n_jobs:>7}   {h:<26}"
                  f"{float(np.abs(m.predict(X)).sum()):>20.9f}")
