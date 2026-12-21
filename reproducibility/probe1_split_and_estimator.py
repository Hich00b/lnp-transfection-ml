"""Probe 1: is the divergence in the split, or in the estimator?

Neither probe touches the LNP data. Run on two platforms and compare.

Probe 1a checks whether scikit-learn's train_test_split selects the same
validation rows. If the indices agree, numpy and scikit-learn are exonerated.

Probe 1b fits XGBoost on synthetic data with the project's hyperparameters.
If the input checksum agrees but the model hash does not, the divergence is
inside the estimator and has nothing to do with the chemistry or the data.
"""
import hashlib, platform, sys
import numpy as np, sklearn, xgboost
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

print("python", sys.version.split()[0], "| numpy", np.__version__,
      "| sklearn", sklearn.__version__, "| xgboost", xgboost.__version__)
print("platform", platform.platform(), "|", platform.machine())

# Probe 1a: does train_test_split pick the same validation rows?
idx = np.arange(1140)
_, val = train_test_split(idx, test_size=0.1, random_state=42, shuffle=True)
print("PROBE 1a validation indices: first 8", val[:8].tolist(), "| sum", int(val.sum()))

# Probe 1b: does XGBoost build the same trees from synthetic data?
rng = np.random.default_rng(0)
X = rng.random((500, 50))
y = 2.0 * X[:, 0] - 1.5 * X[:, 7] + rng.normal(0, 0.1, 500)
m = XGBRegressor(n_estimators=50, max_depth=6, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
                 reg_lambda=1.0, objective="reg:squarederror",
                 random_state=42, n_jobs=-1)
m.fit(X, y)
dump = "".join(m.get_booster().get_dump())
print("PROBE 1b synthetic input checksum", f"{float(np.abs(X).sum()):.9f}")
print("PROBE 1b model hash", hashlib.sha256(dump.encode()).hexdigest()[:24])
print("PROBE 1b prediction checksum", f"{float(np.abs(m.predict(X)).sum()):.9f}")
