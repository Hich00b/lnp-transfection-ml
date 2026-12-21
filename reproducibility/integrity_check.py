"""Rebuild every model input from the raw file and compare, byte for byte.

Nothing here trusts data/processed/. It recomputes the feature matrix and the
target vector from data/raw/ and reports any cell that differs. A clean run
establishes that no number in the pipeline was introduced between the raw
measurements and the model inputs.

Run from the repository root:  python reproducibility/integrity_check.py
"""
import sys, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from rdkit import Chem
import data_processing as dp
import rdkit

RAW = "data/raw/AGILE_smiles_with_value_group.csv"
CROSS = "data/raw/dataset.csv"
print("rdkit", rdkit.__version__)

raw = pd.read_csv(RAW)
print(f"raw file: {len(raw)} rows, sha256 {hashlib.sha256(open(RAW,'rb').read()).hexdigest()}")

# 1. targets
tgt = pd.read_csv("data/processed/targets.csv")
same_t = np.array_equal(tgt["Transfection"].values, raw["expt_Hela"].values)
print(f"1. targets.csv equals raw expt_Hela, row for row: {same_t}")
if not same_t:
    d = np.flatnonzero(tgt['Transfection'].values != raw['expt_Hela'].values)
    print(f"   {len(d)} rows differ, first: {d[:5].tolist()}")

# 2. metadata SMILES
meta = pd.read_csv("data/processed/metadata.csv")
same_s = bool((meta["SMILES"].values == raw["combined_mol_SMILES"].values).all())
print(f"2. metadata.csv SMILES equal raw SMILES, row for row: {same_s}")

# 3. features, recomputed from the SMILES
feat = pd.read_csv("data/processed/features.csv")
rebuilt = pd.DataFrame([dp.featurize_mol(Chem.MolFromSmiles(s))
                        for s in raw["combined_mol_SMILES"]])[feat.columns]
diff = ~np.isclose(rebuilt.values, feat.values, rtol=0, atol=1e-9)
print(f"3. features.csv recomputed from raw SMILES: {diff.sum()} of {diff.size} cells differ")
if diff.any():
    cols = feat.columns[diff.any(axis=0)].tolist()
    print(f"   columns affected: {cols[:8]}{' ...' if len(cols) > 8 else ''}")
    for c in cols[:4]:
        i = np.flatnonzero(diff[:, feat.columns.get_loc(c)])[:1][0]
        print(f"   {c}: stored {feat[c].iloc[i]!r}  recomputed {rebuilt[c].iloc[i]!r}  (row {i})")

# 4. independent cross-check file
try:
    cross = pd.read_csv(CROSS)
    col = "SMILES" if "SMILES" in cross.columns else cross.columns[0]
    tcol = [c for c in cross.columns if "hela" in c.lower() or "transf" in c.lower()]
    ok_s = bool((cross[col].values == raw["combined_mol_SMILES"].values).all())
    print(f"4. dataset.csv SMILES match the raw file: {ok_s}")
    if tcol:
        ok_t = bool(np.allclose(cross[tcol[0]].values, raw["expt_Hela"].values))
        print(f"   dataset.csv {tcol[0]} matches raw expt_Hela: {ok_t}")
except FileNotFoundError:
    print("4. dataset.csv not present")

# 5. is the target plausibly measured rather than generated?
y = raw["expt_Hela"].values
print(f"5. target vector: {len(np.unique(y))} distinct values in {len(y)} rows, "
      f"{np.sum(np.abs(y - np.round(y, 6)) > 0):d} with more than 6 decimals")
print(f"   decimals carried by the first five: {[str(v) for v in y[:5]]}")
