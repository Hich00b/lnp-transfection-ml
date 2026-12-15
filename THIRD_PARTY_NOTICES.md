# Third-Party Notices

This project uses the AGILE (AI-Guided Ionizable Lipid Engineering) dataset -
1,200 ionizable lipid structures (SMILES) with measured transfection
efficiency in HeLa and in RAW 264.7 cells. No code from the AGILE repository
is used here; this project's pipeline (`data_processing.py`, `train.py`,
`evaluate.py`, `predict.py`, `factorial_analysis.py`) is independent,
original work by the author. The dataset's source repository is released
under the MIT license, reproduced below.

**Files redistributed from AGILE.** This repository includes one file taken
verbatim from the AGILE repository:

- `data/raw/AGILE_smiles_with_value_group.csv` - AGILE's released experimental
  table for the 1,200-lipid library. Columns used here are
  `combined_mol_SMILES`, `A_smiles`, `B_smiles`, `C_smiles` (the amine head
  group and the two tail building blocks of each lipid) and both readout
  columns, `expt_Hela` and `expt_Raw` (log2 transfection in HeLa and in RAW
  264.7 cells respectively). It is included because the factorial analysis in
  `src/factorial_analysis.py` requires the per-component building-block
  columns, which `data/raw/dataset.csv` does not carry, and without it none of
  that analysis can be reproduced. The file is unmodified; the MIT copyright
  notice below is reproduced as that license requires.

`data/raw/dataset.csv` is a derived two-column extract of the same table
(`combined_mol_SMILES` renamed to `SMILES`, `expt_Hela` renamed to
`Transfection`). `src/factorial_analysis.py` verifies row for row that the two
files agree before computing anything.

**A note on scope:** MIT is a software license that grants permission to use,
modify, and redistribute *code*. Whether it was intended by the AGILE authors
to also cover the dataset files bundled in that repository is not stated
explicitly in the license text itself. Treating the dataset as MIT-licensed
here is a reasonable reading given it ships in an MIT-licensed repo with no
separate data license attached. Note separately that the AGILE *article* and
its supplementary material are published under CC BY-NC-ND 4.0, which governs
reuse of that article's text and figures but not of the files in the code
repository; no article text or figures are reproduced here.

---

## AGILE

Source: https://github.com/bowang-lab/AGILE

Paper: Xu, Y.; Ma, S.; Cui, H.; Chen, J.; Xu, S.; Gong, F.; Golubovic, A.;
Zhou, M.; Wang, K. C.; Varley, A.; Lu, R. X. Z.; Wang, B.; Li, B. AGILE
Platform: A Deep Learning Powered Approach to Accelerate LNP Development for
mRNA Delivery. *Nat. Commun.* **2024**, *15* (1), 6305.
https://doi.org/10.1038/s41467-024-50619-z

MIT License

Copyright (c) 2023 Haotian Cui, Shihao Ma, WangLab @ U of T

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

**Note on the trained model artifact (`models/xgb_transfection.pkl`):** this
model was trained on the AGILE dataset (1,200 ionizable lipids, HeLa
transfection readouts). It is a derivative work of that data, though not of
any AGILE code.
