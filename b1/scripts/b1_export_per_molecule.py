"""
Adds Tanimoto@1 to an existing B1 run and writes the per-molecule CSV the team asked for. No GPU, no retraining.

Usage (from ~/CASMI26, takes a minute on the login node):
    python scripts/b1_export_per_molecule.py                     # reads results/b1/
    python scripts/b1_export_per_molecule.py results/b1_b3split  # another run folder

Writes <run folder>/b1_per_molecule_compact.csv with: inchikey14, hit1, hit10, tanimoto1, mces1
and prints the summary metrics including Tanimoto@1.
"""
import pickle
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)   # same fingerprint as the B1 script

run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "CASMI26" / "results" / "b1"
per_molecule = pd.read_csv(run_dir / "b1_per_molecule.csv")
with open(run_dir / "b1_candidates.pkl", "rb") as f:
    candidates = pickle.load(f)

# candidates are keyed by the RDKit InChIKey14 (column "rdkit_inchikey14" in new runs, "inchikey14" in the first run)
key_column = "rdkit_inchikey14" if "rdkit_inchikey14" in per_molecule.columns else "inchikey14"


def tanimoto_at_1(key):
    c = candidates[key]
    if not c["ranked"]:
        return 0.0                     # no candidate: same convention as max Tanimoto@10
    true_fp = MORGAN.GetFingerprint(Chem.MolFromSmiles(c["true_smiles"]))
    top_fp = MORGAN.GetFingerprint(Chem.MolFromSmiles(c["ranked"][0]))
    return DataStructs.TanimotoSimilarity(true_fp, top_fp)


per_molecule["tanimoto1"] = [tanimoto_at_1(k) for k in per_molecule[key_column]]
compact = per_molecule.rename(columns={"top1": "hit1", "top10": "hit10"})[["inchikey14", "hit1", "hit10", "tanimoto1", "mces1"]]
out = run_dir / "b1_per_molecule_compact.csv"
compact.to_csv(out, index=False)

metrics = ["top1", "top10", "mrr25", "tanimoto1", "max_tanimoto10", "mces1", "validity", "valid_smiles"]
print(f"{len(per_molecule)} molecules")
print(per_molecule[metrics].mean().round(4).to_string())
print("saved", out)
