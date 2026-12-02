#!/usr/bin/env python3
"""Baseline B3: MIST + MolForge on the Enveda CASMI 2026 data.

Converted from the notebook of the same name. Same code, same settings, same outputs.

Run it:
    python -u b3_mist_molforge_baseline.py            # -u so the log appears as it goes

Paths come from environment variables (same as the notebook):
    CASMI_DATA_DIR   where train.parquet is searched for   (default /kaggle/input)
    WORK_DIR         where every output file is written     (default /kaggle/working)

To do the fast pipeline check first, change RUN_SIZE to "quick" in the settings section.

Everything below sits inside `if __name__ == "__main__":` on purpose. msbuddy predicts
formulas in parallel (it uses joblib and multiprocessing.Pool), and a worker process can
re-import this file. Without the guard that re-import would start the whole pipeline again
inside every worker. Indentation is the only difference from the notebook: the names still
live at module level, so nothing else changes.
"""

if __name__ == "__main__":

    # # Baseline B3: MIST + MolForge on the Enveda CASMI 2026 data
    #
    # **What this notebook is.** One of our three baselines for the Deep Learning course project.
    # It takes the mass spectra of an unknown molecule and *writes* candidate structures (de novo),
    # using a published two-stage method:
    #
    # 1. **MIST** (Goldman et al., *Nature Machine Intelligence* 2023) reads a spectrum in which every peak
    #    is labelled with a chemical formula, and predicts the molecule's **Morgan fingerprint**
    #    (a vector of 0/1 bits, one per small substructure).
    # 2. **MolForge** (Ucak et al., *J. Cheminformatics* 2023) is a translation transformer: it reads the list
    #    of "on" bits of a fingerprint and writes a SMILES string, like translating a sentence.
    #
    # The combination "MIST + MolForge" is from Neo et al., *One Small Step with Fingerprints, One Giant Leap
    # for De Novo Molecule Generation from Mass Spectra* (arXiv 2508.04180, 2025).
    #
    # ```
    #  spectra ──► formula guess ──► label every peak ──► MIST ──► fingerprint ──► MolForge ──► 10 SMILES
    #             (msbuddy)          with a sub-formula    (we train it)  (0/1 bits)   (beam search)
    # ```
    #
    # ## Things to know before reading the numbers
    #
    # * **The formula is not given in CASMI.** MIST needs a formula for *every peak*, and the peak formulas are
    #   computed from the *parent* formula. We predict the parent formula with `msbuddy`, so a wrong formula guess
    #   makes every peak label wrong. Section 12 measures how much this costs by also running MIST with the true formula.
    # * **The paper's headline number is inflated.** Neo et al. report 28.3 % top-1 on MassSpecGym. A 2026 re-check
    #   (`harrylaucngd/msms-models`, "MassSpecGym in the Wild") found that the MIST code they used adds the padding
    #   mask as `+1` instead of `-inf`, which leaks information between spectra in a batch. Corrected numbers:
    #   **3.29 % top-1** (MIST 4M-aug + MolForge) and **10.73 %** (DiffMS's MIST at batch size 1).
    #   Our attention code masks padding with `-inf` (section 8), so we do not have this bug.
    # * **Licences.** MIST code: MIT. MolForge code and checkpoints: CC BY-NC-SA 4.0 (non-commercial).
    #   Fine for a course report. The CASMI hosts remove leaderboard solutions that use non-commercial models,
    #   so the *pretrained* MolForge must not go into a competition submission. `MOLFORGE_MODE = "train_from_scratch"`
    #   trains the same architecture with our own code, which avoids that.
    # * **Leakage risk with the pretrained MolForge.** The 4096-bit checkpoint was trained on ~2M molecules from
    #   DSSTox, HMDB, COCONUT and MOSES. Many CASMI molecules are natural products, so some of *our* test molecules
    #   were probably in MolForge's training data. Numbers from the pretrained decoder are therefore optimistic.
    #   The scratch decoder only ever sees our training split.
    #
    # ## What we kept from the papers and what we simplified
    #
    # | Part | Paper | This notebook |
    # |---|---|---|
    # | Peak labels | SIRIUS / MIST sub-formula assignment, 20 ppm | Same idea: enumerate all sub-formulas of the parent formula, closest within 20 ppm |
    # | Formula embedding | Fourier "pos-cos" features of element counts | Same |
    # | Peak tokens | formula + loss-to-parent + type + adduct + intensity | Same |
    # | Attention | 2 layers, hidden 256, 8 heads, pairwise formula-difference features | Same sizes; pairwise features as a per-head attention bias (simplified) |
    # | Fingerprint head | "growing" head 256 → … → 4096 with extra losses | Same |
    # | Loss | cosine, iterative weight 0.4 | Same |
    # | MAGMa fragment loss | yes | **No** (needs fragment annotations we don't have) |
    # | Data augmentation | drop peaks / jitter intensity | Same, simple version |
    # | Pretraining | MIST trained on MassSpecGym (+ simulated spectra) | Trained only on our CASMI training split |
    # | MolForge | 6+6 layers, d=512, beam 10, threshold 0.5 | Same; threshold tuned on validation |
    #
    # ## Outline
    # 0. How to run this on Kaggle
    # 1. Settings
    # 2. Imports
    # 3. Load the training spectra
    # 4. Molecules: formula, fingerprint, canonical SMILES
    # 5. Tanimoto-disjoint train / validation / test split (shared with the other baselines)
    # 6. Predicting the parent formula (msbuddy)
    # 7. Labelling every peak with a sub-formula
    # 8. The MIST model
    # 9. Training MIST
    # 10. Predicting fingerprints
    # 10b. Exporting MIST's fingerprints (backup pipeline)
    # 11. MolForge: tokenizers, model, beam search
    # 12. Generating molecules and the error-source table
    # 13. Saving results
    # 14. If something breaks: backups
    # 15. Limitations


    # ## 0. How to run this on Kaggle
    #
    # 1. **Add data:** the competition dataset (it contains `train.parquet`).
    # 2. **Accelerator:** GPU T4 x1 (or P100).
    # 3. **Internet: ON.** Needed for `pip install msbuddy`, msbuddy's formula database (downloaded on first use),
    #    and the pretrained MolForge checkpoint. This is a course experiment, not a competition submission,
    #    so internet is allowed. If you need it offline, see section 14.
    # 4. Run `RUN_SIZE = "full"` first (about 15–25 minutes). It checks the pipeline end to end; its numbers mean nothing.
    #    Then set `RUN_SIZE = "full"`.
    # 5. **Use Save Version -> "Save & Run All (Commit)"**, not Run All in the editor: a committed run
    #    keeps going after you close the browser and its `/kaggle/working` files are saved as that
    #    version's Output. An interactive session is wiped when it disconnects.
    # 6. Every model in our comparison must use the **same split file** (section 5). If B1/B2 already wrote one,
    #    upload it and point `SPLIT_FILE_IN` to it.

    # Install what Kaggle does not have. Each line is skipped quietly if the package is already there.
    import subprocess
    import sys


    def pip_install(package_name, import_name=None):
        """Install a package with pip only if it cannot be imported yet."""
        import importlib
        try:
            importlib.import_module(import_name or package_name)
        except ImportError:
            print(f"Installing {package_name} ...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", package_name], check=False)


    pip_install("rdkit")
    pip_install("msbuddy")
    pip_install("sentencepiece")
    pip_install("myopic-mces", "myopic_mces")      # MCES distance (MassSpecGym metric)


    # ## 1. Settings
    #
    # Everything you may want to change is here. `RUN_SIZE = "full"` shrinks the data and the models
    # so the whole notebook finishes fast.

    import os
    from pathlib import Path

    RUN_SIZE = "full"                 # "quick" = pipeline check, "full" = the real experiment
    RANDOM_SEED = 0

    # ---------------- files ----------------
    INPUT_ROOT = Path(os.environ.get("CASMI_DATA_DIR", "/kaggle/input"))    # we search here for train.parquet
    WORK_DIR = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    SPLIT_FILE_IN = Path(os.environ["B3_SPLIT_FILE"]) if os.environ.get("B3_SPLIT_FILE") else None  # PLUS: reuse B3 split
    _unused_ = None               # path to a split CSV written by another baseline, or None to make a new one
    SPLIT_FILE_OUT = WORK_DIR / "split_tanimoto_disjoint.csv"

    # ---------------- data cleaning ----------------
    PRECURSOR_MZ_MIN, PRECURSOR_MZ_MAX = 50.0, 1500.0
    MIN_PEAKS = 3                      # spectra with fewer peaks are dropped
    MAX_PEAKS = 50                     # MIST keeps at most 50 formula-labelled peaks per spectrum
    MAX_SPECTRA_PER_MOLECULE = 4
    MAX_HEAVY_ATOMS = 60

    # ---------------- split ----------------
    N_VALIDATION_MOLECULES = 500 if RUN_SIZE == "full" else 60
    N_TEST_MOLECULES = 500 if RUN_SIZE == "full" else 60
    TANIMOTO_THRESHOLD = 0.7           # a training molecule is removed if it is this similar to any held-out molecule
    MAX_TRAIN_MOLECULES = int(os.environ.get("PLUS_TRAIN_MOLECULES", 2_000))  # PLUS: no training, so only a few train spectra are loaded  # 300k = all of them (the split has ~264k)

    # ---------------- formula prediction ----------------
    FORMULA_PREDICTOR = os.environ.get("PLUS_FORMULA_PREDICTOR", "msbuddy")      # "msbuddy" or "mass_lookup" (fallback, see section 6)
    FORMULA_PPM = 10.0                 # precursor mass tolerance
    TOP_K_FORMULAS = 1                 # how many formula guesses we decode for (1 keeps the cost low)

    # ---------------- peak labelling ----------------
    SUBFORMULA_PPM = 20.0              # MIST default
    MAX_SUBFORMULAS = 2_000_000        # skip parent formulas with more sub-formulas than this (huge molecules)

    # ---------------- which MolForge ----------------
    # "train_from_scratch" : same architecture, trained here on our training molecules only (no leakage, licence-clean)
    # "pretrained_4096"    : Neo et al.'s 4096-bit checkpoint (Hugging Face mirror harrylau/msms-models), CC BY-NC-SA
    # "pretrained_2048"    : original MolForge ECFP4 2048-bit checkpoint (Google Drive), CC BY-NC-SA
    MOLFORGE_MODE = "train_from_scratch"
    MOLFORGE_CHECKPOINT_DIR = Path(os.environ.get("MOLFORGE_CHECKPOINT_DIR", WORK_DIR / "molforge_checkpoint"))
    MOLFORGE_REPO_DIR = Path(os.environ.get("MOLFORGE_REPO_DIR", WORK_DIR / "MolForge"))

    FP_BITS = 2048 if MOLFORGE_MODE == "pretrained_2048" else 4096
    FP_RADIUS = 2

    # ---------------- MIST model ----------------
    MIST_HIDDEN = 256 if RUN_SIZE == "full" else 64
    MIST_HEADS = 8 if RUN_SIZE == "full" else 4
    MIST_LAYERS = 2
    MIST_REFINE_LAYERS = 4             # the growing head goes 256 -> 512 -> 1024 -> 2048 -> 4096
    MIST_DROPOUT = 0.1
    MIST_USE_PAIRWISE = True
    MIST_LEARNING_RATE = 7.7e-4        # from MIST's Morgan config
    MIST_WEIGHT_DECAY = 1e-7
    MIST_BATCH_SIZE = 128 if RUN_SIZE == "full" else 32
    MIST_MAX_EPOCHS = 20 if RUN_SIZE == "full" else 3
    MIST_TIME_BUDGET_MINUTES = 240 if RUN_SIZE == "full" else 3
    MIST_ITERATIVE_LOSS_WEIGHT = 0.4
    AUGMENT_PROBABILITY = 0.5          # chance that a training spectrum gets augmented
    AUGMENT_DROP_PEAK = 0.5            # in an augmented spectrum, each peak is dropped with this chance

    # ---------------- MolForge model (scratch mode) ----------------
    MF_LAYERS = 6 if RUN_SIZE == "full" else 2
    MF_DIM = 512 if RUN_SIZE == "full" else 128
    MF_HEADS = 8 if RUN_SIZE == "full" else 4
    MF_FF = 2048 if RUN_SIZE == "full" else 256
    MF_DROPOUT = 0.1
    MF_LEARNING_RATE = 5e-4            # Neo et al.
    MF_WARMUP_STEPS = 4000 if RUN_SIZE == "full" else 50
    MF_BATCH_SIZE = 128 if RUN_SIZE == "full" else 32
    MF_MAX_EPOCHS = 30 if RUN_SIZE == "full" else 3
    MF_TIME_BUDGET_MINUTES = 180 if RUN_SIZE == "full" else 3
    MAX_SOURCE_TOKENS = 104            # MolForge's limit on fingerprint tokens
    MAX_TARGET_TOKENS = 130            # MolForge's limit on SMILES tokens

    # ---------------- generation and evaluation ----------------
    BEAM_SIZE = 10                     # Neo et al.
    N_EVAL_MOLECULES = int(os.environ.get("PLUS_N_EVAL", 300))    # test molecules we decode (same number for every baseline)
    DECODE_BATCH_MOLECULES = 16
    COMPUTE_MCES = True
    MCES_MAX_PAIRS = 200               # MCES is slow; computed for top-1 only, on at most this many molecules
    MCES_SOLVER = None                 # None = pick an ILP solver that actually exists in this PuLP build
    MCES_TIME_BUDGET_SECONDS = 420     # per table row; molecules past the budget are left out and counted

    # ---------------- exporting MIST fingerprints (backup pipeline) ----------------
    EXPORT_FINGERPRINTS = False         # write MIST's fingerprints so another decoder can use this encoder
    EXPORT_FP_SIZES = (2048,)          # the growing head also gives 256/512/1024/4096; add sizes if needed
    EXPORT_BATCH_SIZE = 128            # spectra per forward pass during the export
    EXPORT_TRAIN = True                # the train split is the big file (~80k molecules, ~320 MB at 2048)

    print(f"RUN_SIZE={RUN_SIZE}  MOLFORGE_MODE={MOLFORGE_MODE}  FP_BITS={FP_BITS}  "
          f"MIST_MAX_EPOCHS={MIST_MAX_EPOCHS}  EXPORT_FINGERPRINTS={EXPORT_FINGERPRINTS}")


    # ## 2. Imports

    import json
    import math
    import pickle
    import random
    import re
    import time
    from collections import Counter, defaultdict
    from functools import lru_cache

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")      # RDKit prints a warning for every bad SMILES; we count them instead

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_AMP = DEVICE.type == "cuda"     # mixed precision makes training ~2x faster on a T4
    print("Device:", DEVICE)


    # ## 3. Load the training spectra
    #
    # `train.parquet` is 3 GB, so we read it in two passes:
    # 1. only the molecule columns (`inchikey14`, `normalized_smiles`), to build the split on **all** molecules;
    # 2. the spectrum columns, but only for the molecules we actually use.

    def find_file(root, name):
        """Search a folder (and its sub-folders) for a file name. Returns the first match."""
        for path in Path(root).rglob(name):
            return path
        raise FileNotFoundError(f"{name} not found under {root}")


    TRAIN_FILE = find_file(INPUT_ROOT, "train.parquet")
    available_columns = pq.read_schema(TRAIN_FILE).names
    print("Train file:", TRAIN_FILE)
    print("Columns:", available_columns)

    molecule_table = pd.read_parquet(TRAIN_FILE, columns=["inchikey14", "normalized_smiles"])
    molecule_table = molecule_table.dropna().drop_duplicates("inchikey14").reset_index(drop=True)
    print(f"Unique molecules in the file: {len(molecule_table):,}")


    # ## 4. Molecules: formula, fingerprint, canonical SMILES
    #
    # For every molecule we compute, with RDKit:
    # * the **canonical SMILES without stereochemistry** (MolForge's target; CASMI ignores stereo),
    # * the **InChIKey-14** we use to check answers (computed with the same function for truth and predictions),
    # * the **formula as a vector of element counts**,
    # * the **Morgan fingerprint** (radius 2, `FP_BITS` bits) as a list of on-bits.
    #
    # We keep only neutral molecules made of MIST's 18 elements and with at most `MAX_HEAVY_ATOMS` heavy atoms.

    # MIST's element list. Every formula becomes a vector of 18 counts in this order.
    ELEMENTS = ["C", "H", "As", "B", "Br", "Cl", "Co", "F", "Fe", "I", "K", "N", "Na", "O", "P", "S", "Se", "Si"]
    ELEMENT_INDEX = {element: i for i, element in enumerate(ELEMENTS)}
    _periodic_table = Chem.GetPeriodicTable()
    ELEMENT_MASSES = np.array([_periodic_table.GetMostCommonIsotopeMass(e) for e in ELEMENTS])
    N_ELEMENTS = len(ELEMENTS)

    FORMULA_PATTERN = re.compile(r"([A-Z][a-z]?)(\d*)")


    def formula_to_vector(formula):
        """'C8H10N4O2' -> array of 18 counts. Returns None if the formula has an element MIST does not know."""
        vector = np.zeros(N_ELEMENTS, dtype=np.int64)
        for element, count in FORMULA_PATTERN.findall(formula):
            if element not in ELEMENT_INDEX:
                return None
            vector[ELEMENT_INDEX[element]] += int(count) if count else 1
        return vector


    def vector_to_formula(vector):
        """Array of 18 counts -> 'C8H10N4O2' (Hill order: C, H, then alphabetical)."""
        order = ["C", "H"] + sorted(e for e in ELEMENTS if e not in ("C", "H"))
        text = ""
        for element in order:
            count = int(vector[ELEMENT_INDEX[element]])
            if count == 1:
                text += element
            elif count > 1:
                text += f"{element}{count}"
        return text


    def formula_mass(vector):
        return float(np.dot(vector, ELEMENT_MASSES))


    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    split_fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


    def describe_molecule(smiles):
        """SMILES -> dict with everything we need about the molecule, or None if we cannot use it."""
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        if molecule.GetNumHeavyAtoms() == 0 or molecule.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
            return None
        if Chem.GetFormalCharge(molecule) != 0:
            return None
        formula = rdMolDescriptors.CalcMolFormula(molecule)
        formula_vector = formula_to_vector(formula)
        if formula_vector is None:
            return None
        return {
            "smiles": Chem.MolToSmiles(molecule, isomericSmiles=False),
            "key14": Chem.MolToInchiKey(molecule)[:14],
            "formula": formula,
            "formula_vector": formula_vector,
            "on_bits": list(fingerprint_generator.GetFingerprint(molecule).GetOnBits()),
            "split_fp": split_fingerprint_generator.GetFingerprint(molecule),   # only used for the split
        }


    start = time.time()
    molecule_info = {}               # inchikey14 (from the file) -> dict from describe_molecule
    for inchikey14, smiles in zip(molecule_table.inchikey14, molecule_table.normalized_smiles):
        info = describe_molecule(smiles)
        if info is not None:
            molecule_info[inchikey14] = info
    print(f"Usable molecules: {len(molecule_info):,} of {len(molecule_table):,}  ({time.time() - start:.0f} s)")


    # ## 5. Tanimoto-disjoint split
    #
    # "De novo" only means something if the test molecules are *new*. So:
    # 1. Shuffle all usable molecules and pick validation and test molecules.
    # 2. Remove from training every molecule whose Tanimoto similarity (Morgan r=2, 2048 bits) to **any**
    #    held-out molecule is ≥ 0.7. Close analogues of the answers are then not in training.
    #
    # The split is built on **all** molecules in the file (not the subsample), and saved to CSV,
    # so every baseline and our novel model can use exactly the same test molecules.

    def make_tanimoto_disjoint_split(keys, n_validation, n_test, threshold, seed):
        rng = random.Random(seed)
        keys = sorted(keys)
        rng.shuffle(keys)
        validation_keys = keys[:n_validation]
        test_keys = keys[n_validation:n_validation + n_test]
        rest = keys[n_validation + n_test:]

        held_out_fps = [molecule_info[k]["split_fp"] for k in validation_keys + test_keys]
        train_keys, removed = [], 0
        for k in rest:
            similarities = DataStructs.BulkTanimotoSimilarity(molecule_info[k]["split_fp"], held_out_fps)
            if max(similarities) >= threshold:
                removed += 1
            else:
                train_keys.append(k)
        print(f"Removed {removed:,} training molecules that were too similar to a held-out molecule")
        return pd.DataFrame({
            "inchikey14": train_keys + validation_keys + test_keys,
            "split": ["train"] * len(train_keys) + ["validation"] * len(validation_keys) + ["test"] * len(test_keys),
        })


    if SPLIT_FILE_IN is not None:
        split_table = pd.read_csv(SPLIT_FILE_IN)
        split_table = split_table[split_table.inchikey14.isin(molecule_info)]
        print("Loaded split from", SPLIT_FILE_IN)
    else:
        start = time.time()
        split_table = make_tanimoto_disjoint_split(list(molecule_info), N_VALIDATION_MOLECULES,
                                                   N_TEST_MOLECULES, TANIMOTO_THRESHOLD, RANDOM_SEED)
        split_table.to_csv(SPLIT_FILE_OUT, index=False)
        print(f"Saved split to {SPLIT_FILE_OUT}  ({time.time() - start:.0f} s)")

    print(split_table.split.value_counts().to_string())

    # Subsample the training molecules to fit the compute budget (validation/test are never subsampled).
    all_train_keys = split_table.loc[split_table.split == "train", "inchikey14"].tolist()
    random.Random(RANDOM_SEED).shuffle(all_train_keys)
    train_keys = all_train_keys[:MAX_TRAIN_MOLECULES]
    validation_keys = split_table.loc[split_table.split == "validation", "inchikey14"].tolist()
    test_keys = split_table.loc[split_table.split == "test", "inchikey14"].tolist()
    print(f"Using {len(train_keys):,} training molecules (of {len(all_train_keys):,})")

    # Sanity check: no held-out molecule may be in training.
    assert not set(train_keys) & (set(validation_keys) | set(test_keys))


    # ### Now load the spectra of the molecules we use

    # Mass shift between the neutral molecule M and the measured ion, for each adduct (charge 1).
    ADDUCT_SHIFT = {
        "[M+H]+": 1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M+NH4]+": 18.033823,
        "[M-H2O+H]+": -17.003289, "[M-2H2O+H]+": -35.013853, "[M]+": -0.000549,
        "[M-H]-": -1.007276, "[M+Cl]-": 34.969402, "[M+CH2O2-H]-": 44.998201,
        "[M+C2H4O2-H]-": 59.013851, "[M+Br]-": 78.918885,
    }
    # Shift of the *fragment* ions. MIST assumes fragments carry the same ion as the precursor.
    # For water-loss adducts the lost water is part of the fragment formula, so the fragment only carries +H.
    FRAGMENT_SHIFT = dict(ADDUCT_SHIFT)
    FRAGMENT_SHIFT["[M-H2O+H]+"] = 1.007276
    FRAGMENT_SHIFT["[M-2H2O+H]+"] = 1.007276
    FRAGMENT_SHIFT["[M+NH4]+"] = 1.007276       # ammonium adducts usually lose NH3 first
    ADDUCT_LIST = sorted(ADDUCT_SHIFT)
    ADDUCT_ID = {a: i for i, a in enumerate(ADDUCT_LIST)}

    used_keys = set(train_keys) | set(validation_keys) | set(test_keys)
    spectrum_columns = ["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    spectrum_columns += [c for c in ["collision_energy_ev", "instrument_type"] if c in available_columns]

    spectra_table = pd.read_parquet(TRAIN_FILE, columns=spectrum_columns,
                                    filters=[("inchikey14", "in", list(used_keys))])
    print(f"Spectra of the used molecules: {len(spectra_table):,}")


    def clean_spectrum(row):
        """Return (mzs, intensities) sorted by m/z, or None if the spectrum is unusable."""
        if row.adduct not in ADDUCT_SHIFT:
            return None
        if not (PRECURSOR_MZ_MIN <= row.precursor_mz <= PRECURSOR_MZ_MAX):
            return None
        mzs = np.asarray(row.ms2_mzs, dtype=np.float64)
        intensities = np.asarray(row.ms2_normalized_intensities, dtype=np.float64)
        if len(mzs) < MIN_PEAKS or len(mzs) != len(intensities):
            return None
        order = np.argsort(mzs)
        return mzs[order], intensities[order]


    spectra_of = defaultdict(list)        # inchikey14 -> list of spectrum dicts
    n_dropped = 0
    for row in spectra_table.itertuples(index=False):
        cleaned = clean_spectrum(row)
        if cleaned is None:
            n_dropped += 1
            continue
        if len(spectra_of[row.inchikey14]) >= MAX_SPECTRA_PER_MOLECULE:
            continue
        spectra_of[row.inchikey14].append({
            "mzs": cleaned[0], "intensities": cleaned[1],
            "adduct": row.adduct, "precursor_mz": float(row.precursor_mz),
        })
    del spectra_table
    print(f"Dropped {n_dropped:,} unusable spectra")

    # Keep only molecules that still have at least one spectrum.
    train_keys = [k for k in train_keys if spectra_of[k]]
    validation_keys = [k for k in validation_keys if spectra_of[k]]
    test_keys = [k for k in test_keys if spectra_of[k]]
    print(f"Molecules with spectra: train {len(train_keys):,}, validation {len(validation_keys)}, test {len(test_keys)}")


    # ## 6. Predicting the parent formula
    #
    # CASMI's test file has no formula, and MIST cannot run without one. We use **msbuddy**
    # (Xing et al., *Nature Methods* 2024, Apache-2.0), which ranks formulas by how well they explain the
    # precursor mass, the isotope pattern and the MS/MS peaks. We give it the molecule's spectrum with the most peaks.
    #
    # **Fallback ("mass_lookup")**: if msbuddy fails, we take every formula seen in the *training* molecules
    # within 10 ppm of the neutral mass, and rank them by how often they occur. Its weakness: a test molecule
    # with a formula that no training molecule has can never be right.
    #
    # The same formula predictor must be used for every model in the comparison.

    def neutral_mass_of(spectrum):
        return spectrum["precursor_mz"] - ADDUCT_SHIFT[spectrum["adduct"]]


    def representative_spectrum(key):
        """The spectrum with the most peaks: it gives msbuddy the most evidence."""
        return max(spectra_of[key], key=lambda s: len(s["mzs"]))


    def predict_formulas_mass_lookup(keys, top_k):
        training_formulas = Counter(molecule_info[k]["formula"] for k in train_keys)
        formula_list = list(training_formulas)
        formula_masses = np.array([formula_mass(formula_to_vector(f)) for f in formula_list])
        predictions = {}
        for key in keys:
            mass = neutral_mass_of(representative_spectrum(key))
            window = np.where(np.abs(formula_masses - mass) / mass * 1e6 <= FORMULA_PPM)[0]
            ranked = sorted(window, key=lambda i: -training_formulas[formula_list[i]])
            predictions[key] = [formula_list[i] for i in ranked[:top_k]]
        return predictions


    def predict_formulas_msbuddy(keys, top_k):
        from msbuddy import Msbuddy, MsbuddyConfig
        from msbuddy.base import MetaFeature, Spectrum

        config = MsbuddyConfig(ms_instr="qtof", ppm=True, ms1_tol=FORMULA_PPM, ms2_tol=SUBFORMULA_PPM,
                               halogen=True, parallel=(os.cpu_count() or 1) > 1, n_cpu=os.cpu_count() or 1,
                               timeout_secs=60,
                               data_dir=os.environ.get("MSBUDDY_DATA_DIR", os.path.expanduser("~/msbuddy_data")))
        engine = Msbuddy(config)

        features = []
        for i, key in enumerate(keys):
            spectrum = representative_spectrum(key)
            mz, adduct = spectrum["precursor_mz"], spectrum["adduct"]
            charge = 1 if adduct.endswith("+") else -1
            if adduct not in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+Cl]-", "[M-H2O+H]+"):
                # msbuddy may not know this adduct: describe the same molecule as [M+H]+ / [M-H]- instead.
                adduct = "[M+H]+" if charge == 1 else "[M-H]-"
                mz = neutral_mass_of(spectrum) + ADDUCT_SHIFT[adduct]
            features.append(MetaFeature(
                identifier=i, mz=mz, charge=charge, adduct=adduct,
                ms2=Spectrum(mz_array=spectrum["mzs"], int_array=spectrum["intensities"]),
            ))
        engine.add_data(features)
        engine.annotate_formula()

        summary_by_id = {result["identifier"]: result for result in engine.get_summary()}
        predictions = {}
        for i, key in enumerate(keys):
            result = summary_by_id.get(i, {})
            formulas = [result.get(f"formula_rank_{r}") for r in range(1, top_k + 1)]
            predictions[key] = [f for f in formulas if f]
        return predictions


    def predict_formulas(keys, top_k):
        if FORMULA_PREDICTOR == "msbuddy":
            try:
                return predict_formulas_msbuddy(keys, top_k)
            except Exception as error:
                print("msbuddy failed, falling back to mass_lookup. Error:", repr(error))
        return predict_formulas_mass_lookup(keys, top_k)


    start = time.time()
    FORMULA_TOP_K_FOR_REPORT = max(TOP_K_FORMULAS, 3)
    predicted_formulas = predict_formulas(validation_keys + test_keys, FORMULA_TOP_K_FOR_REPORT)
    print(f"Formula prediction took {time.time() - start:.0f} s")


    def formula_accuracy(keys):
        """Share of molecules whose true formula is rank 1 / within the top 3."""
        top1 = np.mean([predicted_formulas[k][:1] == [molecule_info[k]["formula"]] for k in keys])
        top3 = np.mean([molecule_info[k]["formula"] in predicted_formulas[k][:3] for k in keys])
        return 100 * top1, 100 * top3


    for name, keys in [("validation", validation_keys), ("test", test_keys)]:
        top1, top3 = formula_accuracy(keys)
        print(f"Formula accuracy on {name}: top-1 {top1:.1f} %, top-3 {top3:.1f} %")


    # ## 7. Labelling every peak with a sub-formula
    #
    # A fragment of a molecule can only contain atoms the molecule has. So for a parent formula like C8H10N4O2,
    # every peak's formula must be a **sub-formula**: C0..8 H0..10 N0..4 O0..2.
    #
    # For each spectrum:
    # 1. list every sub-formula of the parent and its ion mass (`fragment mass + adduct shift`),
    # 2. for each peak, take the sub-formula with the closest mass,
    # 3. keep it if the error is below 20 ppm, otherwise drop the peak,
    # 4. keep the `MAX_PEAKS` most intense labelled peaks.
    #
    # The list of sub-formulas depends only on the parent formula, so we cache it.
    #
    # This is exactly where **errors add up**: with a wrong parent formula, step 1 lists the wrong sub-formulas.

    @lru_cache(maxsize=256)             # spectra of one molecule come one after another, so a small cache is enough
    def all_subformulas(parent_tuple):
        """All sub-formulas of a parent formula (as a tuple of 18 counts).

        Returns (vectors, masses) with the masses sorted, or (None, None) if there are too many.
        """
        parent = np.array(parent_tuple)
        present = np.where(parent > 0)[0]
        n_combinations = int(np.prod(parent[present] + 1))
        if n_combinations > MAX_SUBFORMULAS:
            return None, None

        # Every combination of counts, one column per element that is present.
        grids = np.meshgrid(*[np.arange(parent[i] + 1) for i in present], indexing="ij")
        counts = np.stack([g.ravel() for g in grids], axis=1)

        vectors = np.zeros((len(counts), N_ELEMENTS), dtype=np.int16)
        vectors[:, present] = counts
        has_heavy_atom = (vectors.sum(axis=1) - vectors[:, ELEMENT_INDEX["H"]]) > 0
        vectors = vectors[has_heavy_atom]
        masses = vectors @ ELEMENT_MASSES
        order = np.argsort(masses)
        return vectors[order], masses[order]


    def label_peaks(spectrum, parent_vector):
        """Return (peak_formulas [n, 18], peak_intensities [n]) for the labelled peaks of one spectrum."""
        vectors, masses = all_subformulas(tuple(int(c) for c in parent_vector))
        if vectors is None:
            return np.zeros((0, N_ELEMENTS), dtype=np.int16), np.zeros(0)
        ion_masses = masses + FRAGMENT_SHIFT[spectrum["adduct"]]
        mzs, intensities = spectrum["mzs"], spectrum["intensities"]

        # For every peak, the closest sub-formula mass on the left and on the right (masses are sorted).
        position = np.searchsorted(ion_masses, mzs)
        left = np.clip(position - 1, 0, len(ion_masses) - 1)
        right = np.clip(position, 0, len(ion_masses) - 1)
        error_left = np.abs(ion_masses[left] - mzs)
        error_right = np.abs(ion_masses[right] - mzs)
        best = np.where(error_left <= error_right, left, right)
        error_ppm = np.minimum(error_left, error_right) / mzs * 1e6

        is_labelled = error_ppm <= SUBFORMULA_PPM
        best, peak_intensities = best[is_labelled], intensities[is_labelled]
        if len(best) == 0:
            return np.zeros((0, N_ELEMENTS), dtype=np.int16), np.zeros(0)

        # Two peaks may get the same formula: keep the more intense one. Then keep the MAX_PEAKS most intense.
        by_intensity = np.argsort(-peak_intensities)
        best, peak_intensities = best[by_intensity], peak_intensities[by_intensity]
        _, first_occurrence = np.unique(best, return_index=True)
        first_occurrence = np.sort(first_occurrence)[:MAX_PEAKS]
        best, peak_intensities = best[first_occurrence], peak_intensities[first_occurrence]
        return vectors[best], peak_intensities / peak_intensities.max()


    def make_mist_input(spectrum, parent_vector):
        """One MIST example: token 0 is the parent ("MS1") formula, then the labelled peaks."""
        peak_formulas, peak_intensities = label_peaks(spectrum, parent_vector)
        formulas = np.vstack([parent_vector[None, :].astype(np.int16), peak_formulas])
        return {
            "formulas": formulas,                                      # [n_tokens, 18]
            "losses": (parent_vector[None, :] - formulas).astype(np.int16),   # what is lost from the parent
            "intensities": np.concatenate([[1.0], peak_intensities]),
            "types": np.array([0] + [1] * len(peak_formulas)),         # 0 = parent token, 1 = peak
            "adduct": ADDUCT_ID[spectrum["adduct"]],
            "n_labelled": len(peak_formulas),
        }


    # Training examples: the TRUE formula is used (that is how MIST is trained).
    start = time.time()
    train_examples = []                   # list of (mist_input, molecule key)
    for key in train_keys:
        for spectrum in spectra_of[key]:
            example = make_mist_input(spectrum, molecule_info[key]["formula_vector"])
            if example["n_labelled"] > 0:
                train_examples.append((example, key))
    print(f"Training spectra with at least one labelled peak: {len(train_examples):,}  ({time.time() - start:.0f} s)")

    mean_labelled = np.mean([ex["n_labelled"] for ex, _ in train_examples])
    print(f"Average labelled peaks per training spectrum: {mean_labelled:.1f}")


    # ## 8. The MIST model
    #
    # **Formula embedding ("pos-cos").** A count n of one element becomes 9 numbers `1 - cos(2π f n)` at 9
    # frequencies f. With 18 elements that is 162 numbers per formula. Small and large counts get different patterns.
    #
    # **One token per peak.** The token is the concatenation of
    # * the embedding of the peak's formula,
    # * the embedding of the *loss* (parent formula minus peak formula),
    # * whether it is the parent token or a peak, the adduct (one-hot), and the intensity.
    #
    # A 2-layer MLP turns this into a 256-number vector.
    #
    # **Attention between peaks.** Two transformer layers let every peak look at every other peak.
    # MIST's *pairwise features* tell the attention how two formulas are related: we embed the formula difference
    # between peaks i and j (when one is a sub-formula of the other) and turn it into a bias added to the
    # attention score of the pair.
    #
    # **Padding is masked with −inf.** Spectra in a batch have different numbers of peaks, so short ones are padded.
    # The padded positions must get *zero* attention. This is the line the original MIST code got wrong (`+1`),
    # which inflated the published MIST + MolForge numbers.
    #
    # **Output.** The parent token after attention is turned into the fingerprint by the "growing" head: it first
    # predicts a 256-bit folded fingerprint, then 512, 1024, 2048, 4096. Each step is gated by the hidden vector.
    # All sizes get a loss, so the model learns coarse substructures first.

    class FormulaEmbedding(nn.Module):
        """Element counts [..., 18] -> fixed Fourier features [..., 18 * 9] (MIST's 'pos-cos')."""

        def __init__(self, n_functions=9, max_count=255):
            super().__init__()
            max_frequency = int(np.ceil(np.log2(max_count))) + 1
            frequencies = 2 * np.pi * 0.5 ** np.linspace(1, max_frequency, n_functions)
            counts = np.arange(max_count)[:, None]
            table = 1 - np.cos(counts * frequencies[None, :])                  # [max_count, n_functions]
            self.register_buffer("table", torch.tensor(table, dtype=torch.float32))
            self.max_count = max_count
            self.output_dim = N_ELEMENTS * n_functions

        def forward(self, counts):
            counts = counts.long().clamp(0, self.max_count - 1)
            features = self.table[counts]                                     # [..., 18, n_functions]
            return features.flatten(-2)                                       # [..., 162]


    class PeakAttentionLayer(nn.Module):
        """Standard transformer encoder layer with an optional extra bias per pair of peaks."""

        def __init__(self, hidden, heads, dropout):
            super().__init__()
            self.heads = heads
            self.head_dim = hidden // heads
            self.query = nn.Linear(hidden, hidden)
            self.key = nn.Linear(hidden, hidden)
            self.value = nn.Linear(hidden, hidden)
            self.output = nn.Linear(hidden, hidden)
            self.norm1 = nn.LayerNorm(hidden)
            self.norm2 = nn.LayerNorm(hidden)
            self.feed_forward = nn.Sequential(
                nn.Linear(hidden, 4 * hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * hidden, hidden)
            )
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, padding_mask, pair_bias=None):
            # x: [batch, tokens, hidden]; padding_mask: [batch, tokens], True where the token is padding
            batch, tokens, hidden = x.shape
            q = self.query(x).view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
            k = self.key(x).view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
            v = self.value(x).view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

            scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)       # [batch, heads, tokens, tokens]
            if pair_bias is not None:
                scores = scores + pair_bias
            # THE IMPORTANT LINE: padded keys get -inf, so softmax gives them exactly zero weight.
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
            weights = torch.softmax(scores.float(), dim=-1).to(v.dtype)
            attended = (self.dropout(weights) @ v).transpose(1, 2).reshape(batch, tokens, hidden)

            x = self.norm1(x + self.dropout(self.output(attended)))
            x = self.norm2(x + self.dropout(self.feed_forward(x)))
            return x


    class GrowingFingerprintHead(nn.Module):
        """MIST's FPGrowingModule: predict 256 bits, then 512, ..., up to the full fingerprint."""

        def __init__(self, hidden, final_bits, n_splits):
            super().__init__()
            self.sizes = [int(np.ceil(final_bits / 2 ** s)) for s in range(n_splits + 1)][::-1]   # e.g. 256..4096
            self.first = nn.Sequential(nn.Linear(hidden, self.sizes[0]), nn.Sigmoid())
            self.grow = nn.ModuleList()
            self.gates = nn.ModuleList()
            for small, big in zip(self.sizes[:-1], self.sizes[1:]):
                self.grow.append(nn.Sequential(nn.Linear(small, big), nn.Sigmoid()))
                self.gates.append(nn.Sequential(nn.Linear(hidden, big), nn.Sigmoid()))

        def forward(self, h):
            prediction = self.first(h)
            all_predictions = [prediction]
            for grow, gate in zip(self.grow, self.gates):
                prediction = gate(h) * grow(prediction)
                all_predictions.append(prediction)
            return all_predictions               # smallest first, full-size last


    class MIST(nn.Module):
        def __init__(self, hidden, heads, layers, dropout, fp_bits, refine_layers, use_pairwise):
            super().__init__()
            self.formula_embedding = FormulaEmbedding()
            formula_dim = self.formula_embedding.output_dim
            input_dim = 2 * formula_dim + 2 + len(ADDUCT_LIST) + 1             # formula, loss, type, adduct, intensity
            self.input_mlp = nn.Sequential(
                nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            )
            self.use_pairwise = use_pairwise
            if use_pairwise:
                self.pair_mlp = nn.Sequential(nn.Linear(formula_dim, hidden // 4), nn.ReLU(),
                                              nn.Linear(hidden // 4, heads * layers))
            self.layers = nn.ModuleList([PeakAttentionLayer(hidden, heads, dropout) for _ in range(layers)])
            self.heads = heads
            self.head = GrowingFingerprintHead(hidden, fp_bits, refine_layers)

        def forward(self, batch):
            formulas = batch["formulas"]                                       # [B, T, 18]
            tokens = torch.cat([
                self.formula_embedding(formulas),
                self.formula_embedding(batch["losses"]),
                F.one_hot(batch["types"], 2).float(),
                F.one_hot(batch["adducts"], len(ADDUCT_LIST)).float()[:, None, :].expand(-1, formulas.shape[1], -1),
                batch["intensities"][..., None],
            ], dim=-1)
            x = self.input_mlp(tokens)
            padding_mask = batch["padding_mask"]

            pair_biases = [None] * len(self.layers)
            if self.use_pairwise:
                # Difference between every pair of peak formulas, kept only when one contains the other.
                difference = formulas[:, :, None, :] - formulas[:, None, :, :]      # [B, T, T, 18]
                is_subset_pair = (difference >= 0).all(-1) | (difference <= 0).all(-1)
                difference = difference.abs() * is_subset_pair[..., None]
                bias = self.pair_mlp(self.formula_embedding(difference))          # [B, T, T, heads * layers]
                bias = bias.view(*bias.shape[:3], len(self.layers), self.heads).permute(3, 0, 4, 1, 2)
                pair_biases = list(bias)                                          # each [B, heads, T, T]

            for layer, pair_bias in zip(self.layers, pair_biases):
                x = layer(x, padding_mask, pair_bias)
            parent_token = x[:, 0]                                                # MIST's "cls" pooling
            return self.head(parent_token)


    def fold_fingerprint(target, size):
        """Fold a big 0/1 fingerprint to a smaller size by OR-ing bit i into bit i % size (as MIST does)."""
        folded = torch.zeros(target.shape[0], size, device=target.device)
        batch_index, bit_index = torch.nonzero(target, as_tuple=True)
        folded[batch_index, bit_index % size] = 1.0
        return folded


    def cosine_loss(prediction, target):
        return 1 - F.cosine_similarity(prediction, target, dim=-1, eps=1e-8)


    def mist_loss(all_predictions, target):
        """Cosine loss on the full fingerprint + 0.4 x cosine losses on the folded smaller ones."""
        loss = cosine_loss(all_predictions[-1], target)
        for prediction in all_predictions[:-1]:
            loss = loss + MIST_ITERATIVE_LOSS_WEIGHT * cosine_loss(prediction, fold_fingerprint(target, prediction.shape[-1]))
        return loss.mean()


    # ### Turning examples into padded batches

    def on_bits_to_vector(on_bits):
        vector = np.zeros(FP_BITS, dtype=np.float32)
        vector[on_bits] = 1.0
        return vector


    def augment(example):
        """MIST-style augmentation: randomly drop peaks and jitter intensities (never the parent token)."""
        keep = np.random.rand(len(example["types"])) > AUGMENT_DROP_PEAK
        keep[0] = True
        if keep.sum() < 2:                 # keep at least one peak
            keep[1:2] = True
        new = {name: (value[keep] if isinstance(value, np.ndarray) else value) for name, value in example.items()}
        new["intensities"] = np.clip(new["intensities"] * np.random.uniform(0.8, 1.2, size=len(new["intensities"])), 0, 1)
        new["intensities"][0] = 1.0
        return new


    def collate_mist(examples):
        """List of examples -> dict of padded tensors."""
        longest = max(len(ex["types"]) for ex in examples)
        batch_size = len(examples)
        formulas = np.zeros((batch_size, longest, N_ELEMENTS), dtype=np.int64)
        losses = np.zeros((batch_size, longest, N_ELEMENTS), dtype=np.int64)
        intensities = np.zeros((batch_size, longest), dtype=np.float32)
        types = np.ones((batch_size, longest), dtype=np.int64)
        padding_mask = np.ones((batch_size, longest), dtype=bool)
        for i, ex in enumerate(examples):
            n = len(ex["types"])
            formulas[i, :n] = ex["formulas"]
            losses[i, :n] = ex["losses"]
            intensities[i, :n] = ex["intensities"]
            types[i, :n] = ex["types"]
            padding_mask[i, :n] = False
        return {
            "formulas": torch.from_numpy(formulas).to(DEVICE),
            "losses": torch.from_numpy(losses).clamp(min=0).to(DEVICE),
            "intensities": torch.from_numpy(intensities).to(DEVICE),
            "types": torch.from_numpy(types).to(DEVICE),
            "adducts": torch.tensor([ex["adduct"] for ex in examples], device=DEVICE),
            "padding_mask": torch.from_numpy(padding_mask).to(DEVICE),
        }


    # ## 9. Training MIST
    #
    # We train on the training spectra (true formulas) and, after every epoch, measure the fingerprint quality on
    # the validation molecules (also with true formulas): the mean **Tanimoto similarity** between the predicted
    # fingerprint (thresholded at 0.5) and the true one. We keep the best epoch.

    # Validation inputs with the true formula (one per spectrum).
    validation_examples = []
    for key in validation_keys:
        for spectrum in spectra_of[key]:
            validation_examples.append((make_mist_input(spectrum, molecule_info[key]["formula_vector"]), key))


    def tanimoto_of_vectors(predicted_bits, true_bits):
        """Tanimoto between two 0/1 numpy arrays."""
        intersection = np.logical_and(predicted_bits, true_bits).sum()
        union = np.logical_or(predicted_bits, true_bits).sum()
        return intersection / union if union > 0 else 0.0


    @torch.no_grad()
    def predict_spectrum_fingerprints(model, examples, batch_size=256):
        """Return an array [n_examples, FP_BITS] of bit probabilities."""
        model.eval()
        outputs = []
        for start_index in range(0, len(examples), batch_size):
            batch = collate_mist([ex for ex, _ in examples[start_index:start_index + batch_size]])
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                outputs.append(model(batch)[-1].float().cpu().numpy())
        return np.concatenate(outputs) if outputs else np.zeros((0, FP_BITS))


    def validation_tanimoto(model, threshold=0.5):
        probabilities = predict_spectrum_fingerprints(model, validation_examples)
        scores = [tanimoto_of_vectors(p >= threshold, on_bits_to_vector(molecule_info[key]["on_bits"]) > 0)
                  for p, (_, key) in zip(probabilities, validation_examples)]
        return float(np.mean(scores))


    mist_model = MIST(MIST_HIDDEN, MIST_HEADS, MIST_LAYERS, MIST_DROPOUT, FP_BITS,
                      MIST_REFINE_LAYERS, MIST_USE_PAIRWISE).to(DEVICE)
    print(f"MIST parameters: {sum(p.numel() for p in mist_model.parameters()):,}")

    # PLUS: no training -- load B3's trained MIST
    mist_model.load_state_dict(torch.load(os.environ["MIST_CKPT"], map_location=DEVICE))
    mist_model.eval()
    print("Loaded MIST from", os.environ["MIST_CKPT"], "| validation Tanimoto (thr 0.5):", round(validation_tanimoto(mist_model), 3))


    # ## 10. Predicting fingerprints for whole molecules
    #
    # A CASMI molecule has 1–16 spectra. MIST reads one spectrum at a time, so we **average the bit probabilities
    # over all spectra of the molecule**. (Neo et al. score one spectrum at a time; CASMI scores molecules.)
    #
    # We do this in two settings:
    # * **true formula** — what the paper evaluates (formula given),
    # * **predicted formula** — the real CASMI setting, using the guesses from section 6.
    #
    # Then we pick the **threshold** that turns probabilities into on-bits. Neo et al. used 0.5; the 2026 re-check
    # calibrated 0.19. We choose the value that gives the best Tanimoto on validation molecules.

    def molecule_fingerprint_probabilities(keys, formula_of_key):
        """For each key, average the bit probabilities over its spectra, using formula_of_key[key] as parent."""
        examples, owners = [], []
        for key in keys:
            formula = formula_of_key.get(key)
            parent_vector = formula_to_vector(formula) if formula else None
            if parent_vector is None:
                continue
            for spectrum in spectra_of[key]:
                examples.append((make_mist_input(spectrum, parent_vector), key))
                owners.append(key)
        probabilities = predict_spectrum_fingerprints(mist_model, examples)
        result = {}
        for key in set(owners):
            rows = [i for i, owner in enumerate(owners) if owner == key]
            result[key] = probabilities[rows].mean(axis=0)
        return result


    def mean_tanimoto(probabilities_of_key, threshold):
        scores = []
        for key, probabilities in probabilities_of_key.items():
            scores.append(tanimoto_of_vectors(probabilities >= threshold,
                                              on_bits_to_vector(molecule_info[key]["on_bits"]) > 0))
        return float(np.mean(scores)) if scores else 0.0


    true_formula_of = {key: molecule_info[key]["formula"] for key in validation_keys + test_keys}

    validation_probabilities = molecule_fingerprint_probabilities(validation_keys, true_formula_of)
    thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
    threshold_scores = {t: mean_tanimoto(validation_probabilities, t) for t in thresholds}
    FINGERPRINT_THRESHOLD = max(threshold_scores, key=threshold_scores.get)
    print("Validation Tanimoto per threshold:", {t: round(s, 3) for t, s in threshold_scores.items()})
    print("Chosen threshold:", FINGERPRINT_THRESHOLD)

    eval_keys = test_keys[:N_EVAL_MOLECULES]
    probabilities_true_formula = molecule_fingerprint_probabilities(eval_keys, true_formula_of)

    # Predicted formula: one fingerprint per formula guess (rank 1 .. TOP_K_FORMULAS).
    probabilities_predicted_formula = []          # list over ranks of {key: probabilities}
    for rank in range(TOP_K_FORMULAS):
        formula_at_rank = {k: predicted_formulas[k][rank] for k in eval_keys if len(predicted_formulas[k]) > rank}
        probabilities_predicted_formula.append(molecule_fingerprint_probabilities(eval_keys, formula_at_rank))

    print(f"Test fingerprint Tanimoto, true formula:      {mean_tanimoto(probabilities_true_formula, FINGERPRINT_THRESHOLD):.3f}")
    print(f"Test fingerprint Tanimoto, predicted formula: {mean_tanimoto(probabilities_predicted_formula[0], FINGERPRINT_THRESHOLD):.3f}"
          f"  ({len(probabilities_predicted_formula[0])} of {len(eval_keys)} molecules had a formula guess)")


    # ## 10b. Exporting MIST's fingerprints (for the backup pipeline)
    #
    # This section writes MIST's predicted fingerprints to disk so another model can use **this** encoder
    # instead of its own. That is exactly how DiffMS is built (its encoder *is* MIST), so it gives a clean
    # "published encoder + our decoder" comparison.
    #
    # **Why 2048 bits and not 4096.** MIST's growing head does not only output the final 4096 bits: it
    # outputs 256, 512, 1024, 2048 and then 4096, and *each* size is trained with its own loss against the
    # 4096-bit target folded by `bit % 2048`. Folding a Morgan fingerprint that way is identical to asking
    # RDKit for a 2048-bit Morgan fingerprint directly (the hash is taken modulo the size), so the 2048-bit
    # head is a genuine, separately trained 2048-bit Morgan predictor. No retraining and no lossy
    # post-hoc folding is needed to match a 2048-bit decoder.
    #
    # **What is written.** For each split, `mist_fp2048_<tag>.npy` (float16, one row per molecule) and
    # `mist_keys_<tag>.npy` (the matching `inchikey14` order). Values are bit **probabilities**, not
    # thresholded bits, so the consumer can pick its own threshold or feed them in directly.
    #
    # **Which formula was used matters.** Train rows use the **true** formula (that is how MIST is trained,
    # and how DiffMS pretrains its decoder). Validation and test are written **twice**: once with msbuddy's
    # predicted formula (`<split>`, the real CASMI setting) and once with the true formula
    # (`<split>_trueformula`). Mixing those silently would hand the decoder an advantage at training time
    # that it does not get at test time, so the pairing is recorded in `mist_fingerprints_README.json`.
    #
    # This runs **before** the expensive beam search, so the backup files exist even if decoding later fails.

    def head_index_for_size(size):
        """Which output of the growing head is `size` bits wide."""
        sizes = mist_model.head.sizes                 # e.g. [256, 512, 1024, 2048, 4096]
        if size not in sizes:
            raise ValueError(f"MIST's growing head outputs {sizes}, not {size}")
        return sizes.index(size)


    @torch.no_grad()
    def validation_tanimoto_for_head(size, threshold=0.5):
        """Fingerprint quality of one head, so you can see what the smaller head costs."""
        index = head_index_for_size(size)
        mist_model.eval()
        scores = []
        for start_index in range(0, len(validation_examples), 256):
            chunk = validation_examples[start_index:start_index + 256]
            batch = collate_mist([ex for ex, _ in chunk])
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                probabilities = mist_model(batch)[index].float().cpu().numpy()
            for prediction, (_, key) in zip(probabilities, chunk):
                target = np.zeros(size, dtype=bool)
                target[np.asarray(molecule_info[key]["on_bits"]) % size] = True   # fold to this size
                scores.append(tanimoto_of_vectors(prediction >= threshold, target))
        return float(np.mean(scores))


    @torch.no_grad()
    def export_mist_fingerprints(keys, formula_of_key, tag, sizes=EXPORT_FP_SIZES,
                                 prebuilt_examples=None, molecules_per_chunk=256,
                                 batch_size=EXPORT_BATCH_SIZE):
        """Average MIST's bit probabilities over each molecule's spectra and save them as .npy.

        Molecules are processed in chunks, so we never hold every spectrum's output at once
        (80,000 molecules x ~2.5 spectra x 4096 floats would be several GB).

        `prebuilt_examples` lets us reuse the MIST inputs we already built (train_examples,
        validation_examples) instead of enumerating every parent formula's sub-formulas again,
        which is the slow part.
        """
        mist_model.eval()
        head_indices = {size: head_index_for_size(size) for size in sizes}

        prebuilt_of_key = None
        if prebuilt_examples is not None:
            prebuilt_of_key = defaultdict(list)
            for example, key in prebuilt_examples:
                prebuilt_of_key[key].append(example)

        kept_keys = []
        # Preallocated so we never hold both a list of rows and a stacked copy (80,000 x 2048
        # float16 is ~320 MB; the list-then-stack version would briefly need twice that).
        arrays = {size: np.zeros((len(keys), size), dtype=np.float16) for size in sizes}
        skipped = 0
        start_time = time.time()

        for chunk_start in range(0, len(keys), molecules_per_chunk):
            chunk = keys[chunk_start:chunk_start + molecules_per_chunk]
            examples, owners = [], []
            for key in chunk:
                if prebuilt_of_key is not None:
                    key_examples = prebuilt_of_key.get(key, [])
                else:
                    formula = formula_of_key.get(key)
                    parent_vector = formula_to_vector(formula) if formula else None
                    if parent_vector is None:
                        key_examples = []
                    else:
                        key_examples = [make_mist_input(spectrum, parent_vector)
                                        for spectrum in spectra_of.get(key, [])]
                if not key_examples:
                    skipped += 1
                    continue
                examples.extend(key_examples)
                owners.extend([key] * len(key_examples))
            if not examples:
                continue

            outputs = {size: [] for size in sizes}
            for batch_start in range(0, len(examples), batch_size):
                batch = collate_mist(examples[batch_start:batch_start + batch_size])
                with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                    predictions = mist_model(batch)
                for size, index in head_indices.items():
                    outputs[size].append(predictions[index].float().cpu().numpy())
            outputs = {size: np.concatenate(parts) for size, parts in outputs.items()}

            # Group the rows of each molecule in ONE pass. (Scanning all owners once per key,
            # as section 10 does, is O(molecules x spectra) and far too slow for 80,000 molecules.)
            rows_of_key = defaultdict(list)
            for row_index, owner in enumerate(owners):
                rows_of_key[owner].append(row_index)
            for key in chunk:
                rows = rows_of_key.get(key)
                if not rows:
                    continue
                for size in sizes:
                    arrays[size][len(kept_keys)] = outputs[size][rows].mean(axis=0)
                kept_keys.append(key)          # after the write: it indexes the next free row

            chunk_number = chunk_start // molecules_per_chunk
            if chunk_number % 25 == 0:
                done = min(chunk_start + molecules_per_chunk, len(keys))
                print(f"    {tag}: {done:,}/{len(keys):,} molecules  ({(time.time() - start_time) / 60:.1f} min)")

        if not kept_keys:
            print(f"    {tag}: nothing to export")
            return {}

        written = {"molecules": len(kept_keys), "skipped": skipped, "arrays": {}}
        keys_path = WORK_DIR / f"mist_keys_{tag}.npy"
        np.save(keys_path, np.array(kept_keys))
        for size in sizes:
            array = arrays[size][:len(kept_keys)]
            path = WORK_DIR / f"mist_fp{size}_{tag}.npy"
            np.save(path, array)
            written["arrays"][str(size)] = {"file": path.name, "shape": list(array.shape),
                                            "dtype": "float16", "megabytes": round(array.nbytes / 1e6, 1)}
            print(f"    {tag}: wrote {path.name}  shape {array.shape}  {array.nbytes / 1e6:.0f} MB")
        arrays.clear()
        print(f"    {tag}: {len(kept_keys):,} molecules exported, {skipped} skipped "
              f"({(time.time() - start_time) / 60:.1f} min)")
        return written


    if EXPORT_FINGERPRINTS:
        export_metadata = {
            "what": ("MIST bit PROBABILITIES (not thresholded), averaged over each molecule's spectra. "
                     "Row i of mist_fp<size>_<tag>.npy corresponds to entry i of mist_keys_<tag>.npy."),
            "fingerprint": f"Morgan radius {FP_RADIUS}; the <size>-bit array equals RDKit's native "
                           f"<size>-bit Morgan fingerprint (the 4096-bit head folded by bit % <size>)",
            "formula_used": {"train": "true formula",
                             "validation": "msbuddy top-1 (real CASMI setting)",
                             "test": "msbuddy top-1 (real CASMI setting)",
                             "validation_trueformula": "true formula",
                             "test_trueformula": "true formula"},
            "mist_checkpoint": "mist_casmi.pt",
            "split_file": SPLIT_FILE_OUT.name if SPLIT_FILE_IN is None else str(SPLIT_FILE_IN),
            "settings": {"RUN_SIZE": RUN_SIZE, "FP_BITS": FP_BITS, "FP_RADIUS": FP_RADIUS,
                         "MIST_MAX_EPOCHS": MIST_MAX_EPOCHS,
                         "fingerprint_threshold_chosen_on_validation": float(FINGERPRINT_THRESHOLD)},
            "head_validation_tanimoto": {},
            "files": {},
        }

        for size in EXPORT_FP_SIZES:
            value = validation_tanimoto_for_head(size)
            export_metadata["head_validation_tanimoto"][str(size)] = value
            print(f"Validation Tanimoto of the {size}-bit head (true formula, threshold 0.5): {value:.3f}")

        predicted_formula_of = {k: predicted_formulas[k][0]
                                for k in validation_keys + test_keys if predicted_formulas.get(k)}

        export_jobs = [
            ("validation", validation_keys, predicted_formula_of, None),
            ("test", test_keys, predicted_formula_of, None),
            ("validation_trueformula", validation_keys, true_formula_of, validation_examples),
            ("test_trueformula", test_keys, true_formula_of, None),
        ]
        if EXPORT_TRAIN:
            export_jobs.append(("train", train_keys, {}, train_examples))

        for tag, keys, formula_of, prebuilt in export_jobs:
            print(f"Exporting {tag} ({len(keys):,} molecules) ...")
            export_metadata["files"][tag] = export_mist_fingerprints(
                keys, formula_of, tag, prebuilt_examples=prebuilt)

        with open(WORK_DIR / "mist_fingerprints_README.json", "w") as handle:
            json.dump(export_metadata, handle, indent=2)
        print("\nSaved", WORK_DIR / "mist_fingerprints_README.json")
        print("Hand your teammate: mist_fp2048_*.npy + mist_keys_*.npy + mist_fingerprints_README.json")
    else:
        print("EXPORT_FINGERPRINTS is False, skipping the fingerprint export")


    # ## 11. MolForge
    #
    # MolForge is an ordinary encoder–decoder transformer (6 + 6 layers, width 512, 8 heads), the same kind used for
    # machine translation:
    # * **source sentence** = the on-bit indices of the fingerprint, e.g. `"1 80 94 114 ..."`,
    # * **target sentence** = the SMILES, one token per atom/bond/ring symbol.
    #
    # There are two ways to get a MolForge here (see `MOLFORGE_MODE`):
    # * **pretrained**: download the authors' (or Neo et al.'s) weights and use their tokenizers and model class;
    # * **train_from_scratch**: our own copy of the architecture, trained on the fingerprints and SMILES of our
    #   *training* molecules. It is licence-clean and cannot have seen the test molecules, but it has only
    #   ~10⁵ molecules to learn from (Neo et al. used 2×10⁶). Neo et al. also found that 17k molecules gave 0 %,
    #   so expect the scratch decoder to be the weak link.
    #
    # Both are wrapped in the same small interface, so the beam search below works with either:
    # * `encode(source_ids) -> memory`
    # * `next_token_log_probs(target_ids, memory, source_mask) -> log-probabilities of the next token`

    PAD, BOS, EOS = 0, 1, 2
    SMILES_TOKEN_PATTERN = re.compile(
        r"(\[[^\]]+\]|Br|Cl|Si|Se|se|@@|%\d{2}|[BCNOPSFIbcnops]|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|\d)"
    )


    def smiles_tokens(smiles):
        return SMILES_TOKEN_PATTERN.findall(smiles)


    class ScratchTokenizers:
        """Source token = bit index + 4 (0..3 are pad/bos/eos/unk). Target tokens = SMILES symbols."""

        def __init__(self, training_smiles):
            counts = Counter(token for smiles in training_smiles for token in smiles_tokens(smiles))
            self.itos = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(counts)
            self.stoi = {token: i for i, token in enumerate(self.itos)}
            self.source_vocab_size = FP_BITS + 4
            self.target_vocab_size = len(self.itos)

        def encode_bits(self, on_bits):
            return [int(b) + 4 for b in sorted(on_bits)][:MAX_SOURCE_TOKENS]

        def encode_smiles(self, smiles):
            return [BOS] + [self.stoi.get(t, 3) for t in smiles_tokens(smiles)] + [EOS]

        def decode_smiles(self, ids):
            return "".join(self.itos[i] for i in ids if i > 3)


    class PretrainedTokenizers:
        """MolForge's own SentencePiece models (one for bit indices, one for SMILES tokens)."""

        def __init__(self, source_model_path, target_model_path):
            import sentencepiece as spm
            self.source = spm.SentencePieceProcessor(model_file=str(source_model_path))
            self.target = spm.SentencePieceProcessor(model_file=str(target_model_path))
            self.source_vocab_size = self.source.GetPieceSize()
            self.target_vocab_size = self.target.GetPieceSize()

        def encode_bits(self, on_bits):
            return self.source.EncodeAsIds(" ".join(str(int(b)) for b in sorted(on_bits)))[:MAX_SOURCE_TOKENS]

        def decode_smiles(self, ids):
            ids = [i for i in ids if i > 3]
            return self.target.DecodeIds(ids).replace(" ", "")


    class PositionalEncoding(nn.Module):
        """Fixed sine/cosine positions, as in 'Attention is all you need' (and MolForge)."""

        def __init__(self, dim, max_length=512):
            super().__init__()
            position = torch.arange(max_length)[:, None]
            div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
            table = torch.zeros(max_length, dim)
            table[:, 0::2] = torch.sin(position * div)
            table[:, 1::2] = torch.cos(position * div)
            self.register_buffer("table", table)
            self.scale = math.sqrt(dim)

        def forward(self, x):
            return x * self.scale + self.table[: x.shape[1]][None]


    class ScratchMolForge(nn.Module):
        """MolForge's architecture (pre-norm encoder-decoder transformer), written with torch.nn."""

        def __init__(self, source_vocab, target_vocab):
            super().__init__()
            self.source_embedding = nn.Embedding(source_vocab, MF_DIM, padding_idx=PAD)
            self.target_embedding = nn.Embedding(target_vocab, MF_DIM, padding_idx=PAD)
            self.positions = PositionalEncoding(MF_DIM)
            self.transformer = nn.Transformer(
                d_model=MF_DIM, nhead=MF_HEADS, num_encoder_layers=MF_LAYERS, num_decoder_layers=MF_LAYERS,
                dim_feedforward=MF_FF, dropout=MF_DROPOUT, batch_first=True, norm_first=True,
            )
            self.output = nn.Linear(MF_DIM, target_vocab)

        def encode(self, source_ids):
            source_mask = source_ids != PAD
            memory = self.transformer.encoder(self.positions(self.source_embedding(source_ids)),
                                              src_key_padding_mask=~source_mask)
            return memory, source_mask

        def decode(self, target_ids, memory, source_mask):
            length = target_ids.shape[1]
            causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=target_ids.device), diagonal=1)
            hidden = self.transformer.decoder(
                self.positions(self.target_embedding(target_ids)), memory, tgt_mask=causal,
                tgt_key_padding_mask=target_ids == PAD, memory_key_padding_mask=~source_mask,
            )
            return self.output(hidden)                                        # [B, T, vocab]

        def next_token_log_probs(self, target_ids, memory, source_mask):
            return torch.log_softmax(self.decode(target_ids, memory, source_mask)[:, -1].float(), dim=-1)


    class PretrainedMolForge:
        """Wraps the authors' Transformer class so it has the same encode / next_token_log_probs methods."""

        def __init__(self, checkpoint_path, tokenizers):
            sys.path.insert(0, str(MOLFORGE_REPO_DIR))
            from types import SimpleNamespace
            from MolForge.transformer import Transformer      # the authors' code (CC BY-NC-SA 4.0)
            args = SimpleNamespace(src_seq_len=MAX_SOURCE_TOKENS, trg_seq_len=MAX_TARGET_TOKENS, rank=DEVICE)
            self.model = Transformer(tokenizers.source_vocab_size, tokenizers.target_vocab_size, args).to(DEVICE)
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state = payload.get("model_state_dict", payload)
            self.model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
            self.model.eval()

        def encode(self, source_ids):
            # Their positional encoding has a fixed length, so we pad the source to exactly MAX_SOURCE_TOKENS.
            source_ids = F.pad(source_ids, (0, MAX_SOURCE_TOKENS - source_ids.shape[1]), value=PAD)
            source_mask = source_ids != PAD
            x = self.model.src_positional_encoder(self.model.src_embedding(source_ids))
            return self.model.encoder(x, source_mask[:, None, :]), source_mask

        def next_token_log_probs(self, target_ids, memory, source_mask):
            length = target_ids.shape[1]
            padded = F.pad(target_ids, (0, MAX_TARGET_TOKENS - length), value=PAD)   # fixed length again
            causal = torch.tril(torch.ones(MAX_TARGET_TOKENS, MAX_TARGET_TOKENS, dtype=torch.bool, device=DEVICE))
            decoder_mask = (padded != PAD)[:, None, :] & causal[None]
            x = self.model.trg_positional_encoder(self.model.trg_embedding(padded))
            hidden, _ = self.model.decoder(x, memory, source_mask[:, None, :], decoder_mask)
            return torch.log_softmax(self.model.output_linear(hidden[:, length - 1]).float(), dim=-1)

        def eval(self):
            return self


    # ### Getting the pretrained checkpoint (only for the two "pretrained" modes)
    #
    # * `pretrained_2048`: clone `knu-lcbc/MolForge` (it contains the tokenizers) and download the
    #   "top-performing" archive from Google Drive with `gdown`. The ECFP4 + SMILES model is the one we need.
    # * `pretrained_4096`: clone `knu-lcbc/MolForge` (for the model class) and download
    #   `checkpoints/molforge/{decoder.pth, source.model, target.model}` from the Hugging Face repo
    #   `harrylau/msms-models` (Neo et al.'s 4096-bit model, mirrored by the 2026 re-check).
    #
    # If a download fails, upload the files as a Kaggle dataset and set `MOLFORGE_CHECKPOINT_DIR` to it.

    def clone_molforge_repo():
        pip_install("selfies")          # the MolForge package imports it on start-up
        if not (MOLFORGE_REPO_DIR / "MolForge" / "transformer.py").exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/knu-lcbc/MolForge.git",
                            str(MOLFORGE_REPO_DIR)], check=True)


    def get_pretrained_2048_files():
        import shutil, tarfile, zipfile
        clone_molforge_repo()
        found = list(MOLFORGE_CHECKPOINT_DIR.rglob("ECFP4_smiles*.pth"))
        if not found:
            pip_install("gdown")
            import gdown
            MOLFORGE_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            archive = MOLFORGE_CHECKPOINT_DIR / "molforge_top_models"
            gdown.download("https://drive.google.com/uc?id=1zl6HBdwYsnA4JcnOi1o6OmcrRDB5iySK", str(archive), quiet=False)
            if zipfile.is_zipfile(archive):
                shutil.unpack_archive(str(archive), str(MOLFORGE_CHECKPOINT_DIR), "zip")
            elif tarfile.is_tarfile(archive):
                shutil.unpack_archive(str(archive), str(MOLFORGE_CHECKPOINT_DIR), "gztar")
            found = list(MOLFORGE_CHECKPOINT_DIR.rglob("ECFP4_smiles*.pth"))
        if not found:
            raise FileNotFoundError("No ECFP4_smiles*.pth checkpoint found after download")
        sp_dir = MOLFORGE_REPO_DIR / "data" / "sp"
        return found[0], sp_dir / "ECFP4_vocab_sp.model", sp_dir / "smiles_vocab_sp.model"


    def get_pretrained_4096_files():
        clone_molforge_repo()
        names = ["decoder.pth", "source.model", "target.model"]
        paths = [MOLFORGE_CHECKPOINT_DIR / n for n in names]
        if not all(p.exists() for p in paths):
            pip_install("huggingface_hub")
            from huggingface_hub import hf_hub_download
            paths = [Path(hf_hub_download("harrylau/msms-models", f"checkpoints/molforge/{n}")) for n in names]
        return paths


    if MOLFORGE_MODE == "pretrained_2048":
        checkpoint_path, source_sp, target_sp = get_pretrained_2048_files()
        tokenizers = PretrainedTokenizers(source_sp, target_sp)
        molforge = PretrainedMolForge(checkpoint_path, tokenizers)
    elif MOLFORGE_MODE == "pretrained_4096":
        checkpoint_path, source_sp, target_sp = get_pretrained_4096_files()
        tokenizers = PretrainedTokenizers(source_sp, target_sp)
        molforge = PretrainedMolForge(checkpoint_path, tokenizers)
    else:
        tokenizers = ScratchTokenizers([molecule_info[k]["smiles"] for k in all_train_keys])
        molforge = ScratchMolForge(tokenizers.source_vocab_size, tokenizers.target_vocab_size).to(DEVICE)
    print(f"MolForge mode: {MOLFORGE_MODE}; source vocab {tokenizers.source_vocab_size}, "
          f"target vocab {tokenizers.target_vocab_size}")


    # ### Training the scratch MolForge (skipped for the pretrained modes)
    #
    # Training pairs = (true fingerprint on-bits, SMILES) of our training molecules. We use **all** training molecules
    # of the split, not only the subsample that has spectra, because this stage needs no spectra (the same trick as
    # DiffMS's decoder pretraining). Loss = cross-entropy on the next SMILES token (teacher forcing).
    # Learning rate: linear warm-up, then decay with 1/√step.

    def pad_sequences(sequences):
        longest = max(len(s) for s in sequences)
        array = np.full((len(sequences), longest), PAD, dtype=np.int64)
        for i, s in enumerate(sequences):
            array[i, :len(s)] = s
        return torch.from_numpy(array).to(DEVICE)


    if MOLFORGE_MODE == "train_from_scratch" and not os.environ.get("MOLFORGE_CKPT"):
        pair_keys = [k for k in all_train_keys if len(smiles_tokens(molecule_info[k]["smiles"])) + 2 <= MAX_TARGET_TOKENS]
        pairs = [(tokenizers.encode_bits(molecule_info[k]["on_bits"]), tokenizers.encode_smiles(molecule_info[k]["smiles"]))
                 for k in pair_keys]
        validation_pairs = [(tokenizers.encode_bits(molecule_info[k]["on_bits"]), tokenizers.encode_smiles(molecule_info[k]["smiles"]))
                            for k in validation_keys]
        print(f"Decoder training pairs: {len(pairs):,}")

        mf_optimizer = torch.optim.AdamW(molforge.parameters(), lr=MF_LEARNING_RATE, betas=(0.9, 0.98), weight_decay=0.0)
        mf_scheduler = torch.optim.lr_scheduler.LambdaLR(
            mf_optimizer, lambda step: min((step + 1) / MF_WARMUP_STEPS, math.sqrt(MF_WARMUP_STEPS / (step + 1)))
        )
        mf_scaler = torch.amp.GradScaler(enabled=USE_AMP)

        def decoder_loss(batch_pairs):
            source = pad_sequences([s for s, _ in batch_pairs])
            target = pad_sequences([t for _, t in batch_pairs])
            memory, source_mask = molforge.encode(source)
            logits = molforge.decode(target[:, :-1], memory, source_mask)
            return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target[:, 1:].reshape(-1), ignore_index=PAD)

        best_validation_loss, best_mf_state = float("inf"), None
        mf_start = time.time()
        for epoch in range(1, MF_MAX_EPOCHS + 1):
            molforge.train()
            order = np.random.permutation(len(pairs))
            losses = []
            for start_index in range(0, len(order), MF_BATCH_SIZE):
                batch_pairs = [pairs[i] for i in order[start_index:start_index + MF_BATCH_SIZE]]
                with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                    loss = decoder_loss(batch_pairs)
                mf_optimizer.zero_grad()
                mf_scaler.scale(loss).backward()
                mf_scaler.unscale_(mf_optimizer)
                torch.nn.utils.clip_grad_norm_(molforge.parameters(), 1.0)
                mf_scaler.step(mf_optimizer)
                mf_scaler.update()
                mf_scheduler.step()
                losses.append(loss.item())

            molforge.eval()
            with torch.no_grad():
                validation_loss = np.mean([decoder_loss(validation_pairs[i:i + 256]).item()
                                           for i in range(0, len(validation_pairs), 256)])
            minutes = (time.time() - mf_start) / 60
            print(f"epoch {epoch:3d}  train loss {np.mean(losses):.3f}  validation loss {validation_loss:.3f}  ({minutes:.1f} min)")
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_mf_state = {name: value.detach().clone() for name, value in molforge.state_dict().items()}
            if minutes > MF_TIME_BUDGET_MINUTES:
                print("Time budget reached, stopping.")
                break
        molforge.load_state_dict(best_mf_state)
        molforge.eval()
        torch.save(best_mf_state, WORK_DIR / "molforge_scratch_casmi.pt")
    if os.environ.get("MOLFORGE_CKPT"):
        # PLUS: no training -- load B3's trained MolForge (the vocabulary is rebuilt from the same training SMILES)
        if os.environ.get("PLUS_RANDOM_MOLFORGE") != "1":           # "1" only for a local code test
            molforge.load_state_dict(torch.load(os.environ["MOLFORGE_CKPT"], map_location=DEVICE))
        molforge.eval()
        print("MolForge ready (target vocab", tokenizers.target_vocab_size, ")")


    # ### Beam search
    #
    # We keep the `BEAM_SIZE` most likely partial SMILES for each molecule. At every step each partial string is
    # extended by every possible token, and the `BEAM_SIZE` best extensions (by total log-probability) survive.
    # A string that has written `<eos>` is finished and keeps its score. All molecules of a batch are decoded together.
    #
    # (The beam search in the original MolForge repository calls `queue.get()` twice per beam and crashes; the 2026
    # re-check had to patch it. Ours is written from scratch.)

    @torch.no_grad()
    def beam_search(source_lists, beam_size=BEAM_SIZE, max_length=MAX_TARGET_TOKENS):
        """source_lists: list of token-id lists. Returns, per input, a list of (token ids, log-probability)."""
        n = len(source_lists)
        source = pad_sequences([s if len(s) else [3] for s in source_lists])
        memory, source_mask = molforge.encode(source)
        memory = memory.repeat_interleave(beam_size, dim=0)                    # one copy per beam
        source_mask = source_mask.repeat_interleave(beam_size, dim=0)

        sequences = torch.full((n * beam_size, 1), BOS, dtype=torch.long, device=DEVICE)
        scores = torch.zeros(n, beam_size, device=DEVICE)
        scores[:, 1:] = float("-inf")                                          # at the start only beam 0 is real
        finished = torch.zeros(n, beam_size, dtype=torch.bool, device=DEVICE)

        for _ in range(max_length - 1):
            log_probs = molforge.next_token_log_probs(sequences, memory, source_mask)    # [n * beam, vocab]
            vocab = log_probs.shape[-1]
            log_probs = log_probs.view(n, beam_size, vocab)
            log_probs[..., PAD] = float("-inf")
            log_probs[..., BOS] = float("-inf")
            # A finished beam may only add padding, at no cost.
            log_probs[finished] = float("-inf")
            log_probs[..., PAD] = torch.where(finished, torch.zeros_like(scores), torch.full_like(scores, float("-inf")))

            candidate_scores = (scores[..., None] + log_probs).view(n, -1)        # [n, beam * vocab]
            scores, flat_index = candidate_scores.topk(beam_size, dim=-1)
            beam_index = torch.div(flat_index, vocab, rounding_mode="floor")
            token = flat_index % vocab

            rows = (torch.arange(n, device=DEVICE)[:, None] * beam_size + beam_index).view(-1)
            sequences = torch.cat([sequences[rows], token.view(-1, 1)], dim=1)
            finished = finished.gather(1, beam_index) | (token == EOS)
            if finished.all():
                break

        sequences = sequences.view(n, beam_size, -1).tolist()
        results = []
        for i in range(n):
            beams = []
            for b in range(beam_size):
                if scores[i, b].item() == float("-inf"):
                    continue
                ids = [t for t in sequences[i][b][1:] if t not in (PAD,)]
                if EOS in ids:
                    ids = ids[:ids.index(EOS)]
                beams.append((ids, scores[i, b].item()))
            results.append(beams)
        return results


    # ## 12. Generating molecules and the error-source table
    #
    # We run the same decoder on three kinds of fingerprints for the same test molecules:
    #
    # | Row | Fingerprint given to MolForge | What it measures |
    # |---|---|---|
    # | **A. Decoder ceiling** | the *true* fingerprint | how good MolForge is if MIST were perfect |
    # | **B. Formula given** | MIST with peaks labelled from the *true* formula | the paper's setting |
    # | **C. B3, CASMI setting** | MIST with peaks labelled from the *predicted* formula | our actual baseline |
    #
    # A − B is the cost of MIST's fingerprint errors; B − C is the cost of guessing the formula.
    #
    # Every row is reported twice: with all beams, and with **formula filtering** (drop generated molecules whose
    # formula differs from the formula we believe in: the true one in A and B, the predicted one in C).
    # The filtered version is the fair comparison with B2, because DiffMS is forced to use exactly the formula.
    #
    # Metrics (on InChIKey-14, stereo ignored): top-1 and top-10 exact match, Tanimoto of the top-1 molecule,
    # best Tanimoto in the top 10, MCES distance of the top-1 molecule (lower is better), MRR, and % valid SMILES.

    def smiles_info(smiles):
        """Generated SMILES -> (key14, formula, canonical smiles), or None if RDKit cannot read it."""
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if molecule is None or molecule.GetNumAtoms() == 0:
            return None
        return Chem.MolToInchiKey(molecule)[:14], rdMolDescriptors.CalcMolFormula(molecule), Chem.MolToSmiles(molecule, isomericSmiles=False)


    def generate_for_fingerprints(on_bits_of_key):
        """Beam search for every key. Returns key -> list of (smiles, log-probability), best first."""
        keys = list(on_bits_of_key)
        generated = {}
        for start_index in range(0, len(keys), DECODE_BATCH_MOLECULES):
            chunk = keys[start_index:start_index + DECODE_BATCH_MOLECULES]
            beams = beam_search([tokenizers.encode_bits(on_bits_of_key[k]) for k in chunk])
            for key, key_beams in zip(chunk, beams):
                generated[key] = [(tokenizers.decode_smiles(ids), score) for ids, score in key_beams]
        return generated


    def rank_candidates(raw_candidates, allowed_formulas=None):
        """Turn raw beams into unique valid structures (best first). Optionally keep only allowed formulas."""
        ranked, seen = [], set()
        for smiles, score in sorted(raw_candidates, key=lambda c: -c[1]):
            info = smiles_info(smiles)
            if info is None:
                continue
            key14, formula, canonical = info
            if allowed_formulas is not None and formula not in allowed_formulas:
                continue
            if key14 in seen:
                continue
            seen.add(key14)
            ranked.append({"key14": key14, "smiles": canonical, "score": score})
        return ranked


    def rank_candidates_with_fallback(raw_candidates, allowed_formulas):
        """Formula filter, but keep the unfiltered beams when the filter removes everything.

        Without this a molecule for which MolForge never wrote the right formula contributes an
        EMPTY candidate list, which scores zero on every metric and leaves a blank row in the
        submission file. Returns (ranked, used_fallback).
        """
        ranked = rank_candidates(raw_candidates, allowed_formulas)
        if ranked:
            return ranked, False
        fallback = rank_candidates(raw_candidates)
        # True only when the fallback actually supplied something, so the count in the CSV means
        # "these candidates came from the unfiltered beams" rather than "the filter was empty".
        return fallback, bool(fallback)


    def tanimoto_smiles(smiles_a, smiles_b):
        a, b = Chem.MolFromSmiles(smiles_a), Chem.MolFromSmiles(smiles_b)
        if a is None or b is None:
            return 0.0
        return DataStructs.TanimotoSimilarity(split_fingerprint_generator.GetFingerprint(a),
                                              split_fingerprint_generator.GetFingerprint(b))


    # ---------------------------------------------------------------------------
    # MCES. The solver name matters more than it looks.
    #
    # myopic_mces only calls the ILP solver for pairs of molecules that are CLOSE together;
    # pairs further apart than `threshold` are settled by a cheap bound and never reach the solver.
    # So if the solver name does not exist in the installed PuLP, every call on a GOOD prediction
    # raises (including every exact match, whose true distance is 0) while every call on a BAD
    # prediction still returns a number. Catching that exception and averaging what is left does
    # not crash -- it silently reports the mean over the failures only, which is badly inflated.
    # Hence: pick a solver that exists, then prove it by checking that a molecule compared with
    # itself gives exactly 0.
    # ---------------------------------------------------------------------------
    def pick_mces_solver():
        import pulp
        for name in ("PULP_CBC_CMD", "COIN_CMD", "HiGHS_CMD", "GLPK_CMD", "SCIP_CMD"):
            solver_class = getattr(pulp, name, None)
            if solver_class is None:
                continue
            try:
                if solver_class(msg=False).available():
                    return name
            except Exception:
                continue
        return None


    MCES_SOLVER_USED = MCES_SOLVER or pick_mces_solver()
    if MCES_SOLVER_USED:
        from myopic_mces import MCES as _MCES_CHECK
        _self_smiles = "CCOc1ccccc1C(=O)NCCN1CCc2sccc2C1"
        try:
            _self_distance = _MCES_CHECK(_self_smiles, _self_smiles, threshold=15,
                                         solver=MCES_SOLVER_USED, solver_options={"msg": 0})[1]
        except Exception as error:
            _self_distance, _ = None, print("MCES self-check raised:", repr(error))
        print(f"MCES solver: {MCES_SOLVER_USED}; self-distance check (must be 0.0): {_self_distance}")
        if _self_distance != 0.0:
            print("  -> MCES is not trustworthy in this environment; it will be reported as missing.")
            MCES_SOLVER_USED = None
    else:
        print("MCES solver: none available in this PuLP build; MCES will be reported as missing.")


    def mces_distance(smiles_a, smiles_b):
        """Myopic MCES distance (lower = more similar). NaN if it could not be computed."""
        if not MCES_SOLVER_USED:
            return np.nan
        from myopic_mces import MCES
        try:
            return MCES(smiles_a, smiles_b, threshold=15,
                        solver=MCES_SOLVER_USED, solver_options={"msg": 0})[1]
        except Exception:
            return np.nan


    def evaluate(ranked_of_key, raw_of_key, keys, top_k=10, with_mces=True):
        hits1, hits10, reciprocal, tanimoto1, best_tanimoto10, mces1 = [], [], [], [], [], []
        n_raw, n_valid, n_empty, n_mces_failed = 0, 0, 0, 0
        mces_deadline = time.time() + MCES_TIME_BUDGET_SECONDS
        for i, key in enumerate(keys):
            truth = molecule_info[key]
            ranked = ranked_of_key.get(key, [])
            if not ranked:
                n_empty += 1
            found_keys = [c["key14"] for c in ranked]
            hits1.append(truth["key14"] in found_keys[:1])
            hits10.append(truth["key14"] in found_keys[:top_k])
            reciprocal.append(1 / (found_keys.index(truth["key14"]) + 1) if truth["key14"] in found_keys[:25] else 0.0)
            similarities = [tanimoto_smiles(c["smiles"], truth["smiles"]) for c in ranked[:top_k]]
            tanimoto1.append(similarities[0] if similarities else 0.0)
            best_tanimoto10.append(max(similarities) if similarities else 0.0)
            if (COMPUTE_MCES and with_mces and MCES_SOLVER_USED and ranked
                    and i < MCES_MAX_PAIRS and time.time() < mces_deadline):
                value = mces_distance(ranked[0]["smiles"], truth["smiles"])
                if np.isnan(value):
                    n_mces_failed += 1
                else:
                    mces1.append(value)
            raw = raw_of_key.get(key, [])
            n_raw += len(raw)
            n_valid += sum(smiles_info(s) is not None for s, _ in raw)
        return {
            "molecules": len(keys),
            "top-1 %": 100 * np.mean(hits1), "top-10 %": 100 * np.mean(hits10),
            "Tanimoto@1": np.mean(tanimoto1), "max Tanimoto@10": np.mean(best_tanimoto10),
            # MCES is averaged only over molecules that produced a candidate; "MCES n" says how many.
            "MCES@1": float(np.mean(mces1)) if mces1 else np.nan,
            "MCES n": len(mces1), "MCES failed": n_mces_failed,
            "MRR": np.mean(reciprocal), "valid SMILES %": 100 * n_valid / max(n_raw, 1),
            "no candidate": n_empty,
        }


    def thresholded_bits(probabilities_of_key):
        return {k: list(np.flatnonzero(p >= FINGERPRINT_THRESHOLD)) for k, p in probabilities_of_key.items()}


    # =====================================================================================================
    # ## 12-PLUS. B3 + inference-time adaptations (no retraining)
    #
    # Every adaptation below is an existing idea, applied to MIST + MolForge (cite them as such):
    #   (1) formula-constrained beam search  - Mismetti et al. 2025 (formula-constrained generation), MSNovelist
    #   (2) fingerprint sampling + voting    - sample on-bits from MIST's bit probabilities (conditioning diversity,
    #                                          cf. MARLIN 2026); a candidate found from many samples gets more votes
    #   (3) rerank with 4 evidence terms     - MolForge log-prob, votes, fingerprint match (MSNovelist-style rescoring),
    #                                          fragment explanation of the spectrum (MetFrag-style)
    #   (4) rerank weights tuned on VALIDATION only
    # Rows are reported as a ladder on the same 300 test molecules as B3.
    # =====================================================================================================
    import itertools

    ADAPT_SAMPLES = int(os.environ.get("ADAPT_SAMPLES", 4))         # sampled fingerprints per molecule (+1 thresholded)
    ADAPT_VAL_N = int(os.environ.get("ADAPT_VAL_N", 150))          # validation molecules used to tune the weights
    ADAPT_BATCH = int(os.environ.get("ADAPT_BATCH", 48))           # molecules decoded together
    ADAPT_DIR = WORK_DIR / "adaptations"
    ADAPT_DIR.mkdir(parents=True, exist_ok=True)

    HEAVY = [e for e in ELEMENTS if e != "H"]
    HEAVY_INDEX = [ELEMENT_INDEX[e] for e in HEAVY]

    # ---------- (1) which heavy atom does each SMILES token add? ----------
    BRACKET_PATTERN = re.compile(r"\[\d*([A-Z][a-z]?|[a-z]{1,2})")
    AROMATIC = {"c": "C", "n": "N", "o": "O", "s": "S", "p": "P", "b": "B", "se": "Se", "as": "As", "si": "Si"}

    def token_element(token):
        if token.startswith("["):
            match = BRACKET_PATTERN.match(token)
            if match is None:
                return None
            symbol = match.group(1)
            symbol = AROMATIC.get(symbol, symbol)
            if symbol not in ELEMENT_INDEX and len(symbol) == 2:          # e.g. "[nH]" read as "n" + rest
                symbol = AROMATIC.get(symbol[0], symbol[0].upper())
            return symbol
        if token in AROMATIC:
            return AROMATIC[token]
        if token in ELEMENT_INDEX:
            return token
        return None

    token_atom_matrix = np.zeros((tokenizers.target_vocab_size, len(HEAVY)), dtype=np.int64)
    for token_id, token in enumerate(tokenizers.itos):
        element = token_element(token)
        if element in HEAVY:
            token_atom_matrix[token_id, HEAVY.index(element)] = 1
    TOKEN_ATOMS = torch.from_numpy(token_atom_matrix).to(DEVICE)
    print("Atom tokens per element:", {e: int(token_atom_matrix[:, i].sum()) for i, e in enumerate(HEAVY)
                                        if token_atom_matrix[:, i].sum() > 0})

    def heavy_counts(formula):
        vector = formula_to_vector(formula)
        return None if vector is None else vector[HEAVY_INDEX]

    @torch.no_grad()
    def beam_search_constrained(source_lists, limits, beam_size=BEAM_SIZE, max_length=MAX_TARGET_TOKENS):
        """Same beam search as B3, but a token is forbidden if it adds more atoms of an element than the formula has,
        and <eos> is only allowed once every heavy-atom count matches the formula exactly."""
        n = len(source_lists)
        source = pad_sequences([s if len(s) else [3] for s in source_lists])
        memory, source_mask = molforge.encode(source)
        memory = memory.repeat_interleave(beam_size, dim=0)
        source_mask = source_mask.repeat_interleave(beam_size, dim=0)
        limit = torch.from_numpy(np.stack(limits)).to(DEVICE)                      # [n, E]

        sequences = torch.full((n * beam_size, 1), BOS, dtype=torch.long, device=DEVICE)
        used = torch.zeros(n * beam_size, len(HEAVY), dtype=torch.long, device=DEVICE)
        scores = torch.zeros(n, beam_size, device=DEVICE)
        scores[:, 1:] = float("-inf")
        finished = torch.zeros(n, beam_size, dtype=torch.bool, device=DEVICE)

        for _ in range(max_length - 1):
            log_probs = molforge.next_token_log_probs(sequences, memory, source_mask)
            vocab = log_probs.shape[-1]
            log_probs = log_probs.view(n, beam_size, vocab)
            used_view = used.view(n, beam_size, 1, -1)
            too_many = ((used_view + TOKEN_ATOMS.view(1, 1, vocab, -1)) > limit.view(n, 1, 1, -1)).any(-1)
            log_probs = log_probs.masked_fill(too_many, float("-inf"))
            complete = (used.view(n, beam_size, -1) == limit.view(n, 1, -1)).all(-1)
            log_probs[..., EOS] = torch.where(complete, log_probs[..., EOS], torch.full_like(scores, float("-inf")))
            log_probs[..., PAD] = float("-inf")
            log_probs[..., BOS] = float("-inf")
            log_probs[finished] = float("-inf")
            log_probs[..., PAD] = torch.where(finished, torch.zeros_like(scores), torch.full_like(scores, float("-inf")))

            candidate_scores = (scores[..., None] + log_probs).view(n, -1)
            scores, flat_index = candidate_scores.topk(beam_size, dim=-1)
            beam_index = torch.div(flat_index, vocab, rounding_mode="floor")
            token = flat_index % vocab
            rows = (torch.arange(n, device=DEVICE)[:, None] * beam_size + beam_index).view(-1)
            sequences = torch.cat([sequences[rows], token.view(-1, 1)], dim=1)
            used = used[rows] + TOKEN_ATOMS[token.view(-1)]
            finished = finished.gather(1, beam_index) | (token == EOS)
            if finished.all():
                break

        sequences = sequences.view(n, beam_size, -1).tolist()
        results = []
        for i in range(n):
            beams = []
            for b in range(beam_size):
                if scores[i, b].item() == float("-inf"):
                    continue
                ids = [t for t in sequences[i][b][1:] if t != PAD]
                if EOS not in ids:
                    continue                                    # never finished -> cannot match the formula
                ids = ids[:ids.index(EOS)]
                # self-check: a finished constrained beam must contain exactly the formula's heavy atoms
                assert (token_atom_matrix[ids].sum(axis=0) == limits[i]).all(), "formula constraint violated"
                beams.append((ids, scores[i, b].item()))
            results.append(beams)
        return results

    def decode(on_bits_of_key, formula_of_key=None):
        """key -> list of (smiles, log-prob). formula_of_key given -> formula-constrained beam search."""
        keys = list(on_bits_of_key)
        out = {}
        if os.environ.get("PLUS_FAKE_DECODE") == "1":           # LOCAL CODE TEST ONLY: known molecules as "beams"
            for k in keys:
                out[k] = [(molecule_info[k]["smiles"], -1.0), ("CCO", -2.0), ("c1ccccc1O", -3.0)]
            return out
        for start_index in range(0, len(keys), ADAPT_BATCH):
            chunk = keys[start_index:start_index + ADAPT_BATCH]
            sources = [tokenizers.encode_bits(on_bits_of_key[k]) for k in chunk]
            if formula_of_key is None:
                beams = beam_search(sources)
            else:
                beams = beam_search_constrained(sources, [heavy_counts(formula_of_key[k]) for k in chunk])
            for key, key_beams in zip(chunk, beams):
                out[key] = [(tokenizers.decode_smiles(ids), score) for ids, score in key_beams]
        return out

    def sampled_bits(probabilities_of_key, n_samples, seed):
        """Sample j: each bit is on with MIST's probability (sample 0 = the usual thresholded fingerprint)."""
        samples = [{k: list(np.flatnonzero(p >= FINGERPRINT_THRESHOLD)) for k, p in probabilities_of_key.items()}]
        rng = np.random.default_rng(seed)
        for _ in range(n_samples):
            samples.append({k: list(np.flatnonzero(rng.random(p.shape[0]) < p)) for k, p in probabilities_of_key.items()})
        return samples

    def decode_pooled(probabilities_of_key, formula_of_key, n_samples, tag, seed=0):
        """Decode every fingerprint sample (formula-constrained). Returns key -> list of (smiles, logprob, sample)."""
        cache = ADAPT_DIR / f"pooled_{tag}.pkl"
        if cache.exists():
            with open(cache, "rb") as handle:
                return pickle.load(handle)
        pooled = defaultdict(list)
        start_time = time.time()
        for j, bits in enumerate(sampled_bits(probabilities_of_key, n_samples, seed)):
            keys = [k for k in bits if formula_of_key.get(k) and heavy_counts(formula_of_key[k]) is not None]
            for key, beams in decode({k: bits[k] for k in keys}, formula_of_key).items():
                pooled[key].extend((s, score, j) for s, score in beams)
            print(f"  [{tag}] fingerprint sample {j + 1}/{n_samples + 1} decoded ({(time.time() - start_time) / 60:.1f} min)")
        pooled = dict(pooled)
        with open(cache, "wb") as handle:
            pickle.dump(pooled, handle)
        return pooled

    # ---------- (3) evidence terms for the rerank ----------
    def fingerprint_match(smiles, probabilities):
        """Mean log-likelihood of the candidate's own 4096 Morgan bits under MIST's bit probabilities."""
        molecule = Chem.MolFromSmiles(smiles)
        bits = np.zeros(FP_BITS, dtype=bool)
        bits[list(fingerprint_generator.GetFingerprint(molecule).GetOnBits())] = True
        p = np.clip(probabilities.astype(np.float64), 1e-4, 1 - 1e-4)
        return float(np.mean(np.where(bits, np.log(p), np.log(1 - p))))

    def fragment_formulas(smiles):
        """Heavy-atom count tuples of the pieces made by cutting 1 non-ring bond or 2 bonds of the same ring."""
        molecule = Chem.MolFromSmiles(smiles)
        n_atoms = molecule.GetNumAtoms()
        atom_element = [HEAVY.index(a.GetSymbol()) if a.GetSymbol() in HEAVY else -1 for a in molecule.GetAtoms()]
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molecule.GetBonds()]

        def pieces(removed):
            neighbours = [[] for _ in range(n_atoms)]
            for index, (a, b) in enumerate(bonds):
                if index not in removed:
                    neighbours[a].append(b)
                    neighbours[b].append(a)
            seen, result = [False] * n_atoms, []
            for start_atom in range(n_atoms):
                if seen[start_atom]:
                    continue
                stack, component = [start_atom], []
                seen[start_atom] = True
                while stack:
                    atom = stack.pop()
                    component.append(atom)
                    for other in neighbours[atom]:
                        if not seen[other]:
                            seen[other] = True
                            stack.append(other)
                result.append(component)
            return result

        found = set()
        cut_sets = [(b.GetIdx(),) for b in molecule.GetBonds() if not b.IsInRing()]
        for ring in molecule.GetRingInfo().BondRings():
            cut_sets += list(itertools.combinations(ring, 2))
        for cut in cut_sets:
            components = pieces(set(cut))
            if len(components) < 2:
                continue
            for component in components:
                counts = [0] * len(HEAVY)
                for atom in component:
                    if atom_element[atom] >= 0:
                        counts[atom_element[atom]] += 1
                found.add(tuple(counts))
        return found

    labelled_peaks_cache = {}

    def labelled_peaks(key, formula):
        """(heavy-atom count tuples, intensities) of the labelled peaks of all spectra of a molecule."""
        if (key, formula) not in labelled_peaks_cache:
            parent = formula_to_vector(formula)
            peaks = []
            for spectrum in spectra_of[key]:
                peak_formulas, intensities = label_peaks(spectrum, parent)
                for vector, intensity in zip(peak_formulas, intensities):
                    counts = tuple(int(c) for c in np.asarray(vector)[HEAVY_INDEX])
                    if counts != tuple(int(c) for c in parent[HEAVY_INDEX]):          # skip the precursor itself
                        peaks.append((counts, float(intensity)))
            labelled_peaks_cache[(key, formula)] = peaks
        return labelled_peaks_cache[(key, formula)]

    def fragment_explanation(smiles, key, formula):
        peaks = labelled_peaks(key, formula)
        total = sum(i for _, i in peaks)
        if total == 0:
            return 0.0
        fragments = fragment_formulas(smiles)
        return sum(i for counts, i in peaks if counts in fragments) / total

    def candidate_table(pooled, probabilities_of_key, formula_of_key, n_fingerprints):
        """key -> list of unique valid candidates (formula-checked) with their 4 evidence terms."""
        table = {}
        for key, raw in pooled.items():
            best = {}
            for smiles, score, sample in raw:
                info = smiles_info(smiles)
                if info is None:
                    continue
                key14, formula, canonical = info
                entry = best.setdefault(key14, {"key14": key14, "smiles": canonical, "formula": formula,
                                                "logprob": score, "samples": set()})
                entry["logprob"] = max(entry["logprob"], score)
                entry["samples"].add(sample)
            candidates = list(best.values())
            for c in candidates:
                c["votes"] = len(c["samples"]) / n_fingerprints
                c["fp_match"] = fingerprint_match(c["smiles"], probabilities_of_key[key])
                c["frag"] = fragment_explanation(c["smiles"], key, formula_of_key[key])
            if candidates:                                       # make log-probs comparable between molecules
                top = max(c["logprob"] for c in candidates)
                top_fp = max(c["fp_match"] for c in candidates)
                for c in candidates:
                    c["logprob_rel"] = c["logprob"] - top
                    c["fp_rel"] = (c["fp_match"] - top_fp) * 100
            table[key] = candidates
        return table

    def rank_by(candidates, allowed_formula, weights):
        """Formula filter (with fallback to all candidates), then sort by the weighted score."""
        w_logprob, w_votes, w_fp, w_frag = weights
        score = lambda c: (w_logprob * c["logprob_rel"] + w_votes * c["votes"] + w_fp * c["fp_rel"] + w_frag * c["frag"])
        matching = [c for c in candidates if c["formula"] == allowed_formula] or candidates
        return [{"key14": c["key14"], "smiles": c["smiles"], "score": score(c)}
                for c in sorted(matching, key=lambda c: -score(c))]

    def top1_and_mrr(ranked_of_key, keys):
        hits, reciprocal = [], []
        for key in keys:
            found = [c["key14"] for c in ranked_of_key.get(key, [])]
            truth = molecule_info[key]["key14"]
            hits.append(truth in found[:1])
            reciprocal.append(1 / (found.index(truth) + 1) if truth in found[:25] else 0.0)
        return float(np.mean(hits)), float(np.mean(reciprocal))

    # ---------- run ----------
    plus_results = {}
    N_FINGERPRINTS = ADAPT_SAMPLES + 1
    true_formula_eval = {k: molecule_info[k]["formula"] for k in eval_keys}
    msbuddy_formula_eval = {k: predicted_formulas[k][0] for k in eval_keys if predicted_formulas[k]}

    b3_list = os.environ.get("B3_TEST_LIST")
    if b3_list:
        expected = pd.read_csv(b3_list)["inchikey14"].tolist()
        print(f"Same 300 test molecules as B3: {sorted(expected) == sorted(eval_keys)} "
              f"(overlap {len(set(expected) & set(eval_keys))}/{len(expected)})")

    # Row 1: B3 itself (unconstrained beam search, thresholded fingerprint) -> must reproduce B3's numbers.
    raw_b3 = {}
    for setting, probabilities, formulas in [("B", probabilities_true_formula, true_formula_eval),
                                             ("C", probabilities_predicted_formula[0], msbuddy_formula_eval)]:
        raw_b3[setting] = decode({k: list(np.flatnonzero(p >= FINGERPRINT_THRESHOLD)) for k, p in probabilities.items()})
        ranked = {k: rank_candidates_with_fallback(raw_b3[setting].get(k, []), {formulas.get(k)})[0] for k in eval_keys}
        plus_results[f"{setting} | 1. B3 (reproduced)"] = evaluate(ranked, raw_b3[setting], eval_keys, with_mces=True)
        print(f"{setting} | 1. B3 (reproduced):", {m: round(v, 3) for m, v in plus_results[f'{setting} | 1. B3 (reproduced)'].items()})
    with open(ADAPT_DIR / "raw_b3.pkl", "wb") as handle:
        pickle.dump(raw_b3, handle)

    # Tune the rerank weights on VALIDATION (true formula), never on test.
    val_keys_tune = [k for k in validation_keys if k in validation_probabilities][:ADAPT_VAL_N]
    true_formula_val = {k: molecule_info[k]["formula"] for k in val_keys_tune}
    val_probabilities = {k: validation_probabilities[k] for k in val_keys_tune}
    pooled_val = decode_pooled(val_probabilities, true_formula_val, ADAPT_SAMPLES, "val_B", seed=1)
    table_val = candidate_table(pooled_val, val_probabilities, true_formula_val, N_FINGERPRINTS)
    grid = [w for w in itertools.product([0, 0.5, 1, 2], [0, 1, 2, 4], [0, 0.5, 1, 2], [0, 1, 2, 4]) if any(w)]
    tuning = []
    for weights in grid:
        ranked = {k: rank_by(table_val.get(k, []), true_formula_val[k], weights) for k in val_keys_tune}
        tuning.append((*top1_and_mrr(ranked, val_keys_tune), weights))
    tuning.sort(key=lambda t: (-t[0], -t[1]))
    BEST_WEIGHTS = tuning[0][2]
    print("Validation top-5 weight settings (top-1, MRR, (logprob, votes, fp_match, fragments)):")
    for row in tuning[:5]:
        print("  ", round(row[0], 3), round(row[1], 3), row[2])
    with open(ADAPT_DIR / "tuning.json", "w") as handle:
        json.dump({"best_weights": BEST_WEIGHTS, "top": [list(t[:2]) + [list(t[2])] for t in tuning[:20]]}, handle, indent=2)

    LOGPROB_ONLY = (1, 0, 0, 0)
    VOTES_FIRST = (1, 4, 0, 0)
    for setting, probabilities, formulas in [("B", probabilities_true_formula, true_formula_eval),
                                             ("C", probabilities_predicted_formula[0], msbuddy_formula_eval)]:
        pooled = decode_pooled(probabilities, formulas, ADAPT_SAMPLES, f"test_{setting}", seed=2)
        # Row 2: + formula-constrained beam search (only the thresholded fingerprint = sample 0)
        only_threshold = {k: [b for b in v if b[2] == 0] for k, v in pooled.items()}
        table_2 = candidate_table(only_threshold, probabilities, formulas, 1)
        ranked_2 = {k: rank_by(table_2.get(k, []), formulas.get(k), LOGPROB_ONLY) for k in eval_keys}
        # Row 3: + fingerprint sampling, candidates pooled and voted
        table_3 = candidate_table(pooled, probabilities, formulas, N_FINGERPRINTS)
        ranked_3 = {k: rank_by(table_3.get(k, []), formulas.get(k), VOTES_FIRST) for k in eval_keys}
        # Row 4: + rerank with all 4 evidence terms (weights from validation)
        ranked_4 = {k: rank_by(table_3.get(k, []), formulas.get(k), BEST_WEIGHTS) for k in eval_keys}
        raw_all = {k: [(s, score) for s, score, _ in v] for k, v in pooled.items()}
        for name, ranked, mces in [("2. + formula-constrained beam", ranked_2, False),
                                   ("3. + fingerprint sampling + votes", ranked_3, False),
                                   ("4. + rerank (val-tuned)", ranked_4, True)]:
            plus_results[f"{setting} | {name}"] = evaluate(ranked, raw_all, eval_keys, with_mces=mces)
            print(f"{setting} | {name}:", {m: round(v, 3) for m, v in plus_results[f'{setting} | {name}'].items()})
        pd.DataFrame(plus_results).T.to_csv(ADAPT_DIR / "B3_plus_metrics.csv")

    plus_table = pd.DataFrame(plus_results).T
    pd.set_option("display.width", 250)
    print(plus_table.round(3).to_string())
    plus_table.to_csv(ADAPT_DIR / "B3_plus_metrics.csv")
    print("Saved", ADAPT_DIR / "B3_plus_metrics.csv", "| weights:", BEST_WEIGHTS)
    raise SystemExit(0)
