"""
B1 baseline: spectrum -> SMILES transformer (MassSpecGym-style), Enveda CASMI 2026 data.
HPC version of B1_smiles_transformer.ipynb: same model, split, training and evaluation.

Usage (from ~/CASMI26, inside a Slurm job):
    python -u scripts/b1_smiles_transformer.py --quick-test     # ~10-20 min check, separate output folders
    python -u scripts/b1_smiles_transformer.py                  # full run (resumes automatically)
    python -u scripts/b1_smiles_transformer.py --eval-only      # skip training, evaluate models/b1/b1_best.pt

Outputs:
    models/b1/                b1_last.pt (resume), b1_best.pt (lowest val loss)
    results/b1/               b1_split.csv, b1_smiles_transformer_results.json, b1_per_molecule.csv,
                              b1_candidates.pkl, b1_history.csv
"""
import argparse
import json
import math
import os
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


# =====================================================================================
# 0. Configuration (same values as the notebook)
# =====================================================================================
PROJECT_DIR = Path.home() / "CASMI26"


class CFG:
    QUICK_TEST = False
    SEED = 2026

    DATA_DIR = PROJECT_DIR / "data" / "raw"
    SPLIT_FILE = None             # team split (.csv with inchikey14 + split, or shared_split.pkl); None = build one
    RESULTS_DIR = PROJECT_DIR / "results" / "b1"
    MODELS_DIR = PROJECT_DIR / "models" / "b1"

    # data
    MAX_PPM_ERROR = 20.0
    MAX_PEAKS = 60
    MIN_REL_INTENSITY = 0.001
    MAX_TOKENS = 128

    # split (only used when there is no split file)
    N_TEST_MOLECULES = 1000
    N_VAL_MOLECULES = 1000
    TANIMOTO_CUTOFF = 0.7
    TEST_ONLY_TIMSTOF = True

    # model
    D_MODEL = 256
    N_HEADS = 8
    ENCODER_LAYERS = 4
    DECODER_LAYERS = 4
    FEEDFORWARD = 1024
    DROPOUT = 0.1
    FOURIER_FREQS = 64
    USE_FORMULA = True

    # training
    RANDOM_SMILES = True
    BATCH_SIZE = 128
    LR = 3e-4
    WARMUP_STEPS = 1000
    EPOCHS = 30
    MAX_TRAIN_HOURS = 2.5         # per job; the next job resumes from b1_last.pt (course jobs are 4 h max)
    NUM_WORKERS = 4
    VAL_LOSS_EXAMPLES = 4096
    QUICK_GEN_CHECK_EVERY = 5

    # overfit sanity check
    OVERFIT_MOLECULES = 20
    OVERFIT_STEPS = 600

    # evaluation (must match B2/B3)
    N_SAMPLES = 100
    MAX_CANDIDATES = 25
    TEMPERATURE = 1.0
    FORMULA_FILTER = True
    MCES_THRESHOLD = 15
    MAX_TEST_SPECTRA = 8
    N_TEST_EVAL = None            # None = all test molecules
    TEST_KEYS = None              # optional file of inchikey14: evaluate only these test molecules
    EVAL_KEYS = None              # optional file of inchikey14 to score the trained model on (any split)
    EVAL_NAME = "b3_test"
    SAMPLE_BATCH = 500
    MCES_PROCESSES = 4


def apply_quick_test():
    CFG.QUICK_TEST = True
    CFG.N_TEST_MOLECULES, CFG.N_VAL_MOLECULES = 30, 30
    CFG.D_MODEL, CFG.N_HEADS, CFG.FEEDFORWARD = 64, 4, 256
    CFG.ENCODER_LAYERS = CFG.DECODER_LAYERS = 2
    CFG.FOURIER_FREQS = 16
    CFG.EPOCHS, CFG.BATCH_SIZE, CFG.WARMUP_STEPS = 1, 32, 50
    CFG.VAL_LOSS_EXAMPLES = 256
    CFG.OVERFIT_STEPS = 300
    CFG.N_SAMPLES, CFG.N_TEST_EVAL = 10, 20
    CFG.QUICK_GEN_CHECK_EVERY = 1
    CFG.RESULTS_DIR = PROJECT_DIR / "results" / "b1_quick_test"     # never overwrites the real run
    CFG.MODELS_DIR = PROJECT_DIR / "models" / "b1_quick_test"


QUICK_TEST_MAX_MOLECULES = 3000
JOB_START = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =====================================================================================
# 1. Chemistry helpers
# =====================================================================================
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ELEMENTS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se"]


def mol_from_smiles(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def inchikey14(mol):
    try:
        key = Chem.MolToInchiKey(mol)
        return key[:14] if key else None
    except Exception:
        return None


def formula_of(mol):
    return rdMolDescriptors.CalcMolFormula(mol)


def morgan_fp(mol):
    return MORGAN.GetFingerprint(mol)


def formula_counts(formula):
    """'C6H12O6' -> vector of element counts (last slot = any other element)"""
    counts = np.zeros(len(ELEMENTS) + 1, dtype=np.float32)
    for element, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        n = int(n) if n else 1
        if element in ELEMENTS:
            counts[ELEMENTS.index(element)] += n
        else:
            counts[-1] += n
    return counts


SMILES_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


def tokenize_smiles(smiles):
    """regex SMILES tokenizer (Schwaller et al.); None if a character is not covered"""
    tokens = SMILES_REGEX.findall(smiles)
    if "".join(tokens) != smiles:
        return None
    return tokens


def random_smiles(smiles):
    """same molecule written with a random atom order (augmentation)"""
    return Chem.MolToSmiles(mol_from_smiles(smiles), doRandom=True, canonical=False)


# =====================================================================================
# 2. Data (held in one global object so DataLoader workers can see it after fork)
# =====================================================================================
class Data:
    pass


D = Data()


def flatten_list_column(column):
    column = column.combine_chunks()
    offsets = column.offsets.to_numpy().astype(np.int64)
    offsets = offsets - offsets[0]
    values = column.flatten().to_numpy(zero_copy_only=False)
    return offsets, values


def load_data():
    path = CFG.DATA_DIR / "train.parquet"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Check ~/CASMI26/data/raw/ (unzip the competition archive there).")
    available = pq.ParquetFile(path).schema_arrow.names
    log("columns:", available)

    wanted = ["normalized_smiles", "inchikey14", "adduct", "ionization_mode", "instrument_type",
              "precursor_mz", "precursor_error_ppm", "collision_energy_ev"]
    scalar_columns = [c for c in wanted if c in available]
    start = time.time()
    table = pq.read_table(path, columns=scalar_columns + ["ms2_mzs", "ms2_normalized_intensities"])
    spectra = table.select(scalar_columns).to_pandas()
    D.peak_offsets, peak_mz = flatten_list_column(table["ms2_mzs"])
    offsets_check, peak_intensity = flatten_list_column(table["ms2_normalized_intensities"])
    assert (D.peak_offsets == offsets_check).all(), "m/z and intensity lists are not aligned"
    D.peak_mz = peak_mz.astype(np.float64)
    D.peak_intensity = peak_intensity.astype(np.float32)
    del table, peak_mz, peak_intensity
    log(f"read {len(spectra):,} spectra in {time.time() - start:.0f}s")

    if "inchikey14" not in spectra:
        spectra["inchikey14"] = spectra["normalized_smiles"]
    for column, default in [("adduct", "[M+H]+"), ("ionization_mode", "positive"), ("instrument_type", ""),
                            ("collision_energy_ev", np.nan), ("precursor_error_ppm", 0.0)]:
        if column not in spectra:
            spectra[column] = default

    ppm_error = pd.to_numeric(spectra["precursor_error_ppm"], errors="coerce").abs()
    keep = np.array((ppm_error <= CFG.MAX_PPM_ERROR) | ppm_error.isna(), dtype=bool)
    keep &= np.array(spectra["precursor_mz"].notna(), dtype=bool)
    log(f"spectra kept after the ppm filter: {keep.sum():,}")

    # one row per molecule
    first = spectra.loc[keep, ["inchikey14", "normalized_smiles"]].drop_duplicates("inchikey14")
    if CFG.QUICK_TEST:
        first = first.sample(min(QUICK_TEST_MAX_MOLECULES, len(first)), random_state=CFG.SEED)

    D.molecules = []
    start = time.time()
    for n, (dataset_key, smiles) in enumerate(zip(first["inchikey14"], first["normalized_smiles"])):
        if n % 50000 == 0:
            log(f"  processing molecules {n:,}/{len(first):,}")
        if not isinstance(smiles, str) or "." in smiles:
            continue
        mol = mol_from_smiles(smiles)
        if mol is None:
            continue
        canonical = Chem.MolToSmiles(mol)
        tokens = tokenize_smiles(canonical)
        if tokens is None or len(tokens) + 2 > CFG.MAX_TOKENS:
            continue
        key = inchikey14(mol)
        if key is None:
            continue
        D.molecules.append(dict(dataset_key=dataset_key, smiles=canonical, key=key, formula=formula_of(mol)))
    molecule_id_of_dataset_key = {m["dataset_key"]: i for i, m in enumerate(D.molecules)}
    log(f"molecules usable: {len(D.molecules):,} of {len(first):,} ({time.time() - start:.0f}s)")

    spectrum_molecule = np.array(spectra["inchikey14"].map(molecule_id_of_dataset_key).fillna(-1), dtype=np.int64)
    spectrum_molecule[~keep] = -1
    D.rows_of_molecule = defaultdict(list)
    for row in np.where(spectrum_molecule >= 0)[0]:
        D.rows_of_molecule[int(spectrum_molecule[row])].append(int(row))
    D.is_timstof = np.array(spectra["instrument_type"].astype(str).str.lower().str.contains("tims"), dtype=bool)
    log(f"spectra attached to usable molecules: {(spectrum_molecule >= 0).sum():,}")

    # per-spectrum inputs
    D.adduct_vocab = ["<unk>"] + [a for a, _ in Counter(spectra["adduct"].astype(str).values[keep]).most_common(30)]
    adduct_id = {a: i for i, a in enumerate(D.adduct_vocab)}
    D.spectrum_adduct = np.array([adduct_id.get(a, 0) for a in spectra["adduct"].astype(str)], dtype=np.int64)
    D.spectrum_mode = np.array(spectra["ionization_mode"].astype(str).str.lower().str.startswith("neg"), dtype=np.int64)
    D.spectrum_precursor = np.array(pd.to_numeric(spectra["precursor_mz"], errors="coerce").fillna(0), dtype=np.float64)
    D.spectrum_energy = np.array(pd.to_numeric(spectra["collision_energy_ev"], errors="coerce"), dtype=np.float32)
    log("adducts:", D.adduct_vocab[:10], "...")
    del spectra


# =====================================================================================
# 3. Split
# =====================================================================================
def load_split_file(path):
    """-> dict dataset_key -> 'train' / 'val' / 'test'"""
    path = str(path)
    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            shared = pickle.load(f)
        split = {}
        for name in ["train", "val", "test"]:
            for record in shared.get(f"{name}_records", []):
                split[record["inchikey14"]] = name
        return split
    table = pd.read_csv(path)
    key_column = next((c for c in ["inchikey14", "inchikey", "key", "InChIKey14"] if c in table.columns), None)
    split_column = next((c for c in ["split", "fold", "set", "subset"] if c in table.columns), None)
    if key_column is None or split_column is None:
        sys.exit(f"ERROR: split file {path} needs an inchikey14 column and a split column; it has {list(table.columns)}")
    log(f"split file columns used: {key_column}, {split_column} | counts: {table[split_column].value_counts().to_dict()}")
    keys = table[key_column].astype(str).str[:14]
    names = table[split_column].astype(str).str.lower().replace({"validation": "val", "valid": "val"})
    return dict(zip(keys, names))


def build_tanimoto_split():
    rng = np.random.RandomState(CFG.SEED)
    candidates = [i for i in range(len(D.molecules)) if D.rows_of_molecule.get(i)]
    if CFG.TEST_ONLY_TIMSTOF:
        with_tims = [i for i in candidates if D.is_timstof[D.rows_of_molecule[i]].any()]
        log(f"molecules with timsTOF spectra: {len(with_tims):,}")
        if len(with_tims) >= CFG.N_TEST_MOLECULES + CFG.N_VAL_MOLECULES:
            candidates = with_tims
        else:
            log("not enough timsTOF molecules: picking val/test from all molecules")
    chosen = rng.choice(candidates, CFG.N_TEST_MOLECULES + CFG.N_VAL_MOLECULES, replace=False)
    test_set, val_set = set(chosen[:CFG.N_TEST_MOLECULES].tolist()), set(chosen[CFG.N_TEST_MOLECULES:].tolist())

    log("computing fingerprints ...")
    fingerprints = [morgan_fp(mol_from_smiles(m["smiles"])) for m in D.molecules]
    log("Tanimoto of every molecule to the held-out molecules ...")
    max_similarity = np.zeros(len(D.molecules))
    for i in chosen:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fingerprints[i], fingerprints))
        max_similarity = np.maximum(max_similarity, sims)

    split = {}
    for i, m in enumerate(D.molecules):
        if i in test_set:
            split[m["dataset_key"]] = "test"
        elif i in val_set:
            split[m["dataset_key"]] = "val"
        elif max_similarity[i] < CFG.TANIMOTO_CUTOFF:
            split[m["dataset_key"]] = "train"
        else:
            split[m["dataset_key"]] = "removed"
    return split


def make_split():
    own_split = CFG.RESULTS_DIR / "b1_split.csv"
    if CFG.SPLIT_FILE:
        split_of_key = load_split_file(CFG.SPLIT_FILE)
        log("loaded split from", CFG.SPLIT_FILE)
    elif own_split.exists():
        # a resumed run must use the same split as the first job
        split_of_key = load_split_file(own_split)
        log("loaded split from", own_split, "(saved by an earlier job)")
    else:
        split_of_key = build_tanimoto_split()
        pd.DataFrame({"inchikey14": list(split_of_key), "split": list(split_of_key.values())}).to_csv(own_split, index=False)
        log("saved", own_split, "(give this file to B2/B3)")

    has = lambda i: bool(D.rows_of_molecule.get(i))
    D.train_ids = [i for i, m in enumerate(D.molecules) if split_of_key.get(m["dataset_key"]) == "train" and has(i)]
    D.val_ids = [i for i, m in enumerate(D.molecules) if split_of_key.get(m["dataset_key"]) == "val" and has(i)]
    D.test_ids = [i for i, m in enumerate(D.molecules) if split_of_key.get(m["dataset_key"]) == "test" and has(i)]
    if not D.train_ids or not D.test_ids:
        sys.exit("ERROR: empty train or test set: check SPLIT_FILE (keys must be the dataset's inchikey14)")
    if not D.val_ids:
        random.Random(CFG.SEED).shuffle(D.train_ids)
        n_val = max(1, len(D.train_ids) // 50)
        D.val_ids, D.train_ids = D.train_ids[:n_val], D.train_ids[n_val:]
        log(f"no val molecules in the split: moved {n_val} train molecules to val")
    log(f"train {len(D.train_ids):,} | val {len(D.val_ids):,} | test {len(D.test_ids):,} molecules "
        f"| removed as too similar: {sum(v == 'removed' for v in split_of_key.values()):,}")
    train_keys = {D.molecules[i]["key"] for i in D.train_ids}
    log("test molecules also in train (should be 0):", sum(D.molecules[i]["key"] in train_keys for i in D.test_ids))


# =====================================================================================
# 4. Vocabulary and spectrum preprocessing
# =====================================================================================
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def build_vocab():
    counter = Counter()
    for i in D.train_ids:
        counter.update(tokenize_smiles(D.molecules[i]["smiles"]))
    rng = random.Random(CFG.SEED)
    for i in rng.sample(D.train_ids, min(50000, len(D.train_ids))):
        tokens = tokenize_smiles(random_smiles(D.molecules[i]["smiles"]))
        if tokens:
            counter.update(tokens)
    D.vocab = SPECIAL_TOKENS + sorted(counter)
    D.token_to_id = {t: i for i, t in enumerate(D.vocab)}
    log(f"vocabulary: {len(D.vocab)} tokens:", " ".join(D.vocab[4:]))
    for i in D.train_ids[:3]:
        assert decode_ids(encode_smiles(D.molecules[i]["smiles"])[1:]) == D.molecules[i]["smiles"]
    log("tokenizer round trip OK")


def encode_smiles(smiles):
    tokens = tokenize_smiles(smiles)
    if tokens is None or len(tokens) + 2 > CFG.MAX_TOKENS:
        return None
    return [BOS] + [D.token_to_id.get(t, UNK) for t in tokens] + [EOS]


def decode_ids(ids):
    out = []
    for i in ids:
        if i == EOS:
            break
        if i >= 4:
            out.append(D.vocab[i])
    return "".join(out)


def get_peaks(row):
    """MAX_PEAKS most intense peaks, intensity scaled to max 1, sorted by m/z"""
    a, b = D.peak_offsets[row], D.peak_offsets[row + 1]
    mz, intensity = D.peak_mz[a:b], D.peak_intensity[a:b]
    if len(intensity) and intensity.max() > 0:
        intensity = intensity / intensity.max()
    ok = (intensity >= CFG.MIN_REL_INTENSITY) & (mz <= D.spectrum_precursor[row] + 2.0)
    mz, intensity = mz[ok], intensity[ok]
    if len(mz) > CFG.MAX_PEAKS:
        top = np.argsort(-intensity)[:CFG.MAX_PEAKS]
        mz, intensity = mz[top], intensity[top]
    order = np.argsort(mz)
    return mz[order], intensity[order]


def spectrum_inputs(rows, formulas):
    peaks = [get_peaks(r) for r in rows]
    B, P = len(rows), max(1, max(len(p[0]) for p in peaks))
    mz = np.zeros((B, P), np.float64)
    intensity = np.zeros((B, P), np.float32)
    peak_pad = np.ones((B, P), bool)
    for k, (m, x) in enumerate(peaks):
        mz[k, :len(m)], intensity[k, :len(m)], peak_pad[k, :len(m)] = m, x, False
    rows = np.asarray(rows)
    energy = D.spectrum_energy[rows]
    return dict(
        mz=torch.from_numpy(mz), intensity=torch.from_numpy(intensity), peak_pad=torch.from_numpy(peak_pad),
        precursor=torch.from_numpy(D.spectrum_precursor[rows].copy()),
        adduct=torch.from_numpy(D.spectrum_adduct[rows].copy()), mode=torch.from_numpy(D.spectrum_mode[rows].copy()),
        energy=torch.from_numpy(np.nan_to_num(energy / 100.0, nan=0.0).astype(np.float32)),
        energy_missing=torch.from_numpy(np.isnan(energy).astype(np.float32)),
        formula=torch.from_numpy(np.log1p(np.stack([formula_counts(f) for f in formulas]))),
    )


def to_device(batch):
    return {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}


# =====================================================================================
# 5. Model
# =====================================================================================
class Fourier(nn.Module):
    """x -> [sin(2πx/λ), cos(2πx/λ)] for wavelengths λ from 0.01 to 1000 Da (float64: m/z needs the decimals)"""
    def __init__(self, n_freqs):
        super().__init__()
        wavelengths = np.geomspace(1000.0, 0.01, n_freqs)
        self.register_buffer("freqs", torch.tensor(2 * np.pi / wavelengths, dtype=torch.float64))

    def forward(self, x):
        angles = x.double().unsqueeze(-1) * self.freqs
        return torch.cat([angles.sin(), angles.cos()], dim=-1).float()


class SpectrumToSmiles(nn.Module):
    def __init__(self, vocab_size, n_adducts):
        super().__init__()
        d, nf = CFG.D_MODEL, CFG.FOURIER_FREQS
        self.fourier = Fourier(nf)
        self.peak_mlp = nn.Sequential(nn.Linear(4 * nf + 2, d), nn.GELU(), nn.Linear(d, d))
        self.precursor_mlp = nn.Sequential(nn.Linear(2 * nf + 2, d), nn.GELU(), nn.Linear(d, d))
        self.adduct_embedding = nn.Embedding(n_adducts, d)
        self.mode_embedding = nn.Embedding(2, d)
        self.formula_mlp = nn.Sequential(nn.Linear(len(ELEMENTS) + 1, d), nn.GELU(), nn.Linear(d, d))
        self.token_type = nn.Embedding(3, d)          # 0 peak, 1 precursor, 2 formula

        enc_layer = nn.TransformerEncoderLayer(d, CFG.N_HEADS, CFG.FEEDFORWARD, CFG.DROPOUT, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, CFG.ENCODER_LAYERS, enable_nested_tensor=False)
        self.token_embedding = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.position_embedding = nn.Embedding(CFG.MAX_TOKENS, d)
        dec_layer = nn.TransformerDecoderLayer(d, CFG.N_HEADS, CFG.FEEDFORWARD, CFG.DROPOUT, batch_first=True, norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec_layer, CFG.DECODER_LAYERS)
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab_size)

    def encode(self, b):
        neutral_loss = b["precursor"][:, None] - b["mz"]
        peak_features = torch.cat([self.fourier(b["mz"]), self.fourier(neutral_loss),
                                   b["intensity"][..., None], b["intensity"].sqrt()[..., None]], dim=-1)
        peaks = self.peak_mlp(peak_features) + self.token_type.weight[0]
        precursor_features = torch.cat([self.fourier(b["precursor"]), b["energy"][:, None], b["energy_missing"][:, None]], dim=-1)
        precursor = (self.precursor_mlp(precursor_features) + self.adduct_embedding(b["adduct"])
                     + self.mode_embedding(b["mode"]) + self.token_type.weight[1])
        tokens, pad = [precursor[:, None], peaks], [torch.zeros_like(b["peak_pad"][:, :1]), b["peak_pad"]]
        if CFG.USE_FORMULA:
            formula = self.formula_mlp(b["formula"]) + self.token_type.weight[2]
            tokens.insert(1, formula[:, None])
            pad.insert(1, torch.zeros_like(b["peak_pad"][:, :1]))
        x, pad = torch.cat(tokens, dim=1), torch.cat(pad, dim=1)
        return self.encoder(x, src_key_padding_mask=pad), pad

    def decode(self, tgt_in, memory, memory_pad):
        L = tgt_in.shape[1]
        positions = torch.arange(L, device=tgt_in.device)
        x = self.token_embedding(tgt_in) + self.position_embedding(positions)[None]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        h = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=(tgt_in == PAD), memory_key_padding_mask=memory_pad)
        return self.out(self.out_norm(h))

    def forward(self, batch, tgt_in):
        memory, memory_pad = self.encode(batch)
        return self.decode(tgt_in, memory, memory_pad)


def new_model():
    return SpectrumToSmiles(len(D.vocab), len(D.adduct_vocab)).to(DEVICE)


# =====================================================================================
# 6. Training data
# =====================================================================================
class MoleculeDataset(torch.utils.data.Dataset):
    """one example = one random spectrum of a training molecule + its (randomized) SMILES"""
    def __init__(self, molecule_ids, augment):
        self.molecule_ids, self.augment = molecule_ids, augment

    def __len__(self):
        return len(self.molecule_ids)

    def __getitem__(self, index):
        mid = self.molecule_ids[index]
        row = random.choice(D.rows_of_molecule[mid])
        smiles = D.molecules[mid]["smiles"]
        target = encode_smiles(random_smiles(smiles)) if (self.augment and CFG.RANDOM_SMILES) else None
        if target is None:
            target = encode_smiles(smiles)
        return row, D.molecules[mid]["formula"], target


def collate(items):
    rows, formulas, targets = zip(*items)
    batch = spectrum_inputs(list(rows), list(formulas))
    L = max(len(t) for t in targets)
    tgt = torch.full((len(targets), L), PAD, dtype=torch.long)
    for k, t in enumerate(targets):
        tgt[k, :len(t)] = torch.tensor(t)
    return batch, tgt


def worker_init(worker_id):
    random.seed(CFG.SEED + 1000 * worker_id + int(time.time()))


def make_loader(ids, augment, shuffle):
    return torch.utils.data.DataLoader(
        MoleculeDataset(ids, augment), batch_size=CFG.BATCH_SIZE, shuffle=shuffle, collate_fn=collate,
        num_workers=CFG.NUM_WORKERS, worker_init_fn=worker_init, pin_memory=DEVICE.type == "cuda")


def sequence_loss(model, batch, tgt):
    logits = model(to_device(batch), tgt[:, :-1].to(DEVICE))
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1).to(DEVICE), ignore_index=PAD)


# =====================================================================================
# 7. Sampling, ranking, metrics (same rules as B2/B3)
# =====================================================================================
def mces_distance(pair):
    from myopic_mces import MCES
    smiles_a, smiles_b = pair
    if smiles_b is None:
        return float(CFG.MCES_THRESHOLD)
    try:
        return float(MCES(smiles_a, smiles_b, threshold=CFG.MCES_THRESHOLD, solver_options=dict(msg=0))[1])
    except Exception:
        return float(CFG.MCES_THRESHOLD)


def check_mces_works():
    """If the MCES solver is broken every MCES silently becomes 15; fail loudly instead."""
    d = mces_distance(("CCO", "CCN"))
    if d != 2.0:
        sys.exit(f"ERROR: MCES('CCO','CCN') = {d}, expected 2. Is myopic-mces / pulp (with its CBC solver) installed?")
    log("MCES check OK")


def rank_candidates(samples, true_formula):
    """invalid out -> wrong formula out -> merge by InChIKey14 -> sort by count -> top MAX_CANDIDATES"""
    counts, smiles_of_key, first_seen = Counter(), {}, {}
    n_parsed = n_good = 0
    for smiles in samples:
        mol = mol_from_smiles(smiles)
        if mol is None:
            continue
        n_parsed += 1
        if CFG.FORMULA_FILTER and formula_of(mol) != true_formula:
            continue
        key = inchikey14(mol)
        if key is None:
            continue
        n_good += 1
        counts[key] += 1
        if key not in smiles_of_key:
            smiles_of_key[key], first_seen[key] = Chem.MolToSmiles(mol), len(first_seen)
    ranked_keys = sorted(counts, key=lambda k: (-counts[k], first_seen[k]))[:CFG.MAX_CANDIDATES]
    n = max(1, len(samples))
    return [smiles_of_key[k] for k in ranked_keys], n_good / n, n_parsed / n


def score_one(true_smiles, ranked_smiles):
    """all metrics except MCES (MCES is computed in parallel afterwards)"""
    true_mol = mol_from_smiles(true_smiles)
    true_key, true_fp = inchikey14(true_mol), morgan_fp(true_mol)
    keys = [inchikey14(mol_from_smiles(s)) for s in ranked_smiles]
    rank = next((r for r, k in enumerate(keys, 1) if k == true_key), None)
    top10_fps = [morgan_fp(mol_from_smiles(s)) for s in ranked_smiles[:10]]
    return dict(
        top1=float(rank == 1),
        tanimoto1=DataStructs.TanimotoSimilarity(true_fp, top10_fps[0]) if top10_fps else 0.0,
        top10=float(rank is not None and rank <= 10),
        max_tanimoto10=max(DataStructs.BulkTanimotoSimilarity(true_fp, top10_fps)) if top10_fps else 0.0,
        mrr25=1.0 / rank if rank is not None and rank <= 25 else 0.0,
    )


def query_rows(mid):
    """timsTOF spectra first, at most MAX_TEST_SPECTRA"""
    rows = sorted(D.rows_of_molecule[mid], key=lambda r: not D.is_timstof[r])
    return rows[:CFG.MAX_TEST_SPECTRA]


@torch.no_grad()
def sample_smiles(model, rows, formulas, temperature):
    model.eval()
    out = []
    for start in range(0, len(rows), CFG.SAMPLE_BATCH):
        r, f = rows[start:start + CFG.SAMPLE_BATCH], formulas[start:start + CFG.SAMPLE_BATCH]
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            memory, memory_pad = model.encode(to_device(spectrum_inputs(r, f)))
            B = len(r)
            seq = torch.full((B, 1), BOS, dtype=torch.long, device=DEVICE)
            finished = torch.zeros(B, dtype=torch.bool, device=DEVICE)
            for _ in range(CFG.MAX_TOKENS - 1):
                logits = model.decode(seq, memory, memory_pad)[:, -1].float()
                logits[:, [PAD, BOS]] = -1e9
                if temperature <= 0:
                    nxt = logits.argmax(-1)
                else:
                    nxt = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).squeeze(1)
                nxt = torch.where(finished, torch.full_like(nxt, PAD), nxt)
                seq = torch.cat([seq, nxt[:, None]], dim=1)
                finished |= nxt == EOS
                if finished.all():
                    break
        out += [decode_ids(s[1:]) for s in seq.tolist()]
    return out


def generate_for_molecules(model, molecule_ids, n_samples, temperature):
    rows, formulas, owner = [], [], []
    for mid in molecule_ids:
        q = query_rows(mid)
        for j in range(n_samples):
            rows.append(q[j % len(q)])
            formulas.append(D.molecules[mid]["formula"])
            owner.append(mid)
    smiles = sample_smiles(model, rows, formulas, temperature)
    samples = defaultdict(list)
    for mid, s in zip(owner, smiles):
        samples[mid].append(s)
    return samples


def evaluate(model, molecule_ids, n_samples, temperature, with_mces=True, log_every=50):
    per_molecule, candidates = [], {}
    chunk = max(1, CFG.SAMPLE_BATCH // n_samples)
    start = time.time()
    for s in range(0, len(molecule_ids), chunk):
        ids = molecule_ids[s:s + chunk]
        samples = generate_for_molecules(model, ids, n_samples, temperature)
        for mid in ids:
            m = D.molecules[mid]
            ranked, validity, parsed = rank_candidates(samples[mid], m["formula"])
            scores = score_one(m["smiles"], ranked)
            scores.update(validity=validity, valid_smiles=parsed, n_candidates=len(ranked), inchikey14=m["dataset_key"][:14],
                          rdkit_inchikey14=m["key"])
            per_molecule.append(scores)
            candidates[m["key"]] = dict(true_smiles=m["smiles"], ranked=ranked)
        done = min(s + chunk, len(molecule_ids))
        if log_every and (done // chunk) % max(1, log_every // chunk) == 0:
            log(f"  generated {done}/{len(molecule_ids)} molecules ({(time.time() - start) / 60:.1f} min)")
    table = pd.DataFrame(per_molecule)
    if with_mces:
        log(f"computing MCES@1 with {CFG.MCES_PROCESSES} processes ...")
        pairs = [(candidates[k]["true_smiles"], candidates[k]["ranked"][0] if candidates[k]["ranked"] else None)
                 for k in table["rdkit_inchikey14"]]
        with Pool(CFG.MCES_PROCESSES) as pool:
            table["mces1"] = pool.map(mces_distance, pairs, chunksize=4)
    return table, candidates


# =====================================================================================
# 8. Overfit sanity check
# =====================================================================================
def overfit_check():
    set_seed(CFG.SEED)
    ids = D.train_ids[:CFG.OVERFIT_MOLECULES]
    model = new_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    items = [(D.rows_of_molecule[i][0], D.molecules[i]["formula"], encode_smiles(D.molecules[i]["smiles"])) for i in ids]
    batch, tgt = collate(items)
    model.train()
    for step in range(CFG.OVERFIT_STEPS):
        loss = sequence_loss(model, batch, tgt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            log(f"  overfit step {step + 1}: loss {loss.item():.4f}")
    decoded = sample_smiles(model, [it[0] for it in items], [it[1] for it in items], temperature=0)
    hits = sum(bool(mol_from_smiles(s)) and inchikey14(mol_from_smiles(s)) == D.molecules[i]["key"] for s, i in zip(decoded, ids))
    log(f"overfit check: memorised {hits}/{len(ids)} molecules (expect most of them)")
    if hits < len(ids) // 2:
        log("WARNING: the model cannot memorise a few molecules; something is broken. Stop and check before the full run.")


# =====================================================================================
# 9. Training (resumes from models/b1/b1_last.pt)
# =====================================================================================
def train(model):
    rng = random.Random(CFG.SEED)
    val_loss_ids = [rng.choice(D.val_ids) for _ in range(min(CFG.VAL_LOSS_EXAMPLES, 50 * len(D.val_ids)))]
    val_items = [(rng.choice(D.rows_of_molecule[i]), D.molecules[i]["formula"], encode_smiles(D.molecules[i]["smiles"]))
                 for i in val_loss_ids]

    @torch.no_grad()
    def validation_loss():
        model.eval()
        total, n = 0.0, 0
        for s in range(0, len(val_items), CFG.BATCH_SIZE):
            batch, tgt = collate(val_items[s:s + CFG.BATCH_SIZE])
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                loss = sequence_loss(model, batch, tgt)
            total += loss.item() * len(tgt)
            n += len(tgt)
        return total / n

    steps_per_epoch = math.ceil(len(D.train_ids) / CFG.BATCH_SIZE)
    total_steps = steps_per_epoch * CFG.EPOCHS
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=0.01)

    def lr_at(step):
        if step < CFG.WARMUP_STEPS:
            return CFG.LR * (step + 1) / CFG.WARMUP_STEPS
        progress = min(1.0, (step - CFG.WARMUP_STEPS) / max(1, total_steps - CFG.WARMUP_STEPS))
        return CFG.LR * 0.5 * (1 + math.cos(math.pi * progress))

    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    last_path, best_path = CFG.MODELS_DIR / "b1_last.pt", CFG.MODELS_DIR / "b1_best.pt"
    start_epoch, step, best_val, history = 0, 0, float("inf"), []
    if last_path.exists():
        ck = torch.load(last_path, map_location=DEVICE, weights_only=False)
        if ck["vocab"] != D.vocab:
            sys.exit("ERROR: vocabulary differs from the checkpoint (different data or split). "
                     "Use the same split, or delete models/b1/ to start over.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best_val, history = ck["epoch"] + 1, ck["step"], ck["best_val"], ck["history"]
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        log(f"resumed from {last_path}: continuing at epoch {start_epoch + 1}")
    if start_epoch >= CFG.EPOCHS:
        log("all epochs already done")
        return True

    log(f"{len(D.train_ids):,} training molecules, {steps_per_epoch:,} steps per epoch, epochs {start_epoch + 1}-{CFG.EPOCHS}, "
        f"time cap {CFG.MAX_TRAIN_HOURS} h for this job")
    job_start = time.time()
    finished = False
    for epoch in range(start_epoch, CFG.EPOCHS):
        model.train()
        epoch_start, running, out_of_time = time.time(), [], False
        for k, (batch, tgt) in enumerate(make_loader(D.train_ids, augment=True, shuffle=True)):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                loss = sequence_loss(model, batch, tgt)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running.append(loss.item())
            step += 1
            if (k + 1) % 500 == 0:
                log(f"  epoch {epoch + 1} step {k + 1}/{steps_per_epoch} loss {np.mean(running[-500:]):.4f}")
            if (time.time() - job_start) / 3600 > CFG.MAX_TRAIN_HOURS:
                out_of_time = True
                break

        if out_of_time:
            # unfinished epoch: do not save it as done; the next job repeats this epoch from b1_last.pt
            log(f"MAX_TRAIN_HOURS reached inside epoch {epoch + 1}: this partial epoch is discarded. "
                "Resubmit the job to continue from the last finished epoch.")
            break

        val_loss = validation_loss()
        record = dict(epoch=epoch + 1, train_loss=float(np.mean(running)), val_loss=val_loss,
                      minutes=(time.time() - epoch_start) / 60)
        if (epoch + 1) % CFG.QUICK_GEN_CHECK_EVERY == 0 or epoch + 1 == CFG.EPOCHS:
            table, _ = evaluate(model, D.val_ids[:20], n_samples=20, temperature=CFG.TEMPERATURE, with_mces=False, log_every=0)
            record.update(val_top1=float(table["top1"].mean()), val_validity=float(table["validity"].mean()),
                          val_valid_smiles=float(table["valid_smiles"].mean()))
        history.append(record)
        log({k: round(v, 4) if isinstance(v, float) else v for k, v in record.items()})

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "vocab": D.vocab, "adducts": D.adduct_vocab, "epoch": epoch}, best_path)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "vocab": D.vocab, "epoch": epoch, "step": step, "best_val": best_val, "history": history,
                    "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()},
                   last_path)
        pd.DataFrame(history).to_csv(CFG.RESULTS_DIR / "b1_history.csv", index=False)
        if epoch + 1 == CFG.EPOCHS:
            finished = True
    return finished


# =====================================================================================
# 10. Test evaluation
# =====================================================================================
def test_evaluation(model, history):
    eval_ids = D.test_ids if CFG.N_TEST_EVAL is None else D.test_ids[:CFG.N_TEST_EVAL]
    if CFG.TEST_KEYS:
        text = open(CFG.TEST_KEYS).read()
        wanted = set(re.findall(r"[A-Z]{14}", text))
        eval_ids = [i for i in D.test_ids if D.molecules[i]["dataset_key"][:14] in wanted or D.molecules[i]["key"] in wanted]
        log(f"--test-keys: {len(wanted)} keys in file, {len(eval_ids)} of them are test molecules here")
        if not eval_ids:
            sys.exit("ERROR: none of the --test-keys are test molecules in this split")
    set_seed(CFG.SEED)
    start = time.time()
    log(f"evaluating on {len(eval_ids)} test molecules, {CFG.N_SAMPLES} samples each (true formula)")
    per_molecule, candidates = evaluate(model, eval_ids, CFG.N_SAMPLES, CFG.TEMPERATURE)
    metric_names = ["top1", "top10", "mrr25", "tanimoto1", "max_tanimoto10", "mces1", "validity"]
    summary = per_molecule[metric_names].mean()
    log(f"B1 on {len(eval_ids)} test molecules ({(time.time() - start) / 60:.1f} min)\n" + summary.round(4).to_string())
    log("valid SMILES rate (before the formula filter):", round(per_molecule["valid_smiles"].mean(), 4))
    log("mean number of candidates:", round(per_molecule["n_candidates"].mean(), 2))

    results = {
        "model": "B1 spectrum -> SMILES transformer (MassSpecGym-style)",
        "seed": CFG.SEED,
        "quick_test": CFG.QUICK_TEST,
        "split": str(CFG.SPLIT_FILE) if CFG.SPLIT_FILE else f"results/b1/b1_split.csv (Tanimoto-disjoint at {CFG.TANIMOTO_CUTOFF})",
        "n_train_molecules": len(D.train_ids),
        "n_val_molecules": len(D.val_ids),
        "n_test_molecules_evaluated": len(eval_ids),
        "formula": "true formula given; samples with another formula dropped" if CFG.FORMULA_FILTER else "true formula, no filter",
        "n_samples_per_molecule": CFG.N_SAMPLES,
        "max_candidates": CFG.MAX_CANDIDATES,
        "temperature": CFG.TEMPERATURE,
        "metrics": {k: float(v) for k, v in summary.items()},
        "metrics_std_error": {k: float(per_molecule[k].std(ddof=1) / np.sqrt(len(per_molecule))) for k in metric_names},
        "valid_smiles_rate": float(per_molecule["valid_smiles"].mean()),
        "history": history,
        "model_config": {k: getattr(CFG, k) for k in ["D_MODEL", "N_HEADS", "ENCODER_LAYERS", "DECODER_LAYERS", "FEEDFORWARD",
                                                     "DROPOUT", "USE_FORMULA", "RANDOM_SMILES", "BATCH_SIZE", "LR", "EPOCHS"]},
    }
    with open(CFG.RESULTS_DIR / "b1_smiles_transformer_results.json", "w") as f:
        json.dump(results, f, indent=2)
    per_molecule.to_csv(CFG.RESULTS_DIR / "b1_per_molecule.csv", index=False)
    compact = per_molecule.rename(columns={"top1": "hit1", "top10": "hit10"})[["inchikey14", "hit1", "hit10", "tanimoto1", "mces1"]]
    compact.to_csv(CFG.RESULTS_DIR / "b1_per_molecule_compact.csv", index=False)
    with open(CFG.RESULTS_DIR / "b1_candidates.pkl", "wb") as f:
        pickle.dump(candidates, f)
    log("saved results in", CFG.RESULTS_DIR)
    for key in list(candidates)[:3]:
        c = candidates[key]
        log("true:", c["true_smiles"], "| top-3:", c["ranked"][:3])


# =====================================================================================
# 11. Score the trained model on another team's test molecules (no retraining)
# =====================================================================================
def read_eval_keys(path):
    """csv with a split column -> its test rows; otherwise every InChIKey14-looking string in the file"""
    try:
        table = pd.read_csv(path)
        split_column = next((c for c in ["split", "fold", "set", "subset"] if c in table.columns), None)
        key_column = next((c for c in ["inchikey14", "inchikey", "key", "InChIKey14"] if c in table.columns), None)
        if split_column and key_column:
            names = table[split_column].astype(str).str.lower()
            log(f"{path.name}: using rows with {split_column} == test ({(names == 'test').sum()} of {len(table)})")
            return list(dict.fromkeys(table.loc[names == "test", key_column].astype(str).str[:14]))
    except Exception:
        pass
    return list(dict.fromkeys(re.findall(r"[A-Z]{14}", open(path).read())))


def external_evaluation(model):
    out_dir = CFG.RESULTS_DIR / CFG.EVAL_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = read_eval_keys(CFG.EVAL_KEYS)
    by_key = {}
    for i, m in enumerate(D.molecules):
        if D.rows_of_molecule.get(i):
            by_key.setdefault(m["dataset_key"][:14], i)
            by_key.setdefault(m["key"], i)
    train_set = set(D.train_ids)
    found = [(k, by_key.get(k)) for k in wanted]
    missing = [k for k, i in found if i is None]
    in_train = [k for k, i in found if i is not None and i in train_set]
    eval_pairs = [(k, i) for k, i in found if i is not None and i not in train_set]
    log(f"eval keys: {len(wanted)} | not found in train.parquet: {len(missing)} | B1 trained on them (excluded): {len(in_train)} "
        f"| scored: {len(eval_pairs)}")
    if not eval_pairs:
        sys.exit("ERROR: nothing left to score")

    # how similar is each scored molecule to B1's training set? (B1's training was not Tanimoto-disjoint from these)
    log("max Tanimoto of each scored molecule to B1's training molecules ...")
    train_fps = [morgan_fp(mol_from_smiles(D.molecules[i]["smiles"])) for i in D.train_ids]
    max_sim = {k: max(DataStructs.BulkTanimotoSimilarity(morgan_fp(mol_from_smiles(D.molecules[i]["smiles"])), train_fps))
               for k, i in eval_pairs}

    set_seed(CFG.SEED)
    table, candidates = evaluate(model, [i for _, i in eval_pairs], CFG.N_SAMPLES, CFG.TEMPERATURE)
    table["inchikey14"] = [k for k, _ in eval_pairs]          # report with the key the other team used
    table["max_sim_to_b1_train"] = [max_sim[k] for k, _ in eval_pairs]
    table["in_b1_train"] = 0

    metric_names = ["top1", "top10", "mrr25", "tanimoto1", "max_tanimoto10", "mces1", "validity"]
    disjoint = table[table["max_sim_to_b1_train"] < CFG.TANIMOTO_CUTOFF]
    summary = {"all_scored": table[metric_names].mean().to_dict(), "tanimoto_disjoint_subset": disjoint[metric_names].mean().to_dict()}
    log(f"all scored ({len(table)} molecules):\n" + table[metric_names].mean().round(4).to_string())
    log(f"Tanimoto-disjoint from B1 train, < {CFG.TANIMOTO_CUTOFF} ({len(disjoint)} molecules):\n"
        + disjoint[metric_names].mean().round(4).to_string())

    results = {
        "model": "B1 spectrum -> SMILES transformer, trained on B1's own split, scored on external test keys",
        "eval_keys_file": str(CFG.EVAL_KEYS),
        "n_keys": len(wanted), "n_not_found": len(missing), "n_excluded_in_b1_train": len(in_train),
        "n_scored": len(table), "n_scored_tanimoto_disjoint": len(disjoint),
        "formula": "true formula given; samples with another formula dropped",
        "n_samples_per_molecule": CFG.N_SAMPLES, "max_candidates": CFG.MAX_CANDIDATES, "temperature": CFG.TEMPERATURE,
        "metrics": {k: {m: float(v) for m, v in d.items()} for k, d in summary.items()},
        "excluded_in_b1_train": in_train, "not_found": missing,
    }
    with open(out_dir / "b1_results.json", "w") as f:
        json.dump(results, f, indent=2)
    table.to_csv(out_dir / "b1_per_molecule.csv", index=False)
    compact = table.rename(columns={"top1": "hit1", "top10": "hit10"})[
        ["inchikey14", "hit1", "hit10", "tanimoto1", "mces1", "max_sim_to_b1_train", "in_b1_train"]]
    excluded = pd.DataFrame({"inchikey14": in_train, "in_b1_train": 1})
    pd.concat([compact, excluded], ignore_index=True).to_csv(out_dir / "b1_per_molecule_compact.csv", index=False)
    with open(out_dir / "b1_candidates.pkl", "wb") as f:
        pickle.dump(candidates, f)
    log("saved", out_dir)


# =====================================================================================
# main
# =====================================================================================
def main():
    parser = argparse.ArgumentParser(description="B1 spectrum -> SMILES transformer")
    parser.add_argument("--quick-test", action="store_true", help="tiny run to check the pipeline (separate output folders)")
    parser.add_argument("--eval-only", action="store_true", help="skip training; evaluate models/b1/b1_best.pt")
    parser.add_argument("--split-file", default=None, help="team split (.csv or .pkl)")
    parser.add_argument("--max-train-hours", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="default 30; set it on the FIRST job and keep it (it shapes the LR schedule)")
    parser.add_argument("--n-test-eval", type=int, default=None, help="evaluate only the first N test molecules")
    parser.add_argument("--data-dir", default=None, help="folder with train.parquet (default ~/CASMI26/data/raw)")
    parser.add_argument("--run-name", default=None, help="writes to results/b1_<name>, models/b1_<name> (use a new name for a new split)")
    parser.add_argument("--test-keys", default=None, help="optional .csv/.txt of inchikey14: evaluate only these test molecules")
    parser.add_argument("--eval-keys", default=None,
                        help="with --eval-only: score the EXISTING model on these molecules (e.g. B3's split csv -> its test rows), "
                             "skipping molecules B1 trained on; results go to results/b1/<eval-name>/")
    parser.add_argument("--eval-name", default="b3_test", help="output subfolder for --eval-keys")
    args = parser.parse_args()

    if args.quick_test:
        apply_quick_test()
    if args.split_file:
        CFG.SPLIT_FILE = Path(args.split_file).expanduser()
        if not CFG.SPLIT_FILE.exists():
            sys.exit(f"ERROR: split file {CFG.SPLIT_FILE} not found")
    if args.max_train_hours is not None:
        CFG.MAX_TRAIN_HOURS = args.max_train_hours
    if args.epochs is not None:
        CFG.EPOCHS = args.epochs
    if args.n_test_eval is not None:
        CFG.N_TEST_EVAL = args.n_test_eval
    if args.data_dir:
        CFG.DATA_DIR = Path(args.data_dir).expanduser()
    if args.run_name:
        CFG.RESULTS_DIR = PROJECT_DIR / "results" / f"b1_{args.run_name}"
        CFG.MODELS_DIR = PROJECT_DIR / "models" / f"b1_{args.run_name}"
    if args.eval_keys:
        if not args.eval_only:
            sys.exit("ERROR: --eval-keys only works together with --eval-only")
        CFG.EVAL_KEYS = Path(args.eval_keys).expanduser()
        if not CFG.EVAL_KEYS.exists():
            sys.exit(f"ERROR: {CFG.EVAL_KEYS} not found")
        CFG.EVAL_NAME = args.eval_name
    if args.test_keys:
        CFG.TEST_KEYS = Path(args.test_keys).expanduser()
        if not CFG.TEST_KEYS.exists():
            sys.exit(f"ERROR: test key file {CFG.TEST_KEYS} not found")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    CFG.NUM_WORKERS = max(0, min(CFG.NUM_WORKERS, cpus - 2))
    CFG.MCES_PROCESSES = max(1, min(CFG.MCES_PROCESSES, cpus))
    CFG.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CFG.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    log("device:", DEVICE, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "none")
    if DEVICE.type != "cuda" and not CFG.QUICK_TEST:
        sys.exit("ERROR: no GPU visible. Run inside a Slurm GPU job (sbatch/srun with --gres), not on the login node.")
    log(f"quick test: {CFG.QUICK_TEST} | results: {CFG.RESULTS_DIR} | models: {CFG.MODELS_DIR} | workers: {CFG.NUM_WORKERS}")
    set_seed(CFG.SEED)
    check_mces_works()

    load_data()
    make_split()
    build_vocab()
    model = new_model()
    log(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    if not args.eval_only:
        if not (CFG.MODELS_DIR / "b1_last.pt").exists():
            overfit_check()                     # only on the first job, not on resumed ones
        finished = train(model)
        if not finished:
            log("training not finished in this job: resubmit the same command to continue. Skipping test evaluation.")
            return
        hours_used = (time.time() - JOB_START) / 3600
        if hours_used > 1.5 and not CFG.QUICK_TEST:
            log(f"training finished, but this job has used {hours_used:.1f} h, so test evaluation may not fit in the walltime. "
                "Submit again with --eval-only.")
            return

    best_path = CFG.MODELS_DIR / "b1_best.pt"
    if not best_path.exists():
        sys.exit(f"ERROR: {best_path} not found: train first")
    best = torch.load(best_path, map_location=DEVICE, weights_only=False)
    if best["vocab"] != D.vocab:
        sys.exit("ERROR: vocabulary of b1_best.pt differs from this split")
    model.load_state_dict(best["model"])
    log(f"loaded best checkpoint (epoch {best['epoch'] + 1})")
    history = []
    if (CFG.MODELS_DIR / "b1_last.pt").exists():
        history = torch.load(CFG.MODELS_DIR / "b1_last.pt", map_location="cpu", weights_only=False)["history"]
    if CFG.EVAL_KEYS:
        external_evaluation(model)
    else:
        test_evaluation(model, history)
    log("done")


if __name__ == "__main__":
    main()
