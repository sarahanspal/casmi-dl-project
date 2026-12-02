#!/usr/bin/env python3
"""
CASMI 2026 — MVP × DiffMS Hybrid Prototype
Converted from the uploaded Jupyter notebook.
Markdown cells are retained as comments; code cells are preserved.
"""

# %% [markdown] Cell 1
# # CASMI 2026 — MVP × DiffMS Hybrid Prototype
#
# **Four-view multiview contrastive learning + conditional discrete molecular graph diffusion**
#
# This notebook is an experimental hybrid inspired by two papers:
#
# 1. **MVP — Learning from All Views: A Multiview Contrastive Framework for Metabolite Annotation.** Four encoders represent molecular graphs, molecular fingerprints, individual spectra, and consensus spectra. The model aligns all six view pairs with symmetric contrastive losses.
# 2. **DiffMS — Diffusion Generation of Molecules Conditioned on Mass Spectra.** A discrete graph denoiser reconstructs molecular bonds from corrupted graphs, conditioned on spectrum information and molecular formula.
#
# ## Proposed hybrid
#
# - Four MVP views: graph, Morgan fingerprint, individual MS/MS spectrum, and consensus spectrum.
# - Six pairwise symmetric contrastive losses align all four views in a shared embedding space.
# - An auxiliary formula head predicts the molecular formula from the individual + consensus spectral embeddings. This is needed because **CASMI's test file does not provide `molecular_formula`**, while DiffMS assumes a known formula.
# - A DiffMS/DiGress-inspired conditional graph diffusion decoder learns to denoise molecular bond matrices, conditioned on the spectral embeddings and formula.
# - Candidate retrieval is evaluated with mass filtering and the aligned embeddings. An optional diffusion denoising reranker can be run on a smaller validation subset.
#
# ## Important scope / honesty
#
# This is a **research prototype of the combined idea**, not a faithful reimplementation of the full MVP or DiffMS codebases. The graph diffusion component below uses a compact masked categorical edge-denoising process inspired by discrete graph diffusion; it is not the complete DiGress transition model used by DiffMS. It is designed to run in a Kaggle T4 environment and provide an initial experiment.
#
# The test file has no molecular formula. We train a formula head, but formula prediction is a hard problem of its own. We report formula accuracy and keep the formula-conditioned decoder experiment separate from claims of a finished de-novo CASMI system.
#
# ## References
#
# - MVP: https://doi.org/10.1021/acs.analchem.5c05675
# - DiffMS: https://proceedings.mlr.press/v267/bohde25a.html
# - DiGress: https://arxiv.org/abs/2209.14734
#
# **Suggested first run:** all row groups, up to two spectra per molecule, 6 MVP epochs, 4 diffusion epochs. Increase epochs only after the first complete run works.

# %% [markdown] Cell 2
# ## 1. Imports, setup and configuration

# %% Code cell 3
import os, re, glob, gc, math, time, random, warnings, json
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
except Exception:
    import subprocess, sys
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = [w for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)
              if py_tag in os.path.basename(w)]
    if not wheels:
        raise ImportError('Attach the offline RDKit wheel dataset, or use an environment with RDKit installed.')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', wheels[0]])
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

warnings.filterwarnings('ignore')

SEED = 2026
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE)
if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))

# Data selection. We need >1 spectrum per molecule to make the consensus view meaningful.
MAX_SPECTRA_PER_MOL = 2
MAX_MOLECULES = None          # set e.g. 60000 for a quicker smoke experiment; None = all valid molecules
MAX_PEAKS = 128
MAX_MZ = 1500.0
CONSENSUS_BIN_DA = 0.02
MAX_NODES = 64                # larger structures stay in MVP encoders; only the diffusion decoder skips them
FP_BITS = 2048                # Morgan radius-2 fingerprint
FP_RADIUS = 2

VALIDATION_FRACTION = 0.10
BATCH_SIZE_MVP = 64
MVP_EPOCHS = 20
MVP_LR = 7e-5
CONTRASTIVE_TEMPERATURE = 0.05
FORMULA_LOSS_WEIGHT = 0.15

BATCH_SIZE_DIFF = 64
DIFFUSION_EPOCHS = 20
DIFFUSION_LR = 1e-4
DIFFUSION_STEPS = 32
DIFFUSION_LOSS_WEIGHT = 1.0

NUM_WORKERS = 0

# Use the existing CASMI26 project layout on HPC.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(PROJECT_DIR, 'results')
MODEL_DIR = os.path.join(PROJECT_DIR, 'models')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
RESUME_TRAINING = os.environ.get('RESUME_TRAINING', '0') == '1'


def find_file(name):
    # Prefer the project's extracted competition data.
    candidates = [
        os.path.join(PROJECT_DIR, 'data', 'raw', name),
        os.path.join(PROJECT_DIR, 'data', 'processed', name),
        os.path.join(PROJECT_DIR, name),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    # Retain Kaggle compatibility as a fallback.
    patterns = [f'/kaggle/input/competitions/*/{name}', f'/kaggle/input/*/{name}',
                f'/kaggle/input/**/{name}']
    for pat in patterns:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return sorted(hits, key=len)[0]
    raise FileNotFoundError(
        f'{name} not found. Expected it under {os.path.join(PROJECT_DIR, "data", "raw")}.'
    )

TRAIN_PATH = find_file('train.parquet')
print('Train:', TRAIN_PATH)
print('Output directory:', OUT_DIR)
print('Resume enabled:', RESUME_TRAINING)

# %% [markdown] Cell 4
# ## 2. Stream all Parquet row groups; retain up to two spectra per molecule

# %% Code cell 5
NEEDED_COLUMNS = [
    'inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode',
    'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'
]

pf = pq.ParquetFile(TRAIN_PATH)
n_groups = pf.num_row_groups
rng = np.random.default_rng(SEED)
row_group_order = rng.permutation(n_groups)
seen_counts = {}
frames = []

print(f'Parquet rows: {pf.metadata.num_rows:,} | row groups: {n_groups}')
for gi, rg in enumerate(row_group_order):
    table = pf.read_row_group(int(rg), columns=NEEDED_COLUMNS)
    part = table.to_pandas()
    del table

    part['inchikey14'] = part['inchikey14'].fillna('').astype(str)
    part['normalized_smiles'] = part['normalized_smiles'].fillna('').astype(str)
    part['molecular_formula'] = part['molecular_formula'].fillna('').astype(str)
    part['adduct'] = part['adduct'].fillna('').astype(str)
    part['ionization_mode'] = part['ionization_mode'].fillna('').astype(str)
    part['precursor_mz'] = pd.to_numeric(part['precursor_mz'], errors='coerce')
    part = part[(part.inchikey14.str.len() == 14) & (part.normalized_smiles.str.len() > 0)
                & (part.molecular_formula.str.len() > 0) & np.isfinite(part.precursor_mz)]

    # Random order within each row group; cap globally across all row groups.
    if len(part): part = part.sample(frac=1.0, random_state=SEED + int(rg))
    within = part.groupby('inchikey14', sort=False).cumcount().to_numpy()
    prior = part['inchikey14'].map(seen_counts).fillna(0).to_numpy(dtype=np.int32)
    keep = within + prior < MAX_SPECTRA_PER_MOL
    part = part.loc[keep].copy()

    if len(part):
        for key, n in part['inchikey14'].value_counts().items():
            seen_counts[key] = seen_counts.get(key, 0) + int(n)
        frames.append(part)

    del part
    if (gi + 1) % 20 == 0:
        print(f'Processed {gi+1}/{n_groups} row groups | molecules retained: {len(seen_counts):,}')
        gc.collect()

raw_df = pd.concat(frames, ignore_index=True)
del frames, seen_counts
raw_df = raw_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print('Selected spectra:', f'{len(raw_df):,}')
print('Selected molecules:', f'{raw_df.inchikey14.nunique():,}')

if MAX_MOLECULES is not None:
    selected_keys = raw_df.inchikey14.drop_duplicates().sample(
        n=min(MAX_MOLECULES, raw_df.inchikey14.nunique()), random_state=SEED).tolist()
    raw_df = raw_df[raw_df.inchikey14.isin(set(selected_keys))].copy()
    print('Capped molecule count:', raw_df.inchikey14.nunique())

# %% [markdown] Cell 6
# ## 3. Build individual-spectrum and consensus-spectrum views

# %% Code cell 7
ELEMENTS = ['C','H','N','O','P','S','F','Cl','Br','I','B','Si','Na','K']
ELEMENT_MASS = {'C':12.0, 'H':1.00782503223, 'N':14.00307400443, 'O':15.99491461957,
                'P':30.97376199842, 'S':31.9720711744, 'F':18.99840316273,
                'Cl':34.968852682, 'Br':78.9183376, 'I':126.9044719,
                'B':11.00930536, 'Si':27.97692653465, 'Na':22.989769282, 'K':38.9637064864}
FORMULA_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_formula(formula):
    counts = np.zeros(len(ELEMENTS), dtype=np.float32)
    if not isinstance(formula, str) or not formula:
        return None
    pos = 0
    for m in FORMULA_RE.finditer(formula):
        if m.start() != pos: return None
        el = m.group(1); pos = m.end()
        if el not in ELEMENTS: return None
        counts[ELEMENTS.index(el)] = int(m.group(2) or 1)
    if pos != len(formula) or pos == 0: return None
    return counts


def mean_ce(value):
    if value is None: return np.nan
    try:
        a = np.asarray(value, dtype=np.float32).reshape(-1)
        a = a[np.isfinite(a)]
        return float(a.mean()) if len(a) else np.nan
    except Exception:
        return np.nan


def preprocess_spectrum(mzs, intensities, precursor_mz, ce, max_peaks=MAX_PEAKS):
    mz = np.asarray(mzs if mzs is not None else [], dtype=np.float32).reshape(-1)
    it = np.asarray(intensities if intensities is not None else [], dtype=np.float32).reshape(-1)
    n = min(len(mz), len(it)); mz, it = mz[:n], it[:n]
    good = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    if np.isfinite(precursor_mz): good &= mz <= float(precursor_mz) + 2.0
    mz, it = mz[good], it[good]
    if len(it):
        it = it / max(float(it.max()), 1e-8)
        keep = it >= 0.005
        mz, it = mz[keep], it[keep]
    if len(it) > max_peaks:
        top = np.argpartition(it, -max_peaks)[-max_peaks:]
        mz, it = mz[top], it[top]
    order = np.argsort(mz); mz, it = mz[order], it[order]

    peaks = np.zeros((max_peaks, 4), dtype=np.float32)
    mask = np.zeros(max_peaks, dtype=bool)
    n_keep = len(mz)
    if n_keep:
        peaks[:n_keep, 0] = mz / MAX_MZ
        peaks[:n_keep, 1] = (float(precursor_mz) - mz) / MAX_MZ
        peaks[:n_keep, 2] = it
        peaks[:n_keep, 3] = np.sqrt(it)
        mask[:n_keep] = True
    ce_value = float(ce) if np.isfinite(ce) else 0.0
    meta = np.array([float(precursor_mz) / MAX_MZ, ce_value / 100.0, np.log1p(n_keep) / 5.0], dtype=np.float32)
    return peaks, mask, meta


def make_consensus(spectra):
    """Merge multiple acquisitions from the same molecule/adduct/mode using 0.02-Da bins and max intensity."""
    if not spectra:
        return preprocess_spectrum([], [], 0.0, 0.0)
    all_mz, all_it, pres, ces = [], [], [], []
    for s in spectra:
        mz = np.asarray(s['ms2_mzs'] if s['ms2_mzs'] is not None else [], dtype=np.float32).reshape(-1)
        it = np.asarray(s['ms2_normalized_intensities'] if s['ms2_normalized_intensities'] is not None else [], dtype=np.float32).reshape(-1)
        n = min(len(mz), len(it)); mz, it = mz[:n], it[:n]
        good = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= float(s['precursor_mz']) + 2.0)
        all_mz.extend(mz[good].tolist()); all_it.extend(it[good].tolist())
        pres.append(float(s['precursor_mz']))
        ces.append(mean_ce(s['collision_energy_ev']))
    if not all_mz:
        return preprocess_spectrum([], [], float(np.mean(pres)), np.nanmean(ces))
    bins = np.round(np.asarray(all_mz) / CONSENSUS_BIN_DA).astype(np.int32)
    vals = np.asarray(all_it, dtype=np.float32)
    order = np.argsort(bins)
    bins, vals = bins[order], vals[order]
    unique = np.unique(bins)
    cmz, cit = [], []
    for b in unique:
        cmz.append(float(b) * CONSENSUS_BIN_DA)
        cit.append(float(vals[bins == b].max()))
    return preprocess_spectrum(cmz, cit, float(np.mean(pres)), float(np.nanmean(ces)))


# For each molecule, use the most common adduct + ionization-mode group.
# This avoids merging spectra whose ion chemistry differs.
spectra_by_key = {}
molecule_rows = []
consensus_by_key = {}
consensus_multi_count = 0

for key, g in raw_df.groupby('inchikey14', sort=False):
    if len(g) == 0: continue
    group_sizes = g.groupby(['adduct','ionization_mode'], dropna=False).size().sort_values(ascending=False)
    dominant_pair = group_sizes.index[0]
    if not isinstance(dominant_pair, tuple): dominant_pair = (dominant_pair, '')
    sub = g[(g.adduct == dominant_pair[0]) & (g.ionization_mode == dominant_pair[1])]
    if len(sub) == 0: sub = g
    specs = []
    for _, r in sub.iterrows():
        specs.append({
            'ms2_mzs': r.ms2_mzs,
            'ms2_normalized_intensities': r.ms2_normalized_intensities,
            'precursor_mz': float(r.precursor_mz),
            'collision_energy_ev': r.collision_energy_ev,
        })
    if not specs: continue
    cons = make_consensus(specs)
    if cons[1].sum() < 2:  # avoid all-padding sequences in the Transformer
        continue
    spectra_by_key[key] = specs
    if len(specs) >= 2: consensus_multi_count += 1
    consensus_by_key[key] = cons
    r0 = sub.iloc[0]
    fvec = parse_formula(str(r0.molecular_formula))
    if fvec is None: continue
    molecule_rows.append({
        'key': key,
        'smiles': str(r0.normalized_smiles),
        'formula': str(r0.molecular_formula),
        'formula_vec': fvec,
        'adduct': str(r0.adduct),
        'ionization_mode': str(r0.ionization_mode),
        'n_spectra': len(specs),
        'precursor_mz': float(np.mean([x['precursor_mz'] for x in specs])),
    })

mol_df = pd.DataFrame(molecule_rows).drop_duplicates('key').reset_index(drop=True)
keep_keys = set(mol_df.key)
spectra_by_key = {k:v for k,v in spectra_by_key.items() if k in keep_keys}
consensus_by_key = {k:v for k,v in consensus_by_key.items() if k in keep_keys}
print('Molecules with parseable formulas:', f'{len(mol_df):,}')
print('Molecules with >=2 same-adduct/mode spectra:', f'{consensus_multi_count:,}')
print('Fraction with true multi-spectrum consensus:', f'{consensus_multi_count/max(len(mol_df),1):.1%}')
print('Median selected spectra per molecule:', mol_df.n_spectra.median())

# %% [markdown] Cell 8
# ## 4. Molecular graph + Morgan fingerprint construction

# %% Code cell 9
# MVP uses a graph view and a fingerprint view. Keep the fingerprint dimension moderate for this Kaggle prototype.
fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)

ATOM_NUMBERS = [6,7,8,15,16,9,17,35,53,5,14,11,19]
ATOM_CLASS = {z:i+1 for i,z in enumerate(ATOM_NUMBERS)}  # 0 is padding
CLASS_TO_Z = {i+1:z for i,z in enumerate(ATOM_NUMBERS)}
OTHER_ATOM_CLASS = len(ATOM_NUMBERS) + 1
N_ATOM_CLASSES = OTHER_ATOM_CLASS + 1
BOND_TYPES = {'SINGLE':1, 'DOUBLE':2, 'TRIPLE':3, 'AROMATIC':4}
BOND_NAMES = {0:'NONE',1:'SINGLE',2:'DOUBLE',3:'TRIPLE',4:'AROMATIC'}
HYBRIDIZATION = {'UNSPECIFIED':0, 'S':1, 'SP':2, 'SP2':3, 'SP3':4, 'SP3D':5, 'SP3D2':6}


def atom_class(z): return ATOM_CLASS.get(int(z), OTHER_ATOM_CLASS)


def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0: return None
    # Exclude explicit hydrogen nodes; RDKit retains their counts as atom features.
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if len(heavy) < 2: return None
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    # Sort atoms in a deterministic element-first order so formula composition is aligned.
    order = sorted(heavy, key=lambda i: (atom_class(mol.GetAtomWithIdx(i).GetAtomicNum()), ranks[i]))
    old_to_new = {old:new for new,old in enumerate(order)}
    feats=[]; classes=[]
    for idx in order:
        a=mol.GetAtomWithIdx(idx)
        feats.append([
            min(a.GetAtomicNum(),100), min(a.GetDegree(),6),
            int(np.clip(a.GetFormalCharge(),-3,3))+3, int(a.GetIsAromatic()),
            int(a.IsInRing()), min(int(a.GetTotalNumHs()),4),
            HYBRIDIZATION.get(str(a.GetHybridization()),0)
        ])
        classes.append(atom_class(a.GetAtomicNum()))
    edges=[]; eattrs=[]
    bond_mat=np.zeros((len(order),len(order)),dtype=np.int64)
    for b in mol.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if i not in old_to_new or j not in old_to_new: continue
        ni,nj=old_to_new[i],old_to_new[j]
        bt=BOND_TYPES.get(str(b.GetBondType()),0)
        bf=[bt,int(b.GetIsConjugated()),int(b.IsInRing())]
        edges.extend([[ni,nj],[nj,ni]])
        eattrs.extend([bf,bf])
        bond_mat[ni,nj]=bt; bond_mat[nj,ni]=bt
    edge_index=np.asarray(edges,dtype=np.int64).T if edges else np.zeros((2,0),dtype=np.int64)
    edge_attr=np.asarray(eattrs,dtype=np.int64) if eattrs else np.zeros((0,3),dtype=np.int64)
    fp=np.zeros((FP_BITS,),dtype=np.float32)
    fp_obj=fp_generator.GetFingerprint(mol)
    # Fast conversion from RDKit bit vector.
    from rdkit import DataStructs
    DataStructs.ConvertToNumpyArray(fp_obj, fp)
    return {'atom':np.asarray(feats,dtype=np.int64), 'atom_class':np.asarray(classes,dtype=np.int64),
            'edge_index':edge_index, 'edge_attr':edge_attr, 'bond_mat':bond_mat,
            'n_nodes':len(order), 'fp':fp, 'exact_mass':float(Descriptors.ExactMolWt(mol))}


graph_by_key={}; fp_by_key={}; mass_by_key={}; invalid=[]
for i,row in mol_df.iterrows():
    g=smiles_to_graph(row.smiles)
    if g is None:
        invalid.append(row.key); continue
    graph_by_key[row.key]=g
    fp_by_key[row.key]=g['fp']
    mass_by_key[row.key]=g['exact_mass']

mol_df=mol_df[mol_df.key.isin(graph_by_key)].reset_index(drop=True)
keys=mol_df.key.tolist()
key_to_label={k:i for i,k in enumerate(keys)}
labels_by_key={k:key_to_label[k] for k in keys}
print('Valid graph structures:', f'{len(keys):,}')
print('Invalid / too-large structures excluded from graph diffusion:', f'{len(invalid):,}')
print('FP matrix expected shape:', (len(keys),FP_BITS))

# %% [markdown] Cell 10
# ## 5. Encode individual + consensus spectra; grouped molecule split

# %% Code cell 11
# Precompute consensus tensors. Individual tensors are sampled from the available same-adduct spectra in Dataset.__getitem__.
cons_peaks=[]; cons_masks=[]; cons_meta=[]; formula_matrix=[]; mol_masses=[]
meta_by_key=mol_df.set_index('key')
for key in keys:
    cp,cm,cmeta=consensus_by_key[key]
    cons_peaks.append(cp); cons_masks.append(cm); cons_meta.append(cmeta)
    row=meta_by_key.loc[key]
    formula_matrix.append(row.formula_vec)
    mol_masses.append(mass_by_key[key])

X_cons=np.stack(cons_peaks).astype(np.float32)
M_cons=np.stack(cons_masks).astype(bool)
C_meta=np.stack(cons_meta).astype(np.float32)
Y_formula=np.stack(formula_matrix).astype(np.float32)
Y_mass=np.asarray(mol_masses,dtype=np.float32)

# Convert each available individual spectrum to fixed-size arrays. This costs memory but avoids repeated Python preprocessing per epoch.
individual_by_key={}
for key in keys:
    arr=[]
    for s in spectra_by_key[key]:
        p,m,meta=preprocess_spectrum(s['ms2_mzs'],s['ms2_normalized_intensities'],s['precursor_mz'],mean_ce(s['collision_energy_ev']))
        if m.sum() >= 2: arr.append((p,m,meta))
    if not arr:
        arr=[(X_cons[key_to_label[key]],M_cons[key_to_label[key]],C_meta[key_to_label[key]])]
    individual_by_key[key]=arr

# Split at molecule level. Each molecule appears once in this table; spectra remain grouped inside it.
splitter=GroupShuffleSplit(n_splits=1,test_size=VALIDATION_FRACTION,random_state=SEED)
train_idx,val_idx=next(splitter.split(np.zeros(len(keys)),groups=np.asarray(keys)))
train_keys=set(np.asarray(keys)[train_idx].tolist()); val_keys=set(np.asarray(keys)[val_idx].tolist())
print('Train molecules:',len(train_idx),'Validation molecules:',len(val_idx))
print('Same molecule in both splits:',len(train_keys & val_keys))

class MultiViewDataset(Dataset):
    def __init__(self, indices): self.indices=np.asarray(indices,dtype=np.int64)
    def __len__(self): return len(self.indices)
    def __getitem__(self,ix):
        i=int(self.indices[ix]); key=keys[i]
        p,m,meta=random.choice(individual_by_key[key])
        return {
            'key':key, 'label':i,
            'spec':p, 'spec_mask':m, 'spec_meta':meta,
            'cons':X_cons[i], 'cons_mask':M_cons[i], 'cons_meta':C_meta[i],
            'fp':fp_by_key[key], 'formula':Y_formula[i],
            'graph':graph_by_key[key], 'mass':Y_mass[i],
            'precursor_mz':float(mol_df.iloc[i].precursor_mz),
            'adduct':str(mol_df.iloc[i].adduct),
        }


def collate_multiview(batch):
    peaks=torch.tensor(np.stack([x['spec'] for x in batch]),dtype=torch.float32)
    masks=torch.tensor(np.stack([x['spec_mask'] for x in batch]),dtype=torch.bool)
    metas=torch.tensor(np.stack([x['spec_meta'] for x in batch]),dtype=torch.float32)
    cpeaks=torch.tensor(np.stack([x['cons'] for x in batch]),dtype=torch.float32)
    cmasks=torch.tensor(np.stack([x['cons_mask'] for x in batch]),dtype=torch.bool)
    cmetas=torch.tensor(np.stack([x['cons_meta'] for x in batch]),dtype=torch.float32)
    fps=torch.tensor(np.stack([x['fp'] for x in batch]),dtype=torch.float32)
    formulas=torch.tensor(np.stack([x['formula'] for x in batch]),dtype=torch.float32)
    labels=torch.tensor([x['label'] for x in batch],dtype=torch.long)

    atoms=[]; edges=[]; edge_attrs=[]; graph_ids=[]; offset=0
    node_types=torch.zeros((len(batch),MAX_NODES),dtype=torch.long)
    node_mask=torch.zeros((len(batch),MAX_NODES),dtype=torch.bool)
    bond_target=torch.zeros((len(batch),MAX_NODES,MAX_NODES),dtype=torch.long)
    diff_eligible=[]
    for bi,x in enumerate(batch):
        g=x['graph']; n=g['n_nodes']; nclip=min(n,MAX_NODES)
        atoms.append(g['atom']); graph_ids.append(np.full(n,bi,dtype=np.int64))
        if g['edge_index'].shape[1]:
            edges.append(g['edge_index']+offset); edge_attrs.append(g['edge_attr'])
        offset += n
        node_types[bi,:nclip]=torch.tensor(g['atom_class'][:nclip],dtype=torch.long)
        node_mask[bi,:nclip]=True
        bond_target[bi,:nclip,:nclip]=torch.tensor(g['bond_mat'][:nclip,:nclip],dtype=torch.long)
        diff_eligible.append(n <= MAX_NODES)
    atom=np.concatenate(atoms,axis=0)
    graph_id=np.concatenate(graph_ids,axis=0)
    edge_index=np.concatenate(edges,axis=1) if edges else np.zeros((2,0),dtype=np.int64)
    edge_attr=np.concatenate(edge_attrs,axis=0) if edge_attrs else np.zeros((0,3),dtype=np.int64)
    return {
        'spec':peaks,'spec_mask':masks,'spec_meta':metas,
        'cons':cpeaks,'cons_mask':cmasks,'cons_meta':cmetas,
        'fp':fps,'formula':formulas,'labels':labels,
        'atom':torch.tensor(atom,dtype=torch.long),
        'edge_index':torch.tensor(edge_index,dtype=torch.long),
        'edge_attr':torch.tensor(edge_attr,dtype=torch.long),
        'graph_id':torch.tensor(graph_id,dtype=torch.long),
        'n_graphs':len(batch),
        'node_types':node_types,'node_mask':node_mask,'bond_target':bond_target,
        'diff_eligible':torch.tensor(diff_eligible,dtype=torch.bool),
        'keys':[x['key'] for x in batch],
        'mass':torch.tensor([x['mass'] for x in batch],dtype=torch.float32),
        'precursor_mz':torch.tensor([x['precursor_mz'] for x in batch],dtype=torch.float32),
        'adduct':[x['adduct'] for x in batch],
    }

train_ds=MultiViewDataset(train_idx); val_ds=MultiViewDataset(val_idx)
train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE_MVP,shuffle=True,drop_last=True,
                        collate_fn=collate_multiview,num_workers=NUM_WORKERS,pin_memory=torch.cuda.is_available())
val_loader=DataLoader(val_ds,batch_size=BATCH_SIZE_MVP,shuffle=False,drop_last=False,
                      collate_fn=collate_multiview,num_workers=NUM_WORKERS,pin_memory=torch.cuda.is_available())
print('Consensus tensors:',X_cons.shape,'Fingerprint bits:',FP_BITS)

# %% [markdown] Cell 12
# ## 6. Four encoders and six pairwise contrastive losses (MVP-style)

# %% Code cell 13
class PeakSetEncoder(nn.Module):
    """MVP-style peak MLP followed by a small Transformer over the unordered peak set."""
    def __init__(self,hidden=128,out_dim=128,n_heads=2,n_layers=2):
        super().__init__()
        self.peak_mlp=nn.Sequential(nn.Linear(4,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,hidden))
        layer=nn.TransformerEncoderLayer(d_model=hidden,nhead=n_heads,dim_feedforward=hidden*4,
                                         dropout=0.1,batch_first=True,norm_first=True,activation='gelu')
        self.transformer=nn.TransformerEncoder(layer,num_layers=n_layers)
        self.meta=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,32))
        self.proj=nn.Sequential(nn.Linear(hidden+32,hidden),nn.GELU(),nn.Linear(hidden,out_dim))
    def forward(self,peaks,mask,meta):
        h=self.peak_mlp(peaks)
        h=self.transformer(h,src_key_padding_mask=~mask)
        w=mask.unsqueeze(-1).float()
        pooled=(h*w).sum(1)/w.sum(1).clamp_min(1.0)
        z=self.proj(torch.cat([pooled,self.meta(meta)],dim=-1))
        return F.normalize(z,dim=-1)


class GraphViewEncoder(nn.Module):
    """Three message-passing layers + graph pooling + two-layer projection MLP."""
    def __init__(self,hidden=128,out_dim=128):
        super().__init__()
        sizes=[101,7,7,2,2,5,7]
        self.atom_emb=nn.ModuleList([nn.Embedding(s,hidden) for s in sizes])
        self.bond_type = nn.Embedding(5, hidden)
        self.bond_flags=nn.Linear(2,hidden,bias=False)
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(hidden*2,hidden),nn.GELU(),nn.Linear(hidden,hidden)) for _ in range(3)])
        self.norms=nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        self.proj=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,out_dim))
    def forward(self,atom,edge_index,edge_attr,graph_id,n_graphs):
        h=0
        for j,e in enumerate(self.atom_emb): h=h+e(atom[:,j].clamp(0,e.num_embeddings-1))
        if edge_index.numel():
            src,dst=edge_index[0],edge_index[1]
            bond=self.bond_type(edge_attr[:,0])+self.bond_flags(edge_attr[:,1:3].float())
            for layer,norm in zip(self.layers,self.norms):
                msg=F.gelu(h[src]+bond)
                agg=torch.zeros_like(h); agg.index_add_(0,dst,msg)
                deg=torch.zeros((len(h),1),device=h.device,dtype=h.dtype)
                deg.index_add_(0,dst,torch.ones((len(dst),1),device=h.device,dtype=h.dtype))
                agg=agg/deg.clamp_min(1.0)
                h=norm(h+layer(torch.cat([h,agg],dim=-1)))
        else:
            for layer,norm in zip(self.layers,self.norms): h=norm(h+layer(torch.cat([h,torch.zeros_like(h)],-1)))
        pooled=torch.zeros((n_graphs,h.size(-1)),device=h.device,dtype=h.dtype)
        pooled.index_add_(0,graph_id,h)
        counts=torch.zeros((n_graphs,1),device=h.device,dtype=h.dtype)
        counts.index_add_(0,graph_id,torch.ones((len(graph_id),1),device=h.device,dtype=h.dtype))
        pooled=pooled/counts.clamp_min(1.0)
        return F.normalize(self.proj(pooled),dim=-1)


class FingerprintEncoder(nn.Module):
    def __init__(self,n_bits=FP_BITS,hidden=512,out_dim=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n_bits,hidden),nn.GELU(),nn.Dropout(0.1),
                               nn.Linear(hidden,256),nn.GELU(),nn.Linear(256,out_dim))
    def forward(self,x): return F.normalize(self.net(x),dim=-1)


class FourViewMVP(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph=GraphViewEncoder()
        self.fingerprint=FingerprintEncoder()
        self.spectrum=PeakSetEncoder()
        self.consensus=PeakSetEncoder()
        self.formula_head=nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,len(ELEMENTS)),nn.Softplus())
    def forward(self,b):
        z_mol=self.graph(b['atom'],b['edge_index'],b['edge_attr'],b['graph_id'],b['n_graphs'])
        z_fp=self.fingerprint(b['fp'])
        z_spec=self.spectrum(b['spec'],b['spec_mask'],b['spec_meta'])
        z_cons=self.consensus(b['cons'],b['cons_mask'],b['cons_meta'])
        formula_pred=self.formula_head(torch.cat([z_spec,z_cons],dim=-1))
        return {'mol':z_mol,'fp':z_fp,'spec':z_spec,'cons':z_cons,'formula_pred':formula_pred}


def symmetric_pair_loss(a,b,labels,temperature=CONTRASTIVE_TEMPERATURE):
    logits=(a @ b.T)/temperature
    positive=labels[:,None].eq(labels[None,:])
    log_den=torch.logsumexp(logits,dim=1)
    log_num=torch.logsumexp(logits.masked_fill(~positive,-1e9),dim=1)
    loss_ab=(log_den-log_num).mean()
    logits_t=logits.T
    log_den_t=torch.logsumexp(logits_t,dim=1)
    log_num_t=torch.logsumexp(logits_t.masked_fill(~positive.T,-1e9),dim=1)
    loss_ba=(log_den_t-log_num_t).mean()
    return 0.5*(loss_ab+loss_ba)


def six_pair_mvp_loss(z,labels):
    names=['mol','fp','spec','cons']
    losses={}
    vals=[]
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            name=f'{names[i]}-{names[j]}'
            losses[name]=symmetric_pair_loss(z[names[i]],z[names[j]],labels)
            vals.append(losses[name])
    return torch.stack(vals).mean(),losses


def formula_regression_loss(pred,target):
    return F.smooth_l1_loss(torch.log1p(pred.clamp_min(0)),torch.log1p(target.clamp_min(0)))

mvp=FourViewMVP().to(DEVICE)
print('Trainable MVP parameters:',sum(p.numel() for p in mvp.parameters() if p.requires_grad))

# %% [markdown] Cell 14
# ## 7. Train the four-view contrastive model + formula head

# %% Code cell 15
optimizer_mvp=torch.optim.AdamW(mvp.parameters(),lr=MVP_LR,weight_decay=1e-5)
MVP_CKPT=os.path.join(MODEL_DIR,'mvp_four_view_encoder.pt')
mvp_start_epoch=1
mvp_history=[]

if RESUME_TRAINING and os.path.isfile(MVP_CKPT):
    saved=torch.load(MVP_CKPT,map_location=DEVICE,weights_only=False)
    mvp.load_state_dict(saved['model'])
    if 'optimizer' in saved: optimizer_mvp.load_state_dict(saved['optimizer'])
    mvp_start_epoch=int(saved.get('epoch',0))+1
    mvp_history=saved.get('history',[])
    print(f'Resuming MVP from epoch {mvp_start_epoch}/{MVP_EPOCHS}')

@torch.no_grad()
def evaluate_mvp_loss(model,loader):
    model.eval(); mv_total=0.0; f_total=0.0; n=0
    for b in loader:
        b={k:(v.to(DEVICE) if torch.is_tensor(v) else v) for k,v in b.items()}
        z=model(b); mv,_=six_pair_mvp_loss(z,b['labels'])
        fl=formula_regression_loss(z['formula_pred'],b['formula'])
        mv_total+=float(mv); f_total+=float(fl); n+=1
    return mv_total/max(n,1),f_total/max(n,1)

for epoch in range(mvp_start_epoch,MVP_EPOCHS+1):
    mvp.train(); t0=time.time(); total=0.0; mv_sum=0.0; f_sum=0.0; nb=0
    for b in train_loader:
        b={k:(v.to(DEVICE) if torch.is_tensor(v) else v) for k,v in b.items()}
        z=mvp(b)
        mv,parts=six_pair_mvp_loss(z,b['labels'])
        fl=formula_regression_loss(z['formula_pred'],b['formula'])
        loss=mv+FORMULA_LOSS_WEIGHT*fl
        optimizer_mvp.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(mvp.parameters(),1.0)
        optimizer_mvp.step()
        total+=float(loss.detach()); mv_sum+=float(mv.detach()); f_sum+=float(fl.detach()); nb+=1
    val_mv,val_f=evaluate_mvp_loss(mvp,val_loader)
    print(f'Epoch {epoch:02d}/{MVP_EPOCHS} | train total {total/max(nb,1):.4f} | train pair {mv_sum/max(nb,1):.4f} | train formula {f_sum/max(nb,1):.4f} | val pair {val_mv:.4f} | val formula {val_f:.4f} | {time.time()-t0:.1f}s')
    mvp_history.append({'epoch':epoch,'train_total':total/max(nb,1),'train_pair':mv_sum/max(nb,1),'train_formula':f_sum/max(nb,1),'val_pair':val_mv,'val_formula':val_f})
    # Save after EVERY epoch so a time-limited HPC job can be resumed.
    torch.save({'model':mvp.state_dict(),'optimizer':optimizer_mvp.state_dict(),
                'epoch':epoch,'history':mvp_history,'seed':SEED,
                'fp_bits':FP_BITS,'elements':ELEMENTS}, MVP_CKPT)
    print('MVP checkpoint saved:', MVP_CKPT, flush=True)

if mvp_start_epoch > MVP_EPOCHS:
    print('MVP stage already complete; using saved checkpoint.')
print('Saved:',MVP_CKPT)

# %% [markdown] Cell 16
# ## 8. DiffMS-inspired discrete graph diffusion decoder
#
# The decoder operates on a molecule's **bond matrix**. Atom identities and heavy-atom composition are supplied by the formula condition, matching the formula-restricted idea in DiffMS. During training, the true graph is progressively corrupted by masking bond categories; the denoiser learns to reconstruct the original bond types using the noisy graph, spectral latent, consensus latent, and formula vector.
#
# This notebook uses a compact masked categorical graph diffusion objective for Kaggle practicality. It is inspired by DiffMS/DiGress, but is not a line-by-line DiGress reproduction.

# %% Code cell 17
MASK_BOND=5
N_BOND_CLASSES=5  # no bond, single, double, triple, aromatic; MASK_BOND is input-only

class EdgeAwareGraphBlock(nn.Module):
    def __init__(self,d_model=128,n_heads=4,dropout=0.1):
        super().__init__()
        self.n_heads=n_heads; self.head_dim=d_model//n_heads
        self.qkv=nn.Linear(d_model,3*d_model)
        self.edge_to_bias=nn.Embedding(N_BOND_CLASSES+1,n_heads)
        self.out=nn.Linear(d_model,d_model)
        self.norm1=nn.LayerNorm(d_model); self.norm2=nn.LayerNorm(d_model)
        self.ff=nn.Sequential(nn.Linear(d_model,d_model*4),nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model*4,d_model))
        self.drop=nn.Dropout(dropout)
    def forward(self,h,bonds,node_mask):
        B,N,D=h.shape
        qkv=self.qkv(self.norm1(h)).view(B,N,3,self.n_heads,self.head_dim).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        scores=(q @ k.transpose(-1,-2))/math.sqrt(self.head_dim)
        bias=self.edge_to_bias(bonds).permute(0,3,1,2)
        scores=scores+bias
        scores=scores.masked_fill(~node_mask[:,None,None,:],-1e4)
        attn=torch.softmax(scores,dim=-1)
        msg=(attn @ v).transpose(1,2).contiguous().view(B,N,D)
        h=h+self.drop(self.out(msg))
        h=h+self.drop(self.ff(self.norm2(h)))
        h=h*node_mask.unsqueeze(-1)
        return h


class ConditionalGraphDiffusionDecoder(nn.Module):
    def __init__(self,d_model=128,n_heads=4,n_layers=3):
        super().__init__()
        self.atom_emb=nn.Embedding(N_ATOM_CLASSES,d_model)
        self.bond_emb=nn.Embedding(N_BOND_CLASSES+1,d_model)
        self.formula_encoder=nn.Sequential(nn.Linear(len(ELEMENTS),128),nn.GELU(),nn.Linear(128,d_model))
        self.spectral_cond=nn.Sequential(nn.Linear(256,d_model),nn.GELU(),nn.Linear(d_model,d_model))
        self.time_mlp=nn.Sequential(nn.Linear(3,d_model),nn.GELU(),nn.Linear(d_model,d_model))
        self.blocks=nn.ModuleList([EdgeAwareGraphBlock(d_model,n_heads) for _ in range(n_layers)])
        self.edge_head=nn.Sequential(nn.Linear(d_model*3,d_model),nn.GELU(),nn.Linear(d_model,N_BOND_CLASSES))
        self.steps=DIFFUSION_STEPS
    def forward(self,node_types,noisy_bonds,node_mask,z_spec,z_cons,formula,t):
        # t is integer diffusion time in [1, steps]
        tnorm=t.float().view(-1,1)/float(self.steps)
        temb=torch.cat([tnorm,torch.sin(math.pi*tnorm),torch.cos(math.pi*tnorm)],dim=-1)
        cond=self.spectral_cond(torch.cat([z_spec,z_cons],dim=-1))
        cond=cond+self.formula_encoder(torch.log1p(formula.clamp_min(0)))
        cond=cond+self.time_mlp(temb)
        h=self.atom_emb(node_types.clamp(0,N_ATOM_CLASSES-1))+cond[:,None,:]
        h=h*node_mask.unsqueeze(-1)
        for block in self.blocks: h=block(h,noisy_bonds,node_mask)
        hi=h[:,:,None,:].expand(-1,-1,h.size(1),-1)
        hj=h[:,None,:,:].expand(-1,h.size(1),-1,-1)
        eb=self.bond_emb(noisy_bonds.clamp(0,MASK_BOND))
        pair=torch.cat([hi+hj,torch.abs(hi-hj),eb],dim=-1)
        logits=self.edge_head(pair)
        # Symmetry is enforced by using symmetric pair features.
        return 0.5*(logits+logits.transpose(1,2))


def upper_pair_mask(node_mask):
    B,N=node_mask.shape
    valid=node_mask[:,:,None] & node_mask[:,None,:]
    tri=torch.triu(torch.ones((N,N),device=node_mask.device,dtype=torch.bool),diagonal=1)
    return valid & tri[None,:,:]


def graph_diffusion_loss(decoder,b,z_spec,z_cons,formula,steps=DIFFUSION_STEPS):
    eligible=b['diff_eligible']
    if not eligible.any():
        return z_spec.sum()*0.0
    target=b['bond_target'][eligible]
    node_types=b['node_types'][eligible]; node_mask=b['node_mask'][eligible]
    z_spec=z_spec[eligible]; z_cons=z_cons[eligible]; formula=formula[eligible]
    B,N=target.shape[:2]
    valid=upper_pair_mask(node_mask)
    t=torch.randint(1,steps+1,(B,),device=target.device)
    prob=(t.float()/steps)[:,None,None]
    rand=torch.rand((B,N,N),device=target.device)
    masked=(rand<prob) & valid
    for i in range(B):
        if valid[i].any() and not masked[i].any():
            ix=torch.nonzero(valid[i],as_tuple=False)[0]
            masked[i,ix[0],ix[1]]=True
    # Mask both directions so the noisy adjacency remains symmetric.
    masked_sym=masked | masked.transpose(1,2)
    noisy=target.clone()
    noisy[masked_sym]=MASK_BOND
    logits=decoder(node_types,noisy,node_mask,z_spec,z_cons,formula,t)
    weights=torch.tensor([0.12,1.0,1.0,1.0,1.0],device=target.device)
    loss=F.cross_entropy(logits[masked],target[masked],weight=weights) if masked.any() else logits.sum()*0
    return loss


diff_decoder=ConditionalGraphDiffusionDecoder().to(DEVICE)
print('Diffusion decoder parameters:',sum(p.numel() for p in diff_decoder.parameters() if p.requires_grad))

# %% [markdown] Cell 18
# ## 9. Train the conditional graph diffusion decoder

# %% Code cell 19
# Freeze the MVP encoders for this first hybrid experiment. The decoder learns to reconstruct graphs
# from the individual/consensus spectrum representations and formula condition.
for p in mvp.parameters(): p.requires_grad=False
mvp.eval()

diff_train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE_DIFF,shuffle=True,drop_last=True,
                             collate_fn=collate_multiview,num_workers=NUM_WORKERS,pin_memory=torch.cuda.is_available())
diff_val_loader=DataLoader(val_ds,batch_size=BATCH_SIZE_DIFF,shuffle=False,drop_last=False,
                           collate_fn=collate_multiview,num_workers=NUM_WORKERS,pin_memory=torch.cuda.is_available())
optimizer_diff=torch.optim.AdamW(diff_decoder.parameters(),lr=DIFFUSION_LR,weight_decay=1e-5)
HYBRID_CKPT=os.path.join(MODEL_DIR,'mvp_diffms_hybrid.pt')
diff_start_epoch=1

if RESUME_TRAINING and os.path.isfile(HYBRID_CKPT):
    saved=torch.load(HYBRID_CKPT,map_location=DEVICE,weights_only=False)
    if 'diff_decoder' in saved:
        diff_decoder.load_state_dict(saved['diff_decoder'])
        if 'diff_optimizer' in saved: optimizer_diff.load_state_dict(saved['diff_optimizer'])
        diff_start_epoch=int(saved.get('diff_epoch',0))+1
        print(f'Resuming diffusion from epoch {diff_start_epoch}/{DIFFUSION_EPOCHS}')

@torch.no_grad()
def get_spectral_conditions(b):
    zspec=mvp.spectrum(b['spec'],b['spec_mask'],b['spec_meta'])
    zcons=mvp.consensus(b['cons'],b['cons_mask'],b['cons_meta'])
    return zspec,zcons

for epoch in range(diff_start_epoch,DIFFUSION_EPOCHS+1):
    diff_decoder.train(); t0=time.time(); tr=0.0; nb=0
    for b in diff_train_loader:
        b={k:(v.to(DEVICE) if torch.is_tensor(v) else v) for k,v in b.items()}
        with torch.no_grad():
            zspec,zcons=get_spectral_conditions(b)
            formula_pred=mvp.formula_head(torch.cat([zspec,zcons],dim=-1)).clamp_min(0)
            # Occasionally expose the decoder to predicted formula counts as well as true labels,
            # reducing the train/inference gap caused by CASMI test lacking formula annotations.
            use_pred=(torch.rand(len(b['formula']),device=DEVICE)<0.25).unsqueeze(1)
            formula_cond=torch.where(use_pred,formula_pred,b['formula'])
        loss=graph_diffusion_loss(diff_decoder,b,zspec,zcons,formula_cond)
        optimizer_diff.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(diff_decoder.parameters(),1.0)
        optimizer_diff.step(); tr+=float(loss.detach()); nb+=1
    diff_decoder.eval(); vl=0.0; vn=0
    with torch.no_grad():
        for b in diff_val_loader:
            b={k:(v.to(DEVICE) if torch.is_tensor(v) else v) for k,v in b.items()}
            zspec,zcons=get_spectral_conditions(b)
            vl+=float(graph_diffusion_loss(diff_decoder,b,zspec,zcons,b['formula'])); vn+=1
    print(f'Diffusion epoch {epoch:02d}/{DIFFUSION_EPOCHS} | train denoise loss {tr/max(nb,1):.4f} | val denoise loss {vl/max(vn,1):.4f} | {time.time()-t0:.1f}s', flush=True)
    # Save after EVERY epoch to allow continuation after the Slurm time limit.
    torch.save({'mvp':mvp.state_dict(),'diff_decoder':diff_decoder.state_dict(),
                'diff_optimizer':optimizer_diff.state_dict(),'diff_epoch':epoch,
                'config':{'fp_bits':FP_BITS,'max_nodes':MAX_NODES,
                          'diffusion_steps':DIFFUSION_STEPS,'elements':ELEMENTS}}, HYBRID_CKPT)
    print('Diffusion checkpoint saved:', HYBRID_CKPT, flush=True)

if diff_start_epoch > DIFFUSION_EPOCHS:
    print('Diffusion stage already complete; using saved checkpoint.')
print('Saved:',HYBRID_CKPT)

# %% Code cell 20
@torch.no_grad()
def formula_prediction_accuracy(model,loader):
    model.eval(); exact=[]; elem_abs=[]
    for b in loader:
        bdev={k:(v.to(DEVICE) if torch.is_tensor(v) else v) for k,v in b.items()}
        z=model(bdev); pred=torch.round(z['formula_pred']).clamp_min(0)
        exact.extend((pred==bdev['formula']).all(dim=1).cpu().numpy().tolist())
        elem_abs.extend(torch.abs(pred-bdev['formula']).mean(dim=1).cpu().numpy().tolist())
    return float(np.mean(exact)),float(np.mean(elem_abs))

formula_exact_acc,formula_mean_abs=formula_prediction_accuracy(mvp,val_loader)
print(f'Formula prediction exact accuracy: {formula_exact_acc:.4f} | mean absolute element-count error: {formula_mean_abs:.4f}')

# %% [markdown] Cell 21
# ## 10. MVP-style candidate retrieval evaluation
#
# The retrieval score averages the four available cross-view similarities between each query spectrum/consensus and each candidate molecule graph/fingerprint. Candidate structures are first filtered by neutral mass. This keeps the retrieval evaluation comparable in spirit to the earlier GNN experiment.

# %% Code cell 22
# Positive/negative adduct mass shifts for the standardized CASMI test adducts (z = 1).
# precursor_mz = neutral_mass + shift; neutral_mass = precursor_mz - shift.
ADDUCT_SHIFT={
    '[M+H]+':1.007276,
    '[M+NH4]+':18.033823,
    '[M-H2O+H]+':-17.003289,
    '[M-2H2O+H]+':-35.013854,
    '[M+Na]+':22.989218,
    '[M+K]+':38.963158,
    '[M-H]-':-1.007276,
    '[M-H2O-H]-':-19.017841,
    '[M+CH2O2-H]-':44.998201,
    '[M+Cl]-':34.969402,
}

@torch.no_grad()
def encode_candidate_views(model, candidate_keys, batch_size=128):
    model.eval(); g_out=[]; f_out=[]
    for start in range(0,len(candidate_keys),batch_size):
        ks=candidate_keys[start:start+batch_size]
        graphs=[graph_by_key[k] for k in ks]
        atoms=[]; edges=[]; attrs=[]; gids=[]; off=0
        for gi,g in enumerate(graphs):
            n=len(g['atom']); atoms.append(g['atom']); gids.append(np.full(n,gi,dtype=np.int64))
            if g['edge_index'].shape[1]: edges.append(g['edge_index']+off); attrs.append(g['edge_attr'])
            off+=n
        atom=torch.tensor(np.concatenate(atoms),dtype=torch.long,device=DEVICE)
        gid=torch.tensor(np.concatenate(gids),dtype=torch.long,device=DEVICE)
        ei=torch.tensor(np.concatenate(edges,axis=1) if edges else np.zeros((2,0),dtype=np.int64),dtype=torch.long,device=DEVICE)
        ea=torch.tensor(np.concatenate(attrs,axis=0) if attrs else np.zeros((0,3),dtype=np.int64),dtype=torch.long,device=DEVICE)
        fps=torch.tensor(np.stack([fp_by_key[k] for k in ks]),dtype=torch.float32,device=DEVICE)
        g_out.append(model.graph(atom,ei,ea,gid,len(ks)).cpu().numpy())
        f_out.append(model.fingerprint(fps).cpu().numpy())
    return np.concatenate(g_out),np.concatenate(f_out)


@torch.no_grad()
def encode_query_views(model, loader):
    model.eval(); zspec=[]; zcons=[]; labels=[]; prec=[]; add=[]; keyout=[]
    for b in loader:
        bdev={k:(v.to(DEVICE) if torch.is_tensor(v) else v) for k,v in b.items()}
        zs=model.spectrum(bdev['spec'],bdev['spec_mask'],bdev['spec_meta'])
        zc=model.consensus(bdev['cons'],bdev['cons_mask'],bdev['cons_meta'])
        zspec.append(zs.cpu().numpy()); zcons.append(zc.cpu().numpy())
        labels.extend(b['labels'].numpy().tolist())
        prec.extend(b['precursor_mz'].numpy().tolist()); add.extend(b['adduct'])
        keyout.extend(b['keys'])
    return np.concatenate(zspec),np.concatenate(zcons),np.asarray(labels),np.asarray(prec),np.asarray(add,dtype=object),keyout


candidate_keys=keys
z_mol_all,z_fp_all=encode_candidate_views(mvp,candidate_keys)
z_spec_val,z_cons_val,val_labels,val_prec,val_add,val_keys=encode_query_views(mvp,val_loader)
cand_mass=np.asarray([mass_by_key[k] for k in candidate_keys],dtype=np.float32)
mass_order=np.argsort(cand_mass)
sorted_cand_mass=cand_mass[mass_order]
key_to_cand=np.asarray(candidate_keys,dtype=object)


def retrieval_metrics(scores, true_positions):
    rr=[]; top1=top5=top25=0
    for s,pos in zip(scores,true_positions):
        order=np.argsort(-s)
        rank=np.where(order==pos)[0]
        r=int(rank[0]+1) if len(rank) else 10**9
        rr.append(1.0/r if r<=25 else 0.0)
        top1 += r<=1; top5 += r<=5; top25 += r<=25
    n=max(len(scores),1)
    return {'MRR@25':float(np.mean(rr)),'Top-1':top1/n,'Top-5':top5/n,'Top-25':top25/n}


all_scores=[]; true_positions=[]; cover=0; pool_sizes=[]; query_meta=[]
for qi,key in enumerate(val_keys):
    shift=ADDUCT_SHIFT.get(str(val_add[qi]))
    if shift is None: continue
    neutral=float(val_prec[qi])-shift
    tol=max(0.01,neutral*20e-6)
    left=np.searchsorted(sorted_cand_mass,neutral-tol,side='left')
    right=np.searchsorted(sorted_cand_mass,neutral+tol,side='right')
    idx=mass_order[left:right]
    if len(idx)==0: continue
    cover+=1; pool_sizes.append(len(idx))
    sm=(z_spec_val[qi] @ z_mol_all[idx].T + z_spec_val[qi] @ z_fp_all[idx].T +
        z_cons_val[qi] @ z_mol_all[idx].T + z_cons_val[qi] @ z_fp_all[idx].T)/4.0
    true_key=key
    pos=np.where(key_to_cand[idx]==true_key)[0]
    if len(pos)==0: continue
    all_scores.append(sm); true_positions.append(int(idx[pos[0]]))
    query_meta.append((qi,idx,sm,true_key))

# Convert global candidate position to local within each mass-window candidate list.
local_scores=[]; local_true=[]
for qi,idx,sm,key in query_meta:
    pos=np.where(key_to_cand[idx]==key)[0]
    if len(pos): local_scores.append(sm); local_true.append(int(pos[0]))

mvp_metrics=retrieval_metrics(local_scores,local_true)
print('MVP hybrid retrieval evaluation')
print('Evaluated molecules:',len(local_scores))
print('Mass-window coverage:',cover,'/',len(val_keys))
print('Median candidate pool size:',float(np.median(pool_sizes)) if pool_sizes else np.nan)
for k,v in mvp_metrics.items(): print(f'{k}: {v:.4f}')

# %% [markdown] Cell 23
# ## 11. Optional: use diffusion denoising loss to rerank the top MVP candidates
#
# The graph diffusion model can also score a proposed molecular graph: corrupt some of its bonds, ask the conditional denoiser to reconstruct them from the query spectrum/consensus and formula, and use negative reconstruction loss as a compatibility score.
#
# This is computationally more expensive, so the default evaluates a limited number of validation molecules and only reranks the top candidates proposed by MVP. Keep this as an ablation, not the primary metric.

# %% Code cell 24
DIFFUSION_RERANK_QUERIES=200
DIFFUSION_RERANK_TOPN=50
DIFFUSION_MASK_RATIO=0.45
DIFFUSION_FUSION_WEIGHT=0.5


def graph_batch_dense(graphs,device=DEVICE):
    B=len(graphs); nt=torch.zeros((B,MAX_NODES),dtype=torch.long,device=device)
    nm=torch.zeros((B,MAX_NODES),dtype=torch.bool,device=device)
    bt=torch.zeros((B,MAX_NODES,MAX_NODES),dtype=torch.long,device=device)
    for i,g in enumerate(graphs):
        n=g['n_nodes']; nt[i,:n]=torch.tensor(g['atom_class'],dtype=torch.long,device=device)
        nm[i,:n]=True; bt[i,:n,:n]=torch.tensor(g['bond_mat'],dtype=torch.long,device=device)
    return nt,nm,bt


@torch.no_grad()
def diffusion_candidate_scores(query_zs,query_zc,query_formula,graph_keys,seed=SEED):
    diff_decoder.eval()
    result=np.full(len(graph_keys),-1e6,dtype=np.float32)
    eligible_idx=[i for i,k in enumerate(graph_keys) if graph_by_key[k]['n_nodes']<=MAX_NODES]
    rng=np.random.default_rng(seed)
    for st in range(0,len(eligible_idx),16):
        locs=eligible_idx[st:st+16]
        ks=[graph_keys[i] for i in locs]
        graphs=[graph_by_key[k] for k in ks]
        nt,nm,bt=graph_batch_dense(graphs)
        B,N=bt.shape[:2]
        valid=upper_pair_mask(nm)
        rand=torch.tensor(rng.random((B,N,N)),dtype=torch.float32,device=DEVICE)
        masked=(rand<DIFFUSION_MASK_RATIO) & valid
        for i in range(B):
            if valid[i].any() and not masked[i].any():
                p=torch.nonzero(valid[i],as_tuple=False)[0]; masked[i,p[0],p[1]]=True
        masked_sym=masked | masked.transpose(1,2)
        noisy=bt.clone(); noisy[masked_sym]=MASK_BOND
        zs=query_zs.expand(B,-1); zc=query_zc.expand(B,-1); f=query_formula.expand(B,-1)
        t=torch.full((B,),max(1,int(DIFFUSION_MASK_RATIO*DIFFUSION_STEPS)),dtype=torch.long,device=DEVICE)
        logits=diff_decoder(nt,noisy,nm,zs,zc,f,t)
        for j,global_i in enumerate(locs):
            m=masked[j]
            if m.any():
                lp=F.log_softmax(logits[j][m],dim=-1)
                tg=bt[j][m]
                result[global_i]=float(lp.gather(1,tg[:,None]).mean().cpu())
    return result


# Rerank only a compact subset to keep runtime reasonable.
rerank_rows=[]
for qidx,(qi,idx,sm,true_key) in enumerate(query_meta[:DIFFUSION_RERANK_QUERIES]):
    top_local=np.argsort(-sm)[:min(DIFFUSION_RERANK_TOPN,len(idx))]
    candidate_idx=idx[top_local]
    ckeys=key_to_cand[candidate_idx].tolist()
    # Formula head uses only spectrum views; no ground-truth formula is supplied here.
    zs=torch.tensor(z_spec_val[qi:qi+1],dtype=torch.float32,device=DEVICE)
    zc=torch.tensor(z_cons_val[qi:qi+1],dtype=torch.float32,device=DEVICE)
    with torch.no_grad():
        fpred=mvp.formula_head(torch.cat([zs,zc],dim=-1)).clamp_min(0)
    dscore=diffusion_candidate_scores(zs,zc,fpred,ckeys,seed=SEED+qidx)
    base=sm[top_local]
    base_z=(base-base.mean())/(base.std()+1e-6)
    diff_z=(dscore-dscore.mean())/(dscore.std()+1e-6)
    fused=base_z+DIFFUSION_FUSION_WEIGHT*diff_z
    # Compute the baseline rank in the full mass-window pool. If the true candidate is
    # outside the top-N shortlist, diffusion cannot recover it and is counted as a miss.
    true_full=np.where(key_to_cand[idx]==true_key)[0]
    base_rank=int(np.where(np.argsort(-sm)==true_full[0])[0][0]+1) if len(true_full) else len(idx)+1
    hit=np.where(np.asarray(ckeys,dtype=object)==true_key)[0]
    if len(hit): rank=int(np.where(np.argsort(-fused)==hit[0])[0][0]+1)
    else: rank=len(ckeys)+1
    rerank_rows.append({'key':true_key,'base_rank':base_rank,'diffusion_rerank':rank,'n_reranked':len(ckeys)})

rerank_df=pd.DataFrame(rerank_rows)
if len(rerank_df):
    for name,col in [('MVP top-20','base_rank'),('MVP + diffusion','diffusion_rerank')]:
        rr=np.where(rerank_df[col].to_numpy()<=25,1.0/rerank_df[col].to_numpy(),0.0)
        print(name,'MRR@25=',round(float(rr.mean()),4),
              'Top-1=',round(float((rerank_df[col]<=1).mean()),4),
              'Top-5=',round(float((rerank_df[col]<=5).mean()),4),
              'Top-25=',round(float((rerank_df[col]<=25).mean()),4))
else:
    print('No diffusion reranking rows available. Check adduct coverage and mass-window candidates.')

# %% Code cell 25
# Top-10 accuracy from the existing diffusion reranking results

assert 'rerank_df' in globals(), "Run Section 11 first."

top10_accuracy = (
    rerank_df['diffusion_rerank'] <= 10
).mean()

print("Number of evaluated queries:", len(rerank_df))
print(f"Top-10 accuracy: {top10_accuracy:.4f}")

# %% [markdown] Cell 26
# ## 12. Optional graph sampling from a formula + spectral condition
#
# This is a compact reverse masked-diffusion sampler. It begins with all possible bonds masked and progressively reveals high-confidence bond categories. The resulting graph is sanitized with RDKit. Because graph generation is difficult, invalid samples are expected; report validity and formula consistency rather than assuming every output is chemically valid.

# %% Code cell 27
CLASS_TO_SYMBOL={v:Chem.GetPeriodicTable().GetElementSymbol(z) for v,z in CLASS_TO_Z.items()}
SYMBOL_TO_CLASS={v:k for k,v in CLASS_TO_SYMBOL.items()}


def formula_counts_to_node_classes(formula_counts):
    counts=np.rint(np.asarray(formula_counts)).astype(int)
    out=[]
    for el in ['C','N','O','P','S','F','Cl','Br','I','B','Si','Na','K']:
        c=max(0,int(counts[ELEMENTS.index(el)]))
        cls=SYMBOL_TO_CLASS.get(el)
        if cls is None and c: return None
        out.extend([cls]*c)
    if len(out)<2 or len(out)>MAX_NODES: return None
    return np.asarray(out,dtype=np.int64)


@torch.no_grad()
def sample_bond_matrix(node_classes,z_spec,z_cons,formula_counts,steps=DIFFUSION_STEPS):
    diff_decoder.eval()
    node_types=torch.zeros((1,MAX_NODES),dtype=torch.long,device=DEVICE)
    node_mask=torch.zeros((1,MAX_NODES),dtype=torch.bool,device=DEVICE)
    n=len(node_classes); node_types[0,:n]=torch.tensor(node_classes,dtype=torch.long,device=DEVICE); node_mask[0,:n]=True
    valid=upper_pair_mask(node_mask)
    noisy=torch.zeros((1,MAX_NODES,MAX_NODES),dtype=torch.long,device=DEVICE)
    valid_sym=valid | valid.transpose(1,2)
    noisy[valid_sym]=MASK_BOND
    formula=torch.tensor(np.asarray(formula_counts,dtype=np.float32).reshape(1,-1),device=DEVICE)
    remaining=steps
    for tval in range(steps,0,-1):
        t=torch.tensor([tval],dtype=torch.long,device=DEVICE)
        logits=diff_decoder(node_types,noisy,node_mask,z_spec,z_cons,formula,t)
        probs=torch.softmax(logits,dim=-1)
        masked=valid & (noisy==MASK_BOND)
        pos=torch.nonzero(masked[0],as_tuple=False)
        if len(pos)==0: break
        conf=probs[0,pos[:,0],pos[:,1]].max(-1).values
        reveal=max(1,int(math.ceil(len(pos)/remaining)))
        chosen=torch.topk(conf,k=min(reveal,len(pos))).indices
        for pi in pos[chosen].tolist():
            i,j=pi
            p=probs[0,i,j]
            bond=int(torch.multinomial(p,1).item())
            noisy[0,i,j]=bond; noisy[0,j,i]=bond
        remaining-=1
    return noisy[0,:n,:n].cpu().numpy()


def bond_matrix_to_smiles(node_classes,bond_mat):
    rw=Chem.RWMol()
    for cls in node_classes:
        z=CLASS_TO_Z.get(int(cls))
        if z is None: return None
        rw.AddAtom(Chem.Atom(int(z)))
    btmap={1:Chem.BondType.SINGLE,2:Chem.BondType.DOUBLE,3:Chem.BondType.TRIPLE,4:Chem.BondType.AROMATIC}
    n=len(node_classes)
    for i in range(n):
        for j in range(i+1,n):
            bt=int(bond_mat[i,j])
            if bt in btmap:
                try:
                    rw.AddBond(i,j,btmap[bt])
                    if bt==4:
                        rw.GetAtomWithIdx(i).SetIsAromatic(True)
                        rw.GetAtomWithIdx(j).SetIsAromatic(True)
                except Exception: return None
    mol=rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol,canonical=True)
    except Exception:
        return None

print('Graph diffusion sampler ready. For a first generation test, use a held-out query and compare predicted formula against the observed neutral mass before sampling.')

# %% [markdown] Cell 28
# ## 13. Save metrics, checkpoints and run metadata
#
# Use these outputs to compare the hybrid with the earlier GNN V4 and MIST-Lite experiments. The validation split and candidate-generation settings should be held constant before interpreting score differences.

# %% Code cell 29
results={
    'model':'MVP x DiffMS-inspired hybrid prototype',
    'seed':SEED,
    'n_molecules':int(len(keys)),
    'n_train_molecules':int(len(train_idx)),
    'n_validation_molecules':int(len(val_idx)),
    'max_spectra_per_molecule':MAX_SPECTRA_PER_MOL,
    'molecules_with_multi_spectrum_consensus':int(consensus_multi_count),
    'mvp_retrieval':mvp_metrics,
    'formula_exact_accuracy':formula_exact_acc,
    'formula_mean_absolute_element_count_error':formula_mean_abs,
    'diffusion_rerank_n':int(len(rerank_df)),
    'mvp_history':mvp_history,
    'checkpoints':{'mvp':MVP_CKPT,'hybrid':HYBRID_CKPT},
    'limitations':[
        'Prototype uses compact masked categorical edge diffusion, not full DiGress/DiffMS.',
        'Graph diffusion decoder is formula-conditioned; test formula is predicted by an auxiliary head.',
        'MVP consensus is built from at most two same-adduct/same-mode spectra per molecule.',
        'Structures above MAX_NODES are excluded from the diffusion decoder but retained where possible for contrastive encoders.'
    ]
}
with open(os.path.join(OUT_DIR,'mvp_diffms_hybrid_results.json'),'w') as f:
    json.dump(results,f,indent=2)
if len(rerank_df): rerank_df.to_csv(os.path.join(OUT_DIR,'diffusion_rerank_validation.csv'),index=False)
print(json.dumps(results,indent=2)[:12000])

# %% [markdown] Cell 30
# ## 14. Interpretation and limitations
#
# This experiment combines the **four-view training objective** from MVP with a **formula-conditioned graph denoising decoder** inspired by DiffMS.
#
# ### What is implemented
# - Molecular graph encoder.
# - Molecular Morgan fingerprint encoder.
# - Individual spectrum encoder.
# - Consensus spectrum encoder built from repeated spectra with the same adduct and ionization mode.
# - All six pairwise symmetric contrastive losses.
# - Auxiliary molecular-formula prediction head because the CASMI test file does not include formula labels.
# - Conditional discrete bond-mask diffusion decoder.
# - Mass-window retrieval using the learned cross-view embeddings.
# - Optional denoising-based candidate reranking and graph sampling.
#
# ### What is not a faithful reproduction
# - The full MVP architecture and exact data curation/consensus construction are not reproduced line-by-line.
# - The decoder is a lightweight masked-edge diffusion model, not the official DiffMS DiGress implementation.
# - It does not include DiffMS's exact spectral peak-formula / neutral-loss encoder, decoder pretraining corpus, or all graph constraints.
# - The formula head is a CASMI-specific adaptation. Its exact formula accuracy must be reported; if it is weak, formula prediction becomes the bottleneck.
# - This is a prototype for testing the hybrid research idea, not a validated competition submission.
#
# ### What to compare in a report
# 1. GNN V4 versus MVP four-view retrieval: MRR@25 and Top-k accuracy.
# 2. MVP four-view retrieval versus MVP + diffusion reranking on the same validation molecules.
# 3. Formula exact-match accuracy and formula mass consistency.
# 4. For generated graphs: validity, uniqueness, exact-formula rate, and exact-structure recovery.
#
# Do not claim that this hybrid is novel without a broader literature search. The combination is a plausible research contribution, but novelty must be established against related multiview, graph-diffusion, and spectrum-to-structure work.

# %% Code cell 31
import os
from pathlib import Path

print("Session directory:", os.getcwd())

checkpoint_names = [
    "mvp_diffms_hybrid.pt",
    "mvp_four_view_encoder.pt",
    "mvp_diffms_hybrid_results.json",
    "diffusion_rerank_validation.csv"
]

for name in checkpoint_names:
    base_dir = MODEL_DIR if name.endswith('.pt') else OUT_DIR
    path = Path(base_dir) / name

    if path.exists():
        print(
            f"FOUND: {name} "
            f"({path.stat().st_size / 1024**2:.2f} MB)"
        )
    else:
        print(f"MISSING: {name}")

print("\nOther model checkpoints:")

for path in Path(MODEL_DIR).rglob("*.pt"):
    print(path)
