# CASMI26 – Team Repository

## 1. Project Overview

This repository contains the implementations, experiments, documentation and evaluation results of our CASMI26 molecule identification project.

Our objective is to identify molecules from mass spectrometry data using different machine learning approaches, compare their performance and investigate alternative methods for molecular structure identification.

The repository is organized by individual model. Each model has its own directory containing its implementation, execution scripts, configurations, results and documentation.

**GitHub is our source-code, documentation and experiment-summary repository, not a storage location for large datasets, model checkpoints or temporary HPC files.**

---

## 2. Repository Directory Structure

```text
casmi-dl-project/
│
├── README.md
├── .gitignore
│
├── b1_smiles_transformer/
│   ├── README.md
│   ├── baseline/
│   ├── models/
│   ├── scripts/
│   ├── utils/
│   ├── configs/
│   ├── results/
│   └── docs/
│
├── b3_mist_molforge/
│   ├── README.md
│   ├── baseline/
│   ├── models/
│   ├── scripts/
│   ├── utils/
│   ├── configs/
│   ├── results/
│   └── docs/
│
├── conforge/
│   ├── README.md
│   ├── models/
│   ├── scripts/
│   ├── utils/
│   ├── configs/
│   ├── results/
│   └── docs/
│
├── mistdiff/
│   ├── README.md
│   ├── models/
│   ├── scripts/
│   ├── utils/
│   ├── configs/
│   ├── results/
│   └── docs/
│
├── mvp_diffms/
│   ├── README.md
│   ├── models/
│   ├── scripts/
│   ├── utils/
│   ├── configs/
│   ├── results/
│   └── docs/
│
└── references/
    ├── research_papers/
    └── technical_references.md
```

*Note: The directory structure represents the intended organization. Individual folders can be expanded as the corresponding model implementations and documentation become available.*

### Folder responsibilities

| Folder | Purpose |
|---|---|
| `b1_smiles_transformer/` | B1 – SMILES Transformer (MassSpecGym) |
| `b3_mist_molforge/` | Original B3 – MIST + MolForge baseline |
| `conforge/` | ConForge – B3 with inference-time adaptations |
| `mistdiff/` | MIST-Diff – Structure A + MIST |
| `mvp_diffms/` | MVP + DiffMS – Contrastive encoder and diffusion decoder |
| `references/` | Research papers, citations and technical references |

There is no central `main/` folder. Each model is maintained independently, and the repository root serves as the shared project entry point.

---

## 3. Standard Structure Inside Each Model Folder

Each model owner should follow the same folder convention.

| Subfolder | Contents |
|---|---|
| `baseline/` | Original baseline implementation, where applicable |
| `models/` | Model architecture, training and inference code |
| `scripts/` | Execution scripts, experiment launchers and Slurm scripts |
| `utils/` | Model-specific preprocessing, evaluation and helper functions |
| `configs/` | Hyperparameters, model settings and experiment configurations |
| `results/` | Metrics CSVs, JSON summaries, prediction tables and plots |
| `docs/` | Methodology, design decisions, limitations and implementation notes |
| `README.md` | Model overview and reproduction instructions |

Each model maintains its own utilities. Changes to one model's preprocessing or evaluation code should not unintentionally affect another model.

---

## 4. What MUST Be Uploaded to GitHub

Every model owner is responsible for uploading the following.

### A. Source code

- Python implementation files (`.py`).
- Model architecture and inference code.
- Training and evaluation code.
- Preprocessing and candidate-generation code.
- Important helper functions.

### B. Experiment scripts

- Shell scripts (`.sh`).
- SLURM job submission scripts.
- Commands required to reproduce experiments.
- Environment setup instructions.

### C. Configuration files

- Hyperparameters.
- Model settings.
- Beam-search settings.
- Fingerprint sampling parameters.
- Formula constraints.
- Ranking weights.
- Other important experimental choices.

### D. Results

- Final metrics in CSV or JSON format.
- Model comparison tables.
- Useful plots and visualizations.
- Small per-molecule prediction CSVs, provided sharing is permitted.
- Validation and test performance summaries.
- Evaluation split descriptions and configuration summaries.

### E. Documentation

Every model owner MUST document:

1. What the model does.
2. Which baseline or research work it is based on.
3. What modifications were made.
4. Why specific architectural or methodological decisions were taken.
5. Important hyperparameters and their purpose.
6. Training and inference procedure.
7. Final results.
8. Limitations and known issues.

The repository should allow another team member to understand the implementation without having to ask the original author about every decision.

---

## 5. What MUST NOT Be Uploaded

The following files should remain outside normal Git commits.

| File type | Reason |
|---|---|
| Raw competition datasets | Large files and possible data-sharing restrictions |
| Processed datasets | Usually reproducible and potentially large |
| Model checkpoints (`.pt`, `.pth`, `.ckpt`) | Large trained weights |
| Large pickle files (`.pkl`) | Intermediate cached objects and predictions |
| NumPy arrays (`.npy`, `.npz`) | Often large intermediate data |
| HPC logs | Temporary execution output |
| Virtual environments | Machine-specific dependencies |
| Kaggle API tokens | Sensitive credentials |
| SSH private keys | Authentication credentials |
| `.env` files | May contain secrets |
| Large `.zip`, `.tar` and `.tar.gz` archives | Not appropriate for normal source-code commits |

Not uploading these files does not mean deleting them. Necessary datasets, checkpoints and intermediate files should be retained in appropriate HPC storage.

If a large artifact is essential for reproducibility, discuss an appropriate storage solution with the team.

---

## 6. Model Results and Performance Comparison

The following table summarizes the currently reported model results.

| Model | Evaluation | Top-1 | Top-10 | MRR | Max Tan.@10 | MCES@1 ↓ |
|---|---|---:|---:|---:|---:|---:|
| B1 – SMILES Transformer | Own split | 3.1% | 7.3% | 0.047 | 0.46 | 10.28 |
| B3 – MIST + MolForge | Shared split | 2.3% | 5.0% | 0.036 | 0.43 | 13.79 |
| ConForge (B3 + adaptations) | Shared split | 3.0% | 6.3% | 0.045 | 0.37 | 10.73 |
| MIST-Diff (Structure A + MIST) | Shared split | 1.1% | 2.1% | 0.014 | 0.27 | 11.94 |
| MVP + DiffMS (diffusion rerank) | Own split, retrieval | — | — | 0.317 | — | — |

### Important evaluation notes

- B1 uses its own evaluation split.
- B3, ConForge and MIST-Diff use the shared evaluation split.
- MVP + DiffMS uses its own split and a retrieval-based evaluation.
- Results from different evaluation splits or evaluation protocols should not be treated as directly comparable.
- Top-1, Top-10, MRR, Max Tanimoto@10 and MCES@1 should be interpreted according to their respective evaluation definitions.
- Lower MCES@1 is better.

The MVP + DiffMS retrieval experiment also reported:
- Top-1: 18.0%
- Top-10: 61.5%
- MRR: 0.317

These figures belong to its separate retrieval evaluation and should not be combined with the shared-split comparison above.

---

## 7. Git Collaboration Rules

Since multiple people are contributing to the same repository, everyone must follow these rules.

### Before starting work

Synchronize with the latest repository version:

```bash
git pull origin main
```

### Work on your own branch

Use separate branches for substantial changes.

Examples:

```bash
git checkout -b conforge/implementation
git checkout -b mistdiff/implementation
git checkout -b mvp-diffms/implementation
```

### Before committing

Check which files are being uploaded:

```bash
git status
```

Stage only your own intended files:

```bash
git add conforge/
```

Replace `conforge/` with your model folder or specific files.

Commit with a meaningful message:

```bash
git commit -m "Add ConForge implementation and results"
```

Push your branch:

```bash
git push -u origin conforge/implementation
```

Then create a Pull Request on GitHub for review and merging into `main`.

### Important rules

- Do not push directly to `main` unless explicitly agreed by the team.
- Do not overwrite another person's files without discussion.
- Do not commit large files or credentials.
- Do not upload incomplete or unverified results as final results.
- Pull the latest changes before beginning new work.
- Resolve merge conflicts carefully.
- Use descriptive commit messages.
- Keep model-specific code inside its corresponding model directory.

---

## 8. README Requirements for Every Model

Each model's individual README should contain:

```text
1. Model Overview
2. Original Baseline / Research Background
3. Architecture and Methodology
4. Modifications and Improvements
5. Important Design Decisions
6. Hyperparameters and Configurations
7. Training and Inference Instructions
8. Evaluation Methodology
9. Results and Comparisons
10. Limitations
11. References
```

This is particularly important for the final presentation, where team members may be asked to explain implementation details and justify specific decisions.

---

## 9. Final Responsibility Allocation

| Responsibility | Owner |
|---|---|
| B1 implementation and documentation | B1 owner |
| B3 baseline implementation and documentation | B3 baseline owner |
| ConForge implementation and documentation | ConForge owner |
| MIST-Diff implementation and documentation | MIST-Diff owner |
| MVP + DiffMS implementation and documentation | MVP + DiffMS owner |
| Overall results comparison | Team |
| Root README and repository organization | Agreed team maintainers |

Each model owner is responsible for ensuring their folder is complete, understandable and properly documented.

---

## 10. Final Principle

**If a file helps someone understand, reproduce, inspect or evaluate our work, it probably belongs in GitHub.**

**If a file is a large dataset, trained checkpoint, temporary intermediate or sensitive credential, it probably does not.**

Our goal is to maintain a clean, organized and technically explainable repository that represents the complete work of the CASMI26 team.
