# CASMI26 – Team GitHub Repository Guidelines

## 1. Purpose of this repository

This repository contains the code, experiments, documentation and results for our CASMI26 molecule identification project.

The objective is to maintain one organized, reproducible repository where every team member can:
- Understand how each model was implemented.
- Review the design decisions behind each approach.
- Reproduce experiments where possible.
- Compare B1, B2 and B3 fairly.
- Understand how the individual models contribute to the final integrated solution.

**Important:** GitHub is our source-code and documentation repository, not a storage location for large datasets, checkpoints or temporary experiment files.

---

## 2. Directory structure

Everyone must follow the directory structure below.

```text
casmi-dl-project/
│
├── README.md
├── .gitignore
│
├── main/
│   ├── README.md
│   ├── main_pipeline.py
│   ├── final_evaluation.py
│   ├── configs/
│   ├── results/
│   └── docs/
│
├── b1/
│   ├── README.md
│   ├── baseline/
│   ├── models/
│   ├── scripts/
│   ├── utils/
│   ├── configs/
│   ├── results/
│   └── docs/
│
├── b2/
│   ├── README.md
│   ├── baseline/
│   ├── models/
│   ├── scripts/
│   ├── utils/
│   ├── configs/
│   ├── results/
│   └── docs/
│
├── b3/
│   ├── README.md
│   ├── baseline/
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

### Folder responsibilities

| Folder | Purpose |
|---|---|
| `main/` | Final integrated pipeline, overall evaluation and comparison of models |
| `b1/` | All Baseline 1 implementations and experiments |
| `b2/` | All Baseline 2 implementations and experiments |
| `b3/` | All Baseline 3 implementations and experiments |
| `references/` | Research papers, citations and technical references |

### Inside each model folder

- `baseline/` – Original baseline implementation.
- `models/` – Model architecture, training and inference implementations.
- `scripts/` – Execution scripts, experiment launchers and Slurm scripts.
- `utils/` – Preprocessing, evaluation and other model-specific helper functions.
- `configs/` – Hyperparameters, experiment settings and configuration files.
- `results/` – Final metrics, prediction summaries, tables and plots.
- `docs/` – Methodology, design decisions, limitations and implementation notes.
- `README.md` – Explanation of the model and instructions for reproducing its experiments.

Each model maintains its own utilities. B1, B2 and B3 should not depend on another model's internal utility files unless explicitly agreed upon.

---

## 3. What MUST be pushed to GitHub

Every model owner is responsible for uploading the following:

### A. Source code
- Python implementation files (`.py`).
- Model architecture and inference code.
- Training and evaluation code.
- Preprocessing and candidate-generation code.
- Important helper functions.

### B. Experiment scripts
- Shell scripts (`.sh`).
- SLURM job submission scripts.
- Commands or scripts required to reproduce experiments.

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

### E. Documentation

Every model owner MUST provide documentation explaining:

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

## 4. What MUST NOT be pushed

The following files should remain outside normal Git commits.

| File type | Reason |
|---|---|
| Raw competition datasets | Large files and potential data-sharing restrictions |
| Processed datasets | Usually reproducible and potentially large |
| Model checkpoints (`.pt`, `.pth`, `.ckpt`) | Large trained weights |
| Large pickle files (`.pkl`) | Intermediate cached objects and predictions |
| NumPy arrays (`.npy`, `.npz`) | Often large intermediate data |
| HPC logs | Temporary and generally unnecessary |
| Virtual environments | Machine-specific dependencies |
| Kaggle API tokens | Sensitive credentials |
| SSH private keys | Sensitive authentication credentials |
| `.env` files | May contain secrets |
| Large `.zip`, `.tar` and `.tar.gz` archives | Not appropriate for normal source-code commits |

**Important:** Not uploading these files does not mean deleting them. Keep necessary datasets, checkpoints and intermediate files in appropriate HPC storage.

If a particular large file is genuinely necessary for reproducibility, discuss it with the team before choosing an appropriate storage solution.

---

## 5. Results reporting convention

All three model owners should report their final results in a consistent format.

Recommended metrics table:

| Model | Top-1 Accuracy | Top-10 Accuracy | Tanimoto@1 | Other metrics |
|---|---|---|---|---|
| B1 | | | | |
| B2 | | | | |
| B3 | | | | |

Where applicable, include:
- Number of molecules evaluated.
- Validation/test split used.
- Candidate generation settings.
- Formula constraint settings.
- Evaluation methodology.
- Whether results are from the baseline or an improved model.

Do not report results from different splits as if they were directly comparable.

Each model's `results/` folder should contain its final summary metrics and, where possible, per-molecule prediction outcomes.

---

## 6. Git collaboration rules

Since multiple people will be working on the same repository, follow these rules.

### Before starting work

Always synchronize with the latest repository version:

```bash
git pull origin main
```

### Work on your own branch

Use separate branches for substantial changes.

Examples:

```bash
git checkout -b b1/implementation
git checkout -b b2/implementation
git checkout -b b3/implementation
```

### Before committing

Check which files are being uploaded:

```bash
git status
```

Stage only the files you intend to upload:

```bash
git add b3/
```

Replace `b3/` with your own folder or specific files.

Commit your changes with a meaningful message:

```bash
git commit -m "Add B3 baseline implementation and results"
```

Push your branch:

```bash
git push -u origin b3/implementation
```

Then create a Pull Request on GitHub to merge the changes into `main`.

### Important rules

- Do not push directly to `main` unless the team explicitly agrees.
- Do not overwrite another person's files without discussion.
- Do not commit large files or credentials.
- Do not upload incomplete or unverified results as final results.
- Pull the latest changes before beginning new work.
- Resolve merge conflicts carefully; never blindly overwrite another person's work.
- Use descriptive commit messages.

---

## 7. README requirements for every model

Each model's individual README should contain:

```text
1. Model Overview
2. Original Baseline
3. Architecture and Methodology
4. Modifications and Improvements
5. Important Design Decisions
6. Hyperparameters and Configurations
7. Training and Inference Instructions
8. Results and Comparisons
9. Limitations
10. References
```

This is particularly important for the final presentation, where team members may be asked to explain implementation details and justify specific decisions.

---

## 8. Final responsibility allocation

| Responsibility | Owner |
|---|---|
| B1 implementation and documentation | B1 owner |
| B2 implementation and documentation | B2 owner |
| B3 implementation and documentation | B3 owner |
| Main integration and final pipeline | Main integration team |
| Final model comparison | Main integration team |
| Root README and repository organization | Agreed team maintainers |

Each owner is responsible for ensuring their folder is complete, understandable and properly documented.

---

## 9. Final principle

**If a file helps someone understand, reproduce, inspect or evaluate our work, it probably belongs in GitHub.**

**If a file is a large dataset, trained checkpoint, temporary intermediate or sensitive credential, it probably does not.**

Our goal is to maintain a clean, organized and technically explainable repository that represents the complete work of the CASMI26 team.
