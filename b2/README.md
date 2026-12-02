# B2 – MVP + DiffMS-Inspired Hybrid

## 1. Model Overview

B2 implements a hybrid molecule-identification approach combining multi-view contrastive learning inspired by MVP with a conditional graph diffusion decoder inspired by DiffMS.

The model uses molecular structures and mass-spectral information to learn representations for candidate retrieval and structure refinement.

## 2. Original Baseline

The approach is inspired by:

- MVP: Multi-view molecular representation learning.
- DiffMS: Diffusion-based molecular structure generation from tandem mass spectra.
- DiGress: Discrete graph diffusion.

This implementation is a research prototype inspired by these methods, not a full reimplementation of the original models.

## 3. Architecture and Methodology

See:

- `models/casmi-2026-mvp-diffms-hybrid-HPC-20epochs.py`
- `models/casmi-2026-mvp-diffms-hybrid-prototype.py`

The MVP-inspired component uses four views:

- Molecular graph
- Morgan fingerprint
- Individual MS/MS spectrum
- Consensus spectrum

It uses six pairwise symmetric contrastive losses and an auxiliary molecular formula prediction head.

The DiffMS-inspired component uses a conditional discrete graph denoising decoder. Candidate retrieval uses aligned embeddings and mass filtering, with an optional diffusion-based reranking stage.

## 4. Modifications and Improvements

The implementation combines multi-view contrastive retrieval with a graph denoising component.

The HPC version adapts the hybrid implementation for training on the Plaksha HPC environment.

The prototype uses compact masked categorical edge diffusion rather than the full DiGress/DiffMS formulation.

## 5. Important Design Decisions

- Consensus spectra are constructed using at most two same-adduct, same-mode spectra per molecule.
- An auxiliary formula prediction head is used because molecular formula is unavailable in the test data.
- Structures exceeding `MAX_NODES` are excluded from the diffusion decoder where necessary, while being retained where possible for contrastive encoding.
- Diffusion reranking is evaluated separately from the initial MVP retrieval.

## 6. Hyperparameters and Configurations

See the configuration and hyperparameter sections in the Python implementations.

The recorded experiment uses seed 2026 and six training epochs in the results JSON. The HPC training script is configured separately.

## 7. Training and Inference Instructions

The HPC job is defined in:

- `scripts/run_casmi26.slurm`

The training and inference implementation is available in the Python files under `models/`.

## 8. Results

The recorded MVP retrieval results are available in:

- `results/mvp_diffms_hybrid_results.json`
- `results/diffusion_rerank_validation.csv`

Recorded MVP retrieval performance:

| Metric | Result |
|---|---:|
| MRR@25 | 0.2693 |
| Top-1 | 15.38% |
| Top-5 | 39.80% |
| Top-25 | 70.40% |
| Formula exact accuracy | 0.0474% |
| Mean absolute element-count error | 0.7391 |

The diffusion reranking validation results are reported separately in the accompanying CSV.

## 9. Limitations

- The implementation uses compact masked categorical edge diffusion, not the full DiGress/DiffMS architecture.
- The graph diffusion decoder is formula-conditioned; test-time formula information is predicted using an auxiliary head.
- Consensus spectra use at most two spectra per molecule with matching adduct and acquisition mode.
- Structures above `MAX_NODES` are excluded from the diffusion decoder but retained where possible for contrastive encoders.
- The implementation is a research prototype and does not reproduce every component of the original MVP or DiffMS methods.

## 10. References

- MVP: https://doi.org/10.1021/acs.analchem.5c05675
- DiffMS: https://proceedings.mlr.press/v267/bohde25a.html
- DiGress: https://arxiv.org/abs/2209.14734
