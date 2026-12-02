# B1 – SMILES Transformer

## 1. Model Overview
B1 implements a SMILES Transformer approach for molecule identification from mass spectra.

## 2. Original Baseline
Document the original baseline and the research work on which this implementation is based.

## 3. Architecture and Methodology
See:
- `models/b1_smiles_transformer.py`
- `models/b1_smiles_transformer_extended_eval.py`

## 4. Modifications and Improvements
The extended evaluation implementation includes additional evaluation options, Tanimoto@1 scoring, and evaluation using custom InChIKey14 lists.

## 5. Important Design Decisions
Document the reasoning behind model architecture, candidate generation, ranking, and evaluation choices.

## 6. Hyperparameters and Configurations
See the configuration section in the Python implementation.

## 7. Training and Inference Instructions
The HPC training job is defined in `scripts/run_b1.slurm`.

## 8. Results
See `results/b1_smiles_transformer_results.json` and the accompanying CSV files.

## 9. Limitations
Document known limitations and unresolved issues.

## 10. References
Add the relevant research papers and references.
