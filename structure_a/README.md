# Structure A

Our own model for the CASMI molecule ID task: we build the spectrum encoder ourselves and plug it into a pretrained DiffMS graph decoder.

## How it works
- A transformer encodes each spectrum's peaks, and a set encoder combines all the spectra of one molecule.
- A head predicts a 2048-bit fingerprint.
- The fingerprint and the peak tokens condition the DiffMS decoder through gated cross-attention adapters. The decoder itself stays frozen, only the adapters are trained.

Training is in two stages:
1. Stage A: BCE loss on the fingerprint plus an InfoNCE loss, using isomers with the same formula as negatives.
2. Stage B: DiffMS's own denoising loss, adapters only.

Ideas borrowed from DiffMS (Bohde 2025), Spec2Mol/DeniMS (set encoding), JESTR (isomer negatives) and Flamingo/MADGEN (gated cross-attention).

## What's here
- `models/casmi_structure_a_hpc.ipynb`: model, training and eval, adapted to run on the Plaksha HPC.
- `models/casmi_structure_a_kaggle_original.ipynb`: the first Kaggle version, kept for reference.
- `scripts/`: Slurm job, HPC setup, oracle and guard helpers. `setup_hpc.sh` needs your own Kaggle token as an env variable, nothing is stored in the repo.
- `results/jobA_oracle_no_adapters/`: oracle run (true fingerprint fed to the decoder) and the no-adapters run.
- `results/jobB_random_negatives_no_set_encoder/`: two ablations (random negatives, no set encoder).

## Results
These runs are on the course split (about 196 test molecules) with our own fingerprint, and top-1 is 0%. When we give the decoder the true fingerprint instead (the oracle run), top-1 goes to 35.7% and top-10 to 56.6%. So the decoder is fine and our fingerprint predictor was the weak part (Tanimoto to the truth around 0.24). That is why `../mistdiff/` swaps in MIST's fingerprint.

## Known issues
- Fingerprint predictor is weak, see above.
- Numbers here are small-sample, so treat differences between ablations with care.
