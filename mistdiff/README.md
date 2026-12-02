# MIST-Diff

Structure A with our fingerprint head replaced by a pretrained MIST fingerprint (Goldman 2023, checkpoints released with DiffMS). Everything else stays the same: our peak encoder, set encoder and adapters are kept, so the decoder still gets the peak tokens.

## Why we did this
The oracle test in `../structure_a/` showed the decoder works when it gets a good fingerprint (0% to 35.7% top-1). Our own fingerprint matched the truth at Tanimoto ~0.24, MIST's reaches ~0.44. So we fixed the input instead of the decoder.

## What's here
- `models/casmi_mistdiff_hpc.ipynb`: model and eval, HPC version.
- `models/mist_fingerprint_cell.py`: the MIST step. Labels each peak with a sub-formula, runs MIST on every spectrum, averages over the molecule's spectra and folds 4096 bits down to 2048.
- `scripts/run_mist.slurm`: Slurm job.
- `results/b3E_full_aligned_full/` and `results/b3F_no_adapters_full_ownfp/`: B3's shared split, 280 test molecules, MIST fingerprint. Heads up: despite the `ownfp` in the second folder's name, it uses MIST's fingerprint (see `b3_mist_check.json`, Tanimoto 0.439). We left the name as is so it matches the HPC output.
- `results/mistC_no_adapters_full/` and `results/mistD_full_aligned_course/`: earlier runs on the course split (about 196 molecules).

## Results (shared split, 280 test molecules)
| Variant | Top-1 | Top-10 | Max Tanimoto@10 | MCES@1 (lower is better) | Validity |
|---|---|---|---|---|---|
| no adapters + MIST | 1.1% | 3.2% | 0.295 | 10.91 | 20.3% |
| full + MIST (this is MIST-Diff) | 1.1% | 2.1% | 0.272 | 11.94 | 15.3% |
| full_aligned + MIST | 0.7% | 2.1% | 0.277 | 11.93 | 16.2% |

## Known issues
- The adapters did not beat the no-adapters variant on top-10, so the fingerprint is what actually helped.
- We also tried a fragment-supervised atom-peak alignment loss. It learned a real alignment (0.49 vs 0.33 for chance) but did not improve generation, so we dropped it.
- Only a handful of molecules are correct, so none of the differences are statistically solid.
