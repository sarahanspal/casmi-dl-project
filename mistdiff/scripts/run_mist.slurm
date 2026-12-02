#!/bin/bash
# ============================================================================
# CASMI Structure A + pretrained MIST fingerprints (option A: no retraining on MIST).
# Submit TWO jobs:
#   sbatch --account=courses --qos=course  --export=ALL,JOB_SET=C run_mist.slurm
#   sbatch --account=general --qos=general --export=ALL,JOB_SET=D run_mist.slurm
# Job C: no_adapters + full        Job D: full_aligned
# If a job stops, submit the SAME line again: it continues from its checkpoints.
# ============================================================================
#SBATCH --job-name=mist
#SBATCH --partition=rtx
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd ~/CASMI26

module load python
source ~/envs/casmi26/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

if [ "$JOB_SET" == "C" ]; then
    NAME="mistC_no_adapters_full"
    VARIANTS='["no_adapters", "full"]'
else
    NAME="mistD_full_aligned"
    VARIANTS='["full_aligned"]'
fi
OUT="$HOME/CASMI26/results/$NAME"
mkdir -p "$OUT/checkpoints"

# reuse the Stage A encoder (and the no_adapters Stage B) trained tonight -> same models as before, only the fingerprint changes
OLD="$HOME/CASMI26/results/jobA_oracle_no_adapters/checkpoints"
cp -n "$OLD/stageA_set1_iso1.pt" "$OUT/checkpoints/"
if [ "$JOB_SET" == "C" ]; then cp -n "$OLD/stageB_no_adapters.pt" "$OUT/checkpoints/"; fi

cat > "$OUT/overrides.json" <<JSON
{
  "TRAIN_PARQUET": "/scratch/$USER/casmi_data/train.parquet",
  "DIFFMS_REPO_DIR": "$HOME/CASMI26/DiffMS",
  "DIFFMS_DECODER_CKPT": "$HOME/CASMI26/models/diffms/decoder.ckpt",
  "OUTPUT_DIR": "$OUT",
  "VARIANTS_TO_RUN": $VARIANTS,
  "RUN_ORACLE": false,
  "SAMPLING_STEPS": 500,
  "USE_MIST": true,
  "MIST_CHECKPOINTS": {"aug": "/scratch/$USER/mist/mist_msg_aug.ckpt", "noaug": "/scratch/$USER/mist/mist_msg_noaug.ckpt"}
}
JSON

echo "Job $SLURM_JOB_ID ($NAME) on $(hostname), started $(date)"
nvidia-smi -L
python -c "import torch; print('PyTorch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"

export CFG_OVERRIDES_JSON="$OUT/overrides.json"
jupyter nbconvert --to notebook --execute casmi_hpc_mist.ipynb \
    --output "$OUT/executed_$NAME.ipynb" --ExecutePreprocessor.timeout=-1

echo "Finished $(date)"
