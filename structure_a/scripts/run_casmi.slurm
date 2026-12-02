#!/bin/bash
# ============================================================================
# CASMI Structure A - remaining runs on Plaksha HPC.
# Submit TWO jobs (one per account, so they run at the same time):
#   sbatch --account=courses --qos=course  --export=ALL,JOB_SET=A run_casmi.slurm
#   sbatch --account=general --qos=general --export=ALL,JOB_SET=B run_casmi.slurm
# Job A: oracle + no_adapters        Job B: random_negatives + no_set_encoder
# If a job stops (time limit / crash), submit the SAME line again: it continues from its checkpoints.
# ============================================================================
#SBATCH --job-name=casmi
#SBATCH --partition=rtx
#SBATCH --gres=gpu:2g.48gb:1           # if it stays pending too long: gpu:1g.24gb:1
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

if [ "$JOB_SET" == "A" ]; then
    NAME="jobA_oracle_no_adapters"
    VARIANTS='["no_adapters"]'
    RUN_ORACLE="true"
else
    NAME="jobB_random_negatives_no_set_encoder"
    VARIANTS='["random_negatives", "no_set_encoder"]'
    RUN_ORACLE="false"
fi
OUT="$HOME/CASMI26/results/$NAME"
mkdir -p "$OUT"

# settings for this job (the notebook reads this file in Section 1)
cat > "$OUT/overrides.json" <<JSON
{
  "TRAIN_PARQUET": "/scratch/$USER/casmi_data/train.parquet",
  "DIFFMS_REPO_DIR": "$HOME/CASMI26/DiffMS",
  "DIFFMS_DECODER_CKPT": "$HOME/CASMI26/models/diffms/decoder.ckpt",
  "OUTPUT_DIR": "$OUT",
  "VARIANTS_TO_RUN": $VARIANTS,
  "RUN_ORACLE": $RUN_ORACLE,
  "SAMPLING_STEPS": 500
}
JSON

echo "Job $SLURM_JOB_ID ($NAME) on $(hostname), started $(date)"
nvidia-smi -L
python -c "import torch; print('PyTorch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"

export CFG_OVERRIDES_JSON="$OUT/overrides.json"
jupyter nbconvert --to notebook --execute casmi_hpc.ipynb \
    --output "$OUT/executed_$NAME.ipynb" --ExecutePreprocessor.timeout=-1

echo "Finished $(date)"
