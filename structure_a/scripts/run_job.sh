#!/bin/bash
# ============================================================================
# 4 parallel jobs (a SLURM job array). Submit from the casmi folder:   sbatch run_job.sh
#   index 0 = oracle | 1 = no_adapters | 2 = random_negatives | 3 = no_set_encoder
# If a job hits the time limit or crashes, resubmit just that one, e.g.:  sbatch --array=2 run_job.sh
# It continues from its checkpoints (finished epochs / evaluated molecules are not redone).
# ============================================================================
#SBATCH --job-name=casmi
#SBATCH --array=0-3
#SBATCH --gres=gpu:1                 # FILL IN if your HPC names GPUs, e.g. --gres=gpu:h200:1
#SBATCH --cpus-per-task=8            # important: part of the work runs on the CPU
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/casmi_%a.log
##SBATCH --partition=FILL_IN         # remove one '#' and fill in if your HPC requires a partition
##SBATCH --account=FILL_IN           # remove one '#' and fill in if your HPC requires an account

CASMI_DIR="${CASMI_DIR:-$HOME/casmi}"
cd "$CASMI_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate casmi

JOB_NAMES=("oracle" "no_adapters" "random_negatives" "no_set_encoder")
NAME=${JOB_NAMES[$SLURM_ARRAY_TASK_ID]}
OUT="$CASMI_DIR/results/$NAME"
mkdir -p "$OUT"

if [ "$NAME" == "oracle" ]; then
    VARIANTS="[]"
    RUN_ORACLE="true"
else
    VARIANTS="[\"$NAME\"]"
    RUN_ORACLE="false"
fi

# settings for this job (the notebook reads this file in Section 1)
cat > "$OUT/overrides.json" <<JSON
{
  "TRAIN_PARQUET": "$CASMI_DIR/data/train.parquet",
  "DIFFMS_REPO_DIR": "$CASMI_DIR/DiffMS",
  "DIFFMS_DECODER_CKPT": "$CASMI_DIR/diffms_checkpoints/checkpoints/decoder.ckpt",
  "OUTPUT_DIR": "$OUT",
  "VARIANTS_TO_RUN": $VARIANTS,
  "RUN_ORACLE": $RUN_ORACLE,
  "SAMPLING_STEPS": 500
}
JSON

echo "job $NAME on $(hostname), GPU:"; nvidia-smi --query-gpu=name,memory.total --format=csv
export CFG_OVERRIDES_JSON="$OUT/overrides.json"
jupyter nbconvert --to notebook --execute casmi_hpc.ipynb \
    --output "$OUT/executed_$NAME.ipynb" --ExecutePreprocessor.timeout=-1
echo "job $NAME finished"
