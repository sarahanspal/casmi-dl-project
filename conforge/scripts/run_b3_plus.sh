#!/bin/bash
#SBATCH --job-name=b3_plus
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/b3_plus_%j.out
#SBATCH --error=logs/b3_plus_%j.err

module load python
source ~/envs/casmi26/bin/activate

cd ~/CASMI26

export CASMI_DATA_DIR="$HOME/CASMI26/data/raw"
export WORK_DIR="$HOME/CASMI26/results/b3_plus"

export B3_SPLIT_FILE="$HOME/CASMI26/results/msbuddy_fixed/split_tanimoto_disjoint.csv"
export B3_TEST_LIST="$HOME/CASMI26/results/msbuddy_fixed/B3_300_test_exact.csv"

export MIST_CKPT="$HOME/CASMI26/results/msbuddy_fixed/mist_casmi.pt"
export MOLFORGE_CKPT="$HOME/CASMI26/results/msbuddy_fixed/molforge_scratch_casmi.pt"

export MSBUDDY_DATA_DIR="$HOME/msbuddy_data"

export ADAPT_SAMPLES=4
export ADAPT_VAL_N=150

mkdir -p "$WORK_DIR" logs

echo "Starting B3 inference-time adaptations"
echo "Node: $(hostname)"
echo "MIST checkpoint: $MIST_CKPT"
echo "MolForge checkpoint: $MOLFORGE_CKPT"

nvidia-smi

python -u scripts/b3_plus.py
