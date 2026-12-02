#!/bin/bash
#SBATCH --job-name=casmi_baseline
#SBATCH --partition=rtx
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err

module load python
source ~/envs/casmi26/bin/activate

cd ~/CASMI26

export CASMI_DATA_DIR="$HOME/CASMI26/data/raw"
export WORK_DIR="$HOME/CASMI26/results/msbuddy_fixed"
export MSBUDDY_DATA_DIR="$HOME/msbuddy_data"

echo "Starting CASMI26 baseline"
echo "Node: $(hostname)"
echo "GPU:"
nvidia-smi

python src/b3_mist_molforge_baseline.py
