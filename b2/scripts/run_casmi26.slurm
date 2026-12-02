#!/bin/bash
#SBATCH --job-name=CASMI26
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/casmi26-%j.out
#SBATCH --error=logs/casmi26-%j.err

set -euo pipefail

cd ~/CASMI26
module load python
source ~/envs/casmi26/bin/activate

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

python3 -u casmi-2026-mvp-diffms-hybrid-HPC-20epochs.py
