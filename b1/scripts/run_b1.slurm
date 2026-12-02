#!/bin/bash
#SBATCH --job-name=B1_SMILES
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/b1-%j.out
#SBATCH --error=logs/b1-%j.err

set -euo pipefail

cd ~/CASMI26

module load python
source ~/envs/casmi26/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

echo "Starting B1 SMILES Transformer"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"

nvidia-smi -L

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

python3 -u b1_smiles_transformer.py

echo "Finished: $(date)"
