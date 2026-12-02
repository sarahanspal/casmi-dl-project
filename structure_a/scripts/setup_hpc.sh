#!/bin/bash
# ============================================================================
# One-time setup. Run this ON THE LOGIN NODE (it needs internet), from the folder
# that contains casmi_hpc.ipynb:      bash setup_hpc.sh
# Before running it, give it your Kaggle token (kaggle.com/settings/api -> Generate New Token):
#                                     export KAGGLE_API_TOKEN=paste_your_token_here
# ============================================================================
set -e

# where everything lives (change to your scratch space if your home quota is small)
CASMI_DIR="${CASMI_DIR:-$HOME/casmi}"
COMPETITION="enveda-CASMI26-molecule-id-mass-spectra"     # must match kaggle.com/competitions/<this>
mkdir -p "$CASMI_DIR/data" "$CASMI_DIR/results" "$CASMI_DIR/logs"
cp casmi_hpc.ipynb run_job.sh "$CASMI_DIR/"
cd "$CASMI_DIR"

# ---- 1. Python environment (conda) ----
# If your HPC needs it first, load conda, e.g.:  module load anaconda3   (ask your HPC admin / docs)
if ! conda env list | grep -q "^casmi "; then
    conda create -y -n casmi python=3.11
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate casmi

# PyTorch with CUDA 12.4 (supports H200)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install rdkit torch_geometric myopic-mces pandas pyarrow scipy networkx omegaconf \
            jupyter nbconvert ipykernel kaggle
python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda)"

# ---- 2. train.parquet from Kaggle ----
if [ ! -f data/train.parquet ]; then
    kaggle competitions download -c "$COMPETITION" -f train.parquet -p data
    if [ -f data/train.parquet.zip ]; then
        python -c "import zipfile; zipfile.ZipFile('data/train.parquet.zip').extractall('data')"
        rm data/train.parquet.zip
    fi
fi
ls -lh data/train.parquet

# ---- 3. DiffMS code (MIT licence) ----
if [ ! -d DiffMS ]; then
    git clone --depth 1 https://github.com/coleygroup/DiffMS.git DiffMS
fi

# ---- 4. DiffMS pretrained checkpoints from Zenodo (796 MB) ----
if [ ! -f diffms_checkpoints/checkpoints/decoder.ckpt ]; then
    mkdir -p diffms_checkpoints
    python - <<'PY'
import json, urllib.request, tarfile, os
record = json.load(urllib.request.urlopen("https://zenodo.org/api/records/23542112"))
archive = [f for f in record["files"] if f["key"] == "diffms_checkpoints.tar.gz"][0]
print("downloading 796 MB ...")
urllib.request.urlretrieve(archive["links"]["self"], "diffms_checkpoints.tar.gz")
with tarfile.open("diffms_checkpoints.tar.gz") as tar:
    tar.extractall("diffms_checkpoints")
os.remove("diffms_checkpoints.tar.gz")
PY
fi
ls -lh diffms_checkpoints/checkpoints/decoder.ckpt

echo ""
echo "SETUP DONE in $CASMI_DIR"
echo "next: edit the #SBATCH lines in run_job.sh, then:   cd $CASMI_DIR && sbatch run_job.sh"
