#!/bin/bash
###############################################################################
# One-time environment setup for GAOT-old on IITM AQUA.
# Run these on a LOGIN node (not inside a job). Run line by line if unsure.
###############################################################################
set -e

# 1. Load CUDA (so pip can find the toolkit if it compiles anything)
module load cuda12.1

# 2. Make conda available. If you do NOT already have conda, install Miniconda:
#      wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
#      bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

# 3. Create + activate a clean env
conda create -n gaot python=3.11 -y
conda activate gaot

# 4. Install GPU PyTorch built for CUDA 12.1 (matches AQUA's cuda12.1 module)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 5. Install torch_scatter wheel matching that exact torch+cuda build
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.5.1+cu121.html

# 6. Install the remaining GAOT dependencies (everything except torch/torch_scatter,
#    which we pinned above on purpose)
pip install numpy pandas toml omegaconf xarray matplotlib tqdm seaborn scikit-learn rotary-embedding-torch

echo "Done. Verify with:  python -c \"import torch, torch_scatter; print(torch.__version__)\""
