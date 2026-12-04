#!/usr/bin/env bash
# Environment for the map production on IDAS (or any Linux machine with an NVIDIA GPU).
#
#   bash idas/setup_env.sh                 # creates ~/envs/crops_eval
#   ENV_DIR=/some/path bash idas/setup_env.sh
#
# Run it once from a terminal of the IDAS session, from the folder of the repository.
set -euo pipefail

ENV_DIR="${ENV_DIR:-$HOME/envs/crops_eval}"
PYTHON="${PYTHON:-python3}"

echo "Python: $($PYTHON --version)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
    echo "nvidia-smi not found: this session has no GPU. Training needs a GPU session."
fi

$PYTHON -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip

# On Linux the default PyTorch wheel includes CUDA. If torch.cuda.is_available() is False below,
# install the build for the CUDA version of the driver instead, for example:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install torch torchvision
pip install -r requirements.txt -r requirements-train.txt

python - <<'EOF'
import torch
print("torch", torch.__version__, "| GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU:", p.name, f"{p.total_memory / 1e9:.0f} GB")
EOF

# makes the environment selectable as a notebook kernel
pip install ipykernel
python -m ipykernel install --user --name crops_eval --display-name "crops_eval"

echo
echo "Done. In every new terminal:"
echo "  source $ENV_DIR/bin/activate"
echo "  export HLSEVAL_WORK=/path/to/work            # where the large files go"
echo "  export HF_HOME=\$HLSEVAL_WORK/hf_cache        # pretrained weights (several GB)"
echo "Then: python -m pytest tests -q"
