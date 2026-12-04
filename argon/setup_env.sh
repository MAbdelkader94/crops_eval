#!/bin/bash
# One-time setup of the Python environment on Argon.
#
#     cd /Dedicated/lss-nasa-nfews/crops_paper1/crops_eval
#     bash argon/setup_env.sh
#
# Run it on a login node: it needs the internet, takes 15 to 40 minutes and about 10 GB next to the
# repository (folders miniforge3 and env). It can be repeated, what exists is kept. To start from zero,
# delete the folders env and miniforge3. Everything that is printed is also written to setup_env.log.
#
# Only when the GPU check says that PyTorch cannot use the GPU (see argon/README.md, section 9):
#     TORCH_INDEX=https://download.pytorch.org/whl/cu118 bash argon/setup_env.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(dirname "$REPO")"
CONDA_DIR="$ROOT/miniforge3"
ENV_DIR="$ROOT/env"
cd "$REPO"

exec > >(tee -a "$ROOT/setup_env.log") 2>&1
trap 'echo; echo "SETUP FAILED. The messages above are also in $ROOT/setup_env.log"' ERR
say() { printf '\n== %s\n' "$*"; }

say "System   $(date)"
echo "node:           $(hostname)"
echo "system:         $(grep -s PRETTY_NAME /etc/os-release | cut -d= -f2 | tr -d '"')"
GLIBC="$(ldd --version 2>/dev/null | head -n 1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
GLIBC="${GLIBC:-0}"
echo "C library:      glibc $GLIBC"
echo "project folder: $ROOT"
df -h "$ROOT" | tail -n 1 | awk '{print "free space:     " $(NF-2) " of " $(NF-4)}'
# Recent builds of some packages (LightGBM 4) need glibc 2.28. On an older system they come from conda-forge.
OLD_SYSTEM=0
if [ "$(printf '%s\n' 2.28 "$GLIBC" | sort -V | head -n 1)" != "2.28" ]; then
    OLD_SYSTEM=1
    echo "older system:   LightGBM is taken from conda-forge"
fi

say "1/4 Python installer (Miniforge)"
if [ -x "$CONDA_DIR/bin/conda" ]; then
    echo "found $CONDA_DIR"
else
    url=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    installer="$ROOT/miniforge_installer.sh"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 -o "$installer" "$url"
    else
        wget -O "$installer" "$url"
    fi
    bash "$installer" -b -p "$CONDA_DIR"
    rm -f "$installer"
fi

say "2/4 Python 3.12"
if [ -x "$ENV_DIR/bin/python" ]; then
    echo "found $ENV_DIR"
else
    packages=(python=3.12 pip)
    if [ "$OLD_SYSTEM" = 1 ]; then
        packages+=("lightgbm=4.*=cpu*")
    fi
    "$CONDA_DIR/bin/conda" create -y -p "$ENV_DIR" --override-channels -c conda-forge "${packages[@]}"
fi

say "3/4 Packages (PyTorch, TerraTorch, rasterio, LightGBM, ...)"
export PATH="$ENV_DIR/bin:$PATH" PYTHONNOUSERSITE=1
unset PYTHONPATH
python -m pip install --upgrade pip
if [ -n "${TORCH_INDEX:-}" ]; then
    echo "PyTorch from $TORCH_INDEX"
    python -m pip uninstall -y torch torchvision || true
    python -m pip install --prefer-binary --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple torch torchvision
else
    python -m pip install --prefer-binary torch torchvision
fi
python -m pip install --prefer-binary -r requirements.txt -r requirements-train.txt

say "4/4 Check"
python - <<'EOF'
import importlib
import sys

print("python", sys.version.split()[0])
bad = []
for name in ("numpy", "pandas", "pyarrow", "rasterio", "geopandas", "sklearn", "matplotlib", "torch", "torchvision",
             "terratorch", "segmentation_models_pytorch", "lightgbm", "earthaccess", "huggingface_hub"):
    try:
        m = importlib.import_module(name)
        print(f"  {name:28s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        bad.append(name)
        print(f"  {name:28s} FAILED  {type(e).__name__}: {e}")
if "torch" not in bad:
    import torch
    print(f"  PyTorch is built for CUDA {torch.version.cuda}. A login node has no GPU: the GPU is checked by the job check_gpu.")
if bad:
    sys.exit("packages that cannot be imported: " + ", ".join(bad))
EOF

mkdir -p "$ROOT/work" "$ROOT/hf_cache" "$REPO/logs"
trap - ERR
echo
echo "SETUP OK"
echo "Next, in this terminal and in every new one:"
echo "    cd $REPO"
echo "    source argon/env.sh"
