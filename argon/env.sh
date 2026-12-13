# Paths and settings of the project on Argon. This file is not run by itself. It is read with
#
#     source argon/env.sh
#
# in every new terminal (from the folder of the repository) and at the top of every job script.
#
# Everything lives in one project folder on the storage share, next to the code:
#
#     <project>/crops_eval    the code (this repository)
#     <project>/miniforge3    the Python installer         (made by argon/setup_env.sh)
#     <project>/env           the Python environment       (made by argon/setup_env.sh)
#     <project>/work          all data and all results     (HLSEVAL_WORK)
#     <project>/hf_cache      pretrained weights           (HF_HOME)

CROPS_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CROPS_ROOT="$(dirname "$CROPS_REPO")"
export CROPS_REPO CROPS_ROOT
export HLSEVAL_WORK="$CROPS_ROOT/work"
export HF_HOME="$CROPS_ROOT/hf_cache"
export MPLBACKEND=Agg                    # figures are written to files, there is no screen
export PYTHONUNBUFFERED=1                # lines appear in the log file at once
export PYTHONNOUSERSITE=1                # packages in ~/.local are ignored
unset PYTHONPATH
# Memory that each process may use to keep parts of the raster files it has read (MB). Without a limit it is
# 5 % of the memory of the node for every process, and a training job has 16 processes that read chips.
export GDAL_CACHEMAX=512
# Threads of the numerical libraries = slots of the job, and 1 outside a job. On a login node this is
# needed, not only polite: it has 80 cores and allows a process 16 GB of address space (ulimit -v). With one
# thread per core, Python runs into that limit while the packages are loaded ("Cannot allocate memory",
# "Segmentation fault").
export OMP_NUM_THREADS="${NSLOTS:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS" NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

if [ ! -x "$CROPS_ROOT/env/bin/python" ]; then
    echo "argon/env.sh: no Python environment in $CROPS_ROOT/env. Run first: bash argon/setup_env.sh" >&2
    return 1 2>/dev/null || exit 1
fi
case ":$PATH:" in
    *":$CROPS_ROOT/env/bin:"*) ;;
    *) export PATH="$CROPS_ROOT/env/bin:$PATH" ;;
esac
mkdir -p "$HLSEVAL_WORK" "$HF_HOME" "$CROPS_REPO/logs"
