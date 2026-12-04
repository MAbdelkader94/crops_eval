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
export OMP_NUM_THREADS="${NSLOTS:-1}"    # threads = slots of the job (Argon sets 1 by default)

if [ ! -x "$CROPS_ROOT/env/bin/python" ]; then
    echo "argon/env.sh: no Python environment in $CROPS_ROOT/env. Run first: bash argon/setup_env.sh" >&2
    return 1 2>/dev/null || exit 1
fi
case ":$PATH:" in
    *":$CROPS_ROOT/env/bin:"*) ;;
    *) export PATH="$CROPS_ROOT/env/bin:$PATH" ;;
esac
mkdir -p "$HLSEVAL_WORK" "$HF_HOME" "$CROPS_REPO/logs"
