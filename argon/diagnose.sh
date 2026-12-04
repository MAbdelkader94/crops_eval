#!/bin/bash
# Diagnosis of a Python environment that is installed but does not load, for example when the setup ends
# with CRASHED, FAILED or "Segmentation fault" in its last step.
#
#     cd /Dedicated/lss-nasa-nfews/crops_paper1/crops_eval
#     bash argon/diagnose.sh
#
# It changes nothing. It takes 5 to 20 minutes. Everything it prints is also written to the file
# diagnose.log, next to the repository: send that file.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(dirname "$REPO")"
ENV_DIR="$ROOT/env"
PY="$ENV_DIR/bin/python"
LOG="$ROOT/diagnose.log"
FAILED_FILE="$ROOT/.diagnose_failed"
cd "$REPO" || exit 1

if [ ! -x "$PY" ]; then
    echo "No Python environment in $ENV_DIR. Run first: bash argon/setup_env.sh"
    exit 1
fi
exec > >(tee "$LOG") 2>&1
say() { printf '\n== %s\n' "$*"; }
indent() { sed 's/^/    /'; }

say "System   $(date)"
echo "node:       $(hostname)"
echo "system:     $(grep -s PRETTY_NAME /etc/os-release | cut -d= -f2 | tr -d '"')"
echo "kernel:     $(uname -r)"
echo "C library:  $(ldd --version 2>/dev/null | head -n 1)"
echo "processor:  $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc --all) cores"
flags=" $(grep -m 1 '^flags' /proc/cpuinfo | cut -d: -f2) "
printf 'instructions: '
for f in sse4_2 avx avx2 fma avx512f avx512bw avx512vl; do
    case "$flags" in
        *" $f "*) printf '%s ' "$f" ;;
        *) printf 'NO-%s ' "$f" ;;
    esac
done
echo
echo "memory:     $(free -g | awk '/^Mem:/ {print $2 " GB in total, " $NF " GB available"}')"
echo "storage:    $(df -hTP "$ROOT" | tail -n 1 | awk '{print $2 ", " $5 " free of " $3}')"
vm="$(ulimit -v)"
if [ "$vm" != unlimited ]; then
    vm="$((vm / 1048576)) GB"
fi
echo "memory limit of one process on this node (ulimit -v): $vm"
echo "limits of this shell:"
ulimit -a | indent

say "Settings of this shell that can disturb Python"
echo "loaded modules: ${LOADEDMODULES:-none}"
env | grep -E '^(LD_|PYTHON|CONDA_PREFIX|CONDA_DEFAULT_ENV|CONDA_SHLVL|VIRTUAL_ENV|GDAL|PROJ|CPL_|GEOS|HDF5|OMP_|MKL_|OPENBLAS|NUMEXPR|KMP_|CUDA|PIP_|MALLOC|TMPDIR|LANG=|LC_ALL=)' | sort | indent
echo "python commands of this shell:"
type -a python python3 2>/dev/null | indent

say "Packages"
listing=""
if [ -x "$ROOT/miniforge3/bin/conda" ]; then
    listing="$("$ROOT/miniforge3/bin/conda" list -p "$ENV_DIR" 2>&1)"
else
    echo "(no conda in $ROOT/miniforge3: the two lists below stay empty)"
fi
echo "from conda:"
echo "$listing" | awk '!/^#/ && $NF != "pypi" {print $1 " " $2 " " $3}' | indent
echo "from pip:"
echo "$listing" | awk '!/^#/ && $NF == "pypi" {printf "%s==%s  ", $1, $2} END {print ""}' | fold -s -w 110 | indent
echo "pip check:"
"$PY" -m pip check 2>&1 | head -n 25 | indent

# A is the situation of every terminal and every job: the settings of argon/env.sh, which give one thread
# per library outside a job. (Without that limit, Python fails on a login node: 80 cores, and 16 GB of
# address space for one process.)
say "A. Imports, with the settings of argon/env.sh"
rm -f "$FAILED_FILE"
if (source argon/env.sh && "$PY" argon/import_check.py --deep --failed-file "$FAILED_FILE"); then
    echo
    echo "RESULT: every package loads. If the setup ended with SETUP FAILED, run it again:   bash argon/setup_env.sh"
else
    if [ -s "$FAILED_FILE" ]; then
        # shellcheck disable=SC2046
        set -- --only $(cat "$FAILED_FILE")
    else
        set -- --only
    fi

    say "B. The same in an empty environment (nothing of the settings of your shell)"
    if env -i HOME="$HOME" USER="${USER:-}" LANG="${LANG:-en_US.UTF-8}" PATH="$ENV_DIR/bin:/usr/bin:/bin" \
        PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        "$PY" argon/import_check.py --brief "$@"; then
        echo
        echo "RESULT: the packages load in an empty environment, not in this shell. A setting of the shell"
        echo "disturbs them (section 'Settings of this shell' above: loaded modules, LD_LIBRARY_PATH)."
    else
        echo
        echo "RESULT: a package does not load on this node, whatever the settings. Part A shows the place."
    fi
fi
rm -f "$FAILED_FILE"

echo
echo "DIAGNOSIS DONE. Send the file $LOG"
