#!/bin/bash
# Diagnosis of a Python environment that is installed but does not load, for example when the setup ends
# with "Segmentation fault" and SETUP FAILED in its last step.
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
echo "processor:  $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) cores"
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

# The three tests use the Python of the environment. A is the situation of the setup when it failed.
as_setup=(env -u PYTHONPATH PATH="$ENV_DIR/bin:$PATH" PYTHONNOUSERSITE=1)

say "A. Imports, with the settings the setup used"
rm -f "$FAILED_FILE"
if "${as_setup[@]}" "$PY" argon/import_check.py --deep --failed-file "$FAILED_FILE"; then
    echo
    echo "Nothing fails in this run. Run the setup again:   bash argon/setup_env.sh"
else
    if [ -s "$FAILED_FILE" ]; then
        # shellcheck disable=SC2046
        set -- --only $(cat "$FAILED_FILE")
    else
        set -- --only
    fi

    say "B. The same with one thread per library"
    "${as_setup[@]}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        "$PY" argon/import_check.py --brief "$@"

    say "C. The same in an empty environment (nothing of the settings of your shell)"
    env -i HOME="$HOME" USER="${USER:-}" LANG="${LANG:-en_US.UTF-8}" PATH="$ENV_DIR/bin:/usr/bin:/bin" \
        PYTHONNOUSERSITE=1 "$PY" argon/import_check.py --brief "$@"
fi
rm -f "$FAILED_FILE"

echo
echo "DIAGNOSIS DONE. Send the file $LOG"
