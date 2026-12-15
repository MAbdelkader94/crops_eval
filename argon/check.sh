#!/bin/bash
# Checks of one compute node: storage, Python, GPU, internet, Earthdata login.
# Called by the jobs check_cpu and check_gpu:   bash argon/check.sh cpu | gpu
source argon/env.sh || exit 1
kind="${1:-cpu}"
fail=0
row() { printf '%-44s %s\n' "$1" "$2"; }

echo "node $(hostname)   queue ${QUEUE:-?}   job ${JOB_ID:-?}   slots ${NSLOTS:-?}   $(date)"
vm="$(ulimit -v)"
if [ "$vm" != unlimited ]; then
    vm="$((vm / 1048576)) GB"
fi
echo "cores $(nproc --all)   threads per library $OMP_NUM_THREADS   memory limit of one process (ulimit -v): $vm"

echo
echo "--- storage"
df -h "$CROPS_ROOT" | tail -n 1 | awk '{print "free space in the project folder: " $(NF-2) " of " $(NF-4)}'
if touch "$HLSEVAL_WORK/.write_test" 2>/dev/null; then
    rm -f "$HLSEVAL_WORK/.write_test"
    row "write to $HLSEVAL_WORK" OK
else
    row "write to $HLSEVAL_WORK" FAILED
    fail=1
fi

echo
echo "--- python"
python - <<'EOF' || fail=1
import sys
from importlib.metadata import version
import lightgbm, rasterio, terratorch, torch  # noqa: F401,E401  the import itself is the test
print(f"python {sys.version.split()[0]}   " + "   ".join(f"{n} {version(n)}" for n in
      ("torch", "terratorch", "lightgbm", "rasterio", "numpy", "pandas")))
print(f"threads for numerical libraries: {torch.get_num_threads()}")
EOF

if [ "$kind" = gpu ]; then
    echo
    echo "--- GPU"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || fail=1
    python - <<'EOF' || fail=1
import sys
import time
import torch
if not torch.cuda.is_available():
    sys.exit(f"GPU usable by PyTorch: NO   (PyTorch {torch.__version__} is built for CUDA {torch.version.cuda}). "
             "See argon/README.md, section 9.")
p = torch.cuda.get_device_properties(0)
x = torch.randn(4096, 4096, device="cuda")
t = time.time()
with torch.autocast("cuda", dtype=torch.float16):
    for _ in range(20):
        y = x @ x
torch.cuda.synchronize()
print(f"GPU usable by PyTorch: OK   {p.name}, {p.total_memory / 1e9:.0f} GB, test {time.time() - t:.2f} s "
      f"(PyTorch {torch.__version__}, CUDA {torch.version.cuda})")
EOF
fi

echo
echo "--- internet from this node (the downloads of steps 00, 01, 10, 12 and of the pretrained weights)"
for site in https://huggingface.co https://cmr.earthdata.nasa.gov https://urs.earthdata.nasa.gov \
            https://data.lpdaac.earthdatacloud.nasa.gov https://www.nass.usda.gov https://hydro.nationalmap.gov \
            https://tigerweb.geo.census.gov; do
    code="$(curl -s -o /dev/null -m 25 -w '%{http_code}' "$site" 2>/dev/null)"
    if [ -z "$code" ] || [ "$code" = 000 ]; then
        row "$site" "NOT REACHED"
        fail=1
    else
        row "$site" "reached"
    fi
done

echo
echo "--- Earthdata login (file ~/.netrc, needed by step 10)"
if [ -f "$HOME/.netrc" ] && grep -q urs.earthdata.nasa.gov "$HOME/.netrc"; then
    perm="$(stat -c %a "$HOME/.netrc")"
    if [ "$perm" = 600 ]; then
        row "~/.netrc" "found, private"
        # the file can be there and the login can still fail: ask the server once, as step 10 does
        if answer="$(python -c "from cropmap import hls; hls.earthdata_login(tries=2)" 2>&1)"; then
            row "login at urs.earthdata.nasa.gov" "accepted"
        else
            row "login at urs.earthdata.nasa.gov" "NOT ACCEPTED"
            printf '%s\n' "$answer" | tail -n 1
            fail=1
        fi
    else
        row "~/.netrc" "found, but readable by others: run  chmod 600 ~/.netrc"
        fail=1
    fi
else
    row "~/.netrc" "NOT FOUND (see argon/README.md, section 3)"
    fail=1
fi

echo
echo "--- commands the jobs rely on"
# qstat: a job leaves a run or a stage alone while another job that holds it is alive (cropmap/queue.py, crops_lock)
# git:   every result carries the version of the code (argon/job_start.sh)
if [ -n "${JOB_ID:-}" ]; then
    if qstat -j "$JOB_ID" >/dev/null 2>&1; then
        row "qstat on this node" OK
    else
        row "qstat on this node" "FAILED: two jobs on the same run would not see each other"
        fail=1
    fi
fi
if code_version="$(git rev-parse --short HEAD 2>/dev/null)"; then
    row "git on this node" "OK, code $code_version ($(git --version))"
else
    row "git on this node" "FAILED: results would carry no version of the code"
    fail=1
fi
row "GPU given to this job (CUDA_VISIBLE_DEVICES)" "${CUDA_VISIBLE_DEVICES:-not set}"

echo
if [ "$fail" = 0 ]; then
    echo "CHECK PASSED"
else
    echo "CHECK FAILED: look at the lines above that say FAILED, NO or NOT"
fi
exit "$fail"
