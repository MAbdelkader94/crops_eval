# First and last lines of every job log, and the version of the code a job runs with. This file is not run
# by itself. Every job file reads it right after argon/env.sh:
#
#     source argon/env.sh || exit 1
#     source argon/job_start.sh "$@"
#
# It gives every log the same frame, so one rule reads them all:
#
#     JOB START  <name>  job <id>  task <task>  node <computer>  queue <queue>  slots <n>  restarted <0|1>  GPU <device>
#     JOB START  code <commit>  (at submission <commit>)  <date and time>  words: <words given to the job>
#     ...
#     JOB END  <name>  job <id>  task <task>  exit code <N>  <minutes> min  <date and time>
#
#     exit code 0        the job finished well
#     another code       the job failed, the lines above the end line say why (a line STOPPED at line ...
#                        names the command that failed)
#     no JOB END line    the job is still running, or it was stopped from outside (cancelled, interrupted)
#
# A job that was interrupted and started again by the scheduler writes a second JOB START block to the same log.
#
# Written for bash 4.2 and git 1.8 (CentOS 7 of Argon): no "git -C".

# ------------------------------------------------------------------ version of the code
# CROPS_COMMIT is the code this job has loaded. The Python side writes it into every result
# (cropmap.common.git_commit) and stops before the next run when the folder was updated in the meantime.
CROPS_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -c core.fileMode=false status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    CROPS_COMMIT="$CROPS_COMMIT+changed"          # a tracked file differs from the commit
fi
export CROPS_COMMIT

crops_task="${SGE_TASK_ID:-}"
if [ "$crops_task" = undefined ]; then            # Grid Engine sets this word when the job is not an array
    crops_task=""
fi
crops_me="${JOB_ID:-none}.${crops_task:-0}"       # this job, or this task of an array job
crops_t0="$(date +%s)"
crops_locks=""

echo "JOB START  ${JOB_NAME:-?}  job ${JOB_ID:-?}  task $crops_task  node $(hostname)  queue ${QUEUE:-?}  slots ${NSLOTS:-?}  restarted ${RESTARTED:-0}  GPU ${CUDA_VISIBLE_DEVICES:-}"
echo "JOB START  code $CROPS_COMMIT  (at submission ${CROPS_SUBMIT_COMMIT:-not recorded})  $(date '+%Y-%m-%d %H:%M:%S')  words: $*"

# ------------------------------------------------------------------ last line
crops_end() {
    local code=$?
    local now lock
    now="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    if [ "${CROPS_COMMIT%%+*}" != "$now" ]; then
        echo "WARNING the code of this folder changed while the job ran: $CROPS_COMMIT -> $now"
    fi
    for lock in $crops_locks; do                  # give back the stages this job held
        if [ "$(cat "logs/locks/$lock" 2>/dev/null)" = "$crops_me" ]; then
            rm -f "logs/locks/$lock"
        fi
    done
    echo "JOB END  ${JOB_NAME:-?}  job ${JOB_ID:-?}  task $crops_task  exit code $code  $(( ($(date +%s) - crops_t0) / 60 )) min  $(date '+%Y-%m-%d %H:%M:%S')"
}
trap crops_end EXIT

# ------------------------------------------------------------------ why a job stopped
# Most job files stop at the first failing command (set -e). The command that stopped the job is named in
# the log, so that a job never ends with an exit code and no reason. Written to the error stream, which the
# job files join to the log (-j y). In a job file without set -e, a failing command does not stop the job
# and nothing is written.
crops_stopped() {
    case "$-" in
        *e*) echo "STOPPED at line $2: this command failed with exit code $1:   $3" >&2 ;;
    esac
}
set -E                                            # also inside the functions of this file
trap 'crops_stopped "$?" "$LINENO" "$BASH_COMMAND"' ERR

# ------------------------------------------------------------------ one job per stage
# crops_lock <stage>     for the stages that write shared files: prepare, hls_<year>, chips, public_chips, evaluate.
# Two jobs on the same stage would write to the same files. The first job writes its number to
# logs/locks/<stage>. A second job stops as long as the first is known to the scheduler. The lock is given
# back when the job ends, and the lock of a job that the scheduler no longer knows does not block.
# The training runs do not need this: each run has its own claim (cropmap/queue.py).
crops_lock() {
    local stage="$1" other
    mkdir -p logs/locks
    # "|| true": the job files stop at the first failing command (set -e), and a lock that does not exist
    # yet is not a failure
    other="$(cat "logs/locks/$stage" 2>/dev/null || true)"
    if [ -n "$other" ] && [ "$other" != "$crops_me" ] && qstat -j "${other%%.*}" >/dev/null 2>&1; then
        echo "STOPPED: job ${other%%.*} is already working on '$stage'. This job did nothing. Wait for that job, then submit again."
        exit 2
    fi
    echo "$crops_me" > "logs/locks/$stage"
    crops_locks="$crops_locks $stage"
}
