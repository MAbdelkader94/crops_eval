#!/bin/bash
# The status of the project in one file: what is waiting, running, finished or failed, what is on disk,
# how the GPU is used, the results so far and the ends of the logs. Run it after every step and send the file.
#
#     cd /Dedicated/lss-nasa-nfews/crops_paper1/crops_eval
#     bash argon/report.sh                    the report
#     bash argon/report.sh --job 1234567      the report, with the complete log of that job at the end
#     bash argon/report.sh --quick            without the table of the runs (Python is not started)
#
# The report is written to report.txt next to the repository (where diagnose.log is). A dated copy is always
# kept in logs/reports/, so an earlier report is never lost (the files are small and git ignores logs/).
# --keep is accepted and changes nothing. Nothing else is written or changed.
#
# It works on an Argon login node, and in a terminal of IDAS when the storage share is mounted there. It
# needs bash, git and the standard commands only. Without a scheduler (IDAS) the states come from the logs.
# It never prints the content of ~/.netrc, a token or the environment.
#
# Written for bash 4.2 and git 1.8 (CentOS 7 of Argon): no "git -C".
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(dirname "$REPO")"
WORK="$ROOT/work"
OUT="$ROOT/report.txt"
LEDGER=logs/submitted.tsv
cd "$REPO" || exit 1
export LC_ALL=C
shopt -s nullglob

ME="${USER:-$(id -un 2>/dev/null)}"
CR=$'\r'
TAB=$'\t'
PATTERN='Traceback|Error|FAILED|Killed|out of memory|No space left|Disk quota|Segmentation'
FULL_MAX=6          # logs shown with their last 25 lines
SHORT_MAX=8         # logs shown with their last 10 lines
QACCT_MAX=5         # questions to the accounting of the scheduler (each one can take seconds)
CWD_MAX=40          # jobs that are not in the ledger and are asked for their folder

usage() {
    sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

ASKED=""
QUICK=0
while [ $# -gt 0 ]; do
    case "$1" in
        --job)
            shift
            id="${1%%.*}"
            case "$id" in
                ''|*[!0-9]*)
                    echo "--job needs the number of a job, for example:   bash argon/report.sh --job 1234567"
                    exit 2 ;;
            esac
            ASKED="$ASKED $id" ;;
        --keep) ;;
        --quick) QUICK=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "unknown word '$1'"
            usage
            exit 2 ;;
    esac
    shift
done

# ------------------------------------------------------------------ small tools
say() { printf '\n== %s\n' "$*"; }
row() { printf '%-36s %s\n' "$1" "$2"; }
indent() { sed 's/^/    /'; }

# size of a file in words
hsize() {
    stat -c %s "$1" 2>/dev/null | awk '{ s = $1
        if (s >= 1073741824) printf "%.1f GB", s / 1073741824
        else if (s >= 1048576) printf "%.1f MB", s / 1048576
        else if (s >= 1024) printf "%.0f kB", s / 1024
        else printf "%d bytes", s }'
}
mtime() { date -r "$1" '+%Y-%m-%d %H:%M' 2>/dev/null; }

# A log as a terminal would show it: of a progress line that was written over and over (carriage returns)
# only the last state is kept. Empty lines are dropped and long lines are cut, so that a download of
# several hundred thousand characters stays one short line.
cleanf() {
    sed -e "s/${CR}\$//" -e "s/.*${CR}//" "$1" 2>/dev/null | grep -v '^[[:space:]]*$' | cut -c1-290
}

# The frame of a log (argon/job_start.sh). Prints four words:
#   number of JOB START blocks, 1 when a block says "restarted 1", exit code and minutes of the JOB END line
#   that follows the last JOB START ("-" when there is none)
log_marks() {
    sed -e "s/${CR}\$//" -e "s/.*${CR}//" "$1" 2>/dev/null | awk '
        /^JOB START  code / { next }
        /^JOB START  /      { starts++; code = "-"; min = "-"; if ($0 ~ /  restarted 1/) re = 1; next }
        /^JOB END  /        { n = split($0, a, "exit code "); if (n > 1) { split(a[2], b, " "); code = b[1]; min = b[2] } }
        END { print starts + 0, re + 0, (code == "" ? "-" : code), (min == "" ? "-" : min) }'
}

# what the scheduler recorded about a job that is over: one line with failed, exit_status and maxvmem
accounting() {
    local x
    x="$(timeout 120 qacct "$@" 2>/dev/null | grep -E '^(failed|exit_status|maxvmem) ' | head -n 3 \
        | sed 's/  */ /g; s/ *$//' | tr '\n' ';' | sed 's/;$//; s/;/;  /g' | cut -c1-240)"
    printf '%s' "${x:-no record}"
}

in_ledger() {
    [ -f "$LEDGER" ] && awk -F'\t' -v id="$1" '$2 == id { f = 1 } END { exit !f }' "$LEDGER"
}

# ------------------------------------------------------------------ the scheduler
# QJOBS: one line per line of qstat: job, state, task ("-" when the job is not an array)
HAVE_Q=0
QS=""
QJOBS=""
SCHED_NOTE=""
if command -v qstat >/dev/null 2>&1; then
    if QS="$(qstat -u "$ME" 2>&1)"; then
        HAVE_Q=1
        QJOBS="$(printf '%s\n' "$QS" | awk '$1 ~ /^[0-9]+$/ { t = ($8 ~ /@/) ? $10 : $9; print $1, $5, (t == "" ? "-" : t) }')"
    else
        SCHED_NOTE="qstat gave no answer ($(printf '%s' "$QS" | head -n 1 | cut -c1-150)): the states below come from the logs"
        QS=""
    fi
else
    SCHED_NOTE="no scheduler on this computer: the states below come from the logs"
fi

# state letters of a job that is not an array (empty: the scheduler does not list it)
q_state() {
    [ -n "$QJOBS" ] || return 0
    printf '%s\n' "$QJOBS" | awk -v id="$1" '$1 == id { print $2; exit }'
}
# state letters of one task of an array job
q_task_state() {
    [ -n "$QJOBS" ] || return 0
    printf '%s\n' "$QJOBS" | awk -v id="$1" -v t="$2" '
        $1 != id { next }
        $3 == t { print $2; found = 1; exit }
        $3 ~ /^[0-9]+-[0-9]+/ { split($3, a, /[-:]/); if (t + 0 >= a[1] + 0 && t + 0 <= a[2] + 0) w = $2 }
        $3 ~ /,/ { n = split($3, b, ","); for (i = 1; i <= n; i++) if (b[i] == t) w = $2 }
        END { if (!found && w != "") print w }'
}
q_alive() {
    [ -n "$QJOBS" ] && printf '%s\n' "$QJOBS" | awk -v id="$1" '$1 == id { f = 1 } END { exit !f }'
}

# State of one job or task in words. $1 = state letters of the scheduler, $2 = log file (or empty),
# $3 = 1 for a job of the ledger. Sets ST (the words) and KIND: ok, bad, run, wait or old.
classify() {
    local q="$1" f="$2" ledger="$3" starts=0 re=0 code=- min=-
    if [ -n "$f" ] && [ -f "$f" ]; then
        read -r starts re code min <<< "$(log_marks "$f")"
    else
        f=""
    fi
    case "$q" in
        *d*) ST="being deleted"; KIND=wait; return ;;
        *E*) ST="error before the start (Eqw)"; KIND=bad; return ;;
        *q*|*w*)
            KIND=wait
            case "$q" in
                *R*) ST="interrupted, waits for a new start (Rq)" ;;
                *h*) ST="waiting, held ($q)" ;;
                *) ST="waiting" ;;
            esac
            return ;;
        *s*|*S*|*T*) ST="suspended by the scheduler ($q)"; KIND=run; return ;;
        *r*|*t*)
            KIND=run
            if [ "$re" = 1 ] || [ "$starts" -gt 1 ]; then
                ST="restarted and running"
            else
                case "$q" in
                    *R*) ST="restarted and running" ;;
                    *) ST="running" ;;
                esac
            fi
            return ;;
    esac
    # the scheduler does not list the job (or there is no scheduler here)
    if [ "$code" != - ]; then
        ST="ended, exit code $code"
        if [ "$min" != - ]; then
            if [ "$starts" -gt 1 ]; then          # an interrupted job: the minutes before its last start are not in it
                ST="$ST ($min min since the last of $starts starts)"
            else
                ST="$ST ($min min)"
            fi
        fi
        if [ "$code" = 0 ]; then KIND=ok; else KIND=bad; fi
    elif [ -z "$f" ]; then
        if [ "$HAVE_Q" = 1 ]; then
            ST="gone, no log file"; KIND=bad
        else
            ST="no log yet: waiting, or not started"; KIND=wait
        fi
    elif [ "$starts" = 0 ]; then
        if [ "$ledger" = 1 ] && [ "$HAVE_Q" = 1 ]; then
            ST="gone before the JOB START line"; KIND=bad
        elif [ "$ledger" = 1 ]; then
            ST="no JOB START line yet"; KIND=run
        else
            ST="old format (no JOB START and JOB END lines)"; KIND=old
        fi
    elif [ "$HAVE_Q" = 1 ]; then
        ST="gone without JOB END"; KIND=bad
    else
        ST="no JOB END line: running, or stopped"; KIND=run
    fi
}

# ------------------------------------------------------------------ which logs are shown in section 8
BAD_LOGS=()
RUN_LOGS=()
REST_LOGS=()
declare -A LOG_STATE
declare -A LOG_KIND
remember() {     # $1 = log file, with ST and KIND of classify
    local f="$1"
    if [ -n "${LOG_STATE[$f]:-}" ]; then
        return
    fi
    LOG_STATE[$f]="$ST"
    LOG_KIND[$f]="$KIND"
    case "$KIND" in
        bad) BAD_LOGS=("$f" "${BAD_LOGS[@]}") ;;          # the newest first
        run) RUN_LOGS=("$f" "${RUN_LOGS[@]}") ;;
        *) REST_LOGS+=("$f") ;;
    esac
}

# the newest log of every job name
NEWEST=()
seen=" "
while read -r base; do
    name="$(printf '%s\n' "$base" | sed -r 's/\.o[0-9]+(\.[0-9]+)?$//')"
    case "$seen" in
        *" $name "*) continue ;;
    esac
    seen="$seen$name "
    NEWEST+=("logs/$base")
done < <(ls -t logs 2>/dev/null | grep -E '\.o[0-9]+(\.[0-9]+)?$')

# one log of section 8. $1 = file, $2 = number of last lines, $3 = most lines with an error word (0 = none)
show_log() {
    local f="$1" n="$2" emax="$3" total starts m
    printf -- '-- %s   %s, last written %s   state: %s\n' "$f" "$(hsize "$f")" "$(mtime "$f")" "${LOG_STATE[$f]}"
    total="$(cleanf "$f" | wc -l | tr -d ' ')"
    starts="$(cleanf "$f" | grep -c '^JOB START  ')"
    if [ "$total" -le "$n" ]; then
        :                                           # every line is shown below, the start lines too
    elif [ "$starts" = 0 ]; then
        echo "    first 2 lines:"
        cleanf "$f" | head -n 2 | indent | indent
    elif [ "$starts" -le 4 ]; then
        cleanf "$f" | grep '^JOB START  ' | indent
    else
        echo "    started $((starts / 2)) times. The first and the last start:"
        cleanf "$f" | grep '^JOB START  ' | head -n 2 | indent
        cleanf "$f" | grep '^JOB START  ' | tail -n 2 | indent
    fi
    if [ "$total" -le "$n" ]; then
        echo "    all $total lines:"
    else
        echo "    last $n of $total lines:"
    fi
    cleanf "$f" | tail -n "$n" | indent | indent
    if [ "$emax" -gt 0 ] && [ "$total" -gt "$n" ]; then
        m="$(cleanf "$f" | head -n "$((total - n))" | grep -cE "$PATTERN")"
        if [ "$m" -gt 0 ]; then
            echo "    lines above these with an error word ($m, with their line number):"
            if [ "$m" -le "$emax" ]; then
                cleanf "$f" | head -n "$((total - n))" | grep -nE "$PATTERN" | indent | indent
            else
                cleanf "$f" | head -n "$((total - n))" | grep -nE "$PATTERN" | head -n 5 | indent | indent
                echo "        ..."
                cleanf "$f" | head -n "$((total - n))" | grep -nE "$PATTERN" | tail -n "$((emax - 5))" | indent | indent
            fi
        fi
    fi
}

# a complete log (--job), cut in the middle when it is long. $1 = file, $2 = most lines
show_whole() {
    local f="$1" cap="$2" total head
    total="$(cleanf "$f" | wc -l | tr -d ' ')"
    if [ "$total" -le "$cap" ]; then
        printf -- '-- %s   %s, %s lines, all shown\n' "$f" "$(hsize "$f")" "$total"
        cleanf "$f" | indent
    else
        head=$((cap / 5))
        printf -- '-- %s   %s, %s lines: the first %s and the last %s are shown\n' "$f" "$(hsize "$f")" "$total" \
            "$head" "$((cap - head))"
        cleanf "$f" | head -n "$head" | indent
        echo "    ... $((total - cap)) lines left out ..."
        cleanf "$f" | tail -n "$((cap - head))" | indent
    fi
}

# ================================================================== the report
report() {
    local f id when commit words task qs line n k d y p s x list count shown years have todo
    echo "REPORT of crops_eval   $(date '+%Y-%m-%d %H:%M:%S')"

    # ---------------------------------------------------------------- 1
    say "1. Where and which code"
    row "time" "$(date '+%Y-%m-%d %H:%M:%S %Z')"
    if [ "$HAVE_Q" = 1 ]; then
        row "computer" "$(hostname)   (with a scheduler: Argon)"
    else
        row "computer" "$(hostname)   (no scheduler)"
    fi
    row "folder" "$REPO"
    if commit="$(git rev-parse --short HEAD 2>&1)"; then
        row "branch" "$(git rev-parse --abbrev-ref HEAD 2>&1)"
        row "code" "$(git log -1 --date=short --format='%h   %ad   %s' 2>&1 | cut -c1-200)"
        list="$(git -c core.fileMode=false status --porcelain --untracked-files=no 2>&1)"
        if [ -z "$list" ]; then
            row "changed files of the code" "none"
        else
            row "changed files of the code" "$(printf '%s\n' "$list" | wc -l | tr -d ' ')   (nothing is edited here: send this report)"
            printf '%s\n' "$list" | head -n 20 | indent
        fi
    else
        row "code" "git does not work in this folder:"
        printf '%s\n' "$commit" | head -n 3 | indent
    fi
    if [ -s logs/updates.log ]; then
        echo "last updates (logs/updates.log):"
        tail -n 3 logs/updates.log | indent
    else
        row "last updates" "none recorded (logs/updates.log does not exist yet)"
    fi
    if [ -f "$HOME/.netrc" ]; then
        if [ "$(stat -c %a "$HOME/.netrc" 2>/dev/null)" = 600 ]; then
            row "Earthdata file ~/.netrc" "found, private"
        else
            row "Earthdata file ~/.netrc" "found, but readable by others: run  chmod 600 ~/.netrc"
        fi
    elif [ "$HAVE_Q" = 1 ]; then
        row "Earthdata file ~/.netrc" "NOT FOUND (argon/README.md, section 3.1)"
    else
        row "Earthdata file ~/.netrc" "NOT FOUND on this computer (normal on IDAS: the file is in the home folder of Argon)"
    fi

    # ---------------------------------------------------------------- 2
    say "2. Free space of the project folder"
    df -hP "$ROOT" 2>&1 | tail -n 1 | awk '{ print "free: " $(NF-2) " of " $(NF-4) "   (" $(NF-1) " used)   " $NF }'

    # ---------------------------------------------------------------- 3
    say "3. Scheduler: jobs of this folder"
    if [ "$HAVE_Q" = 0 ]; then
        echo "$SCHED_NOTE"
    else
        local ours=" " others=0 unchecked=0 asked=0 cwd
        for id in $(printf '%s\n' "$QJOBS" | awk '{ print $1 }' | sort -u); do
            if in_ledger "$id"; then
                ours="$ours$id "
            elif [ "$asked" -lt "$CWD_MAX" ]; then
                asked=$((asked + 1))
                cwd="$(qstat -j "$id" 2>/dev/null | awk '$1 == "cwd:" { print $2; exit }')"
                if [ "$cwd" = "$REPO" ] || [ "$cwd" = "$(pwd -P)" ]; then
                    ours="$ours$id "
                else
                    others=$((others + 1))
                fi
            else
                unchecked=$((unchecked + 1))
            fi
        done
        if [ "$ours" = " " ]; then
            echo "no job of this folder is waiting or running"
        else
            printf '%s\n' "$QS" | awk -v ids="$ours" 'NR <= 2 && $1 !~ /^[0-9]+$/ { print; next } index(ids, " " $1 " ")' \
                | head -n 42 | cut -c1-200
            echo "states: qw waiting, hqw held, r running, Rq interrupted and waiting again, Rr running again, Eqw error before the start"
            for id in $ours; do
                case "$(printf '%s\n' "$QJOBS" | awk -v id="$id" '$1 == id { print $2 }' | tr '\n' ' ')" in
                    *E*)
                        echo "job $id is in an error state. Reason given by the scheduler:"
                        qstat -j "$id" 2>/dev/null | grep -i '^error reason' | head -n 3 | cut -c1-280 | indent ;;
                esac
            done
        fi
        if [ "$others" -gt 0 ] || [ "$unchecked" -gt 0 ]; then
            printf '%s\n' "$QJOBS" | awk -v ids="$ours" -v jobs="$((others + unchecked))" -v un="$unchecked" '
                !index(ids, " " $1 " ") { n++; if ($2 ~ /r|t/ && $2 !~ /q/) r++; else w++ }
                END { printf "other jobs of yours, from other folders: %d (%d lines of qstat: %d running, %d waiting or other)", jobs, n, r, w
                      if (un > 0) printf ". %d of them were not asked for their folder", un
                      printf "\n" }'
        fi
    fi

    # ---------------------------------------------------------------- 4
    say "4. Submitted jobs (last 15 lines of $LEDGER)"
    local c_ok=0 c_bad=0 c_run=0 c_wait=0 qacct_n=0 details="" tasks
    if [ ! -s "$LEDGER" ]; then
        echo "no submission recorded yet. Jobs are submitted with:   bash argon/submit.sh <job file and words>"
    else
        printf '%-9s %-40s %-9s %-17s %s\n' "job" "state" "code" "submitted" "words"
        while IFS="$TAB" read -r when id commit words; do
            case "$id" in
                ''|*[!0-9]*)
                    printf '%s\n' "(line not understood) $when $id $commit $words" | cut -c1-200
                    continue ;;
            esac
            tasks=(logs/*.o"$id".*)
            if [ "${#tasks[@]}" -gt 0 ] || [ -n "$(printf '%s\n' "$QJOBS" | awk -v id="$id" '$1 == id && $3 != "-"')" ]; then
                # an array job: one state per task
                declare -A group=()
                local order="" worst=ok
                for f in "${tasks[@]}"; do
                    task="${f##*.}"
                    classify "$(q_task_state "$id" "$task")" "$f" 1
                    s="${ST% (*min)}"                       # tasks are grouped by state, whatever their minutes
                    if [ -z "${group[$s]:-}" ]; then
                        order="$order|$s"
                    fi
                    group[$s]="${group[$s]:-} $task"
                    case "$ST" in
                        gone*)
                            if command -v qacct >/dev/null 2>&1 && [ "$qacct_n" -lt "$QACCT_MAX" ]; then
                                qacct_n=$((qacct_n + 1))
                                details="$details    job $id task $task, accounting of the scheduler (qacct): $(accounting -j "$id" -t "$task")"$'\n'
                            fi ;;
                    esac
                    case "$KIND" in
                        bad) worst=bad; remember "$f" ;;
                        run) if [ "$worst" != bad ]; then worst=run; fi; remember "$f" ;;
                    esac
                done
                x="$(printf '%s\n' "$QJOBS" | awk -v id="$id" '$1 == id && $2 ~ /q/ && $2 !~ /E/ { printf "%s ", $3 }')"
                if [ -n "$x" ]; then
                    details="$details    job $id, tasks waiting: ${x% }"$'\n'
                    if [ "$worst" = ok ]; then worst=wait; fi
                fi
                x="$(printf '%s\n' "$QJOBS" | awk -v id="$id" '$1 == id && $2 ~ /E/ { printf "%s ", $3 }')"
                if [ -n "$x" ]; then
                    details="$details    job $id, tasks in error before the start (Eqw, reason in section 3): ${x% }"$'\n'
                    worst=bad
                fi
                while IFS= read -r s; do
                    if [ -n "$s" ]; then
                        details="$details    job $id, tasks ${s}:$(printf '%s' "${group[$s]}" | cut -c1-200)"$'\n'
                    fi
                done <<< "$(printf '%s\n' "$order" | tr '|' '\n')"
                ST="array job, ${#tasks[@]} task logs (below)"
                KIND="$worst"
                unset group
            else
                f=""
                for x in logs/*.o"$id"; do
                    f="$x"
                done
                classify "$(q_state "$id")" "$f" 1
                if [ -n "$f" ] && { [ "$KIND" = bad ] || [ "$KIND" = run ]; }; then
                    remember "$f"
                fi
                case "$ST" in
                    gone*)
                        if command -v qacct >/dev/null 2>&1 && [ "$qacct_n" -lt "$QACCT_MAX" ]; then
                            qacct_n=$((qacct_n + 1))
                            details="$details    job $id, accounting of the scheduler (qacct): $(accounting -j "$id")"$'\n'
                        fi ;;
                esac
            fi
            case "$KIND" in
                ok) c_ok=$((c_ok + 1)) ;;
                bad) c_bad=$((c_bad + 1)) ;;
                run) c_run=$((c_run + 1)) ;;
                *) c_wait=$((c_wait + 1)) ;;
            esac
            printf '%-9s %-40s %-9s %-17s %s\n' "$id" "$ST" "$commit" "${when:0:16}" "$(printf '%s' "$words" | cut -c1-160)"
        done < <(tail -n 15 "$LEDGER")
        if [ -n "$details" ]; then
            printf '%s' "$details"
        fi
        SUMMARY="$c_ok ended well, $c_bad failed or gone, $c_run running, $c_wait waiting"
        echo "in short: $SUMMARY"
        echo "the rule for every log: JOB END ... exit code 0 = finished well. Another code = failed. No JOB END line = running, or stopped from outside"
    fi

    # the newest log of every job name, for sections 6 and 8
    for f in "${NEWEST[@]}"; do
        if [ -n "${LOG_STATE[$f]:-}" ]; then
            continue
        fi
        x="${f##*.o}"
        id="${x%%.*}"
        if [ "$x" != "$id" ]; then
            qs="$(q_task_state "$id" "${x#*.}")"
        else
            qs="$(q_state "$id")"
        fi
        if in_ledger "$id"; then k=1; else k=0; fi
        classify "$qs" "$f" "$k"
        remember "$f"
    done

    # ---------------------------------------------------------------- 5
    say "5. Progress on disk (from the names of the files in $WORK)"
    years="$(sed -n 's/^years: *\[\(.*\)\].*/\1/p' config.yaml 2>/dev/null | tr ',' ' ')"
    if [ -z "$years" ]; then
        years="2018 2019 2020 2021 2022 2023 2024 2025"
    fi
    n="$(printf '%s\n' $years | wc -l | tr -d ' ')"
    if [ ! -d "$WORK" ]; then
        echo "no work folder yet"
    else
        have=""
        for y in $years; do
            if [ -f "$WORK/ref/cdl13_$y.tif" ]; then have="$have $y"; fi
        done
        row "benchmark (ref/cdl13_<year>.tif)" "$(printf '%s\n' $have | grep -c .) of $n years:${have:- none}"
        s=""
        for x in ref/grid.json units/huc12.tif units/county.tif units/domain_mask.tif; do
            if [ -f "$WORK/$x" ]; then s="$s$x yes   "; else s="$s$x no   "; fi
        done
        row "grid and unit rasters" "$s"
        have=""
        todo=""
        for y in $years; do
            if [ -f "$WORK/hls/stack_$y.tif" ] && [ -f "$WORK/hls/obs_$y.tif" ]; then
                have="$have $y"
            elif [ -f "$WORK/hls/scratch_$y/progress.json" ]; then
                p="$WORK/hls/scratch_$y/progress.json"
                k="$(sed -n '/"done": *\[/,/\]/p' "$p" | grep -c '"[0-9][0-9]*:')"
                row "HLS $y, being built" "$k tile windows done, last one written $(mtime "$p")"
            else
                todo="$todo $y"
            fi
        done
        row "HLS stacks (hls/stack_<year>.tif)" "$(printf '%s\n' $have | grep -c .) of $n years:${have:- none}"
        if [ -n "$todo" ]; then
            row "HLS not started" "${todo# }"
        fi
        p="$WORK/chips/chip_index.parquet"
        if [ -f "$p" ]; then
            row "chip table (chip_index.parquet)" "yes, $(hsize "$p"), written $(mtime "$p")"
        else
            row "chip table (chip_index.parquet)" "no"
        fi
        if [ -d "$WORK/public_chips" ]; then
            row "public chips of 2022" "training $(ls -f "$WORK/public_chips/training_chips" 2>/dev/null | grep -c '^[^.].*_merged\.tif$') chips, validation $(ls -f "$WORK/public_chips/validation_chips" 2>/dev/null | grep -c '^[^.].*_merged\.tif$') chips (the data set has 3083 and 771)"
        else
            row "public chips of 2022" "no"
        fi

        # the runs, from their small status files
        list=("$WORK"/runs/*/status.json)
        if [ "${#list[@]}" = 0 ]; then
            row "runs (runs/<run>/status.json)" "none"
        else
            s="$(grep -h -o '"state": *"[a-z/]*"' "${list[@]}" 2>/dev/null | sed 's/.*"\([a-z/]*\)"$/\1/' | sort | uniq -c \
                | awk '{ printf "%s%d %s", (NR > 1 ? ", " : ""), $1, $2 }')"
            row "runs (runs/<run>/status.json)" "${#list[@]}:  $s"
            shown=0
            # only the runs that are running or failed are read one by one
            while IFS= read -r f; do
                d="$(dirname "$f")"
                s="$(sed -n 's/.*"state": *"\([^"]*\)".*/\1/p' "$f" | head -n 1)"
                x=""
                case "$s" in
                    failed)
                        x="failed: $(sed -n 's/.*"error": *"\(.*\)".*/\1/p' "$f" | head -n 1 | cut -c1-200)" ;;
                    running)
                        id="$(head -c 30 "$d/claim.txt" 2>/dev/null | tr -cd '0-9')"
                        x="running, epoch $(sed -n 's/.*"epoch": *\([0-9]*\).*/\1/p' "$f" | head -n 1), job ${id:-not recorded}"
                        if [ "$HAVE_Q" = 1 ] && [ -n "$id" ] && ! q_alive "$id"; then
                            x="$x. That job is not in the scheduler any more: the run was stopped from outside and continues when the same command is submitted again"
                        fi ;;
                esac
                if grep -q '"map_error"' "$f" 2>/dev/null; then
                    x="${x:+$x. }map failed: $(sed -n 's/.*"map_error": *"\(.*\)".*/\1/p' "$f" | head -n 1 | cut -c1-200)"
                fi
                if grep -q '"warning"' "$f" 2>/dev/null; then
                    x="${x:+$x. }warning: $(sed -n 's/.*"warning": *"\(.*\)".*/\1/p' "$f" | head -n 1 | cut -c1-200)"
                fi
                if [ -n "$x" ]; then
                    shown=$((shown + 1))
                    if [ "$shown" -le 12 ]; then
                        printf '    %s: %s\n' "$(basename "$d")" "$x"
                    fi
                fi
            done < <(grep -l -E '"state": *"(failed|running)"|"map_error"' "${list[@]}" 2>/dev/null)
            if [ "$shown" -gt 12 ]; then
                echo "    ... and $((shown - 12)) more runs that are running, failed or have a warning"
            fi
        fi

        # the products, from the names of their maps
        count=0
        k=0
        shown=0
        x=""
        for d in "$WORK"/products/*/; do
            list=("$d"pred/map13_[0-9][0-9][0-9][0-9].tif)
            if [ "${#list[@]}" = 0 ]; then
                continue
            fi
            count=$((count + 1))
            k=$((k + ${#list[@]}))
            # tables/evaluated.json is written by scripts/30_evaluate_product.py. Tables without it are of an older version
            if [ -f "${d}tables/evaluated.json" ] || [ -f "${d}tables/confusion_huc12.parquet" ]; then
                s="evaluated"; shown=$((shown + 1))
            else
                s="not evaluated"
            fi
            if [ "$count" -le 12 ]; then
                x="$x    $(basename "$d"): maps of $(printf '%s\n' "${list[@]}" | sed 's/.*map13_\([0-9]*\)\.tif/\1/' | tr '\n' ' ' | sed 's/ $//'), $s"$'\n'
            fi
        done
        row "products with maps" "$count products, $k maps, $shown products evaluated"
        printf '%s' "$x"
        if [ "$count" -gt 12 ]; then
            echo "    ... and $((count - 12)) more products"
        fi
    fi

    # the table of the runs needs the Python environment of Argon
    echo
    if [ "$QUICK" = 1 ]; then
        echo "table of the runs: left out (--quick)"
    elif [ "$HAVE_Q" = 0 ]; then
        echo "table of the runs: left out. It needs the Python environment of Argon, which is not used on this computer"
    elif [ ! -x "$ROOT/env/bin/python" ]; then
        echo "table of the runs: left out. No Python environment in $ROOT/env (bash argon/setup_env.sh makes it)"
    else
        x="$( (source argon/env.sh >/dev/null 2>&1 && timeout 600 python scripts/22_run_queue.py --list) 2>&1 )"
        if printf '%s\n' "$x" | grep -q '^ *tier  *run_id '; then
            printf '%s\n' "$x" | awk '
                function maps(   i) { for (i = 4; i <= NF; i++) if ($i ~ /^[0-9]+\/[0-9]+$/) return $i; return "" }
                $1 == "tier" && $2 == "run_id" { gsub(/  +/, "  "); head = $0; next }
                $3 ~ /^(none|running|stopped|failed|done|n\/a)$/ {
                    total++
                    if (!($1 in seen)) { seen[$1] = 1; tiers[++nt] = $1 }
                    cnt[$1, $3]++; per[$1]++
                    if ($1 == "lr" && $3 != "none") { r = $0; gsub(/  +/, "  ", r); sub(/^ *lr +/, "", r); lrs[++nlr] = r }
                    m = maps(); split(m, ab, "/")
                    started = (($3 != "none" && $3 != "n/a") || ab[1] + 0 > 0)
                    complete = (($3 == "done" || $3 == "n/a") && ab[1] == ab[2])
                    if (started && !complete) { nopen++; if (nopen <= 40) { gsub(/  +/, "  "); rows[nopen] = $0 } }
                }
                END {
                    printf "table of the runs (python scripts/22_run_queue.py --list): %d runs\n", total
                    ns = split("done n/a running stopped failed none", st, " ")
                    for (i = 1; i <= nt; i++) {
                        line = ""
                        for (j = 1; j <= ns; j++) if (cnt[tiers[i], st[j]] > 0) line = line (line == "" ? "" : ", ") cnt[tiers[i], st[j]] " " st[j]
                        printf "    %-10s %3d runs:  %s\n", tiers[i], per[tiers[i]], line
                    }
                    if (nlr > 0) {
                        print "learning rate check (run, state, number of epochs, best value on the validation chips, hours):"
                        for (i = 1; i <= nlr; i++) print "    " lrs[i]
                    }
                    if (nopen == 0) { print "runs that were started and are not complete: none"; exit }
                    printf "runs that were started and are not complete (training not done, or maps missing): %d", nopen
                    if (nopen > 40) printf ", the first 40 are shown"
                    printf "\n    %s\n", head
                    for (i = 1; i <= nopen && i <= 40; i++) print "    " rows[i]
                }' | cut -c1-290
        else
            echo "table of the runs: python scripts/22_run_queue.py --list gave no table. Its last lines:"
            printf '%s\n' "$x" | tail -n 8 | cut -c1-290 | indent
        fi
    fi

    # ---------------------------------------------------------------- 6
    say "6. Use of the GPU (last 3 epoch lines of the newest log of each training job)"
    shown=0
    for f in "${NEWEST[@]}"; do
        x="$(cleanf "$f" | grep -E ': epoch [0-9]+/[0-9]+ loss ' | tail -n 3)"
        if [ -n "$x" ] && [ "$shown" -lt 12 ]; then
            shown=$((shown + 1))
            echo "$f   (${LOG_STATE[$f]:-})"
            printf '%s\n' "$x" | indent
        fi
    done
    if [ "$shown" = 0 ]; then
        echo "no training log yet"
    else
        echo "chips/s = speed. data wait = share of the epoch spent waiting for the data (high: the loader holds the GPU back)."
        echo "GPU a of b GB = most memory used (far below b: the batch size can be raised). The values are judged against the pilot."
    fi

    # ---------------------------------------------------------------- 7
    say "7. Results"
    s="$WORK/comparisons/summary_products.csv"
    if [ -s "$s" ]; then
        echo "comparisons/summary_products.csv   ($(wc -l < "$s" | tr -d ' ') lines, written $(mtime "$s"))."
        echo "Whole domain, only the years that no product has seen in training:"
        # the label of a product is text in quotes with commas in it: it is taken out before the line is cut at the commas
        sed 's/"[^"]*"//' "$s" | awk -F, '
            NR == 1 { printf "%-48s %7s %8s %11s %7s %7s %13s\n", "product", "n_years", "F1_corn", "F1_soybean", "OA", "mIoU", "rmse_rowcrop"; next }
            $3 == "all" && $4 == "unseen" {
                n++
                if (n <= 60) printf "%-48s %7s %8s %11s %7s %7s %13s\n", $1, $5, $6, $7, $8, $9, $10
            }
            END { if (n > 60) printf "... and %d more products\n", n - 60 }' | indent
        for f in "$WORK"/comparisons/compare__*.csv; do
            echo "also there: comparisons/$(basename "$f")   ($(wc -l < "$f" | tr -d ' ') lines, written $(mtime "$f"))"
        done
    else
        echo "no table of all products yet (comparisons/summary_products.csv is made by the job evaluate)"
        shown=0
        count=0
        for d in "$WORK"/products/*/; do
            p="$(basename "$d")"
            f="${d}tables/table3_domain_by_year.csv"
            if [ -s "$f" ]; then
                count=$((count + 1))
                if [ "$shown" -lt 4 ]; then
                    shown=$((shown + 1))
                    echo "products/$p/tables/table3_domain_by_year.csv   (domain, by year and stratum; written $(mtime "$f")):"
                    head -n 14 "$f" | cut -c1-290 | indent
                fi
            elif [ -f "${d}tables/confusion_huc12.parquet" ]; then
                echo "products/$p: only the confusion table exists (parquet, not readable as text). Step 04 writes the tables as text."
                echo "    On Argon, after  source argon/env.sh :   HLSEVAL_PRODUCT=$p python scripts/04_metrics.py"
            fi
        done
        if [ "$count" -gt "$shown" ]; then
            echo "... and $((count - shown)) more products with this table"
        fi
        if [ "$count" = 0 ]; then
            echo "no product has been evaluated yet"
        fi
    fi

    # ---------------------------------------------------------------- 8
    say "8. Logs (jobs that did not finish well first, then the newest log of each job name)"
    if [ "${#BAD_LOGS[@]}" = 0 ] && [ "${#RUN_LOGS[@]}" = 0 ] && [ "${#REST_LOGS[@]}" = 0 ]; then
        echo "no log in $REPO/logs yet"
    fi
    k=0
    local short=0 left=""
    for f in "${BAD_LOGS[@]}" "${RUN_LOGS[@]}"; do
        k=$((k + 1))
        if [ "$k" -le "$FULL_MAX" ]; then
            show_log "$f" 25 20
        elif [ "$short" -lt "$SHORT_MAX" ]; then
            short=$((short + 1))
            show_log "$f" 10 8
        else
            left="$left    $f   ${LOG_STATE[$f]}"$'\n'
        fi
    done
    for f in "${REST_LOGS[@]}"; do
        if [ "$short" -lt "$SHORT_MAX" ]; then
            short=$((short + 1))
            if [ "${LOG_KIND[$f]}" = old ]; then
                show_log "$f" 10 8
            else
                show_log "$f" 10 0
            fi
        else
            left="$left    $f   ${LOG_STATE[$f]}"$'\n'
        fi
    done
    if [ -n "$left" ]; then
        echo "more logs, not shown (the complete log of one job:  bash argon/report.sh --job <number>):"
        printf '%s' "$left" | head -n 25
    fi

    # ---------------------------------------------------------------- 9, only with --job
    for id in $ASKED; do
        say "9. Complete log of job $id"
        if [ -f "$LEDGER" ]; then
            awk -F'\t' -v id="$id" '$2 == id { print "submitted " $1 "   code " $3 "   words: " $4 }' "$LEDGER" | cut -c1-290
        fi
        if [ "$HAVE_Q" = 1 ]; then
            if q_alive "$id"; then
                echo "the scheduler lists it:"
                printf '%s\n' "$QS" | awk -v id="$id" '$1 == id' | head -n 12 | cut -c1-200 | indent
                qstat -j "$id" 2>/dev/null | grep -i '^error reason' | head -n 3 | cut -c1-280 | indent
            elif command -v qacct >/dev/null 2>&1; then
                x="$(timeout 120 qacct -j "$id" 2>/dev/null \
                    | grep -E '^(qname|hostname|taskid|start_time|end_time|failed|exit_status|ru_wallclock|maxvmem) ' \
                    | tail -n 18 | sed 's/  */ /g; s/ *$//' | cut -c1-200)"
                if [ -n "$x" ]; then
                    echo "accounting of the scheduler (qacct -j $id), the last records:"
                    printf '%s\n' "$x" | indent
                else
                    echo "accounting of the scheduler (qacct -j $id): no record"
                fi
            fi
        fi
        list=(logs/*.o"$id" logs/*.o"$id".*)
        if [ "${#list[@]}" = 0 ]; then
            echo "no log of job $id in $REPO/logs"
            continue
        fi
        n=$((800 / ${#list[@]}))
        if [ "$n" -lt 60 ]; then
            n=60
        fi
        for f in "${list[@]}"; do
            show_whole "$f" "$n"
        done
    done
}

# ================================================================== write the file
PART="$OUT.part"
if ! : > "$PART" 2>/dev/null; then
    OUT="$HOME/crops_report.txt"
    PART="$OUT.part"
    if ! : > "$PART" 2>/dev/null; then
        echo "REPORT NOT WRITTEN: neither $ROOT nor $HOME can be written from this computer."
        exit 1
    fi
    echo "The project folder cannot be written from this computer. The report goes to $OUT"
fi
SUMMARY=""
report > "$PART" 2>&1
lines="$(wc -l < "$PART" | tr -d ' ')"
{
    echo
    echo "END OF REPORT ($((lines + 2)) lines). When this line is missing in a copy, the copy was cut."
} >> "$PART"
cut -c1-300 "$PART" > "$OUT"
rm -f "$PART"

copy="logs/reports/report_$(date '+%Y%m%d_%H%M%S').txt"
if mkdir -p logs/reports 2>/dev/null && cp "$OUT" "$copy" 2>/dev/null; then
    echo "copy kept:        $REPO/$copy"
else
    echo "copy kept:        no (logs/reports cannot be written from this computer)"
fi
echo "report written:   $OUT   ($(wc -l < "$OUT" | tr -d ' ') lines, $(hsize "$OUT"))"
if [ -n "$SCHED_NOTE" ]; then
    echo "$SCHED_NOTE"
fi
if [ -n "$SUMMARY" ]; then
    echo "submitted jobs:   $SUMMARY"
fi
echo
echo "REPORT DONE. Send the file $OUT"
echo "To see it on the screen and copy it:   cat $OUT"
