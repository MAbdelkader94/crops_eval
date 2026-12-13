#!/bin/bash
# Submit a job to the scheduler of Argon, safely, and keep a record of it.
#
#     bash argon/submit.sh argon/jobs/prepare.job
#     bash argon/submit.sh -t 2023 argon/jobs/hls.job
#     bash argon/submit.sh -N unet argon/jobs/gpu.job --tier t1 t2 --only unet
#
# The words are the ones that would follow qsub. Before the job is handed over, the script checks that
#   - this computer has the scheduler (an Argon login node)
#   - no file of the code was changed in this folder, so the job runs a version that is on GitHub
#   - the same words are not already waiting or running
# Then it adds one line to logs/submitted.tsv:   time <tab> job number <tab> code version <tab> words
#
# Written for bash 4.2 and git 1.8 (CentOS 7 of Argon): no "git -C".
main() {
    cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    local ledger=logs/submitted.tsv words="$*" job_file="" name="" changed commit when id c w out arg prev=""

    for arg in "$@"; do
        if [ "$prev" = -N ]; then
            name="$arg"
        fi
        if [ -z "$job_file" ] && [ "${arg%.job}" != "$arg" ]; then
            job_file="$arg"
        fi
        prev="$arg"
    done
    if [ -z "$job_file" ]; then
        echo "How to use:   bash argon/submit.sh [options of qsub] argon/jobs/<name>.job [words for the job]"
        echo "The job files:"
        ls argon/jobs/*.job | sed 's/^/    /'
        exit 1
    fi
    if [ ! -f "$job_file" ]; then
        echo "NOT SUBMITTED: there is no file $job_file in $(pwd)"
        exit 1
    fi
    if ! command -v qsub >/dev/null 2>&1; then
        echo "NOT SUBMITTED: this computer ($(hostname)) has no scheduler. Jobs are submitted on an Argon login node:"
        echo "    ssh YOUR_HAWKID@argon.hpc.uiowa.edu"
        exit 1
    fi
    if ! commit="$(git rev-parse --short HEAD 2>/dev/null)"; then
        echo "NOT SUBMITTED: git does not work in $(pwd). Send this message."
        exit 1
    fi
    changed="$(git -c core.fileMode=false status --porcelain --untracked-files=no)"
    if [ -n "$changed" ]; then
        echo "$changed"
        echo "NOT SUBMITTED: the files above were changed in this folder, so the job would not run a version of the"
        echo "code that is on GitHub. Send these lines. Nothing is edited on Argon: changes are made on the laptop."
        exit 1
    fi
    if [ -f "$ledger" ]; then
        while IFS=$'\t' read -r when id c w; do
            if [ "$w" = "$words" ] && qstat -j "$id" >/dev/null 2>&1; then
                echo "NOT SUBMITTED: job $id (submitted $when) has the same words and is still waiting or running."
                echo "Look at it with:   bash argon/report.sh"
                exit 1
            fi
        done < "$ledger"
    fi

    mkdir -p logs
    if ! out="$(qsub -terse -v CROPS_SUBMIT_COMMIT="$commit" "$@" 2>&1)"; then
        echo "$out"
        echo "NOT SUBMITTED: the scheduler refused the job. Send the lines above."
        exit 1
    fi
    id="$(printf '%s\n' "$out" | tail -n 1)"
    id="${id%%.*}"                                # an array job answers 1234567.2018-2025:1
    case "$id" in
        ''|*[!0-9]*)
            echo "$out"
            echo "NOT RECORDED: the answer of the scheduler is not a job number. Look at your jobs with:   qstat -u \$USER"
            exit 1 ;;
    esac
    printf '%s\t%s\t%s\t%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$id" "$commit" "$words" >> "$ledger"
    if [ -z "$name" ]; then
        name="$(sed -n 's/^#\$ *-N  *//p' "$job_file" | head -n 1)"
    fi
    echo "SUBMITTED job $id   code $commit   log logs/${name:-<name>}.o$id"
    echo "Status of everything, in one file:   bash argon/report.sh"
}
main "$@"
