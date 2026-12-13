#!/bin/bash
# Get the new version of the code from GitHub, safely. Use it instead of "git pull".
#
#     bash argon/update.sh
#
# It works on an Argon login node, and in a terminal of IDAS when the storage share is mounted there
# (the same folder, seen at ~/LSS/<share>/crops_paper1/crops_eval). It needs bash and git only.
#
# The code is not updated when
#   - a file of the code was changed in this folder (changes are made on the laptop, never here)
#   - a job of this folder is waiting or running: the job would continue with other code than it started with
#   - this folder has commits that GitHub does not have
# Last line: ALREADY UP TO DATE <version>,  UPDATED <old> -> <new>,  or NOT UPDATED: <reason>.
# Every update is added to logs/updates.log.
#
#     bash argon/update.sh --force      update although jobs look alive. Only when you know that none is
#                                       (a job that was cancelled leaves no end line in its log)
#
# Written for bash 4.2 and git 1.8 (CentOS 7 of Argon): no "git -C".
# The work is inside a function, so the whole file is read before the update replaces it.

# Jobs of this folder that the scheduler knows (waiting, running, held). Needs qstat.
alive_by_scheduler() {
    local id
    for id in $(qstat -u "${USER:-$(id -un)}" 2>/dev/null | awk 'NR > 2 {print $1}' | sort -u); do
        if qstat -j "$id" 2>/dev/null | grep -q -e "^cwd: *$PWD\$" -e "^cwd: *$(pwd -P)\$"; then
            printf ' %s' "$id"
        fi
    done
}

# The same without a scheduler (IDAS): jobs of the record logs/submitted.tsv that have no log yet
# (waiting) or whose log does not finish with a JOB END line (running, or stopped from outside).
alive_by_logs() {
    local when id c w f last found
    [ -f logs/submitted.tsv ] || return 0
    while IFS=$'\t' read -r when id c w; do
        found=0
        for f in logs/*.o"$id" logs/*.o"$id".*; do
            [ -f "$f" ] || continue
            found=1
            last="$(grep -e '^JOB START  ' -e '^JOB END  ' "$f" | tail -n 1)"
            if [ "${last#JOB END}" = "$last" ]; then      # the last frame line is not an end line
                printf ' %s' "$id"
                continue 2
            fi
        done
        if [ "$found" = 0 ]; then
            printf ' %s' "$id"
        fi
    done < logs/submitted.tsv
}

main() {
    cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    local force=0 old new branch changed alive files
    if [ "${1:-}" = --force ]; then
        force=1
    fi
    if ! old="$(git rev-parse --short HEAD 2>&1)"; then
        echo "$old"
        echo "NOT UPDATED: git does not work in $(pwd). Send the lines above."
        exit 1
    fi
    branch="$(git rev-parse --abbrev-ref HEAD)"
    echo "computer $(hostname)   folder $(pwd)   branch $branch   code $old"

    changed="$(git -c core.fileMode=false status --porcelain --untracked-files=no)"
    if [ -n "$changed" ]; then
        echo "$changed"
        echo "NOT UPDATED: the files above were changed in this folder. Send these lines."
        echo "Nothing is edited here: changes are made on the laptop and arrive with this command."
        exit 1
    fi

    if command -v qstat >/dev/null 2>&1; then
        alive="$(alive_by_scheduler)"
    else
        echo "no scheduler on this computer: the jobs are judged from logs/submitted.tsv and the logs"
        alive="$(alive_by_logs)"
    fi
    if [ -n "$alive" ]; then
        if [ "$force" = 0 ]; then
            echo "NOT UPDATED: jobs of this folder are waiting or running:$alive"
            echo "A job must end with the code it started with. Wait for them (bash argon/report.sh shows them), then update."
            exit 1
        fi
        echo "jobs that look alive:$alive   (--force: updating anyway)"
    fi

    if ! git fetch -q origin "$branch"; then
        echo "NOT UPDATED: GitHub was not reached, or the branch $branch does not exist there. Send the lines above."
        exit 1
    fi
    new="$(git rev-parse --short FETCH_HEAD)"
    if [ "$new" = "$old" ]; then
        echo "ALREADY UP TO DATE   $old"
        exit 0
    fi
    if [ -z "$(git log --oneline "HEAD..FETCH_HEAD")" ]; then
        echo "NOT UPDATED: this folder ($old) is ahead of GitHub ($new). Send this message."
        exit 1
    fi
    echo "new on GitHub:"
    git log --oneline "HEAD..FETCH_HEAD" | sed 's/^/    /'
    if ! git merge -q --ff-only FETCH_HEAD; then
        echo "NOT UPDATED: this folder has commits that GitHub does not have. Send the lines above."
        exit 1
    fi
    files="$(git diff --name-only "$old" "$new")"
    if printf '%s\n' "$files" | grep -q -e '^requirements' -e '^argon/setup_env.sh$'; then
        echo "The list of packages changed. On an Argon login node run:   bash argon/setup_env.sh"
    fi
    if printf '%s\n' "$files" | grep -q '\.py$'; then
        echo "Python files changed. Run the tests before the next step:   bash argon/submit.sh argon/jobs/tests.job"
    fi
    mkdir -p logs
    echo "UPDATED $old -> $new   $(date '+%Y-%m-%d %H:%M:%S')   on $(hostname)" | tee -a logs/updates.log
}
main "$@"
