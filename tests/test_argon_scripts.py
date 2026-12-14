"""The shell scripts of the Argon workflow, run against a made-up scheduler (no cluster needed).

    argon/job_start.sh   first and last lines of a job log, version of the code, one job per stage
    argon/submit.sh      submits a job safely and keeps a record
    argon/update.sh      gets the new code safely

The made-up qsub, qstat keep their jobs in a folder: a job is "alive" while its number is in the file alive.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "core.autocrlf=false"]

QSUB = r"""#!/bin/bash
n=$(( $(cat "$FAKE_SGE/next" 2>/dev/null || echo 100) + 1 ))
echo "$n" > "$FAKE_SGE/next"
echo "$n" >> "$FAKE_SGE/alive"
printf '%s\n' "$*" >> "$FAKE_SGE/calls"
case " $* " in
    *" -t "*) echo "$n.2018-2025:1" ;;
    *) echo "$n" ;;
esac
"""
QSTAT = r"""#!/bin/bash
if [ "$1" = -j ]; then
    if grep -qx "$2" "$FAKE_SGE/alive" 2>/dev/null; then
        echo "job_number:                 $2"
        echo "cwd:                        ${FAKE_CWD:-$PWD}"
        exit 0
    fi
    echo "Following jobs do not exist: $2" >&2
    exit 1
fi
echo "job-ID  prior   name       user         state"
echo "-------------------------------------------------"
while read -r j; do echo "$j 0.5 x u r"; done < "$FAKE_SGE/alive"
"""


def usable(bash):
    """On Windows, the first bash can be the launcher of WSL without a Linux in it. Git Bash answers."""
    if not bash:
        return False
    try:
        return subprocess.run([bash, "-c", "echo ok"], capture_output=True, text=True, timeout=60).stdout.strip() == "ok"
    except (OSError, subprocess.SubprocessError):
        return False


pytestmark = pytest.mark.skipif(not usable(BASH), reason="no bash on this computer")


def git(cwd, *args):
    r = subprocess.run([*GIT, *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def bash(cwd, command, sge=None, scheduler=True, **env):
    """Run a command with bash in cwd. With sge, the made-up scheduler commands come first on the PATH."""
    full = dict(os.environ)
    for name in ("JOB_ID", "JOB_NAME", "SGE_TASK_ID", "CROPS_COMMIT", "CROPS_SUBMIT_COMMIT", "RESTARTED", "QUEUE"):
        full.pop(name, None)
    full.update(env)
    if sge is not None:
        full["FAKE_SGE"] = sge.as_posix()
        if scheduler:                     # the folder is put on the PATH inside bash: there it is a POSIX path
            command = 'export PATH="$(cd "$FAKE_SGE/bin" && pwd):$PATH"; ' + command
    r = subprocess.run([BASH, "-c", command], cwd=cwd, capture_output=True, text=True, env=full, timeout=300)
    return r.returncode, r.stdout + r.stderr


@pytest.fixture
def clone(tmp_path):
    """A small repository with the scripts of argon/, and the folder of the made-up scheduler."""
    repo = tmp_path / "proj" / "crops_eval"
    (repo / "argon" / "jobs").mkdir(parents=True)
    for name in ("job_start.sh", "submit.sh", "update.sh"):
        shutil.copy(ROOT / "argon" / name, repo / "argon" / name)
    (repo / "argon" / "jobs" / "work.job").write_bytes(b"#!/bin/bash\n#$ -N work\necho work\n")
    (repo / "code.py").write_bytes(b"x = 1\n")
    (repo / ".gitignore").write_bytes(b"logs/\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "first")
    sge = tmp_path / "sge"
    (sge / "bin").mkdir(parents=True)
    for name, text in (("qsub", QSUB), ("qstat", QSTAT)):
        (sge / "bin" / name).write_bytes(text.encode())
        os.chmod(sge / "bin" / name, 0o755)
    (sge / "alive").write_bytes(b"")
    return repo, sge


# ------------------------------------------------------------------ job_start.sh
def test_every_log_has_a_start_and_an_end_line(clone):
    repo, sge = clone
    code, out = bash(repo, 'source argon/job_start.sh --tier t0; echo "CODE=$CROPS_COMMIT"; exit 3',
                     JOB_ID="77", JOB_NAME="t0", SGE_TASK_ID="undefined", CROPS_SUBMIT_COMMIT="abc1234")
    commit = git(repo, "rev-parse", "--short", "HEAD")
    lines = out.splitlines()
    assert code == 3
    assert lines[0].startswith("JOB START  t0  job 77  task   node ")
    assert lines[1].startswith(f"JOB START  code {commit}  (at submission abc1234)") and lines[1].endswith("words: --tier t0")
    assert f"CODE={commit}" in lines
    assert lines[-1].startswith("JOB END  t0  job 77  task   exit code 3  0 min")


def test_a_failing_step_still_gives_the_end_line(clone):
    repo, sge = clone
    code, out = bash(repo, "source argon/job_start.sh; set -e; false; echo NOT REACHED", JOB_ID="78", JOB_NAME="prepare")
    assert code == 1 and "NOT REACHED" not in out and "exit code 1" in out.splitlines()[-1]


def test_a_changed_file_is_seen_in_the_version(clone):
    repo, sge = clone
    (repo / "code.py").write_bytes(b"x = 2\n")
    code, out = bash(repo, 'source argon/job_start.sh; echo "CODE=$CROPS_COMMIT"')
    assert f"CODE={git(repo, 'rev-parse', '--short', 'HEAD')}+changed" in out


def test_an_update_during_the_job_is_reported(clone):
    repo, sge = clone
    code, out = bash(repo, "source argon/job_start.sh; echo y = 1 > new.py; git add new.py; "
                           "git -c user.name=t -c user.email=t@example.org commit -q -m second")
    assert "WARNING the code of this folder changed while the job ran" in out


def test_one_job_per_stage(clone):
    repo, sge = clone
    (sge / "alive").write_bytes(b"201\n")
    run = "source argon/job_start.sh; crops_lock hls_2023; echo WORKING; cat logs/locks/hls_2023"
    code, out = bash(repo, run + "; sleep 0", sge, JOB_ID="201", SGE_TASK_ID="2023")
    assert code == 0 and "WORKING" in out and "201.2023" in out
    assert not (repo / "logs" / "locks" / "hls_2023").exists()                  # given back at the end

    (repo / "logs" / "locks" / "hls_2023").write_bytes(b"201.2023\n")           # job 201 is still working on it
    code, out = bash(repo, run, sge, JOB_ID="202", SGE_TASK_ID="2023")
    assert code == 2 and "WORKING" not in out and "job 201 is already working on 'hls_2023'" in out
    assert "exit code 2" in out.splitlines()[-1]
    assert (repo / "logs" / "locks" / "hls_2023").read_text().strip() == "201.2023"   # the lock of the other job stays

    code, out = bash(repo, run, sge, JOB_ID="201", SGE_TASK_ID="2023", RESTARTED="1")   # the same job, started again
    assert code == 0 and "WORKING" in out

    (repo / "logs" / "locks" / "hls_2023").write_bytes(b"201.2023\n")
    (sge / "alive").write_bytes(b"")                                            # job 201 ended without giving it back
    code, out = bash(repo, run, sge, JOB_ID="203", SGE_TASK_ID="2023")
    assert code == 0 and "WORKING" in out


LOCKING_JOBS = sorted(p.name for p in (ROOT / "argon" / "jobs").glob("*.job") if "crops_lock" in p.read_text())


@pytest.mark.parametrize("job", LOCKING_JOBS)
def test_the_first_job_of_a_stage_gets_past_the_lock(clone, job):
    """The head of the real job file, as far as its lock, when no job ever worked on the stage.

    On Argon the first jobs prepare and hls ended at once with exit code 1 and no message: the job files
    stop at the first failing command (set -e), and reading a lock that does not exist yet counted as one.
    """
    repo, sge = clone
    lines = (ROOT / "argon" / "jobs" / job).read_text().splitlines()
    first = next(k for k, line in enumerate(lines) if line.startswith("source argon/job_start.sh"))
    last = next(k for k, line in enumerate(lines) if line.startswith("crops_lock"))
    head = "\n".join(lines[first:last + 1])
    assert not (repo / "logs" / "locks").exists()
    code, out = bash(repo, head + "\necho AFTER THE LOCK\n", sge, JOB_ID="301", SGE_TASK_ID="2023", JOB_NAME=job[:-4])
    assert code == 0 and "AFTER THE LOCK" in out, out
    assert "exit code 0" in out.splitlines()[-1]


def test_a_job_that_stops_at_once_says_why(clone):
    """A command of the frame that fails must leave a line in the log, not only the exit code."""
    repo, sge = clone
    code, out = bash(repo, "source argon/job_start.sh; set -e; cat no_such_file 2>/dev/null; echo NOT REACHED",
                     JOB_ID="302", JOB_NAME="prepare")
    assert code == 1 and "NOT REACHED" not in out
    assert "STOPPED at line" in out and "cat no_such_file" in out and "exit code 1" in out.splitlines()[-1]


# ------------------------------------------------------------------ submit.sh
def test_submit_records_the_job(clone):
    repo, sge = clone
    code, out = bash(repo, "bash argon/submit.sh -N unet argon/jobs/work.job --tier t1 t2 --only unet", sge)
    commit = git(repo, "rev-parse", "--short", "HEAD")
    assert code == 0 and f"SUBMITTED job 101   code {commit}   log logs/unet.o101" in out
    when, job, version, words = (repo / "logs" / "submitted.tsv").read_text().rstrip("\n").split("\t")
    assert (job, version, words) == ("101", commit, "-N unet argon/jobs/work.job --tier t1 t2 --only unet")
    call = (sge / "calls").read_text()
    assert f"-terse -v CROPS_SUBMIT_COMMIT={commit} -N unet argon/jobs/work.job --tier t1 t2 --only unet" in call

    code, out = bash(repo, "bash argon/submit.sh -N unet argon/jobs/work.job --tier t1 t2 --only unet", sge)
    assert code == 1 and "NOT SUBMITTED: job 101" in out                        # the same words, still alive
    (sge / "alive").write_bytes(b"")
    code, out = bash(repo, "bash argon/submit.sh -N unet argon/jobs/work.job --tier t1 t2 --only unet", sge)
    assert code == 0 and "SUBMITTED job 102" in out                             # the first job ended


def test_submit_reads_the_number_of_an_array_job_and_the_name_of_the_file(clone):
    repo, sge = clone
    code, out = bash(repo, "bash argon/submit.sh -t 2023 argon/jobs/work.job", sge)
    assert code == 0 and "SUBMITTED job 101 " in out and "log logs/work.o101" in out
    assert (repo / "logs" / "submitted.tsv").read_text().split("\t")[1] == "101"


def test_submit_refuses_what_would_not_be_traceable(clone):
    repo, sge = clone
    code, out = bash(repo, "bash argon/submit.sh argon/jobs/work.job", sge, scheduler=False)
    if shutil.which("qsub") is None:                                            # not on a cluster
        assert code == 1 and "has no scheduler" in out
    code, out = bash(repo, "bash argon/submit.sh argon/jobs/absent.job", sge)
    assert code == 1 and "there is no file argon/jobs/absent.job" in out
    code, out = bash(repo, "bash argon/submit.sh --tier t0", sge)
    assert code == 1 and "How to use" in out
    (repo / "code.py").write_bytes(b"x = 2\n")
    code, out = bash(repo, "bash argon/submit.sh argon/jobs/work.job", sge)
    assert code == 1 and "code.py" in out and "NOT SUBMITTED: the files above were changed" in out
    assert not (repo / "logs" / "submitted.tsv").exists()


# ------------------------------------------------------------------ update.sh
@pytest.fixture
def remote(clone, tmp_path):
    """'GitHub' (a bare repository), the clone as the folder on the cluster, and a second clone as the laptop."""
    repo, sge = clone
    hub = tmp_path / "hub.git"
    git(tmp_path, "clone", "-q", "--bare", str(repo), str(hub))
    git(repo, "remote", "add", "origin", str(hub))
    git(repo, "fetch", "-q", "origin")
    laptop = tmp_path / "laptop"
    git(tmp_path, "clone", "-q", str(hub), str(laptop))

    def push(name="more.py", text=b"y = 1\n"):
        (laptop / name).write_bytes(text)
        git(laptop, "add", "-A")
        git(laptop, "commit", "-q", "-m", f"change {name}")
        git(laptop, "push", "-q", "origin", "HEAD")
        return git(laptop, "rev-parse", "--short", "HEAD")

    return repo, sge, push


def test_update_takes_the_new_code(remote):
    repo, sge, push = remote
    old = git(repo, "rev-parse", "--short", "HEAD")
    code, out = bash(repo, "bash argon/update.sh", sge)
    assert code == 0 and f"ALREADY UP TO DATE   {old}" in out
    new = push()
    code, out = bash(repo, "bash argon/update.sh", sge)
    assert code == 0 and f"UPDATED {old} -> {new}" in out and "Run the tests before the next step" in out
    assert git(repo, "rev-parse", "--short", "HEAD") == new and (repo / "more.py").exists()
    assert f"UPDATED {old} -> {new}" in (repo / "logs" / "updates.log").read_text()


def test_update_waits_for_the_jobs_of_this_folder(remote):
    repo, sge, push = remote
    old, new = git(repo, "rev-parse", "--short", "HEAD"), push()
    (sge / "alive").write_bytes(b"301\n")
    code, out = bash(repo, "bash argon/update.sh", sge)
    assert code == 1 and "NOT UPDATED: jobs of this folder are waiting or running: 301" in out
    assert git(repo, "rev-parse", "--short", "HEAD") == old
    code, out = bash(repo, "bash argon/update.sh", sge, FAKE_CWD="/another/folder")    # a job of another project
    assert code == 0 and f"UPDATED {old} -> {new}" in out


def test_update_refuses_local_changes_and_local_commits(remote):
    repo, sge, push = remote
    push()
    (repo / "code.py").write_bytes(b"x = 2\n")
    code, out = bash(repo, "bash argon/update.sh", sge)
    assert code == 1 and "code.py" in out and "NOT UPDATED: the files above were changed" in out
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "made on the cluster")
    code, out = bash(repo, "bash argon/update.sh", sge)
    assert code == 1 and "NOT UPDATED: this folder has commits that GitHub does not have" in out


def test_update_without_a_scheduler_reads_the_record_and_the_logs(remote):
    """IDAS has no qstat: a job counts as alive until its log ends with a JOB END line."""
    repo, sge, push = remote
    if shutil.which("qstat"):
        pytest.skip("this computer has a scheduler")
    old, new = git(repo, "rev-parse", "--short", "HEAD"), push()
    logs = repo / "logs"
    logs.mkdir()
    (logs / "submitted.tsv").write_bytes(b"2026-12-12 10:00:00\t401\tabc\targon/jobs/work.job\n"
                                         b"2026-12-12 11:00:00\t402\tabc\t-N unet argon/jobs/work.job\n")
    (logs / "work.o401").write_bytes(b"JOB START  work  job 401\nJOB START  code abc  x\nJOB END  work  job 401  exit code 0\n")
    code, out = bash(repo, "bash argon/update.sh", sge, scheduler=False)                # 402 has no log: waiting
    assert code == 1 and "no scheduler on this computer" in out and "waiting or running: 402" in out
    (logs / "unet.o402").write_bytes(b"JOB START  unet  job 402\nJOB START  code abc  x\nepoch 1\n")
    code, out = bash(repo, "bash argon/update.sh", sge, scheduler=False)                # 402 runs
    assert code == 1 and "waiting or running: 402" in out
    with open(logs / "unet.o402", "ab") as fh:                                          # interrupted, started again, ended
        fh.write(b"JOB START  unet  job 402\nJOB START  code abc  x\nJOB END  unet  job 402  exit code 0\n")
    code, out = bash(repo, "bash argon/update.sh", sge, scheduler=False)
    assert code == 0 and f"UPDATED {old} -> {new}" in out

    newer = push("again.py")
    with open(logs / "submitted.tsv", "ab") as fh:
        fh.write(b"2026-12-12 12:00:00\t403\tabc\targon/jobs/work.job\n")               # cancelled before it started
    code, out = bash(repo, "bash argon/update.sh", sge, scheduler=False)
    assert code == 1 and "waiting or running: 403" in out
    code, out = bash(repo, "bash argon/update.sh --force", sge, scheduler=False)
    assert code == 0 and f"UPDATED {new} -> {newer}" in out


# ------------------------------------------------------------------ the job files
def test_job_files_follow_the_conventions():
    """What makes the logs readable by one rule, and the files safe to copy between Windows and the cluster."""
    jobs = sorted((ROOT / "argon" / "jobs").glob("*.job"))
    assert len(jobs) >= 10
    for f in jobs + sorted((ROOT / "argon").glob("*.sh")):
        raw = f.read_bytes()
        assert b"\r" not in raw, f"{f.name} has Windows line ends"
        r = subprocess.run([BASH, "-n", f.as_posix()], capture_output=True, text=True)
        assert r.returncode == 0, f"{f.name}: {r.stderr}"
    for f in jobs:
        text = f.read_text(encoding="utf-8")
        for needed in ("#$ -cwd", "#$ -j y", "#$ -o logs/", 'source argon/env.sh || exit 1\nsource argon/job_start.sh "$@"\n'):
            assert needed in text, f"{f.name} lacks: {needed}"
        assert "qsub " not in text, f"{f.name} still tells to use qsub"
