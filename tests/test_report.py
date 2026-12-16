"""The status report (argon/report.sh) on a made-up project folder, with made-up logs and a made-up scheduler.

The report is a bash script, so the tests need bash and git. They are skipped where bash does not work
(on Windows, "bash" can be the launcher of WSL without a Linux system behind it). The made-up qstat and
qacct come first on PATH, so the same tests also run inside a batch job on Argon, where the real ones exist.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
MARKER = "SECRET-MARKER-9f3a"                      # stands for the Earthdata password
HEADINGS = ["== 1. Where and which code", "== 2. Free space of the project folder", "== 3. Scheduler: jobs of this folder",
            "== 4. Submitted jobs", "== 5. Progress on disk", "== 6. Use of the GPU", "== 7. Results", "== 8. Logs"]


def bash_works():
    if not BASH or not shutil.which("git"):
        return False
    try:
        r = subprocess.run([BASH, "-c", "echo ok"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.stdout.strip() == "ok"


pytestmark = pytest.mark.skipif(not bash_works(), reason="bash or git does not work on this computer")


def put(path, text, mtime=None, mode=None):
    """Write a text file with Unix line ends, optionally with a time of last change and a mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    if mtime:
        os.utime(path, (mtime, mtime))
    if mode:
        os.chmod(path, mode)
    return path


def start(name, job, task="", restarted=0, gpu="", words=""):
    return (f"JOB START  {name}  job {job}  task {task}  node argon-node-07  queue IFC  slots 8  restarted {restarted}  GPU {gpu}\n"
            f"JOB START  code abc1234  (at submission abc1234)  2026-12-12 08:00:00  words: {words}\n")


def end(name, job, code, task="", minutes=5):
    return f"JOB END  {name}  job {job}  task {task}  exit code {code}  {minutes} min  2026-12-12 09:00:00\n"


def epoch(run, k, mark=""):
    return (f"{run}: epoch {k}/40 loss 0.{6000 - k * 10} val miou 0.4{k:03d}{mark} | 85.2 chips/s, data wait 12%, "
            f"GPU 9.8 of 22.5 GB, 3.1 min\n")


QSTAT = r"""#!/bin/bash
# made-up qstat of the tests
if [ "$1" = -u ]; then
    echo "job-ID  prior   name       user         state submit/start at     queue                          slots ja-task-ID "
    echo "-----------------------------------------------------------------------------------------------------------------"
    echo "    103 0.50500 unet       someone      r     12/12/2026 08:00:11 all.q@argon-itf-bx47-12.hpc.ui    12        "
    echo "    104 0.00000 p300       someone      qw    12/12/2026 08:01:00                                   12        "
    echo "    106 0.50500 hls        someone      r     12/12/2026 08:02:00 IFC@argon-lc-i18-07.hpc.uiowa.     8 2020"
    echo "    106 0.00000 hls        someone      qw    12/12/2026 08:02:00                                    8 2021"
    echo "    107 0.00000 chips      someone      Eqw   12/12/2026 08:03:00                                    8        "
    echo "    109 0.50500 lgbm       someone      r     12/12/2026 08:04:00 IFC@argon-lc-i18-08.hpc.uiowa.    32        "
    echo "    110 0.00000 rawjob     someone      hqw   12/12/2026 08:05:00                                    2        "
    for t in $(seq 17 48); do
        echo "    900 0.50500 bigarray   someone      r     12/11/2026 20:00:00 IFC@argon-lc-i18-09.hpc.uiowa.     4 $t"
    done
    echo "    900 0.00000 bigarray   someone      qw    12/11/2026 20:00:00                                    4 49-400:1"
    exit 0
fi
if [ "$1" = -j ]; then
    case "$2" in
        103|104|106|107|109|110)
            echo "=============================================================="
            echo "job_number:                 $2"
            echo "sge_o_workdir:              $FAKE_CWD"
            echo "cwd:                        $FAKE_CWD"
            if [ "$2" = 107 ]; then
                echo "error reason    1:          12/12/2026 08:03:01 [1234:5678]: error: can't chdir to /nowhere: No such file or directory"
            fi
            exit 0 ;;
        900)
            echo "job_number:                 900"
            echo "cwd:                        /Dedicated/another/folder"
            exit 0 ;;
    esac
    echo "Following jobs do not exist:"
    echo "$2"
    exit 1
fi
exit 1
"""

QACCT = r"""#!/bin/bash
# made-up qacct of the tests
if [ "$1" = -j ] && [ "$2" = 105 ]; then
    echo "=============================================================="
    echo "qname        all.q               "
    echo "hostname     argon-itf-bx47-12.hpc"
    echo "failed       100 : assumedly after job"
    echo "exit_status  137                 "
    echo "ru_wallclock 3600s"
    echo "maxvmem      21.300G"
    exit 0
fi
echo "error: job id $2 not found"
exit 1
"""

PYTHON = r"""#!/bin/bash
# made-up Python of the tests: it only knows the list of the runs
if [ "$1" = scripts/22_run_queue.py ] && [ "$2" = --list ]; then
    echo " tier                                   run_id   train epoch  best hours maps                           problem"
    echo "pilot  pilot-loyo-unet-y2023-d123-b100-full-s0    done     2 0.412  0.05  1/1"
    echo "   t0                     released-released_v1     n/a                    1/8"
    echo "   t0                        released-other_v9     n/a                    0/8"
    echo "   t2        loyo-unet-y2018-d123-b100-full-s0 running     7 0.431        0/1"
    echo "   t2        loyo-unet-y2019-d123-b100-full-s0  failed     3 0.200        0/1 RuntimeError: CUDA out of memory"
    echo "   t2        loyo-unet-y2020-d123-b100-full-s0    none                    0/1"
    echo "   t2        loyo-unet-y2021-d123-b100-full-s0    done    40 0.512  2.10  1/1"
    echo "   lr lr-loyo-unet-y2023-d123-b100-full-s0-lr0.0003    done    22 0.881  1.20  0/0"
    echo "   lr  lr-loyo-unet-y2023-d123-b100-full-s0-lr0.001    none                    0/0"
    echo "8 runs, 3 trained, 1 without training"
    exit 0
fi
echo "made-up python: unknown words $*"
exit 1
"""


def make_project(tmp, python=False, summary=True):
    """<tmp>/proj as on Argon: crops_eval (a git repository with the report script), work, logs, a ledger."""
    proj = tmp / "proj"
    repo = proj / "crops_eval"
    (repo / "argon").mkdir(parents=True)
    for name in ("report.sh", "env.sh"):
        shutil.copy(ROOT / "argon" / name, repo / "argon" / name)
    shutil.copy(ROOT / "config.yaml", repo / "config.yaml")
    put(repo / ".gitignore", "logs/*\n")
    r = subprocess.run([BASH, "-c", "git init -q . && git add -A && git -c user.name=test -c user.email=test@example.com "
                                    "commit -q -m 'first version' && git rev-parse --short HEAD"],
                       cwd=repo, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr

    for name, text in (("qstat", QSTAT), ("qacct", QACCT)):
        put(proj / "fakebin" / name, text, mode=0o755)
    if python:
        put(proj / "env" / "bin" / "python", PYTHON, mode=0o755)

    home = tmp / "home"
    put(home / ".netrc", f"machine urs.earthdata.nasa.gov login someone password {MARKER}\n", mode=0o600)

    # ---- logs. Times of last change: old ones first, so that "the newest log of a name" is defined
    logs = repo / "logs"
    t = 1_797_000_000
    put(logs / "tests.o95", "53 passed, 10 errors in 300.00s\n", t)
    put(logs / "check_cpu.o90", "node argon-node-01   queue IFC   job 90   slots 2\n--- storage\nCHECK PASSED\n", t + 10)
    put(logs / "tests.o101", start("tests", 101) + "........ [100%]\n63 passed in 307.11s (0:05:07)\n" + end("tests", 101, 0), t + 20)
    filler = "".join(f"cdl {2018 + k % 3}: block {k} written\n" for k in range(30))
    put(logs / "prepare.o102", start("prepare", 102) + "ConnectionError: connection reset, try 1 of 6\n" + filler + filler
        + "Traceback (most recent call last):\n  File \"scripts/01_prepare_cdl.py\", line 98, in download_once\n"
        + "requests.exceptions.HTTPError: 500 Server Error for url: https://example.org/2020_30m_cdls.zip\n"
        + end("prepare", 102, 1, minutes=42), t + 30)
    put(logs / "unet.o103", start("unet", 103, gpu=0, words="--tier t1 t2 --only unet")
        + "".join(epoch("loyo-unet-y2018-d123-b100-full-s0", k) for k in range(1, 5))
        + start("unet", 103, restarted=1, gpu=2, words="--tier t1 t2 --only unet")
        + "loyo-unet-y2018-d123-b100-full-s0: continuing after epoch 4\n"
        + "".join(epoch("loyo-unet-y2018-d123-b100-full-s0", k, " *") for k in range(5, 8)), t + 40)
    put(logs / "pilot.o105", start("pilot", 105, gpu=1, words="--tier pilot")
        + epoch("pilot-loyo-unet-y2023-d123-b100-full-s0", 1) + "pilot-loyo-prithvi_v2_300-y2023: 150 training chips\n", t + 50)
    put(logs / "hls.o106.2018", start("hls", 106, task=2018) + "HLS 2018 DONE\n" + end("hls", 106, 0, task=2018, minutes=300), t + 60)
    put(logs / "hls.o106.2019", start("hls", 106, task=2019) + "HTTPError: 503 from the archive\n" + end("hls", 106, 1, task=2019), t + 61)
    put(logs / "hls.o106.2020", start("hls", 106, task=2020) + "   2020: window 1 tile 15TVG done (3 of 96)\n", t + 62)
    progress = "".join(f"\r  {k / 1000:.3f} GB of 1.600 GB" for k in range(1, 1601))
    put(logs / "evaluate.o108", start("evaluate", 108, words="--steps 03,04") + progress + "\n" + "x" * 5000 + "\n"
        + "released-released_v1: steps 03,04 done\n" + end("evaluate", 108, 0, minutes=12), t + 70)
    put(logs / "lgbm.o109", start("lgbm", 109, words="--tier t1 t2") + "lgbm run 1 of 9\n", t + 80)
    put(logs / "bigjob.o111", start("bigjob", 111) + "".join(f"line {k} of the big job\n" for k in range(1, 2501)), t + 90)
    put(logs / "x_unet.o112", start("x_unet", 112) + "map 1 of 2\n" + start("x_unet", 112, restarted=1)
        + end("x_unet", 112, 0, minutes=20), t + 25)
    put(logs / "updates.log", "UPDATED 1111111 -> 2222222   2026-12-10 10:00:00   on argon-login-1\n"
                              "UPDATED 2222222 -> abc1234   2026-12-11 10:00:00   on argon-login-2\n")
    put(logs / "submitted.tsv", "".join(f"2026-12-12 08:0{k}:00\t{job}\tabc1234\t{words}\n" for k, (job, words) in enumerate([
        (101, "argon/jobs/tests.job"), (102, "argon/jobs/prepare.job"),
        (103, "-N unet argon/jobs/gpu.job --tier t1 t2 --only unet"),
        (104, "-N p300 argon/jobs/gpu.job --tier t1 t2 --only prithvi_v2_300"),
        (105, "-N pilot argon/jobs/gpu.job --tier pilot"), (106, "argon/jobs/hls.job"), (107, "argon/jobs/chips.job"),
        (108, "argon/jobs/evaluate.job --steps 03,04"), (109, "argon/jobs/lgbm.job --tier t1 t2"),
        (112, "-N x_unet argon/jobs/gpu.job --tier x_dates")])))

    # ---- work folder: only the names and the small state files matter
    work = proj / "work"
    for name in ("ref/cdl13_2018.tif", "ref/cdl13_2019.tif", "ref/grid.json", "hls/stack_2023.tif", "hls/obs_2023.tif",
                 "chips/chip_index.parquet", "public_chips/training_chips/chip_001_merged.tif",
                 "public_chips/training_chips/chip_001.mask.tif", "public_chips/training_chips/._chip_001_merged.tif",
                 "products/released-released_v1/pred/map13_2023.tif",
                 "products/released-released_v1/tables/confusion_huc12.parquet",
                 "products/half-written/pred/map13_2023.part.tif",
                 "products/only-confusion/pred/map13_2022.tif", "products/only-confusion/tables/confusion_huc12.parquet"):
        put(work / name, "x")
    put(work / "hls/scratch_2022/progress.json", '{\n "done": [\n  "0:15TVG",\n  "0:15TWG",\n  "1:15TVG"\n ],\n "scenes": []\n}\n')
    put(work / "products/released-released_v1/tables/table3_domain_by_year.csv",
        "year,stratum,OA_L13,OA_L3,F1_Corn,F1_Soybean\n2023,S3,0.7412,0.9011,0.9312,0.9108\n")
    runs = work / "runs"
    put(runs / "run-a/status.json", '{\n "state": "running",\n "epoch": 7,\n "best": 0.43\n}\n')
    put(runs / "run-a/claim.txt", "103")
    put(runs / "run-b/status.json", '{\n "state": "running",\n "epoch": 2,\n "best": 0.2\n}\n')
    put(runs / "run-b/claim.txt", "55")
    put(runs / "run-c/status.json", '{\n "state": "failed",\n "epoch": 3,\n "error": "RuntimeError: CUDA out of memory. Tried 2.00 GiB",\n "job": "105"\n}\n')
    put(runs / "run-d/status.json", '{\n "state": "done",\n "epoch": 40,\n "best": 0.51,\n "hours": 2.1,\n "map_error": "OSError: No space left on device"\n}\n')
    put(runs / "run-e/status.json", '{\n "state": "done",\n "epoch": 40,\n "best": 0.52,\n "hours": 2.0\n}\n')
    put(runs / "run-f/status.json", '{\n "state": "stopped",\n "epoch": 12,\n "best": 0.4\n}\n')
    if summary:
        put(work / "comparisons/summary_products.csv", "product,label,region,year,n_years,F1_corn,F1_soybean,OA,mIoU,rmse_rowcrop\n"
            + "".join(f'product-{k},"{"long label, " * 60}",{region},{year},1,9{k % 10}.123,90.0,80.0,50.0,3.000\n'
                      for k in range(70) for region in ("all", "in") for year in (2023, "all", "unseen")))
        put(work / "comparisons/compare__released-released_v1.csv", "product_b,region,metric\n")
    return proj, repo, home


def run_report(repo, home, *words, scheduler=True):
    """Run the report in the made-up repository. Returns the process, the text of the report and its path."""
    if scheduler:
        script = 'export FAKE_CWD="$(pwd)"; export PATH="$(cd ../fakebin && pwd):$PATH"; bash argon/report.sh "$@"'
    else:   # as on IDAS: the commands of bash and git, and nothing of a scheduler
        script = ('export PATH="$(dirname "$(command -v git)"):/usr/bin:/bin"; '
                  'if command -v qstat >/dev/null 2>&1; then exit 77; fi; bash argon/report.sh "$@"')
    env = dict(os.environ, HOME=str(home))
    r = subprocess.run([BASH, "-c", script, "report", *words], cwd=repo, env=env, capture_output=True, timeout=900,
                       encoding="utf-8", errors="replace")
    if r.returncode == 77:
        pytest.skip("the real qstat of this computer cannot be taken off PATH")
    out = repo.parent / "report.txt"
    text = out.read_text(encoding="utf-8", errors="replace") if out.exists() else ""
    return r, text, out


def ledger_line(text, job):
    """The line of a job in section 4 of the report."""
    part = text.split("== 4. Submitted jobs")[1].split("== 5.")[0]
    found = [line for line in part.splitlines() if line.startswith(f"{job} ")]
    assert len(found) == 1, f"job {job}: {found}"
    return found[0]


@pytest.fixture(scope="module")
def on_argon(tmp_path_factory):
    proj, repo, home = make_project(tmp_path_factory.mktemp("argon"), python=True)
    r, text, out = run_report(repo, home)
    return dict(r=r, text=text, out=out, repo=repo, home=home)


def test_report_is_written_whole_and_small(on_argon):
    r, text, repo = on_argon["r"], on_argon["text"], on_argon["repo"]
    assert r.returncode == 0, r.stdout + r.stderr
    assert "report.sh: line" not in r.stderr                             # no error message of bash itself
    places = [text.find(h) for h in HEADINGS]
    assert -1 not in places and places == sorted(places), places          # every heading, in order
    lines = text.splitlines()
    assert lines[0].startswith("REPORT of crops_eval")
    assert lines[-1].startswith(f"END OF REPORT ({len(lines)} lines)")
    assert len(lines) < 450
    assert max(len(line) for line in lines) <= 300
    copies = list((repo / "logs" / "reports").glob("report_*.txt"))
    assert len(copies) == 1 and copies[0].read_text(encoding="utf-8", errors="replace") == text
    screen = r.stdout.strip().splitlines()
    assert screen[-2].startswith("REPORT DONE. Send the file ") and screen[-2].endswith("report.txt")
    assert screen[-1].startswith("To see it on the screen and copy it:   cat ")
    assert "\r" not in text and "\t" not in text


def test_code_and_updates(on_argon):
    text = on_argon["text"]
    assert "first version" in text and "changed files of the code            none" in text
    assert "UPDATED 2222222 -> abc1234" in text
    assert "(with a scheduler: Argon)" in text


def test_state_of_every_submitted_job(on_argon):
    text = on_argon["text"]
    assert "ended, exit code 0 (5 min)" in ledger_line(text, 101)
    assert "ended, exit code 1 (42 min)" in ledger_line(text, 102)
    assert "restarted and running" in ledger_line(text, 103)
    assert " waiting " in ledger_line(text, 104)
    assert "gone without JOB END" in ledger_line(text, 105)
    assert "array job, 3 task logs" in ledger_line(text, 106)
    assert "error before the start (Eqw)" in ledger_line(text, 107)
    assert "ended, exit code 0 (12 min)" in ledger_line(text, 108)
    assert " running " in ledger_line(text, 109) and "restarted" not in ledger_line(text, 109)
    assert "job 105, accounting of the scheduler (qacct): failed 100 : assumedly after job;  exit_status 137;  maxvmem 21.300G" in text
    assert "job 106, tasks ended, exit code 0: 2018\n" in text
    assert "job 106, tasks ended, exit code 1: 2019\n" in text
    assert "job 106, tasks running: 2020" in text
    assert "job 106, tasks waiting: 2021\n" in text
    assert "in short: 3 ended well, 4 failed or gone, 2 running, 1 waiting" in text
    assert "submitted jobs:   3 ended well, 4 failed or gone, 2 running, 1 waiting" in on_argon["r"].stdout


def test_scheduler_section_lists_this_folder_only(on_argon):
    part = on_argon["text"].split("== 3. Scheduler")[1].split("== 4.")[0]
    for name in ("unet", "p300", "hls", "chips", "lgbm", "rawjob"):         # rawjob is not in the ledger: found by its folder
        assert f" {name} " in part
    assert "bigarray" not in part
    assert "other jobs of yours, from other folders: 1 (33 lines of qstat: 32 running, 1 waiting or other)" in part
    assert "job 107 is in an error state" in part and "can't chdir to /nowhere" in part


def test_progress_on_disk(on_argon):
    part = on_argon["text"].split("== 5. Progress on disk")[1].split("== 6.")[0]
    assert "2 of 8 years: 2018 2019" in part
    assert "HLS 2022, being built" in part and "3 tile windows done" in part
    assert "1 of 8 years: 2023" in part
    assert "HLS not started" in part and "2018 2019 2020 2021 2024 2025" in part
    assert "chip table (chip_index.parquet)" in part and "yes, 1 bytes" in part
    assert "training 1 chips, validation 0 chips" in part
    assert "6:  2 done, 1 failed, 2 running, 1 stopped" in part
    assert "run-a: running, epoch 7, job 103" in part and "run-a: running, epoch 7, job 103." not in part
    assert "run-b: running, epoch 2, job 55. That job is not in the scheduler any more" in part
    assert "run-c: failed: RuntimeError: CUDA out of memory" in part
    assert "run-d: map failed: OSError: No space left on device" in part
    assert "2 products, 2 maps, 2 products evaluated" in part           # the map that is being written does not count
    assert "half-written" not in part
    # the list of the runs, from the made-up Python
    assert "table of the runs (python scripts/22_run_queue.py --list): 9 runs" in part
    assert "t2           4 runs:  1 done, 1 running, 1 failed, 1 none" in part
    rows = part.split("runs that were started and are not complete")[1]
    assert "released-released_v1" in rows and "y2018" in rows and "y2019" in rows and "CUDA out of memory" in rows
    assert "y2020" not in rows and "y2021" not in rows and "pilot-loyo" not in rows
    assert "released-other_v9" not in rows          # a model without training and without a map has not started


def test_gpu_lines_and_results(on_argon):
    text = on_argon["text"]
    part = text.split("== 6. Use of the GPU")[1].split("== 7.")[0]
    assert "logs/unet.o103   (restarted and running)" in part and "logs/pilot.o105   (gone without JOB END)" in part
    assert part.count("data wait 12%") == 4 and "epoch 7/40" in part and "epoch 4/40" not in part
    part = text.split("== 7. Results")[1].split("== 8.")[0]
    # one line for every product: whole domain, the years no product was trained on
    assert "summary_products.csv   (421 lines" in part and "long label" not in part
    rows = [line.split() for line in part.splitlines() if line.strip().startswith("product-")]
    assert len(rows) == 60 and rows[0] == ["product-0", "1", "90.123", "90.0", "80.0", "50.0", "3.000"]
    assert "... and 10 more products" in part
    assert "compare__released-released_v1.csv" in part


def test_learning_rate_check_is_listed_with_its_values(on_argon):
    part = on_argon["text"].split("== 5. Progress on disk")[1].split("== 6.")[0]
    rows = part.split("learning rate check")[1].split("runs that were started")[0]
    assert "lr-loyo-unet-y2023-d123-b100-full-s0-lr0.0003  done  22 0.881" in rows and "lr0.001" not in rows


def test_public_chips_are_counted_without_hidden_files(on_argon):
    assert "training 1 chips, validation 0 chips" in on_argon["text"]


def test_minutes_of_an_interrupted_job_are_those_of_its_last_start(on_argon):
    assert "ended, exit code 0 (20 min since the last of 2 starts)" in ledger_line(on_argon["text"], 112)


def test_logs_section(on_argon):
    part = on_argon["text"].split("== 8. Logs")[1]
    assert "-- logs/check_cpu.o90" in part and "state: old format" in part and "CHECK PASSED" in part
    assert "-- logs/tests.o101" in part and "63 passed in 307.11s" in part
    assert "tests.o95" not in part                                           # not the newest log of its name
    assert "Traceback (most recent call last):" in part
    assert "3:ConnectionError: connection reset, try 1 of 6" in part         # an error line above the last 25 lines
    assert "restarted 0  GPU 0" in part and "restarted 1  GPU 2" in part     # both starts of the restarted job
    assert "-- logs/hls.o106.2019" in part and "HTTPError: 503 from the archive" in part
    # the download progress of 1600 steps is one line, and the line of 5000 characters is cut
    assert part.count("GB of 1.600 GB") == 1 and "1.600 GB of 1.600 GB" in part
    assert "x" * 291 not in part and "x" * 280 in part
    # bad jobs come before the logs that ended well
    assert part.find("-- logs/prepare.o102") < part.find("-- logs/tests.o101")


def test_earthdata_file_is_never_shown(on_argon):
    r, text = on_argon["r"], on_argon["text"]
    line = [x for x in text.splitlines() if x.startswith("Earthdata file ~/.netrc")]
    assert len(line) == 1 and "found" in line[0] and "NOT FOUND" not in line[0]
    if os.name == "posix":
        assert "found, private" in line[0]
    assert MARKER not in text and MARKER not in r.stdout and MARKER not in r.stderr
    assert "password" not in text
    source = (ROOT / "argon" / "report.sh").read_text(encoding="utf-8")
    assert "\r" not in source                                               # Unix line ends
    reads = [x for x in source.splitlines() if ".netrc" in x and not x.lstrip().startswith("#")
             and not any(w in x for w in ("[ -f ", "stat -c %a", "row ", "echo "))]
    assert reads == [], reads                                               # the file is only looked at from outside


def test_complete_log_of_one_job(on_argon):
    repo, home = on_argon["repo"], on_argon["home"]
    r, text, _ = run_report(repo, home, "--job", "105", "--job", "111", "--quick")
    assert r.returncode == 0, r.stdout + r.stderr
    part = text.split("== 9. Complete log of job 105")[1].split("== 9. Complete log of job 111")[0]
    assert "submitted 2026-12-12 08:04:00   code abc1234   words: -N pilot argon/jobs/gpu.job --tier pilot" in part
    assert "exit_status 137" in part and "150 training chips" in part and "all shown" in part
    assert part.count("exit_status 137") == 1
    part = text.split("== 9. Complete log of job 111")[1]
    assert "accounting of the scheduler (qacct -j 111): no record" in part
    assert "2502 lines: the first 160 and the last 640 are shown" in part
    assert "... 1702 lines left out ..." in part and "line 2500 of the big job" in part and "line 500 of the big job" not in part
    assert "table of the runs: left out (--quick)" in text
    assert len(list((repo / "logs" / "reports").glob("report_*.txt"))) >= 1
    bad = subprocess.run([BASH, "-c", "bash argon/report.sh --job abc"], cwd=repo, capture_output=True, text=True, timeout=300)
    assert bad.returncode == 2 and "--job needs the number of a job" in bad.stdout


def test_without_a_scheduler_as_on_idas(tmp_path):
    proj, repo, home = make_project(tmp_path, python=False, summary=False)
    put(repo / "config.yaml", (repo / "config.yaml").read_text(encoding="utf-8") + "# changed in the clone\n")
    r, text, _ = run_report(repo, home, scheduler=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no scheduler on this computer: the states below come from the logs" in text
    assert "no scheduler on this computer: the states below come from the logs" in r.stdout
    for h in HEADINGS:
        assert h in text
    lines = text.splitlines()
    assert len(lines) < 450 and max(len(line) for line in lines) <= 300
    assert "ended, exit code 0 (5 min)" in ledger_line(text, 101)
    assert "ended, exit code 1 (42 min)" in ledger_line(text, 102)
    assert "no JOB END line: running, or stopped" in ledger_line(text, 103)
    assert "no log yet: waiting, or not started" in ledger_line(text, 104)
    assert "no JOB END line: running, or stopped" in ledger_line(text, 105)
    assert "accounting of the scheduler" not in text
    assert "changed files of the code            1" in text and " M config.yaml" in text
    assert "table of the runs: left out. It needs the Python environment of Argon" in text
    assert "run-b: running, epoch 2, job 55" in text and "not in the scheduler any more" not in text
    assert "no table of all products yet" in text
    assert "products/released-released_v1/tables/table3_domain_by_year.csv" in text and "2023,S3,0.7412" in text
    assert "products/only-confusion: only the confusion table exists" in text
    assert "HLSEVAL_PRODUCT=only-confusion python scripts/04_metrics.py" in text
    assert MARKER not in text and MARKER not in r.stdout
