# Results log

The record of what was run on Argon, what came out, and what was decided.

## How this file is used

1. The operator runs one step on Argon and sends the report (`bash argon/report.sh`, see
   [feedback_guide.md](feedback_guide.md)).
2. The assistant reads the report and adds **one entry** at the end of this file, on the laptop.
3. The assistant updates the table "Current state" in place, and the list "Decisions" when something
   was settled for good.
4. The file is committed and pushed with the code. It reaches Argon with `bash argon/update.sh`.
5. A new chat session starts by reading "Current state", "Decisions" and the last entries. Nothing has
   to be explained again.
6. Entries are never rewritten. A correction is a new entry that names the old one.
7. Only what a report, a log or a commit shows is written here. What is not known is written as
   "not recorded", never guessed.
8. No password, no content of `~/.netrc`, no personal name or account name in this file.

## Current state

Updated in place. One line per step of [argon/README.md](../argon/README.md).

| Stage | Step | State | Date | Entry |
|---|---|---|---|---|
| Setup | 2.3 environment on Argon | done | 2026-12-04 | 1 |
| Setup | 3.3 `check_cpu`, `check_gpu` | passed in their first form. To run again: the checks have new parts | December 2026 | 2 |
| Setup | 4 tests | 63 passed. To run again after the update of entry 5 | December 2026 | 3 |
| A | A1 `prepare` | **waiting for the report of the operator** | | 4 |
| A | A2 HLS of 2023 | not started | | |
| A | A3 chip table | not started | | |
| A | A4 released model on 2023 | not started | | |
| A | A5 evaluation of 2023 | not started | | |
| B | B1 HLS of all years | not started | | |
| B | B2 chip table of all years | not started | | |
| B | B3 public chips | not started | | |
| B | B4 pilot | not started | | |
| C | main experiment (`t0`, `t1`, `t2`) | not started | | |
| D | extra experiments | not started | | |
| Workflow | `update.sh`, `submit.sh`, `report.sh`, `JOB START` and `JOB END` lines | tested on a laptop only. First use on Argon is the next step | 2026-12-12 | 5 |
| Training code | review before the first training: output resolution, border labels, checkpoints, GPU numbers | changed and tested on a laptop only. First use on a GPU is the pilot (B4) | 2026-12-12 | 6 |
| IDAS | is the share visible in an IDAS session? | not known. The six checks of [idas/README.md](../idas/README.md) tell | | |

## Decisions

Things that were settled once. Each line names the entry that holds the evidence.

| # | Date | Decision | Entry |
|---|---|---|---|
| D1 | 2026-12-04 | Outside a job, every numerical library uses one thread (`argon/env.sh`). The login node has 80 cores and a limit of 16 GB for one program | 1 |
| D2 | 2026-12-04 | The tests never use the real work folder: they remove `HLSEVAL_WORK` | 3 |
| D3 | 2026-12-12 | Nothing is edited on Argon. The code is changed on the laptop and arrives with `bash argon/update.sh`. Jobs are submitted with `bash argon/submit.sh`. After every step one report is sent | 5 |

Not settled yet, with the step that will settle it:

| Question | Settled by |
|---|---|
| batch size and number of reading processes of each model on an A10 (23 GB) | the pilot, step B4 (chips per second, data wait, GPU memory) |
| time of a real run, and of all tiers | the pilot, step B4 |
| size of one HLS year on disk and time to build it | step A2 |
| whether IDAS is used as a second window | the six checks of `idas/README.md` |
| the measure that selects the best epoch: mean IoU of 13 classes (now) or F1 of corn and soybean | the operator, before tier `t1` (section 10 of [experiment_design.md](experiment_design.md), point 2) |
| the output resolution of the foundation models: pixel by pixel (now) or as TerraTorch builds them | the operator, before tier `t1` (point 5). The pilot shows the cost in speed and memory |
| a small check of the learning rates on one fold | the operator, before tier `t1` (point 7) |
| the input of a frozen Prithvi encoder | the operator, before tier `x_frozen` (point 6) |
| the other open choices of the experiment | section 10 of [experiment_design.md](experiment_design.md) |

## Form of an entry

Copy this block to the end of the file and fill it in. Keep it short.

```
### <number>. <date>, <stage and step>: <one line>

- Date:
- Stage and step:
- Code:            <version of the code the job ran with, from the JOB START line>
- Job:             <job number or numbers>
- What was run:    <the exact command>
- Outcome:         <finished | failed | partial>, with the 3 to 8 numbers that matter
- Evidence:        <report.txt of which time, which log>
- Decision and next step:
- Open questions for the operator:
```

## Entries

Newest last.

### 1. 2026-12-04, setup 2.3: the packages install, the import check fails on the login node

- Date: 2026-12-04
- Stage and step: setup, section 2.3 of the guide
- Code: not recorded. The fix is commit 6573f60
- Job: none. The setup runs on a login node
- What was run: `bash argon/setup_env.sh`, then `bash argon/diagnose.sh`
- Outcome: failed at its last step, the installation itself was complete. All packages were installed
  (CentOS 7, Python 3.12.16, PyTorch 2.6.0 for CUDA 12.4, TerraTorch 1.2.14, LightGBM 4.7.0). The last
  step, which loads every package, ended with a segmentation fault or "Cannot allocate memory". Cause: the login node has 80 cores and
  allows one program 16 GB of address space. With one thread per core, loading the packages goes over
  that limit. With one thread per library every package loads
- Evidence: the output of the setup and of the diagnosis as reported on that day (`setup_env.log` and
  `diagnose.log` in the project folder on Argon). The commit messages of 42eda21 and 6573f60
- Decision and next step: D1. `argon/env.sh` and the setup set one thread per library outside a job.
  Next: the two checks
- Open questions for the operator: none

### 2. December 2026, setup 3.3: both checks pass

- Date: not recorded (between 2026-12-04 and 2026-12-06)
- Stage and step: setup, section 3.3 of the guide
- Code: not recorded
- Job: `check_cpu` and `check_gpu`, numbers not recorded
- What was run: `qsub argon/jobs/check_cpu.job` and `qsub argon/jobs/check_gpu.job` (the form of that
  time)
- Outcome: finished, both `CHECK PASSED`. Compute node: 112 cores, no memory limit for one program,
  the internet is reached. GPU node of `all.q`: 4 NVIDIA A10 with 23 GB each, driver 535.216.01,
  PyTorch 2.6.0+cu124 can use the GPU
- Evidence: the logs `logs/check_cpu.o<number>` and `logs/check_gpu.o<number>` on Argon, as reported
- Decision and next step: the compute nodes can download, so the download steps run as jobs. A job
  uses one A10. Next: the tests
- Open questions for the operator: none. Not known yet: whether the scheduler names the GPU of a job
  (the new check prints it)

### 3. December 2026, setup 4: the tests pass on a compute node

- Date: first run 2026-12-04. Date of the run that passed not recorded (by 2026-12-06)
- Stage and step: setup, section 4 of the guide
- Code: first run not recorded. The run that passed had the fix 1ef50b8
- Job: `tests`, numbers not recorded
- What was run: `qsub argon/jobs/tests.job` (the form of that time)
- Outcome: first run failed: 53 passed, 10 errors. Cause: `argon/env.sh` sets `HLSEVAL_WORK`, which
  replaced the small synthetic folder of the tests. After the fix: finished, 63 passed in 307 s
- Evidence: the logs `logs/tests.o<number>` on Argon, as reported. The commit message of 1ef50b8
- Decision and next step: D2. Next: step A1
- Open questions for the operator: none

### 4. 2026-12-04 to 2026-12-06, stage A step A1: `prepare` stops at the benchmark file of 2020

- Date: first stop 2026-12-04. Second stop by 2026-12-06
- Stage and step: A1
- Code: not recorded for either run. The corrections are commits 4ca877a and 91df16d
- Job: `prepare`, numbers not recorded
- What was run: `qsub argon/jobs/prepare.job` (the form of that time)
- Outcome: partial. The job stopped twice at the download of `2020_30m_cdls.zip` with an error 500 of
  the server. The benchmark of 2018 and 2019 was on disk at that time. First reading: a fault of the
  server, so the download was made to try again (commit 4ca877a). That was not the cause. Real cause:
  the file was already complete, and the server answers 500 to a request for the part of a file that
  starts at its end. Corrected in commit 91df16d: a complete file is recognized and not asked for again
- Evidence: the logs `logs/prepare.o<number>` on Argon, as reported. The commit messages of 4ca877a
  and 91df16d
- Decision and next step: submit A1 again with the code 91df16d or later
- Open questions for the operator: **the result of A1 with the code 91df16d has not been reported
  yet.** Was the job submitted again, and how did it end? The report of entry 5 answers this

### 5. 2026-12-12, workflow: one command to update, one to submit, one report (laptop only)

- Date: 2026-12-12
- Stage and step: workflow, no step of the experiment
- Code: the commit that adds this entry
- Job: none
- What was run: on the laptop, the tests of the new scripts with made-up logs and a made-up scheduler
- Outcome: finished on the laptop, 105 tests pass. **Not run on Argon yet.** New: `bash argon/update.sh` (replaces
  `git pull`), `bash argon/submit.sh` (replaces `qsub`, keeps the record `logs/submitted.tsv`),
  `bash argon/report.sh` (one file, `report.txt`), the same first and last lines in every log
  (`JOB START`, `JOB END ... exit code N`), a failed run is marked as failed
- Evidence: `tests/test_report.py` and the other tests of the scripts, run on the laptop
- Decision and next step: D3. The next step on Argon gets these scripts and makes the first report.
  The folder on Argon does not have `argon/update.sh` yet, so this one time the update is a `git pull`.
  The four commands are below
- Open questions for the operator: the report of the last command below. It also shows how A1 ended
  (entry 4)

### 6. 2026-12-12, review of the training code: what was changed before the first training (laptop only)

- Date: 2026-12-12
- Stage and step: review of the training and of the use of the GPU, no step of the experiment
- Code: the commit that adds this entry
- Job: none
- What was run: on the laptop, a review of the training code, small experiments on the CPU, and the
  tests (105 pass). The catalog of NVIDIA skills was searched for a tool that fits training with
  PyTorch on an A10: no strong match, nothing was installed
- Outcome: finished on the laptop. **No network was trained on a GPU yet.** Changed:
  - the foundation models gave their answer for blocks of 4 by 4 pixels (56 by 56 values for a chip of
    224), the U-Net for every pixel. All networks now decide pixel by pixel (`full_resolution: true`)
  - the labels of held-out subbasins and of validation watersheds are not used inside chips at their
    border (about 2% of the area of a held-out block was inside training chips)
  - the state to continue a run is written every 15 minutes, not in every epoch (4.6 GB for the
    largest encoder), and through a temporary file, so an interruption cannot leave half a file
  - a small training set is repeated inside the epoch, not trained for hundreds of short epochs
  - every epoch line gives chips per second, the share of the time the GPU waited for data and the GPU
    memory. Every start of a run records the code, the packages and the GPU
  - the pilot now has every model (5 runs, was 3)
  - each reading process keeps at most 512 MB of raster data in memory (`GDAL_CACHEMAX`)
- Evidence: the tests `tests/test_safety.py`, `tests/test_models.py`, `tests/test_pipeline.py`. The
  design is described in [experiment_design.md](experiment_design.md), sections 3, 5, 7 and 9
- Decision and next step: none settled. Three choices are open and listed below under "Not settled
  yet". Mixed precision, the batch sizes and the 8 reading processes are left as they are until the
  pilot (step B4) gives numbers
- Open questions for the operator: none now. After the pilot: the three choices before tier `t1`

### Next step on Argon (for entries 5 and 6)

The next step on Argon, in the folder `/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`, in this order.

First, is a job of this folder still listed? No line printed means none. If a line is printed, wait
until the job has ended.

```bash
qstat -u $USER | grep -E "prepare|hls|chips|tests|check"
```

Second, was a file of the code changed in the folder? Nothing printed means none. If a line is
printed, stop and send it.

```bash
git status --short
```

Third, get the new code. This one time with `git pull`, afterwards always with `bash argon/update.sh`.

```bash
git pull
```

Fourth, make the first report and send all of it.

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```
