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
| Setup | 3.3 `check_cpu`, `check_gpu` | passed with the new parts (jobs 6924556, 6924558) | 2026-12-13 | 8 |
| Setup | 4 tests | 129 passed, 1 skipped as intended (job 6947480, code 86e3cd9, 11 min) | 2026-12-15 | 13 |
| A | A1 `prepare` | done (job 6929006, 16 min): benchmark of 8 years, grid, rasters of the watersheds, counties and public chips | 2026-12-14 | 9 |
| A | A2 HLS of 2023 | done (job 6929010 task 2023, 57 min): `stack_2023.tif` 6.0 GB, `obs_2023.tif` 79 MB, 45 tiles in each of the three windows. Its share of valid pixels comes with the chip table | 2026-12-14 | 9, 10 |
| A | A3 chip table | done for 2023 (job 6944123, 1 min): 5192 chips of the domain, 4898 usable, mean share of valid pixels 0.983, of clear pixels 0.829 | 2026-12-15 | 11 |
| A | A4 released model on 2023 | done (job 6933987, 11 min on a GPU): map of 2023, 257 436 514 pixels, corn 35%, soybeans 27% | 2026-12-14 | 10 |
| A | A5 evaluation of 2023 | done (job 6944130, 1 min): released model on 2023, whole domain: F1 of corn 87.3, F1 of soybean 85.8, overall accuracy 72.4, mean IoU of 13 classes 31.4, RMSE of the row crop share of the units 5.69. The table by class is asked with the next report | 2026-12-15 | 11 |
| B | B1 HLS of all years | done (job 6944127): the stacks of 8 of 8 years are on disk. The login worked in all tasks. 2025 took 60 min with four years at the same time | 2026-12-15 | 11 |
| B | B2 chip table of all years | done (job 6945418, 4 min): about 4898 usable chips in each of the 8 years | 2026-12-15 | 12 |
| B | B3 public chips | done (job 6945421, 4 min): 3083 of 3083 training chips and 771 of 771 validation chips of the list | 2026-12-15 | 12 |
| B | B4 pilot | done (job 6945626): 5 of 5 runs trained, mapped and evaluated. Interrupted once and continued by itself | 2026-12-15 | 12 |
| B | B5 check of the learning rate (tier `lr`, 16 runs) | done. 1e-3 is the best of four values for all four networks. With 3e-3 the three foundation models broke off (loss not finite), the U-Net was lower. These three runs stay listed as failed | 2026-12-17 | 13, 14 |
| C | main experiment (`t0`, `t1`, `t2`) | `t0` done and evaluated: maps of 8 years (jobs 6933987, 6945425, 6947076). LightGBM of `t1` and `t2`: 9 of 9 runs, 16 maps (job 6952204, 559 min), not evaluated yet. The four networks of `t1` and `t2`: **to submit**, with the evaluation | 2026-12-17 | 14 |
| D | extra experiments | not started | | |
| Workflow | `update.sh`, `submit.sh`, `report.sh`, `JOB START` and `JOB END` lines | all work on Argon. `update.sh` took a new code for the first time (2a5efb9 to f53b05e). The first job of each stage gets past the lock | 2026-12-14 | 9 |
| Training code | review before the first training: output resolution, border labels, checkpoints, GPU numbers | used on a GPU for the first time in the pilot, no error. Continues after an interruption. 12 trainings of 40 epochs ended well | 2026-12-16 | 6, 12, 13 |
| IDAS | is the share visible in an IDAS session? | not known. The six checks of [idas/README.md](../idas/README.md) tell | | |

## Decisions

Things that were settled once. Each line names the entry that holds the evidence.

| # | Date | Decision | Entry |
|---|---|---|---|
| D1 | 2026-12-04 | Outside a job, every numerical library uses one thread (`argon/env.sh`). The login node has 80 cores and a limit of 16 GB for one program | 1 |
| D2 | 2026-12-04 | The tests never use the real work folder: they remove `HLSEVAL_WORK` | 3 |
| D3 | 2026-12-12 | Nothing is edited on Argon. The code is changed on the laptop and arrives with `bash argon/update.sh`. Jobs are submitted with `bash argon/submit.sh`. After every step one report is sent | 5 |
| D4 | 2026-12-14 | Steps that do not need each other can be submitted together and sent in one report. Each has its own lock and its own log. A step that needs the result of another one waits for the report | 9 |
| D5 | 2026-12-15 | One HLS year takes 6.0 GB on disk (stack) and 79 MB (observation layer), and 57 minutes alone. Eight years need about 50 GB | 10 |
| D6 | 2026-12-15 | Batch sizes stay as they are. On an A10 (22 GB usable) the largest use is 13.0 GB (Prithvi-EO-2.0-300M), so the runs also fit on a card of 16 GB. 11 processes read the chips instead of 8: the U-Net waited for chips 82% of the time, TerraMind 40% | 12 |
| D7 | 2026-12-15 | The best epoch of a run is chosen by the mean of the F1 scores of corn and soybean on the validation chips, not by the mean IoU of 13 classes. The paper is about these two crops. The mean IoU is still written for every epoch. Accepted by the operator on 2026-12-15 | 12 |
| D8 | 2026-12-15 | The foundation models decide pixel by pixel (`full_resolution: true`), like the U-Net. The pilot shows that they fit on the GPU in this form. Accepted by the operator on 2026-12-15 | 12 |
| D9 | 2026-12-15 | The learning rate is checked before `t1` (tier `lr`): 1e-4, 3e-4 and 1e-3 for each of the four networks, on the fold of 2023, judged on the validation chips. When the best value lies at an end of the range, one more value is tried. Accepted by the operator on 2026-12-15 | 12 |
| D10 | 2026-12-16 | The check of the learning rate gets a fourth value, 3e-3, as D9 says. It ends there: the best of the four values is used, also when it is 3e-3 | 13 |
| D11 | 2026-12-17 | Every network is trained with a learning rate of 1e-3 (a pretrained encoder 1e-4). It is the best of the four values of the check for each of the four networks, and 3e-3 does not train. The 600M encoder (optional tier) gets the same value without a check of its own | 14 |

Not settled yet, with the step that will settle it:

| Question | Settled by |
|---|---|
| time of a real run with its map on an A10 | estimate in entry 12. Trainings of 40 epochs on a card of 44 GB are measured (entry 13) |
| why the Earthdata login failed for 7 jobs on 2026-12-14 | not known. The 8 tasks of 2026-12-15 logged in at the first try (entry 12). Nothing left to do unless it comes back |
| whether IDAS is used as a second window | the six checks of `idas/README.md` |
| what is done when a main run breaks off with `loss is not finite` at 1e-3 | no such case yet. 1e-3 is three times below a value that breaks off. Proposal: the report shows it, and all runs of that network are then made with 3e-4. To be agreed with the operator if it happens |
| why the released model is weaker in 2019 and 2024 | not explained by the mean share of clear pixels (entry 13). The share of each window, the dates of the scenes, and step 08 of the evaluation |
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

### Next step on Argon (for entries 5 and 6). Done on 2026-12-13, see entry 7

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

### 7. 2026-12-13, first report from Argon: A1 made the benchmark and stopped at the county raster

- Date: report of 2026-12-13 16:47 CST. The job ran on 2026-12-06, 03:28 to 06:14
- Stage and step: A1, and the first use of `argon/report.sh` on Argon
- Code: the folder on Argon is at 2a5efb9, no file changed. The job ran with an older code, not
  recorded in its log (the log has the old form). The correction is the commit that adds this entry
- Job: `prepare` 6868117. Older logs in the report: `tests` 6855684 (63 passed in 307 s),
  `check_cpu` 6854824 and `check_gpu` 6854827 (both `CHECK PASSED`)
- What was run: `qsub argon/jobs/prepare.job` on 2026-12-06 (the form of that time). On 2026-12-13:
  `git pull`, then `bash argon/report.sh`
- Outcome: partial.
  - made: the benchmark `ref/cdl13_<year>.tif` of all 8 years (2018 to 2025), `ref/grid.json`,
    `units/huc12.tif`. The server answered 500 three times (confidence layer of 2020, 10 m file of
    2024), and the new tries went through
  - not made: `units/county.tif`, `units/chips.tif`. The job stopped in step 2 with
    `TopologyException: side location conflict at 440563.9 1974138.5` when it merged the subbasins
  - cause, reproduced on the laptop at the same coordinates: the outlines of 3 of the 57 subbasins of
    `data/domain_huc8_iowa.geojson` cross themselves (07080104 Flint-Henderson, 10170203 Lower Big
    Sioux, 10170204 Rock). The web service of step 0 rounds the coordinates to 5 decimals, and a rounded
    outline can cross itself. Such polygons can be drawn on the grid, but not merged
  - correction: polygons are read with `hlseval.grid.read_polygons`, which repairs such outlines and
    says how many. The area of the three subbasins does not change (to 0.001 km2), the domain is
    220 964 km2 as before. The domain file itself is not changed. Used in step 2 (domain, watersheds,
    counties) and in the HLS step (domain mask, search of the scenes), which would have stopped at
    the same place
  - found on the way: the four HLS jobs that start together all wrote `units/domain_mask.tif` on
    first use. Each now writes its own file and puts it in place in one step
  - the report worked on a login node of Argon (122 lines). One fault in it: the released model was
    listed under "runs that were started" although nothing ran. Corrected
  - other numbers: 17 TB of 20 TB free, 227 runs in the table, no job in the scheduler, the Earthdata
    file is found
- Evidence: `report.txt` of 2026-12-13 16:47:45, with the end of `logs/prepare.o6868117`. Tests
  `tests/test_vectors.py` (fail with the same error without the correction), 110 tests passed on the laptop at that time
- Decision and next step: none settled. Next: get the correction with `bash argon/update.sh`, then
  submit the tests, the two checks, A1 again and A2 (HLS of 2023), and send one report. The commands
  are below
- Open questions for the operator: none

### Next step on Argon (for entry 7). Run on 2026-12-13 before the correction was on GitHub, see entry 8

In the folder `/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`, in this order.

First, get the correction. The answer must start with `UPDATED`. Any other answer: send it.

```bash
bash argon/update.sh
```

Second, submit five jobs. Each answer must start with `SUBMITTED`. If one says `NOT SUBMITTED`, stop
and send that answer.

```bash
bash argon/submit.sh argon/jobs/tests.job
```

```bash
bash argon/submit.sh argon/jobs/check_cpu.job
```

```bash
bash argon/submit.sh argon/jobs/check_gpu.job
```

```bash
bash argon/submit.sh argon/jobs/prepare.job
```

```bash
bash argon/submit.sh -t 2023 argon/jobs/hls.job
```

Third, after about 20 minutes, make the report and send all of it. The HLS job will still be running
then, that is expected.

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

### 8. 2026-12-13, second report: the tests and checks pass, `prepare` and `hls` end at once at the lock

- Date: report of 2026-12-13 18:43 CST. Jobs submitted 17:57 to 17:58
- Stage and step: setup 3.3 and 4, A1, A2
- Code: 2a5efb9 for all five jobs (the corrections of entry 7 were not on GitHub yet, so
  `bash argon/update.sh` had nothing to take. Its answer is not recorded)
- Job: `tests` 6924555, `check_cpu` 6924556, `check_gpu` 6924558, `prepare` 6924560, `hls` 6924561 task 2023
- What was run: the five `bash argon/submit.sh ...` commands of entry 7, then `bash argon/report.sh`
- Outcome: partial.
  - `tests`: finished, exit code 0, 104 passed and 1 skipped in 423 s. The skipped test is the one that
    is not meant for a computer with a scheduler. The tests of the workflow scripts passed with the bash
    and the git (1.8.3.1) of Argon
  - `check_cpu` and `check_gpu`: finished, `CHECK PASSED`. New facts: `qstat` and `git` answer on the
    compute nodes, and a GPU job is given one GPU (`CUDA_VISIBLE_DEVICES` 0)
  - `submit.sh`: the five submissions are in `logs/submitted.tsv` with their code, and the report reads
    their state, also of the array job
  - `prepare` and `hls` 2023: failed, exit code 1 after 0 minutes. Their logs have the two `JOB START`
    lines and the `JOB END` line and nothing between. Nothing was downloaded or written
  - cause, reproduced on the laptop with the head of the real job files: these job files stop at the
    first failing command (`set -e`), then take the lock of their stage. Reading a lock file that does
    not exist yet failed, and that stopped the job without a word. The test of the lock ran without
    `set -e`, so it did not see this
  - correction: a missing lock file is not a failure. And a job that stops at a failing command now
    writes `STOPPED at line N: this command failed with exit code C: <command>` before its end line
- Evidence: `report.txt` of 2026-12-13 18:43:13. Tests `tests/test_argon_scripts.py` (the head of every
  job file with a lock, and the line that names a failing command). 116 tests pass on the laptop
- Decision and next step: none settled. Next: the corrections of entries 7 and 8 go to GitHub, then
  the commands below
- Open questions for the operator: none

### Next step on Argon (for entry 8). Done on 2026-12-14, see entry 9

Only after the assistant says that the corrections are on GitHub. In the folder
`/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`, in this order.

First, get the corrections. The answer must start with `UPDATED 2a5efb9 ->`. If it says
`ALREADY UP TO DATE`, stop: the corrections are not on GitHub yet.

```bash
bash argon/update.sh
```

Second, submit three jobs. Each answer must start with `SUBMITTED`.

```bash
bash argon/submit.sh argon/jobs/tests.job
```

```bash
bash argon/submit.sh argon/jobs/prepare.job
```

```bash
bash argon/submit.sh -t 2023 argon/jobs/hls.job
```

Third, after about 20 minutes, make the report and send all of it. The HLS job will still be running
then, that is expected.

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

### 9. 2026-12-14, third report: the tests, A1 and A2 finish well

- Date: report of 2026-12-14 14:44 CST. Update and submissions at 05:55
- Stage and step: setup 4, A1, A2, and the first update of the code on Argon
- Code: f53b05e for the three jobs. `logs/updates.log`: `UPDATED 2a5efb9 -> f53b05e   2026-12-14 05:55:06`
- Job: `tests` 6929005, `prepare` 6929006, `hls` 6929010 task 2023
- What was run: the commands of the next step of entry 8
- Outcome: finished, all three with exit code 0.
  - `tests`: 115 passed and 1 skipped in 476 s (9 min with the start of the job)
  - `prepare`: `PREPARE DONE` after 16 min. Outlines that crossed themselves and were repaired: 26 of
    2438 watersheds (HUC12), 3 of 57 subbasins, 77 of 739 counties. So the files of the web services have
    such outlines in all three layers, not only in the one that stopped the job of entry 7
  - `units/huc12.tif`: 245 515 220 pixels inside. At 900 m2 per pixel this is 220 964 km2, the area of the
    domain (220 964 km2, entry 7)
  - `units/county.tif`: 307 330 351 pixels inside (276 597 km2). It is larger than the domain because
    every county that touches the domain is drawn whole, as far as the grid reaches
  - `units/chips.tif`: 10 587 136 pixels inside. This is 211 chips of 224 by 224 pixels, exactly
  - `hls` 2023: `HLS 2023 DONE` after 57 min, 135 of 135 tile windows. `hls/stack_2023.tif`,
    `hls/obs_2023.tif` and `units/domain_mask.tif` are on disk
  - the first job of each stage got past the lock. No job was stopped, so the line `STOPPED at line` has
    not been seen on Argon
  - free space: 16T of 20T (17T in the report of the day before). What one HLS year takes is not recorded
- Evidence: `report.txt` of 2026-12-14 14:44:47. The report shows the last 10 lines of each log. The other
  lines of the HLS log (scenes found per window, skipped scenes if any) are not recorded
- Decision and next step: D4. A3 (chip table), A4 (released model on 2023) and B1 (HLS of the 7 other
  years) are submitted together. They do not need each other: A4 reads only the stack of 2023, the chip
  table uses the years whose stack is complete, and a stack gets its name only when it is complete. A5
  (evaluation) needs the map of A4 and waits for the next report. The chip table gives the share of valid
  and of clear pixels of 2023, which is the check of the stack
- Open questions for the operator: none

### Next step on Argon (for entry 9). Done on 2026-12-14 and 2026-12-15, see entry 10

No update is needed: the code on Argon (f53b05e) is the right one. In the folder
`/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`.

First, submit three jobs. Each answer must start with `SUBMITTED`.

```bash
bash argon/submit.sh argon/jobs/chips.job
```

```bash
bash argon/submit.sh -N t0 argon/jobs/gpu.job --tier t0 --years 2023
```

```bash
bash argon/submit.sh argon/jobs/hls.job
```

Second, some hours later or the next day, run these four commands one after the other and send all of
it. The first lists the image files with their size. The second prints the lines of the image job of
2023 that are not progress lines.

```bash
ls -lh ../work/hls
```

```bash
grep -v "tile .* done" logs/hls.o6929010.2023
```

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

### 10. 2026-12-15, fourth report: the first map is made, the chip table and the 7 HLS years fail

- Date: report of 2026-12-15 09:05 CST. Jobs submitted 2026-12-14, 14:57 to 14:58
- Stage and step: A3, A4, B1
- Code: f53b05e for all jobs
- Job: `chips` 6933984, `t0` 6933987, `hls` 6933990 tasks 2018 to 2025
- What was run: the commands of the next step of entry 9
- Outcome: partial.
  - A4 `t0`: finished, exit code 0. Waited 1 h 40 min for a GPU, then ran 11 min. The node had two NVIDIA
    A40 with 46 GB, the job was given GPU 0. The weights of the released model were downloaded from
    Hugging Face. Map of 2023: 257 436 514 pixels in 10.5 min, 38 windows per second, corn 35% and
    soybeans 27% of the mapped pixels. `1 of 1 runs finished`. The map has more pixels than the domain
    (245 515 220): it is made wherever the images are valid, the evaluation uses the domain
  - A3 `chips`: failed after 0 min, `ValueError: Length of values (7812) does not match length of index
    (5192)`. The log has the new line `STOPPED at line 18`, its first use on Argon
  - cause, reproduced on the laptop (12 against 8 on a small grid): the grid is the rectangle around the
    domain. It has 7812 chips, 5192 of them touch the domain and are kept. The numbers of a year are counted
    for all 7812 and were put next to the 5192 without choosing them. The small test grid lies fully
    inside its domain, so the tests did not see this
  - correction: the numbers are taken by their chip number (`cropmap/chips.py`, `year_table`). New test
    file `tests/test_chips.py` with a grid that is larger than its domain
  - B1 `hls`: the task of 2023 ended well at once (its stack exists). The 7 other tasks failed after 22 to
    49 seconds with `RuntimeError: no Earthdata login`. Nothing was downloaded
  - cause: not known. The code threw the real reason away and wrote one sentence for three different
    cases. What the logs show: the library writes a line of its own when the server refuses a login
    (checked on the laptop with version 1.0.0; the version on Argon is not recorded), and the 7 logs have
    no such line. The file `~/.netrc` is found, and the same login worked 9 hours before for 2023. So most
    likely the server was not reached or did not answer within the 10 seconds the library waits. Not shown
  - correction: the login is tried up to 4 times with a longer wait each time when the server gives no
    answer. It is not tried again when the server refuses the user name or the password. The error says
    which of the three cases it was, without the user name and the password. `argon/check.sh` has a new
    row `login at urs.earthdata.nasa.gov`. New test file `tests/test_earthdata_login.py`
  - HLS of 2023, from the two extra commands: `stack_2023.tif` 6.0 GB, `obs_2023.tif` 79 MB. Window 1
    (05-01 to 05-31): 571 scenes for 45 tiles, 1 tile above 30% cloud. Window 2 (07-01 to 07-31): 629
    scenes, 45 tiles, 1 tile above 30% cloud. Window 3 (08-25 to 09-25): 630 scenes, 45 tiles, none above
    30% cloud. No scene was skipped
  - the report lists the run of the released model under "started and not complete" with maps `1/8`. This
    is as asked: only 2023 was mapped, the other years have no images yet
- Evidence: `report.txt` of 2026-12-15 09:05:41, and the answers of `ls -lh ../work/hls` and of
  `grep -v "tile .* done" logs/hls.o6929010.2023` sent with it. 124 tests pass on the laptop
- Decision and next step: D5. After the corrections are on GitHub: update, the tests, A3 again, B1
  again, and A5 (the map of A4 is there)
- Open questions for the operator: none. One thing to know: a GPU job on `all.q` can get different
  cards (A10 with 23 GB on 2026-12-13, A40 with 46 GB on 2026-12-14). The batch sizes are set for the
  smaller one

### Next step on Argon (for entry 10). Done on 2026-12-15, see entry 11

Only after the assistant says that the corrections are on GitHub. In the folder
`/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`, in this order.

First, get the corrections. The answer must start with `UPDATED f53b05e ->`. If it says
`ALREADY UP TO DATE`, stop: the corrections are not on GitHub yet.

```bash
bash argon/update.sh
```

Second, submit four jobs. Each answer must start with `SUBMITTED`.

```bash
bash argon/submit.sh argon/jobs/tests.job
```

```bash
bash argon/submit.sh argon/jobs/chips.job
```

```bash
bash argon/submit.sh argon/jobs/hls.job
```

```bash
bash argon/submit.sh argon/jobs/evaluate.job --steps 03,04
```

Third, some hours later or the next day, make the report and send all of it.

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

### 11. 2026-12-15, fifth report: the tests, the chip table, the images of all years and the first evaluation finish well

- Date: report of 2026-12-15 14:38 CST. Update at 11:45, jobs submitted at 11:46
- Stage and step: setup 4, A3, A5, B1
- Code: ce0cf44 for all jobs (`UPDATED f53b05e -> ce0cf44`)
- Job: `tests` 6944121, `chips` 6944123, `hls` 6944127 tasks 2018 to 2025, `evaluate` 6944130
- What was run: the commands of the next step of entry 10
- Outcome: finished, all four with exit code 0.
  - `tests`: 123 passed, 1 skipped, 622 s (12 min with the start). The 8 new tests pass on Argon
  - A3 `chips`: `CHIPS DONE` after 1 min. The table was made while only 2023 had images: 5192 chips of
    the domain, 4898 usable in 2023, mean share of valid pixels 0.983, of clear pixels 0.829. Usable chips
    by spatial block: A 1263, B 1233, C 1187, D 1215. The other years show 0 usable chips, as expected at
    that time. The correction of entry 10 works on the real grid
  - B1 `hls`: all 8 tasks ended with exit code 0, the stacks of 8 of 8 years are on disk. The Earthdata
    login worked in every task. The report shows the log of 2025 only: started 12:48, 135 of 135 tile
    windows, `HLS 2025 DONE` after 60 min, with four years at the same time (57 min for 2023 alone). The
    task of 2023 found its stack and ended at once
  - A5 `evaluate`: `released-released_v1: 03 ok, 04 ok`, `EVALUATE DONE` after 1 min. Released model, map
    of 2023, whole domain, against the benchmark: F1 of corn 87.31, F1 of soybean 85.81, overall accuracy
    72.43, mean IoU of the 13 classes 31.42, RMSE of the row crop share of the units 5.69. The line `no
    comparison could be made` is expected: a comparison needs two products
  - reading of these numbers: corn and soybean are mapped well, the low mean IoU says that some of the
    other 11 classes are mapped badly or hardly occur. Which ones is in the table by class, asked with
    the next report. Not compared with the six-basin results of the paper yet: those numbers are with
    the operator
- Evidence: `report.txt` of 2026-12-15 14:38:05
- Decision and next step: stage A is complete. Next: B2 and B3, the released model on the 7 other years
  (first command of stage C, it needs the images only), and B4 once B2 has ended well
- Open questions for the operator: do the numbers of 2023 (F1 of corn 87.3, of soybean 85.8) agree with
  the six-basin results? Not blocking for the next step

### Next step on Argon (for entry 11). Done on 2026-12-15, see entry 12

No update is needed: the code on Argon (ce0cf44) is the right one. In the folder
`/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`.

First, submit three jobs. Each answer must start with `SUBMITTED`.

```bash
bash argon/submit.sh argon/jobs/chips.job
```

```bash
bash argon/submit.sh argon/jobs/public_chips.job
```

```bash
bash argon/submit.sh -N t0 argon/jobs/gpu.job --tier t0
```

Second, about ten minutes later, look at the end of the newest chip table log.

```bash
tail -n 2 $(ls -t logs/chips.o* | head -n 1)
```

Only when it shows `CHIPS DONE` and `exit code 0`, submit the pilot. When the log has no `JOB END`
line yet, wait and look again. With another exit code, do not submit the pilot, and send the report.

```bash
bash argon/submit.sh -N pilot argon/jobs/gpu.job --tier pilot
```

Third, the next day, or when no job of the folder is left, make the report and send all of it, with
the answers of the three commands after it.

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

```bash
grep -h "Earthdata login\|JOB END" logs/hls.o6944127.*
```

```bash
ls -lh ../work/hls
```

```bash
cat ../work/products/released-released_v1/tables/table3_domain_by_year.csv
```

### 12. 2026-12-15, sixth report: the released model on all years, the pilot of the five models, all evaluated

- Date: report of 2026-12-15 19:08 CST, with the complete log of the pilot. Jobs submitted 14:44 to 18:12
- Stage and step: B2, B3, B4, the first command of stage C (`t0`), A5 again for the new maps
- Code: ce0cf44 for all jobs
- Job: `chips` 6945418, `public_chips` 6945421, `t0` 6945425, `pilot` 6945626, `evaluate` 6947076
- What was run: the commands of the next step of entry 11, then `argon/jobs/evaluate.job --steps 03,04`
- Outcome: finished, all five with exit code 0.
  - released model, whole domain, by year (table `table3_domain_by_year.csv`). 2022 is the year of its training
    chips and is not in this table. Mean of the 7 years: F1 of corn 84.2, F1 of soybean 82.1

    | Year | F1 corn | F1 soybean | OA (13 classes) | Quantity disagreement |
    |---|---|---|---|---|
    | 2018 | 83.8 | 80.4 | 68.2 | 13.4 |
    | 2019 | 80.0 | 80.5 | 62.5 | 17.8 |
    | 2020 | 84.2 | 81.1 | 69.5 | 10.2 |
    | 2021 | 85.7 | 83.7 | 70.4 | 13.4 |
    | 2023 | 87.3 | 85.8 | 72.4 | 12.2 |
    | 2024 | 81.6 | 80.2 | 63.2 | 22.7 |
    | 2025 | 86.5 | 83.0 | 72.5 | 10.8 |

  - 2019 and 2024 are the weak years. In 2024 the model misses corn and soybean (producer accuracy 76.7 and
    72.4, user accuracy 87.0 and 89.9). 2019 was the year of late planting. The cause is not shown yet
  - pilot, map of 2023, whole domain, against the benchmark. The networks were trained for 2 epochs on 1050
    chips, so their numbers say nothing about the real runs

    | Product | F1 corn | F1 soybean | OA | Mean IoU |
    |---|---|---|---|---|
    | released model | 87.3 | 85.8 | 72.4 | 31.4 |
    | LightGBM on single pixels (pilot) | 90.1 | 89.2 | 81.1 | 38.7 |
    | Prithvi-EO-1.0-100M (pilot) | 78.9 | 76.8 | 60.0 | 15.3 |
    | Prithvi-EO-2.0-300M (pilot) | 78.7 | 81.5 | 62.8 | 18.2 |

    The report was cut before the rows of the U-Net and TerraMind for the whole domain
  - LightGBM, trained on 315 000 pixels of Iowa from 7 other years, is better than the released model in 2023.
    One year and a small training set: a first sign that regional labels matter, not a result
  - speed and memory of the pilot on an A10 (second epoch):

    | Model | Chips per second | Data wait | GPU memory | One map |
    |---|---|---|---|---|
    | U-Net | 65.0 | 82% | 2.0 GB | 3.3 min |
    | Prithvi-EO-1.0-100M | 58.7 | 14% | 6.0 GB (first epoch 7.3) | 4.7 min |
    | Prithvi-EO-2.0-300M | 23.6 | 5% | 13.0 GB | 7.2 min |
    | TerraMind-base | 40.1 | 40% | 11.9 GB | 4.5 min |
    | LightGBM (12 cores) | | | | 19.3 min |

  - estimate for the real runs from these speeds, with 40 epochs (the most that is possible, most runs stop
    earlier), training and mapping, without the wait in the queue: one run of a fold 1.9 h (U-Net), 2.1 h
    (Prithvi 100M), 5.1 h (Prithvi 300M), 3.0 h (TerraMind). `t1` and `t2` together 16, 18, 44 and 26 h,
    in sum about 105 GPU hours. One job per model, all at the same time: about 2 days for the longest
  - the pilot was interrupted by the scheduler while LightGBM made its map, and continued by itself at 17:16.
    The report said `20 min`, which is the last start only. The steps in the log add up to about 46 min.
    The scheduler also moved the job several times before its first start (`failed 24 : migrating`)
  - the GPU of a job is named in its first line (`GPU 4`, then `GPU 2`)
  - `hls` 6944127: no line `Earthdata login`, so every task logged in at the first try. 58 to 62 min per year
    with four at the same time. Each stack has 6.0 GB, the folder 49 GB
  - the report counted 6166 and 1542 public chips, exactly twice the right number. 12332 files were unpacked,
    four for each chip instead of two. Most likely the archive was made on a Mac and holds a hidden file
    `._name` next to every file. Not shown yet. No effect on the training: it reads the chips of the list only
- Changes made for this entry, on the laptop: 11 reading processes (D6). The best epoch by corn and soybean
  (D7). The tier `lr` (D9). Hidden files are left out when the public chips are unpacked and counted. The
  report gives the minutes of an interrupted job as `since the last of N starts`, one line of results for
  every product, and the values of the learning rate check
- Evidence: `report.txt` of 2026-12-15 19:08:40, and the three commands after it. 130 tests pass on the laptop
- Decision and next step: D6 to D9. Stage B is complete except for B5, the check of the learning rate
- Open questions for the operator: do the numbers of the released model agree with the six-basin results?

### Next step on Argon (for entry 12). Done on 2026-12-15 and 2026-12-16, see entry 13

Only after the assistant says that the changes are on GitHub. In the folder
`/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`.

First, get the changes. The last line must start with `UPDATED ce0cf44 ->`.

```bash
bash argon/update.sh
```

Second, submit five jobs. Each answer must start with `SUBMITTED`.

```bash
bash argon/submit.sh argon/jobs/tests.job
```

```bash
bash argon/submit.sh -N lr_unet argon/jobs/gpu.job --tier lr --only unet
```

```bash
bash argon/submit.sh -N lr_p100 argon/jobs/gpu.job --tier lr --only prithvi_v1_100
```

```bash
bash argon/submit.sh -N lr_p300 argon/jobs/gpu.job --tier lr --only prithvi_v2_300
```

```bash
bash argon/submit.sh -N lr_tmind argon/jobs/gpu.job --tier lr --only terramind_base
```

Third, the next day, make the report and send all of it, with the answers of the two commands after it.

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

```bash
cat logs/chips.o6945418
```

```bash
ls -a ../work/public_chips/training_chips | grep -c '^\._'
```

### 13. 2026-12-16, seventh report: the check of the learning rate ends at the end of its range for all networks

- Date: report of 2026-12-16 14:01 CST. Jobs submitted on 2026-12-15 19:33, the last one ended 2026-12-16 07:33
- Stage and step: B5, and the tests
- Code: 86e3cd9 for all jobs
- Job: `tests` 6947480, `lr_unet` 6947481, `lr_p100` 6947483, `lr_p300` 6947484, `lr_tmind` 6947486
- What was run: the commands of the next step of entry 12
- Outcome: finished, all five with exit code 0. Tests: 129 passed, 1 skipped. All 12 runs made the full 40 epochs.
  The four jobs were interrupted once or twice and continued by themselves
- Key numbers:
  - best mean F1 score of corn and soybean on the 1050 validation chips, and hours of training on a
    card of 44 GB (an A40 for Prithvi 100M, the report does not name the other cards)

    | Network | 1e-4 | 3e-4 | 1e-3 | Hours per run |
    |---|---|---|---|---|
    | U-Net | 0.923 | 0.930 | **0.932** | 0.7 |
    | Prithvi-EO-1.0-100M | 0.926 | 0.932 | **0.935** | 1.5 |
    | Prithvi-EO-2.0-300M | 0.942 | 0.945 | **0.946** | 3.7 |
    | TerraMind-base | 0.933 | 0.937 | **0.940** | 1.1 |

  - the best value is the highest one tried for all four networks, so D9 asks for one more value. The steps get
    small: from 3e-4 to 1e-3 the gain is 0.001 to 0.003. One seed and one fold, so the size of the noise is not known
  - in the runs with 1e-3 the value hardly changes in the last epochs, so 40 epochs are enough for them
  - wait for chips: U-Net 75% (82% in the pilot), TerraMind 14 to 18% (40%), Prithvi 0 to 2%. Speed 180, 118, 87
    and 33.5 chips/s (U-Net, TerraMind, Prithvi 100M, Prithvi 300M). The cards changed too, so the part of the 11
    reading processes cannot be told. The U-Net still waits most of the time, but it is the shortest job
  - share of clear pixels by year (mean of the domain chips, log of job 6945418):

    | Year | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
    |---|---|---|---|---|---|---|---|---|
    | Clear | 0.801 | 0.691 | 0.646 | 0.775 | 0.701 | 0.829 | 0.687 | 0.684 |

    2020 and 2025 have less clear sky than 2019 and 2024, and the released model is better there (entry 12). So
    the mean share of clear pixels alone does not explain the weak years 2019 and 2024. It can still be one window
  - public chips: 6166 hidden files in the folder of the 3083 training chips, one for each of the two files of a
    chip. This confirms the cause given in entry 12. They do no harm
- Changes made for this entry, on the laptop: the value 3e-3 in the tier `lr` (16 runs now), the documents
- Evidence: `report.txt` of 2026-12-16 14:01:34, and the two commands after it
- Decision and next step: D10. The fourth value for the four networks. At the same time the LightGBM runs of `t1`
  and `t2`, which have no such learning rate to settle
- Open questions for the operator: do the numbers of the released model agree with the six-basin results?

### Next step on Argon (for entry 13). Done on 2026-12-16, see entry 14

Only after the assistant says that the changes are on GitHub. In the folder
`/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`.

First, get the changes. The last line must start with `UPDATED 86e3cd9 ->`.

```bash
bash argon/update.sh
```

Second, submit five jobs. Each answer must start with `SUBMITTED`. The twelve runs that are done are not trained
again.

```bash
bash argon/submit.sh -N lr_unet argon/jobs/gpu.job --tier lr --only unet
```

```bash
bash argon/submit.sh -N lr_p100 argon/jobs/gpu.job --tier lr --only prithvi_v1_100
```

```bash
bash argon/submit.sh -N lr_p300 argon/jobs/gpu.job --tier lr --only prithvi_v2_300
```

```bash
bash argon/submit.sh -N lr_tmind argon/jobs/gpu.job --tier lr --only terramind_base
```

```bash
bash argon/submit.sh argon/jobs/lgbm.job --tier t1 t2
```

Third, when the jobs have ended, make the report and send all of it.

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

### 14. 2026-12-17, eighth report: 3e-3 does not train, the learning rate is 1e-3, LightGBM is trained and mapped

- Date: report of 2026-12-17 17:25 CST. Jobs submitted on 2026-12-16 14:55, the last one ended 2026-12-17 00:16
- Stage and step: B5 (fourth value), and the LightGBM runs of stage C
- Code: cf4c3ce for all jobs
- Job: `lr_unet` 6952187, `lr_p100` 6952190, `lr_p300` 6952195, `lr_tmind` 6952200, `lgbm` 6952204
- What was run: the commands of the next step of entry 13
- Outcome: `lr_unet` and `lgbm` finished with exit code 0. `lr_p100`, `lr_p300` and `lr_tmind` ended with exit
  code 1: their run with 3e-3 broke off with `loss is not finite`. This is a result of the check, not a fault of
  the code
- Key numbers:
  - the check, best mean F1 score of corn and soybean on the validation chips:

    | Network | 1e-4 | 3e-4 | 1e-3 | 3e-3 |
    |---|---|---|---|---|
    | U-Net | 0.923 | 0.930 | **0.932** | 0.918, stopped after 12 epochs |
    | Prithvi-EO-1.0-100M | 0.926 | 0.932 | **0.935** | broke off in epoch 7, 0.919 until then |
    | Prithvi-EO-2.0-300M | 0.942 | 0.945 | **0.946** | broke off in epoch 8, 0.929 until then |
    | TerraMind-base | 0.933 | 0.937 | **0.940** | broke off in epoch 9, 0.924 until then |

  - the U-Net with 3e-3 was stopped by the patience of 8 epochs while the learning rate was still high. Its value
    is therefore not the value of a full training. The runs with 1e-3 all made 40 epochs
  - the gradients are limited to a norm of 1 in every run, and 3e-3 broke off all the same
  - speed on an A10 (all four jobs, node with 8 cards): 1.4 min per epoch (U-Net, wait for chips 64%), 2.8 min
    (Prithvi 100M, 1%), 2.9 min (TerraMind, 1 to 2%), 7.4 min (Prithvi 300M, 0%). A training of 40 epochs: 1.0,
    1.9, 1.9 and 4.9 h. Estimate for `t1` and `t2` of one network with the maps, without waiting and
    interruptions: 9 h (U-Net), 17 h (Prithvi 100M), 18 h (TerraMind), 43 h (Prithvi 300M) on an A10, about a
    quarter less on a card of 44 GB
  - LightGBM: 9 of 9 runs, 16 maps, 559 min on 32 cores. A training of a fold about 12 min (3,150,000 training
    pixels, 25 to 44 rounds), a map of a year 6 to 9 min. Validation pixels, F1 of corn and soybean: 0.898
    (fold 2023), 0.875 (2024), 0.914 (2025). The other folds are in the log, not in the report. The maps are not
    evaluated yet
- Changes made for this entry, on the laptop: the learning rate 1e-3 for every network in `experiments.yaml`
  (the U-Net had it already), a test for it, the documents
- Evidence: `report.txt` of 2026-12-17 17:25:21. 131 tests pass on the laptop
- Decision and next step: D11. Stage B is complete. The four networks of `t1` and `t2`, one job each, and the
  evaluation of the maps that exist, with all steps (steps 05 to 09 run on Argon for the first time)
- Open questions for the operator: do the numbers of the released model agree with the six-basin results?

### Next step on Argon (for entry 14)

Only after the assistant says that the changes are on GitHub. In the folder
`/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval`.

First, get the changes. The last line must start with `UPDATED cf4c3ce ->`.

```bash
bash argon/update.sh
```

Second, submit five jobs. Each answer must start with `SUBMITTED`.

```bash
bash argon/submit.sh -N unet argon/jobs/gpu.job --tier t1 t2 --only unet
```

```bash
bash argon/submit.sh -N p100 argon/jobs/gpu.job --tier t1 t2 --only prithvi_v1_100
```

```bash
bash argon/submit.sh -N p300 argon/jobs/gpu.job --tier t1 t2 --only prithvi_v2_300
```

```bash
bash argon/submit.sh -N tmind argon/jobs/gpu.job --tier t1 t2 --only terramind_base
```

```bash
bash argon/submit.sh argon/jobs/evaluate.job
```

Third, once a day while the jobs run, and when all have ended, make the report and send all of it.

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```
