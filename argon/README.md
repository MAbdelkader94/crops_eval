# Running the experiment on Argon, step by step

Argon is the computing cluster of the University of Iowa. You do not run the work yourself on it: you
hand a **job** to the scheduler, the scheduler runs it on a free computer of the cluster, and you can
log out in the meantime. This page gives every command, in order.

Words used below:

| Word | Meaning |
|---|---|
| login node | the computer you reach with `ssh`. Only for small things: updating the code, submitting jobs, making the report. A program may use 16 GB of memory there, not more |
| compute node | a computer of the cluster that runs jobs. Some have GPUs. A program has no memory limit of this kind there |
| job | a script that the scheduler runs for you on a compute node. Every job here is a file in `argon/jobs/` |
| queue | a group of compute nodes with its own rules |
| slot | one processor thread, with about 4 GB of memory |
| log | the text file a job writes while it runs (`logs/<job name>.o<job number>`) |
| version of the code | seven letters and digits, for example `91df16d`. Every change of the code has its own. The logs, the report and the results carry it |
| report | one text file with the state of everything: `report.txt`, made by `bash argon/report.sh`. It is what you send |

## Which queue does what

| Work | Queue | Why |
|---|---|---|
| downloads, HLS stacks, chip table, LightGBM, evaluation | `IFC` | nodes with 112 cores and 512 GB each. **This queue has no GPU** |
| training and maps of the networks | `all.q` | every GPU of the cluster, several of your jobs at the same time. A job can be interrupted when the owner of a node needs it. It is then started again by the scheduler and continues from where the run was last saved |
| training and maps of the networks | `UI-GPU` | a job is never interrupted, but only one of your jobs runs at a time |

The job files already ask for the right queue. `all.q` is the default for the networks. To send a
network job to `UI-GPU` instead, add `-q UI-GPU` as the first words after `bash argon/submit.sh`.

Your other array job (from another project folder) uses the queue `IFC` too. The CPU jobs of this
project can therefore wait in the state `qw` for a while. This is normal. If the wait is too long, add
`-q UI` as the first words after `bash argon/submit.sh` (not tried on Argon yet).

A GPU node of `all.q` that was checked has four NVIDIA A10 cards with 23 GB each. A job uses one of them.

## The loop: one step, one report

All the work follows the same six actions. Nothing is edited on Argon: the code is changed on the
laptop, by the assistant, and arrives with the update.

| # | Action | Command |
|---|---|---|
| 1 | get the newest code | `bash argon/update.sh` |
| 2 | submit **one** step | `bash argon/submit.sh <words of the step>` |
| 3 | wait. You can log out | |
| 4 | make the report | `bash argon/report.sh` |
| 5 | send the report to the assistant | `cat ../report.txt`, copy all of it into the chat |
| 6 | the assistant answers with the next step | |

The report can be made at any time, also while a job runs. It changes nothing. One file holds
everything the assistant needs: the code version, the free space, your jobs, what is on disk, how the
GPU is used, the results so far and the ends of the logs. You do not have to choose what to send.

What to send in which situation, and how to copy it: [docs/feedback_guide.md](../docs/feedback_guide.md).
What was run so far, what came out and what was decided: [docs/results_log.md](../docs/results_log.md).

The three scripts `update.sh`, `submit.sh` and `report.sh`, and the first and last lines of the logs
(section 6.2), were tested on a laptop with made-up logs and a made-up scheduler. **They have not been
run on Argon yet.** Their first use on Argon is a test: if one of them prints something you do not
expect, send what it printed.

## 0. What you need before you start

- an Argon account, and Duo on your phone (the login asks for it)
- the campus network, or the University VPN
- a NASA Earthdata account (free, https://urs.earthdata.nasa.gov): user name and password
- about 300 GB free in `/Dedicated/lss-nasa-nfews` (the report prints the free space)

## 1. Log in

On your computer, open a terminal (on Windows: PowerShell) and type, with your HawkID:

```powershell
ssh YOUR_HAWKID@argon.hpc.uiowa.edu
```

Off campus without the VPN the command is `ssh -p 40 YOUR_HAWKID@argon.hpc.uiowa.edu`. Type your
HawkID password (nothing is shown while you type), then confirm on Duo. You are now on a login node.

## 2. Set up (once)

This section is done: the environment exists and the checks of section 3.3 passed with it. It stays
here for a new project folder.

**2.1 Make the project folder** on your storage share:

```bash
cd /Dedicated/lss-nasa-nfews
```

```bash
mkdir crops_paper1
```

```bash
cd crops_paper1
```

**2.2 Get the code:**

```bash
git clone https://github.com/MAbdelkader94/crops_eval.git
```

```bash
cd crops_eval
```

**2.3 Install Python and the packages.** This takes 15 to 40 minutes and prints a lot of text. Leave the
terminal open until the last lines say `SETUP OK`.

```bash
bash argon/setup_env.sh
```

If the connection drops, or the last line is `SETUP FAILED`: log in again, go back to the folder
(section 8) and run the same command again. It keeps what is already installed. If it fails twice, send
the file `/Dedicated/lss-nasa-nfews/crops_paper1/setup_env.log`.

The last step of the setup (`4/4 Check`) loads every package once. If it says `CRASHED` or `FAILED` for a
package, or `Segmentation fault`, the packages are installed but one of them does not work on Argon. Run
the diagnosis, which changes nothing and takes 5 to 20 minutes:

```bash
bash argon/diagnose.sh
```

and send the file `/Dedicated/lss-nasa-nfews/crops_paper1/diagnose.log`. To see it on the screen:
`cat ../diagnose.log`.

**2.4 Switch the environment on** (only needed before a `python` command that you type yourself):

```bash
source argon/env.sh
```

It tells Python to use one processor thread on the login node. Without it Python starts a thread for
each of the 80 cores of the login node, goes over the memory limit there and stops with
`Cannot allocate memory` or `Segmentation fault`. The jobs read the same file by themselves. The
update, the submission and the report do not need it.

After this step the project folder looks like this:

```
/Dedicated/lss-nasa-nfews/crops_paper1/
    crops_eval/     the code. You always work from this folder
    miniforge3/     the Python installer
    env/            Python and the packages
    work/           all data and all results
    hf_cache/       pretrained models that are downloaded
    report.txt      the newest report (section 6.1)
```

## 3. Configure (once)

**3.1 Earthdata login.** The satellite images are downloaded with your Earthdata account. The account
is read from a small private file in your home folder. You make this file yourself. Never send its
content, and never type the password into a chat. Open the editor:

```bash
nano ~/.netrc
```

Type this single line, with your own Earthdata user name and password:

```
machine urs.earthdata.nasa.gov login YOUR_USER password YOUR_PASSWORD
```

Save with `Ctrl+O` then `Enter`, leave with `Ctrl+X`. Then make the file readable by you only:

```bash
chmod 600 ~/.netrc
```

The checks and the report only say `found, private` or `NOT FOUND` for this file. They never show
what is in it. The checks also ask the server once and say `accepted` or `NOT ACCEPTED` with the
reason, without the user name and the password.

**3.2 Check which queues you can use:**

```bash
whichq
```

The list must contain `IFC`, `UI-GPU` and `all.q`. If `IFC` is missing, ask the managers of the IFC
queue for access. Until then, add `-q UI` as the first words after `bash argon/submit.sh` for every
CPU job below.

**3.3 Check one CPU node and one GPU node.** These two small jobs test the storage, Python, the GPU, the
internet connection of the compute nodes, the Earthdata file, and two commands the jobs rely on
(`qstat` and `git` on a compute node):

```bash
bash argon/submit.sh argon/jobs/check_cpu.job
```

```bash
bash argon/submit.sh argon/jobs/check_gpu.job
```

Each command answers with one line like `SUBMITTED job 1234567   code 91df16d   log logs/check_cpu.o1234567`.
Wait two or three minutes, then make the report and send it:

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

In the report, both jobs must have the state `ended, exit code 0`, and the line `CHECK PASSED` must
stand before the end line of each log. If a log says `CHECK FAILED`, the lines above it say what is
missing (section 9).

Both checks passed in December 2026 (between the 4th and the 6th), in their first form. The part on `qstat` and `git`, and the
line that names the GPU given to the job, are new and have not been run on Argon. Run both checks once
more: it is also the smallest first trial of `submit.sh` and `report.sh`.

## 4. Test

The tests of the code, on a compute node (about 5 minutes of work, measured in December 2026, plus the
time the job waits):

```bash
bash argon/submit.sh argon/jobs/tests.job
```

When it has ended (the report shows it):

```bash
bash argon/report.sh
```

The job must have the state `ended, exit code 0`. The line before the end line of the log says how
many tests passed, with no `failed` and no `error` (63 passed when the job was last run, in December
2026. Tests were added since: 131 pass on the laptop). If a test fails, send the report and do not go on.

Run the tests again after every update that says `Python files changed`.

## 5. Submit the jobs

The rule for this whole section: **submit one step, wait until it has ended, make the report, send it,
and submit the next step only when the report shows `ended, exit code 0` for the step.** Steps that
do not need each other can be submitted together when the next step of
[docs/results_log.md](../docs/results_log.md) says so.

Every step is submitted with `bash argon/submit.sh` and the words of the step. The script

- refuses when a file of the code was changed in this folder
- refuses when the same words were already submitted and that job is still waiting or running
- writes one line to the record of submissions `logs/submitted.tsv`: time, job number, version of the
  code, words
- answers `SUBMITTED job <number>   code <version>   log logs/<name>.o<number>`, or
  `NOT SUBMITTED: <reason>`

Every job can be submitted again without harm: what is already done is not done again.

### Stage A. The first map: the released model on 2023

| Step | What it does |
|---|---|
| A1 | builds the watersheds and counties of the domain and the benchmark (Cropland Data Layer) of every year |
| A2 | downloads the satellite images (HLS) of 2023 and puts them on the grid of the benchmark |
| A3 | makes the table of all image chips |
| A4 | maps 2023 with the released Prithvi crop model, without any training |
| A5 | compares this map with the benchmark |

A1 (`PREPARE DONE` stands before the end line of the log):

```bash
bash argon/submit.sh argon/jobs/prepare.job
```

A2 (log `logs/hls.o<number>.2023`, `HLS 2023 DONE` stands before its end line):

```bash
bash argon/submit.sh -t 2023 argon/jobs/hls.job
```

A3 (`CHIPS DONE` stands before the end line):

```bash
bash argon/submit.sh argon/jobs/chips.job
```

A4 (log `logs/t0.o<number>`, the line before the end line says `1 of 1 runs finished`):

```bash
bash argon/submit.sh -N t0 argon/jobs/gpu.job --tier t0 --years 2023
```

A5 (`EVALUATE DONE` stands before the end line. `EVALUATE FAILED` means that a product could not be
evaluated):

```bash
bash argon/submit.sh argon/jobs/evaluate.job --steps 03,04
```

Stop here and send the report. The tables are in `work/products/released-released_v1/tables`, and the
report shows the small table of 2023. The numbers of 2023 are compared with the six-basin results of
the paper before going on.

### Stage B. All years, and a small trial of the training

B1. The satellite images of all years, four years at the same time (2023 is not built again). Each year
has its own log `logs/hls.o<number>.<year>`, and the report gives one state per year:

```bash
bash argon/submit.sh argon/jobs/hls.job
```

B2. The chip table again, now with all years:

```bash
bash argon/submit.sh argon/jobs/chips.job
```

B3. The public training chips of 2022 (11 GB):

```bash
bash argon/submit.sh argon/jobs/public_chips.job
```

B4. The pilot: one very small training run for every model. It goes through the whole chain in
minutes. It shows that training works on the GPU, how fast it is and how much GPU memory each model
uses:

```bash
bash argon/submit.sh -N pilot argon/jobs/gpu.job --tier pilot
```

The line before the end line of the log `logs/pilot.o<number>` must say `N of N runs finished`, with
the same number twice. Send the report: the batch sizes and the time needed by the real runs are
settled from the pilot (section 6.3), and written into [docs/results_log.md](../docs/results_log.md).

B5. The check of the learning rate: four values for each of the four networks, on the fold of 2023. These are
full trainings without maps. One job per network, all submitted at once. One training took 0.7 h (U-Net), 1.1 h
(TerraMind), 1.5 h (Prithvi 100M) and 3.7 h (Prithvi 300M) on a card of 44 GB, and takes longer on an A10. A value that
is done is not trained again:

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

Send the report when all four have ended. Section 5 of the report lists the value of each run. The learning
rate of each network is then written into `experiments.yaml` on the laptop, before stage C.

Done on 2026-12-16: the value 0.001 is used for every network. The three runs of the foundation models with
0.003 broke off (`loss is not finite`). That is the result of the check for this value, and the report keeps
listing them as failed. Do not submit them again.

### Stage C. The main experiment

The learning rate of the networks was settled with step B5 (decision D11). The
measure that selects the best epoch and the output resolution of the foundation models were settled after the
pilot (decisions D7 and D8 in [docs/results_log.md](../docs/results_log.md)).

Five models are trained in the same way, first on the public chips of 2022 (tier `t1`), then on Iowa
with one year and one group of watersheds left out each time (tier `t2`). One job per model, all
submitted at once:

```bash
bash argon/submit.sh -N t0 argon/jobs/gpu.job --tier t0
```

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
bash argon/submit.sh argon/jobs/lgbm.job --tier t1 t2
```

These jobs run for days. You can log out. To see what is done, at any time, make the report. Send it
once a day while the jobs run, and when a job has ended.

The line before the end line of a log says for example `9 of 9 runs finished`. When a job has ended
and the two numbers are not the same (`7 of 9 runs finished, 2 left`), the job ends with exit code 1.
Send the report. In most cases the answer is to submit the same command again: it continues with what
is left.

Do not update the code while these jobs wait or run. `bash argon/update.sh` refuses by itself, because a
job must end with the code it started with.

When all six have ended and the report shows every run of `t0`, `t1` and `t2` as done, evaluate every
product and compare them:

```bash
bash argon/submit.sh argon/jobs/evaluate.job --redo
```

### Stage D. The extra experiments

Fewer dates, frozen encoder, other seeds and fewer labels (tiers `x_dates`, `x_frozen`, `x_seeds`,
`x_budget`, done in this order). `--drop-weights` deletes the trained network of a run once its maps
are written, which saves more than 100 GB. The record of the run is kept.

```bash
bash argon/submit.sh -N x_unet argon/jobs/gpu.job --tier x_dates x_frozen x_seeds x_budget --only unet --drop-weights
```

```bash
bash argon/submit.sh -N x_p100 argon/jobs/gpu.job --tier x_dates x_frozen x_seeds x_budget --only prithvi_v1_100 --drop-weights
```

```bash
bash argon/submit.sh -N x_p300 argon/jobs/gpu.job --tier x_dates x_frozen x_seeds x_budget --only prithvi_v2_300 --drop-weights
```

```bash
bash argon/submit.sh -N x_tmind argon/jobs/gpu.job --tier x_dates x_frozen x_seeds x_budget --only terramind_base --drop-weights
```

```bash
bash argon/submit.sh argon/jobs/lgbm.job --tier x_dates x_budget
```

Then, when all of them have ended, the evaluation of the new products:

```bash
bash argon/submit.sh argon/jobs/evaluate.job
```

## 6. Check on jobs

### 6.1 The report

This is the way to look at the state of the project, and the only thing you need to send:

```bash
bash argon/report.sh
```

It writes `/Dedicated/lss-nasa-nfews/crops_paper1/report.txt` and prints the path and the size. The
last line on the screen is `REPORT DONE. Send the file ...`. Show the file and copy all of it:

```bash
cat ../report.txt
```

The file is short enough to paste into a chat (normally under 400 lines, no line longer than 300
characters). Its last line starts with `END OF REPORT`. If that line is missing in what you pasted,
the copy was cut: send the rest, or fetch the file ([docs/feedback_guide.md](../docs/feedback_guide.md)).

| Section of the report | What it holds |
|---|---|
| 1 | time, computer, folder, version of the code, files changed here, the last updates |
| 2 | free space of the project folder |
| 3 | your jobs of this folder in the scheduler, and the reason when a job is in an error state. Your jobs of other folders are counted in one line |
| 4 | the last 15 submissions, each with its state |
| 5 | what is on disk: benchmark years, HLS stacks, chip table, public chips, runs by state, products with maps, and on Argon the table of the runs |
| 6 | how the GPU is used: the last epoch lines of each training job |
| 7 | the results so far |
| 8 | the ends of the logs, failed jobs first |

When a job failed, add its number. The complete log of that job is then put at the end of the report
(a very long log is cut in the middle):

```bash
bash argon/report.sh --job 1234567
```

`bash argon/report.sh --quick` leaves out the table of the runs. It is faster, because Python is not
started.

Every report is also kept with its date in `logs/reports/`, so an earlier report can be read again.

### 6.2 How to read a log

Every log has the same first two lines and the same last line:

```
JOB START  unet  job 1234567  task   node argon-itf-bx47-12  queue all.q  slots 12  restarted 0  GPU 0
JOB START  code 91df16d  (at submission 91df16d)  2026-12-14 09:12:03  words: --tier t1 t2 --only unet
...
JOB END  unet  job 1234567  task   exit code 0  312 min  2026-12-14 14:24:40
```

One rule reads every log:

| Last line of the log | Meaning |
|---|---|
| `JOB END ... exit code 0` | the job finished well |
| `JOB END ... exit code` with another number | the job failed. The lines above the end line say why. A line `STOPPED at line ...` names the command that failed |
| no `JOB END` line | the job is still running, or it was stopped from outside (cancelled, or interrupted and not started again yet) |

A job that was interrupted and started again writes a second pair of `JOB START` lines into the same
log, with `restarted 1`. The report does this reading for you: section 4 gives the state of every job.

Logs of jobs that were submitted before these lines existed do not have them. The report shows them as `old format`.

### 6.3 The three GPU numbers of a training log

During training, every epoch writes one line:

```
loyo-unet-y2023-d123-b100-full-s0: epoch 3/40 loss 0.6123 val f1_cornsoy 0.8312 * | 85.2 chips/s, data wait 12%, GPU 9.8 of 22.5 GB, 3.1 min
```

`*` marks an epoch that is the best so far. The three numbers after the bar say how well the GPU is
used. Section 6 of the report collects them.

| Number | Meaning | When it looks wrong |
|---|---|---|
| `chips/s` | training speed, in image chips per second | much lower than in the pilot for the same model |
| `data wait` | share of the training time in which the GPU waited for chips | high: the reading of the chips is the limit, not the GPU. The number of reading processes is then changed |
| `GPU a of b GB` | most GPU memory the run held, of the memory of the card (23 GB on an A10) | far below the memory of the card: the batch size can be raised. Close to it: there is no room for a larger batch |

The pilot of 2026-12-15 gave the first values for each model (entry 12 of the results log), and the later
runs are judged against them. You do not change anything on
Argon: you send the report, the assistant changes the batch size or the number of reading processes
on the laptop, and the change arrives with `bash argon/update.sh`. What was settled is written under
"Decisions" in [docs/results_log.md](../docs/results_log.md).

### 6.4 Other commands

Your jobs in the scheduler (all folders):

```bash
qstat -u $USER
```

| State | Meaning |
|---|---|
| `qw` | waiting |
| `hqw` | waiting, held until another job has ended |
| `r` | running |
| `Rq` | was interrupted, waits to be started again |
| `Rr` | was interrupted, runs again |
| `Eqw` | error before the start (section 9) |
| no line | the job is over: finished, failed or cancelled. The report says which |

The last lines of one log, and the same while the job is running (`Ctrl+C` stops the watching, not the job):

```bash
tail -n 20 logs/unet.o1234567
```

```bash
tail -f logs/unet.o1234567
```

The newest log of a job name (a name such as `t0` is used by more than one job):

```bash
ls -t logs/t0.o* | head -n 1
```

Every run of the experiment with its state, and every product with its maps (type `source argon/env.sh`
first. The report already holds a short form of the first table):

```bash
python scripts/22_run_queue.py --list
```

```bash
python scripts/22_run_queue.py --products
```

Cancel a job (the number is in the first column of `qstat`):

```bash
qdel 1234567
```

How a job that is over ended, as the scheduler recorded it (run time, memory, exit status):

```bash
qacct -j 1234567
```

## 7. Results

Everything is in `/Dedicated/lss-nasa-nfews/crops_paper1/work`:

| Folder | Content |
|---|---|
| `products/<product>/pred/map13_<year>.tif` | the crop map of a product for one year |
| `products/<product>/tables`, `figures` | the evaluation of the product (steps 03 to 09). `tables/table3_domain_by_year.csv` is the small table of the whole domain by year |
| `comparisons/summary_products.csv` | all products side by side |
| `comparisons/compare__released-released_v1.csv` | every product against the released model, with intervals |
| `runs/<run>` | the record of one training run: settings, chips used, history, result |

Section 7 of the report shows the first lines of `summary_products.csv`, or the small table of each
product while that file does not exist yet.

To copy the tables to your own computer, type this on your computer (not on Argon):

```powershell
scp -r YOUR_HAWKID@data.hpc.uiowa.edu:/Dedicated/lss-nasa-nfews/crops_paper1/work/comparisons .
```

## 8. Every time you come back

```powershell
ssh YOUR_HAWKID@argon.hpc.uiowa.edu
```

```bash
cd /Dedicated/lss-nasa-nfews/crops_paper1/crops_eval
```

See where things stand:

```bash
bash argon/report.sh
```

Get the new version of the code. Use this command and never `git pull`:

```bash
bash argon/update.sh
```

| Last line | Meaning | What to do |
|---|---|---|
| `ALREADY UP TO DATE <version>` | nothing new | go on |
| `UPDATED <old> -> <new>` | the new code is here. The line is also added to `logs/updates.log` | read the lines above it: they say when the tests (section 4) or the setup (section 2.3) must be run again |
| `NOT UPDATED: the files above were changed in this folder` | a file of the code differs from GitHub | send the lines. Nothing is edited on Argon |
| `NOT UPDATED: jobs of this folder are waiting or running` | a job would continue with other code than it started with | wait until they have ended (the report shows them), then update |
| `NOT UPDATED:` with another reason | GitHub was not reached, or the folder and GitHub do not fit | send the lines |

The version that is installed:

```bash
git log -1 --oneline
```

Before a `python` command that you type yourself, and only then:

```bash
source argon/env.sh
```

A folder that was cloned before `argon/update.sh` existed gets its first update with one `git pull`,
typed when no job of the folder is waiting or running. The last entry of
[docs/results_log.md](../docs/results_log.md) gives the steps for the folder on Argon.

## 9. When something fails

In every case: make the report (`bash argon/report.sh`, or `bash argon/report.sh --job <number>` for a
failed job) and send it. The table says what the cause usually is.

| What you see | What to do |
|---|---|
| the setup ends with `SETUP FAILED` after `4/4 Check`, with `CRASHED`, `FAILED` or `Segmentation fault` | a package is installed but does not load. Run `bash argon/diagnose.sh` and send the file `diagnose.log` of the project folder (section 2.3) |
| a `python` command typed on the login node stops with `Cannot allocate memory` or `Segmentation fault` | the terminal has not read the settings. Run `source argon/env.sh`, then the command again (section 2.4) |
| `NOT SUBMITTED: this computer (...) has no scheduler` | you are not on an Argon login node (for example in an IDAS terminal). Log in to Argon (section 1, or section 10 from IDAS) and submit there |
| `NOT SUBMITTED: the files above were changed in this folder` | send the lines. Nothing is edited on Argon |
| `NOT SUBMITTED: job ... has the same words and is still waiting or running` | the step is already submitted. Nothing to do. The report shows its state |
| the scheduler answers that the queue `IFC` is unknown or not allowed | run `whichq`. Without access to `IFC`, add `-q UI` as the first words after `bash argon/submit.sh` for the CPU jobs |
| a job stays in state `Eqw` | it could not start. Section 3 of the report gives the reason of the scheduler. Send the report, then cancel the job with `qdel <number>` |
| a CPU job stays in state `qw` for hours | the queue `IFC` is busy, also with your other array job. Wait, or submit with `-q UI` |
| a GPU job stays in state `qw` for hours | all GPUs that fit are busy. Wait, or submit to the other GPU queue (`-q UI-GPU`) |
| a log says `STOPPED: job ... is already working on` a stage | two jobs were submitted for the same stage. The second one did nothing. Wait for the first |
| `check_gpu`: `GPU usable by PyTorch: NO` | the GPU driver of the cluster is older than the PyTorch build. Run `TORCH_INDEX=https://download.pytorch.org/whl/cu118 bash argon/setup_env.sh` on the login node, then the check again. (In December 2026 the check passed with driver 535.216.01 and PyTorch 2.6.0 for CUDA 12.4) |
| a check says `NOT REACHED` for a web site | that site did not answer from the compute node. In December 2026 all sites were reached, so run the check once more. If it stays, send the report |
| a check or the report says `~/.netrc NOT FOUND` | do step 3.1 |
| step A2 stops with a login error | the user name or password in `~/.netrc` is wrong. Try them on the Earthdata web site, correct the file yourself (step 3.1) and submit again. Do not send the file |
| `CUDA out of memory` in a log | send the report with `--job <number>`. The batch size of that model is lowered on the laptop and arrives with `bash argon/update.sh`. Then submit the same command again: the run continues |
| `FAILED in training` or `FAILED in mapping` for one run | the other runs go on, and the job ends with exit code 1. The report lists the run with its error. Send it. If the answer is to try again, submit the same command again |
| the report says `gone without JOB END` for a job | it was stopped from outside: cancelled, or interrupted and not started again. The report adds what the scheduler recorded (memory, exit status). Send it. In most cases the same command is submitted again and continues |
| a log says `the code of this folder changed since this job started` | the folder was updated while the job ran. The job stopped before the next run, so that no result mixes two versions. Submit the same command again |
| `job 1234567 is working on it, left alone` | two of your jobs selected the same run. The second one leaves it to the first. Nothing to do |
| a log says `last.pt cannot be read ... the run starts from zero` | the saved state of a run was cut when a job was interrupted. The run trains again from its first epoch by itself. Nothing to do |
| `the chips of this run changed since it started` for one run | the chip table was built again (step A3 or B2) while this run was half trained. Send the report |
| a run has a `warning` about one class in the report | the trained model gives nearly every pixel the same class. Send the report before its maps are used |
| you want to train a run from zero | ask first. It means deleting the folder `work/runs/<run>` and submitting again |

Questions about the cluster itself (account, queues, storage): research-computing@uiowa.edu.

## 10. From IDAS

IDAS is the interactive JupyterLab service of the University. It is not needed for this project. It can
be useful as a second window on the same folder: to update the code, to make and read the report, and
to look at logs, tables and figures in the browser. **Jobs are never submitted from IDAS itself, and
nothing on IDAS trains or maps into the work folder of Argon.** The details and the checks are in
[idas/README.md](../idas/README.md). In short:

| | |
|---|---|
| where the project appears | `~/LSS/lss-nasa-nfews/crops_paper1/crops_eval`, when the share `lss-nasa-nfews` was typed into the field "LSS Dedicated" (or "LSS Shared") when the session was started. This needs a share that was made accessible from IDAS, which is **not known yet** for this share |
| allowed there | `bash argon/update.sh`, `bash argon/report.sh`, reading logs, tables and figures |
| not allowed there | `source argon/env.sh` and any `python` command of this project, training or mapping into `work`, submitting jobs without `ssh` |
| submitting from an IDAS terminal | first `ssh -p 40 YOUR_HAWKID@argon.hpc.uiowa.edu`, then everything as on this page |
| if the share is not visible on IDAS | everything is typed on the Argon login node. IDAS is then only a terminal for `ssh` |

On IDAS there is no scheduler. The report then says
`no scheduler on this computer: the states below come from the logs`, and the update decides from the
record of submissions and from the end lines of the logs whether a job is still alive.

Nothing of this section has been tried on IDAS yet.

## 11. What has been checked

Measured on Argon between 4 and 6 December 2026:

- the setup installed all packages on a login node (CentOS 7, Python 3.12.16, PyTorch 2.6.0 for CUDA
  12.4, TerraTorch 1.2.14, LightGBM 4.7.0)
- its last step, which loads the packages, failed the first time. The login node has 80 cores and allows a
  program 16 GB of memory. With one thread per core, loading the packages goes over that limit. With one
  thread per library every package loads (shown by `argon/diagnose.sh`). The setup and `argon/env.sh` now
  set one thread on the login node
- `check_cpu` passed: a compute node of `IFC` has 112 cores and no memory limit of this kind, it reaches
  every web site the downloads need, and it sees the storage and the Earthdata file
- `check_gpu` passed: the GPU node of `all.q` had four NVIDIA A10 with 23 GB each (driver 535.216.01),
  and PyTorch 2.6.0 for CUDA 12.4 can use the GPU
- the tests pass on a compute node: 63 passed in 307 seconds. (The first try gave 53 passed and 10
  errors, because the work folder of the environment replaced the small test folder. Corrected)
- step A1 (`prepare`) was started. It stopped twice at the download of the benchmark file of 2020 with
  an error 500 of the server. The first correction (try again) was not the cause. The file was already
  complete, and the server answers 500 when it is asked for the rest of a complete file. Both are
  corrected. The benchmark of 2018 and 2019 was on disk at that time
- step A1 was submitted again on 2026-12-06 (job 6868117). The benchmark of all 8 years (2018 to 2025),
  the grid and the raster of the watersheds were made. The job then stopped at the raster of the
  counties with a `TopologyException`: three of the 57 subbasin outlines of the domain cross
  themselves. Corrected: such outlines are repaired when they are read. A1 has to be submitted once more
- `bash argon/report.sh` worked on a login node on 2026-12-13 (first use of the new scripts on Argon)
- `bash argon/submit.sh` and the start and end lines of the logs worked on 2026-12-13. The tests passed
  on a compute node (104 passed, 1 skipped because the node has a scheduler), and both checks passed with
  their new parts: `qstat` and `git` (1.8.3.1) answer on the compute nodes, and a GPU job is given one GPU
  (`CUDA_VISIBLE_DEVICES` 0)
- the first jobs with a lock (`prepare` and `hls` of 2023, submitted the same day) ended at once with
  exit code 1 and no message. Cause: the job files stop at the first failing command, and reading a lock
  that did not exist yet counted as one. Corrected, and a job that stops now names the command
- on 2026-12-14 `bash argon/update.sh` took a new code for the first time, and three jobs finished well
  with it: the tests (115 passed, 1 skipped, 9 min), step A1 (`prepare`, 16 min) and step A2 (the
  satellite images of 2023, 57 min for 135 tile windows). The outlines that cross themselves were
  repaired in all three layers: 26 of 2438 watersheds, 3 of 57 subbasins, 77 of 739 counties

- on 2026-12-14 the released model made its first map (step A4): 2023 in 11 minutes on a GPU, on a node
  with NVIDIA A40 cards of 46 GB. So `all.q` gives different cards, A10 or A40
- one year of satellite images takes 6.0 GB on disk
- the chip table (A3) failed the same day: the grid is larger than the domain, and the table mixed the
  chips of the grid with the chips of the domain. Corrected. The line `STOPPED at line ...` was seen in
  its log, as intended
- the images of the 7 other years (B1) failed the same day at the Earthdata login, 9 hours after the
  same login had worked. The reason was not written. The login is now tried again when the server gives
  no answer, and its error says the reason. The checks have a new row that asks the server
- on 2026-12-15, with these corrections: the tests pass (123 passed, 1 skipped, 12 min), the chip table
  is made for 2023 (5192 chips of the domain, 4898 usable), and the satellite images of all 8 years are
  on disk. The login worked in all tasks. One year took 60 min with four years at the same time
- the first evaluation (A5) ran the same day in 1 min. Released model, 2023, whole domain: F1 of corn
  87.3, F1 of soybean 85.8, overall accuracy 72.4, mean IoU of the 13 classes 31.4
- later the same day: the chip table of all years (4 min), the public chips (4 min), the released model on the
  7 other years (45 min on a GPU), the pilot of all five models on an A10, and the evaluation of these 6
  products (15 min). The pilot was interrupted by the scheduler and continued by itself. The scheduler names
  the GPU of a job

Not run on Argon yet:

- training on the public chips (tier `t1`)
- steps 05 to 09 of the evaluation
- a refusal of `bash argon/update.sh` or `bash argon/submit.sh`. They were tested on a laptop with a
  made-up scheduler
- section 10 (IDAS)

The points that can still need a change:

- the number of slots and the memory of the jobs (`#$ -pe smp` in the job files)
- the time of each step: measured so far are the tests (9 to 12 min), A1 (16 min), one year of satellite
  images (57 to 62 min), one map of the released model (6 to 11 min), one map of another network (3 to 7 min)
  the nine LightGBM runs of `t1` and `t2` with their 16 maps (559 min on 32 cores) and the evaluation of 13 maps
  (15 min). One training of 40 epochs on a card of
  44 GB takes 0.7 to 3.7 h (B5). On an A10 it takes 1 to 5 h (1.4 to 7.4 min per epoch)

The current state of every step is kept in [docs/results_log.md](../docs/results_log.md).
