# Running the experiment on Argon, step by step

Argon is the computing cluster of the University of Iowa. You do not run the work yourself on it: you
hand a **job** to the scheduler, the scheduler runs it on a free computer of the cluster, and you can
log out in the meantime. This page gives every command, in order.

Words used below:

| Word | Meaning |
|---|---|
| login node | the computer you reach with `ssh`. Only for small things: editing, submitting jobs, looking at results. A program may use 16 GB of memory there, not more |
| compute node | a computer of the cluster that runs jobs. Some have GPUs |
| job | a script that the scheduler runs for you on a compute node. Every job here is a file in `argon/jobs/` |
| queue | a group of compute nodes with its own rules |
| slot | one processor thread, with about 4 GB of memory |
| log | the text file a job writes while it runs (`logs/<job name>.o<job number>`) |

## Which queue does what

| Work | Queue | Why |
|---|---|---|
| downloads, HLS stacks, chip table, LightGBM, evaluation | `IFC` | ten nodes with 112 cores and 512 GB each. **This queue has no GPU** |
| training and maps of the networks | `all.q` | every GPU of the cluster, several of your jobs at the same time. A job can be interrupted when the owner of a node needs it. It is then started again by the scheduler and continues from the last finished epoch |
| training and maps of the networks | `UI-GPU` | a job is never interrupted, but only one of your jobs runs at a time |

The job files already ask for the right queue. `all.q` is the default for the networks. To send a
network job to `UI-GPU` instead, add `-q UI-GPU` after `qsub`.

## 0. What you need before you start

- an Argon account, and Duo on your phone (the login asks for it)
- the campus network, or the University VPN
- a NASA Earthdata account (free, https://urs.earthdata.nasa.gov): user name and password
- about 300 GB free in `/Dedicated/lss-nasa-nfews` (the check in section 3 prints the free space)

## 1. Log in

On your computer, open a terminal (on Windows: PowerShell) and type, with your HawkID:

```bash
ssh YOUR_HAWKID@argon.hpc.uiowa.edu
```

Off campus without the VPN the command is `ssh -p 40 YOUR_HAWKID@argon.hpc.uiowa.edu`. Type your
HawkID password (nothing is shown while you type), then confirm on Duo. You are now on a login node.

## 2. Set up (once)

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

**2.4 Switch the environment on:**

```bash
source argon/env.sh
```

Type this in every new terminal, before any `python` command. Besides the paths, it tells Python to use
one processor thread on the login node. Without it Python starts a thread for each of the 80 cores of the
login node, goes over the memory limit there and stops with `Cannot allocate memory` or
`Segmentation fault`. The jobs read the same file by themselves.

After this step the project folder looks like this:

```
/Dedicated/lss-nasa-nfews/crops_paper1/
    crops_eval/     the code. You always work from this folder
    miniforge3/     the Python installer
    env/            Python and the packages
    work/           all data and all results
    hf_cache/       pretrained models that are downloaded
```

## 3. Configure (once)

**3.1 Earthdata login.** The satellite images are downloaded with your Earthdata account. The account
is read from a small private file in your home folder. Open the editor:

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

**3.2 Check which queues you can use:**

```bash
whichq
```

The list must contain `IFC`, `UI-GPU` and `all.q`. If `IFC` is missing, ask the managers of the IFC
queue for access. Until then every CPU job below also works with `qsub -q UI ...`.

**3.3 Check one CPU node and one GPU node.** These two small jobs test the storage, Python, the GPU, the
internet connection of the compute nodes and the Earthdata file:

```bash
qsub argon/jobs/check_cpu.job
```

```bash
qsub argon/jobs/check_gpu.job
```

Each command answers `Your job 1234567 ("check_cpu") has been submitted`. Look at your jobs:

```bash
qstat -u $USER
```

`qw` = waiting, `r` = running, no line = finished. When both are finished, read the two logs:

```bash
cat logs/check_cpu.o*
```

```bash
cat logs/check_gpu.o*
```

The last line of each must be `CHECK PASSED`. If it is `CHECK FAILED`, the lines above say what is
missing (section 9).

## 4. Test

The tests of the code, on a compute node (about 10 minutes):

```bash
qsub argon/jobs/tests.job
```

When it is finished:

```bash
tail -n 3 logs/tests.o*
```

The last line must be like `63 passed`. If a test fails, send the log file and do not go on.

## 5. Submit the jobs

The rule for this whole section: **submit one step, wait until it is finished (`qstat -u $USER` shows
no line for it), read the end of its log, then submit the next step.** The log of a job is
`logs/<name>.o<job number>`, and `tail -n 5 logs/<name>.o*` shows its last lines. Every job can be
submitted again without harm: what is already done is not done again.

### Stage A. The first map: the released model on 2023

| Step | What it does |
|---|---|
| A1 | builds the watersheds and counties of the domain and the benchmark (Cropland Data Layer) of every year |
| A2 | downloads the satellite images (HLS) of 2023 and puts them on the grid of the benchmark |
| A3 | makes the table of all image chips |
| A4 | maps 2023 with the released Prithvi crop model, without any training |
| A5 | compares this map with the benchmark |

A1 (log ends with `PREPARE DONE`):

```bash
qsub argon/jobs/prepare.job
```

A2 (log `logs/hls.o<number>.2023` ends with `HLS 2023 DONE`):

```bash
qsub -t 2023 argon/jobs/hls.job
```

A3 (log ends with `CHIPS DONE`):

```bash
qsub argon/jobs/chips.job
```

A4 (the end of the log `logs/t0.o<number>` says `1 of 1 runs finished`):

```bash
qsub -N t0 argon/jobs/gpu.job --tier t0 --years 2023
```

A5 (log ends with `EVALUATE DONE`):

```bash
qsub argon/jobs/evaluate.job --steps 03,04
```

Stop here. The tables are in `work/products/released-released_v1/tables`. Compare the numbers of 2023
with the six-basin results of the paper before going on.

### Stage B. All years, and a small trial of the training

B1. The satellite images of all years, four years at the same time (2023 is not built again). Each year
has its own log `logs/hls.o<number>.<year>`:

```bash
qsub argon/jobs/hls.job
```

B2. The chip table again, now with all years:

```bash
qsub argon/jobs/chips.job
```

B3. The public training chips of 2022 (11 GB):

```bash
qsub argon/jobs/public_chips.job
```

B4. The pilot: three very small training runs (U-Net, Prithvi-EO-2.0 and LightGBM) that go through the
whole chain in minutes. It shows that training works on the GPU and how fast it is:

```bash
qsub -N pilot argon/jobs/gpu.job --tier pilot
```

The end of the log `logs/pilot.o<number>` must say `3 of 3 runs finished`. Send this log: the batch sizes
and the time needed by the real runs are settled from it.

### Stage C. The main experiment

Five models are trained in the same way, first on the public chips of 2022 (tier `t1`), then on Iowa
with one year and one group of watersheds left out each time (tier `t2`). One job per model, all
submitted at once:

```bash
qsub -N t0 argon/jobs/gpu.job --tier t0
```

```bash
qsub -N unet argon/jobs/gpu.job --tier t1 t2 --only unet
```

```bash
qsub -N p100 argon/jobs/gpu.job --tier t1 t2 --only prithvi_v1_100
```

```bash
qsub -N p300 argon/jobs/gpu.job --tier t1 t2 --only prithvi_v2_300
```

```bash
qsub -N tmind argon/jobs/gpu.job --tier t1 t2 --only terramind_base
```

```bash
qsub argon/jobs/lgbm.job --tier t1 t2
```

These jobs run for days. You can log out. To see what is done, at any time:

```bash
python scripts/22_run_queue.py --list
```

The end of a log says for example `9 of 9 runs finished`. When a job has ended and the two numbers are
not the same (`7 of 9 runs finished, 2 left`), submit the same command again: it continues with what is
left.

When all are finished, evaluate every product and compare them:

```bash
qsub argon/jobs/evaluate.job --redo
```

### Stage D. The extra experiments

Fewer dates, frozen encoder, other seeds and fewer labels (tiers `x_dates`, `x_frozen`, `x_seeds`,
`x_budget`, 164 runs, done in this order). `--drop-weights` deletes the trained network of a run once its maps are written,
which saves more than 100 GB. The record of the run is kept.

```bash
qsub -N x_unet argon/jobs/gpu.job --tier x_dates x_frozen x_seeds x_budget --only unet --drop-weights
```

```bash
qsub -N x_p100 argon/jobs/gpu.job --tier x_dates x_frozen x_seeds x_budget --only prithvi_v1_100 --drop-weights
```

```bash
qsub -N x_p300 argon/jobs/gpu.job --tier x_dates x_frozen x_seeds x_budget --only prithvi_v2_300 --drop-weights
```

```bash
qsub -N x_tmind argon/jobs/gpu.job --tier x_dates x_frozen x_seeds x_budget --only terramind_base --drop-weights
```

```bash
qsub argon/jobs/lgbm.job --tier x_dates x_budget
```

Then the evaluation of the new products:

```bash
qsub argon/jobs/evaluate.job
```

## 6. Check on jobs

Your jobs and their state (`qw` waiting, `r` running, `Eqw` error before the start):

```bash
qstat -u $USER
```

The last lines of a log, and the same while the job is running (`Ctrl+C` stops the watching, not the job):

```bash
tail -n 20 logs/unet.o1234567
```

```bash
tail -f logs/unet.o1234567
```

Every run of the experiment with its state, and every product with its maps:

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

How a finished job ended (run time, memory, exit status):

```bash
qacct -j 1234567
```

## 7. Results

Everything is in `/Dedicated/lss-nasa-nfews/crops_paper1/work`:

| Folder | Content |
|---|---|
| `products/<product>/pred/map13_<year>.tif` | the crop map of a product for one year |
| `products/<product>/tables`, `figures` | the evaluation of the product (steps 03 to 09) |
| `comparisons/summary_products.csv` | all products side by side |
| `comparisons/compare__released-released_v1.csv` | every product against the released model, with intervals |
| `runs/<run>` | the record of one training run: settings, chips used, history, result |

To copy the tables to your own computer, type this on your computer (not on Argon):

```bash
scp -r YOUR_HAWKID@data.hpc.uiowa.edu:/Dedicated/lss-nasa-nfews/crops_paper1/work/comparisons .
```

## 8. Every time you come back

```bash
ssh YOUR_HAWKID@argon.hpc.uiowa.edu
```

```bash
cd /Dedicated/lss-nasa-nfews/crops_paper1/crops_eval
```

```bash
source argon/env.sh
```

To get a new version of the code (only when no job is running):

```bash
git pull
```

## 9. When something fails

| What you see | What to do |
|---|---|
| the setup ends with `SETUP FAILED` after `4/4 Check`, with `CRASHED`, `FAILED` or `Segmentation fault` | a package is installed but does not load. Run `bash argon/diagnose.sh` and send the file `diagnose.log` of the project folder (section 2.3) |
| a `python` command typed on the login node stops with `Cannot allocate memory` or `Segmentation fault` | the terminal has not read the settings. Run `source argon/env.sh`, then the command again (section 2.4) |
| `qsub` answers that the queue `IFC` is unknown or not allowed | run `whichq`. Without access to `IFC`, add `-q UI` after `qsub` for the CPU jobs |
| a job stays in state `Eqw` | it could not start, most often because it was not submitted from the folder `crops_eval`. Read the reason with `qstat -j <number>`, cancel with `qdel <number>`, go to the folder (section 8) and submit again |
| a GPU job stays in state `qw` for hours | all GPUs that fit are busy. Wait, or submit to the other GPU queue (`-q UI-GPU`) |
| `check_gpu`: `GPU usable by PyTorch: NO` | the GPU driver of the cluster is older than the PyTorch build. Run `TORCH_INDEX=https://download.pytorch.org/whl/cu118 bash argon/setup_env.sh` on the login node, then the check again |
| a check says `NOT REACHED` for a web site | the compute nodes cannot reach that site. Send the log: the download steps then have to be run in another way |
| a check says `~/.netrc NOT FOUND` | do step 3.1 |
| step A2 stops with a login error | the user name or password in `~/.netrc` is wrong. Try them on the Earthdata web site, correct the file (step 3.1) and submit again |
| `CUDA out of memory` in a log | in `experiments.yaml`, halve `batch_size` of that model and double `accumulate`. Submit again: the run continues |
| `FAILED in training` or `FAILED in mapping` for one run | the other runs go on. Submit the same command again when the job has ended. If the same run fails again, send the log |
| a job has left `qstat` and its log has no line `JOB ENDED` | it was interrupted and could not be started again. Submit the same command again: it continues |
| `job 1234567 is working on it, left alone` | two of your jobs selected the same run. The second one leaves it to the first. Nothing to do |
| you want to train a run from zero | delete its folder `work/runs/<run>` and submit again |

Questions about the cluster itself (account, queues, storage): research-computing@uiowa.edu.

## 10. What has been checked

The job files and the setup script were written from the documentation of Argon and checked for syntax
on a laptop. On Argon, so far (4 December 2026):

- the setup installed all packages on a login node (CentOS 7, Python 3.12.16, PyTorch 2.6.0 for CUDA
  12.4, TerraTorch 1.2.14, LightGBM 4.7.0)
- its last step, which loads the packages, failed the first time. The login node has 80 cores and allows a
  program 16 GB of memory. With one thread per core, loading the packages goes over that limit. With one
  thread per library every package loads (shown by `argon/diagnose.sh`). The setup and `argon/env.sh` now
  set one thread on the login node

The jobs have not been run on Argon. The points that can need a change:

- the packages on a compute node, and the memory limit there (section 3.3 tells: each check prints it)
- whether the compute nodes reach the internet (section 3.3 tells)
- the number of slots and the memory of the jobs (`#$ -pe smp` in the job files)
- the time of each step: nothing has been measured yet. The pilot gives the first numbers
