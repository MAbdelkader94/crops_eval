# IDAS: a second window on the project

The experiment runs on the Argon cluster: see [argon/README.md](../argon/README.md). IDAS is the
interactive JupyterLab service of the University. It is a separate service with its own computers, its
own software and its own home folder. It has no scheduler, so it cannot run the jobs of this project.

What IDAS can be in this project: a second window on the **same** project folder, to update the code,
to make and read the report, and to look at logs, tables and figures in the browser. This works only
when the storage share of the project is mounted in the IDAS session (section 1).

**The rule: nothing on IDAS trains or maps into the work folder of Argon, and the Python environment
of Argon is never used from IDAS.** Two programs that write to the same run destroy it, and neither
of them notices.

| On IDAS | Allowed? |
|---|---|
| `bash argon/update.sh` in the mounted folder | yes |
| `bash argon/report.sh` in the mounted folder | yes |
| reading logs, tables and figures in JupyterLab | yes |
| submitting a job | only after `ssh` to Argon (section 4) |
| `source argon/env.sh`, or any `python` command of this project in the mounted folder | no |
| training, mapping or evaluating with `HLSEVAL_WORK` set to a folder under `~/LSS` | no |
| editing a file of the mounted folder | no. The code is changed on the laptop |

Nothing on this page has been tried on IDAS yet. It is written from the documentation of the
University (links at the end). The scripts `update.sh` and `report.sh` were tested on a laptop with
made-up logs, also without a scheduler, which is the situation of IDAS.

## 1. Start a session with the share mounted

The project lives on the storage share `lss-nasa-nfews`. On Argon its path is
`/Dedicated/lss-nasa-nfews/crops_paper1`.

1. Open IDAS in the browser and start a research session.
2. In the form "Server Options", type the name of the share, `lss-nasa-nfews`, into the field
   "LSS Dedicated". (If the form has no such field, or the share does not appear afterwards, try the
   field "LSS Shared".)
3. "Mount Argon Home: Yes" is optional. It shows your Argon home folder at `~/hpchome`.
4. Start the session and open a Terminal (File, New, Terminal).

A mounted share appears at `~/LSS/<share name>`. The project is then at:

```
~/LSS/lss-nasa-nfews/crops_paper1/crops_eval     the code (the same folder as on Argon)
~/LSS/lss-nasa-nfews/crops_paper1/work           all data and results
~/LSS/lss-nasa-nfews/crops_paper1/report.txt     the newest report
```

A share can be mounted only when it was made accessible from IDAS. **Whether this is the case for
`lss-nasa-nfews` is not known yet.** If the share does not appear, see section 6.

Two facts about a session: it is ended after 18 hours without interactive activity (a running program
does not count as activity), and the IDAS home folder holds 100 GB and is not backed up.

## 2. Six checks (once)

Type these in the IDAS Terminal, one by one, and send everything they print. They change nothing.

Check 1. Is the share mounted? The answer must contain `lss-nasa-nfews`.

```bash
ls ~/LSS/
```

Check 2. Is the code visible? The answer must list `README.md`, `report.sh`, `update.sh` and more.

```bash
ls ~/LSS/lss-nasa-nfews/crops_paper1/crops_eval/argon
```

Check 3. Is there really no scheduler? The expected answer is `no scheduler commands here`.

```bash
command -v qsub qstat || echo "no scheduler commands here"
```

Check 4. Is git installed, and does it reach GitHub? First the version:

```bash
git --version
```

then, from the folder of the code, one line with a long code and the word `HEAD`:

```bash
cd ~/LSS/lss-nasa-nfews/crops_paper1/crops_eval
```

```bash
git ls-remote origin HEAD
```

Check 5. How is the share mounted, and who owns the files? Three short answers for the assistant:

```bash
df -hT .
```

```bash
id -u
```

```bash
stat -c '%u %a %n' . argon/env.sh
```

Check 6. Does git see the folder as unchanged? **The answer must be empty.**

```bash
git status --short | head
```

| What you see | Meaning |
|---|---|
| check 1 or 2: `No such file or directory` | the share is not mounted in this session (section 6) |
| check 3 prints a path such as `/usr/bin/qsub` | unexpected. Send it. Do not submit from IDAS |
| check 4: `git: command not found`, or an error of `git ls-remote` | the update cannot be done from IDAS. The report still works. Do the update on Argon |
| check 6 lists files, or says `dubious ownership` | git on IDAS sees the folder differently than git on Argon. **Do not run the update on IDAS.** Send the lines |

## 3. Update and report from IDAS

Only after the six checks gave the expected answers.

```bash
cd ~/LSS/lss-nasa-nfews/crops_paper1/crops_eval
```

The state of everything, in one file to send:

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

On IDAS the report says `no scheduler on this computer: the states below come from the logs`. A job
whose log has no end line is then shown as `no JOB END line: running, or stopped`, and a job without
a log as `no log yet: waiting, or not started`. Only the report made on Argon can tell these apart.
The table of the runs is left out on IDAS, because it needs the Python environment of Argon.

The new version of the code:

```bash
bash argon/update.sh
```

Without a scheduler the update decides from the record of submissions (`logs/submitted.tsv`) and the
end lines of the logs whether a job is still alive, and refuses when one is. A job that was cancelled
leaves no end line and looks alive for ever from IDAS: in that case, do the update on the Argon login
node, where the scheduler is asked.

In JupyterLab, the file browser on the left shows the same folders under `LSS`. Logs are in
`crops_eval/logs`, tables and figures in `work/products/<product>/tables` and `figures`, the
comparison of the products in `work/comparisons`. Open and read. Do not save a file there.

## 4. Submit a job from the IDAS Terminal

Jobs are submitted on an Argon login node, always. From the IDAS Terminal, go there first:

```bash
ssh -p 40 YOUR_HAWKID@argon.hpc.uiowa.edu
```

Type your HawkID password and confirm on Duo. The prompt now shows an Argon login node, and
everything is done as in [argon/README.md](../argon/README.md), from the Argon path:

```bash
cd /Dedicated/lss-nasa-nfews/crops_paper1/crops_eval
```

```bash
bash argon/submit.sh argon/jobs/check_cpu.job
```

`bash argon/submit.sh` typed in the IDAS Terminal without the `ssh` answers
`NOT SUBMITTED: this computer (...) has no scheduler`. Nothing is harmed by that.

## 5. What is never done on IDAS

- No `source argon/env.sh` in the mounted folder. It would put the Python of Argon first, which was
  built for the computers of Argon.
- No `python scripts/...` in the mounted folder, and no `HLSEVAL_WORK` that points under `~/LSS`.
- No second copy of the code in the IDAS home that is used to update or to submit. A copy in the IDAS
  home is another folder. Updating it changes nothing on Argon. (The sandbox of section 7 is such a
  copy, used for nothing else.)
- No editing of the code. Changes are made on the laptop and arrive with `bash argon/update.sh`.

## 6. If the share is not visible on IDAS

Then IDAS adds nothing to the work on Argon. Everything is typed on the Argon login node, and IDAS is
at most a terminal for the `ssh` of section 4.

To read results in JupyterLab later, there are two ways:

- ask for the share to be made accessible from IDAS (the Workflow form "Large Scale Storage (LSS)
  Request", or the owner of the share)
- start the session with "Mount Argon Home: Yes" and copy the few small tables you want to see into
  your Argon home, which appears at `~/hpchome`

## 7. Optional: a sandbox on IDAS

This section is separate from everything above and is not needed for the paper. It is for trying the
code by hand on an IDAS GPU: the tests, the synthetic demonstration, at most one small run. It uses
**its own copy of the code and its own small work folder in the IDAS home**. Nothing of it touches
the project folder, nothing is committed from it, and its numbers are not results of the paper (the
setup of IDAS installs the newest PyTorch, not the version of Argon).

Once:

```bash
mkdir ~/crops_sandbox
```

```bash
cd ~/crops_sandbox
```

```bash
git clone https://github.com/MAbdelkader94/crops_eval.git
```

```bash
cd crops_eval
```

```bash
bash idas/setup_env.sh
```

In every new terminal:

```bash
source ~/envs/crops_eval/bin/activate
```

```bash
cd ~/crops_sandbox/crops_eval
```

```bash
export HLSEVAL_WORK=~/crops_sandbox/work
```

```bash
export HF_HOME=~/crops_sandbox/work/hf_cache
```

Check with `echo $HLSEVAL_WORK` that the path does **not** contain `LSS` before any `python` command.

The tests (a few minutes. About 4 minutes on a laptop and about 5 minutes on a compute node of Argon
were measured. Not measured on IDAS):

```bash
python -m pytest tests -q
```

The whole chain on a synthetic landscape, without any download:

```bash
python tests/synthetic_pipeline.py
```

One small real run, the released model on 2023. It needs about 40 GB of the 100 GB of the IDAS home
while the year is built (an estimate, not measured), and the Earthdata file `~/.netrc` in the IDAS
home. You make that file yourself, as in section 3.1 of [argon/README.md](../argon/README.md), and
you never send its content.

```bash
python scripts/00_build_domain.py
```

```bash
python scripts/01_prepare_cdl.py --years 2023
```

```bash
python scripts/02_prepare_grid.py --what units
```

```bash
python scripts/10_hls_stacks.py --years 2023 --max-hours 6
```

Repeat the last command until it says that the stack exists. Then:

```bash
python scripts/11_chip_index.py --years 2023
```

```bash
python scripts/22_run_queue.py --tier t0 --years 2023
```

```bash
python scripts/30_evaluate_product.py --all --steps 03,04
```

A long command survives a closed browser tab when it is started with `nohup`:

```bash
nohup python scripts/10_hls_stacks.py --years 2023 --max-hours 6 > hls.log 2>&1 &
```

```bash
tail -f hls.log
```

When something fails in the sandbox:

| What you see | What to do |
|---|---|
| `CUDA out of memory` | a smaller `batch_size` for that model in `experiments.yaml` of the sandbox copy, and `accumulate` raised by the same factor. This edit stays in the sandbox |
| a run failed | the queue goes on with the next run. `python scripts/22_run_queue.py --list` shows the state. Run the same command again |
| you want to train a run from zero | delete its folder `~/crops_sandbox/work/runs/<run>` |

To remove the sandbox: delete the folders `~/crops_sandbox` and `~/envs/crops_eval`.

## Where this comes from

Documentation of the University of Iowa (read in December 2026):

- Accessing IDAS for Research Use: https://uiowa.atlassian.net/wiki/spaces/hpcdocs/pages/76514933
- Accessing LSS Shares from IDAS: https://uiowa.atlassian.net/wiki/spaces/hpcdocs/pages/1263337473
- Comparing IDAS and Argon: https://uiowa.atlassian.net/wiki/spaces/hpcdocs/pages/540606569
- IDAS Home Directory: https://uiowa.atlassian.net/wiki/spaces/hpcdocs/pages/1697906696
