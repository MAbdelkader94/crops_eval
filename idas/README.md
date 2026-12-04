# Running on IDAS

The experiment is run on the Argon cluster: see [argon/README.md](../argon/README.md). IDAS gives
interactive sessions and a home folder of 100 GB, which the full experiment does not fit in. This page is
kept for interactive work (a look at results, a single small run).

IDAS gives an interactive session (terminal and notebooks) and, in a GPU session, one or more GPUs.
Sessions end, so every long step of this repository can be stopped and started again with the same
command. Nothing here needs a notebook: open a terminal in the session and run the scripts.

## 1. Once

```bash
git clone https://github.com/MAbdelkader94/crops_eval.git
cd crops_eval
bash idas/setup_env.sh
```

Earthdata login for the HLS download (step 10). Create the file `~/.netrc` yourself, with your own
account, and make it private:

```
machine urs.earthdata.nasa.gov login YOUR_USER password YOUR_PASSWORD
```

```bash
chmod 600 ~/.netrc
```

The Prithvi and TerraMind weights and the public chips are public on Hugging Face, no account is needed.

## 2. In every new terminal

```bash
source ~/envs/crops_eval/bin/activate
cd crops_eval
export HLSEVAL_WORK=/path/to/work        # large files: benchmark, stacks, runs, maps
export HF_HOME=$HLSEVAL_WORK/hf_cache    # pretrained weights, otherwise they fill the home folder
```

## 3. Storage

The default home folder of IDAS holds 100 GB. Estimates for the full experiment (to be confirmed by
the first year that is built):

| Item | Size | Note |
|---|---|---|
| CDL downloads (`cdl_raw`) | a few GB per year, more for the 10 m files of 2024 and 2025 | can be deleted after step 1 |
| Benchmark and units (`ref`, `units`) | about 3 GB | |
| HLS stacks (`hls`) | about 6 to 10 GB per year, 50 to 80 GB for eight years | the largest item |
| HLS scratch while one year is built | up to 24 GB | deleted when the year is complete |
| Public chips (`public_chips`) | 11 GB, twice that while unpacking | needed for tier t1 only |
| Pretrained weights (`hf_cache`) | about 5 GB | |
| Weights of the trained runs (`runs`) | 0.1 to 1.5 GB per run, more than 100 GB for all runs | use `--drop-weights` |
| Maps (`products`) | about 0.1 GB per map, 25 GB for all maps | |

This does not fit in 100 GB. Two ways out, they can be combined:

- ask for a larger allocation or a project share, and point `HLSEVAL_WORK` to it
- run the queue with `--drop-weights`: the weights of a network are deleted once its maps are written.
  The record of the run (settings, chips, history, validation result) is kept, and the run can be
  trained again when its weights are needed

## 4. Order of work

```bash
python -m pytest tests -q                                  # 5 minutes, checks the installation (no GPU needed)

python scripts/00_build_domain.py                          # units of analysis (downloads the watershed boundaries)
python scripts/01_prepare_cdl.py --years 2018-2025         # benchmark on the evaluation grid
python scripts/02_prepare_grid.py --what units             # unit rasters

python scripts/10_hls_stacks.py --years 2023 --search-only # how many scenes
python scripts/10_hls_stacks.py --years 2023 --max-hours 6 # repeat until the year is complete
python scripts/11_chip_index.py --years 2023

python scripts/22_run_queue.py --tier t0 --years 2023      # released model, one year: first real map
python scripts/30_evaluate_product.py --all --steps 03,04
```

Stop here and look at the result of 2023 against the six-basin maps of the paper. Then the other
years (steps 10 and 11 for 2018-2025), the pilot and the real tiers:

```bash
python scripts/22_run_queue.py --tier pilot                # small runs: is the GPU used, how many chips per second
python scripts/12_public_chips.py                          # 11 GB, for tier t1
python scripts/22_run_queue.py --tier t0 t1 t2 --max-hours 10 --drop-weights
python scripts/22_run_queue.py --list                      # what is done
python scripts/30_evaluate_product.py --all
python scripts/31_compare_products.py --ref released-released_v1
```

A long command survives a closed browser tab when it is started with `nohup` (or inside `tmux` when
it is installed):

```bash
nohup python scripts/22_run_queue.py --tier t2 --max-hours 10 --drop-weights > queue.log 2>&1 &
tail -f queue.log
```

## 5. Several GPUs

The queue uses one GPU. With several GPUs, start one queue per GPU on different models, each in its
own terminal. Runs of different models never write to the same folder:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/22_run_queue.py --tier t2 --only prithvi_v2_300 --drop-weights
CUDA_VISIBLE_DEVICES=1 python scripts/22_run_queue.py --tier t2 --only terramind --drop-weights
```

Do not start two queues that select the same runs.

## 6. When something fails

- `CUDA out of memory`: lower `batch_size` of the model in `experiments.yaml` and raise `accumulate`
  by the same factor, so that the effective batch stays the same. The run continues from its last epoch
- a run that failed is reported and the queue goes on. `--list` shows it as `running` or `none`.
  Run the queue again, or the single run with `python scripts/20_train.py --run <run_id>`
- to start a run from zero, delete its folder `<work>/runs/<run_id>`
