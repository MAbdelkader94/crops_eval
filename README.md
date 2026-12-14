# crops_eval

Crop maps from geospatial foundation models in the watersheds that drain Iowa, 2018 to 2025:
production of the maps and their evaluation against the Cropland Data Layer, from pixels to subbasins.

The repository has two parts.

- **`hlseval`** (steps 00 to 09) evaluates a set of annual maps: confusion matrices by HUC12 unit and
  county, agreement metrics, crop fractions across scales, interannual change and rotations, county
  acreage, drivers of the agreement, figures.
- **`cropmap`** (steps 10 to 31) makes the maps: HLS stacks for the whole domain, chips, training of
  several models under one recipe, wall-to-wall prediction, and the paired comparison of the products.

The experiment is described in [docs/experiment_design.md](docs/experiment_design.md). The runs are
listed in [experiments.yaml](experiments.yaml), the settings in [config.yaml](config.yaml).

The experiment is run on Argon, the cluster of the University of Iowa. **[argon/README.md](argon/README.md)
gives every command in order**: log in, set up, configure, test, submit the jobs, check them, results.
Notes for interactive work on the IDAS service are in [idas/README.md](idas/README.md).

## Runs and products

A **run** is one training job. A **product** is a set of annual maps that is evaluated. In the
leave-one-year-out regime the eight runs of a model feed one product: the map of year Y comes from
the run that never saw Y.

```
run      loyo-prithvi_v2_300-y2023-d123-b100-full-s0
product  loyo-prithvi_v2_300-d123-b100-full-s0
         regime-model-(fold)-dates-budget-mode-seed
```

`d123` = the three dates, `b100` = all training chips, `full` = encoder and decoder trained
(`frozen` = decoder only), `s0` = seed. Everything of a product is in
`<work>/products/<product>/` (`pred`, `tables`, `figures`, `product.yaml`), everything of a run in
`<work>/runs/<run>/`.

## Steps

| Step | Script | Result |
|---|---|---|
| 00 | `00_build_domain.py` | HUC8, HUC10, HUC12 units and counties of the domain (`data/units_*.geojson`) |
| 01 | `01_prepare_cdl.py` | benchmark on the evaluation grid (`ref/cdl13_<year>.tif`), defines the grid |
| 02 | `02_prepare_grid.py --what units` | unit rasters and tables |
| 10 | `10_hls_stacks.py` | HLS stack of each year (`hls/stack_<year>.tif`, `obs_<year>.tif`) |
| 11 | `11_chip_index.py` | table of all chips with labels, validity and dates |
| 12 | `12_public_chips.py` | the public fine-tuning chips of 2022 (tier `t1` only) |
| 20 | `20_train.py --run <run>` | one training run |
| 21 | `21_predict.py --run <run>` or `--product <product>` | maps |
| 22 | `22_run_queue.py --tier <tier>` | training and maps of all runs of a tier, resumable |
| 30 | `30_evaluate_product.py --all` | steps 03 to 09 for every product |
| 31 | `31_compare_products.py --ref <product>` | all products side by side, paired differences |

Steps 03 to 09 can also be run by hand for one product:

```bash
HLSEVAL_PRODUCT=loyo-unet-d123-b100-full-s0 python scripts/03_confusion.py
```

Without `HLSEVAL_PRODUCT` they work on `<work>/pred`, as in the first version of the framework. Maps
made elsewhere (the six-basin maps of 2026) become a product with
`HLSEVAL_PRODUCT=released_six_basins python scripts/02_prepare_grid.py --what pred`.

## Start

On Argon, follow [argon/README.md](argon/README.md). On a laptop, for the tests only (no GPU, no download):

```bash
pip install -r requirements.txt -r requirements-train.txt
python -m pytest tests -q                                     # about 4 minutes
python tests/synthetic_pipeline.py                            # the whole chain on a synthetic landscape
python scripts/22_run_queue.py --list                         # all runs of the experiment
```

## What has been tested, and what has not

Tested on a laptop (Windows, Python 3.12, CPU), 116 tests:

- the experiment matrix: names, folds, held-out blocks, products
- the splits: no chip of the test year or of the test subbasins in training or validation, validation
  watersheds separate from training, same chips for every model, nested label budgets
- the stacking of granules: reprojection from UTM, a pixel is written once, resume after a stop
- the model builders: Prithvi-EO-2.0 with dates and location, TerraMind and U-Net give the same
  interface (small encoders, random weights)
- the path of the released model gives the same map as the script that made the six-basin maps of the
  paper (same network, non-overlapping windows)
- the whole chain on a synthetic landscape, for both training regimes (chips of the grid with a year
  and a block left out, and single chip files as in the public dataset): chip index, training of a
  small U-Net and of LightGBM, stop and continue, maps that do not depend on the block size, evaluation
  with the regions `in` and `out`, paired comparison
- steps 03 to 09 in product mode, for a product with and without a fine-tuning year (run by hand on
  the synthetic demonstration `tests/synthetic_demo.py`, not part of the test suite)
- two products with identical maps compare as equal
- two batch jobs that select the same run: the second leaves it to the first
- the guards of a long campaign: a checkpoint that was cut while it was written does not block the
  run, a run continues only with the chips it started with, a failed run is shown as failed, a job
  keeps the version of the code it started with and stops when the folder is updated, a product is
  evaluated again when it got new maps
- the labels of held-out subbasins and of validation watersheds are not used, also inside chips at
  their border
- every network decides pixel by pixel (the foundation models through two learned upsampling steps)
- outlines of subbasins and counties that cross themselves (three of the 57 subbasins of the domain do,
  because the web service rounds the coordinates) are repaired when they are read: the unit rasters
  of step 2 and the domain mask of the HLS step are made, and the area of the domain does not change
- the scripts of the workflow (`argon/submit.sh`, `argon/update.sh`, `argon/job_start.sh`,
  `argon/report.sh`) against a made-up scheduler: start and end line of every log, one job per stage,
  refusals of a second submission and of an update while jobs are alive, the head of every real job
  file as far as its lock, and a line that names the command that stopped a job
- the import check of the setup: a package that fails or crashes Python is named, also when it only
  crashes after another package

Not tested, because it needs the cluster or an account:

- the job files of `argon/` as they are now. The setup, the two check jobs and the tests job ran on
  Argon in December 2026 (63 tests passed on a compute node). The files were changed since (start and
  end lines, locks, submission through `argon/submit.sh`) and are tested on the laptop against a
  made-up scheduler only
- search and download of HLS from Earthdata (step 10), and the size and time of a full year
- the download and the layout of the public chips (step 12), written from the dataset page
- training and mapping on a GPU, mixed precision, the memory needed by each encoder with the batch
  sizes of `experiments.yaml`
- the pretrained weights (the tests build the encoders with random weights) and the released checkpoint
  inside this code (the same model file produced the six-basin maps of the paper)
- run times: the numbers in the design document are estimates

The pilot tier exists to close these gaps in a few minutes of GPU time before the real runs.

## Layout

```
config.yaml            paths, grid, HLS windows, thresholds
experiments.yaml       models, regimes, tiers
hlseval/               evaluation library
cropmap/               map production library
  hls.py               scenes and stacks          chips.py     chip index
  splits.py            years, blocks, budgets     datasets.py  chips as tensors
  models/              encoders and baselines     train.py     training loop
  lgbm.py              pixel baseline             predict.py   wall-to-wall maps
  runs.py, queue.py    experiment matrix          compare.py   paired comparison
scripts/               numbered steps
data/                  small inputs: domain, class crosswalk, chips of 2022, spatial blocks
docs/                  experiment design, record of the results, how to send feedback
argon/                 step-by-step guide for the Argon cluster, setup, job files, and the three commands
                       of the daily work: update.sh (new code), submit.sh (a job), report.sh (the status)
idas/                  what the IDAS service is used for, and what not
tests/                 tests and two synthetic demonstrations
```
