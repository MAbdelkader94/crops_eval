# Experiment design

Paper 1 of the project: crop maps from geospatial foundation models in the watersheds that drain Iowa
(57 HUC8 subbasins, 220,964 km², 2018 to 2025), evaluated against the Cropland Data Layer (CDL) from
single pixels to subbasins.

## 1. What exists and what is missing

The manuscript evaluates one model: the released Prithvi-EO-1.0-100M crop classifier, fine-tuned by its
authors on 3,854 chips of the conterminous United States with CDL labels of 2022, applied here to
eight years without any further training.

Three things were checked before the design:

- **There is no released crop classifier for Prithvi-EO-2.0.** The public repository holds the
  2.0 encoders (tiny, 100M, 300M, 600M, with and without temporal and location embeddings) and
  fine-tuned models for floods and burn scars only. "Version 1 against version 2" therefore cannot be
  a comparison of two downloads. Version 2 has to be fine-tuned, and then version 1 has to be
  fine-tuned in the same way, otherwise the comparison mixes the encoder with the recipe.
- **The closest studies leave the same two gaps.** Shang et al. (arXiv:2606.29664) test Prithvi,
  SpectralGPT and SatMAE under a spatial shift in one year (2024), with a different head for each
  model and without a baseline that is not a foundation model. Kolluru et al. (arXiv:2610.08810)
  apply a crop model built on Prithvi-EO-2.0-600M to 37 scenes with a frozen encoder. Neither tests
  years that the model has not seen, and neither reports at the scale of watersheds.
- **Labels are not scarce here.** CDL covers every year, so "foundation models need fewer labels" is
  not the practical question in Iowa. The practical question is the season for which CDL does not
  exist yet: it is released early in the following year, and a map of the current season has to come
  from a model trained on other years.

**The gap that this experiment fills:** transfer to an unseen year, and to unseen subbasins, of
foundation models and of baselines without pretraining, all trained with one recipe and scored on the
same pixels, at the scales at which a watershed model uses the map.

## 2. Research questions

RQ1 and RQ2 are those of the manuscript (how well does the released model agree with CDL, and how does
the agreement change with scale, year and place). The experiment adds:

- **RQ3. Does the encoder matter?** With the same data, decoder and recipe, do Prithvi-EO-2.0 and
  TerraMind give better maps than Prithvi-EO-1.0, and does any of them give better maps than a U-Net
  trained from scratch and a classifier of single pixels?
- **RQ4. What does regional training with several years buy?** How much of the loss in unseen years
  and in unseen subbasins disappears when the model is trained on Iowa chips of other years?
- **RQ5. When does pretraining pay?** With few labels, with a frozen encoder, and early in the season.

A result in which the U-Net or the pixel classifier is as good as the foundation models is a finding,
not a failure. The comparison is designed so that this result can be stated with a margin (Section 7).

## 3. Models

| Name in `experiments.yaml` | Model | Pretraining | Role |
|---|---|---|---|
| `released_v1` | Prithvi-EO-1.0-100M crop classifier | HLS, United States; fine-tuned by its authors | reference, used as released |
| `prithvi_v1_100` | Prithvi-EO-1.0-100M encoder | HLS, United States | version 1, our recipe |
| `prithvi_v2_300` | Prithvi-EO-2.0-300M-TL encoder | HLS, global | version 2 |
| `terramind_base` | TerraMind-1.0-base encoder | Sentinel-1/2 and other modalities, global | a foundation model of another family |
| `unet` | U-Net with ResNet-34 encoder | none | deep learning without pretraining |
| `lgbm` | LightGBM on single pixels | none | no spatial context, no pretraining |
| `prithvi_v2_600` (optional) | Prithvi-EO-2.0-600M-TL encoder | HLS, global | size of the encoder |

All encoders get the same decoder (U-Net style, channels 512, 256, 128, 64) through TerraTorch, the
same six HLS bands, the same normalization and the same three dates. TerraMind has no time axis: its
encoder sees one date at a time and the features of the dates are concatenated. Its input is rescaled
from our normalization to the statistics of its own pretraining.

**Resolution of the output.** The decoder of TerraTorch ends at a quarter of the input size (56 by 56
values for a chip of 224 pixels) and the result is stretched to 224. The U-Net and the released model
give one value per pixel. Left like that, the foundation models would decide for blocks of 4 by 4
pixels (120 m), which costs accuracy at field borders and roads for a reason that has nothing to do
with the encoder. Two small learned upsampling steps (33,000 parameters) are therefore put in front of
the classification layer, so that every network decides pixel by pixel. This is the setting
`full_resolution: true` of `experiments.yaml`. With `false` the networks are built as TerraTorch
builds them. The setting is stored with every run.

## 4. Training regimes

| Tier | Regime | Training data | What it isolates |
|---|---|---|---|
| `t0` | released | none (released weights) | the starting point of the manuscript |
| `t1` | `conus22` | the public 3,083 training chips of 2022, all models, one recipe | the encoder, with the data of the released model |
| `t2` | `loyo` | Iowa chips of seven years, the eighth year left out, eight folds | regional training, tested on a year and on places that were not seen |

`t0` against `t1` (Prithvi-EO-1.0) shows what our recipe changes for the same encoder and data.
`t1` across models answers RQ3 with national data, `t2` across models answers it with regional data.
`t1` against `t2` for one model answers RQ4.

## 5. Splits

**Years.** Leave one year out: the map of year Y of a `t2` product comes from the run that never saw
Y. A product is therefore a set of eight maps of unseen years, made by eight runs.

**Places.** The 57 subbasins are divided into four blocks of similar area (53,000 to 57,000 km²),
in the order of their hydrologic unit codes, so that a block is a group of neighbouring basins
(`data/spatial_blocks.csv`). In every fold one block is also left out of training:

| Fold (test year) | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| Block left out | A | B | C | D | C | A | B | D |

Each test year then has subbasins that were used for training in other years (region `in`: unseen
year) and subbasins that were never used (region `out`: unseen year and unseen place). The difference
between the two is the cost of the place, at equal year.

**Validation.** Checkpoints are selected on chips of whole HUC10 watersheds (10% of them) inside the
training region and training years. The test year and the test block play no role in any choice.

**Borders.** A chip belongs to the subbasin that covers most of it, so a chip at a border also covers
pixels of the neighbour, and the random shift of the training window reaches up to 112 pixels
further. About 2% of the area of a held-out block lies inside training chips, about 10% within reach
of the shift. The labels of these pixels are not used: a training chip has no label on the pixels of
the held-out block and of the validation watersheds, and a validation chip has no label on the pixels
of the held-out block. The same holds for the pixels that LightGBM draws from the chips.

**Chips.** The domain is cut into a fixed lattice of 224 pixel chips. A chip can be used when at least
90% of it has reflectance at the three dates and at least half of it lies inside the domain. Each
fold draws 1,500 chips per training year (10,500 chips), about three times the public dataset. The
draw depends on the fold and on the seed only, never on the model, so all models of a fold train on
the same chips. Smaller label budgets are subsets of larger ones.

## 6. Extra experiments

They run on four folds only (2019 delayed planting, 2020 derecho, 2023 ordinary year, 2025 most recent
year), one fold per spatial block.

| Tier | Change | Models | Question |
|---|---|---|---|
| `x_frozen` | encoder frozen, decoder trained | three foundation models | how much is in the pretrained features |
| `x_dates` | May only; May and July | Prithvi-EO-2.0, U-Net, LightGBM | how early in the season is the map usable |
| `x_budget` | 1% and 10% of the chips, three seeds | both Prithvi, U-Net, LightGBM | do pretrained encoders need fewer labels |
| `x_seeds` | two more seeds of the main runs | four networks | size of the run-to-run noise |
| `o_big` (optional) | 600M encoder, frozen and trained | Prithvi-EO-2.0-600M | does a larger encoder help |
| `o_coords` (optional) | acquisition dates and location given to the encoder | Prithvi-EO-2.0 | do the dates help when the phenology shifts |
| `o_forward` (optional) | trained on earlier years only, for 2023 to 2025 | Prithvi-EO-2.0, U-Net | the operational case |

## 7. One protocol

**Input.** One HLS S30 scene per tile in each of three windows (May, July, 25 August to 25 September),
selected as in Section 3.1 of the manuscript, stacked for the whole domain on the grid of the
benchmark (EPSG:5070, 30 m). The day of year and the Fmask flags behind every pixel are stored, so
that the dates and the cloud contamination can be used as explanatory variables (step 8).

**Training.** AdamW, learning rate 1e-3 for the decoder and for the U-Net from scratch, 1e-4 for a pretrained
encoder, gradients limited to a norm of 1, warm-up of two epochs then cosine decay, at most 40 epochs, stopped after 8
epochs without improvement of the mean F1 score of corn and soybean on the validation chips. The epoch with
the best value is kept. The learning rate comes from a check before the main runs (tier `lr`, below). Cross entropy with class weights
from median frequency balancing, limited to the range 0.25 to 4. Flips, rotations by 90 degrees and,
for the Iowa chips, a random shift of the window. Mixed precision. Every run makes at least 1,500
updates, so that a small training set is not also a short training: the chips of a run with few
chips (label budgets) are repeated inside each epoch, with new flips, rotations and shifts each
time. The number of epochs, the patience and the number of validations are then the same for every
run.

**Learning rate check** (tier `lr`). Every network is trained with the decoder at 1e-4, 3e-4, 1e-3 and 3e-3 (a
pretrained encoder gets a tenth of it) on the fold of 2023, with the recipe above. For each network the value
with the best F1 score of corn and soybean on the validation chips is used in all later runs. Three
values were tried first. The best was 1e-3, the end of the range, for all four networks, so 3e-3 was
added. With 3e-3 the three foundation models broke off with a loss that is not finite (epochs 7 to 9), and
the U-Net stopped after 12 epochs with a lower value. So 1e-3 is used for every network. The 600M encoder
of the optional tier was not checked and gets the same value. No map of 2023 is made, so the test year and the
held-out block of this fold play no role in the choice. One limit: the validation chips come from the other
years, which are test years of other folds.

**Maps.** A 224 pixel window moves with a step of 112 pixels, the class probabilities are averaged
where windows overlap. The windows sit on one lattice for the whole domain. A pixel gets a class only
where all three dates have reflectance, also for models that use fewer dates, so all products of a
year cover the same pixels.

**Evaluation.** Every product goes through steps 3 to 9 of the manuscript unchanged: confusion
matrices by HUC12 unit and county, metrics by legend, fractions across scales, interannual change and
rotations, county acreage, drivers, figures.

**Comparison of two products** (step 31). Difference of the F1 score of corn and of soybean, of the
overall agreement, of the mean IoU, and of the RMSE of the row crop fraction of the HUC12 units, with
an interval from a paired block bootstrap: HUC10 watersheds are drawn with replacement, the same draw
for both products. Two statements are made for each difference: whether its 90% interval excludes
zero, and whether it lies inside a margin of 3 points. The second one allows the statement "the two
models are equivalent", which a test of difference alone cannot give. The margin is set in
`config.yaml` before the results are seen and should not be tuned afterwards.

The released model and the `t1` models have seen a part of the benchmark of 2022 (163 training chips
fall inside the domain). The conclusions therefore use the row `unseen`: the years that are not the
fine-tuning year of either product.

## 8. Size of the experiment

| Tier | Training runs | Products | Maps |
|---|---|---|---|
| `t0` | 0 | 1 | 8 |
| `t1` | 5 | 5 | 40 |
| `t2` | 40 | 5 | 40 |
| `x_frozen` | 12 | 3 | 12 |
| `x_dates` | 24 | 6 | 24 |
| `x_budget` | 96 | 24 | 96 |
| `x_seeds` | 32 | 8 | 32 |
| Total | 209 (168 networks, 41 LightGBM) | 52 | 252 |

The pilot tier adds five short runs (every model once), the learning rate check 16 runs without maps. The
optional tiers add 12 runs.

Compute, as an order of magnitude before the pilot: 250 to 300 GPU hours for all tiers on one modern
GPU with at least 24 GB of memory, of which `t2` and `x_seeds` take about two thirds. The pilot tier
prints for each model the chips per second, the share of the time in which the GPU waited for data
and the GPU memory that was used, which turns this guess into a number. LightGBM runs on the
CPU: training takes minutes, mapping about 9 s per million pixels for 200 boosting rounds on 32 cores
(measured), which is 40 minutes to 1 hour per map of the domain.

`t0`, `t1` and `t2` alone (45 runs, 88 maps) answer RQ3 and RQ4 and are a complete paper. The extra
tiers can be added or dropped without touching them.

## 9. Limits to state in the paper

- **The benchmark is also the label.** The regional models are trained on CDL and scored against CDL.
  A model can learn the errors of CDL and be rewarded for them. The checks that do not depend on CDL
  are the county acreage (step 7) and the reference subsets with high CDL confidence and field
  interiors (R2, R3). The comparison between models is less affected than the absolute values,
  because all models share the labels.
- **CDL of the training years is itself a model output** made with data of those years. The
  leave-one-year-out design does not remove what CDL has in common across years.
- **The released model has an input quirk.** Its pipeline reshapes the 18 channels (date after date)
  directly into six bands by three dates, which mixes bands and dates. The checkpoint was trained that
  way, so `t0` reproduces it. Our fine-tuned models use the correct order. A difference between `t0`
  and `t1` for Prithvi-EO-1.0 therefore includes this, the decoder and the recipe.
- **TerraMind was pretrained on Sentinel-2 L2A, not on HLS.** The rescaling of the input is a choice.
  A weak TerraMind result should not be read as a statement on the model without this caveat.
- **One sensor.** Only the Sentinel-2 part of HLS (S30) is used, as in the fine-tuning dataset.
- **A run that was stopped and continued** is not bit-identical to an uninterrupted run. The order of
  the chips and their flips, rotations and shifts depend on the seed and on the epoch only, so they
  are the same. What differs: the state to continue is written every 15 minutes, so up to 15 minutes
  of training are done twice, and the mixed precision of the GPU is not exactly repeatable. The
  chips, the validation set and the selection rule are identical. Every start of a run is recorded in
  its `run.json` with the version of the code, the packages and the GPU.

## 10. Decisions that are open

1. Which tiers to run. Recommended: `t0`, `t1`, `t2` first, then `x_dates` and `x_frozen`, then
   `x_seeds`, and `x_budget` last (it is the largest and answers the question that matters least here).
2. Settled on 2026-12-15 (D7 in [results_log.md](results_log.md)): mean F1 of corn and soybean, not mean IoU.
   The paper is about corn and soybean, and the mean IoU gives the same weight to a rare class as to
   corn.
3. Equivalence margin: 3 points (default).
4. Whether the TerraMind result goes in the main text or in the supplement.
5. Settled on 2026-12-15 (D8): the default. The output resolution of the foundation models (Section 3): two learned upsampling steps so that
   they decide pixel by pixel (default), or the decoder as TerraTorch builds it. The default departs
   from the published recipes of Prithvi and TerraMind, in favour of a comparison in which the output
   resolution is equal.
6. The input of a frozen Prithvi encoder (`x_frozen`, `o_big`). TerraMind gets its input in the
   statistics of its own pretraining. Prithvi gets the normalization of this study, which differs
   from the one it was pretrained with by a factor of 2 to 8 depending on the band. A fine-tuned
   encoder adapts to that, a frozen one cannot, so the frozen comparison would favour TerraMind.
   Decide before `x_frozen`: rescale the input of Prithvi as well, or state it as a limit.
7. Settled on 2026-12-17 (D9 to D11): checked with the tier `lr`, 1e-3 for every network. Learning rates. One recipe is used for all encoders (Section 7). The published recipes differ:
   1.5e-5 for the crop model of Prithvi-EO-1.0, 3e-4 in the multi-crop example of Prithvi-EO-2.0,
   2e-5 in an example of TerraMind. A reviewer can ask whether a model lost because of the recipe. A
   small check on one fold (four learning rates per network) answers that.
8. For the text of the paper: the spread between seeds (`x_seeds`) next to the bootstrap verdicts, the
   number of parameters of every network (stored in `run.json`), and the GPU hours (stored in
   `status.json`).
9. Whether the weights of the extra runs are kept. The experiment runs on the Argon cluster with the data
   on a storage share (see `argon/README.md`). The guide deletes the weights of the extra tiers after
   mapping (`--drop-weights`) and keeps those of `t1` and `t2`.
