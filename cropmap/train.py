"""One training run.

A run can be stopped at any moment (end of a session, time budget, a job that is interrupted) and
started again with the same command: it continues from the last saved epoch. Everything about a run is
in its folder:

    <work>/runs/<run_id>/run.json       the run as defined by the experiment matrix, and one entry for every
                                        start: code version, packages, computer, GPU
    <work>/runs/<run_id>/status.json    state (running, stopped, failed, done), epoch, best value
    <work>/runs/<run_id>/history.csv    by epoch: loss, validation metrics, and how well the GPU was used
    <work>/runs/<run_id>/chips_train.parquet, chips_val.parquet   the chips that were used (Iowa regime)
    <work>/runs/<run_id>/best.pt        weights of the best epoch on the validation chips
    <work>/runs/<run_id>/last.pt        state needed to continue, deleted when the run is done

How to read the three numbers at the end of an epoch line of the log:

    chips/s      training speed, validation not counted
    data wait    share of the training time in which the GPU waited for chips. High = the data loading is
                 the limit, not the GPU
    GPU x of y   largest memory the run held on the GPU, of the memory of the card. Low = room for a
                 larger batch
"""
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from . import chips, datasets, models, runs, splits
from .common import CORN, IGNORE, N_CLASSES, SOY, provenance, read_json, write_json

COLLAPSE_SHARE = 0.9        # a model that gives one class to more than this share of the validation pixels


# ------------------------------------------------------------------ metrics
def confusion(pred, ref, n=N_CLASSES):
    """Confusion matrix of two integer tensors, rows = prediction, columns = reference, ignoring ref < 0."""
    ok = ref >= 0
    idx = pred[ok].to(torch.int64) * n + ref[ok].to(torch.int64)
    return torch.bincount(idx, minlength=n * n).reshape(n, n)


def confusion_np(pred, ref, n=N_CLASSES):
    """The same for two integer numpy arrays with classes 0..n-1."""
    return np.bincount(np.asarray(pred, dtype=np.int64) * n + np.asarray(ref, dtype=np.int64),
                       minlength=n * n).reshape(n, n)


def scores(cm):
    """Overall agreement, mean IoU over the classes present in the reference, F1 of corn and soybean."""
    cm = np.asarray(cm, dtype=float)
    diag, row, col = np.diag(cm), cm.sum(1), cm.sum(0)
    present = col > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = diag / (row + col - diag)
        f1 = 2 * diag / (row + col)
    out = dict(oa=float(diag.sum() / max(cm.sum(), 1.0)), miou=float(np.nanmean(iou[present])) if present.any() else float("nan"),
               f1_corn=float(f1[CORN - 1]), f1_soy=float(f1[SOY - 1]))
    out["f1_cornsoy"] = float(np.nanmean([out["f1_corn"], out["f1_soy"]]))
    return out


# ------------------------------------------------------------------ data
def keep_chip_list(path, table, resuming):
    """Write the chips of a run. A run that continues must have the chips it started with."""
    keep = ["chip", "row", "col", "year", "huc8", "huc10"]
    if resuming and path.exists():
        old = pd.read_parquet(path)
        if list(old["chip"]) != list(table["chip"]) or list(old["year"]) != list(table["year"]):
            raise RuntimeError(f"the chips of this run changed since it started ({path.name}: {len(old)} chips then, "
                               f"{len(table)} now). The chip index was built again in between. To train this run "
                               f"from zero with the new chips, delete the folder {path.parent}")
    table[keep].to_parquet(path, index=False)


def make_datasets(cfg, run):
    """(training dataset, validation dataset, class weights, description of the data)."""
    hp = run["hp"]
    if run["regime"] == "loyo":
        s = splits.split(chips.load_index(cfg), run, cfg, splits.load_blocks(cfg))
        tr, va = s["train"], s["val"]
        rd = runs.run_dir(cfg, run["run_id"])
        resuming = (rd / "last.pt").exists()
        keep_chip_list(rd / "chips_train.parquet", tr, resuming)
        keep_chip_list(rd / "chips_val.parquet", va, resuming)
        # labels that must not be seen: the held-out subbasins, and for training also the validation watersheds
        ds_tr = datasets.GridChips(tr, cfg, run["dates"], augment=True, jitter=hp["jitter"], coords=run["coords"],
                                   no_label=splits.no_label_units(cfg, s["held_huc8"], s["val_huc10"]))
        ds_va = datasets.GridChips(va, cfg, run["dates"], coords=run["coords"],
                                   no_label=splits.no_label_units(cfg, s["held_huc8"]))
        weights = splits.class_weights(tr, hp["class_weights"])
        info = dict(n_train=len(tr), n_val=len(va), train_years=run["train_years"], held_out_block=run["test_block"])
    elif run["regime"] == "conus22":
        root = cfg.path("public_chips")
        full = datasets.FolderChips(root, "training", run["dates"], coords=run["coords"])
        limit = int(math.ceil(len(full) * float(run["budget"]))) if float(run["budget"]) < 1 else None
        ds_tr = datasets.FolderChips(root, "training", run["dates"], augment=True, coords=run["coords"], limit=limit,
                                     seed=run["seed"])
        ds_va = datasets.FolderChips(root, "validation", run["dates"], coords=run["coords"])
        counts = ds_tr.class_counts()
        table = pd.DataFrame({f"n{k + 1}": [int(counts[k])] for k in range(N_CLASSES)})
        weights = splits.class_weights(table, hp["class_weights"])
        info = dict(n_train=len(ds_tr), n_val=len(ds_va), source="public chips of 2022")
    else:
        raise ValueError(f"regime {run['regime']} has no training")
    return ds_tr, ds_va, weights, info


def loader(ds, batch_size, workers, shuffle, device, repeat=1):
    """Batches of a dataset. shuffle=True is the training loader, repeat its number of passes per epoch."""
    bs = min(batch_size, max(2, len(ds) // 2)) if shuffle else batch_size
    data = ConcatDataset([ds] * repeat) if repeat > 1 else ds
    # the training workers are started again in every epoch: their random numbers (shift, rotation, flip) then
    # depend on the epoch only, so a run that was interrupted sees the same data as one that was not
    return DataLoader(data, batch_size=bs, shuffle=shuffle, num_workers=workers, drop_last=shuffle,
                      pin_memory=(device.type == "cuda"), persistent_workers=workers > 0 and not shuffle,
                      collate_fn=datasets.collate)


def passes_per_epoch(hp, batches):
    """How often a small training set is repeated inside one epoch.

    Every run makes at least min_steps updates. A small set (label budget of 1 %) would need hundreds of
    very short epochs for that, each with a validation and a checkpoint. It is repeated inside the epoch
    instead, so the number of epochs and the patience are the same for every run.
    """
    steps = max(1, batches // int(hp["accumulate"]))
    return max(1, math.ceil(float(hp.get("min_steps", 0)) / (int(hp["epochs"]) * steps)))


def forward(model, batch, device):
    x = batch["x"].to(device, non_blocking=True)
    kw = {}
    if "tc" in batch:
        kw = dict(temporal_coords=batch["tc"].to(device), location_coords=batch["lc"].to(device))
    return model(x, **kw)


@torch.no_grad()
def validate(model, dl, device, amp, weight):
    model.eval()
    cm = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.int64, device=device)
    loss_sum, n = 0.0, 0
    for batch in dl:
        y = batch["y"].to(device, non_blocking=True)
        if not (y != IGNORE).any():
            continue
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = forward(model, batch, device)
            loss = F.cross_entropy(logits.float(), y, weight=weight, ignore_index=IGNORE)
        loss_sum += float(loss) * y.shape[0]
        n += y.shape[0]
        cm += confusion(logits.argmax(1), y)
    cm = cm.cpu().numpy()
    out = scores(cm)
    out["val_loss"] = loss_sum / max(n, 1)
    out["top_share"] = float(cm.sum(1).max() / max(cm.sum(), 1))     # share of the most predicted class
    return out


# ------------------------------------------------------------------ checkpoints
def save_atomic(obj, path):
    """Write a checkpoint through a temporary file: a job that is killed while writing leaves the old file whole."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_last(rd, log, run_id):
    """State of an interrupted run, or None when there is none or the file cannot be read."""
    f = rd / "last.pt"
    if not f.exists():
        return None
    try:
        return torch.load(f, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001  a file cut by an interruption, whatever the error it gives
        f.replace(rd / "last.pt.damaged")
        log(f"{run_id}: last.pt cannot be read ({type(e).__name__}), it is set aside and the run starts from zero")
        return None


# ------------------------------------------------------------------ one epoch
def train_epoch(model, dl, opt, sched, scaler, params, hp, device, amp, weight, epoch):
    """One pass over the training loader. Returns loss, chips seen, seconds waiting for data, seconds computing."""
    model.train()
    accumulate = int(hp["accumulate"])
    loss_sum, n_seen, t_data, t_step = 0.0, 0, 0.0, 0.0
    opt.zero_grad(set_to_none=True)
    mark = time.perf_counter()
    for i, batch in enumerate(dl):
        t_in = time.perf_counter()
        t_data += t_in - mark                          # time the loader needed to hand over this batch
        y = batch["y"].to(device, non_blocking=True)
        if (y != IGNORE).any():
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = forward(model, batch, device)
                loss = F.cross_entropy(logits.float(), y, weight=weight, ignore_index=IGNORE)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at epoch {epoch + 1}, step {i}. Lower the learning rate.")
            scaler.scale(loss / accumulate).backward()
            if (i + 1) % accumulate == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            loss_sum += float(loss.detach()) * y.shape[0]      # reading the value also waits for the GPU
            n_seen += y.shape[0]
        mark = time.perf_counter()
        t_step += mark - t_in
    return loss_sum / max(n_seen, 1), n_seen, t_data, t_step


# ------------------------------------------------------------------ training
def train_run(cfg, run, max_hours=0, device=None, pretrained=True, log=print):
    """Train one run of the experiment matrix. Returns 'done' or 'stopped'."""
    if run["family"] in ("lgbm", "released"):
        raise ValueError("this run has no network to train")
    hp, rd, rid = run["hp"], runs.run_dir(cfg, run["run_id"]), run["run_id"]
    rd.mkdir(parents=True, exist_ok=True)
    status = read_json(rd / "status.json", {}) or {}
    if status.get("state") == "done" and ((rd / "best.pt").exists() or status.get("weights") == "dropped"):
        log(f"{rid}: already done")
        return "done"
    t_start = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    on_gpu = device.type == "cuda"
    amp = bool(hp["amp"]) and on_gpu
    if on_gpu:
        torch.backends.cudnn.benchmark = True          # the input size never changes: let cuDNN pick its fastest way
    seed = int(run["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- data and schedule
    ds_tr, ds_va, weights, info = make_datasets(cfg, run)
    workers, batch = int(hp["workers"]), int(hp["batch_size"])
    dl_tr = loader(ds_tr, batch, workers, True, device)
    passes = passes_per_epoch(hp, len(dl_tr))
    if passes > 1:
        dl_tr = loader(ds_tr, batch, workers, True, device, repeat=passes)
    dl_va = loader(ds_va, batch, workers, False, device)
    epochs, patience = int(hp["epochs"]), int(hp["patience"])
    steps_epoch = max(1, len(dl_tr) // int(hp["accumulate"]))
    total_steps = epochs * steps_epoch
    warm = int(hp["warmup_epochs"]) * steps_epoch

    # ---- network and optimizer
    model = models.build(run, len(run["dates"]), pretrained=pretrained).to(device)
    if run["mode"] == "frozen":
        model.freeze_encoder()
    enc = [p for p in model.encoder_parameters() if p.requires_grad]
    rest = [p for p in model.other_parameters() if p.requires_grad]
    groups = [dict(params=rest, lr=float(hp["lr"]))]
    if enc:
        groups.append(dict(params=enc, lr=float(hp["lr"]) * float(hp["encoder_lr_mult"])))
    opt = torch.optim.AdamW(groups, weight_decay=float(hp["weight_decay"]))

    def lr_factor(step):                                # linear warm-up, then half a cosine down to zero
        if step < warm:
            return (step + 1) / max(warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(total_steps - warm, 1))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    weight = torch.tensor(weights, dtype=torch.float32, device=device) if weights is not None else None

    # ---- continue an interrupted run
    epoch0, best, since_best, history = 0, -float("inf"), 0, []
    ck = load_last(rd, log, rid)
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        epoch0, best, since_best, history = ck["epoch"], ck["best"], ck["since_best"], ck["history"]
        # best.pt can be newer than last.pt, which is not written in every epoch: its value is in status.json
        if (rd / "best.pt").exists() and (status.get("best") or -float("inf")) > best:
            best = status["best"]
        log(f"{rid}: continuing after epoch {epoch0}")

    # ---- record of this start
    start = provenance()
    start.update(device=str(device), from_epoch=epoch0)
    gpu_total = 0.0
    if on_gpu:
        gpu_total = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
        start.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda)
    earlier = (read_json(rd / "run.json", {}) or {}).get("starts", [])
    write_json(rd / "run.json", dict(run, data=info, class_weights=weights, passes_per_epoch=passes,
                                     steps_per_epoch=steps_epoch, device=str(device), commit=start["commit"],
                                     n_parameters=sum(p.numel() for p in model.parameters()),
                                     n_trainable=sum(p.numel() for p in enc + rest), starts=earlier + [start]))
    write_json(rd / "status.json", dict(state="running", epoch=epoch0, best=best if math.isfinite(best) else None))
    log(f"{rid}: {info['n_train']} training and {info['n_val']} validation chips, {epochs} epochs of "
        f"{steps_epoch} steps" + (f" ({passes} passes over the chips per epoch)" if passes > 1 else "")
        + f", device {start.get('gpu', device)}, code {start['commit']}")
    metric = hp["select_metric"]
    save_every = 60 * float(hp.get("checkpoint_minutes", 15))
    t_saved, saved_epoch = time.time(), epoch0

    for epoch in range(epoch0, epochs):
        torch.manual_seed(seed * 100003 + epoch)        # the data of an epoch depend on the seed and the epoch only
        np.random.seed((seed * 100003 + epoch) % 2 ** 32)
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(device)
        t_ep = time.time()
        train_loss, n_seen, t_data, t_step = train_epoch(model, dl_tr, opt, sched, scaler, enc + rest, hp, device,
                                                         amp, weight, epoch)
        t_val = time.time()
        val = validate(model, dl_va, device, amp, weight)
        dt = time.time() - t_ep
        busy = max(t_data + t_step, 1e-6)
        row = dict(epoch=epoch + 1, train_loss=train_loss, **val, lr=opt.param_groups[0]["lr"], seconds=round(dt, 1),
                   chips_per_second=round(n_seen / busy, 1), data_wait=round(t_data / busy, 3),
                   gpu_mem_gb=round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if on_gpu else 0.0,
                   val_seconds=round(time.time() - t_val, 1), save_seconds=0.0)
        history.append(row)
        value = row[metric]
        improved = math.isfinite(value) and value > best
        if improved:
            best, since_best = value, 0
        else:
            since_best += 1
        finished = since_best >= patience or epoch + 1 == epochs
        out_of_time = bool(max_hours) and (time.time() - t_start) / 3600 > max_hours

        # ---- checkpoints. The weights of the large encoders take several GB, so the state needed to continue
        # is written every checkpoint_minutes and when the time budget ends, not in every epoch
        t_save = time.time()
        if improved:
            save_atomic(dict(model=model.state_dict(), epoch=epoch + 1, metric=metric, value=value, run_id=rid),
                        rd / "best.pt")
        saved_last = not finished and (out_of_time or time.time() - t_saved >= save_every)
        if saved_last:
            save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                             scaler=scaler.state_dict(), epoch=epoch + 1, best=best, since_best=since_best,
                             history=history), rd / "last.pt")
            t_saved, saved_epoch = time.time(), epoch + 1
        row["save_seconds"] = round(time.time() - t_save, 1)
        pd.DataFrame(history).to_csv(rd / "history.csv", index=False)

        gpu = f"GPU {row['gpu_mem_gb']:.1f} of {gpu_total:.1f} GB" if on_gpu else "no GPU"
        log(f"{rid}: epoch {epoch + 1}/{epochs} loss {train_loss:.4f} val {metric} {value:.4f}{' *' if improved else ''}"
            f" | {row['chips_per_second']} chips/s, data wait {100 * row['data_wait']:.0f}%, {gpu}, {dt / 60:.1f} min"
            + (f", save {row['save_seconds']:.0f} s" if row["save_seconds"] >= 1 else ""))
        if finished:
            break
        # epoch: the last one that is finished. saved_epoch: the one a restart continues from
        write_json(rd / "status.json", dict(state="stopped" if out_of_time else "running", epoch=epoch + 1, best=best,
                                            saved_epoch=saved_epoch))
        if out_of_time:
            log(f"{rid}: time budget reached, run again to continue")
            return "stopped"

    if not (rd / "best.pt").exists():
        raise RuntimeError("no epoch gave a finite validation value, no checkpoint was written")
    done = dict(state="done", epoch=len(history), best=best,
                hours=round(sum(h["seconds"] + h.get("save_seconds", 0) for h in history) / 3600, 2))
    chosen = max(history, key=lambda h: h[metric] if math.isfinite(h[metric]) else -float("inf"))
    if chosen.get("top_share", 0) > COLLAPSE_SHARE:
        done["warning"] = (f"the chosen epoch gives one class to {100 * chosen['top_share']:.0f}% of the validation "
                           f"pixels: the model has probably collapsed")
        log(f"{rid}: WARNING {done['warning']}")
    write_json(rd / "status.json", done)
    (rd / "last.pt").unlink(missing_ok=True)
    return "done"


def load_trained(cfg, run, device):
    """Network of a finished run with the weights of its best epoch."""
    rd = runs.run_dir(cfg, run["run_id"])
    if not (rd / "best.pt").exists():
        if read_json(rd / "status.json", {}).get("weights") == "dropped":
            raise FileNotFoundError(f"the weights of {run['run_id']} were deleted after mapping (--drop-weights). "
                                    f"Delete the folder {rd} and train the run again to map with it.")
        raise FileNotFoundError(f"{rd / 'best.pt'} not found. Train the run first.")
    model = models.build(run, len(run["dates"]), pretrained=False)
    ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()
