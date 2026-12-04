"""One training run.

A run can be stopped at any moment (end of a session, time budget) and started again with the same
command: it continues from the last finished epoch. Everything about a run is in its folder:

    <work>/runs/<run_id>/run.json       the run as defined by the experiment matrix, code version, device
    <work>/runs/<run_id>/status.json    state (running, stopped, done), epoch, best value
    <work>/runs/<run_id>/history.csv    loss and validation metrics by epoch
    <work>/runs/<run_id>/chips_train.parquet, chips_val.parquet   the chips that were used (Iowa regime)
    <work>/runs/<run_id>/best.pt        weights of the best epoch on the validation chips
    <work>/runs/<run_id>/last.pt        state needed to continue, deleted when the run is done
"""
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import chips, datasets, models, runs, splits
from .common import CORN, IGNORE, N_CLASSES, SOY, git_commit, read_json, write_json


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
def make_datasets(cfg, run):
    """(training dataset, validation dataset, class weights, description of the data)."""
    hp = run["hp"]
    if run["regime"] == "loyo":
        index = chips.load_index(cfg)
        tr, va = splits.select(index, run, cfg, splits.load_blocks(cfg))
        rd = runs.run_dir(cfg, run["run_id"])
        keep = ["chip", "row", "col", "year", "huc8", "huc10"]
        tr[keep].to_parquet(rd / "chips_train.parquet", index=False)
        va[keep].to_parquet(rd / "chips_val.parquet", index=False)
        ds_tr = datasets.GridChips(tr, cfg, run["dates"], augment=True, jitter=hp["jitter"], coords=run["coords"])
        ds_va = datasets.GridChips(va, cfg, run["dates"], coords=run["coords"])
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


def loader(ds, batch_size, workers, shuffle, device):
    bs = min(batch_size, max(2, len(ds) // 2)) if shuffle else batch_size
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, drop_last=shuffle,
                      pin_memory=(device.type == "cuda"), persistent_workers=workers > 0,
                      collate_fn=datasets.collate)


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
    out = scores(cm.cpu().numpy())
    out["val_loss"] = loss_sum / max(n, 1)
    return out


# ------------------------------------------------------------------ training
def train_run(cfg, run, max_hours=0, device=None, pretrained=True, log=print):
    """Train one run of the experiment matrix. Returns 'done' or 'stopped'."""
    if run["family"] in ("lgbm", "released"):
        raise ValueError("this run has no network to train")
    hp, rd = run["hp"], runs.run_dir(cfg, run["run_id"])
    rd.mkdir(parents=True, exist_ok=True)
    status = read_json(rd / "status.json", {})
    if status.get("state") == "done" and ((rd / "best.pt").exists() or status.get("weights") == "dropped"):
        log(f"{run['run_id']}: already done")
        return "done"
    t_start = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(hp["amp"]) and device.type == "cuda"
    seed = int(run["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds_tr, ds_va, weights, info = make_datasets(cfg, run)
    workers = int(hp["workers"])
    dl_tr = loader(ds_tr, int(hp["batch_size"]), workers, True, device)
    dl_va = loader(ds_va, int(hp["batch_size"]), workers, False, device)
    steps_epoch = max(1, len(dl_tr) // int(hp["accumulate"]))
    # short data sets get more passes, so that every run makes a minimum number of updates
    scale = max(1.0, float(hp.get("min_steps", 0)) / (int(hp["epochs"]) * steps_epoch))
    epochs = int(min(math.ceil(int(hp["epochs"]) * scale), 400))
    patience = int(math.ceil(int(hp["patience"]) * epochs / int(hp["epochs"])))
    total_steps = epochs * steps_epoch
    warm = int(hp["warmup_epochs"]) * steps_epoch

    model = models.build(run, len(run["dates"]), pretrained=pretrained).to(device)
    if run["mode"] == "frozen":
        model.freeze_encoder()
    enc = [p for p in model.encoder_parameters() if p.requires_grad]
    rest = [p for p in model.other_parameters() if p.requires_grad]
    groups = [dict(params=rest, lr=float(hp["lr"]))]
    if enc:
        groups.append(dict(params=enc, lr=float(hp["lr"]) * float(hp["encoder_lr_mult"])))
    opt = torch.optim.AdamW(groups, weight_decay=float(hp["weight_decay"]))

    def lr_factor(step):
        if step < warm:
            return (step + 1) / max(warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(total_steps - warm, 1))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    weight = torch.tensor(weights, dtype=torch.float32, device=device) if weights is not None else None

    epoch0, best, since_best, history = 0, -float("inf"), 0, []
    if (rd / "last.pt").exists():
        ck = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        epoch0, best, since_best, history = ck["epoch"], ck["best"], ck["since_best"], ck["history"]
        log(f"{run['run_id']}: continuing after epoch {epoch0}")
    write_json(rd / "run.json", dict({k: v for k, v in run.items()}, data=info, class_weights=weights, epochs_effective=epochs,
                                     patience_effective=patience, device=str(device), commit=git_commit(),
                                     n_parameters=sum(p.numel() for p in model.parameters()),
                                     n_trainable=sum(p.numel() for p in enc + rest)))
    write_json(rd / "status.json", dict(state="running", epoch=epoch0, best=best if math.isfinite(best) else None))
    log(f"{run['run_id']}: {info['n_train']} training and {info['n_val']} validation chips, {epochs} epochs of "
        f"{steps_epoch} steps, device {device}")
    metric = hp["select_metric"]

    for epoch in range(epoch0, epochs):
        model.train()
        t_ep, loss_sum, n_seen = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(dl_tr):
            y = batch["y"].to(device, non_blocking=True)
            if not (y != IGNORE).any():
                continue
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = forward(model, batch, device)
                loss = F.cross_entropy(logits.float(), y, weight=weight, ignore_index=IGNORE)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at epoch {epoch + 1}, step {i}. Lower the learning rate.")
            scaler.scale(loss / int(hp["accumulate"])).backward()
            if (i + 1) % int(hp["accumulate"]) == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(enc + rest, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            loss_sum += float(loss.detach()) * y.shape[0]
            n_seen += y.shape[0]
        val = validate(model, dl_va, device, amp, weight)
        dt = time.time() - t_ep
        row = dict(epoch=epoch + 1, train_loss=loss_sum / max(n_seen, 1), **val, lr=opt.param_groups[0]["lr"],
                   seconds=round(dt, 1), chips_per_second=round(n_seen / max(dt, 1e-6), 1))
        history.append(row)
        pd.DataFrame(history).to_csv(rd / "history.csv", index=False)
        value = row[metric]
        improved = math.isfinite(value) and value > best
        if improved:
            best, since_best = value, 0
            torch.save(dict(model=model.state_dict(), epoch=epoch + 1, metric=metric, value=value, run_id=run["run_id"]),
                       rd / "best.pt")
        else:
            since_best += 1
        log(f"{run['run_id']}: epoch {epoch + 1}/{epochs} loss {row['train_loss']:.4f} val {metric} {value:.4f}"
            f"{' *' if improved else ''} | {row['chips_per_second']} chips/s, {dt / 60:.1f} min")
        stop_early = since_best >= patience
        last_epoch = epoch + 1 == epochs
        out_of_time = max_hours and (time.time() - t_start) / 3600 > max_hours
        if not (stop_early or last_epoch):
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), epoch=epoch + 1, best=best, since_best=since_best,
                            history=history), rd / "last.pt")
            write_json(rd / "status.json", dict(state="stopped" if out_of_time else "running", epoch=epoch + 1, best=best))
            if out_of_time:
                log(f"{run['run_id']}: time budget reached, run again to continue")
                return "stopped"
            continue
        break
    if not (rd / "best.pt").exists():
        raise RuntimeError("no epoch gave a finite validation value, no checkpoint was written")
    write_json(rd / "status.json", dict(state="done", epoch=len(history), best=best,
                                        hours=round(sum(h["seconds"] for h in history) / 3600, 2)))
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
