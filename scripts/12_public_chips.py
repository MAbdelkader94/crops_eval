"""Step 12. The public fine-tuning dataset (HLS multi-temporal crop classification, CONUS, 2022).

Downloads the dataset from Hugging Face (about 11 GB) and unpacks it:
  <work>/public_chips/training_chips/<id>_merged.tif, <id>.mask.tif      3,083 chips
  <work>/public_chips/validation_chips/...                                 771 chips
  <work>/public_chips/training_data.txt, validation_data.txt, chips_df.csv

Needed by the runs of the regime conus22 (tier t1) only.

    python scripts/12_public_chips.py
    python scripts/12_public_chips.py --check        # count the files, no download
"""
import argparse
import shutil
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402

REPO = "ibm-nasa-geospatial/multi-temporal-crop-classification"
SMALL = ("training_data.txt", "validation_data.txt", "chips_df.csv")


def check(root):
    ok = True
    for split in ("training", "validation"):
        lst = root / f"{split}_data.txt"
        folder = root / f"{split}_chips"
        ids = [s.strip() for s in open(lst, encoding="utf-8") if s.strip()] if lst.exists() else []
        have = sum((folder / f"{i}_merged.tif").exists() and (folder / f"{i}.mask.tif").exists() for i in ids)
        print(f"   {split}: {have} of {len(ids)} chips of the list are on disk")
        ok &= bool(ids) and have == len(ids)
    return ok


def unpack(archive, root, split):
    """Unpack an archive into its own folder and move the chips to <root>/<split>_chips."""
    tmp = root / f"_unpack_{split}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        tar.extractall(tmp, filter="data")            # refuses links and paths that leave the folder
    # an archive made on a Mac can hold a small hidden file ._name next to every file. They are no images
    files = [f for f in tmp.rglob("*.tif") if not f.name.startswith("._")]
    if not files:
        raise RuntimeError(f"no GeoTIFF in {archive}")
    target = root / f"{split}_chips"
    target.mkdir(exist_ok=True)
    for f in files:
        shutil.move(str(f), str(target / f.name))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"   {split}: {len(files)} files unpacked")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--keep-archives", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    root = cfg.path("public_chips", mkdir=True)
    root.mkdir(parents=True, exist_ok=True)
    if a.check:
        sys.exit(0 if check(root) else 1)
    from huggingface_hub import hf_hub_download
    for name in SMALL:
        if not (root / name).exists():
            hf_hub_download(repo_id=REPO, repo_type="dataset", filename=name, local_dir=str(root))
    if check(root):
        print("the dataset is complete")
        return
    for split in ("training", "validation"):
        archive = Path(hf_hub_download(repo_id=REPO, repo_type="dataset", filename=f"{split}_chips.tgz",
                                       local_dir=str(root)))
        unpack(archive, root, split)
        if not a.keep_archives:
            archive.unlink(missing_ok=True)
    if not check(root):
        sys.exit("the dataset is not complete, see the counts above")


if __name__ == "__main__":
    main()
