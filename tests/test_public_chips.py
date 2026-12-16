"""Step 12: unpacking of the public chips."""
import importlib.util
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step12():
    spec = importlib.util.spec_from_file_location("step12", ROOT / "scripts" / "12_public_chips.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_hidden_twins_of_a_mac_archive_are_left_out(tmp_path, capsys):
    """An archive made on a Mac can hold a small file ._name next to every file. They are no images."""
    src = tmp_path / "src"
    src.mkdir()
    for name in ("chip_1_merged.tif", "chip_1.mask.tif", "._chip_1_merged.tif", "._chip_1.mask.tif"):
        (src / name).write_bytes(b"x")
    with tarfile.open(tmp_path / "a.tgz", "w:gz") as tar:
        for f in src.iterdir():
            tar.add(f, arcname=f"training_chips/{f.name}")
    root = tmp_path / "public_chips"
    root.mkdir()
    (root / "training_data.txt").write_text("chip_1\n", encoding="utf-8")
    m = step12()
    m.unpack(tmp_path / "a.tgz", root, "training")
    assert sorted(f.name for f in (root / "training_chips").iterdir()) == ["chip_1.mask.tif", "chip_1_merged.tif"]
    assert "2 files unpacked" in capsys.readouterr().out
