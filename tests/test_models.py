"""Model builders: one interface for every family. Uses small encoders without downloading weights."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from cropmap import models  # noqa: E402


def run_of(family, **mdef):
    return {"model_def": dict(family=family, **mdef)}


def test_unet_takes_any_number_of_dates():
    for t in (1, 2, 3):
        m = models.build(run_of("smp", arch="Unet", encoder="resnet18"), t).eval()
        with torch.no_grad():
            assert m(torch.randn(2, 6, t, 224, 224)).shape == (2, 13, 224, 224)
    assert m.encoder_parameters() and m.other_parameters()
    n = sum(p.numel() for p in m.parameters())
    assert n == sum(p.numel() for p in m.encoder_parameters()) + sum(p.numel() for p in m.other_parameters())


def test_stacked_layout_puts_the_dates_one_after_the_other():
    seen = {}

    class Net(torch.nn.Module):
        def forward(self, x):
            seen["x"] = x
            return x[:, :13]

    x = torch.arange(2 * 6 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 6, 3, 4, 4)
    models.SegModel(Net(), "stacked")(x)
    assert torch.equal(seen["x"][:, 6:12], x[:, :, 1])              # channels 6..11 are the six bands of date 2
    models.SegModel(Net(), "released")(x)
    # the released pipeline reads the same 18 channels as (6, 3): its "band 0" holds bands 0, 1, 2 of date 1
    assert torch.equal(seen["x"][:, 0], x[:, :3, 0])


def test_prithvi_and_terramind_builders():
    pytest.importorskip("terratorch")
    tc = torch.tensor([[[2023.0, 130.0], [2023.0, 195.0]]]).repeat(2, 1, 1)
    lc = torch.tensor([[42.0, -93.5]]).repeat(2, 1)
    m = models.build(run_of("terratorch", backbone="prithvi_eo_v2_tiny_tl", indices=[2, 5, 8, 11]), 2, pretrained=False).eval()
    x = torch.randn(2, 6, 2, 224, 224)
    with torch.no_grad():
        plain = m(x)
        with_coords = m(x, temporal_coords=tc, location_coords=lc)
    assert plain.shape == with_coords.shape == (2, 13, 224, 224) and m.accepts_coords
    assert not torch.allclose(plain, with_coords)                   # dates and location reach the encoder
    # a frozen encoder stays in evaluation mode and has no trainable parameter
    m.freeze_encoder()
    m.train()
    assert not m.encoder.training and m.net.decoder.training
    assert not any(p.requires_grad for p in m.encoder_parameters()) and any(p.requires_grad for p in m.other_parameters())

    t = models.build(run_of("terratorch", backbone="terramind_v1_tiny", indices=[2, 5, 8, 11]), 3, pretrained=False).eval()
    with torch.no_grad():
        assert t(torch.randn(1, 6, 3, 224, 224)).shape == (1, 13, 224, 224)
    assert not t.accepts_coords and t.scale is not None            # inputs are rescaled to the statistics of the encoder
