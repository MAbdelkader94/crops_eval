"""Models behind one interface.

Every network takes the same input and returns the same output:

    logits = model(x, temporal_coords=None, location_coords=None)
    x       (B, 6, T, H, W) float32, six HLS bands, T dates, standardized with cropmap.common.MEANS and STDS
    logits  (B, 13, H, W)

build(run, n_frames) returns the network of a run of the experiment matrix. The pixel classifier
(family lgbm) is not a network and lives in cropmap/lgbm.py.

Resolution of the output. The decoder of TerraTorch ends at a quarter of the input size (56 by 56 for a
chip of 224) and the result is stretched to 224. The U-Net and the released crop model give one value per
pixel. At 30 m a road or a field border is one or two pixels wide, so a model that decides for blocks of
4 by 4 pixels starts with a handicap that has nothing to do with its encoder. With full_resolution (the
default, experiments.yaml) two small learned steps bring the decoder output to 224 before the last layer,
so every network of the comparison decides pixel by pixel.
"""
import numpy as np
import torch
from torch import nn

from ..common import BANDS, MEANS, N_BANDS, N_CLASSES, STDS

DECODER_CHANNELS = [512, 256, 128, 64]


class UpHead(nn.Module):
    """Two learned steps of 2x upsampling in front of the classification layer of TerraTorch (56 -> 224 pixels)."""

    def __init__(self, head, channels):
        super().__init__()

        def step():
            return nn.Sequential(nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2),
                                 nn.BatchNorm2d(channels), nn.GELU())

        self.up = nn.Sequential(step(), step())
        self.head = head

    def forward(self, x):
        return self.head(self.up(x))


class SegModel(nn.Module):
    """Adapter that gives every network the interface described in the module docstring."""

    def __init__(self, net, layout, encoder=None, accepts_coords=False, renorm=None):
        super().__init__()
        self.net = net
        self.layout = layout                    # 'bcthw', 'stacked' or 'released'
        self._encoder = [encoder] if encoder is not None else []     # in a list: not registered twice
        self.accepts_coords = accepts_coords
        if renorm is not None:                  # (scale, shift) that turn our standardization into that of the encoder
            self.register_buffer("scale", torch.tensor(renorm[0], dtype=torch.float32).view(1, N_BANDS, 1, 1, 1))
            self.register_buffer("shift", torch.tensor(renorm[1], dtype=torch.float32).view(1, N_BANDS, 1, 1, 1))
        else:
            self.scale = self.shift = None

    @property
    def encoder(self):
        return self._encoder[0] if self._encoder else None

    def encoder_parameters(self):
        return list(self.encoder.parameters()) if self.encoder is not None else []

    def other_parameters(self):
        enc = {id(p) for p in self.encoder_parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    def freeze_encoder(self):
        for p in self.encoder_parameters():
            p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        # a frozen encoder stays in evaluation mode (no dropout, fixed normalization statistics)
        enc = self.encoder
        if enc is not None and mode and not any(p.requires_grad for p in enc.parameters()):
            enc.eval()
        return self

    def forward(self, x, temporal_coords=None, location_coords=None):
        if self.scale is not None:
            x = x * self.scale + self.shift
        b, c, t, h, w = x.shape
        if self.layout == "stacked":                     # (B, T * 6, H, W), date after date
            out = self.net(x.permute(0, 2, 1, 3, 4).reshape(b, t * c, h, w))
        elif self.layout == "released":
            # the released pipeline reshapes the 18 channels (date after date) straight to (6, 3, H, W).
            # The checkpoint was trained that way, so it is reproduced here.
            out = self.net(x.permute(0, 2, 1, 3, 4).reshape(b, t * c, h, w).reshape(b, c, t, h, w))
        else:
            kw = {}
            if self.accepts_coords and temporal_coords is not None:
                kw["temporal_coords"] = temporal_coords
            if self.accepts_coords and location_coords is not None:
                kw["location_coords"] = location_coords
            out = self.net(x, **kw)
        return out.output if hasattr(out, "output") else out


def _terramind_renorm():
    """Scale and shift from our standardization to the pretraining statistics of TerraMind (Sentinel-2 L2A)."""
    from terratorch.models.backbones.terramind.model import terramind_register as tr
    names = tr.PRETRAINED_BANDS["untok_sen2l2a@224"]
    idx = [names.index(b) for b in BANDS]
    mean = np.array(tr.v1_pretraining_mean["untok_sen2l2a@224"], dtype=np.float32)[idx]
    std = np.array(tr.v1_pretraining_std["untok_sen2l2a@224"], dtype=np.float32)[idx]
    # x_raw = x * STDS + MEANS, x_new = (x_raw - mean) / std
    return STDS / std, (MEANS - mean) / std


def build_terratorch(mdef, n_frames, pretrained=True, n_classes=N_CLASSES, full_resolution=True):
    """Encoder of the TerraTorch registry with a U-Net style decoder, the same for every encoder."""
    from terratorch.models.encoder_decoder_factory import EncoderDecoderFactory
    name = mdef["backbone"]
    is_terramind = "terramind" in name
    kw = dict(task="segmentation", backbone=name, backbone_pretrained=pretrained, num_classes=n_classes,
              decoder="UNetDecoder", decoder_channels=list(DECODER_CHANNELS), head_dropout=0.1)
    reshape = {"name": "ReshapeTokensToImage"}
    if is_terramind:
        kw.update(backbone_modalities=["S2L2A"], backbone_bands={"S2L2A": list(BANDS)}, backbone_use_temporal=True,
                  backbone_temporal_pooling="concat", backbone_temporal_n_timestamps=n_frames)
        reshape["remove_cls_token"] = False
    else:
        kw.update(backbone_bands=list(BANDS), backbone_num_frames=n_frames)
        reshape["effective_time_dim"] = n_frames
    kw["necks"] = [{"name": "SelectIndices", "indices": list(mdef["indices"])}, reshape,
                   {"name": "LearnedInterpolateToPyramidal"}]
    net = EncoderDecoderFactory().build_model(**kw)
    if full_resolution:
        net.head = UpHead(net.head, DECODER_CHANNELS[-1])
    return SegModel(net, "bcthw", encoder=net.encoder, accepts_coords=("_tl" in name),
                    renorm=_terramind_renorm() if is_terramind else None)


def build_smp(mdef, n_frames, n_classes=N_CLASSES):
    """Convolutional network of segmentation_models_pytorch. Trained from scratch unless mdef says otherwise."""
    import segmentation_models_pytorch as smp
    cls = getattr(smp, mdef.get("arch", "Unet"))
    net = cls(encoder_name=mdef.get("encoder", "resnet34"), encoder_weights=mdef.get("encoder_weights"),
              in_channels=N_BANDS * n_frames, classes=n_classes)
    return SegModel(net, "stacked", encoder=net.encoder)


def build_released(checkpoint, device="cpu"):
    """The Prithvi-EO-1.0-100M crop classifier with the released weights (three dates, no training)."""
    from .prithvi_v1_released import load_model
    return SegModel(load_model(str(checkpoint), device=device, verbose=False), "released")


def build(run, n_frames, pretrained=True, checkpoint=None, device="cpu"):
    mdef = run["model_def"]
    fam = mdef["family"]
    if fam == "terratorch":
        return build_terratorch(mdef, n_frames, pretrained=pretrained,
                                full_resolution=bool(run.get("hp", {}).get("full_resolution", True)))
    if fam == "smp":
        return build_smp(mdef, n_frames)
    if fam == "released":
        if n_frames != 3:
            raise ValueError("the released checkpoint needs the three dates")
        return build_released(checkpoint, device=device)
    raise ValueError(f"family {fam} has no network")


def released_checkpoint(cfg, mdef):
    """Path of the released checkpoint, downloaded from Hugging Face on first use."""
    path = cfg.path("checkpoints", mdef["hf_file"], mkdir=True)
    if not path.exists():
        from huggingface_hub import hf_hub_download
        print("   downloading", mdef["hf_repo"], mdef["hf_file"])
        hf_hub_download(repo_id=mdef["hf_repo"], filename=mdef["hf_file"], local_dir=str(path.parent))
    return path
