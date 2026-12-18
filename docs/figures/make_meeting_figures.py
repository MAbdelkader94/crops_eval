"""Figures for the team meeting of December 2026 and for the appendix of Paper 1.

Run from the folder of the code, because the map needs its data folder:

    python docs/figures/make_meeting_figures.py docs/figures/meeting_2026_12 [names ...]

Every figure is written as PNG (300 dpi) and PDF (vector). Width 190 mm, the full width of a page of
Remote Sensing of Environment. All numbers in the model diagrams were read from the networks that the
code builds (parameter counts, sizes between the parts). The result numbers are those of the reports
from Argon of 15 to 17 December 2026 (docs/results_log.md, entries 12 to 14).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

W = 7.48                                     # 190 mm
FS = 8.5
BLUE, WHITE, GREY = "#CFE3F5", "#FFFFFF", "#E3E3E3"
DARK = "#2B5C8A"
CORN, SOY = "#E69F00", "#009E73"             # colour-blind safe (Okabe and Ito)
BLOCKS = {"A": "#56B4E9", "B": "#E69F00", "C": "#009E73", "D": "#CC79A7"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.facecolor": "white",
})


# ------------------------------------------------------------------ drawing helpers
def canvas(h):
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc=WHITE, lw=0.8, ec="black", r=0.05, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))


def text(ax, x, y, s, size=FS, weight="normal", ha="center", va="center", color="black", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, ha=ha, va=va, color=color, fontstyle=style, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, lw=0.9, color="black", head=7):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0))


def line(ax, xs, ys, lw=0.7, color="black", ls="-"):
    ax.plot(xs, ys, lw=lw, color=color, ls=ls, solid_capstyle="round")


def titled(ax, x, y, w, h, title, sub=None, fc=WHITE):
    """A box with a bold title on its first line and an optional second line."""
    box(ax, x, y, w, h, fc=fc)
    text(ax, x + w / 2, y + h - 0.14, title, weight="bold")
    if sub:
        text(ax, x + w / 2, y + h - 0.30, sub)


def input_stack(ax, x, yc, size=0.5, label="6 bands\n3 dates\n224 × 224"):
    """Three image layers, one for each date. Returns the right edge."""
    for k in range(3):
        ax.add_patch(Rectangle((x + 0.085 * k, yc - size / 2 + 0.085 * (2 - k) - 0.085), size, size, fc="#F3F0E4",
                               ec="black", lw=0.7, zorder=3 + k))
    for i in range(1, 4):                                   # a faint grid: the pixels of the top layer
        v = x + 0.17 + size * i / 4
        hgt = yc - size / 2 - 0.085 + size * i / 4
        ax.plot([v, v], [yc - size / 2 - 0.085, yc + size / 2 - 0.085], lw=0.3, color="#8A8A8A", zorder=6)
        ax.plot([x + 0.17, x + 0.17 + size], [hgt, hgt], lw=0.3, color="#8A8A8A", zorder=6)
    text(ax, x + (size + 0.17) / 2, yc + size / 2 + 0.22, "Input", weight="bold")
    text(ax, x + (size + 0.17) / 2, yc - size / 2 - 0.12, label, va="top")
    return x + size + 0.17


def output_map(ax, x, yc, size=0.5, label="Class of\nevery pixel\n13 classes\n224 × 224"):
    cols = [CORN, SOY, CORN, "#BFD9A6", SOY, CORN, "#BFD9A6", SOY, CORN, SOY, "#9EC5E8", CORN, SOY, CORN, SOY, "#BFD9A6"]
    n = 4
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x + size * i / n, yc - size / 2 + size * j / n), size / n, size / n,
                                   fc=cols[(i * n + j) % len(cols)], ec="white", lw=0.3))
    ax.add_patch(Rectangle((x, yc - size / 2), size, size, fc="none", ec="black", lw=0.7))
    text(ax, x + size / 2, yc + size / 2 + 0.14, "Output", weight="bold")
    text(ax, x + size / 2, yc - size / 2 - 0.08, label, va="top")


def legend(ax, y, items, x=0.08):
    for fc, label in items:
        ax.add_patch(Rectangle((x, y - 0.06), 0.16, 0.12, fc=fc, ec="black", lw=0.6))
        text(ax, x + 0.22, y, label, ha="left")
        x += 0.22 + 0.062 * len(label) + 0.3


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ foundation model with our decoder
def encoder_decoder(out, name, enc_lines, n_blocks, taps, levels, neck_m, dec_m, total_m, per_date=False, foot=""):
    """Encoder of a foundation model, pyramid neck, U-Net decoder and full resolution head (models 2, 3 and 4)."""
    h = 3.05
    fig, ax = canvas(h)
    y0, bh = 0.42, 2.12                                   # bottom and height of the row of boxes
    yc = y0 + bh / 2
    legend(ax, h - 0.16, [(BLUE, "pretrained, then trained further on crop labels"), (WHITE, "trained from zero on crop labels")])

    xi = input_stack(ax, 0.06, yc + 0.1)
    ex, ew = 0.98, 1.72
    box(ax, ex, y0, ew, bh, fc=BLUE)
    text(ax, ex + 0.08, y0 + bh - 0.15, "Encoder", weight="bold", ha="left")
    for k, s in enumerate(enc_lines):
        text(ax, ex + 0.08, y0 + bh - 0.34 - 0.16 * k, s, ha="left")
    # the transformer blocks, the first one at the top
    sx, sw = ex + ew - 0.52, 0.34
    top, bot = y0 + bh - 0.16, y0 + 0.36
    ch = (top - bot) / n_blocks
    tap_y = []
    for b in range(1, n_blocks + 1):
        yb = top - ch * b
        on = b in taps
        ax.add_patch(Rectangle((sx, yb), sw, ch, fc=DARK if on else WHITE, ec="black", lw=0.45))
        if on:
            tap_y.append(yb + ch / 2)
            text(ax, sx - 0.05, yb + ch / 2, str(b), ha="right", size=7.5)
    text(ax, sx + sw / 2, bot - 0.13, f"{n_blocks} blocks", size=7.5)
    arrow(ax, xi + 0.02, yc + 0.1, ex - 0.02, yc + 0.1)

    # neck: one box for each level of the pyramid
    nx, nw = 2.90, 1.36
    box(ax, nx, y0, nw, bh)
    text(ax, nx + nw / 2, y0 + bh - 0.15, "Neck", weight="bold")
    text(ax, nx + nw / 2, y0 + bh - 0.31, f"{neck_m} M parameters")
    lv_top, lv_h, lv_gap = y0 + bh - 0.50, 0.27, 0.085
    lv_y = []
    for k, s in enumerate(levels):
        yb = lv_top - (k + 1) * lv_h - k * lv_gap
        box(ax, nx + 0.1, yb, nw - 0.2, lv_h, r=0.03, lw=0.6)
        text(ax, nx + nw / 2, yb + lv_h / 2, s, size=8)
        lv_y.append(yb + lv_h / 2)
    text(ax, nx + nw / 2, y0 + 0.13, "channels, grid size", size=7.5, style="italic")
    for ty, ly in zip(tap_y, lv_y):
        line(ax, [sx + sw, ex + ew + 0.04, nx - 0.06], [ty, ty, ly], lw=0.7, color=DARK)
        arrow(ax, nx - 0.06, ly, nx + 0.1, ly, lw=0.7, color=DARK, head=5)

    # decoder: it starts on the coarse grid and works upwards
    dx, dw = 4.44, 1.15
    box(ax, dx, y0, dw, bh)
    text(ax, dx + dw / 2, y0 + bh - 0.15, "U-Net decoder", weight="bold")
    text(ax, dx + dw / 2, y0 + bh - 0.31, f"{dec_m} M parameters")
    st_y = []
    for k, s in enumerate(["64, 56 × 56", "128, 56 × 56", "256, 28 × 28", "512, 14 × 14"]):
        yb = lv_top - (k + 1) * lv_h - k * lv_gap
        box(ax, dx + 0.1, yb, dw - 0.2, lv_h, r=0.03, lw=0.6)
        text(ax, dx + dw / 2, yb + lv_h / 2, s, size=8)
        st_y.append(yb + lv_h / 2)
    for k in range(3, 0, -1):
        arrow(ax, dx + dw / 2, st_y[k] + lv_h / 2, dx + dw / 2, st_y[k - 1] - lv_h / 2, lw=0.7, head=5)
    for k, (ly, sy) in enumerate(zip(lv_y, [st_y[1], st_y[2], st_y[3], st_y[3]])):
        if k < 3:                                          # each level of the neck feeds one step of the decoder
            arrow(ax, nx + nw - 0.1, ly, dx + 0.1, sy, lw=0.6, head=5)
        else:                                              # the coarsest level enters from below
            yb = st_y[3] - lv_h / 2 - 0.17
            line(ax, [nx + nw - 0.1, nx + nw + 0.05, nx + nw + 0.05, dx + dw / 2], [ly, ly, yb, yb], lw=0.6)
            arrow(ax, dx + dw / 2, yb, dx + dw / 2, st_y[3] - lv_h / 2, lw=0.6, head=5)

    # head
    hx, hw = 5.77, 0.95
    box(ax, hx, y0, hw, bh)
    text(ax, hx + hw / 2, y0 + bh - 0.15, "Head", weight="bold")
    text(ax, hx + hw / 2, y0 + bh - 0.31, "0.03 M param.")
    hy = []
    for k, s in enumerate(["upsample × 2", "upsample × 2", "13 classes"]):
        yb = lv_top - (k + 1) * lv_h - k * lv_gap
        box(ax, hx + 0.08, yb, hw - 0.16, lv_h, r=0.03, lw=0.6)
        text(ax, hx + hw / 2, yb + lv_h / 2, s, size=8)
        hy.append(yb + lv_h / 2)
    for k in range(2):
        arrow(ax, hx + hw / 2, hy[k] - lv_h / 2, hx + hw / 2, hy[k + 1] + lv_h / 2, lw=0.7, head=5)
    text(ax, hx + hw / 2, y0 + 0.3, "from 56 × 56\nto 224 × 224", size=7.5, style="italic")
    arrow(ax, dx + dw - 0.1, st_y[0], hx + 0.08, hy[0], lw=0.7, head=5)

    ox = 6.89
    line(ax, [hx + hw - 0.08, hx + hw + 0.06, hx + hw + 0.06], [hy[2], hy[2], yc + 0.1], lw=0.9)
    arrow(ax, hx + hw + 0.06, yc + 0.1, ox - 0.03, yc + 0.1)
    output_map(ax, ox, yc + 0.1)
    if per_date:
        text(ax, 0.50, y0 + 0.12, "one date at a time", size=7.5, style="italic")
    text(ax, 0.08, 0.16, foot, ha="left", size=8)
    text(ax, W - 0.08, 0.16, f"Whole network: {total_m} M parameters", ha="right", size=8, weight="bold")
    save(fig, out, name)


def fig_p100(out):
    encoder_decoder(out, "model2_prithvi_v1_100m",
                    ["Prithvi-EO-1.0", "100M", "86.2 M", "parameters", "", "patches of", "16 × 16 pixels", "588 tokens,", "768 values", "each"],
                    12, {3, 6, 9, 12}, ["576, 56 × 56", "1152, 28 × 28", "2304, 14 × 14", "2304, 7 × 7"], "23.9", "29.2", "139.4",
                    foot="Dark blocks: their output goes to the neck, which joins the three dates (3 × 768 = 2304 channels).")


def fig_p300(out):
    encoder_decoder(out, "model3_prithvi_v2_300m",
                    ["Prithvi-EO-2.0", "300M-TL", "303.9 M", "parameters", "", "patches of", "16 × 16 pixels", "588 tokens,", "1024 values", "each"],
                    24, {6, 12, 18, 24}, ["768, 56 × 56", "1536, 28 × 28", "3072, 14 × 14", "3072, 7 × 7"], "42.5", "37.4", "383.8",
                    foot="Same parts as model 2 with a larger encoder: 24 blocks, and 3 × 1024 = 3072 channels.")


def fig_tmind(out):
    encoder_decoder(out, "model4_terramind_base",
                    ["TerraMind-1.0", "base", "86.1 M", "parameters", "", "patches of", "16 × 16 pixels", "196 tokens", "per date,", "768 values", "each"],
                    12, {3, 6, 9, 12}, ["576, 56 × 56", "1152, 28 × 28", "2304, 14 × 14", "2304, 7 × 7"], "23.9", "29.2", "139.3",
                    per_date=True,
                    foot="The encoder has no time axis: each date passes alone, then the three results are joined (2304 channels).")


# ------------------------------------------------------------------ model 1: the released classifier
def fig_released(out):
    h = 3.05
    fig, ax = canvas(h)
    y0, bh = 0.42, 2.12
    yc = y0 + bh / 2
    legend(ax, h - 0.16, [(GREY, "weights used exactly as released by the authors, no training in this study")])
    xi = input_stack(ax, 0.06, yc + 0.1)

    ex, ew = 0.98, 1.72
    box(ax, ex, y0, ew, bh, fc=GREY)
    text(ax, ex + 0.08, y0 + bh - 0.15, "Encoder", weight="bold", ha="left")
    for k, s in enumerate(["Prithvi-EO-1.0", "100M, first", "6 blocks", "44.2 M", "parameters", "", "patches of", "16 × 16 pixels", "588 tokens,", "768 values", "each"]):
        text(ax, ex + 0.08, y0 + bh - 0.34 - 0.16 * k, s, ha="left")
    sx, sw = ex + ew - 0.52, 0.34
    top, bot = y0 + bh - 0.16, y0 + 0.36
    ch = (top - bot) / 6
    for b in range(1, 7):
        ax.add_patch(Rectangle((sx, top - ch * b), sw, ch, fc=DARK if b == 6 else WHITE, ec="black", lw=0.45))
    text(ax, sx + sw / 2, bot - 0.13, "6 blocks", size=7.5)
    arrow(ax, xi + 0.02, yc + 0.1, ex - 0.02, yc + 0.1)

    nx, nw = 2.90, 1.90
    box(ax, nx, y0, nw, bh, fc=GREY)
    text(ax, nx + nw / 2, y0 + bh - 0.15, "Neck", weight="bold")
    text(ax, nx + nw / 2, y0 + bh - 0.31, "85.0 M parameters")
    lv_h, lv_gap, lv_top = 0.24, 0.07, y0 + bh - 0.46
    ys = []
    for k, s in enumerate(["join 3 dates: 2304, 14 × 14", "upsample × 2: 28 × 28", "upsample × 2: 56 × 56", "upsample × 2: 112 × 112", "upsample × 2: 224 × 224"]):
        yb = lv_top - (k + 1) * lv_h - k * lv_gap
        box(ax, nx + 0.1, yb, nw - 0.2, lv_h, r=0.03, lw=0.6)
        text(ax, nx + nw / 2, yb + lv_h / 2, s, size=8)
        ys.append(yb + lv_h / 2)
    for k in range(4):
        arrow(ax, nx + nw / 2, ys[k] - lv_h / 2, nx + nw / 2, ys[k + 1] + lv_h / 2, lw=0.7, head=4)
    ty = top - ch * 5.5
    line(ax, [sx + sw, ex + ew + 0.06, nx - 0.04], [ty, ty, ys[0]], lw=0.7, color=DARK)
    arrow(ax, nx - 0.04, ys[0], nx + 0.1, ys[0], lw=0.7, color=DARK, head=5)

    hx, hw = 4.98, 1.62
    box(ax, hx, y0, hw, bh, fc=GREY)
    text(ax, hx + hw / 2, y0 + bh - 0.15, "Head", weight="bold")
    text(ax, hx + hw / 2, y0 + bh - 0.31, "5.3 M parameters")
    hy = []
    for k, s in enumerate(["3 × 3 layer: 2304 to 256", "normalise, ReLU, dropout", "1 × 1 layer: 13 classes"]):
        yb = lv_top - (k + 1) * 0.3 - k * 0.14
        box(ax, hx + 0.1, yb, hw - 0.2, 0.3, r=0.03, lw=0.6)
        text(ax, hx + hw / 2, yb + 0.15, s, size=8)
        hy.append(yb + 0.15)
    for k in range(2):
        arrow(ax, hx + hw / 2, hy[k] - 0.15, hx + hw / 2, hy[k + 1] + 0.15, lw=0.7, head=4)
    text(ax, hx + hw / 2, y0 + 0.2, "decides at 224 × 224 pixels", size=7.5, style="italic")
    xm = nx + nw + 0.09
    line(ax, [nx + nw - 0.1, xm, xm], [ys[4], ys[4], hy[0]], lw=0.7)
    arrow(ax, xm, hy[0], hx + 0.1, hy[0], lw=0.7, head=5)

    ox = 6.89
    line(ax, [hx + hw - 0.1, hx + hw + 0.08, hx + hw + 0.08], [hy[2], hy[2], yc + 0.1], lw=0.9)
    arrow(ax, hx + hw + 0.08, yc + 0.1, ox - 0.03, yc + 0.1)
    output_map(ax, ox, yc + 0.1)
    text(ax, 0.08, 0.16, "Fine-tuned by its authors on 3,083 chips of 2022 (United States, CDL labels).", ha="left", size=8)
    text(ax, W - 0.08, 0.16, "Used at mapping: 134.4 M parameters", ha="right", size=8, weight="bold")
    save(fig, out, "model1_released_prithvi_crop_classifier")


# ------------------------------------------------------------------ model 5: U-Net
def fig_unet(out):
    h = 3.55
    fig, ax = canvas(h)
    legend(ax, h - 0.16, [(WHITE, "every part is trained from zero on crop labels, no pretraining")])
    bw, bh = 1.32, 0.3
    xl, xr = 1.55, 4.40                                    # left (encoder) and right (decoder) column
    ys = [2.38, 1.94, 1.50, 1.06, 0.62]
    box(ax, xl - 0.12, 0.50, bw + 0.24, 2.66, lw=0.6, ls=(0, (3, 2)))
    box(ax, xr - 0.12, 0.50, bw + 0.24, 2.66, lw=0.6, ls=(0, (3, 2)))
    text(ax, xl + bw / 2, 3.01, "Encoder: ResNet-34", weight="bold")
    text(ax, xl + bw / 2, 2.85, "21.3 M parameters")
    text(ax, xr + bw / 2, 3.01, "Decoder", weight="bold")
    text(ax, xr + bw / 2, 2.85, "3.2 M parameters")
    enc = ["64 channels, 112 × 112", "64 channels, 56 × 56", "128 channels, 28 × 28", "256 channels, 14 × 14", "512 channels, 7 × 7"]
    dec = ["16 channels, 224 × 224", "32 channels, 112 × 112", "64 channels, 56 × 56", "128 channels, 28 × 28", "256 channels, 14 × 14"]
    for k, (s, y) in enumerate(zip(enc, ys)):
        box(ax, xl, y, bw, bh, r=0.03, lw=0.7)
        text(ax, xl + bw / 2, y + bh / 2, s, size=8)
        if k:
            arrow(ax, xl + bw / 2, ys[k - 1], xl + bw / 2, y + bh, lw=0.7, head=5)
    for k, (s, y) in enumerate(zip(dec, ys)):
        box(ax, xr, y, bw, bh, r=0.03, lw=0.7)
        text(ax, xr + bw / 2, y + bh / 2, s, size=8)
        if k:                                              # the decoder works upwards
            arrow(ax, xr + bw / 2, y + bh, xr + bw / 2, ys[k - 1], lw=0.7, head=5)
    # bottom of the U: the coarsest features go to the first step of the decoder
    yb = ys[4] + bh / 2
    arrow(ax, xl + bw, yb, xr, yb, lw=0.9, head=6)
    text(ax, (xl + bw + xr) / 2, yb - 0.12, "upsample × 2", size=7.5)
    # skip connections: the encoder level with the grid of the decoder step
    for k in range(4):
        ya = ys[k] + bh / 2
        yd = ys[k + 1] + bh / 2 + 0.09
        xm = xr - 0.30 - 0.0
        line(ax, [xl + bw, xm, xm], [ya, ya, yd], lw=0.7, color=DARK, ls=(0, (4, 2)))
        arrow(ax, xm, yd, xr, yd, lw=0.7, color=DARK, head=5)
    text(ax, (xl + bw + xr) / 2 - 0.16, ys[0] + bh / 2 + 0.12, "skip connections", size=8, color=DARK)
    # input and output
    xi = input_stack(ax, 0.06, ys[0] + bh / 2, label="18 layers\n(3 dates ×\n6 bands)\n224 × 224")
    arrow(ax, xi + 0.02, ys[0] + bh / 2, xl - 0.02, ys[0] + bh / 2)
    hx = 6.00
    box(ax, hx, ys[0] - 0.07, 0.68, bh + 0.14, r=0.03, lw=0.7)
    text(ax, hx + 0.34, ys[0] + bh / 2, "3 × 3 layer:\n13 classes", size=8)
    arrow(ax, xr + bw, ys[0] + bh / 2, hx - 0.02, ys[0] + bh / 2, lw=0.8, head=6)
    ox = 6.89
    arrow(ax, hx + 0.70, ys[0] + bh / 2, ox - 0.03, ys[0] + bh / 2, lw=0.8, head=6)
    output_map(ax, ox, ys[0] + bh / 2)
    text(ax, 0.08, 0.26, "Downwards the grid gets coarser and each value sees a wider area.\nUpwards the skip connections bring the fine detail back.", ha="left", size=8)
    text(ax, W - 0.08, 0.18, "Whole network: 24.5 M parameters", ha="right", size=8, weight="bold")
    save(fig, out, "model5_unet_resnet34")


# ------------------------------------------------------------------ model 6: LightGBM
def tree(ax, x, y, s=0.16):
    """A small decision tree: a root, two nodes, four leaves."""
    pts = {"r": (x, y), "a": (x - s, y - s), "b": (x + s, y - s), "a1": (x - 1.5 * s, y - 2 * s), "a2": (x - 0.5 * s, y - 2 * s),
           "b1": (x + 0.5 * s, y - 2 * s), "b2": (x + 1.5 * s, y - 2 * s)}
    for p, q in [("r", "a"), ("r", "b"), ("a", "a1"), ("a", "a2"), ("b", "b1"), ("b", "b2")]:
        line(ax, [pts[p][0], pts[q][0]], [pts[p][1], pts[q][1]], lw=0.6)
    for k, (px, py) in pts.items():
        ax.add_patch(plt.Circle((px, py), 0.035, fc=WHITE if len(k) == 1 else DARK, ec="black", lw=0.5, zorder=5))


def fig_lgbm(out):
    h = 3.05
    fig, ax = canvas(h)
    legend(ax, h - 0.16, [(WHITE, "trained from zero on single pixels, no neighbours, no pretraining")])
    yc = 1.55
    for k in range(3):                                     # one pixel through the three dates
        ax.add_patch(Rectangle((0.10 + 0.085 * k, yc - 0.25 + 0.085 * (2 - k) - 0.085), 0.5, 0.5, fc="#F3F0E4", ec="black", lw=0.7, zorder=3 + k))
    ax.add_patch(Rectangle((0.10 + 0.17 + 0.2, yc - 0.25 - 0.085 + 0.2), 0.1, 0.1, fc=DARK, ec="black", lw=0.5, zorder=8))
    text(ax, 0.44, yc + 0.47, "Input", weight="bold")
    text(ax, 0.44, yc - 0.45, "one pixel\n(30 m)\nat 3 dates", va="top")
    arrow(ax, 0.82, yc, 1.10, yc)
    fx, fw = 1.12, 1.55                                    # the 24 numbers
    titled(ax, fx, 0.45, fw, 2.14, "24 numbers per pixel")
    for name, y in [("May", 1.98), ("July", 1.50), ("August to September", 1.02)]:
        text(ax, fx + 0.10, y + 0.15, name, ha="left", size=8)
        for j in range(6):
            ax.add_patch(Rectangle((fx + 0.10 + 0.15 * j, y - 0.12), 0.15, 0.15, fc="#F3F0E4", ec="black", lw=0.5))
        for j in range(2):
            ax.add_patch(Rectangle((fx + 0.10 + 0.9 + 0.1 + 0.15 * j, y - 0.12), 0.15, 0.15, fc=BLUE, ec="black", lw=0.5))
    text(ax, fx + 0.10 + 0.45, 0.70, "6 bands", size=7.5)
    text(ax, fx + 0.10 + 0.9 + 0.1 + 0.15, 0.66, "NDVI,\nLSWI", size=7.5)
    arrow(ax, fx + fw + 0.02, yc, 2.95, yc)
    bx, bw = 2.97, 2.72                                    # the rounds of trees
    titled(ax, bx, 0.45, bw, 2.14, "Boosted decision trees (LightGBM)", "up to 300 rounds, 13 trees in each round")
    for k, lab in enumerate(["round 1", "round 2", "round 3"]):
        cx = bx + 0.42 + 0.66 * k
        tree(ax, cx, 1.95)
        text(ax, cx, 1.47, lab, size=7.5)
        if k < 2:
            text(ax, cx + 0.33, 1.79, "+", size=11)
    text(ax, bx + 0.42 + 0.66 * 2 + 0.30, 1.79, "+  ...", size=11, ha="left")
    text(ax, bx + bw / 2, 0.92, "Each round corrects the errors left by the rounds\nbefore it. A tree has at most 63 leaves. Training\nstops when 30 rounds bring no gain on the\nvalidation pixels.", size=7.5)
    arrow(ax, bx + bw + 0.02, yc, 5.95, yc)
    sx, sw = 5.97, 0.74
    titled(ax, sx, 1.02, sw, 1.06, "Scores")
    text(ax, sx + sw / 2, 1.42, "one for each\nof 13 classes,\nhighest wins", size=7.5)
    ox = 6.89
    arrow(ax, sx + sw + 0.02, yc, ox - 0.03, yc)
    output_map(ax, ox, yc, label="Class of\nthe pixel,\nrepeated for\nevery pixel")
    text(ax, 0.08, 0.16, "Training set of one run: 300 labelled pixels from each chip, 3.15 million pixels in total.", ha="left", size=8)
    text(ax, W - 0.08, 0.16, "Runs on CPU cores", ha="right", size=8, weight="bold")
    save(fig, out, "model6_lightgbm_pixels")


# ------------------------------------------------------------------ study area with the four blocks
def fig_area(out):
    import geopandas as gpd
    import pandas as pd
    g = gpd.read_file("data/domain_huc8_iowa.geojson").to_crs(5070)
    col = next(c for c in g.columns if c.lower() in ("huc8", "huc_8", "huc"))
    blocks = pd.read_csv("data/spatial_blocks.csv", dtype={"huc8": str})
    g["key"] = g[col].astype(str).str.zfill(8)
    g = g.merge(blocks[["huc8", "block"]], left_on="key", right_on="huc8", how="left", suffixes=("", "_b"))
    state = gpd.read_file("data/iowa_state.geojson").to_crs(5070)
    chips = gpd.read_file("data/hls_cdl_2022_chips_in_domain.geojson").to_crs(5070)
    split = next((c for c in chips.columns if c.lower() in ("split", "set", "subset")), None)
    tr = chips[chips[split].astype(str).str.lower().str.startswith("train")] if split else chips
    fig = plt.figure(figsize=(W, 3.9))
    ax = fig.add_axes([0.0, 0.0, 0.62, 1.0])
    for b, c in BLOCKS.items():
        g[g.block == b].plot(ax=ax, color=c, alpha=0.55, edgecolor="#4D4D4D", linewidth=0.35)
    state.boundary.plot(ax=ax, color="black", linewidth=1.3)
    tr.plot(ax=ax, color="black", linewidth=0)
    ax.set_aspect("equal")
    ax.axis("off")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    sx, sy = x0 + 0.04 * (x1 - x0), y0 + 0.03 * (y1 - y0)
    ax.plot([sx, sx + 100000], [sy, sy], color="black", lw=2)
    ax.text(sx + 50000, sy + 0.015 * (y1 - y0), "100 km", ha="center", va="bottom", fontsize=FS)
    ax.annotate("N", xy=(x1 - 0.05 * (x1 - x0), y1 - 0.03 * (y1 - y0)), xytext=(x1 - 0.05 * (x1 - x0), y1 - 0.14 * (y1 - y0)),
                ha="center", va="center", fontsize=FS + 1, fontweight="bold", arrowprops=dict(arrowstyle="-|>", lw=1.0, color="black"))
    for b in BLOCKS:                                       # a letter in the middle of each block
        part = g[g.block == b]
        cen, wgt = part.geometry.centroid, part.geometry.area
        px, py = (cen.x * wgt).sum() / wgt.sum(), (cen.y * wgt).sum() / wgt.sum()
        ax.text(px, py, b, fontsize=14, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec="black", lw=0.7))
    lx = fig.add_axes([0.64, 0.0, 0.36, 1.0])
    lx.set_xlim(0, 1)
    lx.set_ylim(0, 1)
    lx.axis("off")
    y = 0.95
    lx.text(0.02, y, "Four blocks of neighbouring subbasins", fontsize=FS, fontweight="bold", va="top")
    y -= 0.13
    area = g.assign(km2=g.geometry.area / 1e6).groupby("block").agg(n=("km2", "size"), km2=("km2", "sum"))
    for b, c in BLOCKS.items():
        lx.add_patch(Rectangle((0.02, y - 0.026), 0.10, 0.052, fc=c, alpha=0.55, ec="#4D4D4D", lw=0.5))
        lx.text(0.16, y, f"Block {b}: {int(area.loc[b, 'n'])} subbasins,\n{area.loc[b, 'km2']:,.0f} km²", fontsize=FS, va="center")
        y -= 0.115
    y -= 0.01
    lx.plot([0.02, 0.12], [y, y], color="black", lw=1.3)
    lx.text(0.16, y, "State of Iowa", fontsize=FS, va="center")
    y -= 0.10
    lx.add_patch(Rectangle((0.055, y - 0.012), 0.03, 0.024, fc="black"))
    lx.text(0.16, y, f"Public training chips of 2022\ninside the domain ({len(tr)})", fontsize=FS, va="center")
    y -= 0.10
    lx.text(0.02, y, f"Domain: {len(g)} subbasins (HUC8),\n{g.geometry.area.sum() / 1e6:,.0f} km²\nGrid: 30 m, Albers equal area", fontsize=FS, va="top")
    save(fig, out, "study_area_blocks")


# ------------------------------------------------------------------ input: windows and bands
def fig_input(out):
    fig = plt.figure(figsize=(W, 3.0))
    ax = fig.add_axes([0.04, 0.58, 0.92, 0.11])
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    starts = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366]
    for k, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        ax.add_patch(Rectangle((a, 0), b - a, 1, fc="white", ec="black", lw=0.5))
        ax.text((a + b) / 2, -0.25, months[k], ha="center", va="top", fontsize=FS)
    for a, b, lab in [(121, 152, "Window 1\n1 to 31 May\nearly season"), (182, 213, "Window 2\n1 to 31 July\nmiddle of the season"), (237, 269, "Window 3\n25 Aug to 25 Sep\nlate season")]:
        ax.add_patch(Rectangle((a, 0), b - a, 1, fc=DARK, ec="black", lw=0.6))
        ax.text((a + b) / 2, 1.25, lab, ha="center", va="bottom", fontsize=FS)
    ax.set_xlim(1, 366)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.text(0.04, 0.955, "(a) One scene per tile in each of three windows of the growing season", fontsize=FS, fontweight="bold", va="top")
    bx = fig.add_axes([0.04, 0.14, 0.92, 0.09])
    for name, c, wd in [("B02\nblue", 490, 65), ("B03\ngreen", 560, 35), ("B04\nred", 665, 30), ("B8A\nnear infrared", 865, 20), ("B11\nshortwave infrared 1", 1610, 90), ("B12\nshortwave infrared 2", 2190, 180)]:
        bx.add_patch(Rectangle((c - wd / 2, 0), wd, 1, fc=DARK, ec="black", lw=0.5))
        bx.text(c + (-25 if c == 490 else 25 if c == 665 else 0), 1.25, name, ha="right" if c == 490 else "left" if c == 665 else "center", va="bottom", fontsize=8)
    bx.set_xlim(400, 2400)
    bx.set_ylim(0, 1)
    bx.spines["left"].set_visible(False)
    bx.set_yticks([])
    bx.set_xlabel("Wavelength (nm)")
    fig.text(0.04, 0.43, "(b) Six bands of HLS S30 at each date, 30 m pixels", fontsize=FS, fontweight="bold", va="top")
    save(fig, out, "input_windows_bands")


# ------------------------------------------------------------------ leave one year out and one block out
def fig_splits(out):
    years = list(range(2018, 2026))
    left = dict(zip(years, "ABCDCABD"))
    fig = plt.figure(figsize=(W, 3.45))
    ax = fig.add_axes([0.085, 0.11, 0.56, 0.70])
    for i, fold in enumerate(years):
        for j, y in enumerate(years):
            test = y == fold
            ax.add_patch(Rectangle((j, 7 - i), 1, 1, fc=DARK if test else "#DCE9F5", ec="white", lw=1.2))
            if test:
                ax.text(j + 0.5, 7 - i + 0.5, "test", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.add_patch(Rectangle((8.45, 7 - i + 0.08), 0.84, 0.84, fc=BLOCKS[left[fold]], alpha=0.6, ec="#4D4D4D", lw=0.5))
        ax.text(8.87, 7 - i + 0.5, left[fold], ha="center", va="center", fontsize=FS, fontweight="bold")
    ax.set_xlim(0, 9.4)
    ax.set_ylim(0, 8)
    ax.set_xticks([j + 0.5 for j in range(8)] + [8.87])
    ax.set_xticklabels([str(y) for y in years] + ["block\nleft out"])
    ax.set_yticks([7 - i + 0.5 for i in range(8)])
    ax.set_yticklabels([f"Fold {i + 1}" for i in range(8)])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.085 + 0.56 * 4 / 9.4, 0.955, "Year of the images and labels", ha="center", va="top", fontsize=FS, fontweight="bold")
    fig.text(0.085, 0.075, "Light: the 7 training years (1,500 chips each). Dark: the year that the run never sees.", fontsize=8, va="top")
    rx = fig.add_axes([0.685, 0.06, 0.305, 0.88])
    rx.set_xlim(0, 1)
    rx.set_ylim(0, 1)
    rx.axis("off")
    rx.text(0.02, 0.93, "In the test year, each fold\ngives two kinds of places", fontsize=FS, fontweight="bold", va="top")
    rx.add_patch(Rectangle((0.03, 0.52), 0.94, 0.22, fc="#DCE9F5", ec="black", lw=0.6))
    rx.text(0.50, 0.63, "Region “in”: 3 blocks\nunseen year, known places", ha="center", va="center", fontsize=FS)
    rx.add_patch(Rectangle((0.03, 0.25), 0.94, 0.22, fc="white", ec="black", lw=0.6, hatch="////"))
    rx.text(0.50, 0.36, "Region “out”: 1 block\nunseen year, unseen places", ha="center", va="center", fontsize=FS,
            bbox=dict(fc="white", ec="none", pad=1.5))
    rx.text(0.02, 0.17, "The difference between the two\nis the cost of a new place.", fontsize=FS, va="top")
    save(fig, out, "splits_year_and_block")


# ------------------------------------------------------------------ results
def fig_released_years(out):
    years = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    corn = [83.8, 80.0, 84.2, 85.7, None, 87.3, 81.6, 86.5]
    soy = [80.4, 80.5, 81.1, 83.7, None, 85.8, 80.2, 83.0]
    clear = [0.801, 0.691, 0.646, 0.775, 0.701, 0.829, 0.687, 0.684]
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.3), gridspec_kw=dict(height_ratios=[2.0, 1], hspace=0.55, left=0.085, right=0.985, top=0.925, bottom=0.085))
    w = 0.36
    for i, (c, s) in enumerate(zip(corn, soy)):
        if c is None:
            a.text(i, 77.5, "2022: year of the\ntraining chips,\nnot counted", ha="center", va="center", fontsize=8)
            continue
        a.bar(i - w / 2, c, w, color=CORN, ec="black", lw=0.5, label="Corn" if i == 0 else None)
        a.bar(i + w / 2, s, w, color=SOY, ec="black", lw=0.5, label="Soybean" if i == 0 else None)
        a.text(i - w / 2, c + 0.3, f"{c:.1f}", ha="center", va="bottom", fontsize=8)
        a.text(i + w / 2, s + 0.3, f"{s:.1f}", ha="center", va="bottom", fontsize=8)
    a.set_ylim(70, 91)
    a.set_xlim(-0.6, 7.6)
    a.set_xticks(range(8))
    a.set_xticklabels(years)
    a.set_ylabel("F1 score (%)")
    a.legend(loc="upper left", ncol=2, handlelength=1.2, borderaxespad=0.1)
    a.set_title("(a) Released model against the Cropland Data Layer, whole domain", loc="left", fontsize=FS, fontweight="bold")
    b.bar(range(8), [100 * v for v in clear], 0.6, color="#DCE9F5", ec="black", lw=0.5)
    for i, v in enumerate(clear):
        b.text(i, 100 * v + 1, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=8)
    b.set_ylim(50, 95)
    b.set_xlim(-0.6, 7.6)
    b.set_xticks(range(8))
    b.set_xticklabels(years)
    b.set_ylabel("Clear pixels (%)")
    b.set_title("(b) Share of pixels without cloud, shadow or snow at all three dates", loc="left", fontsize=FS, fontweight="bold")
    save(fig, out, "result_released_by_year")


def fig_lr(out):
    lrs = [1e-4, 3e-4, 1e-3]
    data = {"Prithvi-EO-2.0-300M": ([0.942, 0.945, 0.946], 0.929, "s", "#2B5C8A"),
            "TerraMind-1.0-base": ([0.933, 0.937, 0.940], 0.924, "^", "#CC79A7"),
            "Prithvi-EO-1.0-100M": ([0.926, 0.932, 0.935], 0.919, "o", "#56B4E9"),
            "U-Net (ResNet-34)": ([0.923, 0.930, 0.932], 0.918, "D", "#E69F00")}
    fig = plt.figure(figsize=(W, 3.3))
    ax = fig.add_axes([0.095, 0.14, 0.59, 0.80])
    ax.axvspan(2.2e-3, 4.2e-3, color="#EFEFEF", lw=0)
    for name, (v, last, m, c) in data.items():
        ax.plot(lrs, [100 * x for x in v], marker=m, color=c, lw=1.2, ms=5, mec="black", mew=0.5, label=name)
        ax.plot([1e-3, 3e-3], [100 * v[-1], 100 * last], color=c, lw=0.9, ls=(0, (2, 2)))
        ax.plot([3e-3], [100 * last], marker=m, color="white", ms=5, mec=c, mew=1.0)
    ax.set_xscale("log")
    ax.set_xticks([1e-4, 3e-4, 1e-3, 3e-3])
    ax.set_xticklabels(["0.0001", "0.0003", "0.001", "0.003"])
    ax.minorticks_off()
    ax.set_xlim(7e-5, 4.2e-3)
    ax.set_ylim(91.4, 95.0)
    ax.set_xlabel("Learning rate of the decoder (a pretrained encoder gets a tenth)")
    ax.set_ylabel("Mean F1 of corn and soybean,\nvalidation chips (%)")
    ax.text(3.05e-3, 94.9, "too high:\ntraining\nbreaks off", ha="center", va="top", fontsize=8)
    ax.axvline(1e-3, color="black", lw=0.6, ls=(0, (1, 2)))
    ax.text(1e-3, 91.5, " chosen", ha="left", va="bottom", fontsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), handlelength=1.6, borderaxespad=0)
    fig.text(0.715, 0.50, "Filled marker: full training of\n40 epochs.\nOpen marker: best value before\nthe training stopped (0.003).\nOne fold (test year 2023),\none seed.", fontsize=8, va="top")
    save(fig, out, "result_learning_rate_check")


FIGS = {"area": fig_area, "input": fig_input, "splits": fig_splits, "released": fig_released, "p100": fig_p100,
        "p300": fig_p300, "tmind": fig_tmind, "unet": fig_unet, "lgbm": fig_lgbm, "years": fig_released_years, "lr": fig_lr}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name in (sys.argv[2:] or list(FIGS)):
        FIGS[name](out)
