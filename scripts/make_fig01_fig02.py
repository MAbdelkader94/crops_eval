# -*- coding: utf-8 -*-
"""Draft figures that do not depend on model runs: Fig. 1 (study domain) and
Fig. 2 (evaluation framework). Saved as PNG (300 dpi) and PDF.

    python scripts/make_fig01_fig02.py data <path to six_upstream_basins.gpkg or ""> <output folder>
"""
import sys
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch, FancyArrowPatch
from matplotlib.lines import Line2D

D = sys.argv[1]          # code/data folder
GPKG = sys.argv[2]       # six basins gpkg (optional, '' to skip)
OUT = sys.argv[3]        # output folder

BLUE, ORANGE = '#2a78d6', '#eb6834'
INK = '#000000'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def fig1():
    huc = gpd.read_file(f'{D}/domain_huc8_iowa.geojson').to_crs(5070)
    ia = gpd.read_file(f'{D}/iowa_state.geojson').to_crs(5070)
    chips = gpd.read_file(f'{D}/hls_cdl_2022_chips_in_domain.geojson').to_crs(5070)
    huc['region'] = huc['huc8'].str[:2]
    fig, ax = plt.subplots(figsize=(11, 7.4))
    for reg, col in (('07', BLUE), ('10', ORANGE)):
        sub = huc[huc.region == reg]
        sub.plot(ax=ax, facecolor=col, alpha=0.30, edgecolor='none')
        sub.boundary.plot(ax=ax, color='white', linewidth=1.4)
        sub.boundary.plot(ax=ax, color='#5a5a5a', linewidth=0.5)
    if GPKG:
        try:
            b = gpd.read_file(GPKG).to_crs(5070)
            b = b[b['name'].isin(['Des Moines River', 'Cedar River', 'Raccoon River', 'Iowa River'])]
            b.boundary.plot(ax=ax, color=INK, linewidth=1.5, linestyle=(0, (4, 2)))
            lab = {'Des Moines River': (0, 20e3), 'Cedar River': (0, 25e3),
                   'Raccoon River': (0, 0), 'Iowa River': (0, 0)}
            for _, r in b.iterrows():
                c = r.geometry.centroid
                dx, dy = lab.get(r['name'], (0, 0))
                ax.annotate(r['name'].replace(' River', ''), (c.x + dx, c.y + dy), ha='center', va='center',
                            fontsize=11.5, color=INK, fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.75))
        except Exception as ex:  # pragma: no cover
            print('basins skipped:', ex)
    ia.boundary.plot(ax=ax, color=INK, linewidth=2.4)
    tr = chips[chips.split == 'train']
    va = chips[chips.split == 'validation']
    tr.plot(ax=ax, facecolor=INK, edgecolor=INK, linewidth=0.3)
    va.plot(ax=ax, facecolor='white', edgecolor=INK, linewidth=0.9)

    x0, y0, x1, y1 = huc.total_bounds
    ax.set_xlim(x0 - 25e3, x1 + 25e3)
    ax.set_ylim(y0 - 45e3, y1 + 20e3)
    ax.set_aspect('equal')
    ax.axis('off')
    # scale bar (100 km)
    sx, sy = x0 + 5e3, y0 - 28e3
    ax.plot([sx, sx + 100e3], [sy, sy], color=INK, lw=3, solid_capstyle='butt')
    ax.text(sx + 50e3, sy + 9e3, '100 km', ha='center', va='bottom', fontsize=12)
    # north arrow
    nx, ny = x1 + 5e3, y1 - 40e3
    ax.annotate('', xy=(nx, ny + 38e3), xytext=(nx, ny), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.8))
    ax.text(nx, ny + 44e3, 'N', ha='center', va='bottom', fontsize=13, fontweight='bold')
    handles = [
        Patch(facecolor=BLUE, alpha=0.30, edgecolor='#5a5a5a', label='Upper Mississippi region, 35 subbasins'),
        Patch(facecolor=ORANGE, alpha=0.30, edgecolor='#5a5a5a', label='Missouri region, 22 subbasins'),
        Line2D([0], [0], color=INK, lw=2.4, label='State of Iowa'),
        Line2D([0], [0], color=INK, lw=1.5, linestyle=(0, (4, 2)), label='Basins upstream of water intakes'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor=INK, markeredgecolor=INK, markersize=7,
               label='Fine-tuning chips of 2022, training (163)'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='white', markeredgecolor=INK, markersize=7,
               label='Fine-tuning chips of 2022, validation (48)'),
    ]
    leg = ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.56, -0.10), ncol=2, frameon=False,
                    fontsize=11.5, handlelength=2.2, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.12)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/Fig01_study_domain.{ext}', dpi=300)
    plt.close(fig)


def box(ax, x, y, w, h, title, lines=(), fc='#f2f2f2', ec=INK, tsize=13, lsize=11.5, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.12', fc=fc, ec=ec, lw=1.3))
    if lines:
        ax.text(x + w / 2, y + h - 0.16, title, ha='center', va='top', fontsize=tsize,
                fontweight='bold' if bold else 'normal', color=INK)
        ax.text(x + w / 2, y + h - 0.60, '\n'.join(lines), ha='center', va='top', fontsize=lsize, color=INK,
                linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=tsize,
                fontweight='bold' if bold else 'normal', color=INK)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=16, lw=1.4, color=INK,
                                 shrinkA=0, shrinkB=0))


def fig2():
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')
    tint_b, tint_o, grey = '#dbe8f8', '#fbe3d8', '#f2f2f2'
    # row 1: inputs
    ax.text(0.25, 8.72, 'Inputs', fontsize=13, fontweight='bold', va='center')
    w = 2.85
    xs = [0.25, 3.35, 6.45, 9.55, 12.65]
    items = [('HLS imagery', ['2018 to 2025', 'three scenes per season']),
             ('Prithvi crop model', ['applied as released', '13 classes at 30 m']),
             ('Cropland Data Layer', ['benchmark', 'with confidence layer']),
             ('Acreage statistics', ['county level', 'NASS and FSA']),
             ('Analysis units', ['fields, counties', 'HUC12, HUC10, HUC8'])]
    for x, (t, l) in zip(xs, items):
        box(ax, x, 7.05, w, 1.4, t, l, fc=grey)
    # row 2: preparation
    box(ax, 0.25, 5.15, 5.95, 1.25, 'Annual maps for the domain', ['scene selection, mosaic, inference on a common 30 m grid'], fc=tint_b)
    box(ax, 6.45, 5.15, 9.05, 1.25, 'Harmonized references', ['class crosswalk, common grid, three reference subsets, three independence strata'], fc=tint_b)
    for x in (1.675, 4.775):
        arrow(ax, x, 7.05, x, 6.40)
    for x in (7.875, 10.975, 14.075):
        arrow(ax, x, 7.05, x, 6.40)
    # row 3: four analyses
    ax.text(0.25, 4.70, 'Evaluation', fontsize=13, fontweight='bold', va='center')
    w3 = 3.65
    xs3 = [0.25, 4.12, 7.99, 11.86]
    an = [('A  Pixel and field agreement', ['confusion matrices', 'by unit and year', 'accuracy, F1 and IoU', 'quantity and allocation error']),
          ('B  County acreage', ['mapped area against', 'reported planted area', 'for the model', 'and for the CDL']),
          ('C  Agreement across scales', ['crop fractions', 'from 30 m blocks to HUC8', 'error against', 'size of the unit']),
          ('D  Change and sequences', ['year-to-year change', 'of crop fractions', 'two-year transitions', 'eight-year rotation classes'])]
    for x, (t, l) in zip(xs3, an):
        box(ax, x, 2.3, w3, 2.1, t, l, fc=grey, tsize=12.5)
    arrow(ax, 3.225, 5.15, 2.075, 4.40)
    arrow(ax, 3.225, 5.15, 5.945, 4.40)
    arrow(ax, 10.975, 5.15, 9.815, 4.40)
    arrow(ax, 10.975, 5.15, 13.685, 4.40)
    # row 4: questions
    box(ax, 0.25, 0.35, 7.52, 1.45, 'Question 1  How accurate and how stable', ['across years, watersheds and observing conditions'], fc=tint_o)
    box(ax, 7.99, 0.35, 7.52, 1.45, 'Question 2  Is the variation of the landscape reproduced', ['watershed crop fractions, their change and crop sequences'], fc=tint_o)
    arrow(ax, 2.075, 2.3, 2.9, 1.80)
    arrow(ax, 5.945, 2.3, 5.1, 1.80)
    arrow(ax, 9.815, 2.3, 10.6, 1.80)
    arrow(ax, 13.685, 2.3, 12.9, 1.80)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/Fig02_evaluation_framework.{ext}', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    fig1()
    fig2()
    print('figures written to', OUT)
