"""Step 9. Figures of the paper, drawn from the tables of steps 3 to 8.

Each function writes one figure as PNG (300 dpi) and PDF in <work>/figures/. A figure is skipped
with a message when its input tables do not exist yet.

    python scripts/09_figures.py                 # all figures that can be drawn
    python scripts/09_figures.py --only fig07    # one figure

Style: black text, large fonts (readable on a slide), no chart junk.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config, metrics  # noqa: E402

INK = "#000000"
CORN, SOY, OTHER = "#c98500", "#008300", "#8a8a8a"
MODEL, BENCH = "#2a78d6", "#eb6834"
CROPC = {"Corn": CORN, "Soybean": SOY, "Row crop": "#444444"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dddddd",
    "grid.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
})


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.t = cfg.path("tables")
        self.out = cfg.path("figures", mkdir=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.unseen = [y for y in cfg["years"] if y != cfg["train_year"]]

    def csv(self, name, **kw):
        return pd.read_csv(self.t / name, **kw)

    def save(self, fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(self.out / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print("   wrote", name)


# ------------------------------------------------------------------ Fig. 3
def fig03_map_comparison(c, year=None, step=None):
    """CDL, Prithvi map and their agreement for one year (whole domain, decimated)."""
    import rasterio
    from matplotlib.colors import ListedColormap
    year = year or c.unseen[-1]
    pp, rp = c.cfg.path("pred", f"map13_{year}.tif"), c.cfg.path("ref", f"cdl13_{year}.tif")
    with rasterio.open(pp) as P, rasterio.open(rp) as R:
        step = step or max(1, max(P.width, P.height) // 1500)
        p = P.read(1)[::step, ::step]
        r = R.read(1)[::step, ::step]
    l3 = np.zeros(14, dtype=np.uint8)
    l3[1:] = 3
    l3[3], l3[4] = 1, 2
    p3, r3 = l3[p], l3[r]
    cm3 = ListedColormap(["#ffffff", CORN, SOY, "#d9d9d9"])
    agree = np.zeros(p3.shape, dtype=np.uint8)
    ok = (p3 > 0) & (r3 > 0)
    agree[ok & (p3 == r3)] = 1
    agree[ok & (p3 != r3) & (p3 < 3) & (r3 < 3)] = 2            # corn and soybean swapped
    agree[ok & (p3 != r3) & ((p3 == 3) != (r3 == 3))] = 3       # row crop against other
    cma = ListedColormap(["#ffffff", "#d9d9d9", "#6250d6", "#e34948"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, img, cm, title, vmax in ((axes[0], r3, cm3, f"Cropland Data Layer {year}", 3), (axes[1], p3, cm3, f"Prithvi map {year}", 3),
                                     (axes[2], agree, cma, "Agreement", 3)):
        ax.imshow(img, cmap=cm, vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=CORN, label="Corn"), Patch(color=SOY, label="Soybean"), Patch(color="#d9d9d9", label="Other")],
                   loc="lower left", ncol=3, bbox_to_anchor=(0, -0.12))
    axes[2].legend(handles=[Patch(color="#d9d9d9", label="Agree"), Patch(color="#6250d6", label="Corn and soybean swapped"),
                            Patch(color="#e34948", label="Row crop against other")], loc="lower left", ncol=1, bbox_to_anchor=(0, -0.22))
    c.save(fig, "Fig03_map_comparison")


# ------------------------------------------------------------------ Fig. 4
def fig04_class_metrics(c):
    C = c.csv("metrics_class.csv")
    d = C[(C.level == "domain") & (C.subset == "R1") & (C.stratum == "S3") & (C.legend == "L13")]
    names = {str(k): v for k, v in c.cfg["classes"].items()}
    d = d.assign(name=d["class"].astype(str).map(names))
    order = d.groupby("name")["p_ref"].mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = np.arange(len(order))
    for k, (m, mk, col) in enumerate((("UA", "o", MODEL), ("PA", "s", BENCH), ("F1", "D", INK))):
        g = d.groupby("name")[m]
        mean, lo, hi = g.mean().reindex(order), g.min().reindex(order), g.max().reindex(order)
        ax.errorbar(x + (k - 1) * 0.22, mean, yerr=[mean - lo, hi - mean], fmt=mk, color=col, ms=7, capsize=3, lw=1.2,
                    label={"UA": "User's accuracy", "PA": "Producer's accuracy", "F1": "F1"}[m])
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Agreement with the CDL")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    c.save(fig, "Fig04_class_metrics")


# ------------------------------------------------------------------ Fig. 5
def fig05_f1_maps(c):
    import geopandas as gpd
    C = c.csv("metrics_class.csv", dtype={"unit": str})
    d = C[(C.level == "huc12") & (C.subset == "R1") & (C.stratum == "S3") & (C.legend == "L3")]
    f = d[d["class"].isin(["Corn", "Soybean"])].groupby(["unit", "class"])["F1"].mean().unstack()
    data = Path(c.cfg["paths"]["data"])
    g = gpd.read_file(data / "units_huc12.geojson").to_crs(5070).merge(f, left_on="huc12", right_index=True, how="left")
    h8 = gpd.read_file(data / "domain_huc8_iowa.geojson").to_crs(5070)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, crop in zip(axes, ("Corn", "Soybean")):
        g.plot(column=crop, ax=ax, cmap="Blues", vmin=0.3, vmax=1.0, linewidth=0, missing_kwds={"color": "#eeeeee"})
        h8.boundary.plot(ax=ax, color=INK, linewidth=0.5)
        ax.set_title(f"F1 of {crop.lower()}")
        ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap="Blues", norm=plt.Normalize(0.3, 1.0))
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.04, pad=0.03, shrink=0.5)
    cb.set_label("Mean F1 over the unseen years")
    c.save(fig, "Fig05_f1_maps")


# ------------------------------------------------------------------ Fig. 6
def fig06_f1_by_region(c):
    C = c.csv("metrics_class.csv", dtype={"unit": str})
    d = C[(C.level == "huc12") & (C.subset == "R1") & (C.stratum == "S3") & (C.legend == "L3") & (C["class"].isin(["Corn", "Soybean"]))]
    d = d.groupby(["unit", "class"])["F1"].mean().reset_index()
    d["region"] = d.unit.str[:4]
    regs = sorted(d.region.unique())
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for k, (crop, col) in enumerate((("Corn", CORN), ("Soybean", SOY))):
        vals = [d[(d.region == r) & (d["class"] == crop)]["F1"].dropna().to_numpy() for r in regs]
        pos = np.arange(len(regs)) + (k - 0.5) * 0.36
        bp = ax.boxplot(vals, positions=pos, widths=0.3, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.4))
        for b in bp["boxes"]:
            b.set(facecolor=col, alpha=0.75, edgecolor=INK)
        ax.plot([], [], "s", color=col, ms=10, label=crop)
    ax.set_xticks(np.arange(len(regs)))
    ax.set_xticklabels(regs)
    ax.set_xlabel("Hydrologic subregion (first four digits of the hydrologic unit code)")
    ax.set_ylabel("F1 of HUC12 units")
    ax.legend(ncol=2, loc="lower left")
    c.save(fig, "Fig06_f1_by_region")


# ------------------------------------------------------------------ Fig. 7
def fig07_f1_by_year(c):
    C = c.csv("metrics_class.csv")
    d = C[(C.level == "domain") & (C.legend == "L3") & (C["class"].isin(["Corn", "Soybean"]))]
    bs = c.csv("bootstrap_domain.csv") if (c.t / "bootstrap_domain.csv").exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    ax = axes[0]
    for crop, col in (("Corn", CORN), ("Soybean", SOY)):
        g = d[(d["class"] == crop) & (d.subset == "R1")]
        main = g[g.stratum.isin(["S3", "S2"])].sort_values("year")
        ax.plot(main.year, main.F1, "-o", color=col, lw=2, ms=7, label=crop)
        if bs is not None:
            b = bs[(bs.metric == f"F1_{crop.lower()}") & (bs.stratum.isin(["S3", "S2"]))].sort_values("year")
            ax.fill_between(b.year, b.lo, b.hi, color=col, alpha=0.18, lw=0)
        for st, mk, lab in (("S1", "*", "training chips"), ("V", "^", "validation chips")):
            s = g[g.stratum == st]
            if len(s):
                ax.plot(s.year, s.F1, mk, color=col, ms=14 if mk == "*" else 9, mec=INK, mew=0.8)
    ax.plot([], [], "*", color="#bbbbbb", mec=INK, ms=14, label="Training chips of 2022")
    ax.plot([], [], "^", color="#bbbbbb", mec=INK, ms=9, label="Validation chips of 2022")
    if c.cfg.get("train_year") is not None:
        ax.axvline(c.cfg["train_year"], color=INK, lw=0.8, ls=":")
    ax.set_xlabel("Year")
    ax.set_ylabel("F1 against the CDL")
    ax.set_title("All pixels")
    ax.legend(loc="best")
    ax = axes[1]
    for sub, ls in (("R1", "-"), ("R2", "--"), ("R3", ":")):
        for crop, col in (("Corn", CORN), ("Soybean", SOY)):
            g = d[(d["class"] == crop) & (d.subset == sub) & (d.stratum.isin(["S3", "S2"]))].sort_values("year")
            if len(g):
                ax.plot(g.year, g.F1, ls, color=col, lw=2)
        ax.plot([], [], ls, color=INK, lw=2, label={"R1": "R1 all pixels", "R2": "R2 confident CDL pixels", "R3": "R3 field interiors"}[sub])
    ax.set_xlabel("Year")
    ax.set_title("Reference subsets")
    ax.legend(loc="best")
    c.save(fig, "Fig07_f1_by_year")


# ------------------------------------------------------------------ Fig. 8
def fig08_drivers(c):
    G = c.csv("drivers_groups.csv")
    P = c.csv("drivers_pd.csv")
    fig = plt.figure(figsize=(15, 5.6))
    ax = fig.add_subplot(1, 3, 1)
    piv = G.pivot_table(index="group", columns="target", values="importance").reindex(columns=["F1_corn", "F1_soybean"]).fillna(0)
    y = np.arange(len(piv))
    ax.barh(y - 0.2, piv["F1_corn"], 0.38, color=CORN, label="Corn")
    ax.barh(y + 0.2, piv["F1_soybean"], 0.38, color=SOY, label="Soybean")
    ax.set_yticks(y)
    ax.set_yticklabels([{"landscape": "Landscape", "obs": "Observation", "season": "Season", "bench": "Benchmark"}.get(g, g) for g in piv.index])
    ax.set_xlabel("Permutation importance (loss of R2)")
    ax.legend()
    top = P[P.target == "F1_corn"]["variable"].drop_duplicates().tolist()[:4]
    for k, v in enumerate(top):
        ax = fig.add_subplot(2, 3, (2, 3, 5, 6)[k])
        for tgt, col in (("F1_corn", CORN), ("F1_soybean", SOY)):
            d = P[(P.target == tgt) & (P.variable == v)]
            if len(d):
                ax.plot(d.x, d.y, color=col, lw=2)
        ax.set_xlabel(v.split("_", 1)[1].replace("_", " "))
        ax.set_ylabel("F1")
    fig.tight_layout()
    c.save(fig, "Fig08_drivers")


# ------------------------------------------------------------------ Fig. 9
def fig09_fraction_scatter(c):
    U = c.csv("fractions_units.csv", dtype={"unit": str})
    U = U[U.year.isin(c.unseen)]
    levels, crops = ["huc12", "huc10", "huc8"], ["Corn", "Soybean", "Row crop"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 12.5), sharex=True, sharey=True)
    for i, lv in enumerate(levels):
        for j, cr in enumerate(crops):
            ax = axes[i, j]
            d = U[(U.level == lv) & (U["class"] == cr)]
            ax.plot([0, 100], [0, 100], color=INK, lw=0.8)
            ax.scatter(d.f_ref * 100, d.f_map * 100, s=6 if lv == "huc12" else 16, color=CROPC[cr], alpha=0.35 if lv == "huc12" else 0.7, lw=0)
            s = metrics.fraction_errors(d.f_map, d.f_ref)
            ax.text(0.04, 0.96, f"bias {s['bias']:+.1f}\nRMSE {s['rmse']:.1f}\nR2 {s['r2']:.2f}", transform=ax.transAxes, va="top", fontsize=12)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(cr)
            if j == 0:
                ax.set_ylabel(f"{lv.upper()}\nPrithvi map (%)")
            if i == 2:
                ax.set_xlabel("Cropland Data Layer (%)")
    fig.tight_layout()
    c.save(fig, "Fig09_fraction_scatter")


# ------------------------------------------------------------------ Fig. 10
def fig10_error_scaling(c):
    T = c.csv("table5_scales.csv")
    fig, ax = plt.subplots(figsize=(10, 6))
    for cr in ("Corn", "Soybean", "Row crop"):
        d = T[T["class"] == cr].sort_values("area_km2")
        b, u = d[d.kind == "block"], d[d.kind == "unit"]
        ax.plot(b.area_km2, b.rmse, "-o", color=CROPC[cr], lw=2, ms=6, label=cr)
        ax.plot(u.area_km2, u.rmse, "s", color=CROPC[cr], ms=10, mec=INK, mew=0.8)
        if cr == "Row crop":
            for _, r in u.iterrows():
                ax.annotate(str(r["scale"]).upper() if str(r["scale"]).startswith("huc") else str(r["scale"]).capitalize(),
                            (r.area_km2, r.rmse), textcoords="offset points", xytext=(6, 8), fontsize=12)
    b = T[(T["class"] == "Row crop") & (T.kind == "block")].sort_values("area_km2")
    if len(b):
        a0, e0 = b.area_km2.iloc[0], b.rmse.iloc[0]
        xs = np.array([a0, T.area_km2.max()])
        ax.plot(xs, e0 * np.sqrt(a0 / xs), color=INK, lw=1, ls="--", label="Independent pixel errors")
    ax.axhline(c.cfg["thresholds"]["fitness_rmse"], color=INK, lw=1, ls=":")
    ax.text(T.area_km2.max(), c.cfg["thresholds"]["fitness_rmse"] * 1.08, "fitness threshold", fontsize=12, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Area of the unit (km2)")
    ax.set_ylabel("RMSE of the crop fraction (percentage points)")
    ax.legend(loc="lower left")
    c.save(fig, "Fig10_error_scaling")


# ------------------------------------------------------------------ Fig. 11
def fig11_basin_series(c, units=None):
    """Annual corn and soybean fractions of selected units (default: the four largest HUC8 units)."""
    U = c.csv("fractions_units.csv", dtype={"unit": str})
    d = U[U.level == "huc8"]
    if units is None:
        units = d.groupby("unit")["area_km2"].mean().sort_values(ascending=False).index[:4].tolist()
    fig, axes = plt.subplots(1, len(units), figsize=(4.2 * len(units), 4.6), sharey=True)
    for ax, u in zip(np.atleast_1d(axes), units):
        for cr in ("Corn", "Soybean"):
            g = d[(d.unit == u) & (d["class"] == cr)].sort_values("year")
            ax.plot(g.year, g.f_ref * 100, "-", color=CROPC[cr], lw=2.2)
            ax.plot(g.year, g.f_map * 100, "--o", color=CROPC[cr], lw=1.6, ms=5)
        ax.set_title(u)
        ax.set_xlabel("Year")
    np.atleast_1d(axes)[0].set_ylabel("Share of the unit (%)")
    h = [plt.Line2D([], [], color=CORN, lw=2.2, label="Corn"), plt.Line2D([], [], color=SOY, lw=2.2, label="Soybean"),
         plt.Line2D([], [], color=INK, lw=2.2, label="CDL"), plt.Line2D([], [], color=INK, lw=1.6, ls="--", marker="o", label="Prithvi map")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    c.save(fig, "Fig11_basin_series")


# ------------------------------------------------------------------ Fig. 12
def fig12_change_sequences(c):
    U = c.csv("fractions_units.csv", dtype={"unit": str})
    d = U[(U.level == "huc12") & (U["class"] == "Corn")]
    w = d.pivot_table(index="unit", columns="year", values=["f_map", "f_ref"])
    years = sorted(w["f_map"].columns)
    dm = np.concatenate([(w["f_map"][b] - w["f_map"][a]).to_numpy() for a, b in zip(years[:-1], years[1:])]) * 100
    dr = np.concatenate([(w["f_ref"][b] - w["f_ref"][a]).to_numpy() for a, b in zip(years[:-1], years[1:])]) * 100
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    ax = axes[0]
    lim = np.nanpercentile(np.abs(np.r_[dm, dr]), 99.5) if len(dm) else 1
    ax.plot([-lim, lim], [-lim, lim], color=INK, lw=0.8)
    ax.scatter(dr, dm, s=5, color=CORN, alpha=0.3, lw=0)
    s = metrics.change_skill(dm / 100, dr / 100)
    ax.text(0.04, 0.96, f"r {s['r']:.2f}\nsignal to noise {s['snr']:.1f}", transform=ax.transAxes, va="top")
    ax.set_xlabel("Change of corn fraction, CDL (points)")
    ax.set_ylabel("Change of corn fraction, Prithvi (points)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax = axes[1]
    if (c.t / "transitions.parquet").exists():
        T = pd.read_parquet(c.t / "transitions.parquet")
        m = np.zeros((9, 9))
        np.add.at(m, (T.t_map.to_numpy(), T.t_ref.to_numpy()), T.n.to_numpy())
        agree = np.divide(np.diag(m), m.sum(0), out=np.full(9, np.nan), where=m.sum(0) > 0)
        n3 = ["corn", "soybean", "other"]
        labs = [f"{a} to {b}" for a in n3 for b in n3]
        ax.barh(np.arange(9), agree, color=[CORN, CORN, CORN, SOY, SOY, SOY, OTHER, OTHER, OTHER])
        ax.set_yticks(np.arange(9))
        ax.set_yticklabels(labs)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of CDL transitions found in the Prithvi maps")
    ax = axes[2]
    if (c.t / "rotation_summary.csv").exists():
        R = c.csv("rotation_summary.csv")
        y = np.arange(len(R))
        ax.barh(y - 0.2, R.share_cdl * 100, 0.38, color=BENCH, label="CDL")
        ax.barh(y + 0.2, R.share_map * 100, 0.38, color=MODEL, label="Prithvi map")
        ax.set_yticks(y)
        ax.set_yticklabels(R.rotation_class)
        ax.invert_yaxis()
        ax.set_xlabel("Share of the domain (%)")
        ax.legend(loc="lower right")
    fig.tight_layout()
    c.save(fig, "Fig12_change_sequences")


# ------------------------------------------------------------------ Fig. 13
def fig13_county_acreage(c):
    A = c.csv("county_acreage.csv", dtype={"GEOID": str})
    if "reported_ha" not in A.columns:
        print("   county_acreage.csv has no reported acreage yet")
        return
    A = A[A.source == A.source.iloc[0]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    for ax, crop in zip(axes, ("CORN", "SOYBEANS")):
        d = A[A.crop == crop]
        lim = max(d.reported_ha.max(), d.prithvi_ha.max(), d.cdl_ha.max()) / 1000 * 1.05
        ax.plot([0, lim], [0, lim], color=INK, lw=0.8)
        ax.scatter(d.reported_ha / 1000, d.cdl_ha / 1000, s=14, marker="s", color=BENCH, alpha=0.5, lw=0, label="CDL")
        ax.scatter(d.reported_ha / 1000, d.prithvi_ha / 1000, s=14, marker="o", color=MODEL, alpha=0.5, lw=0, label="Prithvi map")
        ax.set_title(crop.capitalize())
        ax.set_xlabel("Reported planted area (1000 ha)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Mapped area (1000 ha)")
    axes[0].legend(loc="upper left")
    c.save(fig, "Fig13_county_acreage")


FIGS = [fig03_map_comparison, fig04_class_metrics, fig05_f1_maps, fig06_f1_by_region, fig07_f1_by_year, fig08_drivers,
        fig09_fraction_scatter, fig10_error_scaling, fig11_basin_series, fig12_change_sequences, fig13_county_acreage]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--config")
    a = ap.parse_args()
    ctx = Ctx(config.load(a.config))
    for f in FIGS:
        if a.only and not f.__name__.startswith(a.only):
            continue
        try:
            f(ctx)
        except FileNotFoundError as ex:
            print(f"   {f.__name__} skipped, missing input: {Path(str(ex.filename)).name if ex.filename else ex}")
        except Exception as ex:  # noqa: BLE001
            print(f"   {f.__name__} failed: {type(ex).__name__}: {ex}")
