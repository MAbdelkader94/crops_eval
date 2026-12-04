"""Step 8. Factors that control the agreement at HUC12 scale.

Response variables, one row per HUC12 unit and year (unseen years, subset R1):
  F1 of corn, F1 of soybean (legend L3) and absolute error of the row crop fraction
Explanatory variables
  built in     bench_cdl_10m, landscape_rowcrop_fraction, landscape_log_area, season_year
  optional     any CSV in <work>/tables/predictors/ with a column huc12 (and year when the variable changes
               with time). Name the columns with a prefix that gives the group:
               landscape_ (field size, edge density, diversity, ecoregion code), obs_ (day of year of the
               three scenes, days between scenes, number of dates, share of clear pixels), season_
               (planting progress), bench_ (mean CDL confidence)
Model: gradient boosted regression trees, cross-validation with HUC8 units as blocks, permutation
importance by variable and by group, partial dependence of the most important variables.
Outputs: drivers_table.csv, drivers_importance.csv, drivers_groups.csv, drivers_pd.csv, drivers_skill.csv

    python scripts/08_drivers.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402


def build_table(cfg):
    tables = cfg.path("tables")
    C = pd.read_csv(tables / "metrics_class.csv", dtype={"unit": str})
    C = C[(C.level == "huc12") & (C.subset == "R1") & (C.stratum == "S3") & (C.legend == "L3")]
    f1 = C[C["class"].isin(["Corn", "Soybean"])].pivot_table(index=["unit", "year"], columns="class", values="F1")
    f1.columns = [f"F1_{c.lower()}" for c in f1.columns]
    U = pd.read_csv(tables / "fractions_units.csv", dtype={"unit": str})
    U = U[(U.level == "huc12") & (U["class"] == "Row crop")].set_index(["unit", "year"])
    T = f1.join(U[["f_map", "f_ref", "area_km2"]], how="inner").reset_index().rename(columns={"unit": "huc12"})
    T["abs_err_rowcrop"] = (T.f_map - T.f_ref).abs() * 100
    T["landscape_rowcrop_fraction"] = T.f_ref
    T["landscape_log_area"] = np.log10(T.area_km2)
    T["season_year"] = T.year
    T["bench_cdl_10m"] = (T.year >= 2024).astype(int)
    T["huc8"] = T.huc12.str[:8]
    pdir = cfg.path("inputs", "predictors")          # shared by all map products
    if pdir.exists():
        for f in sorted(pdir.glob("*.csv")):
            p = pd.read_csv(f, dtype={"huc12": str})
            on = ["huc12", "year"] if "year" in p.columns else ["huc12"]
            T = T.merge(p, on=on, how="left")
            print("   added predictors from", f.name)
    T.drop(columns=["f_map", "f_ref"]).to_csv(tables / "drivers_table.csv", index=False)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    tables = cfg.path("tables")
    T = build_table(cfg)
    preds = [c for c in T.columns if c.split("_")[0] in ("landscape", "obs", "season", "bench")]
    imp, groups, pds, skill = [], [], [], []
    for target in ("F1_corn", "F1_soybean", "abs_err_rowcrop"):
        d = T.dropna(subset=[target])
        if len(d) < 50 or d.huc8.nunique() < 3:
            print("   too few rows for", target)
            continue
        X, y, g = d[preds].to_numpy(dtype=float), d[target].to_numpy(dtype=float), d.huc8.to_numpy()
        cv = GroupKFold(n_splits=min(5, d.huc8.nunique()))
        yhat = np.full(len(y), np.nan)
        pim = np.zeros((cv.get_n_splits(), len(preds)))
        for k, (tr, te) in enumerate(cv.split(X, y, g)):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, random_state=0).fit(X[tr], y[tr])
            yhat[te] = m.predict(X[te])
            pim[k] = permutation_importance(m, X[te], y[te], n_repeats=5, random_state=0, scoring="r2").importances_mean
        skill.append(dict(target=target, n=len(y), cv_r2=r2_score(y, yhat), units=d.huc12.nunique()))
        mean = pim.mean(0)
        for p, v in zip(preds, mean):
            imp.append(dict(target=target, variable=p, group=p.split("_")[0], importance=v))
        for grp in sorted(set(p.split("_")[0] for p in preds)):
            groups.append(dict(target=target, group=grp, importance=float(sum(v for p, v in zip(preds, mean) if p.startswith(grp + "_")))))
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, random_state=0).fit(X, y)
        for j in np.argsort(mean)[::-1][:4]:
            pd_ = partial_dependence(m, X, [int(j)], grid_resolution=25, kind="average")
            for xv, yv in zip(pd_["grid_values"][0], pd_["average"][0]):
                pds.append(dict(target=target, variable=preds[j], x=xv, y=yv))
    for name, rows in (("drivers_importance", imp), ("drivers_groups", groups), ("drivers_pd", pds), ("drivers_skill", skill)):
        pd.DataFrame(rows).to_csv(tables / f"{name}.csv", index=False, float_format="%.5f")
    print(pd.DataFrame(skill).to_string(index=False))


if __name__ == "__main__":
    main()
