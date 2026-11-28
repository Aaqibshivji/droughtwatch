"""Model features. Everything is computed from PAST information only (expanding windows), so no baseline
or label ever uses data from after the forecast date. Adds regional (neighbour / province / national) signals."""
import numpy as np, pandas as pd
from dw_config import *

MIN_YEARS = 5


def _piv_z(f, col):
    """Expanding z-score of a column vs the SAME calendar month in strictly earlier years."""
    piv = f.pivot_table(index=["adm2_code", "month"], columns="year", values=col)
    out = []
    for (c, m), r in piv.iterrows():
        v = r.values.astype(float); z = np.full(len(v), np.nan)
        for i in range(MIN_YEARS, len(v)):
            h = v[:i]; h = h[~np.isnan(h)]
            if len(h) >= MIN_YEARS and h.std() > 1e-9 and not np.isnan(v[i]): z[i] = np.clip((v[i] - h.mean()) / h.std(), -4, 4)
        out.append(pd.DataFrame({"adm2_code": c, "month": m, "year": r.index.values, f"{col}_z": z}))
    return f.merge(pd.concat(out), on=["adm2_code", "month", "year"], how="left")


def _vci_e(f):
    piv = f.pivot_table(index=["adm2_code", "month"], columns="year", values="ndvi"); rows = []
    for (c, m), r in piv.iterrows():
        v = r.values.astype(float); o = np.full(len(v), np.nan)
        cmin = np.fmin.accumulate(np.where(np.isnan(v), np.inf, v)); cmax = np.fmax.accumulate(np.where(np.isnan(v), -np.inf, v))
        n = np.cumsum(~np.isnan(v)); ok = (n >= MIN_YEARS) & ((cmax - cmin) > 0.02) & ~np.isnan(v)
        o[ok] = 100 * (v[ok] - cmin[ok]) / (cmax[ok] - cmin[ok]); rows.append(pd.DataFrame({"adm2_code": c, "month": m, "year": r.index.values, "vci_e": o}))
    return f.merge(pd.concat(rows), on=["adm2_code", "month", "year"], how="left")


def build(base, nbrs, k=5, idx=None):
    """base: cleaned district-month table with ndvi, lst_c, precip_mm, soil_moisture, temp_c, pet_mm, province, veg_frac, elev_mean."""
    f = base[["adm2_code", "district", "province", "date", "year", "month", "precip_mm", "temp_c", "soil_moisture", "pet_mm", "ndvi", "lst_c", "veg_frac", "elev_mean"]].copy()
    f = f.sort_values(["adm2_code", "date"]).reset_index(drop=True); g = f.groupby("adm2_code")
    for w in (3, 6, 12): f[f"precip_sum{w}"] = g["precip_mm"].transform(lambda s: s.rolling(w, min_periods=w).sum())
    f["wb3"] = (f.precip_mm - f.pet_mm); f["wb3"] = f.groupby("adm2_code")["wb3"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    f["soil3"] = g["soil_moisture"].transform(lambda s: s.rolling(3, min_periods=3).mean())
    f["ndvi3"] = g["ndvi"].transform(lambda s: s.rolling(3, min_periods=2).mean())
    f = _vci_e(f)
    tmp = f[["adm2_code", "month", "year", "ndvi3"]].rename(columns={"ndvi3": "ndvi"})
    f = f.merge(_vci_e(tmp)[["adm2_code", "month", "year", "vci_e"]].rename(columns={"vci_e": "vci3"}), on=["adm2_code", "month", "year"], how="left")
    for c in ["ndvi", "ndvi3", "precip_mm", "precip_sum3", "precip_sum6", "precip_sum12", "soil_moisture", "soil3", "temp_c", "pet_mm", "lst_c", "wb3"]: f = _piv_z(f, c)
    f = f.sort_values(["adm2_code", "date"]).reset_index(drop=True); g = f.groupby("adm2_code")
    for L in (1, 2, 3, 4, 5, 6): f[f"vci_lag{L}"] = g["vci_e"].shift(L)
    f["vci_mean3"] = g["vci_e"].transform(lambda s: s.rolling(3, min_periods=3).mean()); f["vci_min6"] = g["vci_e"].transform(lambda s: s.rolling(6, min_periods=6).min())
    f["vci_trend3"] = f.vci_e - f.vci_lag3
    # longer memory (helps the 4-6 month leads): vegetation 9 and 12 months ago, 6/12-month vegetation means, older rainfall and soil moisture anomalies
    f["vci_lag9"] = g["vci_e"].shift(9); f["vci_lag12"] = g["vci_e"].shift(12)
    f["vci_mean6"] = g["vci_e"].transform(lambda s: s.rolling(6, min_periods=6).mean()); f["vci_mean12"] = g["vci_e"].transform(lambda s: s.rolling(12, min_periods=12).mean())
    for c_ in ["precip_sum12_z", "precip_sum6_z", "soil3_z"]: f[f"{c_}_lag3"] = g[c_].shift(3)
    for L in (1, 2, 3):
        for c in ["ndvi_z", "precip_mm_z", "soil_moisture_z"]: f[f"{c}_lag{L}"] = g[c].shift(L)
    f["dr"] = (f.vci_e < DROUGHT_VCI).astype(float); f.loc[f.vci_e.isna(), "dr"] = np.nan
    f["dr3"] = (f.vci3 < DROUGHT_VCI).astype(float); f.loc[f.vci3.isna(), "dr3"] = np.nan   # MAIN LABEL: smoothed (3-month) drought
    # seasonal climatology of drought: share of EARLIER years in drought for the same district and calendar month (no current-year information)
    pv = f.pivot_table(index=["adm2_code", "month"], columns="year", values="dr3"); crow = []
    for (c_, m_), r_ in pv.iterrows():
        v_ = r_.values.astype(float); o_ = np.full(len(v_), np.nan)
        for i_ in range(3, len(v_)):
            h_ = v_[:i_]; h_ = h_[~np.isnan(h_)]
            if len(h_) >= 3: o_[i_] = h_.mean()
        crow.append(pd.DataFrame({"adm2_code": c_, "month": m_, "year": r_.index.values, "clim_freq": o_}))
    f = f.merge(pd.concat(crow), on=["adm2_code", "month", "year"], how="left").sort_values(["adm2_code", "date"]).reset_index(drop=True); g = f.groupby("adm2_code")
    f["district_hist_freq"] = g["dr"].transform(lambda s: s.shift(1).expanding(min_periods=12).mean())
    # ---- regional signals (use only information at date t)
    wide = f.pivot(index="date", columns="adm2_code", values="vci_e")
    nb = pd.DataFrame({c: wide[list(nbrs[c])].mean(axis=1) for c in wide.columns}); nb.columns.name = "adm2_code"; nb.index.name = "date"; nb = nb.stack().rename("nbr_vci").reset_index()
    f = f.merge(nb, on=["date", "adm2_code"], how="left")
    prov = f.groupby(["date", "province"]).agg(prov_vci=("vci_e", "mean"), prov_dfrac=("dr", "mean")).reset_index(); f = f.merge(prov, on=["date", "province"], how="left")
    nat = f.groupby("date").agg(nat_vci=("vci_e", "mean"), nat_dfrac=("dr", "mean"), nat_ndvi_z=("ndvi_z", "mean"), nat_pz=("precip_sum3_z", "mean")).reset_index(); f = f.merge(nat, on="date", how="left")
    f = f.sort_values(["adm2_code", "date"]).reset_index(drop=True); g = f.groupby("adm2_code")
    for c in ["nbr_vci", "prov_vci", "prov_dfrac", "nat_dfrac"]: f[f"{c}_lag1"] = g[c].shift(1)
    f["nat_dfrac_12"] = g["nat_dfrac"].transform(lambda s: s.rolling(12, min_periods=6).mean())
    if idx is not None:                      # optional climate indices (ENSO ONI, Indian Ocean Dipole DMI), lagged so only already-published values are used
        for col in [c for c in ("oni", "dmi") if c in idx.columns]:
            for L in (1, 4):
                t_ = idx[["date", col]].dropna().copy(); t_["date"] = t_["date"] + pd.DateOffset(months=L); f = f.merge(t_.rename(columns={col: f"{col}_l{L}"}), on="date", how="left")
        f = f.sort_values(["adm2_code", "date"]).reset_index(drop=True)
    f["month_sin"] = np.sin(2 * np.pi * f.month / 12); f["month_cos"] = np.cos(2 * np.pi * f.month / 12); f["is_sindh"] = f.province.str.lower().str.startswith("sind").astype(int)
    return f


LOCAL = (["vci_e", "vci_lag1", "vci_lag2", "vci_lag3", "vci_lag4", "vci_lag5", "vci_lag6", "vci_mean3", "vci_min6", "vci_trend3",
          "ndvi_z", "ndvi3_z", "ndvi_z_lag1", "ndvi_z_lag2", "ndvi_z_lag3",
          "precip_mm_z", "precip_sum3_z", "precip_sum6_z", "precip_sum12_z", "precip_mm_z_lag1", "precip_mm_z_lag2", "precip_mm_z_lag3",
          "soil_moisture_z", "soil3_z", "soil_moisture_z_lag1", "soil_moisture_z_lag2", "soil_moisture_z_lag3", "temp_c_z", "pet_mm_z", "lst_c_z", "wb3_z",
          "month_sin", "month_cos", "is_sindh", "veg_frac", "elev_mean", "district_hist_freq",
          "vci_lag9", "vci_lag12", "vci_mean6", "vci_mean12", "precip_sum12_z_lag3", "precip_sum6_z_lag3", "soil3_z_lag3"])
REGIONAL = ["nbr_vci", "nbr_vci_lag1", "prov_vci", "prov_vci_lag1", "prov_dfrac", "prov_dfrac_lag1", "nat_vci", "nat_dfrac", "nat_dfrac_lag1", "nat_dfrac_12", "nat_ndvi_z", "nat_pz"]


EXTRA = ["vci_lag9", "vci_lag12", "vci_mean6", "vci_mean12", "precip_sum12_z_lag3", "precip_sum6_z_lag3", "soil3_z_lag3"]
FEATS = LOCAL + ["vci3"]
ERA5_PREFIX = ("soil_moisture", "soil3", "temp_c", "pet_mm", "wb3")      # inputs that come from ERA5-Land (released about 3 months late)


def model_features(f, use_era5=True):
    base = [c for c in FEATS if (use_era5 or not c.startswith(ERA5_PREFIX)) and (EXTRA_FEATURES or c not in EXTRA)]
    return base + [c for c in f.columns if c.startswith(("oni_l", "dmi_l"))]


def neighbour_map(codes, geojson_path, k=5):
    import geopandas as gpd
    g = gpd.read_file(geojson_path).rename(columns={"ADM2_CODE": "adm2_code"}); g = g[g.adm2_code.isin(codes)].reset_index(drop=True)
    g = g.to_crs(32642) if g.crs is not None else g
    c = g.geometry.centroid; xy = np.c_[c.x, c.y]; ids = g.adm2_code.values
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
    return {ids[i]: ids[np.argsort(d[i])[:k]] for i in range(len(ids))}


def add_clim_target(f, horizons, min_years=3):
    """clim_h{h}: share of EARLIER years (before the target year) that were in drought (dr3) in the same district and calendar month as the month h ahead.
    For h <= 11 the month of the previous year is already observed at the forecast date, so nothing from the future is used. Works for target months beyond the data."""
    if max(horizons) > 11: raise SystemExit("clim_target needs leads <= 11 months (otherwise it would use unobserved data)")
    pv = f.pivot_table(index=["adm2_code", "month"], columns="year", values="dr3")
    ys = list(range(int(f.year.min()), int(f.year.max()) + 3)); v = pv.reindex(columns=ys)
    ps, pn = v.fillna(0).cumsum(axis=1).shift(1, axis=1), v.notna().cumsum(axis=1).shift(1, axis=1)
    ct = (ps / pn.where(pn >= min_years)).stack().rename("c").reset_index()
    for h in horizons:
        t = f["date"] + pd.DateOffset(months=h)
        k = pd.DataFrame({"adm2_code": f.adm2_code.values, "month": t.dt.month.values, "year": t.dt.year.values})
        f[f"clim_h{h}"] = k.merge(ct, on=["adm2_code", "month", "year"], how="left")["c"].values
    return f