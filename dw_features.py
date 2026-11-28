"""Loading and cleaning of the district-month table (range checks, short-gap interpolation, climatology fill)."""
import glob, os
import numpy as np, pandas as pd
from scipy import stats
from dw_config import *

NUM = ["precip_mm", "temp_c", "soil_moisture", "pet_mm", "ndvi", "lst_c"]
RANGES = {"precip_mm": (0, 1500), "temp_c": (-20, 55), "soil_moisture": (0, 1),
          "pet_mm": (0, 700), "ndvi": (-0.2, 1.0), "lst_c": (-30, 80)}


def load_raw(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "dw_*.csv")))
    if not files:
        raise SystemExit(f"No dw_*.csv in {raw_dir}. Run 01_gee_export.py first.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.rename(columns={"ADM2_CODE": "adm2_code", "ADM2_NAME": "district", "ADM1_NAME": "province"})
    df["date"] = pd.to_datetime(df["date"])
    if "precip_era5_mm" not in df.columns: df["precip_era5_mm"] = np.nan      # older downloads: re-run 01_gee_export.py --refresh-from 2001 to add it
    st = os.path.join(raw_dir, "districts_static.csv")
    if os.path.exists(st):
        s = pd.read_csv(st).rename(columns={"ADM2_CODE": "adm2_code"})
        df = df.merge(s, on="adm2_code", how="left")
    else:
        df["veg_frac"], df["elev_mean"] = np.nan, np.nan
    n0 = len(df)
    df = df.drop_duplicates(["adm2_code", "date"]).sort_values(["adm2_code", "date"]).reset_index(drop=True)
    info = {"rows_raw": int(n0), "duplicates_dropped": int(n0 - len(df))}
    return df, info


def clean(df):
    """Range checks -> NaN, short-gap interpolation, train-climatology fill, drop empty districts."""
    rep = {}
    df = df.copy()
    for c, (lo, hi) in RANGES.items():
        bad = ((df[c] < lo) | (df[c] > hi)).sum()
        df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
        rep[c] = {"out_of_range": int(bad)}
    for c in NUM:
        rep[c]["missing_before"] = int(df[c].isna().sum())
        rep[c]["missing_pct_before"] = round(100 * df[c].isna().mean(), 2)
    # drop districts whose vegetated area gave (almost) no NDVI
    miss = df.groupby("adm2_code")["ndvi"].apply(lambda s: s.isna().mean())
    drop = miss[miss > 0.5].index
    dropped_names = df[df.adm2_code.isin(drop)]["district"].unique().tolist()
    df = df[~df.adm2_code.isin(drop)].copy()
    g = df.groupby("adm2_code")
    for c in NUM:
        df[c] = g[c].transform(lambda s: s.interpolate(limit=2, limit_area="inside"))
    df["month"] = df.date.dt.month
    df["year"] = df.date.dt.year
    tr = df[df.year <= TRAIN_END]
    for c in NUM:                                   # remaining INTERIOR gaps: district x calendar-month median of early years
        valid = df[c].notna()
        later_valid = valid[::-1].groupby(df.adm2_code[::-1]).cummax()[::-1]      # True if any valid value at or after this row
        tail = ~later_valid.astype(bool)                                            # months after the last observation (data not yet released): stay missing
        clim = tr.groupby(["adm2_code", "month"])[c].median().rename("_clim")
        df = df.merge(clim, on=["adm2_code", "month"], how="left")
        fill = df[c].isna() & ~tail.values
        df.loc[fill, c] = df.loc[fill, "_clim"]; df = df.drop(columns="_clim")
        rep[c]["missing_after"] = int(df[c].isna().sum()); rep[c]["tail_missing"] = int(tail.sum())
    df = df.reset_index(drop=True)
    return df, {"per_variable": rep, "districts_dropped": dropped_names, "precip_tail_fill": fill_recent_rainfall(df)}


def fill_recent_rainfall(df):
    """CHIRPS rainfall of the newest month(s) is often not released although NDVI/ERA5 already are, which would stall the forecast origin.
    Those months get ERA5-Land rainfall rescaled to CHIRPS (district ratio from training years); if ERA5 rainfall is unavailable the district's
    training-years median for that calendar month is used. Only months up to the latest NDVI month are filled. Returns a report dict."""
    last = df.loc[df.ndvi.notna(), "date"].max(); gap = df.precip_mm.isna() & (df.date <= last)
    if not gap.any(): return {"months": [], "method": "none"}
    tr = df[(df.year <= TRAIN_END) & df.precip_mm.notna() & (df.precip_era5_mm > 1)]
    ratio = (tr.precip_mm / tr.precip_era5_mm).groupby(tr.adm2_code).median().clip(0.2, 5) if len(tr) else pd.Series(dtype=float)
    clim = df[df.year <= TRAIN_END].groupby(["adm2_code", "month"])["precip_mm"].median()
    r = df.adm2_code.map(ratio); era = df.precip_era5_mm * r
    cm = pd.Series(list(zip(df.adm2_code, df.month)), index=df.index).map(clim)
    use_era = gap & era.notna(); use_clim = gap & ~era.notna() & cm.notna()
    df.loc[use_era, "precip_mm"] = era[use_era]; df.loc[use_clim, "precip_mm"] = cm[use_clim]
    months = sorted(df.loc[gap, "date"].dt.strftime("%Y-%m").unique())
    return {"months": months, "method": "ERA5-Land rainfall rescaled to CHIRPS" if use_era.any() and not use_clim.any() else ("district-month climatology" if not use_era.any() else "mixed (ERA5 rescaled / climatology)"),
            "cells_era5": int(use_era.sum()), "cells_climatology": int(use_clim.sum())}