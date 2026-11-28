"""
STEP 1 - Download the district-month table from Google Earth Engine.

Usage (first time, a browser window opens for login):
    python 01_gee_export.py --project YOUR_GEE_CLOUD_PROJECT            # direct download (default)
    python 01_gee_export.py --project YOUR_GEE_CLOUD_PROJECT --mode drive   # if direct download times out

Outputs in data/raw/:  dw_<year>.csv (one per year), districts.geojson, districts_static.csv
Re-run it any time: only released months are exported, and the last two years are refreshed (ERA5-Land arrives ~3 months late).
Datasets (all public GEE collections):
  UCSB-CHG/CHIRPS/DAILY            rainfall (mm, monthly sum)
  ECMWF/ERA5_LAND/MONTHLY_AGGR     2 m temperature, soil moisture layer 1, potential evaporation, total precipitation (backup rainfall)
  MODIS/061/MOD13A2                NDVI (QA filtered)      -> vegetation condition
  MODIS/061/MOD11A2                daytime LST (QA filtered)
  MODIS/061/MCD12Q1                land cover, used to keep only vegetated pixels for NDVI/LST
  USGS/SRTMGL1_003                 elevation (static)
  FAO/GAUL/2015/level2             district boundaries
  NOAA ONI + DMI (text files)      ENSO and Indian Ocean Dipole -> data/external/climate_indices.csv (downloaded automatically)

MORE DATA (added): ERA5-Land total precipitation (precip_era5_mm) is exported for every month. CHIRPS rainfall for the newest month is
often not released yet; 02_pipeline.py then uses ERA5 rainfall (rescaled to CHIRPS per district) instead of leaving a hole, so the forecast
origin can move to the latest month (e.g. Oct/Nov) and the forecast can start in December.  FIRST RUN AFTER THIS UPDATE: re-download all
years once so history has the new column:   python 01_gee_export.py --project YOUR_PROJECT --refresh-from 2001
"""
import argparse, datetime as dt, json, os, time
import ee, pandas as pd
from dw_config import *

RAW = "data/raw"
COLS = ["ADM2_CODE", "ADM2_NAME", "ADM1_NAME", "date",
        "precip_mm", "temp_c", "soil_moisture", "pet_mm", "ndvi", "lst_c", "precip_era5_mm"]


def init(project):
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def districts():
    return (ee.FeatureCollection("FAO/GAUL/2015/level2")
            .filter(ee.Filter.eq("ADM0_NAME", "Pakistan"))
            .filter(ee.Filter.inList("ADM1_NAME", PROVINCES)))


def veg_mask():
    lc = (ee.ImageCollection("MODIS/061/MCD12Q1").filter(ee.Filter.calendarRange(2020, 2020, "year"))
          .first().select("LC_Type1"))
    return lc.remap(VEG_CLASSES, [1] * len(VEG_CLASSES), 0).eq(1)


def _masked(name):
    return ee.Image.constant(0).rename(name).updateMask(ee.Image.constant(0))


def latest(asset):
    """Date (python datetime) of the newest image in a collection."""
    return dt.datetime.utcfromtimestamp(ee.ImageCollection(asset).sort("system:time_start", False).first().get("system:time_start").getInfo() / 1000)


def month_image(year, month, vmask, ok):
    """ok: dict of python booleans saying which sources already have data for this month (so unreleased months stay empty)."""
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    if ok["chirps"]:
        precip = (ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(start, end).select("precipitation").sum().rename("precip_mm"))
    else:
        precip = _masked("precip_mm")
    if ok["era5"]:
        era = ee.Image(ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(start, end).first())
        temp = era.select("temperature_2m").subtract(273.15).rename("temp_c")
        soil = era.select("volumetric_soil_water_layer_1").rename("soil_moisture")
        pet = era.select("potential_evaporation_sum").abs().multiply(1000).rename("pet_mm")  # m -> mm, sign flipped
        p_era = era.select("total_precipitation_sum").multiply(1000).rename("precip_era5_mm")   # m -> mm (backup rainfall)
    else:
        temp, soil, pet, p_era = _masked("temp_c"), _masked("soil_moisture"), _masked("pet_mm"), _masked("precip_era5_mm")

    def ndvi_f(im):
        good = im.select("SummaryQA").lte(1)                      # 0 good, 1 marginal
        return im.select("NDVI").multiply(0.0001).updateMask(good)

    def lst_f(im):
        good = im.select("QC_Day").bitwiseAnd(3).lte(1)           # bits 0-1: 0 good, 1 other quality
        return im.select("LST_Day_1km").multiply(0.02).subtract(273.15).updateMask(good)
    if ok["modis"]:
        ndvi = (ee.ImageCollection("MODIS/061/MOD13A2").filterDate(start, end).map(ndvi_f).mean().updateMask(vmask).rename("ndvi"))
        lst = (ee.ImageCollection("MODIS/061/MOD11A2").filterDate(start, end).map(lst_f).mean().updateMask(vmask).rename("lst_c"))
    else:
        ndvi, lst = _masked("ndvi"), _masked("lst_c")
    return ee.Image.cat([precip, temp, soil, pet, ndvi, lst, p_era]).set("date", start.format("YYYY-MM-dd"))


def _add_date(img):
    return lambda f: f.set("date", img.get("date"))


def year_table(year, dist, vmask, months, availability):
    parts = []
    for m in months:
        img = month_image(year, m, vmask, availability[(year, m)])
        fc = img.reduceRegions(collection=dist, reducer=ee.Reducer.mean(), scale=1000, tileScale=4)
        parts.append(fc.map(_add_date(img)))
    return ee.FeatureCollection(parts).flatten().select(COLS, retainGeometry=False)


def month_availability():
    """Which months are complete and which sources have already released them (decides what gets exported)."""
    today = dt.datetime.utcnow()
    last = {"chirps": latest("UCSB-CHG/CHIRPS/DAILY"), "era5": latest("ECMWF/ERA5_LAND/MONTHLY_AGGR"),
            "modis": min(latest("MODIS/061/MOD13A2"), latest("MODIS/061/MOD11A2"))}
    print("Latest data in Earth Engine:", {k: v.strftime("%Y-%m-%d") for k, v in last.items()})
    av, months = {}, {}
    for y in range(START_YEAR, END_YEAR + 1):
        months[y] = []
        for m in range(1, 13):
            start = dt.datetime(y, m, 1); nxt = dt.datetime(y + (m == 12), m % 12 + 1, 1)
            if nxt > today: continue                                   # month not finished yet
            ok = {"chirps": last["chirps"] >= nxt - dt.timedelta(days=1), "era5": last["era5"] >= start, "modis": last["modis"] >= start}
            if any(ok.values()): av[(y, m)] = ok; months[y].append(m)
    return av, months


def export_static(dist, vmask):
    img = ee.Image.cat([vmask.rename("veg_frac"),
                        ee.Image("USGS/SRTMGL1_003").select("elevation").rename("elev_mean")])
    fc = img.reduceRegions(dist, ee.Reducer.mean(), scale=1000, tileScale=4)
    fc = fc.select(["ADM2_CODE", "veg_frac", "elev_mean"], retainGeometry=False)
    rows = [f["properties"] for f in fc.getInfo()["features"]]
    pd.DataFrame(rows).to_csv(f"{RAW}/districts_static.csv", index=False)


def export_indices():
    """Download ENSO (ONI) and Indian Ocean Dipole (DMI) from NOAA -> data/external/climate_indices.csv (used automatically by 02_pipeline.py)."""
    try:
        import importlib.util
        sp = importlib.util.spec_from_file_location("prepare_indices", os.path.join("tools", "prepare_indices.py")); pi = importlib.util.module_from_spec(sp); sp.loader.exec_module(pi)
        oni, dmi = pi.parse_oni(pi.get(pi.ONI_URL)), pi.parse_dmi(pi.get(pi.DMI_URL))
        if oni.empty or dmi.empty: raise RuntimeError("parsing failed")
        out = oni.merge(dmi, on="date", how="outer").sort_values("date"); out = out[out.date >= "2000-01-01"]
        os.makedirs("data/external", exist_ok=True); out.to_csv("data/external/climate_indices.csv", index=False)
        print("climate indices saved; latest rows:\n", out.tail(4).to_string(index=False))
    except Exception as e:
        print("climate indices NOT downloaded (", str(e)[:100], ") - run tools/prepare_indices.py or ignore; the model works without them")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--mode", choices=["local", "drive"], default="local")
    ap.add_argument("--refresh-from", type=int, default=dt.datetime.utcnow().year - 1, help="re-download years from this year on (new months and late-released ERA5 values appear)")
    a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    init(a.project)
    dist, vmask = districts(), veg_mask()

    names = dist.aggregate_array("ADM1_NAME").distinct().getInfo()
    print("Provinces matched:", names, "| districts:", dist.size().getInfo())
    if not names:
        raise SystemExit("No districts matched - print FAO/GAUL/2015/level1 names for Pakistan and edit PROVINCES.")

    gj = dist.select(["ADM2_CODE", "ADM2_NAME", "ADM1_NAME"]).map(lambda f: f.simplify(1000)).getInfo()
    json.dump(gj, open(f"{RAW}/districts.geojson", "w"))
    export_static(dist, vmask)

    availability, months = month_availability()
    for y in range(START_YEAR, END_YEAR + 1):
        out = f"{RAW}/dw_{y}.csv"
        if not months[y]:
            print(y, "no released months yet"); continue
        if os.path.exists(out) and y < a.refresh_from:
            print(y, "already downloaded"); continue
        fc = year_table(y, dist, vmask, months[y], availability)
        if a.mode == "drive":
            ee.batch.Export.table.toDrive(collection=fc, description=f"dw_{y}", folder="DroughtWatch",
                                          fileNamePrefix=f"dw_{y}", fileFormat="CSV", selectors=COLS).start()
            print(y, "export task started (see https://code.earthengine.google.com/tasks)")
        else:
            for attempt in range(3):
                try:
                    rows = [f["properties"] for f in fc.getInfo()["features"]]
                    pd.DataFrame(rows)[COLS].to_csv(out, index=False)
                    print(y, "saved", len(rows), "rows"); break
                except Exception as e:
                    print(y, "attempt", attempt + 1, "failed:", str(e)[:120]); time.sleep(10)
            else:
                print(y, "FAILED - re-run, or use --mode drive")
    export_indices()
    if a.mode == "drive":
        print("When tasks finish, download the dw_*.csv files from Drive/DroughtWatch into data/raw/")


if __name__ == "__main__":
    main()