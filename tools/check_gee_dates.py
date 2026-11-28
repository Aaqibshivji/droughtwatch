"""Prints the most recent date available in Earth Engine for each dataset the project uses.
Run:  python check_gee_dates.py droughtwatch-0625
"""
import sys, ee

project = sys.argv[1] if len(sys.argv) > 1 else "droughtwatch-0625"
ee.Initialize(project=project)
DATASETS = {
    "CHIRPS v2 daily (rainfall, used now)": "UCSB-CHG/CHIRPS/DAILY",
    "CHIRPS v3 daily (newer rainfall)": "UCSB-CHC/CHIRPS/V3/DAILY_RNL",
    "ERA5-Land monthly (soil, temp, PET, used now)": "ECMWF/ERA5_LAND/MONTHLY_AGGR",
    "ERA5-Land daily": "ECMWF/ERA5_LAND/DAILY_AGGR",
    "MODIS Terra NDVI (used now)": "MODIS/061/MOD13A2",
    "MODIS Terra LST (used now)": "MODIS/061/MOD11A2",
    "MODIS Aqua NDVI (backup)": "MODIS/061/MYD13A2",
    "MODIS Aqua LST (backup)": "MODIS/061/MYD11A2",
    "NOAA CFSv2 forecasts (optional)": "NOAA/CFSV2/FOR6H",
}
print(f"{'Dataset':48s} latest image date")
for label, asset in DATASETS.items():
    try:
        last = ee.ImageCollection(asset).sort("system:time_start", False).first()
        print(f"{label:48s} {last.date().format('YYYY-MM-dd').getInfo()}")
    except Exception as e:
        print(f"{label:48s} not available ({str(e)[:60]})")
