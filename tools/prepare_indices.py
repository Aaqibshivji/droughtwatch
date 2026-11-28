"""
OPTIONAL extra data: downloads the ENSO (ONI) and Indian Ocean Dipole (DMI) monthly indices from NOAA and writes
data/external/climate_indices.csv  (columns: date, oni, dmi).  02_pipeline.py uses the file automatically if it exists.

    python tools/prepare_indices.py

If the download fails (no internet / format change), create the CSV by hand with the same three columns, one row per month
(date = first day of the month, e.g. 2026-09-01). Check the printed tail: the last rows should be recent months.
"""
import os, re, urllib.request
import pandas as pd

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
DMI_URL = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"
SEAS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
        return r.read().decode("utf-8", "ignore").splitlines()


def parse_oni(lines):
    rows = []
    for ln in lines:
        p = ln.split()
        if len(p) >= 4 and p[0] in SEAS and re.fullmatch(r"\d{4}", p[1]):
            rows.append((pd.Timestamp(int(p[1]), SEAS.index(p[0]) + 1, 1), float(p[-1])))      # 3-month season is centred on this month
    return pd.DataFrame(rows, columns=["date", "oni"])


def parse_dmi(lines):
    rows = []
    for ln in lines:
        p = ln.split()
        if len(p) >= 13 and re.fullmatch(r"\d{4}", p[0]):
            try: vals = [float(x) for x in p[1:13]]
            except ValueError: continue
            for m, v in enumerate(vals, 1):
                if v > -99: rows.append((pd.Timestamp(int(p[0]), m, 1), v))
    return pd.DataFrame(rows, columns=["date", "dmi"])


if __name__ == "__main__":
    oni = parse_oni(get(ONI_URL)); dmi = parse_dmi(get(DMI_URL))
    print("ONI rows:", len(oni), "| DMI rows:", len(dmi))
    if oni.empty or dmi.empty: raise SystemExit("Parsing failed - download the files manually and build the CSV (see the top of this script).")
    out = oni.merge(dmi, on="date", how="outer").sort_values("date"); out = out[out.date >= "2000-01-01"]
    os.makedirs("data/external", exist_ok=True); out.to_csv("data/external/climate_indices.csv", index=False)
    print(out.tail(8).to_string(index=False)); print("\nSaved data/external/climate_indices.csv")
