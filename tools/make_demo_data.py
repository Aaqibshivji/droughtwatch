"""
SMOKE-TEST ONLY. Generates SYNTHETIC data in the same format as 01_gee_export.py so you can check the
pipeline runs before the real download finishes. Results from it are NOT real and must never go in the paper.
    python tools/make_demo_data.py          -> data/demo_raw/
    python 02_pipeline.py --raw-dir data/demo_raw --out outputs_demo --fast
"""
import json, os, numpy as np, pandas as pd
rng = np.random.default_rng(0)
out = "data/demo_raw"; os.makedirs(out, exist_ok=True)
n_d = 24
codes = np.arange(1000, 1000 + n_d)
prov = ["Sind"] * 12 + ["Balochistan"] * 12
feats, static = [], []
for i, c in enumerate(codes):
    x, y = (i % 6) * 1.0, (i // 6) * 1.0
    feats.append({"type": "Feature", "properties": {"ADM2_CODE": int(c), "ADM2_NAME": f"Demo-{i}", "ADM1_NAME": prov[i]},
                  "geometry": {"type": "Polygon", "coordinates": [[[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1], [x, y]]]}})
    static.append({"ADM2_CODE": int(c), "veg_frac": rng.uniform(.1, .6), "elev_mean": rng.uniform(5, 1500)})
json.dump({"type": "FeatureCollection", "features": feats}, open(f"{out}/districts.geojson", "w"))
pd.DataFrame(static).to_csv(f"{out}/districts_static.csv", index=False)
dates = pd.date_range("2001-01-01", "2026-10-01", freq="MS")
rows = []
for i, c in enumerate(codes):
    base_p = rng.uniform(5, 40); soil = 0.1; nd = 0.2; pr_hist = []
    wet = np.where(dates.month.isin([7, 8, 9]), 3.0, 0.4) * base_p
    for t, d in enumerate(dates):
        p = rng.gamma(0.7, wet[t] / 0.7) * (0.3 if rng.random() < 0.05 else 1)
        soil = 0.7 * soil + 0.002 * p + 0.02
        temp = 26 + 9 * np.sin((d.month - 4) / 12 * 2 * np.pi) + rng.normal(0, 1)
        pet = 120 + 100 * np.sin((d.month - 3) / 12 * 2 * np.pi) + rng.normal(0, 10)
        pr_hist.append(p)
        lag = np.mean(pr_hist[-3:])
        nd = 0.6 * nd + 0.4 * (0.12 + 0.004 * lag + 0.1 * soil / 0.2) + rng.normal(0, 0.015)
        lst = temp + 8 + rng.normal(0, 1.5)
        late = d >= pd.Timestamp("2026-07-01")          # ERA5-Land not yet released for the last months
        rows.append([c, f"Demo-{i}", prov[i], d.strftime("%Y-%m-%d"), p, np.nan if late else temp, np.nan if late else soil, np.nan if late else max(pet, 20),
                     np.nan if rng.random() < 0.03 else nd, np.nan if rng.random() < 0.03 else lst])
df = pd.DataFrame(rows, columns=["ADM2_CODE", "ADM2_NAME", "ADM1_NAME", "date", "precip_mm", "temp_c",
                                 "soil_moisture", "pet_mm", "ndvi", "lst_c"])
for y, g in df.groupby(df.date.str[:4]):
    g.to_csv(f"{out}/dw_{y}.csv", index=False)
print("Demo (synthetic) data written to", out)
