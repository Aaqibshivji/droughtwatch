"""Shared settings for the DroughtWatch project (edit here, nothing else needs changing)."""
START_YEAR, END_YEAR = 2001, 2026           # MODIS Terra NDVI starts 2000, so 2001 gives a full first year. 2026 is partial (only released months are exported)
PROVINCES = ["Sind", "Sindh", "Balochistan", "Baluchistan"]   # GAUL spells Sindh as "Sind"
TRAIN_END = 2018                             # baselines (VCI/TCI/SPI) are fitted on <= this year ONLY
TEST_YEARS = (2022, 2025)                    # final, scored once
DROUGHT_VCI = 35.0                           # VCI < 35 => drought (Kogan, 1995)
HORIZONS = (1, 2, 3, 4, 5, 6)                # months ahead (forecast leads); skill falls with lead time
SEED = 42
VEG_CLASSES = [6, 7, 8, 9, 10, 12, 14]       # MCD12Q1 IGBP: shrub, savanna, grass, crop, mosaic (barren excluded)
FORECAST_FIRST = "2026-12"                    # first calendar month of the forecast shown to the user (e.g. "2026-12" = December)
FORECAST_MONTHS = 9                          # how many calendar months the forecast covers (Dec 2026 -> Aug 2027)
EXTRA_FEATURES = True                        # longer-memory features (VCI 9/12 months ago, 6/12-month VCI means, older rain/soil anomalies). Set False to compare with the earlier feature set
USE_ENSEMBLE = True                          # add the Random Forest + LightGBM average as a 6th candidate (chosen only if it wins on validation PR-AUC)
# ---- long-lead improvements (leads >= LONG_LEAD_FROM only; leads below it are unchanged). Set LONG_LEAD_FROM = 0 to reproduce the previous results exactly.
LONG_LEAD_FROM = 3                           # first lead that gets its own tuning, the seasonal-history feature and the recency-weighted alert threshold
LONG_LEAD_ITER = 8                           # random-search iterations per model and lead (use 2 with --fast)
CLIM_TARGET_FEATURE = True                   # add 'clim_target' = share of EARLIER years in drought for the target calendar month (past-only; used only for leads >= LONG_LEAD_FROM)
RECENT_THRESHOLD = True                      # long-lead alert threshold maximises recency-weighted F1 (newer validation windows count more; they resemble the test years better)
TIMING_TOLERANCE = 1                         # 1 = for leads >= 2 an alert for month M means "drought in M-1, M or M+1" (timing tolerance); 0 = exact month only (stricter). Lead 1 is always the exact month. State this in the paper.