# Pakistan DroughtWatch

Machine-learning early warning of sustained agricultural drought in **Sindh and Balochistan** (46 districts), 1 to 10 months ahead, built on **Google Earth Engine** data. Skill is clearly best at 1-3 months; beyond that the forecasts are a low-confidence seasonal outlook (many false alarms, and the long-lead skill was not confirmed on 2026 data).

Data Science course project: problem definition, real GEE dataset, preprocessing, EDA, six tuned machine-learning models, evaluation and comparative analysis, research paper and slides. Bonus domains covered: drought analysis and monitoring, climate change, water-resource management, remote sensing and GIS, sustainability.

## Course requirements and where to find them

| Requirement | Where |
|---|---|
| Problem definition | `DroughtWatch_Colab.ipynb` section 2; paper introduction |
| Real dataset (Google Earth Engine) | `01_gee_export.py`; exported data in `data/raw/`; collection IDs in notebook section 3 and paper Table I |
| Missing values | `dw_features.py` (`clean`); notebook section 4.1 |
| Normalise / standardise | expanding seasonal z-scores and VCI (`dw_build_features.py`), `StandardScaler` inside the LR and SVM pipelines (`02_pipeline.py`); notebook section 4.2 |
| Feature engineering | `dw_build_features.py` (49 features); notebook section 4.3 |
| EDA (plots + summary statistics) | `outputs/figures/eda_*.png`, `outputs/tables/summary_stats.csv`; notebook section 5 |
| At least 4 ML models + hyperparameter tuning | 6 candidates, randomised search over 4 rolling-origin windows (`02_pipeline.py`); notebook sections 6-7 |
| Metrics and comparative analysis | `outputs/tables/classifier_metrics.csv`, `horizon_metrics.csv`; notebook sections 8-10 |
| Code, dataset, paper (PDF), slides | this folder, `data/raw/`, `DroughtWatch_Paper_final.docx` (export to PDF), `DroughtWatch_Presentation (1).pptx` |

## Run order (VS Code terminal, inside this folder)
```
pip install -r requirements.txt
python tools/check_gee_dates.py droughtwatch-0625        # optional: how recent is each dataset?
python 01_gee_export.py --project droughtwatch-0625 --refresh-from 2001   # first run: downloads all years incl. ERA5 rainfall. Later runs: no flag needed
python 02_pipeline.py                                    # cleaning, features, EDA, 6 tuned models, evaluation, forecasts, maps (~30-60 min with long-lead tuning)
python 03_build_report.py --authors "Name (23k-0625), Name (23k-0005)" --code-link "https://github.com/YOUR/REPO"   # -> outputs/DroughtWatch_Paper.docx
streamlit run app.py                                     # dashboard
```
* `data/raw/` is included, so step 3 (`01_gee_export.py`) can be skipped; you only need it to refresh the data.
* `python 02_pipeline.py --fast` is a 3-6 minute smoke test. **Do not use `--fast` results in the paper.**
* **Re-run `03_build_report.py` after every `02_pipeline.py` run**, otherwise the paper shows old numbers (origin month, test rows, F1, forecast alerts). Pass `--code-link`, or the paper contains a placeholder link.

## Notebook (`DroughtWatch_Colab.ipynb`)
A full, readable report of the project (17 sections, one per requirement). By default it **reads the saved results in `outputs/`**, so it runs in about a minute without an Earth Engine login, locally or in Colab. It is saved with its outputs, so the results can be read without running it.
* **Colab:** upload the project zip when asked (any file name); the notebook finds the folder itself.
* **Locally:** keep the notebook inside the `DroughtWatch` folder.
* Switches in section 1: `RUN_GEE` (re-download data), `RUN_PIPELINE` / `FAST` (re-run all models), `RUN_PAPER` (rebuild the paper). All are `False` by default.

## Latest run (data to Oct 2026, forecast origin Oct 2026)
* **Data:** 2001-01 to 2026-10, 46 districts (Karachi Central dropped: too little NDVI), 14,260 district-months, 49 features.
* **Split:** development targets 2007-2021 (7,031 rows, 16.6% drought); four rolling validation windows (2013-14, 2015-16, 2017-18, 2019-21); test 2022-2025 (2,176 rows, 7.2% drought, 157 drought cases); post-test 2026 (460 rows, 9 drought cases).
* **Selected 1-month model:** Ensemble (RF + LightGBM), mean validation PR-AUC 0.9001 (Random Forest 0.8998, practically tied).
* **Test, 1-month lead:** precision 0.771, recall 0.752, F1 0.761 against persistence F1 0.654. F1 gain +0.106 (bootstrap 95% interval 0.010 to 0.206).
* **Model comparison (test F1, lead 1):** XGBoost 0.772, LightGBM 0.766, SVM 0.763, Ensemble 0.761, Random Forest 0.754, Logistic Regression 0.749; persistence 0.654, seasonal climatology 0.185. The six models are within 0.022 F1 of each other, so the features matter more than the algorithm. XGBoost scored highest on test, but the model was chosen on validation data and was not switched afterwards.

### Test F1 by lead time (2022-2025)
| Lead (months) | Model used | Precision | Recall | F1 model | F1 persistence |
|---|---|---|---|---|---|
| 1 | Ensemble (RF + LightGBM) | 0.771 | 0.752 | 0.761 | 0.654 |
| 2 | Ensemble (RF + LightGBM) | 0.701 | 0.595 | 0.643 | 0.520 |
| 3 | Random Forest (tuned for lead) | 0.568 | 0.496 | 0.530 | 0.378 |
| 4 | Random Forest (tuned for lead) | 0.524 | 0.458 | 0.489 | 0.316 |
| 5 | Logistic Regression (tuned for lead) | 0.443 | 0.489 | 0.465 | 0.306 |
| 6 | Ensemble (tuned for lead) | 0.314 | 0.681 | 0.430 | 0.296 |
| 7 | Ensemble (tuned for lead) | 0.291 | 0.753 | 0.419 | 0.266 |
| 8 | Random Forest (tuned for lead) | 0.276 | 0.529 | 0.363 | 0.222 |
| 9 | Ensemble (tuned for lead) | 0.239 | 0.767 | 0.364 | 0.199 |
| 10 | Logistic Regression (tuned for lead) | 0.235 | 0.548 | 0.329 | 0.230 |

From lead 6 onwards recall is high but precision is below 0.32, so those months are an outlook, not a precise warning.

### Post-test check (2026 targets; only 9-12 drought cases, so very noisy)
F1 model / persistence: 1 mo 0.571 / 0.500, 2 mo 0.400 / 0.400 (tie), 3 mo 0.296 / 0.320, 4 mo 0.205 / 0.258, 5 mo 0.148 / 0.171, 6 mo 0.079 / 0.154, 7 mo 0.079 / 0.140, 8 mo 0.162 / 0.091, 9 mo 0.085 / 0.000, 10 mo 0.116 / 0.000. At 3-7 months persistence is equal or better in 2026; at 8-10 months the model is ahead only through recall, with precision below 0.10. The long-lead skill measured on 2022-2025 is **not confirmed** by 2026.

## Long-lead improvements (leads 3 and longer)
Switch: `LONG_LEAD_FROM` in `dw_config.py` (default 3; set 0 to reproduce the previous results exactly) or `python 02_pipeline.py --from-lead 3 --lead-iter 8`. Leads 1-2 are unchanged. For each lead from 3 on the pipeline:
1. adds the feature `clim_target`: how often that district was in drought in the same calendar month in EARLIER years (past-only; built for the target month, also beyond the data);
2. compares on the four validation windows: the previous setup, the previous model plus the new feature, Logistic Regression, Random Forest and LightGBM each tuned for that lead, and their ensemble; the best mean validation PR-AUC is chosen (test years are never used for the choice);
3. sets the alert threshold with recency weights (newer validation windows count more);
4. re-checks the regional features at leads 3, 4 and 6 (validation only; reported, not switched on automatically).

**Outcome (report it as it is):** the new setup improves validation PR-AUC at all 8 leads (3-10), but test F1 improves at only 4 of them (leads 5, 7, 9, 10) and is slightly lower at leads 3, 4, 6 and 8. Claim better validation skill and a more stable long-lead setup, not a proven test improvement. Because the test years were already seen once, say in the paper that the long-lead setup was revised afterwards.

New outputs: `tables/lead_candidates.csv`, `tables/lead_old_vs_new.csv`, and in `results.json` the keys `lead_models`, `lead_old_vs_new`, `ablation_regional_by_lead`. The `Chosen` column in `horizon_metrics.csv` names the model used at each lead; the `Model` column keeps the selected 1-month model name so figures and the paper builder still work. Edit the paper text if it says one model is used at every lead.

## Beyond monthly accuracy (`outputs/tables/beyond_*.csv`, `outputs/figures/beyond_accuracy.png`)
Same models, thresholds and test years; choices made on validation data only:
1. **New droughts only:** scores restricted to districts NOT in drought at forecast time (persistence scores zero by construction; the seasonal-climatology rule is the comparison). Model F1 vs climatology: lead 1 0.552 vs 0.072, lead 2 0.423 vs 0.161, lead 3 0.387 vs 0.192, lead 5 0.383 vs 0.212.
2. **Recall-targeted (split-conformal) alerts:** alert level set from the newest validation window to catch 90/80/70% of droughts. The recall reached on the test years is reported next to the target and usually falls short (year-to-year drift), so keep a safety margin.
3. **Warning time:** for each of the 54 drought onsets in the test years, the longest lead at which an alert had already been issued. The model warned for 81.5% of onsets at some lead (persistence 40.7%); 79.6% at 3 months or more ahead. This metric rewards generous alerting at long leads, so read it together with the false-alarm rates above.

`03_build_report.py` writes these into section VIII-D of the paper and `app.py` shows them at the bottom of the dashboard.

## Forecast window, probability and reasons
* `dw_config.py`: `FORECAST_FIRST = "2026-12"` and `FORECAST_MONTHS = 9` give the forecast Dec 2026 -> Aug 2027 (change them, or use `python 02_pipeline.py --first 2027-01 --n 9`).
* Models are built for every lead from 1 up to the last forecast month (10 months from an Oct 2026 origin). `HORIZONS` in `dw_config.py` is the minimum set; `--max-horizon N` overrides the longest lead.
* Every district and month gets a drought **probability (%)** (isotonic-calibrated on the validation folds), a risk level (HIGH >= 50%, MODERATE 25-50%, LOW 10-25%, VERY LOW < 10%), an alert flag and the **main reasons** (vegetation already weak, rainfall below normal, dry soil, heat, neighbouring drought, ...), written to `outputs/tables/forecast_latest.csv` (`prob_pct_hN`, `level_hN`, `reasons_hN`) and shown in the dashboard. Reasons are given for alert months in the forecast window only.
* Reasons describe what drives the model, not proven physical causes.

## Forecasting from the latest month
* `01_gee_export.py` exports only months that every source has released and refreshes the last two years each run.
* ERA5-Land (soil moisture, temperature, evaporative demand) arrives about 3 months after real time; CHIRPS rainfall and MODIS vegetation sooner. When the newest CHIRPS month is missing, ERA5 rainfall rescaled to CHIRPS per district fills it, so the origin is the newest month (Oct 2026 in the latest run).
* ENSO (ONI) and Indian Ocean Dipole (DMI) are downloaded to `data/external/climate_indices.csv`; the newest months are often unpublished, so the last value is carried forward (up to 8 months) and the indices are lagged 1 and 4 months. DMI is empty for the newest months in the current file.
* `python 02_pipeline.py --no-era5 --out outputs_noera5` drops the ERA5 inputs, re-tunes the models and starts the forecast from the latest CHIRPS/MODIS month. The folder `outputs_noera5/` is an OLDER run of this kind (origin Sep 2026, best model Random Forest, 30 features). It is only for comparison, **not** the final model; it can be deleted from the submission to save space.

## Files
| File | Purpose |
|---|---|
| `dw_config.py` | Years, drought threshold, split years, lead times, forecast window, feature switches, long-lead switches, timing tolerance |
| `01_gee_export.py` | Downloads the district-month table from GEE (CHIRPS, ERA5-Land, MODIS, SRTM, GAUL) and ENSO/IOD indices |
| `dw_features.py` | Loading and cleaning (range checks, gap filling, ERA5 rainfall for the newest month) |
| `dw_build_features.py` | Past-only features: expanding-window VCI/anomalies, lags, long-memory terms, seasonal climatology |
| `02_pipeline.py` | EDA, tuning of 5 models plus the ensemble, evaluation, lead-time, post-test and beyond-accuracy analysis, importance, forecasts, maps, saved models |
| `03_build_report.py` | Builds the paper (.docx) from the real results (`--authors`, `--code-link`, `--out`, `--file`) |
| `app.py` | Streamlit dashboard: alerts by calendar month, history, performance, what-if sensitivity, beyond-accuracy results |
| `DroughtWatch_Colab.ipynb` | Full project notebook covering every course requirement (see above) |
| `data/raw/`, `data/external/` | Exported GEE tables, district boundaries, ENSO/IOD indices |
| `outputs/` | Final run: `feature_table.csv`, `results.json`, `figures/`, `tables/`, `models/` |
| `tools/` | `check_gee_dates.py`, `prepare_indices.py`, `make_demo_data.py` (SYNTHETIC data for a code check only; never use in the paper) |
| `DroughtWatch_Paper_final.docx`, `DroughtWatch_Presentation (1).pptx` | Paper (export to PDF for submission) and slides |

## Method in brief
* **Label:** VCI of the 3-month mean NDVI < 35 at month t+h. Baselines use an expanding window of past years only (at least 5 years), so nothing looks into the future.
* **Preprocessing:** range checks, interpolation of gaps up to 2 months, district-by-calendar-month median fill for remaining interior gaps (early years only), no invention of unreleased months; seasonal z-scores and VCI; `StandardScaler` inside the LR and SVM pipelines.
* **Models:** Logistic Regression, SVM (RBF), Random Forest, XGBoost, LightGBM and a sixth candidate, the average of the tuned Random Forest and LightGBM. Tuned for PR-AUC with randomised search (15 draws per model, 8 for the SVM) on four rolling-origin validation windows; one direct model per lead time. The model with the best mean validation PR-AUC is selected (not the best test score).
* **Alert threshold** chosen on pooled validation predictions (best F1); test years (2022-2025) scored once; months after 2025 are reported separately as a further out-of-sample check.
* **Baselines** on the same label: persistence, seasonal climatology, random guess. **Metrics:** precision, recall, F1, accuracy, balanced accuracy, MCC, PR-AUC, ROC-AUC; bootstrap interval for the F1 gain over persistence; Brier score for calibration.
* **Regional features** (neighbour/province/national) were tested in an ablation and not used: at lead 1 validation PR-AUC was 0.894 with local features only and 0.892 with regional ones. At leads 4 and 6 they were slightly better in validation (0.570 to 0.590 and 0.479 to 0.502) but are not switched on automatically.
* Operational forecast models are refitted on all available data; reported performance comes from models that never saw the test years.

## Timing tolerance (`dw_config.py: TIMING_TOLERANCE`)
`TIMING_TOLERANCE = 1` (default): for leads of 2 months or more, an alert for month M means "drought in M-1, M or M+1"; the 1-month lead is always the exact month. Set `TIMING_TOLERANCE = 0` for the stricter exact-month definition. The dashboard caption and the paper's definition sentence follow this setting automatically. Baselines (persistence, climatology) are scored on the same label, so compare the model with them, not with exact-month results from other studies.

## Limitations
* The label is a vegetation proxy (VCI3 < 35), not an official drought declaration; irrigated districts in Sindh can stay green during a hydrological drought.
* Drought share is 16.6% in the development years and 7.2% in the test years, so thresholds tuned on validation transfer imperfectly.
* The long-lead revision was made after the test years were first scored; its test gain is mixed (see above).
* The 2026 check has only 9-12 drought cases and does not confirm long-lead skill.
* ERA5-Land arrives about 3 months late; the newest CHIRPS month and ENSO/IOD values are filled or carried forward; Karachi Central was dropped.
* Feature importance describes what the model uses, not physical causes.

## Optional extra data (not wired in)
Official drought declarations or crop-loss reports (to validate the labels), canal supply data, SMAP soil moisture, MODIS snow cover for Balochistan.

## Before you submit (deadline 30 November)
1. Re-run `03_build_report.py --code-link <your URL>`, then read every auto-generated sentence in the paper and replace each bracketed `[...]` note with your own reasoning. Make sure the paper's per-lead numbers match the table above and that it states the long-lead revision honestly.
2. Check the references; add the access date of reference [18].
3. Export the paper to **PDF**. Submit code, the dataset link (GEE collection IDs are in Table I; `data/raw/` is included), the PDF paper and the slides.
4. Size check: `outputs/models/droughtwatch_model.joblib` is about 142 MB and `outputs/feature_table.csv` about 17 MB. If the submission portal has a size limit, host them (Drive / Git LFS) and link them instead; the notebook needs `feature_table.csv` and the small files, not the model. Delete `outputs_noera5/` and the `__pycache__` folders from the submission.
5. Plagiarism check: all text in the paper must be your own wording; cite every source in IEEE format.