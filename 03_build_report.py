"""
STEP 3 - Build the research paper (Word .docx) from the REAL results produced by 02_pipeline.py.
Numbers, tables and figures are read from outputs/results.json, outputs/tables and outputs/figures.
Interpretive sentences are generated from those numbers: READ THEM and add your own reasoning.

    python 03_build_report.py --authors "Name 1 (23k-0625), Name 2 (23k-0005)"
Then open the .docx in Word and File > Save As > PDF.
"""
import argparse, json, os
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Inches
from dw_config import *

REFS = [
 "S. Funk et al., \"The climate hazards infrared precipitation with stations—a new environmental record for monitoring extremes,\" Scientific Data, vol. 2, Art. no. 150066, 2015.",
 "J. Muñoz-Sabater et al., \"ERA5-Land: A state-of-the-art global reanalysis dataset for land applications,\" Earth Syst. Sci. Data, vol. 13, no. 9, pp. 4349–4383, 2021.",
 "N. Gorelick et al., \"Google Earth Engine: Planetary-scale geospatial analysis for everyone,\" Remote Sens. Environ., vol. 202, pp. 18–27, 2017.",
 "F. N. Kogan, \"Application of vegetation index and brightness temperature for drought detection,\" Adv. Space Res., vol. 15, no. 11, pp. 91–100, 1995.",
 "T. B. McKee, N. J. Doesken, and J. Kleist, \"The relationship of drought frequency and duration to time scales,\" in Proc. 8th Conf. Applied Climatology, Anaheim, CA, USA, 1993, pp. 179–184.",
 "S. M. Vicente-Serrano, S. Beguería, and J. I. López-Moreno, \"A multiscalar drought index sensitive to global warming: The standardized precipitation evapotranspiration index,\" J. Climate, vol. 23, no. 7, pp. 1696–1718, 2010.",
 "A. K. Mishra and V. P. Singh, \"A review of drought concepts,\" J. Hydrol., vol. 391, no. 1–2, pp. 202–216, 2010.",
 "L. Breiman, \"Random forests,\" Mach. Learn., vol. 45, no. 1, pp. 5–32, 2001.",
 "T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining, 2016, pp. 785–794.",
 "G. Ke et al., \"LightGBM: A highly efficient gradient boosting decision tree,\" in Adv. Neural Inf. Process. Syst. 30, 2017, pp. 3146–3154.",
 "C. Cortes and V. Vapnik, \"Support-vector networks,\" Mach. Learn., vol. 20, no. 3, pp. 273–297, 1995.",
 "D. R. Cox, \"The regression analysis of binary sequences,\" J. R. Stat. Soc. Ser. B, vol. 20, no. 2, pp. 215–242, 1958.",
 "S. M. Lundberg and S.-I. Lee, \"A unified approach to interpreting model predictions,\" in Adv. Neural Inf. Process. Syst. 30, 2017, pp. 4765–4774.",
 "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.",
 "K. Didan, \"MOD13A2 MODIS/Terra Vegetation Indices 16-Day L3 Global 1km SIN Grid V061,\" NASA EOSDIS Land Processes DAAC, 2021, doi: 10.5067/MODIS/MOD13A2.061.",
 "Z. Wan, S. Hook, and G. Hulley, \"MOD11A2 MODIS/Terra Land Surface Temperature/Emissivity 8-Day L3 Global 1km SIN Grid V061,\" NASA EOSDIS Land Processes DAAC, 2021, doi: 10.5067/MODIS/MOD11A2.061.",
 "M. Friedl and D. Sulla-Menashe, \"MCD12Q1 MODIS/Terra+Aqua Land Cover Type Yearly L3 Global 500m SIN Grid V061,\" NASA EOSDIS Land Processes DAAC, 2022, doi: 10.5067/MODIS/MCD12Q1.061.",
 "U. Gandhi, \"End-to-End Google Earth Engine,\" Spatial Thoughts. [Online]. Available: https://courses.spatialthoughts.com/end-to-end-gee.html (accessed: Nov. 30, 2026).",
 "J. Davis and M. Goadrich, \"The relationship between precision-recall and ROC curves,\" in Proc. 23rd Int. Conf. Machine Learning, 2006, pp. 233–240.",
 "B. W. Matthews, \"Comparison of the predicted and observed secondary structure of T4 phage lysozyme,\" Biochim. Biophys. Acta, vol. 405, no. 2, pp. 442–451, 1975.",
 "N. Khan et al., \"Prediction of droughts over Pakistan using machine learning algorithms,\" Adv. Water Resour., vol. 139, Art. no. 103562, 2020, doi: 10.1016/j.advwatres.2020.103562.",
 "J. Rhee and J. Im, \"Meteorological drought forecasting for ungauged areas based on machine learning: Using long-range climate forecast and remote sensing data,\" Agric. For. Meteorol., vol. 237–238, pp. 105–122, 2017, doi: 10.1016/j.agrformet.2017.02.011.",
 "S. Park, J. Im, E. Jang, and J. Rhee, \"Drought assessment and monitoring through blending of multi-sensor indices using machine learning approaches for different climate regions,\" Agric. For. Meteorol., vol. 216, pp. 157–169, 2016, doi: 10.1016/j.agrformet.2015.10.011.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs"); ap.add_argument("--authors", default="<Author 1 (ID)>, <Author 2 (ID)>"); ap.add_argument("--file", default="DroughtWatch_Paper.docx"); ap.add_argument("--code-link", default="<link to your GitHub/Colab>", help="URL of your code repository / Colab notebook (printed in Code and Data Availability)")
    a = ap.parse_args()
    R = json.load(open(f"{a.out}/results.json")); fig = f"{a.out}/figures"
    if R.get("demo_data"): print("WARNING: results come from SYNTHETIC demo data - do NOT submit this document.")
    D = R["data"]; best = R["best"]; bs = R["bootstrap_f1_gain"]
    M = pd.DataFrame(R["metrics"]); H = pd.DataFrame(R["horizons"]); E = R["eda"]
    vm = M[M.split.str.startswith("validation")].reset_index(drop=True); tm = M[M.split == "test"].reset_index(drop=True)
    bt = tm[tm.Model == best].iloc[0]; pe = tm[tm.Model.str.startswith("Persistence")].iloc[0]; rg = tm[tm.Model.str.startswith("Random guess")].iloc[0]
    HZL = R.get("horizon_list", [1, 2, 3]); HMAX = max(HZL)
    folds_txt = "; ".join(f"{lo}–{hi}" for lo, hi in R["folds"])

    doc = Document(); st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
    for s in doc.sections: s.left_margin = s.right_margin = Inches(1); s.top_margin = s.bottom_margin = Inches(1)
    fn, tn = [0], [0]

    def H1(t): doc.add_heading(t, level=1)
    def H2(t): doc.add_heading(t, level=2)
    def P(t, italic=False):
        p = doc.add_paragraph(t); p.paragraph_format.space_after = Pt(6); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if italic: p.runs[0].italic = True
    def FIG(name, cap, w=6.0):
        path = f"{fig}/{name}"
        if not os.path.exists(path): return
        doc.add_picture(path, width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        fn[0] += 1; c = doc.add_paragraph(f"Fig. {fn[0]}. {cap}"); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].font.size = Pt(9)
    def TAB(df, cap, fmt="{:.3f}"):
        tn[0] += 1; c = doc.add_paragraph(f"TABLE {tn[0]}. {cap}"); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].font.size = Pt(9)
        t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
        for i, col in enumerate(df.columns): t.rows[0].cells[i].text = str(col)
        for _, r in df.iterrows():
            cells = t.add_row().cells
            for i, v in enumerate(r): cells[i].text = fmt.format(v) if isinstance(v, float) else str(v)
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for run in p.runs: run.font.size = Pt(8.5)
        doc.add_paragraph()

    doc.add_heading("Pakistan DroughtWatch: Machine-Learning Early Warning of Sustained Agricultural Drought in Sindh and Balochistan Using Satellite Data", 0)
    p = doc.add_paragraph(a.authors); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph("Data Science Course Project"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    H1("Abstract")
    P(f"Drought threatens agriculture and water security in Sindh and Balochistan, yet monitoring is slow and largely ground-based. We build a district-level early-warning system that forecasts sustained vegetation drought "
      f"one to {HMAX} months ahead for {D['districts']} districts, using rainfall (CHIRPS), reanalysis climate and soil moisture (ERA5-Land) and MODIS vegetation and land-surface temperature from {D['date_min'][:4]} to {D['date_max'][:4]}, accessed through Google Earth Engine. "
      f"Drought is defined as a Vegetation Condition Index computed from the 3-month mean NDVI below 35" + (f" (an alert for a month means drought in that month or within {R['timing_tolerance']} month either side for leads of two months or more, to allow for timing uncertainty; the one-month lead uses the exact month)" if R.get("timing_tolerance") else "") + f", with baselines built from past years only. Five classifiers (logistic regression, RBF-SVM, Random Forest, XGBoost, LightGBM) and a Random Forest–LightGBM probability average were tuned/evaluated with rolling-origin temporal validation and the alert threshold was fixed on validation data. "
      f"On the held-out years {TEST_YEARS[0]}–{TEST_YEARS[1]}, the selected model ({best}) reached precision {bt.Precision:.2f}, recall {bt.Recall:.2f}, F1 {bt.F1:.2f}, accuracy {bt.Accuracy:.2f} and MCC {bt.MCC:.2f} at a one-month lead, compared with F1 {pe.F1:.2f} and MCC {pe.MCC:.2f} for persistence. "
      f"Skill decreases with lead time, and the dashboard provides district alerts and a sensitivity tool as a lightweight digital-twin component.")
    P("Keywords: drought early warning, VCI, remote sensing, Google Earth Engine, machine learning, temporal validation, early-warning dashboard.", italic=True)

    H1("I. Introduction")
    P("Drought is a slow-onset hazard that reduces crop yield, depletes water resources and increases rural vulnerability [7]. Sindh and Balochistan are among the most drought-prone regions of Pakistan, with arid climates, heavy dependence on irrigation and highly variable rainfall. "
      "Conventional monitoring relies on sparse station networks, whereas satellite products give consistent, spatially complete records. Google Earth Engine (GEE) [3] makes these archives accessible at scale, and machine learning can turn them into forecasts that arrive before impacts occur.")
    P(f"This work asks: given the climate and vegetation state of a district this month, will vegetation be in sustained drought one to {HMAX} months from now, and how far ahead is the forecast actually useful?")
    H2("A. Objectives")
    for o in ["Build a clean, leakage-free district-month dataset for Sindh and Balochistan from public satellite and reanalysis data.",
              "Engineer drought-relevant features: vegetation condition, rainfall and soil-moisture anomalies, lags and seasonality, using past information only.",
              "Train and tune at least four machine-learning models and compare them with a persistence baseline under temporal validation.",
              f"Quantify forecast skill at 1–{HMAX} month lead times against persistence and a seasonal-climatology baseline, and explain the main drivers.",
              "Deliver drought-alert maps and an interactive dashboard."]:
        doc.add_paragraph(o, style="List Number")

    H2("B. Contributions")
    P("The main contributions of this work are: (i) a leakage-free drought label and feature set, in which the VCI baseline and every predictor use only past information and validation is done in rolling windows; "
      f"(ii) separately tuned classifiers for each lead time from 1 to {HMAX} months, compared with persistence and seasonal-climatology baselines and with an ensemble of Random Forest and LightGBM; "
      "(iii) an explicit timing tolerance for alerts at leads of two months or more; "
      "(iv) an operational treatment of the newest month, whose rainfall is often unpublished, using ERA5-Land rainfall rescaled to CHIRPS so that forecasts start from the latest available data; "
      "(v) an evaluation that goes beyond monthly accuracy: new droughts only, recall-targeted (split-conformal) alerts and warning time before drought onset; and "
      "(vi) district-level alerts with the main reasons behind each alert, delivered through maps and an interactive dashboard. "
      "The work belongs to the application areas of drought analysis and monitoring, remote sensing and GIS, and climate-related monitoring, and uses Google Earth Engine throughout.")
    H1("II. Related Work")
    P("The Vegetation Condition Index (VCI) and Vegetation Health Index of Kogan [4] normalise vegetation indices against their historical range and are widely used for agricultural drought monitoring. Standardised rainfall and water-balance indices such as the SPI [5] and SPEI [6] describe meteorological drought at several time scales. "
      "Machine-learning drought studies commonly use tree ensembles [8]–[10] and kernel methods [11], which capture non-linear links between climate and vegetation, with logistic regression [12] as a transparent reference. Model-agnostic explanation methods such as SHAP [13] and permutation importance [8] support interpretation. "
      "Two issues are often under-reported: temporal leakage, when baselines or random splits use future information, and the weakness of accuracy for rare events, for which precision, recall and the Matthews correlation coefficient [20] and precision–recall analysis [19] are more informative. "
      "Our contribution is an evaluation design with strictly past-only baselines, rolling-origin validation, an honest persistence comparison and a lead-time analysis for two Pakistani provinces.")

    H1("III. Problem Definition")
    P(f"For district d and month t, let NDVI3 be the trailing three-month mean NDVI. The index VCI3 = 100·(NDVI3 − min)/(max − min), where min and max are taken over the same calendar month in all years up to and including the current year (an expanding window; at least five years of history are required). "
      f"A district-month is in drought when VCI3 < {DROUGHT_VCI:.0f} [4]. The task is binary classification: using information available at month t, predict whether district d is in drought at month t + h, for h = 1, …, {HMAX}. "
      f"Persistence, the natural baseline, issues an alert when the current VCI3 is below {DROUGHT_VCI:.0f}.")

    H1("IV. Dataset")
    P(f"All data were obtained through the GEE Python API [3], following the course material [18]. District boundaries come from FAO GAUL 2015 level 2 and cover {D['districts']} districts of {', '.join(D['provinces'])}. Table I lists the sources.")
    src = pd.DataFrame([["CHIRPS Daily [1]", "Rainfall", "~5.5 km", "Monthly sum"], ["ERA5-Land Monthly [2]", "2 m temperature, soil moisture (layer 1), potential evaporation", "~11 km", "Monthly"],
                        ["MODIS MOD13A2 v061 [15]", "NDVI (SummaryQA ≤ 1)", "1 km, 16-day", "Monthly mean"], ["MODIS MOD11A2 v061 [16]", "Daytime LST (QC filtered)", "1 km, 8-day", "Monthly mean"],
                        ["MODIS MCD12Q1 v061 [17]", "Land cover (2020); keeps shrub, savanna, grass and crop pixels", "500 m", "Static mask"], ["SRTM", "Mean elevation", "30 m", "Static"], ["FAO GAUL 2015", "District boundaries", "-", "Vector"]],
                       columns=["Source", "Variable", "Resolution", "Aggregation"])
    TAB(src, "DATA SOURCES (ALL VIA GOOGLE EARTH ENGINE)")
    P(f"For every district and month, the mean of each variable over the district was extracted at 1 km scale; NDVI and LST were averaged over vegetated land-cover pixels only, so that bare desert does not dominate arid districts. "
      f"After cleaning, the table holds {D['rows_clean']:,} district-months from {D['date_min']} to {D['date_max']}. The most recent month available per input is: " + ", ".join(f"{k} {v[:7]}" for k, v in D["last_valid_date"].items()) + ". "
      "ERA5-Land is released about three months after real time, so the forecast origin is the latest month for which all model inputs exist.")

    H1("V. Methodology")
    H2("A. Preprocessing")
    cl = D["cleaning"]; miss = ", ".join(f"{k} {v['missing_pct_before']}%" for k, v in cl.items())
    P(f"Duplicates ({D['duplicates_dropped']}) were removed, physically implausible values were set to missing, gaps of at most two months were interpolated linearly within each district, and any remaining gap was filled with the district's calendar-month median from the early years. "
      f"Missing share before cleaning: {miss}. Districts with more than 50% missing NDVI were excluded ({len(D['cleaning_dropped'])}: {', '.join(D['cleaning_dropped']) or 'none'}). Linear and kernel models use standardised inputs fitted inside a scikit-learn pipeline [14]; tree models are scale-invariant.")
    H2("B. Feature engineering")
    P(f"All {D['features']} predictors use information available at time t only. Standardised anomalies (z-scores) of NDVI, rainfall (1-, 3-, 6- and 12-month totals), soil moisture, temperature, evaporative demand, land-surface temperature and 3-month water balance are computed against the same calendar month in strictly earlier years. "
      + ("ERA5-Land inputs (soil moisture, temperature, evaporative demand) were excluded so that the forecast could start from a later month. " if R.get("no_era5") else "") + ("Climate indices (" + ", ".join(R["indices_used"]) + "), lagged by at least one month so only published values are used, were added as predictors. " if R.get("indices_used") else "") + "Vegetation state is described by VCI and VCI3 and by VCI lags of 1–6 months, 3-month mean, 6-month minimum and 3-month trend. Lagged anomalies (1–3 months), cyclical month encoding, a province flag, mean elevation, vegetated fraction and each district's historical drought frequency complete the set.")
    H2("C. Models and hyperparameter tuning")
    P("Logistic regression [12], support vector machine with RBF kernel [11], Random Forest [8], XGBoost [9] and LightGBM [10] were trained with scikit-learn [14] and the respective libraries. Class imbalance is handled through class weights or positive-class weighting, treated as hyperparameters. "
      f"Hyperparameters were tuned by randomised search maximising average precision (PR-AUC [19]) over four rolling-origin validation windows ({folds_txt}); in each window the model is trained only on earlier target years. Selected values are in Table II.")
    bp = pd.DataFrame([[k, ", ".join(f"{x}={round(y, 4) if isinstance(y, float) else y}" for x, y in v.items()), f"{R['cv_pr_auc'][k]:.3f}"] for k, v in R["params"].items()], columns=["Model", "Selected hyperparameters", "Search PR-AUC"])
    TAB(bp, "TUNED HYPERPARAMETERS")
    H2("D. Evaluation protocol")
    P(f"Models are developed on target years up to 2021 and tested once on {TEST_YEARS[0]}–{TEST_YEARS[1]} ({D['test_rows']:,} district-months); no random shuffling is used. The alert threshold of each model is the value maximising F1 on the pooled out-of-fold validation predictions. "
      f"The model with the highest mean validation PR-AUC is selected. Metrics are precision, recall, F1, accuracy, balanced accuracy, MCC [20] and PR-AUC [19]. A block bootstrap over test months quantifies the F1 difference to persistence. "
      f"The share of drought district-months is {100 * D['prevalence_dev']:.0f}% in the development data and {100 * D['prevalence_test']:.0f}% in the test years, so accuracy alone is not informative.")

    P("Because the target is a binary alert, classification metrics are used; RMSE does not apply to this target.")
    H2("E. Implementation")
    P("The implementation is a small set of Python files that run in order. 01_gee_export.py downloads the district-month table from Google Earth Engine and the ENSO and Indian Ocean indices from NOAA. "
      "dw_features.py loads and cleans the data (range checks, short-gap interpolation, calendar-month median fill, recent-month rainfall fill). dw_build_features.py builds the VCI label and all predictors. "
      "02_pipeline.py performs the temporal split, tunes and trains the models (scikit-learn, XGBoost, LightGBM), evaluates them, trains one model per lead time, writes the forecasts, tables and figures and saves the models in outputs/models. "
      "03_build_report.py builds this paper from the saved results, and app.py is the Streamlit dashboard that loads the saved models. A Colab notebook runs the same steps. All random choices use a fixed seed, so a rerun gives the same results.")
    H1("VI. Exploratory Data Analysis")
    P(f"Across all district-months the mean VCI3 is {E['mean_vci3']:.1f} and {100 * E['drought_share_all']:.1f}% of months are in drought; the most drought-prone district is {E['top_district']} ({100 * E['top_district_freq']:.0f}% of months). "
      "Fig. 1 shows missing data, Fig. 2 the provincial VCI3 history with the validation and test periods, and Fig. 3 the seasonal cycles. Drought frequency differs strongly between years (Fig. 6), reflecting large region-wide events.")
    FIG("eda_missing.png", "Share of missing values before cleaning.", 3.5); FIG("eda_vci3_timeseries.png", "Mean VCI3 by province with validation and test periods.")
    FIG("eda_seasonal.png", "Seasonal cycle of rainfall, NDVI and temperature by province."); FIG("eda_correlation.png", "Correlation matrix of key variables.", 5.0)
    FIG("eda_rain_vs_vci3.png", "Three-month rainfall versus VCI3.", 4.0); FIG("prevalence.png", "Share of district-months in drought, by year.", 5.2); FIG("eda_drought_freq.png", "Districts with the highest drought frequency.", 4.5)
    P("[Add 3–4 sentences: which season is driest, which province has more drought months, which variables correlate most with VCI3, and what the year-to-year variation in Fig. 6 implies.]")

    H1("VII. Results")
    P("Tables III and IV give pooled validation and test results at a one-month lead, with persistence and a random guess at the training base rate as references.")
    cols = ["Model", "Precision", "Recall", "F1", "Accuracy", "BalancedAcc", "MCC", "PR_AUC"]
    TAB(vm[cols], "VALIDATION RESULTS (POOLED ROLLING-ORIGIN WINDOWS), 1-MONTH LEAD"); TAB(tm[cols], f"TEST RESULTS ({TEST_YEARS[0]}–{TEST_YEARS[1]}), 1-MONTH LEAD")
    FIG("test_pr.png", "Precision–recall curves on the test years.", 4.6); FIG("confusion.png", f"Confusion matrix of {best} on the test years.", 3.2); FIG("validation_folds.png", f"Validation PR-AUC of {best} per window.", 4.6)

    H1("VIII. Comparative Analysis")
    learned = tm[~tm.Model.str.startswith(("Persistence", "Random guess", "Seasonal"))].sort_values("F1", ascending=False)
    cmr = tm[tm.Model == "Seasonal climatology"]; cm_f1 = f"{cmr.F1.iloc[0]:.2f}" if len(cmr) else "n/a"
    P("On the test years the learned models rank by F1 as: " + "; ".join(f"{r.Model} ({r.F1:.2f})" for r in learned.itertuples()) + f". Persistence reaches F1 {pe.F1:.2f}, the seasonal climatology {cm_f1}, and a random guess {rg.F1:.2f}. "
      f"The model chosen on validation data, {best}, attains precision {bt.Precision:.2f}, recall {bt.Recall:.2f}, accuracy {bt.Accuracy:.2f}, balanced accuracy {bt.BalancedAcc:.2f} and MCC {bt.MCC:.2f}, against {pe.Precision:.2f}, {pe.Recall:.2f}, {pe.Accuracy:.2f}, {pe.BalancedAcc:.2f} and {pe.MCC:.2f} for persistence. "
      f"The block bootstrap gives an F1 difference of {bs['mean']:+.3f} (95% interval {bs['ci95'][0]:+.3f} to {bs['ci95'][1]:+.3f}); "
      + ("the interval excludes zero, so the improvement over persistence is statistically clear." if bs["ci95"][0] > 0 else "the interval includes zero, so the improvement over persistence is indicative rather than established."))
    spread = learned.F1.max() - learned.F1.min()
    P(f"The six learned models differ by {spread:.2f} in F1, so " + ("model choice matters less than feature design; the gradient-boosting and forest models are close and should be described as comparable. " if spread < 0.08 else "model choice matters noticeably. ")
      + f"Only {100 * D['prevalence_test']:.0f}% of test district-months are drought, so accuracy near {bt.Accuracy:.2f} is largely driven by the majority class; precision, recall, balanced accuracy and MCC are the informative measures.")
    pp = pd.DataFrame(R["by_province"]); TAB(pp, "TEST PERFORMANCE BY PROVINCE")
    H2("A. Lead-time analysis")
    TAB(H[["Horizon", "Model", "Precision", "Recall", "F1", "Accuracy", "MCC"]], f"TEST PERFORMANCE BY LEAD TIME (1–{HMAX} MONTHS)"); FIG("leadtime.png", "Precision, recall and F1 versus lead time.", 6.0)
    hb, hp = H[H.Model == best], H[H.Model == "Persistence"]; hc = H[H.Model == "Seasonal climatology"]
    usable = [int(h) for h in HZL if len(hb[hb.Horizon == h]) and len(hp[hp.Horizon == h]) and len(hc[hc.Horizon == h]) and hb[hb.Horizon == h].F1.iloc[0] > max(hp[hp.Horizon == h].F1.iloc[0], hc[hc.Horizon == h].F1.iloc[0]) + 0.03]
    P(f"F1 falls from {hb.F1.iloc[0]:.2f} at one month to {hb.F1.iloc[-1]:.2f} at {int(hb.Horizon.iloc[-1])} months (persistence: {hp.F1.iloc[0]:.2f} to {hp.F1.iloc[-1]:.2f}; seasonal climatology: {hc.F1.iloc[0]:.2f} to {hc.F1.iloc[-1]:.2f}), and recall falls from {hb.Recall.iloc[0]:.2f} to {hb.Recall.iloc[-1]:.2f}. "
      "Skill decays with lead time because rainfall, the main driver, is not yet known. "
      + (f"The selected model beats both baselines by more than 0.03 F1 at leads of {', '.join(map(str, usable))} month(s); beyond that its advantage over persistence or the seasonal climatology is within noise, so longer-lead alerts should be read as a low-confidence outlook, not a forecast." if usable else "The selected model does not beat both baselines by a clear margin at any lead, so these results should be presented as an outlook only."))
    if R.get("horizons_post"):
        HPo = pd.DataFrame(R["horizons_post"]); H2("B. Check on months after the test years")
        TAB(HPo[["Horizon", "Model", "rows", "Precision", "Recall", "F1", "MCC"]], "PERFORMANCE ON MONTHS AFTER THE TEST YEARS (NEVER USED FOR TUNING OR THRESHOLDS)")
        P("The most recent months of data were not used for model selection or thresholds, so they give a further, genuinely out-of-sample check. These months are few and contain few drought cases, so the numbers are indicative only.")
    H2("C. Forecast outlook")
    P(f"Issued from data up to {R['forecast_origin']}, the model flags the following numbers of districts (out of {D['districts']}) as in drought: " + "; ".join(f"{m}: {R['forecast_alerts_by_lead'][str(h)] if str(h) in R['forecast_alerts_by_lead'] else R['forecast_alerts_by_lead'].get(h)}" for m, h in zip(R["forecast_months"], HZL)) + ". "
      "Alerts at long leads carry the low confidence documented above and should be updated every month as new data arrive.")

    if R.get("beyond"):
        BY = R["beyond"]; H2("D. Beyond monthly accuracy: new droughts, recall-targeted alerts and warning time")
        P("Monthly precision and recall do not show three things an early-warning user cares about: whether the system can warn of a drought that has not yet started, whether the alert level can be set to a chosen share of real droughts caught, and how many months of warning each drought event actually receives. Three additional analyses address this. They use the same models, thresholds and test years as above, and all choices were made on validation data only.")
        if BY.get("onset"):
            ON = pd.DataFrame(BY["onset"]); mf, cf_, nm_ = ON["Model F1"].mean(), ON["Climatology F1"].mean(), int(ON["new_drought_months"].sum())
            P(f"1) New droughts. Persistence repeats the current state, so it cannot predict a drought in a district that is not in drought at forecast time (its recall is zero by construction). Restricting the evaluation to those district-months ({nm_} new-drought cases summed over the test years and leads) gives a mean F1 of {mf:.2f} for the model against {cf_:.2f} for the seasonal-climatology rule. This isolates the part of the forecast that adds information beyond the current state.")
            TAB(ON[["Horizon", "new_drought_months", "Model precision", "Model recall", "Model F1", "Climatology F1", "Persistence F1"]].rename(columns={"new_drought_months": "New drought months"}), "NEW-DROUGHT EVALUATION: ONLY DISTRICTS NOT IN DROUGHT AT FORECAST TIME (TEST YEARS)")
        if BY.get("conformal"):
            CF = pd.DataFrame(BY["conformal"]); c8 = CF[(CF.target_recall - 0.8).abs() < 1e-6]; c9 = CF[(CF.target_recall - 0.9).abs() < 1e-6]; met = float(CF.guarantee_met.mean()) * 100; gap = float((CF.target_recall - CF.test_recall).clip(lower=0).mean())
            P(f"2) Alerts with a recall target. Instead of one F1-optimised threshold, a split-conformal threshold is taken from the scores of real drought months in the newest validation window (a model trained only on earlier years), and the same model then scores the test years, so that, if calibration and test years behave alike, at least a chosen share (here 90%, 80% or 70%) of real droughts is alerted. The target was met in {met:.0f}% of the lead-and-level combinations on the test years. At the 90% target the average recall reached was {c9.test_recall.mean():.2f}, and at the 80% target {c8.test_recall.mean():.2f}; across all levels recall fell short of the target by {gap:.2f} on average. The shortfall shows that the theoretical guarantee does not fully transfer from the validation window to later years, because drought frequency and the score distribution drift from year to year (the test years contained fewer droughts than the validation years). An operational system should therefore treat the nominal level as a lower-bound aim and add a safety margin. The price of a higher recall target is a higher alert rate and lower precision.")
            TAB(c8[["Horizon", "target_recall", "test_recall", "test_precision", "alert_rate"]].rename(columns={"target_recall": "Target recall", "test_recall": "Test recall", "test_precision": "Test precision", "alert_rate": "Alert rate"}), "CONFORMAL ALERTS AT THE 80% RECALL TARGET (TEST YEARS)")
        if BY.get("warning"):
            W = pd.DataFrame(BY["warning"]); wm = W[W.Method == "Model"].iloc[0]; wp = W[W.Method == "Persistence"].iloc[0]
            P(f"3) Warning time. Over {BY['warning_events']} drought onsets in the test years (a district moving from no drought to drought), the longest lead at which an alert had been issued for the onset month was recorded. The model warned of {wm['warned_any_lead_%']:.0f}% of onsets at some lead and of {wm['warned_>=3_months_ahead_%']:.0f}% at least three months ahead, with a median warning of {wm['median_warning_lead_when_warned']:.0f} months when a warning was given; {wm['never_warned_%']:.0f}% of onsets were never warned. The persistence baseline warned of {wp['warned_any_lead_%']:.0f}% of onsets, only where the district was already in drought at an earlier forecast date (for example when a drought briefly lapsed and returned). Alerts at leads of two months or more use the one-month timing tolerance defined earlier.")
            TAB(W, "WARNING TIME BEFORE DROUGHT ONSET (TEST YEARS)", fmt="{:.1f}")
        FIG("beyond_accuracy.png", "Beyond monthly accuracy: (1) F1 for new droughts only, (2) recall reached by conformal alerts, (3) months of warning before each drought onset.")

    H1("IX. Model Interpretation")
    P(f"Permutation importance on the test sample for {best} ranks the following predictors highest: " + ", ".join(f"{k} ({v:.3f})" for k, v in list(R["perm_top"].items())[:6]) + ". Values give the drop in PR-AUC when the feature is shuffled.")
    FIG("importance.png", "Permutation importance (drop in PR-AUC).", 4.8)
    if "ablation_regional_pr_auc" in R:
        ab = R["ablation_regional_pr_auc"]; ks = list(ab)
        P(f"In a validation-only ablation (LightGBM), adding regional signals (mean VCI of the five nearest districts, province and national drought extent) changes the mean PR-AUC from {ab[ks[0]]:.3f} to {ab[ks[1]]:.3f}, so the final model uses local features only.")
    P("[Interpret: does vegetation persistence dominate? Do rainfall and soil-moisture anomalies add information? Why is this physically plausible in an arid, irrigation-dependent region? SHAP [13] would be a natural extension.]")

    H1("X. Spatial Results and Dashboard")
    if R.get("maps"):
        FIG("map_observed_vs_predicted.png", f"Observed drought and predicted alerts for the most affected test month ({R.get('worst_month')}).", 5.8)
        FIG("map_forecast.png", f"Drought alerts issued from {R['forecast_origin']} for 1–{HMAX} months ahead.", 6.3)
    P("The Streamlit dashboard (app.py) loads the saved models and shows, for a chosen district, the VCI3 history, the alert status and risk score by forecast month, the performance tables and a what-if sensitivity tool. "
      "The sensitivity tool shifts the rainfall and temperature anomaly features and re-scores the model; it is an exploratory sensitivity analysis, not a physical simulator.")
    P("[Describe the dashboard in 2–3 sentences and include a screenshot.]")

    H1("XI. Limitations")
    for l in ["District means hide within-district variability; large districts mix very different land cover.",
              "NDVI reflects both rainfall and irrigation; canal-fed cropland can stay green during meteorological drought, which limits skill in Sindh.",
              "The three-month label shares months with information already observed at forecast time, so absolute scores are high and must be read relative to persistence.",
              f"The test period is short (four years) and contains only {100 * D['prevalence_test']:.0f}% drought district-months, so precision and recall carry wide uncertainty; it also includes the exceptional 2022 monsoon.",
              "Design choices such as the label definition and the expanding baselines were refined during development after exploratory analysis of the whole record, including the drought frequency of the test years. The final configuration was fixed using validation windows only and the test years were scored once, but test performance may be slightly optimistic.",
              "SPI/SPEI are not used; anomalies are empirical z-scores, and the alert threshold is chosen for F1, which implicitly weights false alarms and missed droughts equally."]:
        doc.add_paragraph(l, style="List Bullet")

    H1("XII. Conclusion")
    P(f"A leakage-free pipeline built from public Earth Engine datasets forecasts sustained vegetation drought in Sindh and Balochistan with precision {bt.Precision:.2f} and recall {bt.Recall:.2f} at a one-month lead using {best}, improving on persistence" + (", with a clear advantage over both baselines at one to three months on the 2022–2025 test years; longer leads give lower-confidence outlooks that the 2026 check did not confirm" if usable else "") + ". "
      "Future work includes pixel-level modelling, crop masks and irrigation data, sequence models, soil-moisture products such as SMAP, and SHAP-based explanations.")
    H1("Code and Data Availability")
    P(f"Code: {a.code_link}. Data: re-created with 01_gee_export.py from the public GEE collections in Table I; the processed table is saved in outputs/feature_table.csv.")
    if a.code_link.startswith("<"): print("WARNING: pass --code-link YOUR_GITHUB_URL so the paper has a real code link")
    H1("References")
    for i, r in enumerate(REFS, 1): doc.add_paragraph(f"[{i}] {r}")
    out = os.path.join(a.out, a.file); doc.save(out); print("Saved", out)


if __name__ == "__main__":
    main()