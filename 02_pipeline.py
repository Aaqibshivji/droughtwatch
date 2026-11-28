"""
STEP 2 - Full analysis: leakage-free drought EARLY WARNING (classification) with an adaptive, sustained-drought label.

Design (see the paper, Sections IV and XI):
  * Baselines (VCI min/max, anomalies) use an EXPANDING window of past years only, so the "normal" range adapts to the
    greening trend and nothing from the future is ever used.
  * Label = next-month VCI of the 3-month-mean NDVI (VCI3) < 35, i.e. SUSTAINED poor vegetation, which is less noisy than a
    single 16-day-composite month. Persistence is evaluated on the SAME label, so the comparison is fair.
  * Five classifiers tuned with rolling-origin temporal folds (PR-AUC); alert threshold chosen on pooled out-of-fold
    validation predictions; the test years (2022-2025) are scored ONCE.

    python 02_pipeline.py                       # uses data/raw (real data)     ~10-20 min
    python 02_pipeline.py --fast
    python 02_pipeline.py --first 2027-01 --n 9  # forecast window (default: FORECAST_FIRST / FORECAST_MONTHS in dw_config.py = Dec, 9 months)

Forecast output: for every district and every calendar month of the window a drought PROBABILITY (%, isotonic-calibrated on the validation
folds), an alert flag, a risk level and the main REASONS (drivers whose neutralisation lowers the probability the most).
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score, balanced_accuracy_score, matthews_corrcoef,
                             average_precision_score, roc_auc_score, precision_recall_curve, confusion_matrix)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from dw_config import *
from dw_features import load_raw, clean
from dw_build_features import build, neighbour_map, model_features, add_clim_target, FEATS, LOCAL, REGIONAL

warnings.filterwarnings("ignore"); plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .25, "font.size": 9})
ap_ = argparse.ArgumentParser(); ap_.add_argument("--raw-dir", default="data/raw"); ap_.add_argument("--out", default="outputs")
ap_.add_argument("--fast", action="store_true")
ap_.add_argument("--no-era5", action="store_true", help="drop ERA5-Land inputs (released ~3 months late) so forecasts can start from a later month")
ap_.add_argument("--max-horizon", type=int, default=None, help="longest lead in months (default from dw_config)")
ap_.add_argument("--indices", default="data/external/climate_indices.csv", help="optional CSV with columns date, oni, dmi")
ap_.add_argument("--first", default=FORECAST_FIRST, help="first forecast calendar month, YYYY-MM (default: dw_config.FORECAST_FIRST)")
ap_.add_argument("--n", type=int, default=FORECAST_MONTHS, help="number of calendar months to forecast (default: dw_config.FORECAST_MONTHS)")
ap_.add_argument("--from-lead", type=int, default=LONG_LEAD_FROM, help="first lead with own tuning + seasonal feature + recency threshold (0 = off, previous behaviour)")
ap_.add_argument("--lead-iter", type=int, default=None, help="random-search iterations per model for each long lead (default dw_config.LONG_LEAD_ITER; 2 with --fast)")
a = ap_.parse_args()
a.from_lead = max(a.from_lead, 2) if a.from_lead else 0; a.lead_iter = a.lead_iter or (2 if a.fast else LONG_LEAD_ITER)
FIG, TAB = f"{a.out}/figures", f"{a.out}/tables"
for d in (FIG, TAB, f"{a.out}/models"): os.makedirs(d, exist_ok=True)
FOLDS = [(2013, 2014), (2015, 2016), (2017, 2018), (2019, 2021)]      # rolling-origin validation windows (by TARGET year)
FINAL_TRAIN_END, TEST0, TEST1 = 2021, 2022, 2025
R = {"demo_data": "demo" in a.raw_dir, "fast": a.fast, "label": ("VCI3(t+h) < 35" if TIMING_TOLERANCE == 0 else f"VCI3 < 35 in month t+h or within {TIMING_TOLERANCE} month(s) either side"), "timing_tolerance": TIMING_TOLERANCE, "folds": FOLDS}


def savefig(f, p): f.tight_layout(); f.savefig(p, bbox_inches="tight"); plt.close(f)


def metrics(y, p, s=None):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    m = {"Precision": precision_score(y, p, zero_division=0), "Recall": recall_score(y, p, zero_division=0), "F1": f1_score(y, p, zero_division=0),
         "Accuracy": accuracy_score(y, p), "BalancedAcc": balanced_accuracy_score(y, p), "MCC": matthews_corrcoef(y, p), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}
    if s is not None and 0 < y.sum() < len(y): m["PR_AUC"] = average_precision_score(y, s); m["ROC_AUC"] = roc_auc_score(y, s)
    return m


# ------------------------------------------------------------------------------ data
raw, info = load_raw(a.raw_dir); cl, crep = clean(raw)
nb = neighbour_map(cl.adm2_code.unique(), os.path.join(a.raw_dir, "districts.geojson"))
IDX = None
if os.path.exists(a.indices) and not ("demo" in a.raw_dir and a.indices == "data/external/climate_indices.csv"):
    IDX = pd.read_csv(a.indices, parse_dates=["date"]); IDX["date"] = IDX["date"].dt.to_period("M").dt.to_timestamp(); IDX = IDX.groupby("date").first().sort_index(); IDX = IDX.reindex(pd.date_range(IDX.index.min(), IDX.index.max() + pd.DateOffset(months=12), freq="MS")); IDX.index.name = "date"
    _last = IDX.apply(lambda c: c.last_valid_index()); IDX = IDX.ffill(limit=8).reset_index()      # newest ENSO/IOD months are often unpublished: carry the last known value forward (they change slowly) so the forecast origin is not pushed back
    print("climate indices loaded:", [c for c in IDX.columns if c != "date"], "| last published month:", {k: f"{v:%Y-%m}" for k, v in _last.items() if v is not None})
F = build(cl, nb, idx=IDX).sort_values(["adm2_code", "date"]).reset_index(drop=True)
FEATS = model_features(F, use_era5=not a.no_era5)
ORIGIN = F.dropna(subset=FEATS).date.max()                                   # latest month for which every model input exists (rainfall of the newest month is filled, see dw_features.fill_recent_rainfall)
FIRST = pd.Timestamp(a.first + "-01"); H0 = (FIRST.year - ORIGIN.year) * 12 + FIRST.month - ORIGIN.month
if H0 < 1: raise SystemExit(f"--first {a.first} must be after the latest data month {ORIGIN:%Y-%m}")
FH = tuple(range(H0, H0 + a.n))                                               # leads (months after ORIGIN) that make up the displayed forecast window
HZ = tuple(range(1, (a.max_horizon or max(max(FH), max(HORIZONS))) + 1))     # all leads that get a model (1 .. last forecast month)
CLIM_ON = bool(CLIM_TARGET_FEATURE and a.from_lead and a.from_lead <= max(HZ))
if CLIM_ON: F = add_clim_target(F, HZ)                                      # adds clim_h1..clim_hN (seasonal drought history of the target month, past-only)


def feats_for(h): return list(FEATS) + ["clim_target"] if CLIM_ON and a.from_lead and h >= a.from_lead else list(FEATS)
print(f"forecast origin {ORIGIN:%Y-%m} | forecast window {FIRST:%b %Y} .. {(FIRST + pd.DateOffset(months=a.n - 1)):%b %Y} = leads {FH[0]}..{FH[-1]} | rainfall filled for: {crep['precip_tail_fill']}")
last_valid = {c: str(cl.loc[cl[c].notna(), "date"].max().date()) for c in ["precip_mm", "temp_c", "soil_moisture", "pet_mm", "ndvi", "lst_c"]}
print("latest month with data per input:", last_valid, "| ERA5 inputs", "EXCLUDED" if a.no_era5 else "used", "| features:", len(FEATS))
F.to_csv(f"{a.out}/feature_table.csv", index=False)

# ------------------------------------------------------------------------------ EDA (summary statistics + figures)
NUMV = ["precip_mm", "temp_c", "soil_moisture", "pet_mm", "ndvi", "lst_c"]
cl[NUMV].describe().T.round(3).to_csv(f"{TAB}/summary_stats.csv")
miss = pd.Series({k: v["missing_pct_before"] for k, v in crep["per_variable"].items()})
fig, ax = plt.subplots(figsize=(5.5, 3)); ax.bar(miss.index, miss.values, color="#4C72B0"); ax.set_ylabel("Missing before cleaning (%)"); ax.tick_params(axis="x", rotation=30); savefig(fig, f"{FIG}/eda_missing.png")
Fp = F.dropna(subset=["vci3"])
fig, ax = plt.subplots(figsize=(8, 3.2))
for pv, g_ in Fp.groupby("province"): m_ = g_.groupby("date").vci3.mean(); ax.plot(m_.index, m_.values, lw=1, label=pv)
ax.axhline(DROUGHT_VCI, color="r", ls="--", lw=.8, label="Drought threshold (35)")
ax.axvspan(pd.Timestamp("2013-01-01"), pd.Timestamp("2021-12-31"), color="orange", alpha=.12, label="Validation windows"); ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31"), color="green", alpha=.12, label="Test")
ax.set_ylabel("Mean VCI3 (3-month smoothed)"); ax.legend(fontsize=7, ncol=3); savefig(fig, f"{FIG}/eda_vci3_timeseries.png")
fig, axs = plt.subplots(1, 3, figsize=(10, 3))
for pv, g_ in cl.groupby("province"):
    for ax, v, t_ in zip(axs, ["precip_mm", "ndvi", "temp_c"], ["Rainfall (mm/month)", "NDVI", "Temperature (°C)"]): ax.plot(range(1, 13), g_.groupby("month")[v].mean(), marker="o", ms=3, label=pv); ax.set_title(t_); ax.set_xlabel("Month")
axs[0].legend(fontsize=7); savefig(fig, f"{FIG}/eda_seasonal.png")
cc = ["precip_mm", "precip_sum3", "soil_moisture", "temp_c", "pet_mm", "ndvi", "lst_c", "vci_e", "vci3"]; C_ = F[cc].corr()
fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(C_, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False); ax.set_xticks(range(len(cc))); ax.set_xticklabels(cc, rotation=60, ha="right"); ax.set_yticks(range(len(cc))); ax.set_yticklabels(cc)
for i in range(len(cc)):
    for j in range(len(cc)): ax.text(j, i, f"{C_.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
fig.colorbar(im, shrink=.8); savefig(fig, f"{FIG}/eda_correlation.png"); C_.round(3).to_csv(f"{TAB}/correlation.csv")
fq = F.dropna(subset=["dr3"]).groupby(["district", "province"]).dr3.mean().sort_values(ascending=False); fq.rename("drought_freq").to_csv(f"{TAB}/drought_frequency_by_district.csv")
fig, ax = plt.subplots(figsize=(6, 4)); top = fq.head(15)[::-1]; ax.barh([f"{x} ({y[:3]})" for x, y in top.index], 100 * top.values, color="#C44E52"); ax.set_xlabel("% of months in drought (VCI3<35)"); savefig(fig, f"{FIG}/eda_drought_freq.png")
fig, ax = plt.subplots(figsize=(5, 4)); hb = ax.hexbin(Fp.precip_sum3, Fp.vci3, gridsize=40, bins="log", cmap="viridis", mincnt=1); ax.set_xlabel("3-month rainfall (mm)"); ax.set_ylabel("VCI3"); fig.colorbar(hb, label="log10(count)"); savefig(fig, f"{FIG}/eda_rain_vs_vci3.png")
R["eda"] = {"mean_vci3": float(Fp.vci3.mean()), "drought_share_all": float(F.dr3.mean()), "top_district": fq.index[0][0], "top_district_freq": float(fq.iloc[0])}


def with_target(h):
    d = F.copy(); g = d.groupby("adm2_code"); d["ty"] = g["year"].shift(-h); d["tdate"] = g["date"].shift(-h)
    ks = [k for k in range(-TIMING_TOLERANCE, TIMING_TOLERANCE + 1) if h + k >= 1] if h >= 2 else [0]            # months around the target month (never including today); lead 1 stays the exact month
    yy = pd.concat([g["dr3"].shift(-(h + k)) for k in ks], axis=1); d["y"] = yy.max(axis=1).where(yy.notna().all(axis=1))        # drought in ANY of those months
    cc = pd.concat([g["clim_freq"].shift(-(h + k)) for k in ks], axis=1); d["clim_t"] = cc.max(axis=1).where(cc.notna().all(axis=1))
    d["tvci"] = g["vci3"].shift(-h); d["pers"] = (d.vci3 < DROUGHT_VCI).astype(float); d.loc[d.vci3.isna(), "pers"] = np.nan; d["pers_s"] = -d.vci3
    if CLIM_ON and f"clim_h{h}" in d.columns: d["clim_target"] = d[f"clim_h{h}"]
    return d.dropna(subset=feats_for(h) + ["y", "ty"])


D1 = with_target(1)
dev = D1[D1.ty <= FINAL_TRAIN_END]; test = D1[(D1.ty >= TEST0) & (D1.ty <= TEST1)]; post = D1[D1.ty > TEST1]
R["data"] = {"date_min": str(cl.date.min().date()), "date_max": str(cl.date.max().date()), "provinces": sorted(cl.province.unique().tolist()), "cleaning": crep["per_variable"], "duplicates_dropped": info["duplicates_dropped"], "rows_raw": info["rows_raw"], "districts": int(cl.adm2_code.nunique()), "rows_clean": int(len(cl)), "features": len(FEATS), "dev_rows": int(len(dev)), "test_rows": int(len(test)),
             "dev_first_target_year": int(dev.ty.min()), "prevalence_dev": float(dev.y.mean()), "prevalence_test": float(test.y.mean()), "cleaning_dropped": crep["districts_dropped"], "last_valid_date": last_valid, "post_test_rows": int(len(post))}
R.update({"precip_tail_fill": crep["precip_tail_fill"], "forecast_leads_shown": list(FH), "forecast_first": a.first, "no_era5": bool(a.no_era5), "indices_used": [c for c in FEATS if c.startswith(("oni_l", "dmi_l"))], "horizon_list": list(HZ)})
print("dev rows", len(dev), "| test rows", len(test), "| prevalence dev/test", round(dev.y.mean(), 3), round(test.y.mean(), 3))
yr = F.dropna(subset=["dr3"]).groupby("year").dr3.mean()
fig, ax = plt.subplots(figsize=(7, 3)); ax.bar(yr.index, 100 * yr.values, color="#4C72B0"); ax.axvspan(FOLDS[0][0] - .5, FINAL_TRAIN_END + .5, color="orange", alpha=.12, label="Development / validation")
ax.axvspan(TEST0 - .5, TEST1 + .5, color="green", alpha=.15, label="Test"); ax.set_ylabel("% district-months in drought"); ax.legend(fontsize=7); savefig(fig, f"{FIG}/prevalence.png")
R["prevalence_by_year"] = {int(k): float(v) for k, v in yr.items()}

# ------------------------------------------------------------------------------ rolling-origin tuning / thresholds
idx_folds = []
for lo, hi in FOLDS:
    tr = np.where(dev.ty.values < lo)[0]; va = np.where((dev.ty.values >= lo) & (dev.ty.values <= hi))[0]
    if len(tr) > 300 and len(va): idx_folds.append((tr, va))
pos_w = float((1 - dev.y.mean()) / max(dev.y.mean(), 1e-3)); n = 3 if a.fast else 15
space = {
    "Logistic Regression": (Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=3000))]), {"m__C": loguniform(1e-3, 1e2), "m__class_weight": [None, "balanced"]}, n),
    "SVM (RBF)": (Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", probability=False, cache_size=1000))]),
                  {"m__C": loguniform(.3, 30), "m__gamma": loguniform(1e-3, 1e-1), "m__class_weight": [None, "balanced"]}, 2 if a.fast else 8),
    "Random Forest": (RandomForestClassifier(n_jobs=-1, random_state=SEED), {"n_estimators": [150, 300] if a.fast else [200, 400], "max_depth": [6, 10, 16, None], "min_samples_leaf": [1, 3, 5, 10],
                                                                          "max_features": [0.3, 0.5, "sqrt"], "class_weight": [None, "balanced_subsample"]}, n),
    "XGBoost": (XGBClassifier(tree_method="hist", n_jobs=-1, random_state=SEED, eval_metric="logloss"),
                {"n_estimators": randint(150, 300) if a.fast else randint(200, 600), "learning_rate": loguniform(.02, .2), "max_depth": randint(3, 8), "subsample": uniform(.6, .4),
                 "colsample_bytree": uniform(.5, .5), "min_child_weight": randint(1, 10), "scale_pos_weight": [1.0, pos_w / 2, pos_w]}, n),
    "LightGBM": (LGBMClassifier(n_jobs=-1, random_state=SEED, verbose=-1), {"n_estimators": randint(150, 300) if a.fast else randint(200, 600), "learning_rate": loguniform(.02, .2),
                 "num_leaves": randint(15, 80), "subsample": uniform(.6, .4), "subsample_freq": [1], "colsample_bytree": uniform(.5, .5), "min_child_samples": randint(10, 60),
                 "class_weight": [None, "balanced"]}, n),
}


def score(m, X): return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


def pooled_oof(est, feats, d, folds):
    ys, ss, fold_ap = [], [], []
    for tr, va in folds:
        m = clone(est).fit(d.iloc[tr][feats], d.iloc[tr].y); s = score(m, d.iloc[va][feats]); y = d.iloc[va].y.values
        ys.append(y); ss.append(s); fold_ap.append(average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan)
    return np.concatenate(ys), np.concatenate(ss), fold_ap


def best_thr(y, s, w=None):
    """F1-maximising threshold; w = optional sample weights (recency weighting for long leads)."""
    c = np.unique(np.quantile(s, np.linspace(0.30, 0.999, 400))); f = [f1_score(y, (s >= t).astype(int), sample_weight=w, zero_division=0) for t in c]; return float(c[int(np.argmax(f))])


rows, store = [], {}
Xte, yte = test[FEATS], test.y.values.astype(int)
for name, (est, sp, ni) in space.items():
    print("tuning", name, "...")
    rs = RandomizedSearchCV(est, sp, n_iter=ni, cv=idx_folds, scoring="average_precision", random_state=SEED, refit=False,
                            n_jobs=1 if name in ("Random Forest", "XGBoost", "LightGBM") else -1).fit(dev[FEATS], dev.y)
    tuned = clone(est).set_params(**rs.best_params_)
    yv, sv, fold_ap = pooled_oof(tuned, FEATS, dev, idx_folds); t = best_thr(yv, sv)
    mv = metrics(yv.astype(int), (sv >= t).astype(int), sv)
    final = clone(tuned).fit(dev[FEATS], dev.y); st = score(final, Xte); mt = metrics(yte, (st >= t).astype(int), st)
    rows += [{"Model": name, "split": "validation (rolling folds)", "threshold": t, **mv}, {"Model": name, "split": "test", "threshold": t, **mt}]
    store[name] = {"final": final, "tuned": tuned, "t": t, "st": st, "fold_ap": fold_ap, "cv": float(rs.best_score_), "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()}, "pv_y": yv, "pv_s": sv}
    print(f"   validation: P {mv['Precision']:.3f} R {mv['Recall']:.3f} F1 {mv['F1']:.3f} PR-AUC {mv['PR_AUC']:.3f} | test: P {mt['Precision']:.3f} R {mt['Recall']:.3f} F1 {mt['F1']:.3f} Acc {mt['Accuracy']:.3f}")

# sixth candidate: probability average of the tuned Random Forest and tuned LightGBM (often steadier at longer leads); chosen only if it wins on validation PR-AUC
if USE_ENSEMBLE:
    print("evaluating ensemble (Random Forest + LightGBM) ...")
    ens = VotingClassifier([("rf", clone(store["Random Forest"]["tuned"])), ("lgbm", clone(store["LightGBM"]["tuned"]))], voting="soft")
    yv, sv, fold_ap = pooled_oof(ens, FEATS, dev, idx_folds); t = best_thr(yv, sv)
    mv = metrics(yv.astype(int), (sv >= t).astype(int), sv)
    final = clone(ens).fit(dev[FEATS], dev.y); st = score(final, Xte); mt = metrics(yte, (st >= t).astype(int), st)
    rows += [{"Model": "Ensemble (RF + LightGBM)", "split": "validation (rolling folds)", "threshold": t, **mv}, {"Model": "Ensemble (RF + LightGBM)", "split": "test", "threshold": t, **mt}]
    store["Ensemble (RF + LightGBM)"] = {"final": final, "tuned": ens, "t": t, "st": st, "fold_ap": fold_ap, "cv": float(np.nanmean(fold_ap)), "params": {}, "pv_y": yv, "pv_s": sv}
    print(f"   validation: P {mv['Precision']:.3f} R {mv['Recall']:.3f} F1 {mv['F1']:.3f} PR-AUC {mv['PR_AUC']:.3f} | test: P {mt['Precision']:.3f} R {mt['Recall']:.3f} F1 {mt['F1']:.3f} Acc {mt['Accuracy']:.3f}")

# baselines on the SAME label
pv_idx = np.concatenate([va for _, va in idx_folds])
mv = metrics(dev.iloc[pv_idx].y.values.astype(int), dev.iloc[pv_idx].pers.values.astype(int), dev.iloc[pv_idx].pers_s.values)
mt = metrics(yte, test.pers.values.astype(int), test.pers_s.values)
rows += [{"Model": "Persistence (VCI3 t < 35)", "split": "validation (rolling folds)", "threshold": DROUGHT_VCI, **mv}, {"Model": "Persistence (VCI3 t < 35)", "split": "test", "threshold": DROUGHT_VCI, **mt}]
prior = float(dev.y.mean()); rng = np.random.default_rng(SEED); rnd = (rng.random(len(yte)) < prior).astype(int)
rows.append({"Model": "Random guess (training base rate)", "split": "test", "threshold": np.nan, **metrics(yte, rnd)})
cy = np.concatenate([dev.iloc[va].y.values for _, va in idx_folds]).astype(int); cs = np.concatenate([dev.iloc[va].clim_t.fillna(prior).values for _, va in idx_folds]); tc = best_thr(cy, cs)
rows += [{"Model": "Seasonal climatology", "split": "validation (rolling folds)", "threshold": tc, **metrics(cy, (cs >= tc).astype(int), cs)},
         {"Model": "Seasonal climatology", "split": "test", "threshold": tc, **metrics(yte, (test.clim_t.fillna(prior).values >= tc).astype(int), test.clim_t.fillna(prior).values)}]
M = pd.DataFrame(rows); M.to_csv(f"{TAB}/classifier_metrics.csv", index=False)
best = max(store, key=lambda k: np.nanmean(store[k]["fold_ap"]))             # chosen on validation PR-AUC (mean over folds)
R.update({"best": best, "params": {k: v["params"] for k, v in store.items()}, "cv_pr_auc": {k: v["cv"] for k, v in store.items()},
          "fold_pr_auc": {k: [None if np.isnan(x) else float(x) for x in v["fold_ap"]] for k, v in store.items()}, "metrics": M.round(4).to_dict("records")})
print("best on validation PR-AUC:", best)

# ------------------------------------------------------------------------------ ablation: regional features (validation only)
try:
    est = clone(store["LightGBM"]["tuned"]); ab = {}
    for nm, fs in [("Local features", FEATS), ("Local + regional (neighbour/province/national)", FEATS + REGIONAL)]:
        dd = with_target(1); dd = dd[dd.ty <= FINAL_TRAIN_END].dropna(subset=fs)
        fl = []
        for lo, hi in FOLDS:
            trr, vaa = dd[dd.ty < lo], dd[(dd.ty >= lo) & (dd.ty <= hi)]
            if len(trr) > 300 and len(vaa) and 0 < vaa.y.sum(): fl.append(average_precision_score(vaa.y, score(clone(est).fit(trr[fs], trr.y), vaa[fs])))
        ab[nm] = float(np.mean(fl))
    R["ablation_regional_pr_auc"] = ab; print("ablation:", ab)
except Exception as e: print("ablation skipped:", e)

# ------------------------------------------------------------------------------ test comparison, bootstrap, figures
B, Mt = store[best], M[(M.split == "test")].set_index("Model")
pred_b = (B["st"] >= B["t"]).astype(int); pred_p = test.pers.values.astype(int); dts = test.tdate.values; ud = np.unique(dts)


def counts(p):
    df = pd.DataFrame({"d": dts, "tp": (p & yte), "fp": (p & (1 - yte)), "fn": ((1 - p) & yte)}).groupby("d").sum().reindex(ud); return df.tp.values, df.fp.values, df.fn.values


tb, fb, nb_ = counts(pred_b); tp_, fp_, np_ = counts(pred_p); rg = np.random.default_rng(SEED); gains = []
f1f = lambda t, f, n: 2 * t.sum() / max(2 * t.sum() + f.sum() + n.sum(), 1)
for _ in range(2000):
    ix = rg.integers(0, len(ud), len(ud)); gains.append(f1f(tb[ix], fb[ix], nb_[ix]) - f1f(tp_[ix], fp_[ix], np_[ix]))
R["bootstrap_f1_gain"] = {"mean": float(np.mean(gains)), "ci95": [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))], "p_better": float(np.mean(np.array(gains) > 0))}
fig, ax = plt.subplots(figsize=(5.8, 4.2))
for nme, v in store.items():
    p, r, _ = precision_recall_curve(yte, v["st"]); ax.plot(r, p, lw=2.4 if nme == best else 1, label=nme)
pe = Mt.loc["Persistence (VCI3 t < 35)"]; ax.scatter(pe.Recall, pe.Precision, marker="s", color="red", zorder=3, label="Persistence"); ax.axhline(yte.mean(), color="gray", ls=":", lw=.8)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=7); savefig(fig, f"{FIG}/test_pr.png")
b = Mt.loc[best]; fig, ax = plt.subplots(figsize=(3.6, 3.2)); cm = np.array([[b.TN, b.FP], [b.FN, b.TP]]); ax.imshow(cm, cmap="Blues"); ax.grid(False)
for i in range(2):
    for j in range(2): ax.text(j, i, int(cm[i, j]), ha="center", va="center")
ax.set_xticks([0, 1]); ax.set_xticklabels(["No drought", "Drought"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["No drought", "Drought"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Observed"); ax.set_title(best, fontsize=9); savefig(fig, f"{FIG}/confusion.png")
fig, ax = plt.subplots(figsize=(6.2, 3.4)); fa = np.array([np.nan if x is None else x for x in R["fold_pr_auc"][best]]); xs = [f"{lo}–{hi}" for (lo, hi), _ in zip(FOLDS, fa)] if len(fa) == len(FOLDS) else range(len(fa))
ax.bar(range(len(fa)), fa, color="#4C72B0"); ax.set_xticks(range(len(fa))); ax.set_xticklabels(list(xs)); ax.set_ylabel(f"PR-AUC ({best})"); ax.set_xlabel("Validation window"); savefig(fig, f"{FIG}/validation_folds.png")

# ------------------------------------------------------------------------------ lead time (direct models for each horizon)
hrows, prow, hmodels, hcal, calib = [], [], {}, {}, {}
TS, VAL, TCL, CAL = {}, {}, {}, {}                    # per lead: test-year scores, validation out-of-fold scores, climatology threshold (used by the "beyond monthly accuracy" analysis)
LEAD_FEATS, LEAD_PICK, LCAND, LCOMP = {}, {}, [], []
OLD = "Previous setup (lead-1 model, no seasonal feature)"
for h in HZ:
    long_ = bool(a.from_lead) and h >= a.from_lead; FL = feats_for(h)
    Dh = with_target(h); dv = Dh[Dh.ty <= FINAL_TRAIN_END]; th = Dh[(Dh.ty >= TEST0) & (Dh.ty <= TEST1)]; tpost = Dh[Dh.ty > TEST1]
    fh = []
    for lo, hi in FOLDS:
        tr = np.where(dv.ty.values < lo)[0]; va = np.where((dv.ty.values >= lo) & (dv.ty.values <= hi))[0]
        if len(tr) > 300 and len(va): fh.append((tr, va))
    if not long_:
        est_b, pick = B["tuned"], best; yv, sv, _ = pooled_oof(est_b, FEATS, dv, fh); t = best_thr(yv, sv)
    else:
        # long leads: compare the previous setup with models tuned for THIS lead (with the seasonal-history feature) on the validation windows only
        cands = {OLD: (B["tuned"], list(FEATS))}
        if CLIM_ON: cands["Previous model + seasonal-history feature"] = (B["tuned"], FL)
        tuned_ = {}
        for nm in ("Logistic Regression", "Random Forest", "LightGBM"):
            est0, sp, _n = space[nm]
            rs_ = RandomizedSearchCV(est0, sp, n_iter=a.lead_iter, cv=fh, scoring="average_precision", random_state=SEED, refit=False, n_jobs=-1 if nm == "Logistic Regression" else 1).fit(dv[FL], dv.y)
            tuned_[nm] = clone(est0).set_params(**rs_.best_params_); cands[f"{nm} (tuned for lead {h})"] = (tuned_[nm], FL)
        cands[f"Ensemble RF + LightGBM (tuned for lead {h})"] = (VotingClassifier([("rf", clone(tuned_["Random Forest"])), ("lgbm", clone(tuned_["LightGBM"]))], voting="soft"), FL)
        res = {nm: pooled_oof(e_, fl_, dv, fh) for nm, (e_, fl_) in cands.items()}
        apm = {nm: float(np.nanmean(r_[2])) for nm, r_ in res.items()}
        pick = max(apm, key=apm.get); est_b, FL = cands[pick]; yv, sv = res[pick][0], res[pick][1]               # chosen on validation PR-AUC only
        wv = np.concatenate([np.full(len(va), k + 1.0) for k, (_, va) in enumerate(fh)])                          # newer validation windows weigh more
        t = best_thr(yv, sv, wv if RECENT_THRESHOLD else None)
        for nm, r_ in res.items(): LCAND.append({"Horizon": h, "Candidate": nm, "Val PR-AUC (mean folds)": apm[nm], "Val F1 (pooled, own threshold)": f1_score(r_[0].astype(int), (r_[1] >= best_thr(r_[0], r_[1])).astype(int), zero_division=0), "Selected": bool(nm == pick)})
        lastn = len(fh[-1][1])

        def vrow(cfg, nm, y_, s_, fap_, thr_, feats_, mdl_):
            p_ = (s_ >= thr_).astype(int); yl, pl = y_[-lastn:].astype(int), p_[-lastn:]
            return {"Horizon": h, "Setup": cfg, "Model": nm, "Val PR-AUC (mean folds)": float(np.nanmean(fap_)), "Val F1 (pooled)": f1_score(y_.astype(int), p_, zero_division=0), "Val F1 (last window)": f1_score(yl, pl, zero_division=0),
                    "Val precision (last window)": precision_score(yl, pl, zero_division=0), "Val recall (last window)": recall_score(yl, pl, zero_division=0), "threshold": thr_, "_f": feats_, "_m": mdl_}
        t_old = best_thr(res[OLD][0], res[OLD][1])
        r_old, r_new = vrow("Previous", best, res[OLD][0], res[OLD][1], res[OLD][2], t_old, list(FEATS), clone(B["tuned"])), vrow("New", pick, yv, sv, res[pick][2], t, FL, clone(est_b))
    cyv = np.concatenate([dv.iloc[va].y.values for _, va in fh]).astype(int); csv_ = np.concatenate([dv.iloc[va].clim_t.fillna(prior).values for _, va in fh]); tcl = best_thr(cyv, csv_)
    VAL[h] = (np.asarray(yv).astype(int), np.asarray(sv, dtype=float)); TCL[h] = tcl
    tr_c, va_c = fh[-1]; mc_ = clone(est_b).fit(dv.iloc[tr_c][FL], dv.iloc[tr_c].y)                  # split-conformal: ONE model trained on the earlier years scores BOTH the newest validation window (calibration) and the test years
    CAL[h] = (dv.iloc[va_c].y.values.astype(int), score(mc_, dv.iloc[va_c][FL]), score(mc_, th[FL]) if len(th) else np.array([]))
    m_eval = clone(est_b).fit(dv[FL], dv.y); m_op = clone(est_b).fit(Dh[FL], Dh.y)         # m_op: refitted on ALL available targets for operational forecasts
    LEAD_FEATS[h], LEAD_PICK[h] = list(FL), pick
    hmodels[h] = (m_op, t); hcal[h] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv, yv)      # score -> probability, fitted on out-of-fold validation predictions only
    if len(th) >= 50 and th.y.sum() > 0: s_t = score(m_eval, th[FL]); calib[h] = {"brier_raw": float(brier_score_loss(th.y, s_t)), "brier_calibrated_test": float(brier_score_loss(th.y, hcal[h].predict(s_t))), "base_rate_brier": float(brier_score_loss(th.y, np.full(len(th), dv.y.mean())))}
    for part, dd, store_ in [("test", th, hrows), ("post-test", tpost, prow)]:
        if len(dd) < 50 or dd.y.sum() == 0: continue
        s_ = score(m_eval, dd[FL]); y_ = dd.y.values.astype(int); cc_ = dd.clim_t.fillna(prior).values
        if part == "test": TS[h] = dd[["adm2_code", "district", "tdate", "y", "pers"]].assign(s=s_, clim=cc_, alert=(s_ >= t).astype(int), s_conf=CAL[h][2]).reset_index(drop=True)
        store_.append({"Horizon": h, "Model": best, "Chosen": pick, "threshold": t, "rows": len(dd), **metrics(y_, (s_ >= t).astype(int), s_)})
        store_.append({"Horizon": h, "Model": "Persistence", "threshold": DROUGHT_VCI, "rows": len(dd), **metrics(y_, dd.pers.values.astype(int), dd.pers_s.values)})
        store_.append({"Horizon": h, "Model": "Seasonal climatology", "threshold": tcl, "rows": len(dd), **metrics(y_, (cc_ >= tcl).astype(int), cc_)})
    if long_ and len(th) >= 50 and th.y.sum() > 0:                     # final one-time test scoring of the previous and the new setup (selection above used validation only)
        yt_ = th.y.values.astype(int)
        for r_ in (r_old, r_new):
            mdl_ = clone(r_.pop("_m")).fit(dv[r_["_f"]], dv.y); pp_ = (score(mdl_, th[r_.pop("_f")]) >= r_["threshold"]).astype(int)
            r_["Test precision"], r_["Test recall"], r_["Test F1"] = precision_score(yt_, pp_, zero_division=0), recall_score(yt_, pp_, zero_division=0), f1_score(yt_, pp_, zero_division=0)
            LCOMP.append(r_)
H = pd.DataFrame(hrows); H.to_csv(f"{TAB}/horizon_metrics.csv", index=False); R["horizons"] = H.round(4).to_dict("records")
R["calibration_test"] = calib
R["lead_models"] = {int(k): v for k, v in LEAD_PICK.items()}; R["long_lead"] = {"from_lead": a.from_lead, "seasonal_feature": bool(CLIM_ON), "tune_iter": a.lead_iter, "recent_threshold": bool(RECENT_THRESHOLD and a.from_lead)}
if LCAND: LCd_ = pd.DataFrame(LCAND); LCd_.to_csv(f"{TAB}/lead_candidates.csv", index=False); R["lead_candidates"] = LCd_.round(4).to_dict("records")
if LCOMP:
    LCo_ = pd.DataFrame(LCOMP); LCo_.to_csv(f"{TAB}/lead_old_vs_new.csv", index=False); R["lead_old_vs_new"] = LCo_.round(4).to_dict("records")
    print("\n================ LONG LEADS: previous vs new setup (selection on validation; test scored once) ================")
    print(LCo_[["Horizon", "Setup", "Model", "Val PR-AUC (mean folds)", "Val F1 (last window)", "Test precision", "Test recall", "Test F1"]].round(3).to_string(index=False))
try:                                                                       # regional features re-checked at long leads (validation only; report, not switched on automatically)
    ab_l = {}
    for hh in [x for x in (3, 4, 6) if x in HZ and a.from_lead and x >= a.from_lead]:
        d0 = with_target(hh); d0 = d0[d0.ty <= FINAL_TRAIN_END]; ab_h = {}
        for nm, fs in [("Local features", feats_for(hh)), ("Local + regional", feats_for(hh) + REGIONAL)]:
            dd = d0.dropna(subset=fs); fl = []
            for lo, hi in FOLDS:
                trr, vaa = dd[dd.ty < lo], dd[(dd.ty >= lo) & (dd.ty <= hi)]
                if len(trr) > 300 and len(vaa) and 0 < vaa.y.sum(): fl.append(average_precision_score(vaa.y, score(clone(store["LightGBM"]["tuned"]).fit(trr[fs], trr.y), vaa[fs])))
            ab_h[nm] = float(np.mean(fl))
        ab_l[hh] = ab_h
    R["ablation_regional_by_lead"] = ab_l; print("regional ablation by lead:", ab_l)
except Exception as e: print("regional ablation by lead skipped:", e)
HP = pd.DataFrame(prow); R["horizons_post"] = HP.round(4).to_dict("records") if len(HP) else []
if len(HP): HP.to_csv(f"{TAB}/horizon_metrics_post_test.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(10, 3))
for ax, mname in zip(axs, ["Precision", "Recall", "F1"]):
    for who, sty in [(best, "-o"), ("Persistence", "--s"), ("Seasonal climatology", ":^")]: s = H[H.Model == who]; ax.plot(s.Horizon, s[mname], sty, label=who)
    ax.set_xticks(list(HZ)); ax.set_xlabel("Lead time (months)"); ax.set_title(mname); ax.set_ylim(0, 1)
axs[0].legend(fontsize=7); savefig(fig, f"{FIG}/leadtime.png")

# ------------------------------------------------------------------------------ beyond monthly accuracy: (1) onset detection, (2) conformal alerts with a recall guarantee, (3) warning time per drought event
# Everything here uses the SAME models, thresholds and test years as above; the conformal levels use validation scores only, the test years are scored once.
BEY = {}
try:
    Z = lambda a_, b_: float(a_ / b_) if b_ else float("nan")
    # (1) onset: forecast districts that are NOT in drought at forecast time (persistence cannot predict any of these by construction)
    ON = []
    for h, d_ in TS.items():
        sub = d_[d_.pers == 0]
        if len(sub) < 50 or sub.y.sum() == 0: continue
        y_ = sub.y.values.astype(int); pm = sub.alert.values.astype(int); pc = (sub.clim.values >= TCL[h]).astype(int)
        r = {"Horizon": h, "rows": len(sub), "new_drought_months": int(y_.sum())}
        for nm, pp in [("Model", pm), ("Climatology", pc), ("Persistence", np.zeros_like(y_))]:
            r[f"{nm} precision"], r[f"{nm} recall"], r[f"{nm} F1"] = precision_score(y_, pp, zero_division=0), recall_score(y_, pp, zero_division=0), f1_score(y_, pp, zero_division=0)
        ON.append(r)
    ON = pd.DataFrame(ON); ON.to_csv(f"{TAB}/beyond_onset.csv", index=False); BEY["onset"] = ON.round(4).to_dict("records")

    # (2) split-conformal alerts: threshold = conformal quantile of the scores of REAL drought months in the newest validation window (2019-2021, model trained on earlier years only); the same model scores the test years, so that (if calibration and test behave alike) at least 1-alpha of real droughts are alerted
    CF = []
    for h, d_ in TS.items():
        yv_, sv_ = CAL[h][0], CAL[h][1]; pos = np.sort(sv_[yv_ == 1]); yt, st_ = d_.y.values.astype(int), d_.s_conf.values
        for al in (0.10, 0.20, 0.30):
            k = int(np.floor(al * (len(pos) + 1))); tau = float(pos[k - 1]) if k >= 1 else -np.inf
            pr = (st_ >= tau).astype(int)
            CF.append({"Horizon": h, "target_recall": 1 - al, "threshold": tau, "test_recall": recall_score(yt, pr, zero_division=0), "test_precision": precision_score(yt, pr, zero_division=0),
                       "alert_rate": float(pr.mean()), "val_recall": float((sv_[yv_ == 1] >= tau).mean()), "guarantee_met": bool(recall_score(yt, pr, zero_division=0) >= 1 - al)})
    CF = pd.DataFrame(CF); CF.to_csv(f"{TAB}/beyond_conformal.csv", index=False); BEY["conformal"] = CF.round(4).to_dict("records")

    # (3) warning time: for every drought ONSET (no drought last month, drought this month) in the test years, which is the longest lead at which an alert had been issued for that month?
    Fd = F[["adm2_code", "date", "dr3"]].sort_values(["adm2_code", "date"]).copy(); Fd["prev"] = Fd.groupby("adm2_code").dr3.shift(1)
    ev = Fd[(Fd.dr3 == 1) & (Fd.prev == 0) & Fd.date.dt.year.between(TEST0, TEST1)][["adm2_code", "date"]].reset_index(drop=True)
    ev = ev.merge(F[["adm2_code", "district", "province"]].drop_duplicates("adm2_code"), on="adm2_code", how="left")
    hs = sorted(TS)
    for h in hs:
        m_ = TS[h].rename(columns={"tdate": "date"})[["adm2_code", "date", "alert", "pers"]].rename(columns={"alert": f"alert_h{h}", "pers": f"pers_h{h}"})
        ev = ev.merge(m_, on=["adm2_code", "date"], how="left")
    def wl(row, pref): ok_ = [h for h in hs if row.get(f"{pref}_h{h}") == 1]; return max(ok_) if ok_ else 0
    ev["warning_lead_model"] = ev.apply(lambda r: wl(r, "alert"), axis=1); ev["warning_lead_persistence"] = ev.apply(lambda r: wl(r, "pers"), axis=1)
    ev.to_csv(f"{TAB}/beyond_warning_events.csv", index=False)
    WS = []
    for nm, col in [("Model", "warning_lead_model"), ("Persistence", "warning_lead_persistence")]:
        w = ev[col]; WS.append({"Method": nm, "events": len(ev), "warned_any_lead_%": 100 * Z((w >= 1).sum(), len(w)), "warned_>=3_months_ahead_%": 100 * Z((w >= 3).sum(), len(w)),
                                "warned_>=6_months_ahead_%": 100 * Z((w >= 6).sum(), len(w)), "median_warning_lead_when_warned": float(w[w >= 1].median()) if (w >= 1).any() else 0.0,
                                "never_warned_%": 100 * Z((w == 0).sum(), len(w))})
    WS = pd.DataFrame(WS); WS.to_csv(f"{TAB}/beyond_warning_summary.csv", index=False); BEY["warning"] = WS.round(2).to_dict("records"); BEY["warning_events"] = int(len(ev))
    R["beyond"] = BEY
    print("\n================ BEYOND MONTHLY ACCURACY ================\n(1) new droughts only (districts not in drought at forecast time):"); print(ON[["Horizon", "new_drought_months", "Model precision", "Model recall", "Model F1", "Climatology F1", "Persistence F1"]].round(3).to_string(index=False))
    print("(2) conformal alerts: nominal recall vs recall on the test years:"); print(CF[["Horizon", "target_recall", "test_recall", "test_precision", "alert_rate", "guarantee_met"]].round(3).to_string(index=False))
    print(f"(3) warning time over {len(ev)} drought onsets in the test years:"); print(WS.round(1).to_string(index=False))
    fig, axs3 = plt.subplots(1, 3, figsize=(12, 3.4))
    ax = axs3[0]
    for nm, sty in [("Model", "-o"), ("Climatology", "--^"), ("Persistence", ":s")]: ax.plot(ON.Horizon, ON[f"{nm} F1"], sty, label=nm)
    ax.set_title("(1) New droughts only: F1"); ax.set_xlabel("Lead time (months)"); ax.set_ylim(0, 1); ax.legend(fontsize=7)
    ax = axs3[1]
    for al, sty in [(0.10, "-o"), (0.20, "--s"), (0.30, ":^")]: q = CF[np.isclose(CF.target_recall, 1 - al)]; ln_, = ax.plot(q.Horizon, q.test_recall, sty, label=f"target {1 - al:.0%}"); ax.axhline(1 - al, color=ln_.get_color(), lw=0.6, alpha=0.5)
    ax.set_title("(2) Conformal alerts: recall reached"); ax.set_xlabel("Lead time (months)"); ax.set_ylim(0, 1.02); ax.legend(fontsize=7)
    ax = axs3[2]; mx = int(max(hs)); bins = np.arange(-0.5, mx + 1.5, 1)
    ax.hist(ev.warning_lead_model, bins=bins, alpha=.8, label="Model"); ax.hist(ev.warning_lead_persistence, bins=bins, histtype="step", linewidth=1.6, color="k", label="Persistence")
    ax.set_title("(3) Months of warning before each onset"); ax.set_xlabel("Longest lead with an alert (0 = never warned)"); ax.set_ylabel("Drought onsets"); ax.legend(fontsize=7)
    savefig(fig, f"{FIG}/beyond_accuracy.png")
except Exception as e:
    print("beyond-accuracy analysis skipped:", repr(e))

# ------------------------------------------------------------------------------ importance, per province, forecast, maps
ss_ = test.sample(min(2500, len(test)), random_state=SEED); pi = permutation_importance(B["final"], ss_[FEATS], ss_.y.values.astype(int), n_repeats=5, random_state=SEED, scoring="average_precision", n_jobs=1)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False); imp.to_csv(f"{TAB}/permutation_importance.csv"); R["perm_top"] = imp.head(10).round(4).to_dict()
fig, ax = plt.subplots(figsize=(6, 4)); imp.head(15)[::-1].plot.barh(ax=ax, color="#55A868"); ax.set_xlabel("Drop in PR-AUC when shuffled"); savefig(fig, f"{FIG}/importance.png")
pp = test.assign(p=pred_b).groupby("province").apply(lambda g: pd.Series(metrics(g.y.values.astype(int), g.p.values.astype(int)))).round(3)[["Precision", "Recall", "F1", "Accuracy", "MCC"]]
pp.to_csv(f"{TAB}/test_by_province.csv"); R["by_province"] = pp.reset_index().to_dict("records")
pd.DataFrame({"adm2_code": test.adm2_code, "district": test.district, "province": test.province, "target_date": test.tdate, "observed": yte, "predicted": pred_b, "probability_or_score": B["st"]}).to_csv(f"{TAB}/test_predictions.csv", index=False)

ok = F.dropna(subset=FEATS); origin = ORIGIN; last = ok[ok.date == origin].copy()
MED = ok[FEATS].median()
if CLIM_ON: MED["clim_target"] = float(np.nanmedian(F[[f"clim_h{h_}" for h_ in HZ]].values))


def Xfor(df, h):
    """Model inputs of lead h (the base features, plus the seasonal-history feature for long leads)."""
    X = df[FEATS].copy()
    if "clim_target" in LEAD_FEATS[h]: X["clim_target"] = df[f"clim_h{h}"].values
    return X[LEAD_FEATS[h]]


def driver_of(f):
    """Plain-language name of the group a feature belongs to (used for the alert reasons)."""
    if f.startswith(("district_hist", "clim_target")): return "District has a long history of drought"
    if f.startswith(("vci", "ndvi", "veg_frac")): return "Vegetation already weak (low VCI/NDVI)"
    if f.startswith(("precip", "wb3")): return "Rainfall below normal / water deficit"
    if f.startswith("soil"): return "Dry soil moisture"
    if f.startswith(("temp", "pet", "lst")): return "Heat / high evaporative demand"
    if f.startswith(("nbr", "prov", "nat")): return "Drought in neighbouring districts / province"
    if f.startswith(("oni", "dmi")): return "ENSO / Indian Ocean climate signal"
    return "Dry season / location"


GROUPS = {}
for f_ in FEATS: GROUPS.setdefault(driver_of(f_), []).append(f_)
if CLIM_ON: GROUPS.setdefault(driver_of("clim_target"), []).append("clim_target")


def level(p): return "HIGH" if p >= .5 else "MODERATE" if p >= .25 else "LOW" if p >= .10 else "VERY LOW"


def reasons(m, cal, X, p0):
    """Model-agnostic: set one driver group at a time to its typical (median) value and see how much the probability falls. Largest falls = main reasons."""
    drops = {}
    for g_, cols in GROUPS.items():
        X2 = X.copy(); cc = [c_ for c_ in cols if c_ in X.columns]; X2[cc] = MED[cc].values; drops[g_] = p0 - cal.predict(score(m, X2))
    out = []
    for i in range(len(X)):
        top = sorted(((g_, d[i]) for g_, d in drops.items() if d[i] >= 0.01), key=lambda t: -t[1])[:3]
        out.append("; ".join(g_ for g_, d in top) if top else "No strong drought driver")
    return out


fc = last[["adm2_code", "district", "province"]].copy(); fc["last_obs_date"] = origin; fc["vci3_now"] = last.vci3.values
for h in HZ:
    m_, t = hmodels[h]; Xh_ = Xfor(last, h); s_ = score(m_, Xh_); p_ = hcal[h].predict(s_)
    fc[f"target_month_h{h}"] = (origin + pd.DateOffset(months=h)).strftime("%Y-%m"); fc[f"risk_score_h{h}"] = s_; fc[f"alert_h{h}"] = (s_ >= t).astype(int)
    fc[f"prob_pct_h{h}"] = np.round(100 * p_, 1); fc[f"level_h{h}"] = [level(x) for x in p_]
    fc[f"reasons_h{h}"] = reasons(m_, hcal[h], Xh_, p_) if h in FH else ""
    fc[f"reasons_h{h}"] = np.where(fc[f"alert_h{h}"] == 1, fc[f"reasons_h{h}"], "")                      # reasons are given for alert months only
fc.to_csv(f"{TAB}/forecast_latest.csv", index=False); R["forecast_origin"] = str(origin.date())
R["forecast_months"] = [(origin + pd.DateOffset(months=h)).strftime("%Y-%m") for h in HZ]
R["forecast_alerts_by_lead"] = {int(h): int(fc[f"alert_h{h}"].sum()) for h in HZ}
joblib.dump({"models": {h: m for h, (m, t) in hmodels.items()}, "thresholds": {h: t for h, (m, t) in hmodels.items()}, "calibrators": hcal, "forecast_horizons": list(FH), "features": FEATS, "lead_features": LEAD_FEATS, "lead_models": LEAD_PICK, "best": best, "origin": str(origin.date()), "horizons": list(HZ)}, f"{a.out}/models/droughtwatch_model.joblib")
try:
    import geopandas as gpd
    gdf = gpd.read_file(os.path.join(a.raw_dir, "districts.geojson")).rename(columns={"ADM2_CODE": "adm2_code"})
    def draw(ax, data, col, title, cmap, vmin, vmax):
        g = gdf.merge(data, on="adm2_code", how="left"); g.plot(column=col, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="k", lw=.2, legend=True, missing_kwds={"color": "lightgrey"}, legend_kwds={"shrink": .6}); ax.set_title(title, fontsize=9); ax.set_axis_off()
    mm = test.assign(pred=pred_b).groupby("tdate").y.sum().idxmax(); sel = test[test.tdate == mm].assign(pred=pred_b[(test.tdate == mm).values], score=B["st"][(test.tdate == mm).values])
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2)); draw(axs[0], sel[["adm2_code", "y"]], "y", f"Observed drought, {pd.Timestamp(mm):%b %Y}", "Reds", 0, 1); draw(axs[1], sel[["adm2_code", "pred"]], "pred", "Predicted alert (1-month lead)", "Reds", 0, 1); savefig(fig, f"{FIG}/map_observed_vs_predicted.png"); R["worst_month"] = str(pd.Timestamp(mm).date())
    nh = len(FH); ncol = min(3, nh); nrow = int(np.ceil(nh / ncol)); fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow)); axl = np.atleast_1d(axs).ravel()
    for ax, h in zip(axl, FH): draw(ax, fc[["adm2_code", f"alert_h{h}"]], f"alert_h{h}", f"Alert for {(origin + pd.DateOffset(months=h)):%b %Y} (+{h} mo)", "Reds", 0, 1)
    for ax in axl[nh:]: ax.axis("off")
    savefig(fig, f"{FIG}/map_forecast.png"); R["maps"] = True
except Exception as e: print("Maps skipped:", e); R["maps"] = False
json.dump(R, open(f"{a.out}/results.json", "w"), indent=2, default=str)

pd.set_option("display.width", 230)
print("\n================ TEST RESULTS (threshold chosen on validation folds; test scored once) ================")
print(M[M.split == "test"][["Model", "threshold", "Precision", "Recall", "F1", "Accuracy", "BalancedAcc", "MCC", "PR_AUC", "ROC_AUC"]].round(3).to_string(index=False))
print("\nBest on validation PR-AUC:", best, "| F1 gain vs persistence (bootstrap):", {k: np.round(v, 3).tolist() if not isinstance(v, float) else round(v, 3) for k, v in R["bootstrap_f1_gain"].items()})
print(H[["Horizon", "Model", "Precision", "Recall", "F1", "Accuracy", "MCC"]].round(3).to_string(index=False))
print("\nForecast issued from data up to", origin.date(), "for", FIRST.strftime("%b %Y"), "to", (FIRST + pd.DateOffset(months=a.n - 1)).strftime("%b %Y"), "| alerts per lead:", R["forecast_alerts_by_lead"])
rk = pd.concat([pd.DataFrame({"district": fc.district, "month": fc[f"target_month_h{h}"], "alert": fc[f"alert_h{h}"], "reasons": fc[f"reasons_h{h}"]}) for h in FH]); rk = rk[rk.alert == 1]
print("\nAlerts in the forecast window:"); print(rk.to_string(index=False) if len(rk) else "none");