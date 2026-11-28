"""STEP 4 - DroughtWatch dashboard (digital-twin component).   Run:  streamlit run app.py"""
import os, re, json, joblib, numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from dw_config import *

OUT = os.environ.get("DW_OUT", "outputs")
st.set_page_config(page_title="Pakistan DroughtWatch", layout="wide")
st.title("Pakistan DroughtWatch")
st.caption("District-level drought early warning for Sindh and Balochistan. Drought = sustained poor vegetation (VCI of the 3-month mean NDVI below 35).")

try:
    bundle = joblib.load(f"{OUT}/models/droughtwatch_model.joblib")
    feat = pd.read_csv(f"{OUT}/feature_table.csv", parse_dates=["date"]); R = json.load(open(f"{OUT}/results.json"))
except Exception as e:
    st.error(f"Run 02_pipeline.py first ({e})"); st.stop()
if R.get("demo_data"): st.warning("Showing SYNTHETIC demo data - not real results.")

FEATS, ALLH, TH, MODELS = bundle["features"], sorted(bundle["models"]), bundle["thresholds"], bundle["models"]
LF = bundle.get("lead_features", {})                                                              # per-lead model inputs (long leads also use the seasonal-history feature)
HZ = bundle.get("forecast_horizons", ALLH); CAL = bundle.get("calibrators", {})            # HZ = the months shown (e.g. Dec..Aug)
t0 = pd.Timestamp(bundle["origin"])


def score(m, X): return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


def Xh(df, h):
    X = df[FEATS].copy(); cols = LF.get(h, FEATS)
    if "clim_target" in cols: X["clim_target"] = df[f"clim_h{h}"].values
    return X[cols]


def prob(h, s_): return float(CAL[h].predict([s_])[0]) if h in CAL else float(s_)        # calibrated drought probability (0-1)


def lvl(p): return "HIGH" if p >= .5 else "MODERATE" if p >= .25 else "LOW" if p >= .10 else "VERY LOW"


lv = R["data"].get("last_valid_date", {})
st.info(f"Forecast issued from data up to **{t0:%B %Y}** for **{(t0 + pd.DateOffset(months=HZ[0])):%b %Y} to {(t0 + pd.DateOffset(months=HZ[-1])):%b %Y}**. "
        + ("ERA5-Land inputs are not used (they are released about 3 months late). " if R.get("no_era5") else "")
        + (f"Climate indices used: {', '.join(R['indices_used'])}. " if R.get("indices_used") else "")
        + "Latest month with data per input: " + ", ".join(f"{k} {v[:7]}" for k, v in lv.items()) + ".")

dist = feat[["adm2_code", "district", "province"]].drop_duplicates().sort_values(["province", "district"])
prov = st.sidebar.selectbox("Province", sorted(dist.province.unique()))
d_opts = dist[dist.province == prov]; name = st.sidebar.selectbox("District", d_opts.district.tolist())
code = int(d_opts[d_opts.district == name].adm2_code.iloc[0])
st.sidebar.markdown("### What-if (sensitivity)")
rain = st.sidebar.slider("Rainfall anomaly shift (std. deviations)", -2.0, 2.0, 0.0, 0.25)
temp = st.sidebar.slider("Temperature anomaly shift (std. deviations)", -2.0, 2.0, 0.0, 0.25)
st.sidebar.caption("Shifts the rainfall anomaly features and the temperature / land-surface-temperature / evaporative-demand anomaly features, then re-scores the model. Soil moisture and vegetation history are not recomputed, so this is a sensitivity check, not a physical simulation.")

g = feat[feat.adm2_code == code].sort_values("date")
row = g[g.date == t0].dropna(subset=FEATS)
if row.empty: st.error("No complete data for this district at the forecast origin."); st.stop()
last = row.iloc[[-1]].copy(); scen = last.copy()
for c in FEATS:
    if c.startswith("precip") and "_z" in c: scen[c] = scen[c] + rain
    if c.startswith(("temp_c_z", "lst_c_z", "pet_mm_z")): scen[c] = scen[c] + temp
base_s = {h: float(score(MODELS[h], Xh(last, h))[0]) for h in HZ}; scen_s = {h: float(score(MODELS[h], Xh(scen, h))[0]) for h in HZ}
base_p = {h: prob(h, base_s[h]) for h in HZ}; scen_p = {h: prob(h, scen_s[h]) for h in HZ}
changed = bool(rain or temp)

st.subheader(f"{name}: drought alert outlook")
for k in range(0, len(HZ), 3):
    cols = st.columns(3)
    for col, h in zip(cols, HZ[k:k + 3]):
        alert = scen_s[h] >= TH[h]; was = base_s[h] >= TH[h]
        col.metric(f"{(t0 + pd.DateOffset(months=h)):%b %Y} (+{h} mo)", "ALERT" if alert else "No alert", ("changed from " + ("ALERT" if was else "no alert")) if changed and alert != was else None, delta_color="off")
_fcf = f"{OUT}/tables/forecast_latest.csv"
if os.path.exists(_fcf) and not changed:
    _F = pd.read_csv(_fcf); _r = _F[_F.adm2_code == code]
    if len(_r) and f"reasons_h{HZ[0]}" in _r.columns:
        _al = [h for h in HZ if int(_r[f"alert_h{h}"].iloc[0]) == 1]
        if _al:
            st.write("**Alert reasons (strongest first):**")
            st.dataframe(pd.DataFrame({"Month": [(t0 + pd.DateOffset(months=h)).strftime("%b %Y") for h in _al], "Main reasons": [re.sub(r"\s*\(\+\d+ pts\)", "", str(_r[f"reasons_h{h}"].iloc[0])) for h in _al]}), hide_index=True)
        else:
            st.success("No alert for this district in the forecast window.")
if R.get("timing_tolerance"): st.caption(f"An alert for a month means drought in that month or within {R['timing_tolerance']} month either side (timing tolerance); the 1-month-ahead alert is for the exact month.")
st.caption("Skill falls with lead time: the 1-2 month alerts are the most reliable; longer leads are a lower-confidence outlook (see the lead-time table below).")

fig = go.Figure(); gg = g.dropna(subset=["vci3"])
fig.add_scatter(x=gg.date, y=gg.vci3, name="VCI3 (observed)", line=dict(color="black"))
fig.add_hline(y=DROUGHT_VCI, line_dash="dot", line_color="red", annotation_text="Drought threshold (35)")
fx = [t0 + pd.DateOffset(months=h) for h in HZ]
fig.add_scatter(x=fx, y=[5] * len(fx), mode="markers", name="Forecast alert", marker=dict(size=11, color=["red" if scen_s[h] >= TH[h] else "green" for h in HZ], symbol="diamond"),
                hovertext=[f"{x:%b %Y}: {'ALERT' if scen_s[h] >= TH[h] else 'no alert'}" for x, h in zip(fx, HZ)], hoverinfo="text")
fig.update_layout(height=380, yaxis_title="VCI3 (0-100)", margin=dict(l=10, r=10, t=30, b=10)); st.plotly_chart(fig, width="stretch")

st.subheader("Model performance on the held-out test years (2022-2025), 1-month lead")
st.caption("Persistence and the seasonal climatology (how often that district is normally in drought in that calendar month) are scored on the same label. Only a small share of test months are drought, so read precision, recall, F1 and MCC, not accuracy alone.")
M = pd.DataFrame(R["metrics"]); st.dataframe(M[M.split == "test"][["Model", "Precision", "Recall", "F1", "Accuracy", "BalancedAcc", "MCC", "PR_AUC"]].round(3).sort_values("F1", ascending=False), hide_index=True)
st.write("Skill by lead time on the test years (selected model vs baselines):")
st.dataframe(pd.DataFrame(R["horizons"])[["Horizon", "Model", "Precision", "Recall", "F1", "Accuracy", "MCC"]].round(3), hide_index=True)
if R.get("horizons_post"):
    st.write("Real-world check on months after the test years (never used for tuning):")
    st.dataframe(pd.DataFrame(R["horizons_post"])[["Horizon", "Model", "rows", "Precision", "Recall", "F1", "MCC"]].round(3), hide_index=True)

fc = f"{OUT}/tables/forecast_latest.csv"
if os.path.exists(fc):
    F_ = pd.read_csv(fc); st.subheader("Districts with at least one alert")
    al = [f"alert_h{h}" for h in HZ if f"alert_h{h}" in F_.columns]
    F_["alert_months"] = F_.apply(lambda r: ", ".join(pd.Timestamp(r[f"target_month_h{h}"] + "-01").strftime("%b %Y") for h in HZ if r[f"alert_h{h}"] == 1), axis=1)
    sh = F_[F_[al].sum(axis=1) > 0][["district", "province", "alert_months"]]
    if len(sh):
        st.dataframe(sh, hide_index=True)
    else:
        st.success("No district has an alert at any lead time.")
    cnt = pd.DataFrame({"month": [(t0 + pd.DateOffset(months=h)).strftime("%b %Y") for h in HZ], "districts_in_alert": [int(F_[f"alert_h{h}"].sum()) for h in HZ]})
    st.write("Number of districts in alert by forecast month:"); st.bar_chart(cnt.set_index("month"))
mp = f"{OUT}/figures/map_forecast.png"
if os.path.exists(mp): st.image(mp, caption="Drought alerts by forecast month")

_bf = f"{OUT}/figures/beyond_accuracy.png"
if os.path.exists(_bf):
    st.subheader("Beyond monthly accuracy (test years)")
    st.image(_bf, caption="(1) F1 for new droughts only, (2) recall reached by recall-targeted (conformal) alerts, (3) months of warning before each drought onset.")
    _ws = f"{OUT}/tables/beyond_warning_summary.csv"
    if os.path.exists(_ws): st.dataframe(pd.read_csv(_ws).round(1), hide_index=True)
    st.caption("New droughts: only districts not in drought at forecast time (persistence cannot predict these). Conformal: the alert level is set from past data to catch a chosen share of real droughts; on the test years the share reached was usually below the target, so keep a safety margin. Warning time: longest lead at which an alert had been issued for each drought onset.")