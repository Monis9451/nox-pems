"""
Stage 3 - NOx Predictive Emission Monitoring System (PEMS) web app
Run locally:   streamlit run app.py
Needs:         data/gt_all_years.csv, outputs/model_config.json, outputs/test_predictions.csv
               (all three are made by stage2_nox_pipeline.py)
"""
import json
from pathlib import Path

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#8a8a8a", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.edgecolor": "#9a9a9a", "font.size": 9,
                     "axes.titleweight": "bold", "figure.dpi": 110})

# Input variables: label, unit, slider step
INPUTS = {
    "AT": ("Ambient temperature", "°C", 0.5),
    "AP": ("Ambient pressure", "mbar", 0.5),
    "AH": ("Ambient relative humidity", "%", 0.5),
    "AFDP": ("Air filter differential pressure", "mbar", 0.05),
    "CDP": ("Compressor discharge pressure", "bar", 0.05),
    "TIT": ("Turbine inlet temperature", "°C", 0.5),
    "TAT": ("Turbine after (exhaust) temperature", "°C", 0.2),
    "GTEP": ("Gas turbine exhaust pressure", "mbar", 0.1),
    "TEY": ("Turbine energy yield (hourly)", "MWh", 0.5),
}
GROUPS = {
    "Ambient air (enters the filter)": ["AT", "AP", "AH"],
    "Air intake and compressor": ["AFDP", "CDP"],
    "Combustor, turbine and exhaust": ["TIT", "TAT", "GTEP", "TEY"],
}
NAMES = {**{k: v[0] for k, v in INPUTS.items()}, "SH": "Specific humidity", "PR": "Compressor pressure ratio"}

st.set_page_config(page_title="Gas Turbine NOx PEMS", page_icon="🏭", layout="wide")


# ---------------------------------------------------------------- data + model
def add_physics_features(d):
    """SH = specific humidity (g water / kg dry air), PR = compressor pressure ratio."""
    d = d.copy()
    p_sat = 6.112 * np.exp(17.62 * d["AT"] / (243.12 + d["AT"]))  # Magnus formula, mbar
    p_v = d["AH"] / 100 * p_sat
    d["SH"] = 622 * p_v / (d["AP"] - p_v)
    d["PR"] = d["CDP"] * 1000 / d["AP"]
    return d


@st.cache_data
def load():
    cfg = json.loads((HERE / "outputs" / "model_config.json").read_text(encoding="utf-8"))
    df = pd.read_csv(HERE / "data" / "gt_all_years.csv")
    preds = pd.read_csv(HERE / "outputs" / "test_predictions.csv")
    if cfg["use_physics_features"]:
        df = add_physics_features(df)
    return cfg, df, preds


@st.cache_resource
def build_model(_cfg, _df):
    cols, params, win = _cfg["model_columns"], _cfg["best_params"], _cfg["window_hours"]
    recent = _df.iloc[-win:] if win else _df
    # Live model = tuned gradient boosting trained on the most recent window (the recalibration
    # scheme chosen in Stage 2). It describes the plant as it is NOW.
    model = HistGradientBoostingRegressor(random_state=42, **params).fit(recent[cols], recent["NOX"])
    # Operating-envelope check: distance from the user's point to the nearest real operating hour
    feats = _cfg["features"]
    scaler = StandardScaler().fit(_df[feats])
    nn = NearestNeighbors(n_neighbors=2).fit(scaler.transform(_df[feats]))
    d_ref, _ = nn.kneighbors(scaler.transform(_df[feats].sample(3000, random_state=0)))
    threshold = float(np.quantile(d_ref[:, 1], 0.99))  # 2nd neighbour: the 1st is the point itself
    return model, scaler, nn, threshold, recent[feats].median()


cfg, df, preds = load()
model, scaler, nn, nn_threshold, recent_median = build_model(cfg, df)
COLS, FEATS, R = cfg["model_columns"], cfg["features"], cfg["ranges"]
SL = {v: (float(round(R[v]["min"], 2)), float(round(R[v]["max"], 2))) for v in FEATS}  # slider limits
ladder = pd.DataFrame(cfg["evaluation_B_ladder"])
static = pd.DataFrame(cfg["evaluation_A_static"])
FIN, BASE = ladder.iloc[3], ladder.iloc[0]
RMSE = float(FIN["Test RMSE (mg/m³)"])
WIN = cfg["window_name"]


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def predict(X):
    X = X.copy()
    if cfg["use_physics_features"]:
        X = add_physics_features(X)
    return model.predict(X[COLS])


# ---------------------------------------------------------------- presets
def preset_values(name):
    q = df
    if name == "Low load":
        q = df[df.TEY <= df.TEY.quantile(0.10)]
    elif name == "Full load":
        q = df[df.TEY >= df.TEY.quantile(0.90)]
    elif name == "Hot summer day":
        q = df[df.AT >= df.AT.quantile(0.95)]
    elif name == "Cold winter day":
        q = df[df.AT <= df.AT.quantile(0.05)]
    return {c: float(q[c].median()) for c in FEATS}


def apply_preset():
    for c, v in preset_values(st.session_state["preset"]).items():
        lo, hi = SL[c]
        step = INPUTS[c][2]
        st.session_state[c] = float(np.clip(round(round(v / step) * step, 4), lo, hi))


if "TIT" not in st.session_state:
    st.session_state["preset"] = "Typical operation"
    apply_preset()

# ================================================================ 1. INTRODUCTION
st.title("🏭 NOx Predictive Emission Monitoring for an Industrial Gas Turbine")
st.caption("End-to-end ML project · Machine Learning in Chemical Engineering · Data: UCI Gas Turbine CO and NOx "
           "Emission Data Set (36,733 hourly records from one gas turbine, 2011–2015)")

c1, c2 = st.columns([1.35, 1])
with c1:
    st.subheader("1 · The problem and the system")
    st.markdown(
        """
Gas-turbine power plants must report **nitrogen oxides (NOx)** in their flue gas every hour. NOx causes smog,
acid rain and ground-level ozone, so it is limited by law. The hardware analysers (CEMS) that measure it are
expensive, drift and go offline for maintenance. This app is a **soft sensor, also called a Predictive Emission
Monitoring System (PEMS)**: it predicts NOx from nine routine process sensors, so the plant has a back-up when the
analyser is down, and operators can see how a change in load or weather will move emissions.

**System boundary:** ambient air → air filter → compressor → combustor (natural gas) → turbine → exhaust to the
heat-recovery steam generator of a combined cycle plant. Fuel flow, burner settings and the steam cycle are outside
the boundary (not measured in the data).

**Chemistry behind it:** almost all NOx from natural gas is **thermal NOx**, formed by the Zeldovich mechanism
(N₂ + O ⇌ NO + N, then N + O₂ ⇌ NO + O). Its rate rises roughly exponentially with **flame temperature**, so
anything that cools the flame (water vapour in the air, lean fuel–air mixing) lowers NOx.
"""
    )
with c2:
    st.subheader("What this tool does")
    st.markdown(
        f"""
- **Live NOx prediction** from 9 unit-labelled inputs, with an uncertainty band of ± {RMSE:.1f} mg/m³
- **Permit check** against a limit you set
- **Operating-envelope warning** when your inputs are unlike any hour the plant has actually run
- **What-if curves** around *your* operating point
- **Diagnostics**: parity, residuals, drift, feature importance, sensitivity with physical interpretation
- **Model:** tuned gradient boosting, **recalibrated monthly on the last {WIN}** of data.
  On the unseen years 2014–2015: **R² = {FIN['Test R2']:.2f}, RMSE = {RMSE:.1f} mg/m³,
  MAE = {FIN['Test MAE (mg/m³)']:.1f} mg/m³** (baseline: R² = {BASE['Test R2']:.2f}, RMSE =
  {BASE['Test RMSE (mg/m³)']:.1f} mg/m³)
"""
    )

st.divider()

# ================================================================ 2. INPUTS
st.subheader("2 · Enter the operating conditions")
pc1, pc2 = st.columns([1, 1])
with pc1:
    st.selectbox("Start from a typical operating state (sets every slider to the median of those hours):",
                 ["Typical operation", "Low load", "Full load", "Hot summer day", "Cold winter day"],
                 key="preset", on_change=apply_preset)
with pc2:
    limit = st.number_input("Permit limit to check against (mg/m³). Illustrative: use your plant's permit value, "
                            "at the same O₂ reference.", min_value=10.0, max_value=200.0, value=75.0, step=5.0)

user = {}
gcols = st.columns(3)
for gc, (gname, vars_) in zip(gcols, GROUPS.items()):
    with gc:
        st.markdown(f"**{gname}**")
        for v in vars_:
            label, unit, step = INPUTS[v]
            user[v] = st.slider(f"{label} [{unit}]  ({v})", min_value=SL[v][0], max_value=SL[v][1],
                                step=step, key=v)
X_user = pd.DataFrame([user])[FEATS]
st.caption("Slider ranges cover 99 % of the plant's recorded hours: a tree model cannot extrapolate beyond what it "
           "has seen. The inputs are physically linked (TIT, CDP, TEY and GTEP all rise together with load), so "
           "choose a preset first and then change one or two sliders.")

st.divider()

# ================================================================ 3. PREDICTION
st.subheader("3 · Live NOx prediction")
nox = float(predict(X_user)[0])
dist = float(nn.kneighbors(scaler.transform(X_user))[0][0, 0])
inside = dist <= nn_threshold
sh_user = float(add_physics_features(X_user)["SH"].iloc[0])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted NOx in flue gas", f"{nox:.1f} mg/m³")
m2.metric("Likely range (± RMSE)", f"{nox - RMSE:.1f} – {nox + RMSE:.1f}")
m3.metric("Margin to permit limit", f"{limit - nox:+.1f} mg/m³",
          delta="below limit" if nox < limit else "ABOVE limit",
          delta_color="normal" if nox < limit else "inverse")
m4.metric("Specific humidity of intake air", f"{sh_user:.1f} g/kg",
          help="Calculated from ambient temperature, humidity and pressure (Magnus formula). "
               "Water vapour cools the flame and is the model's strongest input.")

if nox + RMSE >= limit:
    st.error(f"⚠️ The prediction is within one RMSE of the {limit:.0f} mg/m³ limit or above it. Check with the CEMS "
             "analyser before relying on it, and consider a change of operating point.")
else:
    st.success(f"✅ Below the {limit:.0f} mg/m³ limit even after allowing for the model's typical error "
               f"(± {RMSE:.1f} mg/m³).")
if inside:
    st.info("🧭 These inputs are inside the plant's normal operating envelope: the prediction is an interpolation "
            "the model was trained for.")
else:
    st.warning("🧭 This combination of inputs is far from every hour the plant has actually operated "
               f"(distance {dist:.2f}; normal ≤ {nn_threshold:.2f}). The prediction is an extrapolation and may be "
               "unreliable. Choose a preset and change fewer sliders.")

st.markdown("**What-if: change one input around your operating point (the others stay at your slider values)**")
wi_vars = ["TIT", "TEY", "AT", "AH"]
fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), sharey=True)
for ax, v in zip(axes, wi_vars):
    grid = np.linspace(SL[v][0], SL[v][1], 60)
    Xg = pd.concat([X_user] * len(grid), ignore_index=True)
    Xg[v] = grid
    pg = predict(Xg)
    ax.fill_between(grid, pg - RMSE, pg + RMSE, color=BLUE, alpha=0.12, lw=0)
    ax.plot(grid, pg, color=BLUE, lw=2)
    ax.scatter([user[v]], [nox], color=ORANGE, s=55, zorder=5, edgecolor="white", linewidth=1.5)
    ax.axhline(limit, color=GREY, ls="--", lw=1)
    ax.set_xlabel(f"{INPUTS[v][0]} [{INPUTS[v][1]}]")
axes[0].set_ylabel("Predicted NOx (mg/m³)")
show(fig)
st.caption("Orange dot = your operating point. Shaded band = ± RMSE. Dashed line = permit limit.")

st.divider()

# ================================================================ 4. ENGINEERING ANALYSIS
st.subheader("4 · Engineering analysis and interpretation")

# ---- 4.1 performance
st.markdown("#### 4.1 How good is the model, and why does the plant need recalibration?")
mny = cfg["median_nox_by_year"]
st.markdown(
    f"""
The model was trained on 2011–2013 and tested on 2014–2015, which it never saw (split by time, as the dataset
owners recommend). The data show a **step change in the plant**: median NOx was {mny['2013']:.1f} mg/m³ in 2013
but {mny['2014']:.1f} mg/m³ in 2014 and {mny['2015']:.1f} mg/m³ in 2015, while load and firing temperature stayed about
the same. Something in the combustion system or the analyser changed, most likely burner maintenance or re-tuning, or
analyser recalibration (the data do not say which). A model frozen on 2011–2013 therefore over-predicts by about
{static.iloc[3]['Mean bias (mg/m³)']:.0f} mg/m³, and its R² is **negative** (worse than simply guessing the test mean).
This is **concept drift**.

A real PEMS is checked against the analyser regularly and recalibrated, so the final evaluation simulates that:
every month (600 operating hours) the model is retrained on data before that month only, then it predicts the month.
"""
)
fig, ax = plt.subplots(figsize=(9, 3.4))
labels = ["Baseline\n(default, static)", "+ monthly\nrecalibration", "+ physics features\n+ tuning",
          f"+ {WIN} window\n(FINAL)", "Linear regression\n(same scheme)"]
vals = ladder["Test RMSE (mg/m³)"].values
bars = ax.bar(labels, vals, color=["#9cc3f0", "#6aa6ea", "#3f8be3", BLUE, GREY], width=0.6)
for b, v, r2v in zip(bars, vals, ladder["Test R2"].values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}  (R² {r2v:.2f})", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, vals.max() * 1.2)
ax.set_ylabel("Test RMSE 2014–2015 (mg/m³)")
ax.set_title("Baseline vs optimised: effect of each step on unseen years")
ax.grid(axis="x")
show(fig)
w_val = cfg["window_validation_rmse_2013"]
st.markdown(
    f"""
- **Monthly recalibration** gives the biggest gain: RMSE {BASE['Test RMSE (mg/m³)']:.1f} → {ladder.iloc[1]['Test RMSE (mg/m³)']:.1f} mg/m³.
- **Physics features + hyperparameter tuning** add a small gain ({ladder.iloc[1]['Test RMSE (mg/m³)']:.2f} →
  {ladder.iloc[2]['Test RMSE (mg/m³)']:.2f}).
  Settings were chosen by randomized search with leave-one-year-out cross-validation on 2011–2013
  (CV RMSE {cfg['cv_rmse']['baseline']:.2f} → {cfg['cv_rmse']['tuned']:.2f} mg/m³).
- **Training on only the last {WIN}** gives the next big gain ({ladder.iloc[2]['Test RMSE (mg/m³)']:.2f} →
  {RMSE:.2f}). Recent data describe the burner and sensors as they are now. The window length was chosen on 2013
  alone ({", ".join(f"{k}: {v:.2f}" for k, v in w_val.items())} mg/m³ validation RMSE), so the test years stayed untouched.
- **Final:** typical error (MAE) {FIN['Test MAE (mg/m³)']:.1f} mg/m³ = {FIN['Test MAE (mg/m³)'] / cfg['test_mean_nox'] * 100:.0f} %
  of the mean NOx ({cfg['test_mean_nox']:.1f} mg/m³). R² = {FIN['Test R2']:.2f} means about
  {FIN['Test R2'] * 100:.0f} % of the hour-to-hour NOx variation is explained by weather, load and temperatures; the rest
  comes from things no sensor here records (burner tuning, fuel composition, analyser noise).
- **Linear regression** does worse ({ladder.iloc[4]['Test RMSE (mg/m³)']:.2f} mg/m³) because NOx responds
  non-linearly: there are sharp changes at low load, and the effects of humidity and temperature interact.
"""
)
with st.expander("Show the full results tables"):
    st.markdown("**Evaluation A: static models (trained once on 2011–2013)**")
    st.dataframe(static.set_index("Model").round(3))
    st.markdown("**Evaluation B: monthly recalibration, step by step**")
    st.dataframe(ladder.set_index("Step").round(3))
    st.dataframe(pd.DataFrame(cfg["per_year_final"]).set_index("Year").round(3))

# ---- 4.2 diagnostic plots
st.markdown("#### 4.2 Diagnostic plots (final model, 2014–2015)")
y, p = preds["NOX"].values, preds["pred_final"].values
resid = y - p
a1, a2 = st.columns(2)
with a1:
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.scatter(y, p, s=3, alpha=0.2, color=BLUE, edgecolors="none")
    lo, hi = y.min() - 2, y.max() + 2
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2, label="Perfect prediction")
    ax.plot([lo, hi], [lo + RMSE, hi + RMSE], "--", color=GREY, lw=1, label="± RMSE")
    ax.plot([lo, hi], [lo - RMSE, hi - RMSE], "--", color=GREY, lw=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured NOx (mg/m³)"); ax.set_ylabel("Predicted NOx (mg/m³)")
    ax.set_title("Parity plot"); ax.legend(frameon=False, loc="upper left")
    show(fig)
    st.markdown("**Parity.** Most hours fall inside the ± RMSE band around the diagonal. Above about 90 mg/m³ the "
                "points fall below the line: the rare high-NOx hours (often start-ups and part-load transients) are "
                "under-predicted, because the model has few such hours to learn from and averages them toward "
                "normal operation. Those are the hours where the real analyser matters most.")
with a2:
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.scatter(p, resid, s=3, alpha=0.2, color=BLUE, edgecolors="none")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("Predicted NOx (mg/m³)"); ax.set_ylabel("Measured − predicted (mg/m³)")
    ax.set_title("Residuals")
    show(fig)
    st.markdown(f"**Residuals.** The cloud is centred near zero (mean bias {FIN['Mean bias (mg/m³)']:+.1f} mg/m³), "
                "so recalibration removed the systematic offset. Large misses happen in both directions: about "
                "3.6 % of hours are over-predicted and 1.6 % under-predicted by more than 12 mg/m³ (2 × RMSE). The "
                "under-predictions are mostly the rare high-NOx hours from the parity plot.")

fig, ax = plt.subplots(figsize=(11, 3.2))
x = np.arange(len(y))
ax.plot(x, pd.Series(y - preds["pred_static"].values).rolling(168, center=True).mean(), color=ORANGE, lw=2,
        label="Static model (trained once on 2011–2013)")
ax.plot(x, pd.Series(resid).rolling(168, center=True).mean(), color=BLUE, lw=2,
        label=f"Final model (monthly recalibration, last {WIN})")
ax.axhline(0, color=INK, lw=1)
ax.axvline(int((preds.YEAR == 2014).sum()), color=GREY, ls="--", lw=1)
ax.set_xlabel("Hour in test period (left of dashed line: 2014, right: 2015)")
ax.set_ylabel("Measured − predicted,\n1-week mean (mg/m³)")
ax.set_title("Drift over time")
ax.legend(frameon=False, loc="lower left", fontsize=8)
show(fig)
py = {int(r["Year"]): r for r in cfg["per_year_final"]}
st.markdown(f"**Drift.** The static model's error grows steadily, reaching about −15 to −20 mg/m³ by late 2015 "
            f"(RMSE {py[2014]['Static RMSE (mg/m³)']:.1f} in 2014 → {py[2015]['Static RMSE (mg/m³)']:.1f} mg/m³ in 2015). "
            f"So the plant kept changing, not just once. The recalibrated model stays close to zero "
            f"(RMSE {py[2014]['RMSE']:.1f} and {py[2015]['RMSE']:.1f} mg/m³). "
            "**Engineering lesson:** a data-driven PEMS needs scheduled recalibration against the analyser, "
            "just as the analyser itself needs scheduled calibration.")

# ---- 4.3 importance + sensitivity
st.markdown("#### 4.3 What drives NOx? Feature importance and sensitivity, checked against combustion theory")
b1, b2 = st.columns([1, 1.25])
with b1:
    imp = pd.Series(cfg["importance"]).sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.barh([f"{NAMES.get(c, c)} ({c})" for c in imp.index], imp.values,
            color=[BLUE if v >= 0 else GREY for v in imp.values], height=0.6)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Increase in RMSE when scrambled (mg/m³)")
    ax.set_title("Permutation importance"); ax.grid(axis="y")
    show(fig)
    st.caption("Tuned model trained on 2014, scored on 2015 (a full seasonal cycle each). Grey = negative.")
with b2:
    top = pd.Series(cfg["importance"]).sort_values(ascending=False)
    st.markdown(
        f"""
**Specific humidity (SH) is by far the strongest input** ({top.iloc[0]:.1f} mg/m³). SH is a feature *we derived*
from AT, AH and AP using the Magnus vapour-pressure equation. Water vapour has a high heat capacity, so it absorbs heat
in the flame and lowers peak temperature, and so thermal NOx. This is the same principle as water or steam injection
for NOx control. Relative humidity alone (AH) hides this: at 30 °C the same 70 % RH holds about five times more water
than at 5 °C. Once SH is given, AH adds almost nothing.

**Ambient temperature, TAT and TIT** come next: they describe how hot and how heavily loaded the machine runs.
**CDP, PR, TEY and GTEP** share importance because they all rise together with load (r > 0.9 with each other), so
scrambling one of them is partly covered by the others.

**Negative bars (AFDP, GTEP)** mean the model does *better* without them in 2015. Air-filter pressure drop is
a fouling indicator that resets whenever filters are changed, so its link to NOx learned in 2014 no longer held in 2015.
It is a candidate input to drop in a future version.
"""
    )

sens = cfg["sensitivity"]
fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), sharey=True)
for ax, v in zip(axes, ["TIT", "CDP", "AT", "AH"]):
    grid = np.linspace(sens[v]["from"], sens[v]["to"], 60)
    X = pd.DataFrame([recent_median.values] * len(grid), columns=FEATS)
    X[v] = grid
    ax.plot(grid, predict(X), color=BLUE, lw=2)
    ax.set_xlabel(f"{INPUTS[v][0]} [{INPUTS[v][1]}]")
axes[0].set_ylabel("Predicted NOx (mg/m³)")
fig.suptitle("Sensitivity of the live model: one input varied, all others at their recent median", fontweight="bold")
show(fig)
slope = cfg["humidity_slope_model_per_kgkg"]
st.markdown(
    f"""
- **Humidity (AH, at fixed temperature):** NOx falls from {sens['AH']['nox_from']:.0f} to {sens['AH']['nox_to']:.0f}
  mg/m³ as RH goes from {sens['AH']['from']:.0f} to 100 %. **Quantitative physics check:** the US regulatory ambient
  correction for gas-turbine NOx (40 CFR 60 Subpart GG) contains the factor exp(19·(H − 0.00633)), which means NOx falls
  by about **1.9 % per g/kg** of humidity. Our model, learned only from data, gives **{abs(slope) / 10:.1f} % per g/kg**:
  the same direction and the same order of magnitude. (The regulation even makes this correction optional for
  lean-premix turbines, which links to the TIT point below.)
- **Ambient temperature (AT, at fixed RH):** NOx falls from {sens['AT']['nox_from']:.0f} to {sens['AT']['nox_to']:.0f}
  mg/m³ between {sens['AT']['from']:.0f} and {sens['AT']['to']:.0f} °C. At constant RH, warm air carries much more water
  (the humidity effect above). Warm air is also less dense, so the compressor delivers less air mass and the machine
  is held back on load. Both effects lower flame temperature.
- **Turbine inlet temperature (TIT):** a simple Zeldovich argument predicts more NOx at higher TIT, but the data show
  the opposite. NOx is **high at low TIT (part load, below about 1040 °C)** and drops to a flat plateau above that
  ({sens['TIT']['nox_from']:.0f} → {sens['TIT']['nox_to']:.0f} mg/m³). This matches a **dry-low-NOx (DLN) combustor**,
  standard on modern 160 MW-class gas turbines (the data do not state the burner type). At part load these burners
  run with a richer, hotter diffusion pilot flame. Above a load threshold they switch to lean-premixed mode, where the
  flame temperature is held low and almost constant. So NOx is set by **combustion mode** as well as by temperature,
  an insight the data-driven model surfaced.
- **Compressor discharge pressure (CDP):** almost flat ({sens['CDP']['nox_from']:.1f} → {sens['CDP']['nox_to']:.1f}
  mg/m³) when changed alone. CDP moves together with TIT and TEY (load), so the model has assigned the load effect to
  those inputs. Changing CDP alone, with no change in load, is not a physically realistic move.
"""
)

st.divider()

# ================================================================ 5. LIMITS
with st.expander("5 · Data, method and limitations"):
    st.markdown(
        f"""
**Data:** 36,733 hourly averages from one natural-gas turbine in a combined cycle power plant in north-western Turkey,
2011–2015 (UCI Machine Learning Repository, DOI 10.24432/C5WC95; Kaya, Tüfekci and Uzun, 2019, *Turkish Journal of
Electrical Engineering and Computer Sciences* 27(6):4783–4796). CDP is treated as **bar** (UCI lists mbar, but values of
10–15 only fit a gas-turbine pressure ratio of 10–15). 478 hours with relative humidity above 100 % were clipped
to 100 %.

**Method:** gradient boosting (scikit-learn HistGradientBoostingRegressor), with inputs 9 sensors + 2 physics
features (specific humidity, pressure ratio). Tuned settings: `{cfg['best_params']}`. The live model is retrained on
the most recent {WIN} ({cfg['window_hours']} hours).

**Limitations:**
- The model learns correlations, not causes. Its trends were checked against combustion theory, but it does not
  replace a certified analyser.
- It knows nothing about fuel composition, burner tuning or water injection, which are not in the data.
- It is valid only inside the plant's normal operating envelope (the app warns when you leave it), and only for
  this turbine.
- Without regular recalibration, accuracy degrades as the plant ages (see 4.1).
- NOx is in mg/m³ as reported by the plant; compare it with a permit only on the same O₂ reference basis.
"""
    )
