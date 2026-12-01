# %% [markdown]
# # Stage 2 - ML pipeline: NOx prediction for an industrial gas turbine (PEMS)
#
# Run the whole file with:   python stage2_nox_pipeline.py
# Or in VS Code, click "Run Cell" above each "# %%" line to run it step by step.
#
# Steps:
#   1. Load the five yearly CSV files (2011-2015)
#   2. Explore the data (ranges, missing values, correlations, drift)
#   3. Clean: physical-limit check and outlier analysis
#   4. Chronological train/test split + scaling
#   5. Reference model (linear regression) and baseline model (default gradient boosting)
#   6. Optimisation: hyperparameter tuning with leave-one-year-out cross-validation
#   7. Evaluation A: static model on the unseen years 2014-2015 (reveals drift)
#   8. Evaluation B: realistic monthly recalibration + step-by-step optimisation ladder
#   9. Engineering interpretation: feature importance, sensitivity curves, physics check
#  10. Save results for the Stage 3 web app
#
# Runtime: about 4-5 minutes on a normal laptop.

# %% 0. Imports and settings
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save figures to files (works without a screen)
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance

RANDOM_STATE = 42  # fixed seed so results are repeatable
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colours (colour-blind-safe order) and plot style
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.edgecolor": "#9a9a9a", "axes.titleweight": "bold", "font.size": 10,
})

# Input variables (features), their units and plain-English names
FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "CDP", "TEY"]
TARGET = "NOX"
UNITS = {"AT": "°C", "AP": "mbar", "AH": "%", "AFDP": "mbar", "GTEP": "mbar",
         "TIT": "°C", "TAT": "°C", "CDP": "bar", "TEY": "MWh", "NOX": "mg/m³",
         "SH": "g/kg", "PR": "-"}
NAMES = {"AT": "Ambient temperature", "AP": "Ambient pressure", "AH": "Ambient humidity",
         "AFDP": "Air filter diff. pressure", "GTEP": "Turbine exhaust pressure",
         "TIT": "Turbine inlet temperature", "TAT": "Turbine after temperature",
         "CDP": "Compressor discharge pressure", "TEY": "Turbine energy yield",
         "NOX": "NOx", "SH": "Specific humidity", "PR": "Compressor pressure ratio"}


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close()
    print(f"   saved figure: outputs/figures/{name}")


# %% 1. Load data
# The UCI download has one CSV per year (gt_2011.csv ... gt_2015.csv), rows in time order.
frames = []
for year in range(2011, 2016):
    f = DATA_DIR / f"gt_{year}.csv"
    if not f.exists():
        raise FileNotFoundError(f"Missing {f}. Put the five UCI files in the 'data' folder.")
    d = pd.read_csv(f)
    d.columns = [c.strip().upper() for c in d.columns]  # 'NOx' or 'NOX' -> 'NOX'
    d["YEAR"] = year
    d["HOUR_INDEX"] = np.arange(len(d))  # position within the year (time order)
    frames.append(d)
df = pd.concat(frames, ignore_index=True)

print("1. DATA LOADED")
print(f"   rows: {len(df):,}   columns: {list(df.columns)}")
print(df.groupby("YEAR").size().rename("rows per year").to_string())

# %% 2. Explore the data
print("\n2. EXPLORATION")
print("   Missing values per column:", int(df.isna().sum().sum()), "in total")
print(df[FEATURES + [TARGET]].describe().T[["mean", "std", "min", "max"]].round(2).to_string())

# NOx by year: is the process stable over time? (drift check)
fig, ax = plt.subplots(figsize=(7, 3.6))
years = sorted(df["YEAR"].unique())
ax.boxplot([df.loc[df.YEAR == y, TARGET] for y in years], tick_labels=years, showfliers=False,
           patch_artist=True, boxprops=dict(facecolor="#dbe9fa", edgecolor=BLUE),
           medianprops=dict(color=BLUE, linewidth=2))
ax.set_ylabel("NOx (mg/m³)")
ax.set_title("NOx distribution by year (drift check)")
savefig("fig01_nox_by_year.png")
print("   Median NOx per year (mg/m³):", df.groupby("YEAR")[TARGET].median().round(1).to_dict())

# Correlation matrix: which inputs move together, and which move with NOx?
corr = df[FEATURES + [TARGET]].corr()
fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else "#191919")
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Correlation between variables")
savefig("fig02_correlation.png")
print("   Correlation of each input with NOx:")
print(corr[TARGET].drop(TARGET).sort_values().round(2).to_string())
strong = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
          if abs(corr.loc[a, b]) > 0.9]
print("   Input pairs with |r| > 0.9 (collinear):", strong)

# %% 3. Cleaning: physical limits and outliers
print("\n3. CLEANING")
# 3a. Physical-limit check. Relative humidity cannot exceed 100 %.
n_ah = int((df["AH"] > 100).sum())
df["AH"] = df["AH"].clip(upper=100.0)
print(f"   AH > 100 % (sensor over-range): {n_ah} rows -> clipped to 100 %")
n_neg = int((df[FEATURES + [TARGET]] < 0).sum().sum() - (df["AT"] < 0).sum())
print(f"   Negative values where physically impossible (all except AT): {n_neg}")

# 3b. Statistical outliers with the IQR rule (outside Q1 - 1.5*IQR ... Q3 + 1.5*IQR)
q1, q3 = df[FEATURES + [TARGET]].quantile(0.25), df[FEATURES + [TARGET]].quantile(0.75)
iqr = q3 - q1
is_out = (df[FEATURES + [TARGET]] < q1 - 1.5 * iqr) | (df[FEATURES + [TARGET]] > q3 + 1.5 * iqr)
out_pct = (is_out.mean() * 100).round(2)
print("   % of rows flagged as IQR outliers per variable:")
print(out_pct.to_string())
any_out = is_out.any(axis=1).mean() * 100
print(f"   Rows with at least one flagged value: {any_out:.1f} %")
print("   Decision: KEEP them. They are real hourly operating states (part load, start-up,")
print("   cold or humid days), not sensor errors. A PEMS must also work in those states, and")
print("   tree models are not distorted by extreme input values.")

fig, ax = plt.subplots(figsize=(8, 3.6))
z = (df[FEATURES + [TARGET]] - df[FEATURES + [TARGET]].mean()) / df[FEATURES + [TARGET]].std()
ax.boxplot([z[c] for c in z.columns], tick_labels=z.columns, flierprops=dict(marker=".", markersize=2,
           markerfacecolor=GREY, markeredgecolor=GREY), medianprops=dict(color=BLUE))
ax.set_ylabel("Standardised value (z)")
ax.set_title("Spread and outliers of each variable (IQR rule)")
savefig("fig03_outliers.png")

# 3c. Physics-informed features (tested in step 6, kept only if they help)
#   SH = specific humidity (g water / kg dry air): water vapour absorbs heat in the flame,
#        lowering flame temperature and therefore thermal NOx. RH alone hides this because
#        the same RH holds much more water on a hot day.
#   PR = compressor pressure ratio = CDP / AP. Higher PR -> hotter compressed air -> hotter flame.
def add_physics_features(d):
    d = d.copy()
    p_sat = 6.112 * np.exp(17.62 * d["AT"] / (243.12 + d["AT"]))  # Magnus formula, hPa = mbar
    p_v = d["AH"] / 100 * p_sat
    d["SH"] = 622 * p_v / (d["AP"] - p_v)                          # g/kg
    d["PR"] = d["CDP"] * 1000 / d["AP"]                             # CDP in bar -> mbar
    return d


df = add_physics_features(df)
FEATURES_PHYS = FEATURES + ["SH", "PR"]

# %% 4. Train/test split (by time) and scaling
print("\n4. SPLIT")
train = df[df.YEAR <= 2013].reset_index(drop=True)
test = df[df.YEAR >= 2014].reset_index(drop=True)
print(f"   Train 2011-2013: {len(train):,} rows | Test 2014-2015: {len(test):,} rows")
print("   Why by time: neighbouring hours are nearly identical, so a random split would leak")
print("   information and overstate accuracy. A PEMS must predict FUTURE hours.")
groups = train["YEAR"]           # used for leave-one-year-out cross-validation
cv = GroupKFold(n_splits=3)      # 3 folds = each of 2011, 2012, 2013 held out once
y_train, y_test = train[TARGET], test[TARGET]
print("   Scaling: StandardScaler inside the linear-regression pipeline (fitted on training")
print("   folds only, so no test information leaks). Tree models split on thresholds and")
print("   do not need scaling.")


def metrics(y_true, y_pred):
    return {"R2": r2_score(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": mean_absolute_error(y_true, y_pred)}


def cv_rmse(model, cols):
    s = cross_val_score(model, train[cols], y_train, groups=groups, cv=cv,
                        scoring="neg_root_mean_squared_error", n_jobs=-1)
    return -s.mean()


# %% 5. Reference and baseline models
print("\n5. REFERENCE AND BASELINE MODELS (cross-validated on 2011-2013)")
models = {
    "Linear regression (reference)": make_pipeline(StandardScaler(), LinearRegression()),
    "Random forest (default)": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient boosting (default) = BASELINE": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
}
cv_scores = {}
for name, m in models.items():
    t0 = time.time()
    cv_scores[name] = cv_rmse(m, FEATURES)
    print(f"   {name:42s} CV RMSE = {cv_scores[name]:.2f} mg/m³  ({time.time() - t0:.0f} s)")
print("   Baseline choice: gradient boosting builds many shallow trees, each correcting the")
print("   last, so it captures the non-linear (exponential) temperature effect and input")
print("   interactions that a straight line cannot. It is fast enough for real-time use.")

# %% 6. Optimisation: physics features + hyperparameter tuning
print("\n6. OPTIMISATION")
base = HistGradientBoostingRegressor(random_state=RANDOM_STATE)
rmse_raw = cv_scores["Gradient boosting (default) = BASELINE"]
rmse_phys = cv_rmse(base, FEATURES_PHYS)
use_phys = rmse_phys < rmse_raw - 0.01
print(f"   6a. Physics features SH + PR: CV RMSE {rmse_raw:.2f} -> {rmse_phys:.2f} mg/m³ "
      f"-> {'KEEP' if use_phys else 'DROP (no gain)'}")
COLS = FEATURES_PHYS if use_phys else FEATURES

param_space = {
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1, 0.15],
    "max_iter": [200, 300, 500, 800],
    "max_leaf_nodes": [15, 31, 63, 127],
    "max_depth": [None, 4, 6, 8, 12],
    "min_samples_leaf": [10, 20, 40, 80, 160],
    "l2_regularization": [0.0, 0.1, 0.5, 1.0, 3.0],
    "max_features": [0.5, 0.7, 1.0],
}
search = RandomizedSearchCV(
    HistGradientBoostingRegressor(random_state=RANDOM_STATE), param_space, n_iter=40,
    scoring="neg_root_mean_squared_error", cv=cv, random_state=RANDOM_STATE, n_jobs=-1,
    return_train_score=True)
t0 = time.time()
search.fit(train[COLS], y_train, groups=groups)
best_params = search.best_params_
rmse_tuned = -search.best_score_
print(f"   6b. Randomized search: 40 settings x 3 year-folds = 120 fits in {time.time() - t0:.0f} s")
print(f"       Best settings: {best_params}")
print(f"       CV RMSE: baseline {rmse_raw:.2f} -> optimised {rmse_tuned:.2f} mg/m³")
res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
res[["rank_test_score", "mean_test_score", "mean_train_score", "params"]].head(10).to_csv(
    OUT_DIR / "tuning_top10.csv", index=False)

# %% 7. Evaluation A - static model on the unseen years (dataset owners' benchmark)
print("\n7. EVALUATION A: STATIC MODEL (train 2011-2013 once, test 2014-2015)")
final = {
    "Linear regression (reference)": (make_pipeline(StandardScaler(), LinearRegression()), FEATURES),
    "Random forest (default)": (RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1), FEATURES),
    "Gradient boosting - baseline": (HistGradientBoostingRegressor(random_state=RANDOM_STATE), FEATURES),
    "Gradient boosting - tuned": (HistGradientBoostingRegressor(random_state=RANDOM_STATE, **best_params), COLS),
}
rows_a, preds_a = [], {}
for name, (m, cols) in final.items():
    m.fit(train[cols], y_train)
    p = m.predict(test[cols])
    preds_a[name] = p
    r = metrics(y_test, p)
    rows_a.append({"Model": name, "Test R2": r["R2"], "Test RMSE (mg/m³)": r["RMSE"],
                   "Test MAE (mg/m³)": r["MAE"], "Mean bias (mg/m³)": float((p - y_test).mean()),
                   "Train RMSE (mg/m³)": metrics(y_train, m.predict(train[cols]))["RMSE"]})
results_a = pd.DataFrame(rows_a)
results_a.to_csv(OUT_DIR / "evaluation_A_static.csv", index=False)
print(results_a.round(3).to_string(index=False))
static_model = final["Gradient boosting - tuned"][0]
p_static = preds_a["Gradient boosting - tuned"]
print(f"   Median NOx fell from {df[df.YEAR == 2013][TARGET].median():.1f} (2013) to "
      f"{df[df.YEAR == 2014][TARGET].median():.1f} mg/m³ (2014) while load and firing temperature stayed")
print("   about the same. Every static model therefore over-predicts (positive bias) and R² can even")
print("   turn negative (worse than guessing the test mean). The plant itself changed after 2013:")
print("   likely combustor maintenance/re-tuning or analyser recalibration. This is concept drift.")

# %% 8. Evaluation B - realistic PEMS: monthly recalibration (walk-forward)
# A real PEMS is re-checked against the analyser regularly and re-calibrated.
# We simulate this: split each year into blocks of 600 hours (about one month of operation).
# For every block in 2014-2015, train only on hours BEFORE that block, then predict the block.
print("\n8. EVALUATION B: MONTHLY RECALIBRATION (walk-forward, the realistic PEMS scenario)")
BLOCK = 600
df["BLOCK"] = df.groupby("YEAR").cumcount() // BLOCK
is_first = df.groupby(["YEAR", "BLOCK"]).cumcount() == 0


def walk_forward(years, make_model, cols, window=None):
    """Predict each ~monthly block of `years` with a model trained on earlier hours only.
    window = number of most recent hours used for training (None = all history)."""
    idx = df.index[df.YEAR.isin(years)]
    starts = df.index[df.YEAR.isin(years) & is_first].tolist() + [idx.max() + 1]
    pred = pd.Series(np.nan, index=idx)
    for a, b in zip(starts[:-1], starts[1:]):
        lo = 0 if window is None else max(0, a - window)
        tr = df.iloc[lo:a]
        pred.loc[a:b - 1] = make_model().fit(tr[cols], tr[TARGET]).predict(df.iloc[a:b][cols])
    return pred


tuned = lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE, **best_params)
default = lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE)
linear = lambda: make_pipeline(StandardScaler(), LinearRegression())

# 8a. Choose the training window on VALIDATION year 2013 only (2014-2015 stay untouched)
print("   8a. Training-window length chosen on 2013 (history 2011-2012 only):")
windows = {"all history": None, "12 months": 7200, "8 months": 4800, "6 months": 3600, "4 months": 2400}
val = {}
for wname, w in windows.items():
    pv = walk_forward([2013], tuned, COLS, w)
    val[wname] = metrics(df.loc[pv.index, TARGET], pv)["RMSE"]
    print(f"       {wname:12s} validation RMSE (2013) = {val[wname]:.2f} mg/m³")
best_w_name = min(val, key=val.get)
WINDOW = windows[best_w_name]
print(f"       -> chosen: {best_w_name}. Recent data describe the CURRENT state of the burner and")
print("          sensors better; too short a window misses part of the seasonal (ambient) range.")

# 8b. Step-by-step optimisation, measured on the test years 2014-2015
print("   8b. Optimisation ladder on the test years 2014-2015:")
ladder_def = [
    ("0. Baseline: default GB, static", None),
    ("1. + monthly recalibration", (default, FEATURES, None)),
    ("2. + physics features + tuned settings", (tuned, COLS, None)),
    (f"3. + {best_w_name} training window = FINAL", (tuned, COLS, WINDOW)),
    (f"Reference: linear regression, same scheme", (linear, FEATURES, WINDOW)),
]
ladder, preds_b = [], {}
for name, spec in ladder_def:
    p = pd.Series(preds_a["Gradient boosting - baseline"]) if spec is None else walk_forward([2014, 2015], *spec)
    preds_b[name] = p.values
    r = metrics(y_test.values, p.values)
    ladder.append({"Step": name, "Test R2": r["R2"], "Test RMSE (mg/m³)": r["RMSE"],
                   "Test MAE (mg/m³)": r["MAE"], "Mean bias (mg/m³)": float((p.values - y_test.values).mean())})
    print(f"       {name:45s} R² {r['R2']:6.3f} | RMSE {r['RMSE']:5.2f} | MAE {r['MAE']:5.2f} mg/m³")
ladder = pd.DataFrame(ladder)
ladder.to_csv(OUT_DIR / "evaluation_B_optimisation_ladder.csv", index=False)
final_name = ladder_def[3][0]
p_final = preds_b[final_name]
r0, r3 = ladder.iloc[0], ladder.iloc[3]
r1, r2 = ladder.iloc[1], ladder.iloc[2]
print(f"   Baseline -> final: RMSE {r0['Test RMSE (mg/m³)']:.2f} -> {r3['Test RMSE (mg/m³)']:.2f} mg/m³ "
      f"({(1 - r3['Test RMSE (mg/m³)'] / r0['Test RMSE (mg/m³)']) * 100:.0f} % lower), "
      f"R² {r0['Test R2']:.3f} -> {r3['Test R2']:.3f}")
print(f"   Effect of tuning + physics features alone (step 1 -> 2): RMSE {r1['Test RMSE (mg/m³)']:.2f} -> "
      f"{r2['Test RMSE (mg/m³)']:.2f} mg/m³")

mean_nox = y_test.mean()
print("\n   What the final numbers mean physically:")
print(f"   - Mean NOx in 2014-2015 is {mean_nox:.1f} mg/m³; typical error (MAE) is {r3['Test MAE (mg/m³)']:.1f} mg/m³ "
      f"= {r3['Test MAE (mg/m³)'] / mean_nox * 100:.0f} % of it.")
print(f"   - R² = {r3['Test R2']:.2f}: the model explains about {r3['Test R2'] * 100:.0f} % of the hour-to-hour NOx")
print("     variation caused by weather, load and firing temperature; the rest is burner state, fuel")
print("     quality and analyser noise that no input variable records.")
print(f"   - RMSE = {r3['Test RMSE (mg/m³)']:.1f} mg/m³ is the safety margin to keep below a permit limit if")
print("     the prediction is used while the analyser is offline.")

per_year = pd.DataFrame([{"Year": y, **metrics(y_test[test.YEAR == y], p_final[test.YEAR == y]),
                          "Mean bias (mg/m³)": float((p_final - y_test)[test.YEAR == y].mean()),
                          "Static RMSE (mg/m³)": metrics(y_test[test.YEAR == y], p_static[test.YEAR == y])["RMSE"]}
                         for y in (2014, 2015)])
print("\n   Final scheme per test year (static model RMSE shown for comparison):")
print(per_year.round(3).to_string(index=False))

# Figure: optimisation ladder
fig, ax = plt.subplots(figsize=(8.5, 3.8))
labels = ["Baseline\n(default GB,\nstatic)", "+ monthly\nrecalibration", "+ physics features\n+ tuned settings",
          f"+ {best_w_name}\nwindow\n(FINAL)", "Linear regression\n(same scheme)"]
vals = ladder["Test RMSE (mg/m³)"].values
bars = ax.bar(labels, vals, color=["#9cc3f0", "#6aa6ea", "#3f8be3", BLUE, GREY], width=0.62)
for b, v, r2v in zip(bars, vals, ladder["Test R2"].values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}\nR² {r2v:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, vals.max() * 1.25)
ax.set_ylabel("Test RMSE, 2014-2015 (mg/m³)")
ax.set_title("Baseline vs optimised model: each step's effect on unseen years")
ax.grid(axis="x")
savefig("fig04_optimisation_ladder.png")

# Figure: parity (final)
rm = r3["Test RMSE (mg/m³)"]
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(y_test, p_final, s=3, alpha=0.25, color=BLUE, edgecolors="none")
lo, hi = y_test.min() - 2, y_test.max() + 2
ax.plot([lo, hi], [lo, hi], color="#191919", lw=1.2, label="Perfect prediction")
ax.plot([lo, hi], [lo + rm, hi + rm], "--", color=GREY, lw=1, label="± RMSE")
ax.plot([lo, hi], [lo - rm, hi - rm], "--", color=GREY, lw=1)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("Measured NOx (mg/m³)"); ax.set_ylabel("Predicted NOx (mg/m³)")
ax.set_title(f"Parity plot, 2014-2015 (R² = {r3['Test R2']:.2f})")
ax.legend(loc="upper left", frameon=False)
savefig("fig05_parity.png")

# Figure: residuals (final)
resid = y_test.values - p_final
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), gridspec_kw={"width_ratios": [1.6, 1]})
axes[0].scatter(p_final, resid, s=3, alpha=0.25, color=BLUE, edgecolors="none")
axes[0].axhline(0, color="#191919", lw=1)
axes[0].set_xlabel("Predicted NOx (mg/m³)"); axes[0].set_ylabel("Measured - predicted (mg/m³)")
axes[0].set_title("Residuals vs prediction")
axes[1].hist(resid, bins=60, color=BLUE, alpha=0.85)
axes[1].axvline(0, color="#191919", lw=1)
axes[1].set_xlabel("Residual (mg/m³)"); axes[1].set_ylabel("Hours")
axes[1].set_title("Residual distribution")
savefig("fig06_residuals.png")

# Figure: error over time, static vs recalibrated (drift)
fig, ax = plt.subplots(figsize=(9, 3.4))
x = np.arange(len(y_test))
ax.plot(x, pd.Series(y_test.values - p_static).rolling(168, center=True).mean(), color=ORANGE, lw=2,
        label="Static model (trained 2011-2013)")
ax.plot(x, pd.Series(resid).rolling(168, center=True).mean(), color=BLUE, lw=2,
        label=f"Final model (monthly recalibration, {best_w_name})")
ax.axhline(0, color="#191919", lw=1)
n14 = int((test.YEAR == 2014).sum())
ax.axvline(n14, color=GREY, ls="--", lw=1)
ax.set_xlabel("Hour in test period (left: 2014, right: 2015)")
ax.set_ylabel("Measured - predicted,\n1-week mean (mg/m³)")
ax.set_title("Drift: the static model drifts away, recalibration keeps the error near zero")
ax.legend(frameon=False, loc="lower left", fontsize=8)
savefig("fig07_drift_static_vs_recalibrated.png")

# %% 9. Engineering interpretation
print("\n9. INTERPRETATION")
# 9a. Permutation importance on a clean hold-out with a full seasonal cycle: train 2014, test 2015
m_imp = tuned().fit(df[df.YEAR == 2014][COLS], df[df.YEAR == 2014][TARGET])
h15 = df[df.YEAR == 2015]
r_imp = metrics(h15[TARGET], m_imp.predict(h15[COLS]))
pi = permutation_importance(m_imp, h15[COLS], h15[TARGET], n_repeats=5, random_state=RANDOM_STATE,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=COLS).sort_values()
print(f"   Permutation importance (model trained on 2014, tested on 2015: RMSE {r_imp['RMSE']:.2f}):")
print(imp.sort_values(ascending=False).round(2).to_string())
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.barh([f"{NAMES[c]} ({c})" for c in imp.index], imp.values, color=BLUE, height=0.6)
ax.set_xlabel("Increase in RMSE when the input is scrambled (mg/m³)")
ax.set_title("Which inputs the model relies on")
ax.grid(axis="y")
savefig("fig08_feature_importance.png")

# 9b. Deployed model = tuned model on the most recent window (this is what the app uses)
recent = df.iloc[-WINDOW:] if WINDOW else df
deployed = tuned().fit(recent[COLS], recent[TARGET])
med = recent[FEATURES].median()


def sensitivity(model, var, n=40):
    grid = np.linspace(df[var].quantile(0.01), df[var].quantile(0.99), n)
    X = pd.DataFrame([med.values] * n, columns=FEATURES)
    X[var] = grid
    return grid, model.predict(add_physics_features(X)[COLS])


sens_vars = ["TIT", "CDP", "AT", "AH"]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
sens_summary = {}
for ax, v in zip(axes, sens_vars):
    g, p = sensitivity(deployed, v)
    ax.plot(g, p, color=BLUE, lw=2)
    ax.set_xlabel(f"{NAMES[v]} ({UNITS[v]})")
    sens_summary[v] = {"from": float(g[0]), "to": float(g[-1]), "nox_from": float(p[0]), "nox_to": float(p[-1])}
    print(f"   {v}: {g[0]:.1f} -> {g[-1]:.1f} {UNITS[v]}  ==>  NOx {p[0]:.1f} -> {p[-1]:.1f} mg/m³")
axes[0].set_ylabel("Predicted NOx (mg/m³)")
fig.suptitle("Sensitivity of the deployed model: one input varied, others at their recent median", fontweight="bold")
savefig("fig09_sensitivity.png")

# 9c. Physics check: humidity effect vs the regulatory ambient correction for gas-turbine NOx
#     (US 40 CFR 60 Subpart GG): NOx_ISO = NOx_obs * (P_ref/P_obs)^0.5 * exp(19*(H_obs - 0.00633)) * (288/T_amb)^1.53
#     -> at fixed T and P, ln(NOx_obs) falls by 19 per kg water / kg air, i.e. about 1.9 % per g/kg.
g, p = sensitivity(deployed, "AH")
Xh = pd.DataFrame([med.values] * len(g), columns=FEATURES); Xh["AH"] = g
H = add_physics_features(Xh)["SH"].values / 1000  # kg/kg
slope_model = np.polyfit(H, np.log(p), 1)[0]
print(f"   Humidity check: model d(ln NOx)/dH = {slope_model:.1f} per kg/kg "
      f"({slope_model / 10:.1f} % per g/kg) vs Subpart GG correction = -19 per kg/kg (-1.9 % per g/kg)")

# %% 10. Save everything the Stage 3 app needs
df[["YEAR"] + FEATURES + ["CO", TARGET]].to_csv(DATA_DIR / "gt_all_years.csv", index=False)
pd.DataFrame({"YEAR": test.YEAR.values, "NOX": y_test.values, "pred_static": p_static,
              "pred_final": p_final}).round(3).to_csv(OUT_DIR / "test_predictions.csv", index=False)
config = {
    "features": FEATURES, "use_physics_features": bool(use_phys), "model_columns": COLS,
    "best_params": best_params, "window_hours": WINDOW, "window_name": best_w_name,
    "window_validation_rmse_2013": val,
    "cv_rmse": {"baseline": rmse_raw, "physics_features": rmse_phys, "tuned": rmse_tuned},
    "evaluation_A_static": results_a.round(4).to_dict(orient="records"),
    "evaluation_B_ladder": ladder.round(4).to_dict(orient="records"),
    "per_year_final": per_year.round(4).to_dict(orient="records"),
    "importance": imp.sort_values(ascending=False).round(4).to_dict(),
    "importance_holdout_rmse": r_imp["RMSE"],
    "sensitivity": sens_summary,
    "humidity_slope_model_per_kgkg": float(slope_model),
    "ranges": {c: {"min": float(df[c].quantile(0.005)), "max": float(df[c].quantile(0.995)),
                   "median": float(df[c].median())} for c in FEATURES},
    "test_mean_nox": float(mean_nox),
    "median_nox_by_year": df.groupby("YEAR")[TARGET].median().round(2).to_dict(),
}
with open(OUT_DIR / "model_config.json", "w") as f:
    json.dump(config, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("\n10. SAVED: data/gt_all_years.csv, outputs/model_config.json, outputs/test_predictions.csv,")
print("    outputs/*.csv, outputs/figures/*.png")
print("DONE.")
