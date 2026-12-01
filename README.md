# NOx Predictive Emission Monitoring System (PEMS) for an Industrial Gas Turbine

End-to-end ML project for *Machine Learning in Chemical Engineering*.
A gradient-boosting model predicts NOx (mg/m³) in gas-turbine flue gas from 9 routine process sensors,
and a Streamlit web app serves live predictions with engineering analysis.

Data: UCI Gas Turbine CO and NOx Emission Data Set (36,733 hourly records, 2011–2015), CC BY 4.0,
DOI 10.24432/C5WC95. Kaya, Tüfekci & Uzun (2019), Turkish J. Elec. Eng. & Comp. Sci. 27(6): 4783–4796.

## Folder contents

| File / folder | What it is |
| --- | --- |
| `stage2_nox_pipeline.py` | Stage 2 script: preprocessing, baseline vs optimised models, evaluation, plots |
| `stage2_nox_pipeline.ipynb` | Same pipeline as a Jupyter notebook (step-by-step cells) |
| `app.py` | Stage 3 Streamlit web app |
| `requirements.txt` | Python packages the app needs |
| `data/gt_2011.csv … gt_2015.csv` | Raw UCI files |
| `data/gt_all_years.csv` | Combined, cleaned data (made by the Stage 2 script, used by the app) |
| `outputs/model_config.json` | Tuned settings + metrics (made by the Stage 2 script, used by the app) |
| `outputs/test_predictions.csv` | 2014–2015 predictions (static and final model), used by the app |
| `outputs/figures/` | All Stage 2 plots |
| `outputs/evaluation_A_static.csv` | Static models on 2014–2015 (shows drift) |
| `outputs/evaluation_B_optimisation_ladder.csv` | Baseline → optimised, step by step |
| `outputs/stage2_run_log.txt` | Full printed output of the final run |

**Headline result (unseen years 2014–2015):** baseline R² −0.44 / RMSE 12.68 mg/m³ →
final model (tuned gradient boosting + physics features + monthly recalibration on the last 6 months)
R² 0.67 / RMSE 6.04 mg/m³ / MAE 4.09 mg/m³.

---

## A. Run it on your laptop (VS Code)

1. Install **Python 3.11 or newer** from python.org (tick "Add Python to PATH" on Windows).
2. Unzip this folder and open it in VS Code: *File → Open Folder*.
3. Open a terminal in VS Code: *Terminal → New Terminal*.
4. Install the packages:
   ```
   pip install -r requirements.txt
   ```
5. Run the Stage 2 pipeline (about 4–5 minutes):
   ```
   python stage2_nox_pipeline.py
   ```
   It prints every step and saves the plots in `outputs/figures/`.
   For a cell-by-cell demo, open `stage2_nox_pipeline.ipynb` instead (VS Code asks to install the
   Jupyter extension and `ipykernel` the first time — click Install).
6. Start the app:
   ```
   streamlit run app.py
   ```
   Your browser opens at `http://localhost:8501`.

## B. Put the app online (Streamlit Community Cloud, free, ~10 minutes)

The rubric needs a **live hosted URL**. No coding or git commands needed.

1. **Make a GitHub account** at github.com (free).
2. **Create a repository:** click **+ → New repository**, name it `nox-pems`, choose **Public**, tick
   *Add a README file*, click **Create repository**.
3. **Upload the files:** in the repository click **Add file → Upload files**, then drag in:
   `app.py`, `requirements.txt`, `stage2_nox_pipeline.py`, `stage2_nox_pipeline.ipynb`,
   and the **`data`** and **`outputs`** folders (drag the folders themselves so the structure is kept).
   Click **Commit changes**.
   - Check that the repository now shows `data/gt_all_years.csv`, `outputs/model_config.json` and
     `outputs/test_predictions.csv`. The app will not start without them.
4. **Deploy:** go to share.streamlit.io, click **Continue with GitHub** and allow access.
   Click **Create app → Deploy a public app from GitHub**, then choose:
   - Repository: `your-username/nox-pems`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: pick a name, e.g. `gas-turbine-nox`
   Click **Deploy**. The first start takes 2–4 minutes while it installs packages.
5. Copy the URL (like `https://gas-turbine-nox.streamlit.app`) — this is your Stage 3 link.

**Tips**
- A free app "sleeps" after some days without visitors. Open the link the morning of your presentation
  and click *"Yes, get this app back up"* if asked.
- If the app shows an error, click **Manage app** (bottom right) to read the log. The most common cause is
  a missing `data/` or `outputs/` file — upload it and the app restarts by itself.
