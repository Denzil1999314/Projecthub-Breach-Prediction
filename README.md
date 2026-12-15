# ProjectHub AI: Ticket Breach Prediction

**🔗 Live app:** [Open the Streamlit app](https://projectapp-breach-prediction-gnuixmvobzks2odteit2dg.streamlit.app/)

**When a support ticket is created, predict whether it will miss its resolution deadline**, so a manager can act early.
This is a controlled data project (data preparation → analysis → baseline predictive model)  the ProjectHub AI blueprint.

| | |
This is a controlled data project (data preparation → analysis → baseline predictive model) for Phase 5 of the ProjectHub AI blueprint.

| | |
|---|---|
| Input | A ticket's details at creation (type, priority, category, project, assignee workload, time created…) |
| Output | Breach risk %, plus a flag-for-review decision |
| Classes | **Breach** (resolved after its target: Critical 24h · High 72h · Medium 120h · Low 240h) vs **On time** |
| Model | Logistic regression, chosen from 5 compared models |
| Result | **Test ROC-AUC 0.766** vs 0.664 for a business rule and 0.500 for chance. **All 5 acceptance criteria pass.** |

---

## 1 · The notebook: data visualisation and model code, with comments
`notebooks/ProjectHub_Breach_Prediction.ipynb` is **self-contained**. Every line of code is in the notebook and commented. Run it top to bottom with **Run → Run All** (about 30 s).

| Step | What it does |
|---|---|
| 0 Setup | Imports, folder paths, chart style |
| 1 Load | Reads the dataset; data dictionary |
| 2 Audit | Measures the data problems |
| 3 Prepare | Cleans and validates; saves the clean data and data-quality log |
| 4 Visualise | Breach rate by segment, resolution vs target |
| 5 Features | Builds the 19 creation-time inputs; workload and timing charts |
| 6 Model | Time split, 5 models, cross-validation, threshold tuning, test scores |
| 7 Evaluate | ROC/PR curves, confusion matrix, calibration, feature importance, segment check, leakage demo |
| 8 Accept | Checks the 5 pre-defined criteria |
| 9 Save | Saves `models/breach_model.joblib` and `reports/metrics.json` **for the app** |
| 10 Try it | Predicts a new ticket with the saved model |
| 11 Conclude | Limitations and next steps |

A read-only copy is in `notebooks/ProjectHub_Breach_Prediction.html`.

**Models compared:** Prior baseline (0.500) · Rule baseline, priority × category (0.664) · **Logistic regression (0.766) ✅** · Random forest (0.741) · Gradient boosting (0.749).

## 2 · The dataset: what to feed and where
Put the input file here (already included):
```
data/raw/projecthub_tracker_export_raw.csv
```
It holds 6,597 synthetic tickets from 5 projects (2024–2025) in the blueprint's schema, deliberately messy. Column definitions, and how to swap in real data: **[DATASET.md](DATASET.md)**.

## 3 · GitHub
Push the whole folder, including `data/`, `models/` and `reports/` (the hosted app needs them). Step-by-step commands: **[GITHUB_AND_DEPLOY.md](GITHUB_AND_DEPLOY.md)** (Part B).

## 4 · Hosting: Streamlit Community Cloud
Streamlit Cloud deploys straight from the GitHub repo and runs the app together with the saved model. Main file: `app/streamlit_app.py`. Steps: **[GITHUB_AND_DEPLOY.md](GITHUB_AND_DEPLOY.md)** (Part C).

The app has two parts:
- **Part 1 · Data & Training:** the dataset, cleaning log, interactive charts, model comparison, acceptance checks, and live retraining.
- **Part 2 · Predict:** enter a new ticket to get its risk %, decision, why, and what-if scenarios; or replay real unseen tickets against their actual outcomes.

How to present it: **[DEMO_GUIDE.md](DEMO_GUIDE.md)**.

---

## Folder structure
```
projecthub_breach_model/
├── notebooks/
│   ├── ProjectHub_Breach_Prediction.ipynb   ← 1. all analysis + model code (run this)
│   └── ProjectHub_Breach_Prediction.html    read-only copy
├── data/
│   ├── raw/projecthub_tracker_export_raw.csv ← 2. THE INPUT DATASET
│   └── processed/                           clean data, data-quality log, rejected rows (from the notebook)
├── models/breach_model.joblib               trained model (from the notebook, used by the app)
├── reports/                                 metrics.json, test predictions, model card, figures, screenshots
├── app/streamlit_app.py                     ← 4. the hosted web app
├── src/                                     the same pipeline as scripts (used by the app and tests)
│   ├── generate_data.py                     recreates the dataset (seed 42)
│   ├── prepare.py · features.py · train.py
├── tests/test_pipeline.py                   data integrity and leakage tests
├── .streamlit/config.toml                   app theme
├── requirements.txt                         app packages (Streamlit Cloud uses this)
├── requirements-dev.txt                     + notebook and test packages
├── DATASET.md · GITHUB_AND_DEPLOY.md · DEMO_GUIDE.md
└── .gitignore
```
The notebook and `src/` contain the same cleaning and feature code, so both produce identical results (verified: same model, same scores).

## Quick start
```bash
pip install -r requirements-dev.txt
jupyter notebook notebooks/ProjectHub_Breach_Prediction.ipynb   # Run All
streamlit run app/streamlit_app.py
```
