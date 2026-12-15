# Upload to GitHub and host on Streamlit Community Cloud

How the pieces fit together:
```
Your computer ──git push──▶ GitHub repository ──auto-deploy──▶ Streamlit Community Cloud
 (notebook trains model)      (stores code, data, model)          (runs app + model, public link)
```
GitHub stores the project. Streamlit Cloud reads the repo, installs `requirements.txt`, and runs `app/streamlit_app.py` with the saved model `models/breach_model.joblib`. Every new `git push` redeploys the app automatically.

---

## Part A · Run everything locally first
```bash
# 1. Unzip the project and open a terminal in the folder
cd projecthub_breach_model

# 2. Create a virtual environment (Python 3.13 recommended; 3.11+ required)
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # Mac / Linux

# 3. Install packages
pip install -r requirements-dev.txt

# 4. Train: open the notebook and choose Run All
jupyter notebook notebooks/ProjectHub_Breach_Prediction.ipynb

# 5. Check the tests pass
python -m pytest -q

# 6. Start the app at http://localhost:8501
streamlit run app/streamlit_app.py
```

## Part B · Upload to GitHub
1. Sign in at **github.com** and click **New repository**.
   - Name: `projecthub-breach-prediction`
   - Visibility: **Public** (the free Streamlit Cloud tier deploys public repos most simply)
   - Do **not** tick "Add README" or ".gitignore" (the project already has them)
   - Click **Create repository**
2. In the terminal, inside the project folder:
```bash
git init
git add .
git commit -m "ProjectHub breach prediction: data prep, analysis, model, Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/projecthub-breach-prediction.git
git push -u origin main
```
3. Refresh the GitHub page. You should see `app/`, `data/`, `models/`, `notebooks/`, `src/` and `README.md`.

> **No git installed?** Open the new repo page, click **uploading an existing file**, and drag in the project folder's contents. Keep the folder structure the same.

## Part C · Host on Streamlit Community Cloud
1. Go to **share.streamlit.io** and sign in **with GitHub**.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Fill in:
   | Field | Value |
   |---|---|
   | Repository | `<your-username>/projecthub-breach-prediction` |
   | Branch | `main` |
   | Main file path | `app/streamlit_app.py` |
   | App URL | e.g. `projecthub-breach` |
4. Open **Advanced settings**, set **Python version = 3.13**, and save.
5. Click **Deploy**. The first build takes 2–5 minutes. You get a link like `https://projecthub-breach.streamlit.app`.

## Part D · Updating later
Change the code or retrain in the notebook, then:
```bash
git add .
git commit -m "Retrained model"
git push
```
The app redeploys automatically within a minute or two.

## Troubleshooting
| Problem | Fix |
|---|---|
| Build fails installing packages | In Advanced settings, check that Python is set to 3.13, then click **Reboot app** |
| "File not found: data/... or models/..." | The `data/`, `models/` and `reports/` folders must be pushed to GitHub (they are, unless you edited `.gitignore`) |
| Model fails to load (version mismatch) | Nothing to do: the app retrains automatically on first start (about 20 s) |
| App goes to sleep | Free apps sleep after inactivity. Open the link and click **Yes, get this app back up**. Open it a few minutes before your demo. |
