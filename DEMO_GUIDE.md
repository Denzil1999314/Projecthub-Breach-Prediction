# Demo guide: presenting the project step by step

The demo has two halves, the same as a typical "notebook + Streamlit" project:
- the **Jupyter notebook**, where the work was done
- the **Streamlit app**, which presents it: Part 1 Data & Training, Part 2 Live prediction

Total time is about 10–12 minutes.

---

## 0. One-line opening (30 s)
> "ProjectHub AI is a ticket-management platform. My project is its prediction module: the moment a support ticket is created, the model predicts whether it will **miss its resolution deadline**, so a manager can step in early instead of finding out afterwards. Think of it like a skin-cancer classifier, but the input is a ticket and the two classes are *will breach* and *on time*."

## 1. Notebook walkthrough (3 min)
Open `notebooks/ProjectHub_Breach_Prediction.ipynb` (or the `.html` copy) and scroll through these points:
1. **Success criteria were written before modelling.** Point to the 5 targets at the top.
2. **Raw data audit** (Step 2). 15 spellings of priority, two date formats, duplicates. Prepare the data before modelling.
   **Five models compared** (Step 6). Two baselines and three ML models; logistic regression wins on cross-validation.
3. **Leakage demo** (end of Step 7). Adding comment count gives AUC 0.90, but that information isn't available at creation time, so it was excluded.
4. **Acceptance table** (Step 8). All 5 criteria pass.

> "That's the engineering. Now here's the same work as an app."

## 2. Launch the app
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
It opens at http://localhost:8501.

## 3. Part 1 · Data & Training (4 min)
The headline cards show 6,597 raw rows, 6,470 clean, a 26.6% breach rate and a test ROC-AUC of 0.766.

| Tab | What to show | What to say |
|---|---|---|
| ① Dataset | Pick **Priority** in the dropdown | "Same value, many spellings: P1, crit, CRITICAL. Real exports look like this." |
| ② Data preparation | The cleaning log | "Every rule is logged with the rows it touched. Bad rows are rejected with a reason, never silently deleted." |
| ③ Analysis | Switch the breakdown: Priority, then Category, then Project | "Integration issues breach 3× more than access requests. Unassigned and Friday-afternoon tickets are much riskier." |
| ④ Model training | CV table, then the acceptance table, then the ROC curve | "Trained on 18 months, tested on the next 6, which it never saw. 0.766 vs 0.664 for the simple rule. All 5 criteria pass." |
| ④ (optional) | Click **▶ Retrain model now** | "Retraining from scratch takes about 20 seconds and gives the same result, because the whole pipeline is reproducible." |

## 4. Part 2 · Predict a ticket (4 min)
Switch to **2 · Predict a ticket** in the sidebar.

**Scenario A: the default ticket.** A Power BI report bug, Medium priority, raised Friday 4 pm, unassigned.
- Click **Predict breach risk**. Result: **about 61%, High risk, flagged.**
- Point to **"Why"**: unassigned and Friday PM push the risk up.
- Point to **What-if**: "If the manager assigns it now to a reliable engineer, risk drops to about 22% and the flag clears. That's the action the model recommends."

**Scenario B: change the inputs live.**
- Set Category = **Access**, Type = **Query**, Day = **Tuesday**, Hour = **10**, and pick an assignee. Predict. Risk drops to low.
- Set Category = **Integration**, Priority = **Critical**, Project = **DAT**. Predict. Risk climbs to high.

**Scenario C: prove it on real unseen tickets.**
- Choose **🔎 Replay a real test-window ticket**.
- Choose **Highest risk**: the model said breach, and it actually took 336 h. ✅
- Choose **Lowest risk**: predicted on time, and it actually met its target. ✅
- Choose **Random** a few times. Most are correct. Be honest that some will be wrong: "It catches about two-thirds of the tickets that go on to breach."

## 5. Close (30 s)
> "Data preparation, analysis and a baseline model that beats defined targets, all reproducible. The model only suggests; a person decides. Next steps: run it on real approved data and add text understanding of the ticket description."

## Likely reviewer questions
| Question | Answer |
|---|---|
| Why synthetic data? | The blueprint forbids real client data before approval. I built it to the product's exact schema and made it messy on purpose. A fixed seed makes it reproducible. |
| Why logistic regression over gradient boosting? | It had the best time-series CV score, it's explainable (that's what powers the "Why" chart), and its probabilities are well calibrated. |
| Why ROC-AUC 0.70 as the bar? | 0.5 is chance, and the simple business rule scores 0.66. The bar requires a clear, useful gain over both. |
| Why not a random train/test split? | It would let the model learn from the future. Splitting by time mirrors how the model would really be used. |
| How do you know it isn't overfitting? | The CV score (0.785) and the unseen test score (0.766) are close, and performance holds across every project and priority. |
