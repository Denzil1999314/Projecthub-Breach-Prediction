# Model card: breach-baseline-1.0

**Purpose.** At ticket creation, estimate the probability that the ticket will miss its resolution target. The output is a **suggestion** shown to a project manager, who decides whether to act (blueprint principle 3.2). It never changes priority, assignment or SLA on its own.

**Model.** Scikit-learn pipeline: one-hot encoding (categoricals) and standard scaling (numerics), followed by `LogisticRegression(C=0.5)`. Decision threshold 0.295 (F1-optimal on the Apr–Jun 2025 validation window).

**Data.** Synthetic ProjectHub tracker export (seed 42). 6,265 tickets with a known outcome: 4,520 train (created Jan 2024 to Jun 2025) and 1,745 test (created Jul to Dec 2025). Breach rate is 25.9% in train and 28.2% in test.

**Features (19).** Project, type, priority, category, source, reporter team, target hours, unassigned flag, external client reference, due date present / days to due, description length (log), title words, hour created, Friday-PM/weekend flag, December flag, assignee open load at creation, project backlog at creation, assignee prior breach rate (point-in-time, shrunk towards the organisation average).

**Test performance.** ROC-AUC 0.766 (95% CI 0.741–0.788) · PR-AUC 0.575 · Brier 0.166 · F1 0.545 · precision 0.473 · recall 0.642.
Baselines: priority × category rule AUC 0.664; base-rate prior AUC 0.500 / Brier 0.203.
Per segment: AUC 0.72–0.78 across priorities and 0.72–0.83 across projects.

**Limitations.**
* Trained on synthetic data, so results show that the method works, not the real business effect.
* Targets are calendar-hour assumptions, not approved SLAs.
* Acting on flags changes future outcomes (feedback loop). Monitor this and retrain.
* The Critical segment is small (113 test tickets), so its metrics are the least certain.

**Monitoring.** Track monthly AUC, recall at the threshold, calibration and input drift (category/type mix, workload). Retrain each quarter, or sooner if AUC drops below 0.70.
