"""
Baseline predictive model: will a ticket breach its resolution target?

Protocol (fixed before looking at test results):
  * Time-based split - train on tickets created before 2025-07-01, test on
    tickets created from 2025-07-01. Random splits would let the model see the
    future and inflate scores.
  * Model selection with 5-fold TimeSeriesSplit cross-validation on train only.
  * Decision threshold tuned on a validation window (2025-04-01 to 2025-06-30)
    carved from train; the test window is scored exactly once.
  * Acceptance criteria (ACCEPTANCE below) defined up front.

Usage:  python src/train.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

try:
    from .features import CATEGORICAL, NUMERIC, TARGET, build_features
except ImportError:  # run as script
    from features import CATEGORICAL, NUMERIC, TARGET, build_features

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "tickets_clean.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TEST_START = pd.Timestamp("2025-07-01")
VAL_START = pd.Timestamp("2025-04-01")
SEED = 42

# Defined baseline performance - the model is "accepted" only if all hold on the test window.
ACCEPTANCE = {
    "roc_auc_min": 0.70,             # ranking quality well above chance (0.50)
    "auc_lift_over_rule_min": 0.03,  # must beat the simple priority x category rule
    "f1_min": 0.50,                  # breach-class F1 at the tuned threshold
    "f1_must_beat_always_breach": True,
    "brier_must_beat_prior": True,   # probabilities better than predicting the base rate
}


def load_modelling_frame(path: Path = CLEAN) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path, parse_dates=["created_at", "resolved_at", "last_updated", "due_date"])
    X_all = build_features(df)           # history features use every ticket (incl. cancelled)
    keep = df["outcome_known"] & (df["status"] != "Cancelled")
    return df[keep].reset_index(drop=True), X_all[keep].reset_index(drop=True)


def time_split(df, X):
    tr = df["created_at"] < TEST_START
    return X[tr], df.loc[tr, TARGET].astype(int), X[~tr], df.loc[~tr, TARGET].astype(int), tr


def make_models() -> dict[str, Pipeline]:
    ohe = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                             ("num", StandardScaler(), NUMERIC)])
    ordinal = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                        unknown_value=-1), CATEGORICAL),
                                 ("num", "passthrough", NUMERIC)])
    cat_mask = [True] * len(CATEGORICAL) + [False] * len(NUMERIC)
    return {
        "Logistic regression": Pipeline([("prep", ohe), ("clf", LogisticRegression(
            C=0.5, max_iter=2000))]),
        "Random forest": Pipeline([("prep", ohe), ("clf", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=10, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED))]),
        "Gradient boosting": Pipeline([("prep", ordinal), ("clf", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_depth=4, min_samples_leaf=30,
            l2_regularization=1.0, categorical_features=cat_mask, class_weight="balanced",
            random_state=SEED))]),
    }


class RuleBaseline:
    """Score = historical breach rate of the ticket's priority x category cell (train data)."""

    def fit(self, X, y):
        d = X[["priority", "category"]].assign(y=y.values)
        self.prior_ = y.mean()
        g = d.groupby(["priority", "category"])["y"].agg(["sum", "count"])
        self.table_ = ((g["sum"] + 10 * self.prior_) / (g["count"] + 10)).to_dict()
        return self

    def predict_proba(self, X):
        p = np.array([self.table_.get((a, b), self.prior_) for a, b in zip(X["priority"], X["category"])])
        return np.c_[1 - p, p]


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 181)
    f1s = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def scores(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"roc_auc": roc_auc_score(y, p) if len(set(p)) > 1 else 0.5,
            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "threshold": thr, "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def bootstrap_auc_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def run(verbose: bool = True) -> dict:
    df, X = load_modelling_frame()
    X_tr, y_tr, X_te, y_te, tr_mask = time_split(df, X)
    created_tr = df.loc[tr_mask, "created_at"]
    inner = created_tr < VAL_START
    X_in, y_in, X_val, y_val = X_tr[inner], y_tr[inner], X_tr[~inner], y_tr[~inner]

    # 1. cross-validated model selection on train only
    tscv = TimeSeriesSplit(n_splits=5)
    cv = {}
    for name, m in make_models().items():
        s = cross_val_score(m, X_tr, y_tr, cv=tscv, scoring="roc_auc", n_jobs=1)
        cv[name] = {"cv_auc_mean": float(s.mean()), "cv_auc_std": float(s.std()), "folds": s.round(4).tolist()}
        if verbose:
            print(f"CV  {name:<20} AUC {s.mean():.3f} +/- {s.std():.3f}")
    best_name = max(cv, key=lambda k: cv[k]["cv_auc_mean"])

    # 2. thresholds from the validation window (fit on data before it)
    results, test_probs = {}, {}
    contenders = {"Prior (always base rate)": DummyClassifier(strategy="prior"),
                  "Rule: priority x category": RuleBaseline(), **make_models()}
    for name, m in contenders.items():
        m.fit(X_in, y_in)
        thr = best_threshold(y_val, m.predict_proba(X_val)[:, 1]) if "Prior" not in name else 0.0
        final = (DummyClassifier(strategy="prior") if "Prior" in name else
                 RuleBaseline() if "Rule" in name else make_models()[name])
        final.fit(X_tr, y_tr)
        p = final.predict_proba(X_te)[:, 1]
        results[name] = scores(y_te, p, thr)   # Prior with thr 0 == "always predict breach"
        test_probs[name] = p
        if name == best_name:
            best_model = final

    res_best, res_rule, res_prior = results[best_name], results["Rule: priority x category"], results["Prior (always base rate)"]
    lo, hi = bootstrap_auc_ci(y_te, test_probs[best_name])
    checks = {
        f"ROC-AUC >= {ACCEPTANCE['roc_auc_min']}": res_best["roc_auc"] >= ACCEPTANCE["roc_auc_min"],
        f"AUC lift over rule baseline >= {ACCEPTANCE['auc_lift_over_rule_min']}":
            res_best["roc_auc"] - res_rule["roc_auc"] >= ACCEPTANCE["auc_lift_over_rule_min"],
        f"F1 >= {ACCEPTANCE['f1_min']}": res_best["f1"] >= ACCEPTANCE["f1_min"],
        "F1 beats always-predict-breach": res_best["f1"] > res_prior["f1"],
        "Brier beats base-rate prior": res_best["brier"] < res_prior["brier"],
    }
    summary = {
        "selected_model": best_name, "cv": cv, "test": results,
        "test_auc_95ci": [lo, hi], "acceptance": checks, "accepted": all(checks.values()),
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "train_breach_rate": float(y_tr.mean()), "test_breach_rate": float(y_te.mean()),
        "train_window": [str(df.loc[tr_mask, 'created_at'].min().date()), str((TEST_START - pd.Timedelta(days=1)).date())],
        "test_window": [str(TEST_START.date()), str(df.loc[~tr_mask, 'created_at'].max().date())],
    }

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": best_model, "threshold": res_best["threshold"], "name": best_name,
                 "features": CATEGORICAL + NUMERIC, "version": "breach-baseline-1.0"},
                MODEL_DIR / "breach_model.joblib")
    (REPORT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))

    # predictions in the shape of the blueprint's analytics_modelprediction table
    te = df.loc[~tr_mask, ["ticket_key", "created_at", "priority", TARGET]].copy()
    te["predicted_probability"] = test_probs[best_name].round(4)
    te["predicted_breach"] = (te["predicted_probability"] >= res_best["threshold"]).astype(int)
    te["model_version"] = "breach-baseline-1.0"
    te["evaluation_context"] = "holdout 2025-07-01+"
    te.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    if verbose:
        tbl = pd.DataFrame(results).T[["roc_auc", "pr_auc", "brier", "f1", "precision", "recall", "threshold"]]
        print("\nTEST WINDOW\n" + tbl.round(3).to_string())
        print(f"\nSelected: {best_name}; AUC 95% CI {lo:.3f}-{hi:.3f}")
        for k, v in checks.items():
            print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    summary["_objects"] = {"df": df, "X": X, "tr_mask": tr_mask, "probs": test_probs,
                           "model": best_model, "y_te": y_te, "X_te": X_te}
    return summary


if __name__ == "__main__":
    run()
