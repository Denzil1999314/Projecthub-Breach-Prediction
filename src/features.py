"""
Feature engineering - only information available at the moment a ticket is created.

The model answers: "At creation, how likely is this ticket to miss its resolution
target?" Anything recorded after creation (resolved date, final status, comment
count, reopen flag, last-updated time) would leak the answer and is excluded.
Historical aggregates (open workload, past breach rate) are computed strictly
from events that had already happened before each ticket's created_at.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "breached"

# Post-creation fields. Never allowed into the feature matrix (tested in tests/).
LEAKAGE_COLS = ["resolved_at", "resolution_hours", "status", "comment_count", "reopened",
                "last_updated", "breached", "outcome_known"]

CATEGORICAL = ["project_key", "type", "priority", "category", "source", "reporter_team"]
NUMERIC = ["is_unassigned", "has_external_ref", "has_due_date", "due_days",
           "log_desc_words", "title_words", "created_hour", "is_late_week",
           "is_december", "assignee_open_load", "project_open_backlog",
           "assignee_prior_breach_rate", "target_hours"]
FEATURES = CATEGORICAL + NUMERIC


def _open_at_creation(df: pd.DataFrame, group: str) -> pd.Series:
    """Tickets in the same group that were created before t and not yet closed at t."""
    close = df["resolved_at"].copy()
    cancelled = df["status"] == "Cancelled"
    close[cancelled] = df.loc[cancelled, "last_updated"]   # best known closing time
    close = close.fillna(pd.Timestamp.max)                 # still open at export
    out = pd.Series(0, index=df.index, dtype=float)
    for _, g in df[df[group].notna()].groupby(group):
        c = np.sort(g["created_at"].values)
        e = np.sort(close.loc[g.index].values)
        t = g["created_at"].values
        out.loc[g.index] = np.searchsorted(c, t, "left") - np.searchsorted(e, t, "right")
    return out


def _prior_breach_rate(df: pd.DataFrame, m: float = 15.0) -> pd.Series:
    """Assignee's breach rate on tickets *resolved before* this ticket was created,
    shrunk towards the organisation-wide rate known at that time (m pseudo-counts)."""
    known = df[df["resolved_at"].notna() & df["breached"].notna()]
    ev = known.sort_values("resolved_at")
    t_all = ev["resolved_at"].values
    cum_b = np.cumsum(ev["breached"].values)
    idx = np.searchsorted(t_all, df["created_at"].values, "left")
    glob = np.where(idx > 0, cum_b[np.maximum(idx - 1, 0)] / np.maximum(idx, 1), np.nan)
    glob = np.where(idx >= 50, glob, 0.27)  # cold start: assumed prior until 50 outcomes
    rate = pd.Series(glob, index=df.index, dtype=float)
    for a, g in ev.groupby("assignee"):
        ta = g["resolved_at"].values
        cb = np.cumsum(g["breached"].values)
        rows = df.index[df["assignee"] == a]
        k = np.searchsorted(ta, df.loc[rows, "created_at"].values, "left")
        b = np.where(k > 0, cb[np.maximum(k - 1, 0)], 0)
        rate.loc[rows] = (b + m * rate.loc[rows].values) / (k + m)
    return rate


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["created_at", "resolved_at", "last_updated", "due_date"]:
        df[c] = pd.to_datetime(df[c])
    f = pd.DataFrame(index=df.index)
    for c in CATEGORICAL:
        f[c] = df[c].fillna("Unknown").astype(str)
    f["is_unassigned"] = df["assignee"].isna().astype(int)
    f["has_external_ref"] = df["external_ref"].fillna("").ne("").astype(int)
    f["has_due_date"] = df["due_date"].notna().astype(int)
    f["due_days"] = ((df["due_date"] - df["created_at"]).dt.total_seconds() / 86400).fillna(-1)
    words = df["description"].fillna("").str.split().str.len()
    f["log_desc_words"] = np.log1p(words)
    f["title_words"] = df["title"].fillna("").str.split().str.len()
    f["created_hour"] = df["created_at"].dt.hour
    dow = df["created_at"].dt.dayofweek
    f["is_late_week"] = (((dow == 4) & (f["created_hour"] >= 14)) | (dow >= 5)).astype(int)
    f["is_december"] = (df["created_at"].dt.month == 12).astype(int)
    f["assignee_open_load"] = _open_at_creation(df, "assignee").where(df["assignee"].notna(), 0)
    f["project_open_backlog"] = _open_at_creation(df, "project_key")
    f["assignee_prior_breach_rate"] = _prior_breach_rate(df)
    f["target_hours"] = df["target_hours"]
    assert not set(f.columns) & set(LEAKAGE_COLS), "leakage column in features"
    return f[FEATURES]
