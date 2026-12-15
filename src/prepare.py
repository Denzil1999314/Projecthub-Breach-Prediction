"""
Data preparation: raw tracker export -> clean, validated ticket table.

Every rule is logged with the number of rows it touched, so the cleaning is
traceable (blueprint 3.2: "Import must be reversible and traceable, with
preview, validation and error reporting").

Usage:  python src/prepare.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "projecthub_tracker_export_raw.csv"
CLEAN = ROOT / "data" / "processed" / "tickets_clean.csv"
DQ_REPORT = ROOT / "data" / "processed" / "data_quality_log.csv"
REJECTS = ROOT / "data" / "processed" / "rejected_rows.csv"

EXPORT_DATE = pd.Timestamp("2026-01-15 09:00")

# Resolution targets by priority (hours). Blueprint 13 says production SLA numbers
# must be agreed with the sponsor; these are the working assumption for this study.
TARGET_HOURS = {"Critical": 24, "High": 72, "Medium": 120, "Low": 240}

TYPE_MAP = {"bug": "Bug", "defect": "Bug", "inc": "Incident", "incident": "Incident",
            "service request": "Request", "request": "Request", "question": "Query",
            "query": "Query", "issue": "Issue", "task": "Task", "action": "Action",
            "change": "Change"}
STATUS_MAP = {"closed": "Closed", "done": "Closed", "resolved": "Resolved", "fixed": "Resolved",
              "wip": "In Progress", "in-progress": "In Progress", "in progress": "In Progress",
              "open": "Open", "new": "New", "waiting for customer": "Waiting for Customer",
              "waiting for vendor": "Waiting for Vendor", "cancelled": "Cancelled",
              "canceled": "Cancelled", "won't do": "Cancelled"}
PRIORITY_MAP = {"p1": "Critical", "crit": "Critical", "critical": "Critical",
                "p2": "High", "high": "High", "p3": "Medium", "med": "Medium",
                "medium": "Medium", "p4": "Low", "low": "Low"}
CATEGORIES = {"access", "integration", "data quality", "reporting", "performance",
              "configuration", "training"}
SOURCES = {"manual", "email", "import", "api"}
DMY_PROJECTS = {"DAT"}  # this team's tracker uses DD/MM/YYYY
RESOLVED_STATES = {"Resolved", "Closed"}


class Log:
    def __init__(self):
        self.rows = []

    def add(self, step, rule, affected, action):
        self.rows.append({"step": step, "rule": rule, "rows_affected": int(affected),
                          "action": action})

    def frame(self):
        return pd.DataFrame(self.rows)


def _map(series, mapping, log, step, name):
    key = series.astype("string").str.strip().str.lower()
    mapped = key.map(mapping)
    changed = (mapped.notna() & (mapped != series.astype("string"))).sum()
    unknown = (key.notna() & mapped.isna()).sum()
    log.add(step, f"Standardise {name} labels to blueprint enum", changed, "relabelled")
    if unknown:
        log.add(step, f"Unrecognised {name} label", unknown, "set to 'Unknown'")
    return mapped.fillna("Unknown").astype(str)


def normalise_key(k: str) -> str | None:
    m = re.fullmatch(r"\s*([A-Za-z]{2,5})-0*(\d+)\s*", str(k))
    return f"{m.group(1).upper()}-{int(m.group(2)):06d}" if m else None


def parse_dates(s: pd.Series, dmy: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().replace("", pd.NA)
    iso = pd.to_datetime(s.where(~dmy), format="%Y-%m-%d %H:%M:%S", errors="coerce")
    uk = pd.to_datetime(s.where(dmy), format="%d/%m/%Y %H:%M", errors="coerce")
    return iso.fillna(uk)


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    log = Log()
    df = raw.copy()
    log.add(0, "Rows read from raw export", len(df), "-")

    # 1. whitespace
    obj = df.select_dtypes(include=["object", "string"]).columns
    before = df[obj].copy()
    df[obj] = df[obj].apply(lambda c: c.str.strip())
    log.add(1, "Trim leading/trailing whitespace", (before.fillna("") != df[obj].fillna("")).any(axis=1).sum(),
            "trimmed")

    # 2. ticket keys
    norm = df["Ticket Key"].map(normalise_key)
    log.add(2, "Normalise ticket key to PROJECT-000000", (norm != df["Ticket Key"]).sum(), "reformatted")
    df["Ticket Key"] = norm

    # 3. duplicates
    exact = df.duplicated()
    log.add(3, "Exact duplicate rows (re-exported)", exact.sum(), "removed")
    df = df[~exact]
    keydup = df.duplicated("Ticket Key", keep=False)
    if keydup.any():
        log.add(3, "Conflicting rows sharing a ticket key", keydup.sum(), "kept latest Last Updated")
        df = df.sort_values("Last Updated").drop_duplicates("Ticket Key", keep="last")

    # 4. dates (per-project format)
    dmy = df["Project"].isin(DMY_PROJECTS)
    log.add(4, "Parse DD/MM/YYYY dates for DAT tracker", dmy.sum(), "parsed")
    for raw_col, col in [("Created", "created_at"), ("Resolved", "resolved_at"),
                         ("Last Updated", "last_updated")]:
        df[col] = parse_dates(df[raw_col], dmy)
    df["due_date"] = pd.to_datetime(df["Due Date"].replace("", pd.NA), format="%Y-%m-%d",
                                    errors="coerce")
    bad_due = df["Due Date"].notna() & (df["Due Date"] != "") & df["due_date"].isna()
    if bad_due.any():
        df["due_date"] = df["due_date"].fillna(pd.to_datetime(df["Due Date"], format="%d/%m/%Y",
                                                              errors="coerce"))

    # 5. enums
    df["type"] = _map(df["Type"], TYPE_MAP, log, 5, "type")
    df["status"] = _map(df["Status"], STATUS_MAP, log, 5, "status")
    df["priority"] = _map(df["Priority"], PRIORITY_MAP, log, 5, "priority")
    cat = df["Category"].str.lower()
    log.add(5, "Standardise category casing", (df["Category"].notna() & (cat.str.title() != df["Category"])).sum(),
            "relabelled")
    df["category"] = cat.where(cat.isin(CATEGORIES)).str.title().fillna("Unknown")
    log.add(5, "Missing category", df["Category"].isna().sum(), "set to 'Unknown'")
    src = df["Source"].str.lower()
    df["source"] = src.where(src.isin(SOURCES)).map(lambda s: "API" if s == "api" else s.title() if isinstance(s, str) else s).fillna("Unknown")
    log.add(5, "Missing type", (df["type"] == "Unknown").sum(), "set to 'Unknown'")

    # 6. validation -> rejects
    reasons = pd.Series("", index=df.index)
    reasons[df["Ticket Key"].isna()] += "invalid ticket key; "
    reasons[df["created_at"].isna()] += "missing/unparseable created date; "
    reasons[df["priority"] == "Unknown"] += "unknown priority; "
    neg = df["resolved_at"].notna() & (df["resolved_at"] < df["created_at"])
    reasons[neg] += "resolved before created; "
    res_missing = df["status"].isin(RESOLVED_STATES) & df["resolved_at"].isna()
    reasons[res_missing] += "resolved status without resolved date; "
    rejected = df[reasons != ""].assign(reject_reason=reasons[reasons != ""].str.rstrip("; "))
    for r, cnt in rejected["reject_reason"].value_counts().items():
        log.add(6, f"Invalid record: {r}", cnt, "rejected to rejected_rows.csv")
    df = df[reasons == ""]

    # 7. tidy fields
    df["assignee"] = df["Assignee"].replace("", np.nan)
    log.add(7, "Blank assignee (genuinely unassigned at export)", df["assignee"].isna().sum(),
            "kept; flagged is_unassigned")
    df["title"] = df["Title"].fillna("")
    log.add(7, "Blank title", (df["title"] == "").sum(), "kept (title not required for model)")
    df["description"] = df["Description"].fillna("")
    log.add(7, "Missing description", (df["description"] == "").sum(), "kept as empty text")
    df["external_ref"] = df["External Ref"].fillna("")
    df["comment_count"] = pd.to_numeric(df["Comments"], errors="coerce").fillna(0).astype(int)
    df["reopened"] = (df["Reopened"].str.lower() == "yes").astype(int)

    out = df.rename(columns={"Ticket Key": "ticket_key", "Project": "project_key",
                             "Reporter": "reporter", "Reporter Team": "reporter_team"})
    out = out[["ticket_key", "project_key", "title", "description", "type", "status", "priority",
               "category", "source", "reporter", "reporter_team", "assignee", "external_ref",
               "created_at", "due_date", "resolved_at", "last_updated", "comment_count", "reopened"]]

    # 8. outcome: did the ticket breach its resolution target?
    out["target_hours"] = out["priority"].map(TARGET_HOURS)
    out["resolution_hours"] = (out["resolved_at"] - out["created_at"]).dt.total_seconds() / 3600
    age_h = (EXPORT_DATE - out["created_at"]).dt.total_seconds() / 3600
    resolved = out["resolved_at"].notna()
    open_ = ~resolved & (out["status"] != "Cancelled")
    out["breached"] = np.where(resolved, (out["resolution_hours"] > out["target_hours"]).astype(float),
                               np.where(open_ & (age_h > out["target_hours"]), 1.0, np.nan))
    out["outcome_known"] = out["breached"].notna()
    log.add(8, "Cancelled tickets (no resolution outcome)", (out["status"] == "Cancelled").sum(),
            "kept for workload counts; excluded from model")
    log.add(8, "Open tickets already past target at export", (open_ & (age_h > out["target_hours"])).sum(),
            "labelled breached=1 (outcome known)")
    log.add(8, "Open tickets still inside target (right-censored)", (open_ & (age_h <= out["target_hours"])).sum(),
            "outcome unknown; excluded from model")
    log.add(9, "Rows in clean table", len(out), "-")
    out = out.sort_values("created_at").reset_index(drop=True)
    return out, log.frame(), rejected


def main():
    raw = pd.read_csv(RAW, dtype=str, keep_default_na=False, na_values=[""])
    clean, dq, rej = prepare(raw)
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN, index=False)
    dq.to_csv(DQ_REPORT, index=False)
    rej.to_csv(REJECTS, index=False)
    print(dq.to_string(index=False))
    print(f"\nclean rows: {len(clean):,}; rejected: {len(rej):,}; "
          f"breach rate (known outcomes): {clean['breached'].mean():.1%}")


if __name__ == "__main__":
    main()
