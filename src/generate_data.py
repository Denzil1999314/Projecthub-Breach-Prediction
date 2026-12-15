"""
Generate the synthetic raw tracker export used by this project.

Why synthetic: the ProjectHub AI blueprint (sections 4.1, 16.2 and 19.1) forbids
using real client/company data before formal approval, and asks for sample data
that is "synthetic and repeatable through fixtures/seed scripts". This script is
that seed script: same seed -> byte-identical CSV.

The output deliberately imitates what a real multi-team export looks like:
inconsistent labels, two date formats, duplicates, blanks and a few impossible
records - the "poor spreadsheet data quality" risk listed in blueprint section 17.

Usage:  python src/generate_data.py  [--n 6500] [--seed 42]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "projecthub_tracker_export_raw.csv"

EXPORT_DATE = pd.Timestamp("2026-01-15 09:00")
START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")

# Blueprint 6.1 / 9.4 enumerations
TYPES = ["Issue", "Bug", "Request", "Query", "Task", "Action", "Change", "Incident"]
TYPE_P = [0.16, 0.16, 0.20, 0.14, 0.12, 0.07, 0.07, 0.08]
PRIORITIES = ["Critical", "High", "Medium", "Low"]
PRIORITY_P = [0.06, 0.22, 0.47, 0.25]
TARGET_HOURS = {"Critical": 24, "High": 72, "Medium": 120, "Low": 240}
SOURCES = ["Manual", "Email", "Import", "API"]
SOURCE_P = [0.45, 0.30, 0.15, 0.10]
CATEGORIES = ["Access", "Integration", "Data Quality", "Reporting",
              "Performance", "Configuration", "Training"]

PROJECTS = {  # key: (name, volume share, latent difficulty, date format of its tracker)
    "ACS": ("Client Support", 0.32, -0.05, "iso"),
    "FIN": ("Finance Automation", 0.20, 0.05, "iso"),
    "HRP": ("HR Portal", 0.15, -0.15, "iso"),
    "DAT": ("Data Platform", 0.18, 0.20, "dmy"),   # UK-format tracker
    "OPS": ("Ops Tooling", 0.15, 0.00, "iso"),
}
CAT_P = {
    "ACS": [0.22, 0.12, 0.10, 0.12, 0.10, 0.20, 0.14],
    "FIN": [0.10, 0.25, 0.20, 0.20, 0.08, 0.12, 0.05],
    "HRP": [0.30, 0.10, 0.10, 0.10, 0.05, 0.20, 0.15],
    "DAT": [0.08, 0.28, 0.28, 0.12, 0.14, 0.08, 0.02],
    "OPS": [0.12, 0.20, 0.08, 0.10, 0.25, 0.20, 0.05],
}
ASSIGNEES = [f"{f} {l}" for f, l in [
    ("Aarav", "Mehta"), ("Priya", "Nair"), ("Rohan", "Iyer"), ("Sneha", "Kulkarni"),
    ("Vikram", "Rao"), ("Ananya", "Das"), ("Karan", "Shah"), ("Meera", "Pillai"),
    ("Arjun", "Menon"), ("Divya", "Reddy"), ("Nikhil", "Joshi"), ("Pooja", "Bhat"),
    ("Sahil", "Gupta"), ("Isha", "Verma"), ("Rahul", "Sinha"), ("Tara", "Kapoor"),
    ("Dev", "Malhotra"), ("Neha", "Chopra")]]
REPORTER_TEAMS = ["Client Services", "Finance", "HR", "Engineering", "Operations", "Sales"]

TYPE_EFF = {"Issue": 0.05, "Bug": 0.25, "Request": -0.10, "Query": -0.35, "Task": 0.0,
            "Action": -0.15, "Change": 0.30, "Incident": 0.20}
PRI_EFF = {"Critical": 0.40, "High": 0.15, "Medium": 0.0, "Low": -0.25}
CAT_EFF = {"Access": -0.30, "Integration": 0.35, "Data Quality": 0.15, "Reporting": 0.0,
           "Performance": 0.25, "Configuration": -0.05, "Training": -0.25}
SRC_EFF = {"Manual": 0.0, "Email": 0.12, "Import": 0.05, "API": -0.05}

SUBJECTS = {
    "Access": ["User cannot log in to {sys}", "Grant {sys} access for new joiner",
               "Password reset loop on {sys}", "Role missing after transfer in {sys}"],
    "Integration": ["{sys} sync to ERP failing", "Webhook from {sys} not received",
                    "API timeout between {sys} and CRM", "Duplicate records pushed by {sys}"],
    "Data Quality": ["Mismatched totals in {sys} extract", "Null values in {sys} feed",
                     "Wrong currency on {sys} records", "Stale data in {sys} table"],
    "Reporting": ["Monthly {sys} report missing rows", "Dashboard filter broken in {sys}",
                  "Need new column in {sys} report", "Export from {sys} wrong format"],
    "Performance": ["{sys} page load very slow", "Batch job in {sys} overrunning",
                    "{sys} search timing out", "High CPU on {sys} worker"],
    "Configuration": ["Update workflow rule in {sys}", "Change approval limit in {sys}",
                      "Add picklist value to {sys}", "Email template change in {sys}"],
    "Training": ["How to raise a request in {sys}", "Walkthrough needed for {sys}",
                 "Clarify {sys} approval steps", "Guide for {sys} bulk upload"],
}
SYSTEMS = ["SAP", "Salesforce", "Workday", "the portal", "Power BI", "ServiceDesk",
           "the billing engine", "Snowflake", "SharePoint"]
FILLER = ("The user reported the behaviour after the latest change . Steps were "
          "reproduced in test and screenshots are attached . Client is asking for an "
          "update and the impact is on the month end process . Logs show repeated "
          "errors around the same time window and a workaround is not available yet . "
          "Please check with the vendor if this is a known defect and advise next steps .").split()


def _created_times(rng, n):
    """Volume grows ~40% over two years; mostly business hours, some weekends."""
    days = (END - START).days + 1
    w = np.linspace(1.0, 1.4, days)
    dow = pd.date_range(START, END).dayofweek.values
    w = w * np.where(dow >= 5, 0.18, 1.0)
    day_idx = rng.choice(days, size=n, p=w / w.sum())
    hour = np.clip(rng.normal(13, 3.0, n), 0, 23.98)
    t = START + pd.to_timedelta(day_idx, "D") + pd.to_timedelta(hour, "h")
    return pd.Series(t).sort_values().reset_index(drop=True)


def simulate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    created = _created_times(rng, n)
    proj_keys = list(PROJECTS)
    proj = rng.choice(proj_keys, n, p=[PROJECTS[k][1] for k in proj_keys])
    ttype = rng.choice(TYPES, n, p=TYPE_P)
    pri = rng.choice(PRIORITIES, n, p=PRIORITY_P)
    # incidents/bugs skew to higher priority
    bump = np.isin(ttype, ["Incident", "Bug"]) & (rng.random(n) < 0.25)
    pri = np.where(bump & (pri == "Medium"), "High", pri)
    pri = np.where(bump & (pri == "Low"), "Medium", pri)
    cat = np.array([rng.choice(CATEGORIES, p=CAT_P[p]) for p in proj])
    src = rng.choice(SOURCES, n, p=SOURCE_P)
    team = rng.choice(REPORTER_TEAMS, n)
    ext_ref = rng.random(n) < np.where(proj == "ACS", 0.55, 0.15)
    has_due = rng.random(n) < 0.35
    desc_words = np.clip(rng.lognormal(3.4, 0.6, n).astype(int), 3, 400)

    # each project has a pool of assignees; each assignee a latent speed
    pools = {k: rng.choice(ASSIGNEES, 6, replace=False) for k in proj_keys}
    skill = dict(zip(ASSIGNEES, rng.normal(0, 0.22, len(ASSIGNEES))))
    p_unassigned = np.where(src == "Email", 0.25, 0.10)
    unassigned = rng.random(n) < p_unassigned

    mu = -0.80  # calibrates overall breach rate to roughly 30%
    resolved = np.empty(n, dtype="datetime64[ns]")
    assignee = np.empty(n, dtype=object)
    open_by_person: dict[str, list] = {a: [] for a in ASSIGNEES}
    ct = created.values
    for i in range(n):
        t = ct[i]
        person = rng.choice(pools[proj[i]])
        # live open load for this person at creation time
        lst = [r for r in open_by_person[person] if r > t]
        open_by_person[person] = lst
        load = len(lst)
        ts = pd.Timestamp(t)
        late_week = (ts.dayofweek == 4 and ts.hour >= 14) or ts.dayofweek >= 5
        eff = (mu + PRI_EFF[pri[i]] + TYPE_EFF[ttype[i]] + CAT_EFF[cat[i]]
               + SRC_EFF[src[i]] + PROJECTS[proj[i]][2] + skill[person]
               + 0.45 * unassigned[i] + 0.055 * max(load - 4, 0)
               + 0.30 * late_week + 0.20 * ext_ref[i] - 0.10 * has_due[i]
               + 0.10 * (np.log(desc_words[i]) - 3.4)
               + 0.20 * (ts.month == 12))
        hrs = TARGET_HOURS[pri[i]] * np.exp(eff + rng.normal(0, 0.62))
        hrs = max(hrs, 0.25)
        r = t + np.timedelta64(int(hrs * 3600), "s")
        resolved[i] = r
        open_by_person[person].append(r)
        assignee[i] = None if unassigned[i] else person

    df = pd.DataFrame({
        "project_key": proj, "created_at": created, "type": ttype, "priority": pri,
        "category": cat, "source": src, "reporter_team": team, "assignee": assignee,
        "external_ref": ext_ref, "has_due": has_due, "desc_words": desc_words,
        "resolved_at": pd.to_datetime(resolved),
    })
    # unassigned tickets get picked up later by someone in the pool (for history only)
    df["seq"] = df.groupby("project_key").cumcount() + 1
    df["ticket_key"] = df["project_key"] + "-" + df["seq"].astype(str).str.zfill(6)

    # status at export time
    status = np.where(df["resolved_at"] <= EXPORT_DATE,
                      rng.choice(["Closed", "Resolved"], n, p=[0.7, 0.3]), "")
    still_open = df["resolved_at"] > EXPORT_DATE
    status = np.where(still_open, rng.choice(["Open", "In Progress", "Waiting for Customer",
                                              "Waiting for Vendor"], n), status)
    cancel = rng.random(n) < 0.03
    status = np.where(cancel, "Cancelled", status)
    df["status"] = status
    df.loc[still_open | cancel, "resolved_at"] = pd.NaT

    # post-creation fields (useful for EDA, but LEAKAGE for the model)
    dur_h = (df["resolved_at"] - df["created_at"]).dt.total_seconds() / 3600
    df["comment_count"] = rng.poisson(0.5 + np.nan_to_num(dur_h, nan=48.0) / 30)  # grows while ticket is open
    df["reopened"] = (rng.random(n) < 0.04 + 0.04 * (dur_h > 120).fillna(False)).astype(int)
    open_last = pd.Series(EXPORT_DATE - pd.to_timedelta(rng.integers(0, 240, n), "h"), index=df.index)
    cancel_last = df["created_at"] + pd.to_timedelta(rng.integers(2, 120, n), "h")  # cancelled soon after
    last = df["resolved_at"].fillna(open_last.where(still_open & ~cancel, cancel_last))
    df["last_updated"] = np.maximum(last, df["created_at"])

    # due date
    due = df["created_at"] + pd.to_timedelta(rng.integers(2, 21, n), "D")
    df["due_date"] = due.dt.normalize().where(df["has_due"])

    # text
    sys_ = rng.choice(SYSTEMS, n)
    df["title"] = [rng.choice(SUBJECTS[c]).format(sys=s) for c, s in zip(cat, sys_)]
    df["description"] = [" ".join((FILLER * (w // len(FILLER) + 1))[:w]).replace(" .", ".") for w in desc_words]
    df["reporter"] = [f"{t.split()[0].lower()}.user{rng.integers(1, 40):02d}@ontrac.example"
                      for t in team]
    df["external_reference"] = np.where(ext_ref, [f"CASE-{x}" for x in rng.integers(10000, 99999, n)], "")
    return df


def make_messy(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Inject the data-quality problems a real combined tracker export has."""
    rng = np.random.default_rng(seed + 1)
    n = len(df)
    out = pd.DataFrame()

    key = df["ticket_key"].copy()
    m = rng.random(n) < 0.08  # legacy short keys, lower case
    key[m] = (df.loc[m, "project_key"].str.lower() + "-" + df.loc[m, "seq"].astype(str))
    out["Ticket Key"] = key
    out["Title"] = df["title"].where(rng.random(n) > 0.01, "")
    out["Description"] = df["description"].where(rng.random(n) > 0.02, np.nan)
    out["Project"] = df["project_key"]

    def variants(series, table, p):
        s = series.astype(object).copy()
        mask = rng.random(n) < p
        s[mask] = [rng.choice(table.get(v, [v])) for v in s[mask]]
        return s

    out["Type"] = variants(df["type"], {"Bug": ["bug", "Defect"], "Incident": ["INC", "incident"],
                                        "Request": ["Service Request", "request"],
                                        "Query": ["Question", "query"]}, 0.15)
    out.loc[rng.random(n) < 0.02, "Type"] = np.nan
    out["Status"] = variants(df["status"], {"Closed": ["closed", "Done", "CLOSED"],
                                            "Resolved": ["resolved", "Fixed"],
                                            "In Progress": ["WIP", "in-progress"],
                                            "Cancelled": ["Canceled", "Won't Do"]}, 0.20)
    out["Priority"] = variants(df["priority"], {"Critical": ["P1", "crit", "CRITICAL "],
                                                "High": ["P2", "high", " High"],
                                                "Medium": ["P3", "Med", "medium"],
                                                "Low": ["P4", "low"]}, 0.25)
    cat = df["category"].astype(object).copy()
    cat[rng.random(n) < 0.04] = np.nan
    out["Category"] = cat.where(rng.random(n) > 0.06, cat.str.upper())
    out["Source"] = df["source"].where(rng.random(n) > 0.05, df["source"].str.lower())
    out["Reporter"] = df["reporter"]
    out["Reporter Team"] = df["reporter_team"]
    out["Assignee"] = df["assignee"].fillna("")

    fmt = df["project_key"].map(lambda k: PROJECTS[k][3])

    def fmt_dates(s):
        iso = s.dt.strftime("%Y-%m-%d %H:%M:%S")
        dmy = s.dt.strftime("%d/%m/%Y %H:%M")
        r = iso.where(fmt == "iso", dmy)
        return r.where(s.notna(), "")

    out["Created"] = fmt_dates(df["created_at"])
    out["Due Date"] = fmt_dates(df["due_date"]).str.slice(0, 10).where(df["due_date"].notna(), "")
    res = df["resolved_at"].copy()
    bad = (rng.random(n) < 0.006) & res.notna()          # impossible: resolved before created
    res[bad] = df.loc[bad, "created_at"] - pd.to_timedelta(rng.integers(1, 72, bad.sum()), "h")
    out["Resolved"] = fmt_dates(res)
    out["Last Updated"] = fmt_dates(df["last_updated"])
    out["External Ref"] = df["external_reference"]
    out["Comments"] = df["comment_count"]
    out["Reopened"] = df["reopened"].map({0: "No", 1: "Yes"})

    # duplicates: exact re-exports and whitespace variants
    dup_idx = rng.choice(n, int(n * 0.015), replace=False)
    dups = out.iloc[dup_idx].copy()
    half = len(dups) // 2
    dups.iloc[:half, dups.columns.get_loc("Title")] = dups.iloc[:half]["Title"] + "  "
    out = pd.concat([out, dups]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    clean = simulate(a.n, a.seed)
    raw = make_messy(clean, a.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(raw):,} rows x {raw.shape[1]} cols")


if __name__ == "__main__":
    main()
