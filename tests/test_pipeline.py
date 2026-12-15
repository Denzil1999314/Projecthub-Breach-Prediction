"""Run with:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import FEATURES, LEAKAGE_COLS, build_features  # noqa: E402
from prepare import normalise_key, prepare  # noqa: E402


@pytest.fixture(scope="module")
def clean():
    raw = pd.read_csv(ROOT / "data/raw/projecthub_tracker_export_raw.csv", dtype=str,
                      keep_default_na=False, na_values=[""])
    return prepare(raw)[0]


def test_ticket_key_normalisation():
    assert normalise_key("acs-12") == "ACS-000012"
    assert normalise_key(" DAT-000301 ") == "DAT-000301"
    assert normalise_key("garbage") is None


def test_clean_table_integrity(clean):
    assert clean["ticket_key"].is_unique
    assert set(clean["priority"]) <= {"Critical", "High", "Medium", "Low"}
    r = clean.dropna(subset=["resolved_at"])
    assert (r["resolved_at"] >= r["created_at"]).all()


def test_target_definition(clean):
    r = clean.dropna(subset=["resolution_hours"])
    expected = (r["resolution_hours"] > r["target_hours"]).astype(float)
    assert (r["breached"] == expected).all()
    assert clean.loc[clean["status"] == "Cancelled", "breached"].isna().all()


def test_no_leakage_columns_in_features(clean):
    X = build_features(clean)
    assert list(X.columns) == FEATURES
    assert not set(X.columns) & set(LEAKAGE_COLS)


def test_open_load_is_point_in_time():
    t = pd.Timestamp("2025-01-01")
    df = pd.DataFrame({
        "ticket_key": ["A-1", "A-2", "A-3"], "project_key": "A", "title": "x", "description": "a b",
        "type": "Bug", "status": "Closed", "priority": "High", "category": "Access", "source": "Manual",
        "reporter_team": "HR", "assignee": "Pat", "external_ref": "", "target_hours": 72,
        "created_at": [t, t + pd.Timedelta(hours=1), t + pd.Timedelta(hours=10)],
        "resolved_at": [t + pd.Timedelta(hours=5), t + pd.Timedelta(hours=20), t + pd.Timedelta(hours=30)],
        "last_updated": pd.NaT, "due_date": pd.NaT, "breached": [0.0, 0.0, 0.0]})
    X = build_features(df)
    # A-1: nothing open. A-2: A-1 still open. A-3: A-1 closed at +5h, A-2 open -> 1
    assert X["assignee_open_load"].tolist() == [0, 1, 1]


def test_prior_breach_rate_ignores_future_outcomes():
    t = pd.Timestamp("2025-01-01")
    base = dict(project_key="A", title="x", description="a", type="Bug", status="Closed",
                priority="High", category="Access", source="Manual", reporter_team="HR",
                assignee="Pat", external_ref="", target_hours=72, last_updated=pd.NaT, due_date=pd.NaT)
    df = pd.DataFrame([
        {**base, "ticket_key": "A-1", "created_at": t, "resolved_at": t + pd.Timedelta(days=10), "breached": 1.0},
        {**base, "ticket_key": "A-2", "created_at": t + pd.Timedelta(days=1), "resolved_at": t + pd.Timedelta(days=2), "breached": 0.0},
    ])
    X = build_features(df)
    # A-1 resolves after A-2 is created, so its breach must not influence A-2's feature
    assert np.isclose(X.loc[1, "assignee_prior_breach_rate"], 0.27)
