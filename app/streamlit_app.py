"""
ProjectHub AI - Ticket Breach Predictor (Streamlit demo)

Part 1  Data & Training : dataset, cleaning log, interactive analysis, model training and evaluation
Part 2  Predict         : enter a new ticket -> breach risk, the reasons behind it, and what-if scenarios

Run locally:   streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import CATEGORICAL, NUMERIC, build_features  # noqa: E402
from prepare import TARGET_HOURS  # noqa: E402
import train as T  # noqa: E402

st.set_page_config(page_title="ProjectHub AI · Breach Predictor", page_icon="⏱️", layout="wide")

BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
STATUS = {"Low": "#0aac23", "Moderate": "#fbb315", "Elevated": "#f18a59", "High": "#dc3c3d"}
FIG = ROOT / "reports" / "figures"
PRI_ORDER = ["Critical", "High", "Medium", "Low"]


# ----------------------------------------------------------------------------- data & model
@st.cache_data
def load_data():
    raw = pd.read_csv(ROOT / "data/raw/projecthub_tracker_export_raw.csv", dtype=str,
                      keep_default_na=False, na_values=[""])
    clean = pd.read_csv(ROOT / "data/processed/tickets_clean.csv",
                        parse_dates=["created_at", "resolved_at", "last_updated", "due_date"])
    dq = pd.read_csv(ROOT / "data/processed/data_quality_log.csv")
    rej = pd.read_csv(ROOT / "data/processed/rejected_rows.csv")
    feats = build_features(clean)
    return raw, clean, dq, rej, feats


@st.cache_resource
def load_model():
    path = ROOT / "models/breach_model.joblib"
    try:
        bundle = joblib.load(path)
    except Exception:  # e.g. different scikit-learn version on the host -> retrain once
        T.run(verbose=False)
        bundle = joblib.load(path)
    metrics = json.loads((ROOT / "reports/metrics.json").read_text())
    return bundle, metrics


raw, clean, dq, rej, feats = load_data()
bundle, metrics = load_model()
model, THR = bundle["model"], bundle["threshold"]
known = clean["outcome_known"] & (clean["status"] != "Cancelled")
m = clean[known].join(feats[["assignee_open_load", "is_unassigned", "is_late_week"]])
BASE = m["breached"].mean()


def risk_band(p):
    if p < 0.15:
        return "Low"
    if p < THR:
        return "Moderate"
    if p < 0.5:
        return "Elevated"
    return "High"


def contributions(x: pd.DataFrame) -> pd.Series:
    """Per-feature push on the log-odds vs an average training ticket (logistic regression)."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    names = prep.get_feature_names_out()
    ref = np.asarray(prep.transform(feats[known & (clean["created_at"] < T.TEST_START)].reset_index(drop=True)).mean(axis=0)).ravel()
    z = np.asarray(prep.transform(x).todense() if hasattr(prep.transform(x), "todense") else prep.transform(x)).ravel()
    c = clf.coef_[0] * (z - ref)
    group = []
    for n in names:
        n = n.split("__", 1)[1]
        group.append(next((g for g in CATEGORICAL if n.startswith(g + "_")), n))
    return pd.Series(c, index=group).groupby(level=0).sum()


LABELS = {
    "project_key": "Project", "type": "Ticket type", "priority": "Priority", "category": "Category",
    "source": "Source channel", "reporter_team": "Reporter team", "is_unassigned": "Unassigned at creation",
    "has_external_ref": "Client case reference", "has_due_date": "Has due date", "due_days": "Days to due date",
    "log_desc_words": "Description length", "title_words": "Title length", "created_hour": "Hour created",
    "is_late_week": "Friday PM / weekend", "is_december": "December", "assignee_open_load": "Assignee's open tickets",
    "project_open_backlog": "Project backlog", "assignee_prior_breach_rate": "Assignee's past breach rate",
    "target_hours": "Target (from priority)",
}

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("⏱️ ProjectHub AI")
    st.caption("Ticket breach predictor · Phase 5 baseline model")
    page = st.radio("Part", ["1 · Data & Training", "2 · Predict a ticket"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Question:** when a ticket is created, will it miss its resolution target?")
    st.markdown("Targets: " + ", ".join(f"{k} {v}h" for k, v in TARGET_HOURS.items()))
    st.caption(f"Model: {bundle['name']} · v{bundle['version'].split('-')[-1]} · threshold {THR:.2f}")
    st.caption("Synthetic data (blueprint §19.1). Predictions are suggestions for a human to review.")

# ============================================================================= PART 1
if page.startswith("1"):
    st.title("Part 1 · Data & Training")
    t = metrics["test"][metrics["selected_model"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", f"{len(raw):,}")
    c2.metric("Clean tickets", f"{len(clean):,}", f"-{len(raw) - len(clean)} removed", delta_color="off")
    c3.metric("Breach rate", f"{BASE:.1%}")
    c4.metric("Test ROC-AUC", f"{t['roc_auc']:.3f}", f"+{t['roc_auc'] - metrics['test']['Rule: priority x category']['roc_auc']:.3f} vs rule")

    tab1, tab2, tab3, tab4 = st.tabs(["① Dataset", "② Data preparation", "③ Analysis", "④ Model training & results"])

    with tab1:
        st.subheader("Raw tracker export")
        st.markdown("Five project trackers exported into one file, in the ProjectHub ticket schema (blueprint §6.1). "
                    "It is synthetic, as the blueprint requires; problems were left in deliberately so the cleaning step does real work.")
        st.dataframe(raw.head(200), width="stretch", height=300)
        a, b = st.columns(2)
        with a:
            st.markdown("**Same concept, many spellings**")
            col = st.selectbox("Column", ["Priority", "Status", "Type"])
            vc = raw[col].fillna("(blank)").value_counts().rename_axis("raw value").reset_index(name="rows")
            st.dataframe(vc, width="stretch", hide_index=True, height=280)
        with b:
            st.markdown("**Missing values by column**")
            miss = raw.isna().mean().mul(100).round(1).rename("missing %").reset_index().rename(columns={"index": "column"})
            st.dataframe(miss[miss["missing %"] > 0], width="stretch", hide_index=True)
            st.markdown(f"- Exact duplicate rows: **{raw.duplicated().sum()}**\n"
                        f"- Non-standard ticket keys: **{(~raw['Ticket Key'].str.fullmatch(r'[A-Z]{3}-[0-9]{6}')).sum()}**\n"
                        f"- DAT tracker uses DD/MM/YYYY dates; the others use ISO")

    with tab2:
        st.subheader("Cleaning rules, applied in order and logged")
        st.dataframe(dq, width="stretch", hide_index=True, height=420)
        a, b = st.columns([1, 1])
        with a:
            st.markdown("**Rejected records** (kept with a reason, not deleted silently)")
            st.dataframe(rej[["Ticket Key", "Created", "Resolved", "reject_reason"]].head(50), width="stretch", hide_index=True, height=250)
        with b:
            st.markdown("**Target definition**")
            st.markdown("`breached = 1` if resolution time > priority target. Open tickets already past their target count as breached. "
                        "Cancelled tickets and open tickets still inside their target are excluded.")
            st.markdown("**Clean table sample**")
            st.dataframe(clean[["ticket_key", "type", "priority", "category", "created_at", "resolution_hours", "breached"]].head(50),
                         width="stretch", hide_index=True, height=180)

    with tab3:
        st.subheader("What makes a ticket run late?")
        dim_lbl = st.radio("Break down breach rate by", ["Priority", "Category", "Ticket type", "Project", "Source", "Reporter team"], horizontal=True)
        dim = {"Priority": "priority", "Category": "category", "Ticket type": "type", "Project": "project_key",
               "Source": "source", "Reporter team": "reporter_team"}[dim_lbl]
        g = m.groupby(dim)["breached"].agg(rate="mean", tickets="size").reset_index()
        bars = alt.Chart(g).mark_bar(color=BLUE, cornerRadiusEnd=4, height=22).encode(
            x=alt.X("rate:Q", title="Breach rate", axis=alt.Axis(format="%")),
            y=alt.Y(f"{dim}:N", sort="-x", title=None),
            tooltip=[alt.Tooltip(f"{dim}:N", title=dim_lbl), alt.Tooltip("rate:Q", format=".1%", title="Breach rate"),
                     alt.Tooltip("tickets:Q", format=",", title="Tickets")])
        rule = alt.Chart(pd.DataFrame({"x": [BASE]})).mark_rule(strokeDash=[4, 4], color="#666").encode(x="x:Q")
        txt = bars.mark_text(align="left", dx=4, color="#191919").encode(text=alt.Text("rate:Q", format=".0%"))
        st.altair_chart((bars + txt + rule).properties(height=max(180, 34 * len(g))), width="stretch")
        st.caption(f"Dashed line = overall breach rate ({BASE:.0%}). Hover a bar for counts.")

        a, b = st.columns(2)
        with a:
            st.markdown("**Workload and timing**")
            asg = m[m["is_unassigned"] == 0].copy()
            asg["load"] = pd.cut(asg["assignee_open_load"], [-1, 1, 3, 5, 100], labels=["0-1", "2-3", "4-5", "6+"]).astype(str)
            frames = [asg.groupby("load")["breached"].agg(rate="mean", tickets="size").reset_index().assign(group="Assignee open tickets").rename(columns={"load": "value"}),
                      m.groupby("is_unassigned")["breached"].agg(rate="mean", tickets="size").reset_index().assign(group="At creation", value=lambda d: d["is_unassigned"].map({0: "Assigned", 1: "Unassigned"})),
                      m.groupby("is_late_week")["breached"].agg(rate="mean", tickets="size").reset_index().assign(group="Created", value=lambda d: d["is_late_week"].map({0: "Mon-Fri AM", 1: "Fri PM / weekend"}))]
            wt = pd.concat(frames)[["group", "value", "rate", "tickets"]]
            ch = alt.Chart(wt).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                x=alt.X("rate:Q", axis=alt.Axis(format="%"), title="Breach rate", scale=alt.Scale(domain=[0, 0.5])),
                y=alt.Y("value:N", title=None, sort=None),
                row=alt.Row("group:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
                tooltip=["group", "value", alt.Tooltip("rate:Q", format=".1%"), alt.Tooltip("tickets:Q", format=",")]
            ).resolve_scale(y="independent").properties(height=80, width=240)
            st.altair_chart(ch)
        with b:
            st.markdown("**Monthly volume and breach rate**")
            mon = m.set_index("created_at").resample("MS").agg(tickets=("ticket_key", "size"), rate=("breached", "mean")).reset_index()
            base = alt.Chart(mon).encode(x=alt.X("created_at:T", title=None))
            vol = base.mark_bar(color=BLUE, opacity=0.85).encode(y=alt.Y("tickets:Q", title="Tickets"), tooltip=[alt.Tooltip("created_at:T", format="%b %Y"), "tickets"]).properties(height=150)
            rt = base.mark_line(color=BLUE, point=True).encode(y=alt.Y("rate:Q", axis=alt.Axis(format="%"), title="Breach rate"),
                                                               tooltip=[alt.Tooltip("created_at:T", format="%b %Y"), alt.Tooltip("rate:Q", format=".1%")]).properties(height=150)
            split = alt.Chart(pd.DataFrame({"d": [T.TEST_START]})).mark_rule(color=ORANGE, strokeWidth=2).encode(x="d:T")
            st.altair_chart(vol + split, width="stretch")
            st.altair_chart(rt + split, width="stretch")
            st.caption("Orange line = start of the test window. Breach rate peaks every December.")
        st.image(str(FIG / "02_resolution_vs_target.png"), caption="Resolution time vs target by priority (orange bar = target)")

    with tab4:
        st.subheader("Training protocol")
        st.markdown(f"""
- **Features:** 19 features known **at creation time** (ticket attributes, timing, assignee workload and past breach rate, computed point-in-time).
- **Excluded as leakage:** comment count, reopen flag, status, resolved date. Including them inflates AUC to about 0.90, but they are unavailable when the ticket is created.
- **Split by time:** train on tickets created **{metrics['train_window'][0]} → {metrics['train_window'][1]}** ({metrics['n_train']:,} tickets), test on **{metrics['test_window'][0]} → {metrics['test_window'][1]}** ({metrics['n_test']:,} tickets).
- **Model selection:** 5-fold time-series cross-validation on train. **Threshold** tuned on Apr–Jun 2025. The test window is scored once.
""")
        a, b = st.columns([1, 1.4])
        with a:
            st.markdown("**Cross-validation (train only)**")
            cv = pd.DataFrame(metrics["cv"]).T[["cv_auc_mean", "cv_auc_std"]].rename(columns={"cv_auc_mean": "CV ROC-AUC", "cv_auc_std": "± std"})
            st.dataframe(cv.style.format("{:.3f}").highlight_max(subset=["CV ROC-AUC"], color="#cce3fd"), width="stretch")
            st.markdown(f"Selected: **{metrics['selected_model']}**")
        with b:
            st.markdown("**Test window: models vs baselines**")
            tb = pd.DataFrame(metrics["test"]).T[["roc_auc", "pr_auc", "brier", "f1", "precision", "recall"]]
            tb.columns = ["ROC-AUC", "PR-AUC", "Brier ↓", "F1", "Precision", "Recall"]
            st.dataframe(tb.style.format("{:.3f}"), width="stretch")

        st.markdown("**Acceptance criteria (defined before testing)**")
        rows = []
        prior, rulem = metrics["test"]["Prior (always base rate)"], metrics["test"]["Rule: priority x category"]
        ev = [f"{t['roc_auc']:.3f} (95% CI {metrics['test_auc_95ci'][0]:.3f}–{metrics['test_auc_95ci'][1]:.3f})",
              f"{t['roc_auc']:.3f} vs {rulem['roc_auc']:.3f}", f"{t['f1']:.3f}", f"{t['f1']:.3f} vs {prior['f1']:.3f}",
              f"{t['brier']:.3f} vs {prior['brier']:.3f}"]
        for (k, v), e in zip(metrics["acceptance"].items(), ev):
            rows.append({"Criterion": k, "Result": "✅ PASS" if v else "❌ FAIL", "Evidence": e})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if metrics["accepted"]:
            st.success("Model ACCEPTED: all baseline performance criteria met.", icon="✅")

        st.image(str(FIG / "05_roc_pr_curves.png"), width="stretch")
        a, b = st.columns(2)
        a.image(str(FIG / "06_confusion_calibration.png"), width="stretch")
        b.image(str(FIG / "07_feature_importance.png"), width="stretch")

        st.divider()
        st.markdown("**Retrain live**: reruns cross-validation, threshold tuning and testing from the clean data (about 20 s).")
        if st.button("▶ Retrain model now"):
            with st.spinner("Training 3 models with time-series cross-validation..."):
                res = T.run(verbose=False)
            st.cache_resource.clear()
            st.success(f"Done. Selected {res['selected_model']} · test AUC {res['test'][res['selected_model']]['roc_auc']:.3f} · accepted: {res['accepted']}")
            st.json({k: v for k, v in res["cv"].items()})

# ============================================================================= PART 2
else:
    st.title("Part 2 · Predict a ticket")
    mode = st.radio("Input", ["✍️ Create a new ticket", "🔎 Replay a real test-window ticket"], horizontal=True, label_visibility="collapsed")

    hist = clean[clean["assignee"].notna()]
    people = sorted(hist["assignee"].unique())
    last_rate = feats.loc[hist.index].assign(a=hist["assignee"]).groupby("a")["assignee_prior_breach_rate"].last()

    if mode.startswith("✍️"):
        with st.form("ticket"):
            st.markdown("**New ticket**")
            c1, c2, c3 = st.columns(3)
            title = c1.text_input("Title", "Monthly Power BI report missing rows")
            project = c1.selectbox("Project", sorted(clean["project_key"].unique()), index=0)
            ttype = c1.selectbox("Type", ["Issue", "Bug", "Request", "Query", "Task", "Action", "Change", "Incident"], index=0)
            priority = c2.selectbox("Priority", PRI_ORDER, index=2)
            category = c2.selectbox("Category", ["Access", "Integration", "Data Quality", "Reporting", "Performance", "Configuration", "Training"], index=3)
            source = c2.selectbox("Source", ["Manual", "Email", "Import", "API"], index=1)
            team = c3.selectbox("Reporter team", sorted(clean["reporter_team"].unique()))
            assignee = c3.selectbox("Assignee", ["(Unassigned)"] + people)
            load = c3.slider("Assignee's open tickets right now", 0, 10, 2)
            c4, c5, c6 = st.columns(3)
            day = c4.selectbox("Created on", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], index=4)
            hour = c4.slider("Hour created", 0, 23, 16)
            month = c5.selectbox("Month", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], index=10)
            ext = c5.checkbox("Linked to a client case reference", False)
            due = c6.number_input("Due in (days, 0 = no due date)", 0, 60, 0)
            backlog = c6.slider("Project backlog (open tickets)", 0, 40, int(feats["project_open_backlog"].median()))
            desc = st.text_area("Description", "The monthly finance report in Power BI is missing rows for the last two weeks. "
                                "Totals do not match the source system. Finance needs it corrected before the review meeting.")
            submitted = st.form_submit_button("Predict breach risk", type="primary")

        dow = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(day)
        unassigned = assignee == "(Unassigned)"
        x = pd.DataFrame([{
            "project_key": project, "type": ttype, "priority": priority, "category": category, "source": source,
            "reporter_team": team, "is_unassigned": int(unassigned), "has_external_ref": int(ext),
            "has_due_date": int(due > 0), "due_days": float(due) if due > 0 else -1.0,
            "log_desc_words": np.log1p(len(desc.split())), "title_words": len(title.split()), "created_hour": hour,
            "is_late_week": int((dow == 4 and hour >= 14) or dow >= 5), "is_december": int(month == "Dec"),
            "assignee_open_load": 0 if unassigned else load, "project_open_backlog": backlog,
            "assignee_prior_breach_rate": float(BASE if unassigned else last_rate.get(assignee, BASE)),
            "target_hours": TARGET_HOURS[priority]}])[CATEGORICAL + NUMERIC]
        actual = None
    else:
        test = clean[known & (clean["created_at"] >= T.TEST_START)]
        tp = feats.loc[test.index]
        probs_all = model.predict_proba(tp)[:, 1]
        c1, c2 = st.columns([2, 1])
        pick = c2.radio("Quick pick", ["Choose", "Highest risk", "Lowest risk", "Random"], horizontal=False)
        if pick == "Highest risk":
            default = test.index[np.argmax(probs_all)]
        elif pick == "Lowest risk":
            default = test.index[np.argmin(probs_all)]
        elif pick == "Random":
            default = test.sample(1, random_state=int(pd.Timestamp.now().timestamp()) % 10_000).index[0]
        else:
            default = test.index[0]
        keys = test["ticket_key"].tolist()
        key = c1.selectbox("Ticket from the test window (unseen in training)", keys, index=keys.index(clean.loc[default, "ticket_key"]))
        row = test[test["ticket_key"] == key].iloc[0]
        x = feats.loc[[row.name]]
        actual = row
        st.dataframe(pd.DataFrame([row[["ticket_key", "title", "project_key", "type", "priority", "category", "source", "assignee", "created_at"]]]),
                     width="stretch", hide_index=True)

    # --------------------------------------------------------------- result
    p = float(model.predict_proba(x)[:, 1][0])
    band = risk_band(p)
    st.divider()
    r1, r2, r3 = st.columns([1.1, 1, 1.6])
    with r1:
        st.markdown("##### Breach risk")
        st.markdown(f"<div style='font-size:56px;font-weight:700;line-height:1'>{p:.0%}</div>", unsafe_allow_html=True)
        st.markdown(f"<span style='background:{STATUS[band]};color:{'#0b0b0b' if band == 'Moderate' else 'white'};padding:3px 10px;border-radius:12px;font-weight:600'>"
                    f"{'⚠️' if p >= THR else '✔'} {band} risk</span>", unsafe_allow_html=True)
        st.caption(f"Base rate {BASE:.0%} · flag threshold {THR:.0%}")
    with r2:
        st.markdown("##### Decision")
        if p >= THR:
            st.warning("**Flag for manager review.** Consider assigning now, re-balancing workload, or setting client expectations.", icon="⚠️")
        else:
            st.success("**No action needed.** Ticket expected to meet its target.", icon="✅")
        pri = x["priority"].iloc[0]
        st.caption(f"Target for {pri}: {TARGET_HOURS[pri]} hours")
        if actual is not None:
            hrs = actual["resolution_hours"]
            outcome = "breached" if actual["breached"] == 1 else "met target"
            correct = (p >= THR) == (actual["breached"] == 1)
            st.markdown(f"**Actual outcome:** {outcome}" + (f" ({hrs:.0f}h)" if pd.notna(hrs) else ""))
            st.markdown("Prediction was **correct** ✅" if correct else "Prediction was **wrong** ❌")
    with r3:
        st.markdown("##### Why: biggest factors for this ticket")
        con = contributions(x).rename(index=LABELS)
        top = con.reindex(con.abs().sort_values(ascending=False).index).head(7).reset_index()
        top.columns = ["factor", "effect"]
        top["direction"] = np.where(top["effect"] > 0, "raises risk", "lowers risk")
        ch = alt.Chart(top).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("effect:Q", title="Push on risk vs an average ticket (log-odds)"),
            y=alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[ORANGE, BLUE]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["factor", "direction", alt.Tooltip("effect:Q", format="+.2f")]).properties(height=alt.Step(30))
        st.altair_chart(ch, width="stretch")

    st.markdown("##### What-if: how would the risk change?")
    scen = {"As entered": x.copy()}
    if x["is_unassigned"].iloc[0] == 1:
        s = x.copy(); s["is_unassigned"] = 0; s["assignee_open_load"] = 1; s["assignee_prior_breach_rate"] = float(last_rate.min())
        scen["Assigned now to the most reliable engineer (light queue)"] = s
    else:
        s = x.copy(); s["assignee_open_load"] = 0; s["assignee_prior_breach_rate"] = float(last_rate.min())
        scen["Re-assigned to the most reliable engineer (empty queue)"] = s
    if x["is_late_week"].iloc[0] == 1:
        s = x.copy(); s["is_late_week"] = 0; s["created_hour"] = 10
        scen["Raised Monday morning instead"] = s
    for pr in PRI_ORDER:
        if pr != x["priority"].iloc[0]:
            s = x.copy(); s["priority"] = pr; s["target_hours"] = TARGET_HOURS[pr]
            scen[f"Priority set to {pr} (target {TARGET_HOURS[pr]}h)"] = s
    wi = pd.DataFrame({"Scenario": list(scen), "Breach risk": [float(model.predict_proba(v)[:, 1][0]) for v in scen.values()]})
    wi["Change"] = wi["Breach risk"] - p
    wi["Flag?"] = np.where(wi["Breach risk"] >= THR, "⚠️ flag", "✔ ok")
    st.dataframe(wi.style.format({"Breach risk": "{:.0%}", "Change": "{:+.0%}"}), width="stretch", hide_index=True)
    st.caption("The model only suggests. A person decides whether to act (blueprint principle 3.2).")
