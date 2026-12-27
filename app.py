"""Interactive synthetic member attrition and retention analysis."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lifelines import KaplanMeierFitter

from src.model import DURATION, EVENT, FEATURES, fit_survival_model, generate_member_history

st.set_page_config(
    page_title="Member Attrition & Retention Intelligence",
    page_icon="M",
    layout="wide",
)
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 02</div>
      <h1>Member Attrition &amp; Retention Intelligence</h1>
      <p>Time-to-attrition estimates with right-censoring and human-led intervention planning.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Synthetic demonstration only. Risk estimates are not a prediction about real members "
    "and must not trigger automated outreach."
)

with st.sidebar:
    st.header("Simulation controls")
    member_count = st.slider("Synthetic member histories", 400, 2_500, 1_200, step=100)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)
    horizon = st.slider("Attrition horizon (months)", 3, 30, 12)
    outreach_capacity = st.slider("Illustrative outreach capacity", 10, 250, 60, step=10)

history = generate_member_history(member_count, int(seed))
analysis = fit_survival_model(history, horizon, int(seed))
scored = analysis["scored_data"]
top_queue = scored.head(outreach_capacity)

metrics = st.columns(4)
metrics[0].metric("Held-out concordance", f"{analysis['c_index']:.3f}")
metrics[1].metric("Observed synthetic events", f"{history[EVENT].sum():,}")
metrics[2].metric("Right-censored histories", f"{(history[EVENT] == 0).sum():,}")
metrics[3].metric(f"Priority queue / {horizon} mo", f"{len(top_queue):,}")

overview_tab, survival_tab, queue_tab, workflow_tab = st.tabs(
    ["Data exploration", "Survival analysis", "Retention queue", "Technical workflow"]
)

with overview_tab:
    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            history,
            x=DURATION,
            color=EVENT,
            nbins=30,
            barmode="overlay",
            opacity=0.75,
            title="Observed follow-up duration and censoring",
            labels={DURATION: "Months observed", EVENT: "Attrition observed"},
            color_discrete_sequence=["#20cddd", "#ff8b72"],
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.scatter(
            history,
            x="login_recency_days",
            y="monthly_balance_trend",
            color=EVENT,
            size="product_relationship_count",
            hover_data=["unresolved_service_contacts", "member_tenure_years"],
            title="Synthetic engagement and balance signals",
            color_discrete_sequence=["#20cddd", "#ff8b72"],
        )
        st.plotly_chart(fig, width="stretch")
    st.dataframe(history.head(30), width="stretch", hide_index=True)

with survival_tab:
    st.subheader("Kaplan-Meier cohort context")
    kmf = KaplanMeierFitter()
    kmf.fit(history[DURATION], event_observed=history[EVENT], label="Synthetic members")
    survival_frame = kmf.survival_function_.reset_index()
    survival_frame.columns = ["months", "estimated_retention"]
    fig = go.Figure(
        go.Scatter(
            x=survival_frame["months"],
            y=survival_frame["estimated_retention"],
            mode="lines",
            line={"color": "#20cddd", "width": 3},
            name="Kaplan-Meier",
        )
    )
    fig.update_layout(
        title="Estimated cohort retention over observed follow-up",
        xaxis_title="Months",
        yaxis_title="Retention probability",
        yaxis_range=[0, 1],
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,27,42,.72)",
    )
    st.plotly_chart(fig, width="stretch")
    st.subheader("Cox proportional-hazards model")
    summary = analysis["model"].summary.reset_index()
    st.dataframe(summary, width="stretch", hide_index=True)
    st.caption(
        "Hazard ratios are associations within this synthetic cohort. Proportional-hazards "
        "assumptions and calibration require additional validation before real use."
    )

with queue_tab:
    st.subheader("Illustrative human-review queue")
    fig = px.scatter(
        scored,
        x="attrition_risk_at_horizon",
        y="relationship_value_index",
        color="intervention_priority",
        hover_data=["relative_hazard", "member_tenure_years"],
        title=f"Predicted risk at {horizon} months and synthetic relationship value",
        color_continuous_scale=["#20cddd", "#ffb454", "#ff6b6b"],
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Queue capacity is illustrative. It does not estimate treatment effect or guarantee "
        "that an intervention will prevent attrition."
    )
    st.dataframe(top_queue, width="stretch", hide_index=True)

with workflow_tab:
    st.subheader("Survival-analysis workflow")
    st.markdown(
        """
        1. Generate fictional member-level engagement histories and follow-up.
        2. Mark attrition events separately from right-censored observations.
        3. Split members before fitting the Cox proportional-hazards model.
        4. Evaluate concordance on held-out members and estimate horizon-specific survival.
        5. Rank a configurable review queue using predicted risk and synthetic relationship value.
        """
    )
    st.info(
        f"Model features: {', '.join(FEATURES)}. Member-level holdout avoids repeated-member "
        "leakage; this synthetic cohort is not a time-based production study."
    )

st.subheader("Download synthetic histories and scored queue")
download_columns = st.columns(2)
download_columns[0].download_button(
    "Download synthetic member histories",
    data=history.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_member_histories.csv",
    mime="text/csv",
)
download_columns[1].download_button(
    "Download ranked retention queue",
    data=scored.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_retention_queue.csv",
    mime="text/csv",
)
st.caption(
    "All records and results are generated from synthetic data at runtime. No historic "
    "institutional outcomes or client performance are claimed."
)
