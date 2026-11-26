"""Main Streamlit entrypoint and multipage router for CHRIST GenAI Lens."""

from __future__ import annotations

import streamlit as st

from ui_shared import SOURCE_LIVE, SOURCE_SIMULATED, get_live_row_count, init_session_state

st.set_page_config(
    page_title="CHRIST GenAI Lens – Student AI Adoption & Responsible Learning Analytics Dashboard",
    page_icon=":material/analytics:",
    layout="wide",
)

init_session_state()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Overview",
        icon=":material/dashboard:",
        default=True,
        help="Executive summary with KPIs, global filters, monthly response trend, tool share, and answer verification gap.",
    ),
    st.Page(
        "app_pages/eda.py",
        title="Explore / EDA",
        icon=":material/insights:",
        help="Univariate, bivariate, multivariate, and temporal exploratory data analysis across programmes, tools, purposes, and ratings.",
    ),
    st.Page(
        "app_pages/data_quality.py",
        title="Data Quality",
        icon=":material/cleaning_services:",
        help="Raw dataset inspection, anomaly breakdown, before/after Pandas cleaning audit, quarantined records, and CSV exports.",
    ),
    st.Page(
        "app_pages/student_survey.py",
        title="Student Survey",
        icon=":material/assignment:",
        help="Voluntary anonymous survey form for CHRIST University students with real-time CSV collection and 15-second live monitor.",
    ),
    st.Page(
        "app_pages/conclusion.py",
        title="Conclusion",
        icon=":material/summarize:",
        help="Dynamically computed key findings, responsible AI recommendations, study methodology, and limitations.",
    ),
]

nav = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown("### CHRIST GenAI Lens")
    st.caption("MCA411-2 · Component 3")
    st.space("small")

    live_count = get_live_row_count()
    st.radio(
        "Data source",
        options=[SOURCE_SIMULATED, SOURCE_LIVE],
        key="data_source",
        persist_state="session",
        help="Simulated sample data (40,000 raw records) and genuine live survey responses are kept completely separate.",
    )
    st.caption(f"Live responses stored: {live_count:,}")
    st.space("small")
    st.markdown("**Yashraj Kumar**")
    st.caption("Reg. No. 2647258 · 2MCA\nCHRIST (Deemed to be University), Bengaluru")

# Compact header matching official assignment title
st.caption("MCA411-2 PYTHON PROGRAMMING · COMPONENT 3 · CHRIST (DEEMED TO BE UNIVERSITY)")
st.title("CHRIST GenAI Lens")
st.caption("Student AI Adoption & Responsible Learning Analytics Dashboard")

nav.run()
