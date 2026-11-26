"""Conclusion page: dynamic summary findings, responsible learning notes, and study scope."""

from __future__ import annotations

import streamlit as st

from analytics import generate_conclusions
from ui_shared import (
    get_filter_summary_text,
    get_source_bundle,
    render_global_filter_bar,
    render_kpi_row,
    render_source_status_banner,
)

st.header("Conclusion & About", icon=":material/summarize:")

bundle = get_source_bundle()
render_source_status_banner(bundle, show_quick_switch=True)

if bundle.clean_df.empty:
    st.info(
        "No live records are available to summarize yet. Submit responses on **Student Survey** or switch to the "
        "**Simulated dataset (40k)** in the sidebar.",
        icon=":material/info:",
        title="No active records to summarize",
    )
else:
    filtered_df, kpis = render_global_filter_bar(bundle)
    st.caption(f"**Active slice:** {get_filter_summary_text()}")

    if filtered_df.empty:
        st.info(
            "No records match your active filters. Reset filters to generate findings.",
            icon=":material/filter_alt:",
            title="Empty filter slice",
        )
    else:
        render_kpi_row(kpis)
        report = generate_conclusions(kpis, filtered_df, bundle.source_type)

        if report["small_sample_warning"]:
            st.warning(report["small_sample_warning"], icon=":material/warning:", title="Small sample note")

        c1, c2 = st.columns(2)
        with c1.container(border=True, height="stretch"):
            st.subheader("Key findings", icon=":material/insights:")
            for item in report["findings"]:
                st.markdown(f"- {item}")

        with c2.container(border=True, height="stretch"):
            st.subheader("Responsible AI practices", icon=":material/school:")
            for rec in report["recommendations"]:
                st.markdown(f"- {rec}")

with st.container(border=True):
    st.subheader("How it works & KPI definitions", icon=":material/menu_book:")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            """
**Workflow**
`Survey Form / Raw CSV` → `Pandas Cleaning (preprocessing.py)` → `Summary Metrics (analytics.py)` → `Matplotlib Charts (charts.py)` → `Streamlit Dashboard`

- **Libraries:** Streamlit, Pandas, and Matplotlib (plus standard library + `tzdata` for IST dates).
- **Data separation:** Genuine live submissions (`data/responses.csv`) are stored separately from the 40,000-row simulated demonstration dataset (`data/genai_lens_40000_raw_v2.csv`).
            """
        )
    with m2:
        st.markdown(
            """
**KPI formulas**
- **AI adoption rate** = Valid AI users ÷ Eligible records with known frequency × 100
- **Mean usefulness** = Mean of valid `1–5` ratings among AI users only (non-users excluded)
- **Regular verification** = AI users answering `Always` or `Often` ÷ AI users with valid verification × 100
- **Daily AI usage** = `Daily` users ÷ Eligible respondents × 100
            """
        )

with st.container(border=True):
    st.subheader("Scope & limitations", icon=":material/policy:")
    st.markdown(
        """
- **Academic prototype:** Built by **Yashraj Kumar (Reg. No. 2647258, 2MCA)** for **MCA411-2 Python Programming (Component 3)** at CHRIST (Deemed to be University), Bengaluru.
- **Voluntary & anonymous:** No names, registration numbers, emails, or logins are collected; repeat submissions are possible and results describe voluntary respondents only.
- **Simulated vs live data:** The 40,000-row dataset is synthetically generated for demonstration and cleaning analysis and does not represent real university statistics.
- **Cloud CSV persistence:** On Streamlit Community Cloud, local CSV files may reset on app restart or redeploy; use the download buttons for backups.
        """
    )
