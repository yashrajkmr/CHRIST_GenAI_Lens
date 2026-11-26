"""Student Survey page: voluntary anonymous form, conditional non-user logic, and live 15s monitor."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

import survey
from analytics import compute_kpis
from preprocessing import load_and_clean_dataset
from survey import (
    COLUMNS,
    FREQUENCIES,
    PROGRAMMES,
    PURPOSES,
    TOOLS,
    USER_FREQUENCIES,
    VERIFICATION,
    save_response,
)
from ui_shared import IST, SOURCE_LIVE, switch_source_callback

st.header("Student Survey", icon=":material/assignment:")

st.write(
    "A short, voluntary, anonymous survey for CHRIST (Deemed to be University) students studying how generative AI "
    "tools support academic activities and how often students verify AI outputs."
)
st.caption(
    ":material/privacy_tip: **Anonymity & storage:** No names, registration numbers, emails, or contact details are collected. "
    "Submitted responses append to `data/responses.csv` (kept separate from the 40,000 simulated records) and are included in the "
    "live analytics dashboard and downloadable CSV backup."
)

col_form, col_live = st.columns([6, 6], vertical_alignment="top")

with col_form:
    with st.container(border=True):
        st.subheader("Submit your response", icon=":material/edit_note:")

        uses_ai = st.segmented_control(
            "Do you use generative AI for academic activities?",
            options=["Yes", "No"],
            default="Yes",
            key="survey_uses_ai",
        )
        if uses_ai is None:
            uses_ai = "Yes"

        with st.form("student_survey_form", clear_on_submit=False):
            programme = st.selectbox(
                "Your programme",
                options=PROGRAMMES,
                index=None,
                placeholder="Choose your programme",
                key="sv_programme",
            )

            if uses_ai == "Yes":
                c1, c2 = st.columns(2)
                tool = c1.selectbox(
                    "Preferred AI tool",
                    options=TOOLS,
                    index=None,
                    placeholder="Choose tool",
                    key="sv_tool",
                )
                purpose = c2.selectbox(
                    "Main academic purpose",
                    options=PURPOSES,
                    index=None,
                    placeholder="Choose purpose",
                    key="sv_purpose",
                )
                frequency = c1.selectbox(
                    "Usage frequency",
                    options=USER_FREQUENCIES,
                    index=None,
                    placeholder="Choose frequency",
                    key="sv_frequency",
                )
                verification = c2.selectbox(
                    "Answer verification habit",
                    options=VERIFICATION,
                    index=None,
                    placeholder="Choose verification level",
                    key="sv_verification",
                )
                usefulness = st.slider(
                    "How useful is AI for your learning? (1 = very low, 5 = very high)",
                    min_value=1,
                    max_value=5,
                    value=4,
                    key="sv_usefulness",
                )
            else:
                tool, purpose, frequency, usefulness, verification = (
                    "None",
                    "Not applicable",
                    "Never",
                    "",
                    "Not applicable",
                )
                st.info(
                    "Non-user conditional fields are set automatically: **Tool** = `None`, "
                    "**Purpose** = `Not applicable`, **Frequency** = `Never`, **Usefulness** = blank, "
                    "**Verification** = `Not applicable`.",
                    icon=":material/check_circle:",
                )

            consent = st.checkbox(
                "I voluntarily agree to include my anonymous response in this academic dashboard and its CSV dataset.",
                key="sv_consent",
            )
            submitted = st.form_submit_button(
                "Submit anonymous response",
                type="primary",
                icon=":material/send:",
                width="stretch",
            )

        if submitted:
            missing_fields = None in (programme, tool, purpose, frequency, verification)
            if not consent or missing_fields:
                st.warning(
                    "Please complete all required survey fields and confirm consent before submitting.",
                    icon=":material/warning:",
                )
            else:
                signature = (uses_ai, programme, tool, purpose, frequency, usefulness, verification)
                if st.session_state.get("last_submit_signature") == signature:
                    st.info(
                        "This exact response was just recorded in this session (accidental double-click prevented). "
                        "Modify any answer or click **Allow new submission** below to record another response.",
                        icon=":material/info:",
                    )
                else:
                    try:
                        receipt = save_response(programme, tool, purpose, frequency, usefulness, verification)
                        st.session_state["last_submit_signature"] = signature
                        st.session_state["last_submit_receipt"] = receipt
                        st.toast(f"Saved response {receipt['response_id']}", icon=":material/check_circle:")
                        st.success(
                            f"Response saved safely! Assigned ID **{receipt['response_id']}** on **{receipt['date']}** (IST).",
                            icon=":material/check_circle:",
                        )
                    except (OSError, ValueError) as exc:
                        st.error(f"Could not save response: {exc}", icon=":material/error:")

        if st.session_state.get("last_submit_signature") is not None:
            if st.button("Allow another response on this device", key="sv_reset_guard", icon=":material/add:"):
                st.session_state["last_submit_signature"] = None
                st.rerun()


@st.fragment(run_every=15)
def _live_collection_monitor() -> None:
    with st.container(border=True):
        st.subheader("Real-time live survey monitor", icon=":material/sensors:")
        now_ist = datetime.now(IST).strftime("%d %b %Y · %I:%M:%S %p IST")
        st.caption(f"Refreshes automatically every 15s while open · Last checked {now_ist}")
        b1, b2 = st.columns(2)
        b1.button("Refresh live feed", key="sv_manual_refresh", icon=":material/refresh:", width="stretch")
        b2.button(
            "View on Overview",
            key="sv_goto_live_overview",
            icon=":material/dashboard:",
            on_click=switch_source_callback,
            args=(SOURCE_LIVE,),
            width="stretch",
        )

        bundle = load_and_clean_dataset(survey.LIVE, source_type="live")
        kpis = compute_kpis(
            bundle.clean_df,
            raw_count=bundle.quality_summary["raw_rows"],
            cleaned_count=bundle.quality_summary["clean_rows"],
        )

        m1, m2 = st.columns(2)
        m1.metric("Live responses", f"{kpis['filtered_rows']:,}", border=True, height="stretch")
        adopt_str = f"{kpis['adoption_rate']:.1f}%" if kpis["adoption_rate"] is not None else "N/A"
        m2.metric("Live AI adoption", adopt_str, border=True, height="stretch")

        if bundle.clean_df.empty:
            st.caption("No live submissions recorded yet. Submit on the left to watch this panel update.")
        else:
            display_cols = [c for c in ["date", "programme", "tool", "frequency", "usefulness", "verification", "purpose"] if c in bundle.clean_df.columns]
            recent = bundle.clean_df[display_cols].tail(8).iloc[::-1]
            st.markdown("**Latest live entries (newest first)**")
            st.dataframe(
                recent,
                hide_index=True,
                width="stretch",
                alt="Most recent anonymous live student survey submissions.",
            )
            st.download_button(
                "Backup live CSV",
                data=bundle.raw_df.to_csv(index=False).encode("utf-8"),
                file_name="live_responses_backup.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        st.caption(
            "Demo tip: open this app in two browser tabs—submit a response in Tab 1 and watch Tab 2's live monitor "
            "or Live Overview update automatically within 15 seconds. On Streamlit Cloud, local CSV storage is temporary "
            "across restarts/redeploys, so export backups regularly."
        )


with col_live:
    _live_collection_monitor()
