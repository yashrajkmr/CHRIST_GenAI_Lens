"""Data Quality page: raw-to-clean Pandas preprocessing audit, anomaly examples, and downloads."""

from __future__ import annotations

import streamlit as st

from charts import plot_data_quality_audit
from survey import COLUMNS
from ui_shared import get_source_bundle, render_source_status_banner

st.header("Data Quality", icon=":material/cleaning_services:")

bundle = get_source_bundle()
render_source_status_banner(bundle, show_quick_switch=True)

st.caption(
    ":material/info: **Audit scope:** Data Quality evaluates the **full active source dataset** from raw ingestion to cleaned output "
    "(independent of Overview chart filters)."
)

qs = bundle.quality_summary

if qs["raw_rows"] == 0:
    st.info(
        "The active live dataset currently contains 0 raw records and 0 anomalies.",
        icon=":material/check_circle:",
        title="Valid zero state",
    )
    st.stop()

# Top Audit KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Raw rows loaded", f"{qs['raw_rows']:,}", border=True, height="stretch")
k2.metric("Clean analytical rows", f"{qs['clean_rows']:,}", border=True, height="stretch")
k3.metric(
    "Quarantined / removed",
    f"{qs['quarantined_rows']:,}",
    help=f"Exact duplicates removed: {qs['exact_duplicates_removed']:,} | Conflicting IDs: {qs['conflicting_ids_quarantined']:,} | Contradictory usage: {qs['contradictory_quarantined']:,}.",
    border=True,
    height="stretch",
)
k4.metric(
    "Raw rows with any anomaly",
    f"{qs['raw_rows_affected']:,} ({qs['anomalous_pct']:.2f}%)",
    help="Union of affected raw rows (no double-counting when rules overlap). Partial recoverable records retained: "
    f"{qs['retained_partial_rows']:,}.",
    border=True,
    height="stretch",
)

if qs["raw_rows_affected"] == 0:
    st.success(
        f"All {qs['raw_rows']:,} record(s) in the active dataset passed schema, date, rating, and conditional consistency checks with zero anomalies.",
        icon=":material/verified_user:",
        title="Zero anomalies detected",
    )
else:
    col_chart, col_miss = st.columns([7, 5])
    with col_chart.container(border=True, height="stretch"):
        st.subheader("Before vs after cleaning effectiveness", icon=":material/troubleshoot:")
        fig_dq = plot_data_quality_audit(bundle.anomaly_breakdown)
        if fig_dq is not None:
            st.pyplot(
                fig_dq,
                clear_figure=True,
                width="stretch",
                alt="Grouped horizontal bar chart comparing anomaly counts before and after Pandas cleaning.",
            )
        st.caption(
            f"Unique anomalous records (after deduplication): **{qs['unique_anomalous_rows']:,}** | "
            f"Exact duplicates removed: **{qs['exact_duplicates_removed']:,}** | "
            f"Retained partial: **{qs['retained_partial_rows']:,}**."
        )

    with col_miss.container(border=True, height="stretch"):
        st.subheader("Unexpected vs structural missingness", icon=":material/data_check:")
        st.dataframe(
            bundle.missingness_table,
            hide_index=True,
            width="stretch",
            alt="Field-level breakdown distinguishing unexpected missing values from legitimate structural blanks for non-users.",
            column_config={
                "Unexpected missing": st.column_config.NumberColumn("Unexpected", format="%d"),
                "Structural blank (non-user)": st.column_config.NumberColumn("Structural", format="%d"),
                "Valid populated": st.column_config.NumberColumn("Valid", format="%d"),
            },
        )
        st.caption(
            f"Non-users (`frequency = Never`) legitimately have blank `usefulness` "
            f"(**{qs['structural_blanks']:,}** structural blanks preserved); unexpected missing cells: "
            f"**{qs['unexpected_missing_cells']:,}** across **{qs['unexpected_missing_rows']:,}** rows."
        )

    with st.container(border=True):
        st.subheader("Before vs after cleaning", icon=":material/fact_check:")
        st.dataframe(
            bundle.before_after,
            hide_index=True,
            width="stretch",
            alt="Comparison of dataset completeness and validity metrics before and after cleaning.",
            column_config={
                "Notes": st.column_config.TextColumn("Cleaning policy & notes", width="large"),
            },
        )

with st.container(border=True):
    st.subheader("Rule-by-rule anomaly audit", icon=":material/rule:")
    st.dataframe(
        bundle.anomaly_breakdown,
        hide_index=True,
        width="stretch",
        alt="Detailed audit table listing each anomaly category, affected rows, affected cells, action taken, and retention status.",
        column_config={
            "Affected rows": st.column_config.NumberColumn("Before clean", format="%d"),
            "Remaining after clean": st.column_config.NumberColumn("After clean", format="%d"),
            "Affected cells": st.column_config.NumberColumn("Affected cells", format="%d"),
        },
    )

with st.container(border=True):
    st.subheader("Reproducible cleaning log", icon=":material/history:")
    st.dataframe(
        bundle.cleaning_log,
        hide_index=True,
        width="stretch",
        alt="Step-by-step log of deterministic Pandas cleaning operations applied.",
        column_config={
            "Affected": st.column_config.NumberColumn("Count", format="%d"),
        },
    )

# Interactive Inspector: Anomaly Examples, Quarantined Rows, Raw vs Clean Previews
tab_ex, tab_q, tab_prev = st.tabs(
    ["Anomaly examples", "Quarantined records", "Raw vs Clean preview"],
    on_change="rerun",
)

if tab_ex.open:
    with tab_ex:
        if not bundle.anomaly_examples:
            st.caption("No anomaly examples in the active dataset.")
        else:
            chosen_rule = st.selectbox(
                "Inspect raw anomaly examples by category",
                options=list(bundle.anomaly_examples.keys()),
                key="dq_example_rule",
            )
            st.caption(f"Showing up to 15 raw example row(s) matching **{chosen_rule}** before cleaning:")
            st.dataframe(
                bundle.anomaly_examples[chosen_rule],
                hide_index=True,
                width="stretch",
                alt=f"Sample raw records exhibiting {chosen_rule}.",
            )

if tab_q.open:
    with tab_q:
        if bundle.quarantined_df.empty:
            st.caption("No records were quarantined or removed from this dataset.")
        else:
            st.caption(
                f"Showing up to 50 of {len(bundle.quarantined_df):,} removed/quarantined row(s). "
                "Download the full quarantine CSV below."
            )
            st.dataframe(
                bundle.quarantined_df.head(50),
                hide_index=True,
                width="stretch",
                alt="Sample of quarantined records with explicit quarantine reason.",
            )

if tab_prev.open:
    with tab_prev:
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**Raw dataset (first 20 rows)**")
            st.dataframe(
                bundle.raw_df.head(20),
                hide_index=True,
                width="stretch",
                alt="Preview of the first 20 raw records prior to cleaning.",
            )
        with p2:
            st.markdown("**Cleaned dataset (first 20 rows)**")
            clean_cols = [c for c in COLUMNS if c in bundle.clean_df.columns]
            st.dataframe(
                bundle.clean_df[clean_cols].head(20),
                hide_index=True,
                width="stretch",
                alt="Preview of the first 20 cleaned records after normalization and deduplication.",
            )

# Downloads
with st.container(border=True):
    st.subheader("Export cleaned & audit datasets", icon=":material/download:")
    d1, d2 = st.columns(2)
    clean_export = bundle.clean_df[[c for c in COLUMNS if c in bundle.clean_df.columns]]
    d1.download_button(
        f"Download cleaned CSV ({len(clean_export):,} rows)",
        data=clean_export.to_csv(index=False).encode("utf-8"),
        file_name=f"genai_lens_{bundle.source_type}_cleaned.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
    d2.download_button(
        f"Download quarantine / removed CSV ({len(bundle.quarantined_df):,} rows)",
        data=bundle.quarantined_df.to_csv(index=False).encode("utf-8"),
        file_name=f"genai_lens_{bundle.source_type}_quarantined.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
        disabled=bundle.quarantined_df.empty,
    )
