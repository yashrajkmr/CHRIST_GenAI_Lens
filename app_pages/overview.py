"""Overview page: primary KPIs, global filters, signature visuals, and live auto-refresh."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

import survey
from analytics import (
    compute_frequency_breakdown,
    compute_monthly_series,
    compute_programme_summary,
    compute_tool_breakdown,
    compute_verification_breakdown,
    generate_overview_insights,
)
from charts import (
    plot_frequency_distribution,
    plot_monthly_volume,
    plot_preferred_tools,
    plot_verification_donut,
)
from survey import COLUMNS
from ui_shared import (
    IST,
    SOURCE_LIVE,
    get_source_bundle,
    render_global_filter_bar,
    render_kpi_row,
    render_source_status_banner,
)

st.header("Overview", icon=":material/dashboard:")


@st.fragment(run_every=15)
def _live_refresh_watcher(baseline_sig: tuple[int, int]) -> None:
    """Lightweight 15s fragment that checks live CSV state and triggers rerun on new data."""
    c_ts, c_btn = st.columns([4, 1], vertical_alignment="center")
    c_ts.caption(
        f":material/schedule: Auto-refresh active every 15s while open · Last checked "
        f"{datetime.now(IST).strftime('%d %b %Y · %I:%M:%S %p IST')}"
    )
    if c_btn.button("Refresh now", key="overview_refresh_btn", icon=":material/refresh:", width="stretch"):
        st.rerun(scope="app")

    cur_stat = survey.LIVE.stat() if survey.LIVE.exists() else None
    cur_sig = (cur_stat.st_mtime_ns, cur_stat.st_size) if cur_stat is not None else (0, 0)
    if cur_sig != baseline_sig:
        st.rerun(scope="app")


def _render_overview_body() -> None:
    bundle = get_source_bundle()
    render_source_status_banner(bundle, show_quick_switch=True)

    if bundle.source_type == "live":
        cur_stat = survey.LIVE.stat() if survey.LIVE.exists() else None
        cur_sig = (cur_stat.st_mtime_ns, cur_stat.st_size) if cur_stat is not None else (0, 0)
        _live_refresh_watcher(cur_sig)

    if bundle.clean_df.empty:
        st.info(
            "No live survey responses have been recorded yet. Visit **Student Survey** to submit a response "
            "or switch to **Simulated dataset (40k)** in the sidebar to explore the full analytical study.",
            icon=":material/info:",
            title="Live dataset is empty",
        )
        return

    filtered_df, kpis = render_global_filter_bar(bundle)

    if filtered_df.empty:
        st.info(
            "No records match your current filter selections. Click **Reset filters** above to restore all records.",
            icon=":material/filter_alt:",
            title="Empty filter slice",
        )
        return

    render_kpi_row(kpis)

    # Row 1: Monthly Trend (with cumulative toggle) + Preferred AI Tools
    col_trend, col_tools = st.columns([7, 5])
    with col_trend.container(border=True, height="stretch"):
        head_l, head_r = st.columns([3, 2], vertical_alignment="center")
        head_l.subheader("Response volume over time", icon=":material/show_chart:")
        view_mode = head_r.segmented_control(
            "Series view",
            options=["Monthly", "Cumulative"],
            default="Monthly",
            key="ov_trend_mode",
            label_visibility="collapsed",
        )
        monthly_df = compute_monthly_series(filtered_df)
        fig_trend = plot_monthly_volume(monthly_df, cumulative=(view_mode == "Cumulative"))
        if fig_trend is None:
            st.caption("No records with valid dates remain in this selection.")
        else:
            st.pyplot(
                fig_trend,
                clear_figure=True,
                width="stretch",
                alt="Trend chart showing response volume across valid survey months.",
            )
            if not monthly_df.empty and bool(monthly_df["is_partial_month"].iloc[-1]):
                st.caption(f"*Final month is partial: {monthly_df['month_label'].iloc[-1]}.")
            if kpis["excluded_date_n"] > 0:
                st.caption(f"Note: {kpis['excluded_date_n']:,} record(s) with missing/invalid dates excluded from timeline.")

    with col_tools.container(border=True, height="stretch"):
        st.subheader("Preferred AI tools", icon=":material/psychology:")
        tool_df = compute_tool_breakdown(filtered_df)
        fig_tools = plot_preferred_tools(tool_df)
        if fig_tools is None:
            st.caption("No valid AI-user tool selections in this filter slice.")
        else:
            st.pyplot(
                fig_tools,
                clear_figure=True,
                width="stretch",
                alt="Horizontal bar chart ranking preferred generative AI tools among valid AI users.",
            )
            if kpis["top_tools"]:
                st.caption(
                    f"Top choice: **{', '.join(kpis['top_tools'])}** ({kpis['top_tool_share']:.1f}% of {kpis['tool_n']:,} valid AI users)."
                )

    # Row 2: Signature Verification Gap + Frequency of Use
    col_ver, col_freq = st.columns(2)
    with col_ver.container(border=True, height="stretch"):
        st.subheader("The verification gap", icon=":material/verified_user:")
        ver_df = compute_verification_breakdown(filtered_df)
        fig_ver = plot_verification_donut(ver_df)
        if fig_ver is None:
            st.caption("Verification habits apply only to AI users with a valid verification response.")
        else:
            st.pyplot(
                fig_ver,
                clear_figure=True,
                width="stretch",
                alt="Donut chart showing answer verification habits and the proportion verifying Always or Often.",
            )
            if kpis["verification_gap"] is not None:
                st.caption(
                    f"**{kpis['verification_gap']:.1f}%** of valid AI users verify answers Sometimes, Rarely, or Never "
                    f"(N = {kpis['verify_n']:,})."
                )

    with col_freq.container(border=True, height="stretch"):
        st.subheader("Academic usage frequency", icon=":material/bar_chart:")
        freq_df = compute_frequency_breakdown(filtered_df)
        fig_freq = plot_frequency_distribution(freq_df)
        if fig_freq is None:
            st.caption("No eligible usage-frequency records in this selection.")
        else:
            st.pyplot(
                fig_freq,
                clear_figure=True,
                width="stretch",
                alt="Vertical bar chart showing ordered usage frequency from Daily to Never.",
            )
            st.caption(
                f"Ordered from Daily to Never across N = {kpis['eligible_rows']:,} eligible respondents."
            )

    # Row 3: Dynamic Insights + Programme Snapshot & Export
    col_ins, col_tbl = st.columns([5, 7])
    with col_ins.container(border=True, height="stretch"):
        st.subheader("Dynamic key insights", icon=":material/lightbulb:")
        for bullet in generate_overview_insights(kpis, filtered_df, bundle.source_type):
            st.markdown(f"- {bullet}")

    with col_tbl.container(border=True, height="stretch"):
        st.subheader("Programme summary & export", icon=":material/table_chart:")
        prog_df = compute_programme_summary(filtered_df)
        if prog_df.empty:
            st.caption("No valid canonical programme rows in this selection.")
        else:
            display_prog = prog_df[["programme", "total_records", "ai_users", "adoption_pct", "mean_usefulness"]].copy()
            st.dataframe(
                display_prog,
                hide_index=True,
                width="stretch",
                alt="Programme-wise participation, AI user count, adoption rate, and mean usefulness.",
                column_config={
                    "programme": st.column_config.TextColumn("Programme"),
                    "total_records": st.column_config.NumberColumn("Records", format="%d"),
                    "ai_users": st.column_config.NumberColumn("AI users", format="%d"),
                    "adoption_pct": st.column_config.NumberColumn("Adoption %", format="%.1f%%"),
                    "mean_usefulness": st.column_config.NumberColumn("Mean usefulness", format="%.2f"),
                },
            )

        export_df = filtered_df[[c for c in COLUMNS if c in filtered_df.columns]]
        exp_col, dl_col = st.columns([3, 2], vertical_alignment="center")
        with exp_col:
            preview_exp = st.expander(f"Preview filtered rows (top 15 of {len(export_df):,})", on_change="rerun")
            if preview_exp.open:
                with preview_exp:
                    st.dataframe(
                        export_df.head(15),
                        hide_index=True,
                        width="stretch",
                        alt="Sample of up to 15 anonymized filtered records.",
                    )
        with dl_col:
            fname = (
                "christ_genai_lens_simulated_filtered.csv"
                if bundle.source_type == "simulated"
                else "christ_genai_lens_live_filtered.csv"
            )
            st.download_button(
                "Download filtered CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=fname,
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )


_render_overview_body()
