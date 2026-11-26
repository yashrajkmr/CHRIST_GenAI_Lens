"""Explore / EDA page: focused univariate, bivariate, multivariate, and temporal analysis."""

from __future__ import annotations

import streamlit as st

from analytics import (
    compute_monthly_series,
    compute_programme_summary,
    compute_programme_tool_matrix,
    compute_purpose_by_programme,
    compute_usefulness_stats,
    compute_verification_by_dimension,
)
from charts import (
    plot_adoption_by_programme,
    plot_monthly_adoption_trend,
    plot_monthly_volume,
    plot_programme_tool_heatmap,
    plot_purpose_by_programme,
    plot_usefulness_boxplot,
    plot_usefulness_histogram,
    plot_verification_stacked,
)
from survey import COLUMNS
from ui_shared import get_source_bundle, render_global_filter_bar, render_source_status_banner

st.header("Explore / EDA", icon=":material/insights:")

bundle = get_source_bundle()
render_source_status_banner(bundle, show_quick_switch=True)

if bundle.clean_df.empty:
    st.info(
        "No cleaned records exist in the active dataset. Submit a live response or switch to the simulated 40k dataset.",
        icon=":material/info:",
        title="No records available",
    )
    st.stop()

filtered_df, kpis = render_global_filter_bar(bundle)

if filtered_df.empty:
    st.info(
        "No records match your current filter selections. Click **Reset filters** above to restore records.",
        icon=":material/filter_alt:",
        title="Empty filter slice",
    )
    st.stop()

tab_prog, tab_matrix, tab_use, tab_time = st.tabs(
    [
        "1 · Programme & Adoption",
        "2 · Tool & Purpose Patterns",
        "3 · Usefulness & Verification",
        "4 · Trends & Data Explorer",
    ],
    on_change="rerun",
)

if tab_prog.open:
    with tab_prog:
        st.markdown(
            "**Question:** *How do participation and AI adoption rates compare across CHRIST programmes?*"
        )
        prog_df = compute_programme_summary(filtered_df)
        unknown_prog_n = int((~filtered_df["is_programme_valid"]).sum())
        if unknown_prog_n > 0:
            st.caption(f"Note: {unknown_prog_n:,} record(s) with missing or 'Unknown' programme are excluded from programme charts.")

        if prog_df.empty:
            st.info("No records with a valid canonical programme exist in this selection.", icon=":material/info:")
        else:
            with st.container(border=True):
                fig_adopt = plot_adoption_by_programme(prog_df, kpis["adoption_rate"])
                if fig_adopt is not None:
                    st.pyplot(
                        fig_adopt,
                        clear_figure=True,
                        width="stretch",
                        alt="Grouped bar chart comparing AI user and non-user percentages across programmes.",
                    )
                    top_r = prog_df.iloc[0]
                    st.caption(
                        f"Highest adoption: **{top_r['programme']}** at {top_r['adoption_pct']:.1f}% "
                        f"({int(top_r['ai_users']):,} of {int(top_r['eligible_records']):,} eligible)."
                    )
                else:
                    st.caption("No eligible adoption records by programme.")

            with st.container(border=True):
                st.subheader("Programme-wise descriptive table", icon=":material/table_chart:")
                st.dataframe(
                    prog_df,
                    hide_index=True,
                    width="stretch",
                    alt="Programme-level summary of participation, adoption percentage, daily usage, mean usefulness, and verification.",
                    column_config={
                        "programme": st.column_config.TextColumn("Programme"),
                        "total_records": st.column_config.NumberColumn("Total", format="%d"),
                        "eligible_records": st.column_config.NumberColumn("Eligible", format="%d"),
                        "ai_users": st.column_config.NumberColumn("AI users", format="%d"),
                        "non_users": st.column_config.NumberColumn("Non-users", format="%d"),
                        "adoption_pct": st.column_config.NumberColumn("Adoption %", format="%.1f%%"),
                        "daily_pct": st.column_config.NumberColumn("Daily %", format="%.1f%%"),
                        "mean_usefulness": st.column_config.NumberColumn("Mean usefulness", format="%.2f"),
                        "regular_verify_pct": st.column_config.NumberColumn("Regular verify %", format="%.1f%%"),
                    },
                )

if tab_matrix.open:
    with tab_matrix:
        st.markdown(
            "**Question:** *Which AI tools and academic purposes dominate within each programme?*"
        )
        pct_matrix, row_counts = compute_programme_tool_matrix(filtered_df)
        ct_purp, pct_purp, purp_counts = compute_purpose_by_programme(filtered_df)

        if pct_matrix.empty and pct_purp.empty:
            st.info(
                "No valid AI-user records with canonical programme, tool, and purpose exist in this selection.",
                icon=":material/info:",
            )
        else:
            with st.container(border=True):
                if pct_matrix.empty:
                    st.caption("No programme × tool matrix available for this selection.")
                else:
                    fig_hm = plot_programme_tool_heatmap(pct_matrix, row_counts)
                    st.pyplot(
                        fig_hm,
                        clear_figure=True,
                        width="stretch",
                        alt="Annotated heatmap showing row-normalized preferred AI tool shares per programme.",
                    )
                    st.caption("Each row sums to ~100% of valid AI users within that programme.")

            with st.container(border=True):
                h_l, h_r = st.columns([3, 2], vertical_alignment="center")
                h_l.subheader("Academic purposes by programme", icon=":material/stacked_bar_chart:")
                scale_choice = h_r.segmented_control(
                    "Display scale",
                    options=["100% Share", "Raw Counts"],
                    default="100% Share",
                    key="eda_purpose_scale",
                    label_visibility="collapsed",
                )
                if pct_purp.empty:
                    st.caption("No valid purpose-by-programme pairs in this selection.")
                else:
                    fig_purp = plot_purpose_by_programme(
                        ct_purp,
                        pct_purp,
                        purp_counts,
                        show_pct=(scale_choice == "100% Share"),
                    )
                    st.pyplot(
                        fig_purp,
                        clear_figure=True,
                        width="stretch",
                        alt="Stacked horizontal bar chart comparing academic purposes across programmes.",
                    )

if tab_use.open:
    with tab_use:
        st.markdown(
            "**Question:** *How does perceived usefulness relate to usage frequency, and how do verification habits vary across tools or frequencies?*"
        )
        freq_stats, rating_dist = compute_usefulness_stats(filtered_df)
        if freq_stats.empty:
            st.info(
                "No valid 1–5 usefulness ratings from AI users remain in this selection. "
                "Non-users ('Never') are excluded rather than scored 0.",
                icon=":material/info:",
            )
        else:
            c1, c2 = st.columns(2)
            with c1.container(border=True, height="stretch"):
                fig_bp = plot_usefulness_boxplot(filtered_df)
                if fig_bp is not None:
                    st.pyplot(
                        fig_bp,
                        clear_figure=True,
                        width="stretch",
                        alt="Boxplot comparing 1 to 5 usefulness ratings across AI usage frequencies.",
                    )
                    st.caption("Bounded 1–5 scale for AI users only; white diamonds show group means.")
            with c2.container(border=True, height="stretch"):
                fig_hist = plot_usefulness_histogram(rating_dist)
                if fig_hist is not None:
                    st.pyplot(
                        fig_hist,
                        clear_figure=True,
                        width="stretch",
                        alt="Discrete integer bar chart showing counts and percentages for usefulness ratings 1 through 5.",
                    )
                    st.caption("Shows exact discrete score counts (1–5) behind the boxplot.")

            with st.container(border=True):
                st.subheader("Descriptive statistics by usage frequency", icon=":material/analytics:")
                st.dataframe(
                    freq_stats,
                    hide_index=True,
                    width="stretch",
                    alt="Descriptive statistics (N, mean, standard deviation, median, IQR, min, max) of usefulness by frequency.",
                )

        with st.container(border=True):
            v_l, v_r = st.columns([5, 3], vertical_alignment="center")
            v_l.subheader("Answer verification across groups", icon=":material/verified_user:")
            dim_choice = v_r.segmented_control(
                "Compare by",
                options=["Tool", "Frequency"],
                default="Tool",
                key="eda_ver_dim",
                label_visibility="collapsed",
            )
            by_key = "tool" if dim_choice == "Tool" else "frequency"
            dim_label = "Preferred tool" if by_key == "tool" else "Usage frequency"
            ver_pct, ver_n = compute_verification_by_dimension(filtered_df, by=by_key)
            if ver_pct.empty:
                st.caption("No valid AI-user verification pairs in this selection.")
            else:
                fig_vs = plot_verification_stacked(ver_pct, ver_n, dimension_label=dim_label)
                st.pyplot(
                    fig_vs,
                    clear_figure=True,
                    width="stretch",
                    alt=f"100% stacked bar chart showing answer verification habits by {dim_label.lower()}.",
                )

if tab_time.open:
    with tab_time:
        st.markdown(
            "**Question:** *How did submission volume and monthly AI adoption behave over time?*"
        )
        monthly_df = compute_monthly_series(filtered_df)
        if monthly_df.empty:
            st.info("No records with valid dates remain in the current selection.", icon=":material/info:")
        else:
            c1, c2 = st.columns(2)
            with c1.container(border=True, height="stretch"):
                fig_cum = plot_monthly_volume(monthly_df, cumulative=True)
                st.pyplot(
                    fig_cum,
                    clear_figure=True,
                    width="stretch",
                    alt="Cumulative response curve across valid survey months.",
                )
            with c2.container(border=True, height="stretch"):
                fig_ma = plot_monthly_adoption_trend(monthly_df)
                if fig_ma is not None:
                    st.pyplot(
                        fig_ma,
                        clear_figure=True,
                        width="stretch",
                        alt="Line chart of monthly AI adoption percentages.",
                    )
                    if (monthly_df["eligible_responses"] < 30).any():
                        st.caption("Caution: one or more months have fewer than 30 eligible responses.")

            with st.container(border=True):
                st.subheader("Monthly summary table", icon=":material/calendar_month:")
                show_m = monthly_df[["month_label", "responses", "cumulative_responses", "eligible_responses", "ai_users", "adoption_pct"]].copy()
                st.dataframe(
                    show_m,
                    hide_index=True,
                    width="stretch",
                    alt="Monthly response volume, cumulative total, eligible denominator, AI user count, and adoption rate.",
                    column_config={
                        "month_label": st.column_config.TextColumn("Month"),
                        "responses": st.column_config.NumberColumn("Monthly rows", format="%d"),
                        "cumulative_responses": st.column_config.NumberColumn("Cumulative", format="%d"),
                        "eligible_responses": st.column_config.NumberColumn("Eligible", format="%d"),
                        "ai_users": st.column_config.NumberColumn("AI users", format="%d"),
                        "adoption_pct": st.column_config.NumberColumn("Adoption %", format="%.1f%%"),
                    },
                )

        with st.container(border=True):
            st.subheader("Cleaned record sample & CSV export", icon=":material/table_view:")
            export_cols = [c for c in COLUMNS if c in filtered_df.columns]
            st.caption(
                f"Showing up to 50 cleaned records in the browser (filtered total: {len(filtered_df):,})."
            )
            st.dataframe(
                filtered_df[export_cols].head(50),
                hide_index=True,
                width="stretch",
                alt="Preview of up to 50 cleaned survey records.",
            )
            st.download_button(
                "Download filtered cleaned CSV",
                data=filtered_df[export_cols].to_csv(index=False).encode("utf-8"),
                file_name=f"genai_lens_{bundle.source_type}_cleaned_filtered.csv",
                mime="text/csv",
                icon=":material/download:",
            )
