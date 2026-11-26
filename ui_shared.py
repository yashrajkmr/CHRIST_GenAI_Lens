"""Shared caching, session-state management, global filter bar, and UI chrome helpers."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

import survey
from analytics import apply_filters, compute_kpis, is_tool_filter_excluding_nonusers
from preprocessing import CleaningResult, load_and_clean_dataset
from survey import (
    ALL_PURPOSES,
    ALL_TOOLS,
    ALL_VERIFICATION,
    FREQUENCIES,
    PROGRAMMES,
    SIMULATED,
    read_data,
)

IST = ZoneInfo("Asia/Kolkata")
SOURCE_SIMULATED = "Simulated dataset (40k)"
SOURCE_LIVE = "Live student survey"

FILTER_KEYS = (
    "w_programmes",
    "w_frequencies",
    "w_tools",
    "w_purposes",
    "w_verifications",
    "w_date_range",
)


@st.cache_data(max_entries=6)
def _cached_clean_dataset(
    file_path: str,
    source_type: str,
    mtime_ns: int,
    file_size: int,
) -> CleaningResult:
    """Cache raw read + deterministic Pandas cleaning keyed on file mtime and size."""
    _ = (mtime_ns, file_size)  # Explicitly participate in cache key
    return load_and_clean_dataset(Path(file_path), source_type=source_type)


def get_source_bundle(source_label: str | None = None) -> CleaningResult:
    """Return CleaningResult for the active source, invalidating cleanly when CSV changes."""
    active = source_label or st.session_state.get("data_source", SOURCE_SIMULATED)
    if active == SOURCE_LIVE:
        target = survey.LIVE
        source_type = "live"
    else:
        target = SIMULATED
        source_type = "simulated"

    if target.exists():
        stat = target.stat()
        mtime_ns, size = stat.st_mtime_ns, stat.st_size
    else:
        mtime_ns, size = 0, 0
    return _cached_clean_dataset(str(target), source_type, mtime_ns, size)


def get_live_row_count() -> int:
    """Return raw live response count without caching indefinitely."""
    if not survey.LIVE.exists() or survey.LIVE.stat().st_size == 0:
        return 0
    return len(read_data(path=survey.LIVE))


def init_session_state() -> None:
    """Initialize app-wide session state defaults once per user session."""
    if "data_source" not in st.session_state:
        st.session_state["data_source"] = SOURCE_LIVE if get_live_row_count() > 0 else SOURCE_SIMULATED
    st.session_state.setdefault("w_programmes", [])
    st.session_state.setdefault("w_frequencies", [])
    st.session_state.setdefault("w_tools", [])
    st.session_state.setdefault("w_purposes", [])
    st.session_state.setdefault("w_verifications", [])
    st.session_state.setdefault("filter_domain_source", None)
    st.session_state.setdefault("w_date_range", None)
    st.session_state.setdefault("last_submit_signature", None)
    st.session_state.setdefault("last_submit_receipt", None)


def _date_bounds(clean_df: pd.DataFrame) -> tuple[date, date] | None:
    valid = clean_df.loc[clean_df["is_date_valid"], "date_clean"]
    if valid.empty:
        return None
    return valid.min().date(), valid.max().date()


def sync_date_domain(bundle: CleaningResult) -> tuple[date, date] | None:
    """Reset or clamp date filter whenever switching data source or valid date domain."""
    bounds = _date_bounds(bundle.clean_df)
    current_source = bundle.source_type
    prev_source = st.session_state.get("filter_domain_source")
    current_range = st.session_state.get("w_date_range")

    if bounds is None:
        st.session_state["w_date_range"] = None
        st.session_state["filter_domain_source"] = current_source
        return None

    min_d, max_d = bounds
    if prev_source != current_source or not isinstance(current_range, tuple) or len(current_range) != 2:
        st.session_state["w_date_range"] = (min_d, max_d)
        st.session_state["filter_domain_source"] = current_source
        return bounds

    cur_start, cur_end = current_range
    clamped_start = max(min_d, min(cur_start, max_d))
    clamped_end = min(max_d, max(cur_end, min_d))
    if clamped_start > clamped_end:
        clamped_start, clamped_end = min_d, max_d
    st.session_state["w_date_range"] = (clamped_start, clamped_end)
    return bounds


def reset_all_filters(bounds: tuple[date, date] | None = None) -> None:
    """Callback to reset all global analytics filters cleanly."""
    st.session_state["w_programmes"] = []
    st.session_state["w_frequencies"] = []
    st.session_state["w_tools"] = []
    st.session_state["w_purposes"] = []
    st.session_state["w_verifications"] = []
    if bounds is not None:
        st.session_state["w_date_range"] = bounds


def switch_source_callback(target_source: str) -> None:
    """Callback to switch active data source safely from quick banners."""
    st.session_state["data_source"] = target_source


def render_source_status_banner(bundle: CleaningResult, show_quick_switch: bool = True) -> None:
    """Display clear provenance badge separating simulated 40k dataset from live responses."""
    is_sim = bundle.source_type == "simulated"
    now_ist = datetime.now(IST).strftime("%d %b %Y · %I:%M:%S %p IST")

    with st.container(border=True):
        left, right = st.columns([4, 2], vertical_alignment="center")
        with left:
            if is_sim:
                st.badge("Simulated dataset — 40,000 raw records", icon=":material/science:", color="orange")
                st.caption(
                    f"Synthetic demonstration study (2026-01-01 to 2026-11-26) · "
                    f"{bundle.quality_summary['clean_rows']:,} cleaned from {bundle.quality_summary['raw_rows']:,} raw rows · "
                    "Not real university survey statistics."
                )
            else:
                st.badge("Live student survey · Real-time CSV", icon=":material/check_circle:", color="green")
                st.caption(
                    f"Voluntary anonymous CHRIST responses only · Simulated data excluded · "
                    f"Updated {now_ist}"
                )
        with right:
            if show_quick_switch:
                if is_sim:
                    live_n = get_live_row_count()
                    st.button(
                        f"Switch to live survey ({live_n:,})",
                        key="quick_to_live",
                        icon=":material/assignment:",
                        on_click=switch_source_callback,
                        args=(SOURCE_LIVE,),
                        width="stretch",
                    )
                else:
                    st.button(
                        "Explore simulated 40k dataset",
                        key="quick_to_sim",
                        icon=":material/science:",
                        on_click=switch_source_callback,
                        args=(SOURCE_SIMULATED,),
                        width="stretch",
                    )


def render_global_filter_bar(bundle: CleaningResult) -> tuple[pd.DataFrame, dict]:
    """Render compact, persistent global filters and return (filtered_df, kpis)."""
    bounds = sync_date_domain(bundle)
    clean_df = bundle.clean_df

    with st.container(border=True):
        head_l, head_r = st.columns([5, 1], vertical_alignment="center")
        with head_l:
            st.markdown("**:material/filter_alt: Global filters** &nbsp;*(Leave selections empty to include all records)*")
        with head_r:
            st.button(
                "Reset filters",
                key="reset_filters_btn",
                icon=":material/restart_alt:",
                on_click=reset_all_filters,
                args=(bounds,),
                width="stretch",
            )

        c1, c2, c3, c4 = st.columns(4)
        sel_programmes = c1.multiselect(
            "Programme",
            options=PROGRAMMES,
            key="w_programmes",
            placeholder="All programmes",
            persist_state="session",
        )
        sel_frequencies = c2.multiselect(
            "Usage frequency",
            options=FREQUENCIES,
            key="w_frequencies",
            placeholder="All frequencies",
            persist_state="session",
        )
        sel_tools = c3.multiselect(
            "Preferred tool",
            options=ALL_TOOLS,
            key="w_tools",
            placeholder="All tools (incl. None)",
            persist_state="session",
        )
        if bounds is not None:
            min_d, max_d = bounds
            picked_dates = c4.date_input(
                "Date range",
                min_value=min_d,
                max_value=max_d,
                key="w_date_range",
                format="YYYY-MM-DD",
                persist_state="session",
            )
            if isinstance(picked_dates, tuple) and len(picked_dates) == 2:
                date_range = picked_dates
            elif isinstance(picked_dates, date):
                date_range = (picked_dates, picked_dates)
            else:
                date_range = bounds
        else:
            c4.text_input("Date range", value="No valid dates", disabled=True)
            date_range = None

        adv = st.expander("Additional filters (academic purpose & verification habit)", icon=":material/tune:")
        with adv:
            a1, a2 = st.columns(2)
            sel_purposes = a1.multiselect(
                "Academic purpose",
                options=ALL_PURPOSES,
                key="w_purposes",
                placeholder="All purposes",
                persist_state="session",
            )
            sel_verifications = a2.multiselect(
                "Verification habit",
                options=ALL_VERIFICATION,
                key="w_verifications",
                placeholder="All verification levels",
                persist_state="session",
            )

    filtered_df = apply_filters(
        clean_df,
        programmes=sel_programmes,
        frequencies=sel_frequencies,
        tools=sel_tools,
        purposes=sel_purposes,
        verifications=sel_verifications,
        date_range=date_range,
    )
    tool_excludes_nonusers = is_tool_filter_excluding_nonusers(sel_tools)
    kpis = compute_kpis(
        filtered_df,
        raw_count=bundle.quality_summary["raw_rows"],
        cleaned_count=bundle.quality_summary["clean_rows"],
        tool_filter_excludes_nonusers=tool_excludes_nonusers,
    )

    if tool_excludes_nonusers and kpis["filtered_rows"] > 0:
        st.caption(
            ":material/info: Tool filter active without 'None' — adoption rate below reflects "
            "filtered eligible records, not campus-wide adoption."
        )

    return filtered_df, kpis


def render_kpi_row(kpis: dict) -> None:
    """Render 5 balanced, factual KPI cards with explicit denominators."""
    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Filtered records",
        f"{kpis['filtered_rows']:,}",
        help="Cleaned records matching active filters (excludes exact duplicates and quarantined contradictions).",
        border=True,
        height="stretch",
    )

    adoption_val = f"{kpis['adoption_rate']:.1f}%" if kpis["adoption_rate"] is not None else "N/A"
    adoption_help = (
        f"AI users ({kpis['ai_users']:,}) / eligible records with known usage ({kpis['eligible_rows']:,})."
    )
    if kpis["tool_filter_excludes_nonusers"]:
        adoption_help += " Note: selected tool filter excludes non-users."
    c2.metric(
        "AI adoption" if not kpis["tool_filter_excludes_nonusers"] else "Adoption (filtered)",
        adoption_val,
        help=adoption_help,
        border=True,
        height="stretch",
    )

    use_val = f"{kpis['mean_usefulness']:.2f} / 5" if kpis["mean_usefulness"] is not None else "N/A"
    use_help = (
        f"Mean rating across N = {kpis['rating_n']:,} AI users with valid 1–5 ratings. "
        + (f"Median: {kpis['median_usefulness']:.1f}." if kpis["median_usefulness"] is not None else "")
    )
    c3.metric(
        "Mean usefulness",
        use_val,
        help=use_help,
        border=True,
        height="stretch",
    )

    ver_val = f"{kpis['regular_verification']:.1f}%" if kpis["regular_verification"] is not None else "N/A"
    ver_help = (
        f"AI users verifying Always or Often ({kpis['regular_verify_n']:,} / {kpis['verify_n']:,}). "
        + (f"Verification gap: {kpis['verification_gap']:.1f}%." if kpis["verification_gap"] is not None else "")
    )
    c4.metric(
        "Regular verification",
        ver_val,
        help=ver_help,
        border=True,
        height="stretch",
    )

    daily_val = f"{kpis['daily_rate_eligible']:.1f}%" if kpis["daily_rate_eligible"] is not None else "N/A"
    c5.metric(
        "Daily AI usage",
        daily_val,
        help=f"Daily users ({kpis['daily_users']:,}) / eligible respondents ({kpis['eligible_rows']:,}).",
        border=True,
        height="stretch",
    )

    # Compact denominator strip below KPI row for analytical transparency
    parts = [
        f"**Sample:** {kpis['filtered_rows']:,} filtered of {kpis['cleaned_rows']:,} clean ({kpis['raw_rows']:,} raw)",
        f"**Eligible:** {kpis['eligible_rows']:,} ({kpis['ai_users']:,} users · {kpis['non_users']:,} non-users)",
    ]
    if kpis["median_usefulness"] is not None:
        parts.append(f"**Usefulness:** median {kpis['median_usefulness']:.1f} (N = {kpis['rating_n']:,})")
    if kpis["verification_gap"] is not None:
        parts.append(f"**Verification gap:** {kpis['verification_gap']:.1f}% less regular (N = {kpis['verify_n']:,})")
    st.caption(" &nbsp;|&nbsp; ".join(parts))


def get_filter_summary_text() -> str:
    """Return a concise human-readable summary of active filters."""
    items = []
    if st.session_state.get("w_programmes"):
        items.append("Programme: " + ", ".join(st.session_state["w_programmes"]))
    if st.session_state.get("w_frequencies"):
        items.append("Frequency: " + ", ".join(st.session_state["w_frequencies"]))
    if st.session_state.get("w_tools"):
        items.append("Tool: " + ", ".join(st.session_state["w_tools"]))
    if st.session_state.get("w_purposes"):
        items.append("Purpose: " + ", ".join(st.session_state["w_purposes"]))
    if st.session_state.get("w_verifications"):
        items.append("Verification: " + ", ".join(st.session_state["w_verifications"]))
    dr = st.session_state.get("w_date_range")
    if isinstance(dr, tuple) and len(dr) == 2:
        items.append(f"Dates: {dr[0].isoformat()} to {dr[1].isoformat()}")
    return " · ".join(items) if items else "All records included"
