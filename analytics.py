"""Statistical summaries, filtering, aggregations, and dynamic insights for CHRIST GenAI Lens."""

from __future__ import annotations

from datetime import date

import pandas as pd

from survey import (
    ALL_TOOLS,
    FREQUENCIES,
    PROGRAMMES,
    PURPOSES,
    TOOLS,
    USER_FREQUENCIES,
    VERIFICATION,
)


def apply_filters(
    df: pd.DataFrame,
    programmes: list[str] | None = None,
    frequencies: list[str] | None = None,
    tools: list[str] | None = None,
    purposes: list[str] | None = None,
    verifications: list[str] | None = None,
    date_range: tuple[date, date] | None = None,
) -> pd.DataFrame:
    """Apply global interactive filters to cleaned data. Empty selections mean 'All'."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)
    if programmes:
        mask &= df["programme"].isin(programmes)
    if frequencies:
        mask &= df["frequency"].isin(frequencies)
    if tools:
        mask &= df["tool"].isin(tools)
    if purposes:
        mask &= df["purpose"].isin(purposes)
    if verifications:
        mask &= df["verification"].isin(verifications)

    if date_range is not None and len(date_range) == 2:
        start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        # Keep valid dates inside the window; include invalid-date rows only when full domain is active
        # unless user specifically narrows date range.
        valid_dates = df["date_clean"]
        in_window = valid_dates.notna() & (valid_dates >= start_dt) & (valid_dates <= end_dt)
        min_avail = valid_dates.min()
        max_avail = valid_dates.max()
        full_span = (
            pd.notna(min_avail)
            and pd.notna(max_avail)
            and start_dt <= min_avail
            and end_dt >= max_avail
        )
        if full_span:
            mask &= in_window | valid_dates.isna()
        else:
            mask &= in_window

    return df.loc[mask].copy()


def is_tool_filter_excluding_nonusers(selected_tools: list[str] | None) -> bool:
    """Return True if an active tool selection omits the non-user category 'None'."""
    return bool(selected_tools) and ("None" not in selected_tools)


def compute_kpis(
    df: pd.DataFrame,
    raw_count: int,
    cleaned_count: int,
    tool_filter_excludes_nonusers: bool = False,
) -> dict:
    """Compute core KPIs and explicit denominators dynamically from filtered cleaned records."""
    filtered_rows = len(df)
    if filtered_rows == 0:
        return {
            "raw_rows": raw_count,
            "cleaned_rows": cleaned_count,
            "filtered_rows": 0,
            "eligible_rows": 0,
            "excluded_unknown_freq": 0,
            "ai_users": 0,
            "non_users": 0,
            "adoption_rate": None,
            "daily_users": 0,
            "daily_rate_eligible": None,
            "daily_rate_users": None,
            "mean_usefulness": None,
            "median_usefulness": None,
            "rating_n": 0,
            "regular_verification": None,
            "verification_gap": None,
            "regular_verify_n": 0,
            "verify_n": 0,
            "top_tools": [],
            "top_tool_share": None,
            "top_purpose": None,
            "top_purpose_share": None,
            "tool_n": 0,
            "purpose_n": 0,
            "valid_date_n": 0,
            "excluded_date_n": 0,
            "tool_filter_excludes_nonusers": tool_filter_excludes_nonusers,
        }

    eligible = df[df["is_adoption_eligible"]]
    eligible_rows = len(eligible)
    excluded_unknown_freq = filtered_rows - eligible_rows

    users = eligible[eligible["is_ai_user"]]
    non_users = int((eligible["frequency"] == "Never").sum())
    ai_users = len(users)
    adoption_rate = (100.0 * ai_users / eligible_rows) if eligible_rows else None

    daily_users = int((eligible["frequency"] == "Daily").sum())
    daily_rate_eligible = (100.0 * daily_users / eligible_rows) if eligible_rows else None
    daily_rate_users = (100.0 * daily_users / ai_users) if ai_users else None

    valid_ratings = users.loc[users["is_rating_valid"], "usefulness"].dropna()
    rating_n = len(valid_ratings)
    mean_usefulness = float(valid_ratings.mean()) if rating_n else None
    median_usefulness = float(valid_ratings.median()) if rating_n else None

    valid_verify = users[users["is_verification_valid"]]
    verify_n = len(valid_verify)
    regular_verify_n = int(valid_verify["verification"].isin(["Always", "Often"]).sum())
    regular_verification = (100.0 * regular_verify_n / verify_n) if verify_n else None
    verification_gap = (100.0 - regular_verification) if regular_verification is not None else None

    valid_tools = users[users["is_tool_valid"]]
    tool_n = len(valid_tools)
    tool_counts = valid_tools["tool"].value_counts()
    top_tools = tool_counts[tool_counts == tool_counts.max()].index.tolist() if tool_n else []
    top_tool_share = (100.0 * float(tool_counts.iloc[0]) / tool_n) if tool_n else None

    valid_purposes = users[users["is_purpose_valid"]]
    purpose_n = len(valid_purposes)
    purpose_counts = valid_purposes["purpose"].value_counts()
    top_purpose = str(purpose_counts.index[0]) if purpose_n else None
    top_purpose_share = (100.0 * float(purpose_counts.iloc[0]) / purpose_n) if purpose_n else None

    valid_date_n = int(df["is_date_valid"].sum())
    excluded_date_n = filtered_rows - valid_date_n

    return {
        "raw_rows": raw_count,
        "cleaned_rows": cleaned_count,
        "filtered_rows": filtered_rows,
        "eligible_rows": eligible_rows,
        "excluded_unknown_freq": excluded_unknown_freq,
        "ai_users": ai_users,
        "non_users": non_users,
        "adoption_rate": adoption_rate,
        "daily_users": daily_users,
        "daily_rate_eligible": daily_rate_eligible,
        "daily_rate_users": daily_rate_users,
        "mean_usefulness": mean_usefulness,
        "median_usefulness": median_usefulness,
        "rating_n": rating_n,
        "regular_verification": regular_verification,
        "verification_gap": verification_gap,
        "regular_verify_n": regular_verify_n,
        "verify_n": verify_n,
        "top_tools": top_tools,
        "top_tool_share": top_tool_share,
        "top_purpose": top_purpose,
        "top_purpose_share": top_purpose_share,
        "tool_n": tool_n,
        "purpose_n": purpose_n,
        "valid_date_n": valid_date_n,
        "excluded_date_n": excluded_date_n,
        "tool_filter_excludes_nonusers": tool_filter_excludes_nonusers,
    }


def compute_monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly response counts, cumulative totals, and adoption rates."""
    valid = df[df["is_date_valid"]].copy()
    if valid.empty:
        return pd.DataFrame(
            columns=[
                "month",
                "month_label",
                "responses",
                "cumulative_responses",
                "eligible_responses",
                "ai_users",
                "adoption_pct",
                "is_partial_month",
            ]
        )

    valid["month_period"] = valid["date_clean"].dt.to_period("M")
    max_date = valid["date_clean"].max()
    last_period = max_date.to_period("M")
    last_month_days = max_date.days_in_month
    final_is_partial = max_date.day < last_month_days

    grouped = (
        valid.groupby("month_period", sort=True)
        .agg(
            responses=("response_id", "size"),
            eligible_responses=("is_adoption_eligible", "sum"),
            ai_users=("is_ai_user", "sum"),
        )
        .reset_index()
    )
    grouped["month"] = grouped["month_period"].dt.to_timestamp()
    grouped["is_partial_month"] = (grouped["month_period"] == last_period) & final_is_partial
    grouped["month_label"] = grouped.apply(
        lambda r: (
            f"{r['month'].strftime('%b %Y')} (partial, ≤{max_date.strftime('%d %b')})"
            if r["is_partial_month"]
            else r["month"].strftime("%b %Y")
        ),
        axis=1,
    )
    grouped["cumulative_responses"] = grouped["responses"].cumsum()
    grouped["adoption_pct"] = grouped.apply(
        lambda r: (100.0 * r["ai_users"] / r["eligible_responses"]) if r["eligible_responses"] > 0 else None,
        axis=1,
    )
    return grouped.drop(columns=["month_period"])


def compute_tool_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Compute valid AI-user counts and percentages per tool, ranked descending."""
    users = df[df["is_ai_user"] & df["is_tool_valid"]]
    if users.empty:
        return pd.DataFrame(columns=["tool", "count", "share_pct"])
    vc = users["tool"].value_counts()
    total = int(vc.sum())
    out = vc.rename_axis("tool").reset_index(name="count")
    out["share_pct"] = 100.0 * out["count"] / total
    return out


def compute_purpose_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Compute valid AI-user counts and percentages per academic purpose, ranked descending."""
    users = df[df["is_ai_user"] & df["is_purpose_valid"]]
    if users.empty:
        return pd.DataFrame(columns=["purpose", "count", "share_pct"])
    vc = users["purpose"].value_counts()
    total = int(vc.sum())
    out = vc.rename_axis("purpose").reset_index(name="count")
    out["share_pct"] = 100.0 * out["count"] / total
    return out


def compute_frequency_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ordered usage frequency counts and shares among eligible records."""
    eligible = df[df["is_adoption_eligible"]]
    if eligible.empty:
        return pd.DataFrame(columns=["frequency", "count", "share_pct"])
    vc = eligible["frequency"].value_counts().reindex(FREQUENCIES, fill_value=0)
    total = int(vc.sum())
    out = vc.rename_axis("frequency").reset_index(name="count")
    out["share_pct"] = (100.0 * out["count"] / total) if total else 0.0
    return out


def compute_verification_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ordered verification habit counts and shares among valid AI users."""
    users = df[df["is_ai_user"] & df["is_verification_valid"]]
    if users.empty:
        return pd.DataFrame(columns=["verification", "count", "share_pct"])
    vc = users["verification"].value_counts().reindex(VERIFICATION, fill_value=0)
    total = int(vc.sum())
    out = vc.rename_axis("verification").reset_index(name="count")
    out["share_pct"] = (100.0 * out["count"] / total) if total else 0.0
    return out


def compute_programme_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute programme-level participation, adoption %, daily %, and mean usefulness."""
    valid_prog = df[df["is_programme_valid"]].copy()
    if valid_prog.empty:
        return pd.DataFrame(
            columns=[
                "programme",
                "total_records",
                "eligible_records",
                "ai_users",
                "non_users",
                "adoption_pct",
                "daily_pct",
                "mean_usefulness",
                "regular_verify_pct",
            ]
        )

    rows = []
    for prog, grp in valid_prog.groupby("programme"):
        elig = grp[grp["is_adoption_eligible"]]
        users = elig[elig["is_ai_user"]]
        ratings = users.loc[users["is_rating_valid"], "usefulness"].dropna()
        ver = users[users["is_verification_valid"]]
        elig_n = len(elig)
        users_n = len(users)
        rows.append(
            {
                "programme": prog,
                "total_records": len(grp),
                "eligible_records": elig_n,
                "ai_users": users_n,
                "non_users": int((elig["frequency"] == "Never").sum()),
                "adoption_pct": (100.0 * users_n / elig_n) if elig_n else None,
                "daily_pct": (100.0 * int((elig["frequency"] == "Daily").sum()) / elig_n) if elig_n else None,
                "mean_usefulness": float(ratings.mean()) if len(ratings) else None,
                "regular_verify_pct": (
                    100.0 * int(ver["verification"].isin(["Always", "Often"]).sum()) / len(ver)
                )
                if len(ver)
                else None,
            }
        )
    out = pd.DataFrame(rows).sort_values(
        by=["adoption_pct", "total_records"], ascending=[False, False], na_position="last"
    )
    return out.reset_index(drop=True)


def compute_programme_tool_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Compute row-normalized programme x preferred tool shares (%) and valid row counts."""
    sub = df[df["is_programme_valid"] & df["is_ai_user"] & df["is_tool_valid"]]
    if sub.empty:
        return pd.DataFrame(), pd.Series(dtype=int)

    ct = pd.crosstab(sub["programme"], sub["tool"])
    ordered_tools = [t for t in TOOLS if t in ct.columns]
    ct = ct.reindex(columns=ordered_tools, fill_value=0)
    row_totals = ct.sum(axis=1)
    ct = ct.loc[row_totals.sort_values(ascending=False).index]
    row_totals = row_totals.loc[ct.index]
    pct = ct.div(row_totals, axis=0) * 100.0
    return pct, row_totals


def compute_purpose_by_programme(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Compute programme x academic purpose raw counts, row-normalized %, and row totals."""
    sub = df[df["is_programme_valid"] & df["is_ai_user"] & df["is_purpose_valid"]]
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=int)

    ct = pd.crosstab(sub["programme"], sub["purpose"])
    ordered_purposes = [p for p in PURPOSES if p in ct.columns]
    ct = ct.reindex(columns=ordered_purposes, fill_value=0)
    row_totals = ct.sum(axis=1)
    ct = ct.loc[row_totals.sort_values(ascending=False).index]
    row_totals = row_totals.loc[ct.index]
    pct = ct.div(row_totals, axis=0) * 100.0
    return ct, pct, row_totals


def compute_usefulness_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute frequency-grouped usefulness describe() stats and 1-5 rating distribution."""
    users = df[df["is_ai_user"] & df["is_rating_valid"]].copy()
    if users.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["rating", "count", "share_pct"])

    users["rating_num"] = users["usefulness"].astype(float)
    ordered_freqs = [f for f in USER_FREQUENCIES if f in users["frequency"].unique()]
    stats_rows = []
    for freq in ordered_freqs:
        vals = users.loc[users["frequency"] == freq, "rating_num"]
        desc = vals.describe()
        stats_rows.append(
            {
                "Frequency": freq,
                "N": int(desc["count"]),
                "Mean": round(float(desc["mean"]), 2),
                "Std dev": round(float(desc["std"]), 2) if pd.notna(desc["std"]) else 0.0,
                "Median": round(float(desc["50%"]), 2),
                "IQR": round(float(desc["75%"] - desc["25%"]), 2),
                "Min": int(desc["min"]),
                "Max": int(desc["max"]),
            }
        )

    dist = users["usefulness"].astype(int).value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    total_r = int(dist.sum())
    dist_df = dist.rename_axis("rating").reset_index(name="count")
    dist_df["share_pct"] = (100.0 * dist_df["count"] / total_r) if total_r else 0.0
    return pd.DataFrame(stats_rows), dist_df


def compute_verification_by_dimension(df: pd.DataFrame, by: str = "tool") -> tuple[pd.DataFrame, pd.Series]:
    """Compute row-normalized verification habits by preferred tool, usage frequency, or purpose."""
    users = df[df["is_ai_user"] & df["is_verification_valid"]].copy()
    if by == "tool":
        users = users[users["is_tool_valid"]]
        order = [t for t in TOOLS if t in users["tool"].unique()]
        col = "tool"
    elif by == "purpose":
        users = users[users["is_purpose_valid"]]
        order = [p for p in PURPOSES if p in users["purpose"].unique()]
        col = "purpose"
    else:
        order = [f for f in USER_FREQUENCIES if f in users["frequency"].unique()]
        col = "frequency"

    if users.empty or not order:
        return pd.DataFrame(), pd.Series(dtype=int)

    ct = pd.crosstab(users[col], users["verification"])
    ct = ct.reindex(index=order, columns=VERIFICATION, fill_value=0)
    row_totals = ct.sum(axis=1)
    ct = ct.loc[row_totals > 0]
    row_totals = row_totals.loc[ct.index]
    pct = ct.div(row_totals, axis=0) * 100.0
    return pct, row_totals


def generate_overview_insights(kpis: dict, df: pd.DataFrame, source_type: str) -> list[str]:
    """Build concise, non-hardcoded insights computed directly from filtered metrics."""
    if kpis["filtered_rows"] == 0:
        return ["No records match the current filter selection."]

    prefix = "Simulated dataset" if source_type == "simulated" else "Live survey"
    insights: list[str] = []

    if kpis["adoption_rate"] is not None:
        scope = "within filtered eligible records" if kpis["tool_filter_excludes_nonusers"] else "of eligible responses"
        insights.append(
            f"**AI adoption ({prefix}):** {kpis['adoption_rate']:.1f}% {scope} "
            f"({kpis['ai_users']:,} of {kpis['eligible_rows']:,}) use generative AI."
        )

    if kpis["top_tools"]:
        joined = ", ".join(kpis["top_tools"])
        insights.append(
            f"**Most preferred tool:** {joined} ({kpis['top_tool_share']:.1f}% of {kpis['tool_n']:,} valid AI users)."
        )

    if kpis["mean_usefulness"] is not None:
        insights.append(
            f"**Perceived usefulness:** Mean {kpis['mean_usefulness']:.2f} / 5 "
            f"(median {kpis['median_usefulness']:.1f}, N = {kpis['rating_n']:,} rated users)."
        )

    if kpis["regular_verification"] is not None:
        insights.append(
            f"**Answer verification:** {kpis['regular_verification']:.1f}% verify Always or Often; "
            f"{kpis['verification_gap']:.1f}% verify Sometimes, Rarely, or Never (N = {kpis['verify_n']:,})."
        )

    if kpis["excluded_unknown_freq"] > 0 or kpis["excluded_date_n"] > 0:
        insights.append(
            f"**Data notes:** {kpis['excluded_unknown_freq']:,} unknown-frequency row(s) excluded from adoption; "
            f"{kpis['excluded_date_n']:,} invalid/missing-date row(s) excluded from date charts."
        )

    return insights


def generate_conclusions(
    kpis: dict,
    df: pd.DataFrame,
    source_type: str,
) -> dict:
    """Compute structured dynamic findings and practical recommendations from filtered data."""
    n_filt = kpis["filtered_rows"]
    if n_filt == 0:
        return {
            "status": "empty",
            "findings": [],
            "recommendations": [],
            "small_sample_warning": "No records match the current filters.",
        }

    is_small = n_filt < 30
    warning_msg = None
    if is_small:
        warning_msg = (
            f"Small sample note: only N = {n_filt:,} record(s) match the current filters, "
            "so percentages may change noticeably as new responses arrive."
        )

    prog_df = compute_programme_summary(df)
    freq_stats, _ = compute_usefulness_stats(df)
    ver_by_tool, _ = compute_verification_by_dimension(df, by="tool")

    findings: list[str] = []
    source_tag = (
        "In the simulated 40,000-row sample dataset (illustrative data, not real campus results)"
        if source_type == "simulated"
        else f"Among {n_filt:,} voluntary live survey response(s)"
    )

    if kpis["adoption_rate"] is not None:
        if kpis["tool_filter_excludes_nonusers"]:
            findings.append(
                f"{source_tag}, {kpis['ai_users']:,} AI-user records match the selected tool filter "
                "(non-users are omitted when filtering by active tools)."
            )
        else:
            findings.append(
                f"{source_tag}, **{kpis['adoption_rate']:.1f}%** ({kpis['ai_users']:,} of {kpis['eligible_rows']:,} eligible) "
                f"use generative AI tools, with **{kpis['daily_rate_eligible']:.1f}%** using them daily."
            )

    if not prog_df.empty and len(prog_df[prog_df["adoption_pct"].notna()]) >= 2 and not kpis["tool_filter_excludes_nonusers"]:
        valid_p = prog_df[prog_df["adoption_pct"].notna()]
        top_p = valid_p.iloc[0]
        bot_p = valid_p.iloc[-1]
        findings.append(
            f"Across programmes, **{top_p['programme']}** shows the highest adoption rate "
            f"({top_p['adoption_pct']:.1f}%, N={int(top_p['eligible_records']):,}) and **{bot_p['programme']}** "
            f"shows the lowest ({bot_p['adoption_pct']:.1f}%, N={int(bot_p['eligible_records']):,})."
        )

    if kpis["top_tools"] and kpis["top_purpose"]:
        findings.append(
            f"**{', '.join(kpis['top_tools'])}** is the top tool ({kpis['top_tool_share']:.1f}% of valid AI users), "
            f"and **{kpis['top_purpose']}** is the most common purpose ({kpis['top_purpose_share']:.1f}%)."
        )

    if not freq_stats.empty and len(freq_stats) >= 2:
        first_row = freq_stats.iloc[0]
        last_row = freq_stats.iloc[-1]
        findings.append(
            f"Usefulness averages **{kpis['mean_usefulness']:.2f} / 5** overall: **{first_row['Frequency']}** users "
            f"average **{first_row['Mean']:.2f}** (N={first_row['N']:,}) versus **{last_row['Mean']:.2f}** for "
            f"**{last_row['Frequency']}** users (N={last_row['N']:,})."
        )
    elif kpis["mean_usefulness"] is not None:
        findings.append(
            f"Mean perceived usefulness is **{kpis['mean_usefulness']:.2f} / 5** "
            f"(median {kpis['median_usefulness']:.1f}, N={kpis['rating_n']:,})."
        )

    if kpis["regular_verification"] is not None:
        findings.append(
            f"**{kpis['regular_verification']:.1f}%** of valid AI users verify answers Always or Often, while "
            f"**{kpis['verification_gap']:.1f}%** verify Sometimes, Rarely, or Never."
        )

    if not ver_by_tool.empty and len(ver_by_tool) >= 2:
        reg_share = ver_by_tool.get("Always", 0) + ver_by_tool.get("Often", 0)
        best_tool = reg_share.idxmax()
        low_tool = reg_share.idxmin()
        findings.append(
            f"Regular verification is highest among **{best_tool}** users ({reg_share.loc[best_tool]:.1f}%) "
            f"and lowest among **{low_tool}** users ({reg_share.loc[low_tool]:.1f}%)."
        )

    recommendations = []
    if kpis["ai_users"] == 0:
        recommendations.append(
            "Current selection has only non-users; share clear guidelines on responsible AI use for academic work."
        )
    else:
        if kpis["verification_gap"] is not None and kpis["verification_gap"] >= 40:
            recommendations.append(
                f"Since {kpis['verification_gap']:.1f}% of AI users do not verify answers regularly, students should cross-check outputs with textbooks, documentation, and test runs."
            )
        else:
            recommendations.append(
                "Continue encouraging regular answer verification and citation checks before using AI output in coursework."
            )

        if kpis["top_purpose"] == "Coding / debugging":
            recommendations.append(
                "With Coding / debugging leading usage, pair AI code suggestions with unit tests and manual code understanding."
            )
        elif kpis["top_purpose"] in ("Research / writing", "Assignments"):
            recommendations.append(
                f"With {kpis['top_purpose']} leading usage, verify facts, definitions, and references against trusted academic sources."
            )
        else:
            recommendations.append(
                "Use generative AI for concept explanations and practice questions rather than copying final answers directly."
            )

        recommendations.append(
            "Follow course-specific faculty rules regarding disclosure and permissible AI assistance."
        )

    return {
        "status": "ok",
        "findings": findings,
        "recommendations": recommendations,
        "small_sample_warning": warning_msg,
    }
