"""Pure, idempotent Pandas data-cleaning and quality-audit pipeline for CHRIST GenAI Lens."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from survey import (
    ALL_PURPOSES,
    ALL_TOOLS,
    ALL_VERIFICATION,
    COLUMNS,
    FREQUENCIES,
    LEGACY_COLUMNS,
    PROGRAMMES,
    PURPOSES,
    TOOLS,
    USER_FREQUENCIES,
    VERIFICATION,
)

IST = ZoneInfo("Asia/Kolkata")
SIMULATED_START_DATE = date(2026, 1, 1)
SIMULATED_END_DATE = date(2026, 11, 26)
LIVE_MIN_DATE = date(2025, 1, 1)

CANONICAL_MAPS = {
    "programme": {val.lower(): val for val in PROGRAMMES},
    "tool": {val.lower(): val for val in ALL_TOOLS},
    "purpose": {val.lower(): val for val in ALL_PURPOSES},
    "frequency": {val.lower(): val for val in FREQUENCIES},
    "verification": {val.lower(): val for val in ALL_VERIFICATION},
}
CATEGORICAL_COLS = ["programme", "tool", "purpose", "frequency", "verification"]


@dataclass
class CleaningResult:
    """Container holding immutable raw view, cleaned records, quarantined records, and audits."""

    source_type: str
    raw_df: pd.DataFrame
    clean_df: pd.DataFrame
    quarantined_df: pd.DataFrame
    quality_summary: dict
    anomaly_breakdown: pd.DataFrame
    before_after: pd.DataFrame
    missingness_table: pd.DataFrame
    anomaly_examples: dict[str, pd.DataFrame]
    cleaning_log: list[dict[str, str | int]]


def _empty_clean_frame() -> pd.DataFrame:
    cols = [
        *COLUMNS,
        "date_clean",
        "is_date_valid",
        "is_programme_valid",
        "is_adoption_eligible",
        "is_ai_user",
        "is_rating_valid",
        "is_verification_valid",
        "is_tool_valid",
        "is_purpose_valid",
        "is_partial_record",
        "has_native_id",
    ]
    df = pd.DataFrame(columns=cols)
    df["date_clean"] = pd.to_datetime(df["date_clean"])
    df["usefulness"] = pd.Series(dtype="Int64")
    for flag in [
        "is_date_valid",
        "is_programme_valid",
        "is_adoption_eligible",
        "is_ai_user",
        "is_rating_valid",
        "is_verification_valid",
        "is_tool_valid",
        "is_purpose_valid",
        "is_partial_record",
        "has_native_id",
    ]:
        df[flag] = pd.Series(dtype=bool)
    return df


def _parse_dates_explicit(series: pd.Series, min_date: date, max_date: date) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Parse strictly ISO YYYY-MM-DD, DD-MM-YYYY, and YYYY/MM/DD without guessing ambiguous formats."""
    s = series.astype(str).str.strip()
    iso_mask = s.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    dmy_mask = s.str.match(r"^\d{2}-\d{2}-\d{4}$", na=False)
    ymd_slash_mask = s.str.match(r"^\d{4}/\d{2}/\d{2}$", na=False)

    parsed_iso = pd.to_datetime(s.where(iso_mask), format="%Y-%m-%d", errors="coerce")
    parsed_dmy = pd.to_datetime(s.where(dmy_mask), format="%d-%m-%Y", errors="coerce")
    parsed_ymd = pd.to_datetime(s.where(ymd_slash_mask), format="%Y/%m/%d", errors="coerce")

    parsed = parsed_iso.fillna(parsed_dmy).fillna(parsed_ymd)

    min_ts = pd.Timestamp(min_date)
    max_ts = pd.Timestamp(max_date)
    in_range = parsed.notna() & (parsed >= min_ts) & (parsed <= max_ts)

    mixed_normalized = (dmy_mask | ymd_slash_mask) & in_range
    invalid_or_out_of_range = (s != "") & (~in_range)
    valid_dates = parsed.where(in_range, pd.NaT)
    return valid_dates, mixed_normalized, invalid_or_out_of_range


def _normalize_categorical(series: pd.Series, col: str) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Normalize whitespace/case and map canonical categories; retain unknowns as 'Unknown'."""
    raw = series.astype(str)
    stripped = raw.str.strip()
    lowered = stripped.str.lower()
    mapping = CANONICAL_MAPS[col]

    mapped = lowered.map(mapping)
    is_blank = stripped == ""
    is_already_unknown = lowered == "unknown"
    is_canonical = mapped.notna()
    is_unknown = (~is_blank) & (~is_canonical) & (~is_already_unknown)

    clean = pd.Series("", index=raw.index, dtype="object")
    clean = clean.where(~is_canonical, mapped)
    clean = clean.where(~(is_unknown | is_already_unknown), "Unknown")

    normalized_change = is_canonical & (raw != mapped)
    return clean, normalized_change, is_unknown, is_blank


def _parse_usefulness(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Validate usefulness ratings strictly as integers 1-5 without clipping or imputation."""
    stripped = series.astype(str).str.strip()
    is_blank = stripped == ""
    # Accept exact integer strings '1'..'5' or cleanly formatted '1.0'..'5.0'
    numeric = pd.to_numeric(stripped.where(~is_blank), errors="coerce")
    is_int_1_to_5 = numeric.notna() & (numeric % 1 == 0) & (numeric >= 1) & (numeric <= 5)

    clean_rating = pd.Series(pd.NA, index=series.index, dtype="Int64")
    clean_rating.loc[is_int_1_to_5] = numeric.loc[is_int_1_to_5].astype("Int64")

    invalid_rating = (~is_blank) & (~is_int_1_to_5)
    return clean_rating, invalid_rating, is_blank


def clean_survey_dataframe(
    raw_df: pd.DataFrame,
    source_type: str = "simulated",
    max_valid_date: date | None = None,
) -> CleaningResult:
    """Run deterministic, idempotent cleaning and anomaly auditing on a survey DataFrame."""
    if raw_df is None:
        raw_df = pd.DataFrame(columns=COLUMNS)

    raw = raw_df.copy()
    has_native_id = "response_id" in raw.columns
    expected_min_cols = set(LEGACY_COLUMNS)
    missing_cols = sorted(expected_min_cols - set(raw.columns))
    if missing_cols:
        raise ValueError(f"Malformed schema; missing required columns: {', '.join(missing_cols)}")

    # Coerce raw values to clean strings while keeping literal 'None' intact
    for col in raw.columns:
        col_ser = raw[col]
        raw[col] = col_ser.astype("object").where(col_ser.notna(), "").astype(str)

    if not has_native_id:
        raw_with_id = raw.copy()
        raw_with_id.insert(
            0,
            "response_id",
            [f"LEGACY-{idx + 1:05d}" for idx in range(len(raw_with_id))],
        )
    else:
        raw_with_id = raw.copy()

    # Keep only canonical columns in canonical order if extra internal cols were passed on re-clean
    raw_view = raw_with_id[COLUMNS].copy()
    raw_count = len(raw_view)

    if max_valid_date is None:
        if source_type == "simulated":
            min_date, max_date = SIMULATED_START_DATE, SIMULATED_END_DATE
        else:
            min_date = LIVE_MIN_DATE
            max_date = datetime.now(IST).date()
    else:
        min_date = SIMULATED_START_DATE if source_type == "simulated" else LIVE_MIN_DATE
        max_date = max_valid_date

    if raw_count == 0:
        empty_clean = _empty_clean_frame()
        empty_q = pd.DataFrame(columns=[*COLUMNS, "quarantine_reason"])
        summary = {
            "raw_rows": 0,
            "clean_rows": 0,
            "quarantined_rows": 0,
            "exact_duplicates_removed": 0,
            "conflicting_ids_quarantined": 0,
            "contradictory_quarantined": 0,
            "retained_partial_rows": 0,
            "unique_anomalous_rows": 0,
            "raw_rows_affected": 0,
            "anomalous_pct": 0.0,
            "structural_blanks": 0,
            "unexpected_missing_cells": 0,
            "unexpected_missing_rows": 0,
            "whitespace_case_normalized_rows": 0,
            "whitespace_case_normalized_cells": 0,
            "mixed_dates_normalized": 0,
            "invalid_or_future_dates": 0,
            "invalid_ratings": 0,
            "unknown_programmes": 0,
            "unknown_other_categories": 0,
            "contradictory_usage": 0,
            "missing_response_ids": 0,
            "changes_applied": 0,
            "has_native_id": has_native_id,
        }
        empty_breakdown = pd.DataFrame(
            columns=[
                "Anomaly category",
                "Affected rows",
                "Remaining after clean",
                "Affected cells",
                "Action taken",
                "Retained?",
            ]
        )
        empty_ba = pd.DataFrame(columns=["Metric", "Raw dataset", "Cleaned dataset", "Notes"])
        empty_miss = pd.DataFrame(columns=["Field", "Unexpected missing", "Structural blank (non-user)", "Valid populated"])
        return CleaningResult(
            source_type=source_type,
            raw_df=raw_view,
            clean_df=empty_clean,
            quarantined_df=empty_q,
            quality_summary=summary,
            anomaly_breakdown=empty_breakdown,
            before_after=empty_ba,
            missingness_table=empty_miss,
            anomaly_examples={},
            cleaning_log=[],
        )

    # 1. Duplicate and conflicting-ID inspection
    id_series = raw_view["response_id"].str.strip()
    missing_id_mask = (id_series == "") if has_native_id else pd.Series(False, index=raw_view.index)

    if has_native_id:
        non_blank_id = id_series != ""
        exact_dup_mask = non_blank_id & raw_view.duplicated(subset=COLUMNS, keep="first")

        # Identify conflicting duplicate IDs among non-exact-duplicate rows with identical response_id
        remaining = raw_view[~exact_dup_mask & non_blank_id]
        id_counts = remaining["response_id"].value_counts()
        repeated_ids = id_counts[id_counts > 1].index
        if len(repeated_ids) > 0:
            rep_rows = remaining[remaining["response_id"].isin(repeated_ids)]
            distinct_counts = rep_rows.drop_duplicates().groupby("response_id", sort=False).size()
            conflicting_ids = set(distinct_counts[distinct_counts > 1].index)
        else:
            conflicting_ids = set()
        conflict_id_mask = raw_view["response_id"].isin(conflicting_ids) & ~exact_dup_mask
    else:
        # Legacy 7-column files have no native IDs; preserve identical survey responses.
        exact_dup_mask = pd.Series(False, index=raw_view.index)
        conflict_id_mask = pd.Series(False, index=raw_view.index)

    # 2. Evaluate all field-level rules across all raw rows (for accurate auditing),
    #    while tracking non-duplicate rows for clean dataset construction.
    cat_cleaned: dict[str, pd.Series] = {}
    cat_norm_flags: dict[str, pd.Series] = {}
    cat_unknown_flags: dict[str, pd.Series] = {}
    cat_blank_flags: dict[str, pd.Series] = {}

    for col in CATEGORICAL_COLS:
        c_ser, n_flag, u_flag, b_flag = _normalize_categorical(raw_view[col], col)
        cat_cleaned[col] = c_ser
        cat_norm_flags[col] = n_flag
        cat_unknown_flags[col] = u_flag
        cat_blank_flags[col] = b_flag

    date_clean, mixed_date_mask, invalid_date_raw_mask = _parse_dates_explicit(
        raw_view["date"], min_date=min_date, max_date=max_date
    )
    blank_date_mask = raw_view["date"].str.strip() == ""
    # Note: on re-clean of an already-cleaned DF where invalid dates were cleared to '',
    # blank_date_mask is True while invalid_date_raw_mask (non-blank bad date) is False.
    rating_clean, invalid_rating_mask, blank_rating_mask = _parse_usefulness(raw_view["usefulness"])

    # 3. Structural blank vs unexpected missingness & conditional non-user contradictions
    freq_c = cat_cleaned["frequency"]
    tool_c = cat_cleaned["tool"]
    purpose_c = cat_cleaned["purpose"]
    ver_c = cat_cleaned["verification"]

    is_never = freq_c == "Never"
    is_user_freq = freq_c.isin(USER_FREQUENCIES)
    is_freq_missing = freq_c == ""

    # Contradiction A: frequency == 'Never' but non-blank / user values in conditional fields
    contradict_never = is_never & (
        ((tool_c != "None") & (tool_c != ""))
        | ((purpose_c != "Not applicable") & (purpose_c != ""))
        | (~blank_rating_mask)
        | ((ver_c != "Not applicable") & (ver_c != ""))
    )
    # Contradiction B: AI user frequency combined with non-user sentinel values
    contradict_user = is_user_freq & (
        (tool_c == "None") | (purpose_c == "Not applicable") | (ver_c == "Not applicable")
    )
    contradict_mask = contradict_never | contradict_user

    # Legitimate structural blank for usefulness: non-user with consistent Never (or missing freq with non-user sentinel)
    structural_blank_mask = (
        blank_rating_mask
        & is_never
        & (~contradict_never)
    )
    # Unexpected missing usefulness: AI user with blank rating (not invalid string)
    unexpected_missing_rating_mask = blank_rating_mask & is_user_freq

    # Missing fields across all non-duplicate rows
    unexpected_missing_any = (
        cat_blank_flags["programme"]
        | cat_blank_flags["tool"]
        | cat_blank_flags["purpose"]
        | cat_blank_flags["frequency"]
        | cat_blank_flags["verification"]
        | unexpected_missing_rating_mask
    )
    # For date: raw empty date on initial raw CSV vs cleared invalid date; count blank date as missing in raw audit
    unexpected_missing_with_date = unexpected_missing_any | blank_date_mask

    ws_any_mask = pd.Series(False, index=raw_view.index)
    ws_cell_count = 0
    for col in CATEGORICAL_COLS:
        ws_any_mask = ws_any_mask | cat_norm_flags[col]
        ws_cell_count += int(cat_norm_flags[col][~exact_dup_mask].sum())

    unknown_prog_mask = cat_unknown_flags["programme"]
    unknown_other_mask = (
        cat_unknown_flags["tool"]
        | cat_unknown_flags["purpose"]
        | cat_unknown_flags["frequency"]
        | cat_unknown_flags["verification"]
    )

    # Audit masks calculated on deduplicated non-exact-duplicate records to match generator semantics cleanly
    dedup_slice = ~exact_dup_mask
    unique_anomaly_mask = dedup_slice & (
        ws_any_mask
        | unexpected_missing_with_date
        | unknown_prog_mask
        | unknown_other_mask
        | invalid_rating_mask
        | contradict_mask
        | mixed_date_mask
        | invalid_date_raw_mask
        | conflict_id_mask
        | missing_id_mask
    )
    raw_affected_union = exact_dup_mask | unique_anomaly_mask

    # 4. Build quarantined DataFrame (exact duplicates removed + conflicting IDs + contradictory usage)
    quarantine_parts: list[pd.DataFrame] = []
    if exact_dup_mask.any():
        q_dup = raw_view[exact_dup_mask].copy()
        q_dup["quarantine_reason"] = "Exact duplicate row (identical response_id and fields)"
        quarantine_parts.append(q_dup)
    if conflict_id_mask.any():
        q_conf = raw_view[conflict_id_mask].copy()
        q_conf["quarantine_reason"] = "Conflicting duplicate response_id (different field values)"
        quarantine_parts.append(q_conf)
    clean_eligible_for_contradiction = dedup_slice & (~conflict_id_mask) & contradict_mask
    if clean_eligible_for_contradiction.any():
        q_con = raw_view[clean_eligible_for_contradiction].copy()
        q_con["quarantine_reason"] = "Contradictory usage (Never mixed with active AI-user fields or vice versa)"
        quarantine_parts.append(q_con)

    quarantined_df = (
        pd.concat(quarantine_parts, ignore_index=True)
        if quarantine_parts
        else pd.DataFrame(columns=[*COLUMNS, "quarantine_reason"])
    )

    # 5. Build clean DataFrame (keep recoverable partial records; exclude duplicates, conflicting IDs, contradictions)
    keep_mask = dedup_slice & (~conflict_id_mask) & (~contradict_mask)
    clean_df = pd.DataFrame(index=raw_view.index[keep_mask])
    clean_df["response_id"] = raw_view.loc[keep_mask, "response_id"].str.strip()
    clean_df["date"] = date_clean.loc[keep_mask].dt.strftime("%Y-%m-%d").fillna("")
    clean_df["programme"] = cat_cleaned["programme"].loc[keep_mask]
    clean_df["tool"] = cat_cleaned["tool"].loc[keep_mask]
    clean_df["purpose"] = cat_cleaned["purpose"].loc[keep_mask]
    clean_df["frequency"] = cat_cleaned["frequency"].loc[keep_mask]
    clean_df["usefulness"] = rating_clean.loc[keep_mask]
    clean_df["verification"] = cat_cleaned["verification"].loc[keep_mask]

    clean_df["date_clean"] = date_clean.loc[keep_mask]
    clean_df["is_date_valid"] = date_clean.loc[keep_mask].notna()
    clean_df["is_programme_valid"] = clean_df["programme"].isin(PROGRAMMES)
    clean_df["is_adoption_eligible"] = clean_df["frequency"].isin(FREQUENCIES)
    clean_df["is_ai_user"] = clean_df["frequency"].isin(USER_FREQUENCIES)
    clean_df["is_rating_valid"] = clean_df["is_ai_user"] & clean_df["usefulness"].notna()
    clean_df["is_verification_valid"] = clean_df["is_ai_user"] & clean_df["verification"].isin(VERIFICATION)
    clean_df["is_tool_valid"] = clean_df["is_ai_user"] & clean_df["tool"].isin(TOOLS)
    clean_df["is_purpose_valid"] = clean_df["is_ai_user"] & clean_df["purpose"].isin(PURPOSES)

    # Identify retained partial records (any valid record missing at least one expected analytical attribute)
    partial_user = clean_df["is_ai_user"] & (
        (~clean_df["is_date_valid"])
        | (~clean_df["is_programme_valid"])
        | (~clean_df["is_tool_valid"])
        | (~clean_df["is_purpose_valid"])
        | (~clean_df["is_rating_valid"])
        | (~clean_df["is_verification_valid"])
    )
    partial_nonuser = (clean_df["frequency"] == "Never") & (
        (~clean_df["is_date_valid"]) | (~clean_df["is_programme_valid"])
    )
    partial_unknown_freq = ~clean_df["is_adoption_eligible"]
    clean_df["is_partial_record"] = partial_user | partial_nonuser | partial_unknown_freq
    clean_df["has_native_id"] = has_native_id
    clean_df = clean_df.reset_index(drop=True)

    # 6. Compute exact audit counts (no hardcoded constants!)
    exact_dup_count = int(exact_dup_mask.sum())
    conflict_count = int(conflict_id_mask.sum())
    contradict_count = int(clean_eligible_for_contradiction.sum())
    ws_rows = int((ws_any_mask & dedup_slice).sum())
    mixed_date_count = int((mixed_date_mask & dedup_slice).sum())
    invalid_date_count = int((invalid_date_raw_mask & dedup_slice).sum())
    invalid_rating_count = int((invalid_rating_mask & dedup_slice).sum())
    unknown_prog_count = int((unknown_prog_mask & dedup_slice).sum())
    unknown_other_count = int((unknown_other_mask & dedup_slice).sum())
    missing_id_count = int((missing_id_mask & dedup_slice).sum())
    structural_blanks_count = int((structural_blank_mask & dedup_slice).sum())

    # Unexpected missing cell count across non-duplicate rows
    unexpected_missing_cells = (
        int((cat_blank_flags["programme"] & dedup_slice).sum())
        + int((cat_blank_flags["tool"] & dedup_slice).sum())
        + int((cat_blank_flags["purpose"] & dedup_slice).sum())
        + int((cat_blank_flags["frequency"] & dedup_slice).sum())
        + int((cat_blank_flags["verification"] & dedup_slice).sum())
        + int((unexpected_missing_rating_mask & dedup_slice).sum())
        + int((blank_date_mask & dedup_slice).sum())
    )
    unexpected_missing_rows = int((unexpected_missing_with_date & dedup_slice).sum())
    unique_anomalous_rows = int(unique_anomaly_mask.sum())
    raw_rows_affected = int(raw_affected_union.sum())
    retained_partial_rows = int(clean_df["is_partial_record"].sum())

    changes_applied = (
        exact_dup_count
        + conflict_count
        + contradict_count
        + ws_rows
        + mixed_date_count
        + invalid_date_count
        + invalid_rating_count
        + unknown_prog_count
        + unknown_other_count
    )

    quality_summary = {
        "raw_rows": raw_count,
        "clean_rows": len(clean_df),
        "quarantined_rows": len(quarantined_df),
        "exact_duplicates_removed": exact_dup_count,
        "conflicting_ids_quarantined": conflict_count,
        "contradictory_quarantined": contradict_count,
        "retained_partial_rows": retained_partial_rows,
        "unique_anomalous_rows": unique_anomalous_rows,
        "raw_rows_affected": raw_rows_affected,
        "anomalous_pct": (100.0 * raw_rows_affected / raw_count) if raw_count else 0.0,
        "structural_blanks": structural_blanks_count,
        "unexpected_missing_cells": unexpected_missing_cells,
        "unexpected_missing_rows": unexpected_missing_rows,
        "whitespace_case_normalized_rows": ws_rows,
        "whitespace_case_normalized_cells": ws_cell_count,
        "mixed_dates_normalized": mixed_date_count,
        "invalid_or_future_dates": invalid_date_count,
        "invalid_ratings": invalid_rating_count,
        "unknown_programmes": unknown_prog_count,
        "unknown_other_categories": unknown_other_count,
        "contradictory_usage": contradict_count,
        "missing_response_ids": missing_id_count,
        "changes_applied": changes_applied,
        "has_native_id": has_native_id,
    }

    anomaly_rows = [
        {
            "Anomaly category": "Exact duplicate rows",
            "Affected rows": exact_dup_count,
            "Remaining after clean": 0,
            "Affected cells": exact_dup_count * len(COLUMNS),
            "Action taken": "Removed extra copy; retained 1 canonical record",
            "Retained?": "Removed (deduplicated)",
        },
        {
            "Anomaly category": "Whitespace / case variants",
            "Affected rows": ws_rows,
            "Remaining after clean": 0,
            "Affected cells": ws_cell_count,
            "Action taken": "Trimmed & mapped to canonical categories",
            "Retained?": "Normalized & retained",
        },
        {
            "Anomaly category": "Unexpected missing fields",
            "Affected rows": unexpected_missing_rows,
            "Remaining after clean": int((clean_df["is_partial_record"] & ((~clean_df["is_adoption_eligible"]) | (~clean_df["is_programme_valid"]) | (~clean_df["is_tool_valid"]) | (~clean_df["is_purpose_valid"]) | (~clean_df["is_rating_valid"]) | (~clean_df["is_verification_valid"]))).sum()) if unexpected_missing_rows else 0,
            "Affected cells": unexpected_missing_cells,
            "Action taken": "Preserved without imputation; excluded per metric denominator",
            "Retained?": "Retained (partial)",
        },
        {
            "Anomaly category": "Mixed date formats (DD-MM-YYYY / YYYY/MM/DD)",
            "Affected rows": mixed_date_count,
            "Remaining after clean": 0,
            "Affected cells": mixed_date_count,
            "Action taken": "Parsed explicitly & standardized to ISO YYYY-MM-DD",
            "Retained?": "Normalized & retained",
        },
        {
            "Anomaly category": "Invalid usefulness ratings (outside 1–5)",
            "Affected rows": invalid_rating_count,
            "Remaining after clean": 0,
            "Affected cells": invalid_rating_count,
            "Action taken": "Set rating to NA (no clipping/imputation); kept other valid fields",
            "Retained?": "Retained (partial)",
        },
        {
            "Anomaly category": "Contradictory usage records",
            "Affected rows": contradict_count,
            "Remaining after clean": 0,
            "Affected cells": contradict_count,
            "Action taken": "Quarantined; excluded from adoption-dependent analytics",
            "Retained?": "Quarantined",
        },
        {
            "Anomaly category": "Invalid / impossible / future dates",
            "Affected rows": invalid_date_count,
            "Remaining after clean": 0,
            "Affected cells": invalid_date_count,
            "Action taken": "Cleared to NaT; excluded only from temporal views",
            "Retained?": "Retained (partial)",
        },
        {
            "Anomaly category": "Unknown programme labels",
            "Affected rows": unknown_prog_count,
            "Remaining after clean": int((clean_df["programme"] == "Unknown").sum()) if unknown_prog_count else 0,
            "Affected cells": unknown_prog_count,
            "Action taken": "Mapped to 'Unknown' (not 'Other'); excluded from programme views",
            "Retained?": "Retained (partial)",
        },
    ]
    # Recompute exact unfabricated missing count after cleaning (excluding cleared ratings/dates)
    if unexpected_missing_rows > 0:
        still_blank_mask = (
            (clean_df["programme"] == "")
            | (clean_df["tool"] == "")
            | (clean_df["purpose"] == "")
            | (clean_df["frequency"] == "")
            | (clean_df["verification"] == "")
            | (clean_df["is_ai_user"] & (~clean_df["is_rating_valid"]))
        )
        # Note: cleared invalid ratings also have is_rating_valid == False, so subtract invalid_rating_count
        anomaly_rows[2]["Remaining after clean"] = max(0, int(still_blank_mask.sum()) - invalid_rating_count)
    if conflict_count > 0:
        anomaly_rows.append(
            {
                "Anomaly category": "Conflicting duplicate response IDs",
                "Affected rows": conflict_count,
                "Remaining after clean": 0,
                "Affected cells": conflict_count,
                "Action taken": "Quarantined all conflicting rows sharing ID",
                "Retained?": "Quarantined",
            }
        )
    if unknown_other_count > 0:
        anomaly_rows.append(
            {
                "Anomaly category": "Other unknown category values",
                "Affected rows": unknown_other_count,
                "Remaining after clean": unknown_other_count,
                "Affected cells": unknown_other_count,
                "Action taken": "Mapped to 'Unknown' with audit flag",
                "Retained?": "Retained (partial)",
            }
        )
    if missing_id_count > 0:
        anomaly_rows.append(
            {
                "Anomaly category": "Missing response IDs",
                "Affected rows": missing_id_count,
                "Remaining after clean": missing_id_count,
                "Affected cells": missing_id_count,
                "Action taken": "Retained with missing-ID flag; not deduplicated",
                "Retained?": "Retained (partial)",
            }
        )

    anomaly_breakdown = pd.DataFrame(anomaly_rows)

    # Before vs After table
    raw_valid_dates = int((date_clean.notna() & (~mixed_date_mask)).sum())  # strictly valid ISO before normalization
    raw_valid_dates_any_fmt = int(date_clean.notna().sum())
    before_after = pd.DataFrame(
        [
            {
                "Metric": "Total records",
                "Raw dataset": f"{raw_count:,}",
                "Cleaned dataset": f"{len(clean_df):,}",
                "Notes": f"{exact_dup_count:,} duplicates removed; {conflict_count + contradict_count:,} quarantined",
            },
            {
                "Metric": "Exact duplicate rows",
                "Raw dataset": f"{exact_dup_count:,}",
                "Cleaned dataset": "0",
                "Notes": "Deduplicated by exact row + native ID (legacy preserves repeats)",
            },
            {
                "Metric": "Valid ISO-standardized dates",
                "Raw dataset": f"{raw_valid_dates:,} ISO ({raw_valid_dates_any_fmt:,} valid)",
                "Cleaned dataset": f"{int(clean_df['is_date_valid'].sum()):,}",
                "Notes": f"{mixed_date_count:,} mixed formats standardized; {invalid_date_count:,} invalid nulled",
            },
            {
                "Metric": "Canonical programme labels",
                "Raw dataset": f"{int((~cat_blank_flags['programme'] & ~unknown_prog_mask & ~cat_norm_flags['programme']).sum()):,}",
                "Cleaned dataset": f"{int(clean_df['is_programme_valid'].sum()):,}",
                "Notes": f"Trimmed/cased; {unknown_prog_count:,} kept as 'Unknown'",
            },
            {
                "Metric": "Consistent adoption-eligible",
                "Raw dataset": f"{int((~contradict_mask & ~is_freq_missing & ~cat_unknown_flags['frequency']).sum()):,}",
                "Cleaned dataset": f"{int(clean_df['is_adoption_eligible'].sum()):,}",
                "Notes": f"{contradict_count:,} quarantined; {int((~clean_df['is_adoption_eligible']).sum()):,} unknown-freq flagged",
            },
            {
                "Metric": "Valid AI usefulness ratings (1–5)",
                "Raw dataset": f"{int((rating_clean.notna() & is_user_freq & ~contradict_mask).sum()):,}",
                "Cleaned dataset": f"{int(clean_df['is_rating_valid'].sum()):,}",
                "Notes": f"{invalid_rating_count:,} invalid cleared; {structural_blanks_count:,} non-user blanks kept",
            },
        ]
    )

    # Field-level missingness table (separating unexpected blanks vs structural non-user blanks)
    miss_rows = []
    for col in ["date", "programme", "tool", "purpose", "frequency", "usefulness", "verification"]:
        if col == "usefulness":
            unexp = int((unexpected_missing_rating_mask & dedup_slice).sum())
            struct = structural_blanks_count
            valid_pop = int((clean_df["is_rating_valid"]).sum())
        elif col == "date":
            unexp = int((blank_date_mask & dedup_slice).sum())
            struct = 0
            valid_pop = int(clean_df["is_date_valid"].sum())
        else:
            unexp = int((cat_blank_flags[col] & dedup_slice).sum())
            struct = 0
            valid_pop = int((clean_df[col].isin(CANONICAL_MAPS[col].values())).sum())
        miss_rows.append(
            {
                "Field": col,
                "Unexpected missing": unexp,
                "Structural blank (non-user)": struct,
                "Valid populated": valid_pop,
            }
        )
    missingness_table = pd.DataFrame(miss_rows)

    # Anomaly examples dictionary (up to 15 samples per anomaly rule)
    examples_map: dict[str, pd.DataFrame] = {}
    rule_masks = {
        "Exact duplicate rows": exact_dup_mask,
        "Conflicting duplicate IDs": conflict_id_mask,
        "Contradictory usage records": clean_eligible_for_contradiction,
        "Whitespace / case variants": dedup_slice & ws_any_mask,
        "Mixed date formats": dedup_slice & mixed_date_mask,
        "Invalid / future dates": dedup_slice & invalid_date_raw_mask,
        "Invalid usefulness ratings": dedup_slice & invalid_rating_mask,
        "Unknown programme labels": dedup_slice & unknown_prog_mask,
        "Unexpected missing fields": dedup_slice & unexpected_missing_with_date,
    }
    for label, mask in rule_masks.items():
        if mask.any():
            examples_map[label] = raw_view.loc[mask].head(15).copy()

    cleaning_log = [
        {"Step": "1. Load raw CSV", "Detail": f"Loaded {raw_count:,} rows ({'native IDs' if has_native_id else 'legacy 7-col without native IDs'})", "Affected": raw_count},
        {"Step": "2. Deduplication", "Detail": "Removed exact duplicate rows; quarantined conflicting repeated IDs", "Affected": exact_dup_count + conflict_count},
        {"Step": "3. Category normalization", "Detail": "Trimmed whitespace and mapped case variants to canonical values; preserved unknowns as 'Unknown'", "Affected": ws_rows + unknown_prog_count + unknown_other_count},
        {"Step": "4. Date parsing", "Detail": f"Parsed ISO/DMY/YMD formats ({min_date.isoformat()} to {max_date.isoformat()}); nulled invalid/future dates", "Affected": mixed_date_count + invalid_date_count},
        {"Step": "5. Rating validation", "Detail": "Validated 1–5 integer ratings for AI users; cleared invalid ratings without imputation", "Affected": invalid_rating_count},
        {"Step": "6. Conditional consistency", "Detail": "Quarantined contradictory Never/AI-user records; retained structural non-user blanks", "Affected": contradict_count},
        {"Step": "7. Clean dataset ready", "Detail": f"Produced {len(clean_df):,} clean records ({retained_partial_rows:,} partial records retained with explicit flags)", "Affected": len(clean_df)},
    ]

    return CleaningResult(
        source_type=source_type,
        raw_df=raw_view,
        clean_df=clean_df,
        quarantined_df=quarantined_df,
        quality_summary=quality_summary,
        anomaly_breakdown=anomaly_breakdown,
        before_after=before_after,
        missingness_table=missingness_table,
        anomaly_examples=examples_map,
        cleaning_log=cleaning_log,
    )


def load_and_clean_dataset(path: str | Path, source_type: str = "simulated") -> CleaningResult:
    """Read a raw CSV safely from disk and run the cleaning pipeline."""
    file = Path(path)
    if not file.exists() or file.stat().st_size == 0:
        return clean_survey_dataframe(pd.DataFrame(columns=COLUMNS), source_type=source_type)
    raw_df = pd.read_csv(file, keep_default_na=False, dtype=str)
    return clean_survey_dataframe(raw_df, source_type=source_type)
