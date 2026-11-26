"""Storage, validation, and legacy-compatible access for CHRIST GenAI Lens survey data."""

from __future__ import annotations

import csv
import uuid
from datetime import datetime
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
LIVE = DATA / "responses.csv"
SIMULATED = DATA / "genai_lens_40000_raw_v2.csv"
DEMO = SIMULATED  # Backward-compatible alias pointing to the 40k synthetic dataset

LEGACY_COLUMNS = [
    "date",
    "programme",
    "tool",
    "purpose",
    "frequency",
    "usefulness",
    "verification",
]
COLUMNS = ["response_id", *LEGACY_COLUMNS]

PROGRAMMES = ["BCA", "MCA", "BSc", "MSc", "BCom", "MCom", "BBA", "MBA", "Other"]
TOOLS = ["ChatGPT", "Gemini", "Microsoft Copilot", "Claude", "Perplexity", "Other"]
PURPOSES = [
    "Concept learning",
    "Coding / debugging",
    "Exam preparation",
    "Assignments",
    "Research / writing",
    "Other",
]
FREQUENCIES = ["Daily", "Several times a week", "Once a week", "Rarely", "Never"]
USER_FREQUENCIES = ["Daily", "Several times a week", "Once a week", "Rarely"]
VERIFICATION = ["Always", "Often", "Sometimes", "Rarely", "Never"]

ALL_TOOLS = [*TOOLS, "None"]
ALL_PURPOSES = [*PURPOSES, "Not applicable"]
ALL_VERIFICATION = [*VERIFICATION, "Not applicable"]

IST = ZoneInfo("Asia/Kolkata")
lock = Lock()


def _resolve_file(demo: bool = False, path: str | Path | None = None, source: str | None = None) -> Path:
    if path is not None:
        return Path(path)
    if source == "simulated" or (source is None and demo):
        return SIMULATED
    return LIVE


def read_data(
    demo: bool = False,
    path: str | Path | None = None,
    source: str | None = None,
    as_str: bool = False,
) -> pd.DataFrame:
    """Read raw survey or simulated CSV while retaining literal 'None' strings."""
    file = _resolve_file(demo=demo, path=path, source=source)
    with lock:
        if not file.exists() or file.stat().st_size == 0:
            return pd.DataFrame(columns=COLUMNS)
        kwargs: dict = {"keep_default_na": False}
        if as_str:
            kwargs["dtype"] = str
        return pd.read_csv(file, **kwargs)


def _detect_existing_schema(file: Path) -> tuple[bool, int]:
    """Return (is_legacy_7col, existing_data_row_count) for an existing non-empty CSV."""
    with file.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        row_count = sum(1 for _ in reader)
    return header == LEGACY_COLUMNS, row_count


def save_response(
    programme: str,
    tool: str,
    purpose: str,
    frequency: str,
    usefulness: int | str,
    verification: str,
    path: str | Path | None = None,
    response_id: str | None = None,
) -> dict[str, str]:
    """Validate and append one anonymous survey response in a thread-safe CSV write."""
    if programme not in PROGRAMMES or frequency not in FREQUENCIES:
        raise ValueError("Invalid programme or frequency")

    if frequency == "Never":
        tool, purpose, usefulness, verification = "None", "Not applicable", "", "Not applicable"
    else:
        valid_rating = isinstance(usefulness, int) and not isinstance(usefulness, bool) and 1 <= usefulness <= 5
        if (
            tool not in TOOLS
            or purpose not in PURPOSES
            or not valid_rating
            or verification not in VERIFICATION
        ):
            raise ValueError("Invalid survey response")

    file = Path(path) if path is not None else LIVE
    date_str = datetime.now(IST).date().isoformat()
    generated_id = response_id or f"LIVE-{uuid.uuid4().hex[:8].upper()}"

    with lock:
        file.parent.mkdir(parents=True, exist_ok=True)
        exists_nonempty = file.exists() and file.stat().st_size > 0
        if exists_nonempty:
            is_legacy, existing_rows = _detect_existing_schema(file)
        else:
            is_legacy, existing_rows = False, 0

        if is_legacy:
            # Preserve existing 7-column live CSV format without destructive migration.
            row = [date_str, programme, tool, purpose, frequency, usefulness, verification]
            assigned_id = f"LEGACY-{existing_rows + 1:05d}"
            schema_mode = "legacy_7col"
        else:
            row = [generated_id, date_str, programme, tool, purpose, frequency, usefulness, verification]
            assigned_id = generated_id
            schema_mode = "v2_8col"

        with file.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not exists_nonempty:
                writer.writerow(COLUMNS)
            writer.writerow(row)

    return {"response_id": assigned_id, "date": date_str, "schema": schema_mode}


def filter_data(df: pd.DataFrame, programmes: list[str], frequencies: list[str]) -> pd.DataFrame:
    """Filter DataFrame by programme and usage frequency lists."""
    if df.empty:
        return df.copy()
    return df[df["programme"].isin(programmes) & df["frequency"].isin(frequencies)].copy()


def summary(df: pd.DataFrame) -> dict:
    """Compute core KPI summary dictionary compatible with unit tests and simple callers."""
    if df.empty:
        return {
            "total": 0,
            "users": 0,
            "adoption": None,
            "usefulness": None,
            "verification": None,
            "top_tools": [],
        }

    eligible = df[df["frequency"].isin(FREQUENCIES)].copy()
    if "is_adoption_eligible" in eligible.columns:
        eligible = eligible[eligible["is_adoption_eligible"]]

    total = len(eligible)
    users = eligible[eligible["frequency"] != "Never"]
    count = len(users)
    ratings = pd.to_numeric(users["usefulness"], errors="coerce")
    ratings = ratings[ratings.isin([1, 2, 3, 4, 5])]
    valid_ver = users[users["verification"].isin(VERIFICATION)]
    regular = int(valid_ver["verification"].isin(["Always", "Often"]).sum())
    valid_tools = users[users["tool"].isin(TOOLS)]
    tools = valid_tools["tool"].value_counts()

    return {
        "total": total,
        "users": count,
        "adoption": 100.0 * count / total if total else None,
        "usefulness": float(ratings.mean()) if ratings.notna().any() else None,
        "verification": 100.0 * regular / len(valid_ver) if len(valid_ver) else None,
        "top_tools": tools[tools == tools.max()].index.tolist() if len(tools) else [],
    }
