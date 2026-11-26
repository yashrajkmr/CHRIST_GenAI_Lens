"""Unit tests for the Pandas data cleaning, anomaly audit, and idempotence pipeline."""

import unittest

import pandas as pd

from preprocessing import clean_survey_dataframe, load_and_clean_dataset
from survey import COLUMNS, LEGACY_COLUMNS, SIMULATED


class PreprocessingTests(unittest.TestCase):
    def test_simulated_40k_exact_audit(self):
        result = load_and_clean_dataset(SIMULATED, source_type="simulated")
        qs = result.quality_summary
        self.assertEqual(qs["raw_rows"], 40000)
        self.assertEqual(qs["exact_duplicates_removed"], 400)
        self.assertEqual(qs["conflicting_ids_quarantined"], 0)
        self.assertEqual(qs["contradictory_usage"], 100)
        self.assertEqual(qs["whitespace_case_normalized_rows"], 260)
        self.assertEqual(qs["unexpected_missing_rows"], 240)
        self.assertEqual(qs["mixed_dates_normalized"], 180)
        self.assertEqual(qs["invalid_or_future_dates"], 50)
        self.assertEqual(qs["invalid_ratings"], 120)
        self.assertEqual(qs["unknown_programmes"], 50)
        self.assertEqual(qs["unique_anomalous_rows"], 1000)
        self.assertEqual(qs["raw_rows_affected"], 1400)
        self.assertEqual(qs["clean_rows"], 39500)
        self.assertEqual(qs["quarantined_rows"], 500)
        self.assertGreater(qs["structural_blanks"], 6500)

        # Idempotence: re-cleaning clean_df produces 0 new changes and same row count
        recleaned = clean_survey_dataframe(result.clean_df[COLUMNS], source_type="simulated")
        self.assertEqual(recleaned.quality_summary["changes_applied"], 0)
        self.assertEqual(recleaned.quality_summary["clean_rows"], 39500)

    def test_distinct_ids_with_identical_answers_are_preserved(self):
        rows = [
            ["SYN-1", "2026-10-01", "MCA", "ChatGPT", "Coding / debugging", "Daily", "5", "Always"],
            ["SYN-2", "2026-10-01", "MCA", "ChatGPT", "Coding / debugging", "Daily", "5", "Always"],
            ["SYN-2", "2026-10-01", "MCA", "ChatGPT", "Coding / debugging", "Daily", "5", "Always"],
        ]
        df = pd.DataFrame(rows, columns=COLUMNS)
        res = clean_survey_dataframe(df, source_type="simulated")
        self.assertEqual(res.quality_summary["exact_duplicates_removed"], 1)
        self.assertEqual(res.quality_summary["clean_rows"], 2)

    def test_conflicting_duplicate_ids_are_quarantined(self):
        rows = [
            ["SYN-1", "2026-10-01", "MCA", "ChatGPT", "Coding / debugging", "Daily", "5", "Always"],
            ["SYN-1", "2026-10-01", "BCA", "Gemini", "Concept learning", "Rarely", "3", "Often"],
            ["SYN-3", "2026-10-02", "BSc", "Claude", "Research / writing", "Once a week", "4", "Often"],
        ]
        df = pd.DataFrame(rows, columns=COLUMNS)
        res = clean_survey_dataframe(df, source_type="simulated")
        self.assertEqual(res.quality_summary["conflicting_ids_quarantined"], 2)
        self.assertEqual(res.quality_summary["clean_rows"], 1)
        self.assertEqual(res.clean_df.iloc[0]["response_id"], "SYN-3")

    def test_legacy_7col_identical_answers_preserved(self):
        rows = [
            ["2026-11-26", "MCA", "ChatGPT", "Coding / debugging", "Daily", "5", "Often"],
            ["2026-11-26", "MCA", "ChatGPT", "Coding / debugging", "Daily", "5", "Often"],
        ]
        df = pd.DataFrame(rows, columns=LEGACY_COLUMNS)
        res = clean_survey_dataframe(df, source_type="live")
        self.assertFalse(res.quality_summary["has_native_id"])
        self.assertEqual(res.quality_summary["exact_duplicates_removed"], 0)
        self.assertEqual(res.quality_summary["clean_rows"], 2)

    def test_normalization_unknown_dates_ratings_and_contradictions(self):
        rows = [
            # Whitespace/case normalization + mixed DMY date
            ["SYN-1", "26-06-2026", " mca ", " chatgpt ", " coding / debugging ", " daily ", "4", " often "],
            # Unknown programme (must become Unknown, not Other)
            ["SYN-2", "2026/03/14", "Mystery Degree", "Gemini", "Assignments", "Rarely", "3", "Sometimes"],
            # Invalid rating (must become NA, not clipped to 5 or imputed)
            ["SYN-3", "2026-05-10", "BCA", "Claude", "Concept learning", "Once a week", "9", "Always"],
            # Impossible & future dates (kept in clean_df for non-date metrics, is_date_valid False)
            ["SYN-4", "2026-02-30", "BCom", "Perplexity", "Exam preparation", "Daily", "5", "Often"],
            ["SYN-5", "2027-01-15", "BBA", "ChatGPT", "Assignments", "Rarely", "2", "Rarely"],
            # Contradictory non-user (quarantined)
            ["SYN-6", "2026-08-01", "MSc", "ChatGPT", "Assignments", "Never", "4", "Often"],
            # Valid non-user structural blank (kept, not missing)
            ["SYN-7", "2026-08-02", "MCom", "None", "Not applicable", "Never", "", "Not applicable"],
            # Unknown frequency (kept, excluded from adoption eligibility)
            ["SYN-8", "2026-08-03", "MBA", "None", "Not applicable", "", "", "Not applicable"],
        ]
        df = pd.DataFrame(rows, columns=COLUMNS)
        res = clean_survey_dataframe(df, source_type="simulated")
        c = res.clean_df

        self.assertEqual(res.quality_summary["clean_rows"], 7)
        self.assertEqual(res.quality_summary["contradictory_quarantined"], 1)
        self.assertEqual(res.quality_summary["structural_blanks"], 1)

        r1 = c[c["response_id"] == "SYN-1"].iloc[0]
        self.assertEqual(r1["date"], "2026-06-26")
        self.assertEqual(r1["programme"], "MCA")
        self.assertEqual(r1["tool"], "ChatGPT")

        r2 = c[c["response_id"] == "SYN-2"].iloc[0]
        self.assertEqual(r2["programme"], "Unknown")
        self.assertFalse(r2["is_programme_valid"])
        self.assertEqual(r2["date"], "2026-03-14")

        r3 = c[c["response_id"] == "SYN-3"].iloc[0]
        self.assertTrue(pd.isna(r3["usefulness"]))
        self.assertFalse(r3["is_rating_valid"])
        self.assertTrue(r3["is_ai_user"])

        r4 = c[c["response_id"] == "SYN-4"].iloc[0]
        r5 = c[c["response_id"] == "SYN-5"].iloc[0]
        self.assertFalse(r4["is_date_valid"])
        self.assertFalse(r5["is_date_valid"])

        r7 = c[c["response_id"] == "SYN-7"].iloc[0]
        self.assertTrue(r7["is_adoption_eligible"])
        self.assertFalse(r7["is_ai_user"])
        self.assertEqual(r7["tool"], "None")

        r8 = c[c["response_id"] == "SYN-8"].iloc[0]
        self.assertFalse(r8["is_adoption_eligible"])

    def test_empty_and_malformed_schema(self):
        empty_res = clean_survey_dataframe(pd.DataFrame(columns=COLUMNS), source_type="live")
        self.assertEqual(empty_res.quality_summary["raw_rows"], 0)
        self.assertEqual(empty_res.quality_summary["clean_rows"], 0)
        self.assertTrue(empty_res.clean_df.empty)

        with self.assertRaises(ValueError):
            clean_survey_dataframe(pd.DataFrame({"foo": ["bar"]}), source_type="live")


if __name__ == "__main__":
    unittest.main()
