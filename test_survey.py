"""Unit tests for survey CSV storage, validation, legacy compatibility, and summary metrics."""

import csv
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from survey import (
    COLUMNS,
    FREQUENCIES,
    LEGACY_COLUMNS,
    PROGRAMMES,
    filter_data,
    read_data,
    save_response,
    summary,
)


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "responses.csv"

    def tearDown(self):
        self.temp.cleanup()

    def add_user(self):
        return save_response("MCA", "ChatGPT", "Coding / debugging", "Daily", 4, "Always", self.path)

    def add_nonuser(self):
        return save_response("BCA", "None", "Not applicable", "Never", "", "Not applicable", self.path)

    def test_empty(self):
        data = read_data(path=self.path)
        self.assertEqual(list(data.columns), COLUMNS)
        self.assertEqual(summary(data)["total"], 0)
        self.assertIsNone(summary(data)["adoption"])

    def test_save_and_read(self):
        r1 = self.add_user()
        r2 = self.add_user()
        data = read_data(path=self.path)
        self.assertEqual(len(data), 2)
        self.assertEqual(list(data.columns), COLUMNS)
        self.assertEqual(data.iloc[0]["tool"], "ChatGPT")
        self.assertEqual(data.iloc[0]["usefulness"], 4)
        self.assertNotEqual(r1["response_id"], r2["response_id"])

    def test_legacy_seven_column_csv_preserved(self):
        legacy_path = Path(self.temp.name) / "legacy_responses.csv"
        with legacy_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(LEGACY_COLUMNS)
            writer.writerow(["2026-11-26", "MCA", "ChatGPT", "Coding / debugging", "Daily", "5", "Often"])

        receipt = save_response("BCA", "Gemini", "Concept learning", "Once a week", 4, "Always", legacy_path)
        self.assertEqual(receipt["schema"], "legacy_7col")
        data = read_data(path=legacy_path)
        self.assertEqual(list(data.columns), LEGACY_COLUMNS)
        self.assertEqual(len(data), 2)

    def test_metrics(self):
        self.add_user()
        self.add_nonuser()
        stats = summary(read_data(path=self.path))
        self.assertEqual(stats["adoption"], 50)
        self.assertEqual(stats["usefulness"], 4)
        self.assertEqual(stats["verification"], 100)
        self.assertEqual(stats["top_tools"], ["ChatGPT"])

    def test_only_nonusers(self):
        self.add_nonuser()
        stats = summary(read_data(path=self.path))
        self.assertEqual(stats["adoption"], 0)
        self.assertIsNone(stats["usefulness"])
        self.assertIsNone(stats["verification"])

    def test_literal_none_preserved(self):
        self.add_nonuser()
        data = read_data(path=self.path)
        self.assertEqual(data.iloc[0]["tool"], "None")

    def test_filters(self):
        self.add_user()
        self.add_nonuser()
        data = read_data(path=self.path)
        self.assertEqual(len(filter_data(data, ["MCA"], FREQUENCIES)), 1)
        self.assertEqual(len(filter_data(data, PROGRAMMES, ["Never"])), 1)
        self.assertTrue(filter_data(data, [], FREQUENCIES).empty)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            save_response("MCA", "ChatGPT", "Coding / debugging", "Daily", 8, "Always", self.path)
        with self.assertRaises(ValueError):
            save_response("MCA", "ChatGPT", "Coding / debugging", "Daily", True, "Always", self.path)
        with self.assertRaises(ValueError):
            save_response("InvalidProg", "ChatGPT", "Coding / debugging", "Daily", 4, "Always", self.path)
        self.assertFalse(self.path.exists())

    def test_parallel_writes(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: self.add_user(), range(16)))
        data = read_data(path=self.path)
        self.assertEqual(len(data), 16)
        self.assertEqual(data["response_id"].nunique(), 16)

    def test_simulated_dataset_load(self):
        data = read_data(source="simulated", as_str=True)
        self.assertEqual(len(data), 40000)
        self.assertEqual(list(data.columns), COLUMNS)
        self.assertGreater((data["tool"] == "None").sum(), 0)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
