"""Tests for analytics KPIs, Matplotlib charts edge cases, and Streamlit AppTest UI flows."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from analytics import (
    apply_filters,
    compute_frequency_breakdown,
    compute_kpis,
    compute_monthly_series,
    compute_programme_summary,
    compute_programme_tool_matrix,
    compute_purpose_by_programme,
    compute_tool_breakdown,
    compute_usefulness_stats,
    compute_verification_breakdown,
    compute_verification_by_dimension,
    generate_conclusions,
    is_tool_filter_excluding_nonusers,
)
from charts import (
    plot_adoption_by_programme,
    plot_data_quality_audit,
    plot_frequency_distribution,
    plot_monthly_adoption_trend,
    plot_monthly_volume,
    plot_preferred_tools,
    plot_programme_tool_heatmap,
    plot_purpose_by_programme,
    plot_usefulness_boxplot,
    plot_usefulness_histogram,
    plot_verification_donut,
    plot_verification_stacked,
)
from preprocessing import clean_survey_dataframe, load_and_clean_dataset
from survey import COLUMNS, SIMULATED


class AnalyticsAndChartsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim_bundle = load_and_clean_dataset(SIMULATED, source_type="simulated")

    def test_simulated_kpis_consistency(self):
        df = self.sim_bundle.clean_df
        kpis = compute_kpis(df, raw_count=40000, cleaned_count=len(df))
        self.assertEqual(kpis["filtered_rows"], 39500)
        self.assertEqual(kpis["ai_users"] + kpis["non_users"], kpis["eligible_rows"])
        self.assertIsNotNone(kpis["adoption_rate"])
        self.assertTrue(70.0 < kpis["adoption_rate"] < 95.0)
        self.assertTrue(3.0 < kpis["mean_usefulness"] < 4.5)
        self.assertAlmostEqual(
            kpis["regular_verification"] + kpis["verification_gap"], 100.0, places=5
        )

        # Programme x Tool heatmap rows each sum to ~100%
        pct_matrix, _ = compute_programme_tool_matrix(df)
        self.assertTrue(((pct_matrix.sum(axis=1) - 100.0).abs() < 1e-6).all())

        # Final month (2026-11 through 26 Nov) flagged as partial
        monthly = compute_monthly_series(df)
        self.assertTrue(bool(monthly["is_partial_month"].iloc[-1]))
        self.assertIn("partial", monthly["month_label"].iloc[-1].lower())

    def test_edge_cases_single_nonuser_and_empty(self):
        # Empty DataFrame
        empty_bundle = clean_survey_dataframe(pd.DataFrame(columns=COLUMNS), source_type="live")
        ek = compute_kpis(empty_bundle.clean_df, 0, 0)
        self.assertEqual(ek["filtered_rows"], 0)
        self.assertIsNone(ek["adoption_rate"])
        self.assertIsNone(plot_monthly_volume(compute_monthly_series(empty_bundle.clean_df)))
        self.assertIsNone(plot_preferred_tools(compute_tool_breakdown(empty_bundle.clean_df)))
        self.assertIsNone(plot_verification_donut(compute_verification_breakdown(empty_bundle.clean_df)))
        self.assertIsNone(plot_usefulness_boxplot(empty_bundle.clean_df))
        self.assertEqual(generate_conclusions(ek, empty_bundle.clean_df, "live")["status"], "empty")

        # Single non-user only
        nonuser_df = pd.DataFrame(
            [["LIVE-1", "2026-11-26", "BBA", "None", "Not applicable", "Never", "", "Not applicable"]],
            columns=COLUMNS,
        )
        nu_bundle = clean_survey_dataframe(nonuser_df, source_type="live")
        nk = compute_kpis(nu_bundle.clean_df, 1, 1)
        self.assertEqual(nk["adoption_rate"], 0.0)
        self.assertIsNone(nk["mean_usefulness"])
        self.assertIsNone(nk["regular_verification"])
        self.assertIsNone(plot_preferred_tools(compute_tool_breakdown(nu_bundle.clean_df)))
        self.assertIsNone(plot_verification_donut(compute_verification_breakdown(nu_bundle.clean_df)))
        self.assertIsNone(plot_usefulness_boxplot(nu_bundle.clean_df))
        self.assertIsNotNone(plot_frequency_distribution(compute_frequency_breakdown(nu_bundle.clean_df)))

        # Single AI user
        user_df = pd.DataFrame(
            [["LIVE-2", "2026-11-26", "MCA", "ChatGPT", "Coding / debugging", "Daily", "5", "Always"]],
            columns=COLUMNS,
        )
        u_bundle = clean_survey_dataframe(user_df, source_type="live")
        uk = compute_kpis(
            u_bundle.clean_df,
            1,
            1,
            tool_filter_excludes_nonusers=is_tool_filter_excluding_nonusers(["ChatGPT"]),
        )
        self.assertEqual(uk["adoption_rate"], 100.0)
        self.assertEqual(uk["mean_usefulness"], 5.0)
        self.assertEqual(uk["regular_verification"], 100.0)
        self.assertTrue(uk["tool_filter_excludes_nonusers"])
        self.assertIsNotNone(plot_monthly_volume(compute_monthly_series(u_bundle.clean_df)))
        self.assertIsNotNone(plot_monthly_adoption_trend(compute_monthly_series(u_bundle.clean_df)))
        self.assertIsNotNone(plot_verification_donut(compute_verification_breakdown(u_bundle.clean_df)))
        self.assertIsNotNone(plot_usefulness_boxplot(u_bundle.clean_df))

    def test_all_charts_render_on_simulated_data(self):
        df = self.sim_bundle.clean_df
        kpis = compute_kpis(df, 40000, len(df))
        monthly = compute_monthly_series(df)
        prog_df = compute_programme_summary(df)
        pct_hm, hm_n = compute_programme_tool_matrix(df)
        ct_p, pct_p, p_n = compute_purpose_by_programme(df)
        _, rating_dist = compute_usefulness_stats(df)
        ver_pct, ver_n = compute_verification_by_dimension(df, by="tool")

        figs = [
            plot_monthly_volume(monthly, cumulative=False),
            plot_monthly_volume(monthly, cumulative=True),
            plot_preferred_tools(compute_tool_breakdown(df)),
            plot_frequency_distribution(compute_frequency_breakdown(df)),
            plot_verification_donut(compute_verification_breakdown(df)),
            plot_adoption_by_programme(prog_df, kpis["adoption_rate"]),
            plot_programme_tool_heatmap(pct_hm, hm_n),
            plot_purpose_by_programme(ct_p, pct_p, p_n, show_pct=True),
            plot_purpose_by_programme(ct_p, pct_p, p_n, show_pct=False),
            plot_usefulness_boxplot(df),
            plot_usefulness_histogram(rating_dist),
            plot_verification_stacked(ver_pct, ver_n, "Preferred tool"),
            plot_monthly_adoption_trend(monthly),
            plot_data_quality_audit(self.sim_bundle.anomaly_breakdown),
        ]
        for fig in figs:
            self.assertIsNotNone(fig)

    def test_filter_combinations(self):
        df = self.sim_bundle.clean_df
        mca_only = apply_filters(df, programmes=["MCA"])
        self.assertTrue((mca_only["programme"] == "MCA").all())
        empty = apply_filters(df, programmes=["MCA"], tools=["None"], frequencies=["Daily"])
        self.assertTrue(empty.empty)


class StreamlitAppTests(unittest.TestCase):
    def test_all_five_pages_render_and_source_switch_and_filters(self):
        at = AppTest.from_file("app.py", default_timeout=20).run()
        self.assertFalse(at.exception)

        # Switch to Simulated dataset (40k) in sidebar radio
        at.radio(key="data_source").set_value("Simulated dataset (40k)").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "39,500")

        # Filter by MCA on Overview
        at.multiselect(key="w_programmes").select("MCA").run()
        self.assertFalse(at.exception)
        mca_filtered = int(at.metric[0].value.replace(",", ""))
        self.assertTrue(0 < mca_filtered < 39500)

        # Reset filters via button
        at.button(key="reset_filters_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "39,500")

        # Navigate across all remaining pages
        for page_path in [
            "app_pages/eda.py",
            "app_pages/data_quality.py",
            "app_pages/student_survey.py",
            "app_pages/conclusion.py",
        ]:
            at.switch_page(page_path).run()
            self.assertFalse(at.exception, msg=f"Exception on {page_path}: {at.exception}")

    def test_survey_validation_and_isolated_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp_csv = Path(tmp) / "responses.csv"
            with patch("survey.LIVE", temp_csv):
                at = AppTest.from_file("app.py", default_timeout=20).run()
                at.switch_page("app_pages/student_survey.py").run()
                self.assertFalse(at.exception)

                # Submit incomplete form -> warning, no file written
                at.form_submit_button[0].click().run()
                self.assertFalse(at.exception)
                self.assertTrue(len(at.warning) >= 1)
                self.assertFalse(temp_csv.exists())

                # Complete valid AI-user form and submit into temp_csv
                at.selectbox(key="sv_programme").select("MCA")
                at.selectbox(key="sv_tool").select("ChatGPT")
                at.selectbox(key="sv_purpose").select("Coding / debugging")
                at.selectbox(key="sv_frequency").select("Daily")
                at.selectbox(key="sv_verification").select("Always")
                at.slider(key="sv_usefulness").set_value(5)
                at.checkbox(key="sv_consent").check()
                at.form_submit_button[0].click().run()

                self.assertFalse(at.exception)
                self.assertTrue(len(at.success) >= 1)
                self.assertTrue(temp_csv.exists())

                # Verify duplicate double-click prevention
                at.form_submit_button[0].click().run()
                self.assertFalse(at.exception)
                self.assertTrue(len(at.info) >= 1)

                # Switch to non-user ("No") and verify conditional fields save properly
                at.segmented_control(key="survey_uses_ai").set_value("No").run()
                self.assertFalse(at.exception)
                at.selectbox(key="sv_programme").select("BBA")
                at.checkbox(key="sv_consent").check()
                at.form_submit_button[0].click().run()
                self.assertFalse(at.exception)

                saved = pd.read_csv(temp_csv, keep_default_na=False)
                self.assertEqual(len(saved), 2)
                self.assertEqual(saved.iloc[1]["tool"], "None")
                self.assertEqual(saved.iloc[1]["frequency"], "Never")
                self.assertEqual(saved.iloc[1]["verification"], "Not applicable")


if __name__ == "__main__":
    unittest.main()
