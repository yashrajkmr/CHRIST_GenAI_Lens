# CHRIST GenAI Lens – Student AI Adoption & Responsible Learning Analytics Dashboard

**Yashraj Kumar** | Reg. No. **2647258** | **2MCA**  
**Course:** MCA411-2 Python Programming — Component 3 (Smart Dashboard Application Development)  
**Institution:** CHRIST (Deemed to be University), Bengaluru Central Campus

---

## 1. Project Overview

**CHRIST GenAI Lens** is an interactive dashboard studying how CHRIST University students use Generative AI tools such as ChatGPT, Gemini, and Microsoft Copilot for academic activities. Students can submit anonymous survey responses about their programme, preferred AI tool, purpose and frequency of use, perceived usefulness, and whether they verify AI-generated answers. New responses are stored in CSV format and reflected automatically when the dashboard refreshes.

The application keeps two data sources **strictly separate**:
1. **Simulated dataset — 40,000 raw records** (`data/genai_lens_40000_raw_v2.csv`): generated deterministically by `data/generate_genai_dataset.py` (seed `2647258`) with realistic distributions and intentional anomalies for data-cleaning demonstration.
2. **Live student survey** (`data/responses.csv`): genuine voluntary anonymous submissions collected through the app (excluded from Git via `.gitignore`).

> **Note:** This is an academic prototype, not an official university census. The 40,000-row simulated dataset is for demonstration only and does not represent real university survey results.

---

## 2. Libraries & Project Structure

**Libraries:** `streamlit`, `pandas`, `matplotlib`, and `tzdata` (for `Asia/Kolkata` date handling).

```text
CHRIST_GenAI_Lens/
├── app.py                          # Main Streamlit multipage router (st.navigation)
├── ui_shared.py                    # Caching, global filters, KPI cards, source status banner
├── survey.py                       # Thread-safe CSV storage, validation, legacy 7-col support
├── preprocessing.py                # Idempotent Pandas cleaning & anomaly audit pipeline
├── analytics.py                    # Summary metrics, cross-tabs, descriptive stats & insights
├── charts.py                       # Reusable Matplotlib chart builders (11 distinct charts)
├── app_pages/
│   ├── overview.py                 # KPIs, global filters, monthly trend, tool share, verification gap
│   ├── eda.py                      # 4-tab EDA: Programme, Tool/Purpose Matrix, Usefulness/Verification, Trends
│   ├── data_quality.py             # Raw-to-clean audit, missingness split, anomaly inspector & exports
│   ├── student_survey.py           # Anonymous survey form + 15-second live collection monitor
│   └── conclusion.py               # Dynamic findings, responsible AI tips, formulas & limitations
├── data/
│   ├── genai_lens_40000_raw_v2.csv # Immutable 40,000-row synthetic sample dataset
│   ├── generate_genai_dataset.py   # Synthetic dataset generator script
│   └── responses.csv               # Live anonymous responses (gitignored)
├── .streamlit/config.toml          # Theme and typography configuration
├── test_survey.py                  # Storage, validation, concurrency & legacy CSV tests
├── test_preprocessing.py           # Deduplication, anomaly cleaning & idempotence tests
├── test_analytics_and_app.py       # KPI, chart edge-case & Streamlit AppTest UI tests
├── requirements.txt                # Minimal dependencies
└── .gitignore                      # Excludes live CSV, .venv, secrets & caches
```

---

## 3. Data Schema & Pandas Cleaning Rules

- **Canonical 8 columns:** `response_id`, `date`, `programme`, `tool`, `purpose`, `frequency`, `usefulness` (`1–5` for AI users, blank for non-users), `verification`. Legacy 7-column live CSVs without `response_id` are preserved non-destructively.
- **Literal `"None"` preserved:** CSV files are read with `keep_default_na=False` so non-user `tool = "None"` is not treated as `NaN`.
- **Deduplication vs repeated answers:** Removes exact duplicate rows with matching native `response_id` (`400` in simulated data), quarantines conflicting duplicate `response_id`s, preserves identical answers from distinct respondents, and never guesses duplicates on legacy 7-column files lacking `response_id`.
- **Standardization & validation:** Strips whitespace/case variants (`260` rows), maps unknown categories to `"Unknown"` (`50` programmes), explicitly parses `YYYY-MM-DD`, `DD-MM-YYYY`, and `YYYY/MM/DD` (`180` mixed dates) while nulling impossible/future dates (`50`), clears invalid ratings to `NA` without clipping or imputation (`120`), quarantines contradictory `Never` rows (`100`), and preserves legitimate non-user blanks (`7,001`) separately from unexpected missing values (`240`).

---

## 4. KPI Definitions & Visualizations

- **AI adoption rate** = Valid AI users ÷ Eligible records with known frequency × 100
- **Mean usefulness** = Mean of valid `1–5` ratings among AI users only (non-users excluded)
- **Regular verification** = (`Always` + `Often`) ÷ Valid AI user verification responses × 100
- **Daily AI usage** = `Daily` users ÷ Eligible respondents × 100

**11 Matplotlib Visualizations:**
- **Overview (4):** Monthly / cumulative response volume (line + area, marking partial final month), ranked preferred AI tools (multi-color horizontal bar), answer verification donut, and ordered usage frequency (vertical bar).
- **Explore / EDA (6):** Grouped AI users vs non-users (%) by programme, Programme × Tool row-normalized heatmap, Academic purposes by programme (100% stacked / raw counts toggle), Usefulness boxplot by frequency (`1–5`), Discrete `1–5` usefulness rating histogram, Answer verification by tool / frequency (`100%` stacked bar), and Monthly adoption rate line chart.
- **Data Quality (1):** Grouped before-vs-after cleaning effectiveness horizontal bar chart.

---

## 5. Run & Test Locally

```powershell
# Run all 22 automated tests
..\.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -v

# Start the Streamlit app
..\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 6. Deployment & Google Classroom Submission

1. Push the `CHRIST_GenAI_Lens` folder to a public GitHub repository (`.gitignore` prevents uploading `data/responses.csv`).
2. On [share.streamlit.io](https://share.streamlit.io/), create a new app selecting your repository, branch `main`, main file `app.py`, and **Python 3.12** under Advanced Settings.
3. Submit the required links in Google Classroom: GitHub repository link, deployed Streamlit URL, and source link (`N/A — original survey application with synthetic sample data`).

---

## 7. Viva Guide (Quick Summary)

1. **Workflow:** Survey / Raw CSV → `preprocessing.py` (Pandas cleaning & audit) → `analytics.py` (Pandas groupby/crosstab KPIs) → `charts.py` (Matplotlib `Figure` objects) → `app.py` & `app_pages/` (`st.navigation`, global filters, `@st.fragment(run_every=15)`).
2. **Real-time feature:** Submitting on **Student Survey** uses `threading.Lock` in `survey.py` to append safely to `data/responses.csv`. A 15-second `@st.fragment(run_every=15)` watcher detects CSV changes (`st_mtime_ns`, `st_size`) and updates Live Overview and the Live Survey Monitor automatically across browser tabs.
3. **Limitations:** Voluntary self-reporting allows repeat entries; the 40k dataset is simulated rather than real university data; Streamlit Cloud local CSV files reset on restart/redeploy unless exported.
