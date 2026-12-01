# **Vertical Farm Performance Command Centre**

---

## **Description**

An end-to-end operational analytics and decision-support platform for controlled-environment vertical farming modeled on a UAE indoor agriculture facility in AED. The system reconciles raw multi-source operational logs, validates physical mass balance, diagnoses yield, waste, labour, energy, and unit-cost variances across 2025, and provides an interactive Streamlit command centre for root-cause investigation and scenario planning.

---

## **Problem**

Indoor vertical farms generate high-frequency production, climate, labour, downtime, and cost records across separate operational exports that often suffer from duplicate entries, mixed date formats, inconsistent weight units (`g` vs. `kg`), and missing telemetry values. Without automated reconciliation and unified KPI tracking in AED, teams struggle to isolate seasonal heat and chiller stress, shift productivity drag, and true unit cost (`AED/kg`) variances before margins erode.

---

## **Solution**

The repository implements a modular data reconciliation, statistical diagnostic, and interactive dashboard pipeline:
* **Data Generation & KPI Governance (`src/generator.py`, `config/kpi_dictionary.json`):** Generates 2025 star-schema dimension and fact tables alongside realistic anomalies (such as summer climate/chiller stress and night-shift overtime drag) and deliberate raw data errors, governed by standardized KPI definitions and thresholds.
* **Automated Reconciliation & Audit Logging (`src/reconciler.py`):** Deduplicates records, normalizes dates to `YYYY-MM-DD`, converts gram measurements to kilograms, imputes missing values, checks batch mass balance, writes audit logs to `data/audit_logs/`, and persists clean Parquet and SQLite tables in `data/processed/`.
* **Analytical Engine & Notebooks (`src/analytics.py`, `notebooks/01`–`06`):** Computes yield and cycle-time variances, Pareto waste and defect concentrations, `AED/kg` cost decompositions, Pearson and Spearman driver correlations, and monthly/annual AED what-if scenarios.
* **Streamlit Command Centre (`app/main.py`, `app/pages/`):** Delivers a multi-page interactive interface covering executive KPIs, reconciliation audit status, yield and production, waste and quality, labour productivity, cost of production, root-cause diagnostics, and what-if action modeling.

---

## **Tech Stack**

* **Programming & Data Processing:** Python, Pandas, NumPy, SciPy
* **Storage & Querying:** Apache Parquet, SQLite
* **Analysis & Notebooks:** Jupyter Notebook
* **Visualization & Interactive App:** Streamlit, Plotly
* **Version Control & Environment:** Git, GitHub

---

## **Recommendations**

* **Prevent Summer Climate & Chiller Drift:** Audit HVAC chiller capacity, room insulation, and sensor calibration ahead of peak UAE summer months to protect batch yield, cycle times, and energy intensity (`kWh/kg`).
* **Standardize Shift Staffing & Overtime Controls:** Rebalance night-shift crew allocation and harvest/packing workflows to close output-per-labour-hour (`kg/hr`) gaps and curb excess overtime hours.
* **Target Vital-Few Waste & Defect Drivers:** Focus trim cut-height standards, cold-chain handling checks, and quality inspection gates on the top Pareto waste and defect categories driving direct `AED` losses.
* **Enforce Automated Pre-BI Data Gates:** Run `src/reconciler.py` on every raw export batch and review `data/audit_logs/` before publishing operational scorecards or financial variance reports.

---

## **Developed by Aklilu Abera | Operations & Supply Chain Data Analyst**