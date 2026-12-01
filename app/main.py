from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    build_enriched_production_df,
    compute_yield_variance,
    decompose_cost_per_kg,
    load_processed_tables,
)

st.set_page_config(
    page_title="Vertical Farm Performance Command Centre",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_command_centre_data():
    tables = load_processed_tables(PROJECT_ROOT / "data" / "processed")
    enriched = build_enriched_production_df(tables)

    kpi_path = PROJECT_ROOT / "config" / "kpi_dictionary.json"
    kpi_dict = json.loads(kpi_path.read_text(encoding="utf-8")) if kpi_path.exists() else {"kpis": [], "metadata": {}}

    recon_summary_path = PROJECT_ROOT / "data" / "audit_logs" / "reconciliation_summary.json"
    recon_summary = (
        json.loads(recon_summary_path.read_text(encoding="utf-8"))
        if recon_summary_path.exists()
        else {}
    )

    recon_audit_path = PROJECT_ROOT / "data" / "audit_logs" / "reconciliation_audit.csv"
    recon_audit = pd.read_csv(recon_audit_path) if recon_audit_path.exists() else pd.DataFrame()

    return tables, enriched, kpi_dict, recon_summary, recon_audit


def render_reconciliation_banner(recon_summary: dict, recon_audit: pd.DataFrame) -> None:
    if not recon_summary:
        st.warning("Reconciliation summary not found. Run `src/reconciler.py` to generate audit logs.")
        return

    mb = recon_summary.get("mass_balance", {})
    status = mb.get("reconciled_status", "UNKNOWN")
    records_fixed = recon_summary.get("total_records_adjusted", 0)
    tables_count = recon_summary.get("tables_reconciled", 0)
    max_diff = mb.get("max_abs_diff_kg", 0.0)

    if status == "PASSED":
        st.success(
            f"**Data Reconciliation Status: {status}** | {tables_count} tables audited | "
            f"{records_fixed} raw data anomalies cleaned & logged | Max mass-balance variance: {max_diff:.3f} kg"
        )
    else:
        st.warning(
            f"**Data Reconciliation Status: {status}** | {records_fixed} anomalies adjusted | "
            f"Max mass-balance variance: {max_diff:.3f} kg"
        )

    with st.expander("View Automated Data Hygiene & Reconciliation Audit Log"):
        if not recon_audit.empty:
            st.dataframe(recon_audit, use_container_width=True, hide_index=True)
        else:
            st.info("No audit interventions recorded.")


def main() -> None:
    try:
        tables, enriched, kpi_dict, recon_summary, recon_audit = get_command_centre_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    # Sidebar Global Filters
    st.sidebar.header("Command Centre Filters (2025)")

    seasons = sorted(enriched["uae_season"].dropna().unique().tolist())
    quarters = sorted(enriched["quarter"].dropna().unique().tolist())
    rooms = sorted(enriched["room"].dropna().unique().tolist())
    crops = sorted(enriched["crop"].dropna().unique().tolist())

    selected_seasons = st.sidebar.multiselect("UAE Season", options=seasons, default=seasons)
    selected_quarters = st.sidebar.multiselect("Quarter", options=quarters, default=quarters)
    selected_rooms = st.sidebar.multiselect("Grow Room", options=rooms, default=rooms)
    selected_crops = st.sidebar.multiselect("Crop", options=crops, default=crops)

    st.session_state["filters"] = {
        "seasons": selected_seasons,
        "quarters": selected_quarters,
        "rooms": selected_rooms,
        "crops": selected_crops,
    }

    filtered_prod = enriched[
        enriched["uae_season"].isin(selected_seasons)
        & enriched["quarter"].isin(selected_quarters)
        & enriched["room"].isin(selected_rooms)
        & enriched["crop"].isin(selected_crops)
    ].copy()

    # Filter labour & downtime by room and date bounds
    labour_df = tables["fact_labour"].merge(
        tables["dim_grow_room"][["room_id", "room"]], on="room_id", how="left"
    ).merge(
        tables["dim_date"][["date", "quarter", "uae_season"]].rename(columns={"date": "work_date"}),
        on="work_date",
        how="left",
    )
    filtered_labour = labour_df[
        labour_df["room"].isin(selected_rooms)
        & labour_df["quarter"].isin(selected_quarters)
        & labour_df["uae_season"].isin(selected_seasons)
    ].copy()

    downtime_df = tables["fact_downtime"].merge(
        tables["dim_grow_room"][["room_id", "room"]], on="room_id", how="left"
    ).merge(
        tables["dim_date"][["date", "quarter", "uae_season"]].rename(columns={"date": "event_date"}),
        on="event_date",
        how="left",
    )
    filtered_downtime = downtime_df[
        downtime_df["room"].isin(selected_rooms)
        & downtime_df["quarter"].isin(selected_quarters)
        & downtime_df["uae_season"].isin(selected_seasons)
    ].copy()

    # Header
    meta = kpi_dict.get("metadata", {})
    st.title("Vertical Farm Performance Command Centre")
    st.caption(
        f"{meta.get('facility', 'Bustanica Indoor Vertical Farm - Dubai')} | "
        f"Operational Period: {meta.get('operational_year', 2025)} | Currency: {meta.get('currency', 'AED')}"
    )

    render_reconciliation_banner(recon_summary, recon_audit)

    if filtered_prod.empty:
        st.warning("No production batches match the selected filter combination. Expand your filter selections.")
        st.stop()

    # Core Executive KPIs
    actual_kg = float(filtered_prod["actual_output_kg"].sum())
    planned_kg = float(filtered_prod["planned_output_kg"].sum())
    gross_kg = float(filtered_prod["gross_harvest_kg"].sum())
    loss_kg = float(filtered_prod["total_loss_kg"].sum())
    total_cost_aed = float(filtered_prod["total_cost_aed"].sum())
    cost_var_aed = float(filtered_prod["cost_variance_aed"].sum())

    plan_attainment = (actual_kg / max(planned_kg, 0.01)) * 100.0
    avg_yield_pct = float(filtered_prod["yield_pct"].mean())
    waste_rate_pct = (loss_kg / max(gross_kg, 0.01)) * 100.0
    cost_per_kg = total_cost_aed / max(actual_kg, 0.01)

    labour_hrs = float(filtered_labour["actual_hours"].sum())
    processed_kg = float(filtered_labour["processed_output_kg"].sum())
    labour_prod = processed_kg / max(labour_hrs, 0.01)

    unplanned_dt_hrs = float(
        filtered_downtime.loc[filtered_downtime["downtime_type"] == "Unplanned", "downtime_hours"].sum()
    )

    kpi_cols = st.columns(6)
    kpi_cols[0].metric(
        "Saleable Output",
        f"{actual_kg:,.0f} kg",
        f"{plan_attainment - 98.0:+.1f}% vs 98% target",
    )
    kpi_cols[1].metric(
        "Mean Batch Yield",
        f"{avg_yield_pct:.1f}%",
        f"{avg_yield_pct - 95.0:+.1f} pts vs 95% target",
    )
    kpi_cols[2].metric(
        "Total Waste & Rejects",
        f"{waste_rate_pct:.2f}%",
        f"{waste_rate_pct - 5.0:+.2f} pts vs 5% target",
        delta_color="inverse",
    )
    kpi_cols[3].metric(
        "Labour Productivity",
        f"{labour_prod:.2f} kg/hr",
        f"{labour_prod - 18.5:+.2f} vs 18.5 target",
    )
    kpi_cols[4].metric(
        "Unit Cost (AED/kg)",
        f"AED {cost_per_kg:.2f}",
        f"AED {cost_per_kg - 14.5:+.2f} vs 14.50 target",
        delta_color="inverse",
    )
    kpi_cols[5].metric(
        "Unplanned Downtime",
        f"{unplanned_dt_hrs:.1f} hrs",
        f"AED {cost_var_aed:,.0f} cost var",
        delta_color="inverse",
    )

    st.divider()

    tab_exec, tab_exceptions, tab_dictionary = st.tabs(
        ["Executive Trends", "Underperforming Rooms & Crops", "KPI Dictionary & Governance"]
    )

    with tab_exec:
        monthly = (
            filtered_prod.groupby(["month", "month_name"], as_index=False)
            .agg(
                planned_output_kg=("planned_output_kg", "sum"),
                actual_output_kg=("actual_output_kg", "sum"),
                total_cost_aed=("total_cost_aed", "sum"),
                yield_pct=("yield_pct", "mean"),
            )
            .sort_values("month")
        )
        monthly["cost_per_kg_aed"] = (monthly["total_cost_aed"] / monthly["actual_output_kg"].clip(lower=0.01)).round(2)

        col_left, col_right = st.columns(2)

        with col_left:
            fig_out = go.Figure()
            fig_out.add_trace(
                go.Bar(x=monthly["month_name"], y=monthly["planned_output_kg"], name="Planned Output (kg)")
            )
            fig_out.add_trace(
                go.Bar(x=monthly["month_name"], y=monthly["actual_output_kg"], name="Actual Saleable Output (kg)")
            )
            fig_out.update_layout(
                barmode="group",
                title="2025 Planned vs. Actual Saleable Output (kg)",
                xaxis_title="Month",
                yaxis_title="Kilograms (kg)",
                height=380,
            )
            st.plotly_chart(fig_out, use_container_width=True)

        with col_right:
            fig_unit_cost = px.line(
                monthly,
                x="month_name",
                y="cost_per_kg_aed",
                markers=True,
                title="2025 Monthly Unit Production Cost (AED / kg)",
                labels={"month_name": "Month", "cost_per_kg_aed": "Cost per kg (AED)"},
            )
            fig_unit_cost.add_hline(y=14.5, line_dash="dash", annotation_text="Target AED 14.50/kg")
            fig_unit_cost.update_layout(height=380)
            st.plotly_chart(fig_unit_cost, use_container_width=True)

    with tab_exceptions:
        st.subheader("Room & Crop Variance Ranking")
        room_crop_var = compute_yield_variance(filtered_prod, group_cols=["room", "crop"])
        room_cost = decompose_cost_per_kg(filtered_prod, group_cols=["room", "crop"])
        merged_rank = room_crop_var.merge(
            room_cost[["room", "crop", "actual_cost_per_kg_aed", "unit_cost_variance_aed_per_kg", "cost_variance_aed"]],
            on=["room", "crop"],
            how="left",
        )
        st.dataframe(merged_rank, use_container_width=True, hide_index=True)

    with tab_dictionary:
        st.subheader("Standardized Operational KPI Definitions")
        kpi_records = kpi_dict.get("kpis", [])
        if kpi_records:
            st.dataframe(pd.DataFrame(kpi_records), use_container_width=True, hide_index=True)
        else:
            st.info("KPI dictionary file `config/kpi_dictionary.json` is empty.")

    st.divider()
    st.caption("Developed by Aklilu Abera | Operations & Supply Chain Data Analyst")


if __name__ == "__main__":
    main()