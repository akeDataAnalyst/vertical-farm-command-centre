from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    build_enriched_production_df,
    load_processed_tables,
    simulate_what_if_scenarios,
)

st.set_page_config(page_title="What-If & Actions | Vertical Farm Command Centre", page_icon="🎯", layout="wide")


@st.cache_data
def load_data():
    tables = load_processed_tables(PROJECT_ROOT / "data" / "processed")
    enriched = build_enriched_production_df(tables)
    return tables, enriched


def apply_global_filters(df: pd.DataFrame) -> pd.DataFrame:
    filters = st.session_state.get("filters", {})
    seasons = filters.get("seasons") or sorted(df["uae_season"].dropna().unique().tolist())
    quarters = filters.get("quarters") or sorted(df["quarter"].dropna().unique().tolist())
    rooms = filters.get("rooms") or sorted(df["room"].dropna().unique().tolist())
    crops = filters.get("crops") or sorted(df["crop"].dropna().unique().tolist())

    return df[
        df["uae_season"].isin(seasons)
        & df["quarter"].isin(quarters)
        & df["room"].isin(rooms)
        & df["crop"].isin(crops)
    ].copy()


def main() -> None:
    tables, enriched = load_data()
    df = apply_global_filters(enriched)

    st.title("What-If Scenario Simulator & Action Plan")
    st.caption("Model operational levers—yield lift, waste reduction, and overtime control—in AED and track corrective owners")

    if df.empty:
        st.warning("No batch records match the active global filters.")
        st.stop()

    st.subheader("Scenario Parameters")
    s1, s2, s3 = st.columns(3)
    with s1:
        yield_lift = st.slider("Target Yield Lift (%)", min_value=0.0, max_value=8.0, value=2.5, step=0.5)
    with s2:
        waste_cut = st.slider("Waste & Reject Reduction (Percentage Pts)", min_value=0.0, max_value=5.0, value=1.5, step=0.25)
    with s3:
        ot_cut = st.slider("Overtime Hours Reduction (%)", min_value=0.0, max_value=40.0, value=15.0, step=2.5)

    sim = simulate_what_if_scenarios(
        enriched_df=df,
        labour_df=tables.get("fact_labour"),
        yield_lift_pct=yield_lift,
        waste_reduction_pct_pts=waste_cut,
        overtime_reduction_pct=ot_cut,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recovered Output / Month", f"+{sim['total_recovered_monthly_kg']:,.1f} kg")
    k2.metric("Monthly Value Unlocked", f"AED {sim['total_monthly_value_aed']:,.0f}")
    k3.metric("Annual Value Unlocked", f"AED {sim['total_annual_value_aed']:,.0f}")
    k4.metric(
        "Projected Unit Cost",
        f"AED {sim['projected_cost_per_kg_aed']:.2f}/kg",
        f"-{sim['unit_cost_reduction_pct']:.2f}% vs baseline",
    )

    st.divider()

    col_chart, col_breakdown = st.columns([1.2, 1.0])
    with col_chart:
        comp_df = pd.DataFrame(
            [
                {"Component": "Yield Lift (Annual kg)", "Kilograms": sim["recovered_from_yield_annual_kg"]},
                {"Component": "Waste & Reject Cut (Annual kg)", "Kilograms": sim["recovered_from_waste_annual_kg"]},
            ]
        )
        fig_rec = px.bar(
            comp_df,
            x="Component",
            y="Kilograms",
            color="Component",
            text="Kilograms",
            title="Annual Saleable Output Recovered by Lever (kg)",
            labels={"Kilograms": "Recovered Output (kg / year)"},
        )
        fig_rec.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        st.plotly_chart(fig_rec, use_container_width=True)

    with col_breakdown:
        st.subheader("Financial Impact Breakdown (AED)")
        breakdown_tbl = pd.DataFrame(
            [
                {"Metric": "Baseline Cost / kg", "Value": f"AED {sim['baseline_cost_per_kg_aed']:.2f}"},
                {"Metric": "Projected Cost / kg", "Value": f"AED {sim['projected_cost_per_kg_aed']:.2f}"},
                {"Metric": "Annual Margin Uplift (Recovered kg)", "Value": f"AED {sim['annual_margin_uplift_aed']:,.2f}"},
                {"Metric": "Annual Overtime Savings", "Value": f"AED {sim['annual_ot_savings_aed']:,.2f}"},
                {"Metric": "Total Annual Value Unlocked", "Value": f"AED {sim['total_annual_value_aed']:,.2f}"},
            ]
        )
        st.dataframe(breakdown_tbl, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("Prioritized Management Action Tracker")
    actions = tables.get("action_tracker", pd.DataFrame()).copy()
    if not actions.empty:
        actions = actions.sort_values("priority_score", ascending=False)
        edited_actions = st.data_editor(
            actions,
            use_container_width=True,
            hide_index=True,
            disabled=["action_id", "expected_kg_recovered_monthly", "expected_cost_saving_aed_monthly", "priority_score"],
        )
        st.caption("Update action status or owners interactively during operational review sessions.")
    else:
        st.info("No action tracker records found.")

    st.divider()
    st.caption("Developed by Aklilu Abera | Operations & Supply Chain Data Analyst")


if __name__ == "__main__":
    main()